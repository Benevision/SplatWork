import Foundation
import Metal
import simd
import QuartzCore

/// Mirrors `RasterParams` in TrainShaders.
struct RasterParams {
    var width: UInt32 = 0, height: UInt32 = 0, tilesX: UInt32 = 0, tilesY: UInt32 = 0
    var bg = SIMD4<Float>()
    var absGrad: UInt32 = 0, hasDepth: UInt32 = 0, numGaussians: UInt32 = 0, step: UInt32 = 0
    var ssimWeight: Float = 0.2, depthWeight: Float = 0, invNumPixels: Float = 0, pad: Float = 0
    var sky: UInt32 = 0, normalWeight: Float = 0, pad2: UInt32 = 0, pad3: UInt32 = 0
}

struct AdamParams {
    var lr: Float, lr2: Float, period: UInt32, split: UInt32
    var beta1: Float = 0.9, beta2: Float = 0.999, eps: Float = 1e-15
    var bc1: Float, bc2: Float, n: UInt32
    /// Stochastic-rounding seed for compact moments (unused by the fp32 kernel).
    var seed: UInt32 = 0
}

struct TrainerStatus: Sendable, Equatable {
    var step = 0
    var totalSteps = 0
    var loss: Float = 0
    var psnr: Float = 0
    var evalPSNR: Float? = nil
    var numGaussians = 0
    var elapsed: Double = 0
    var eta: Double = 0
    var itersPerSecond: Double = 0
    /// Fraction of pixels currently ignored as moving / transient (robust training).
    var transientFraction: Float = 0
    var normalLoss: Float = 0, normalCoverage: Float = 0
    var shDegree = 0
    var phase = "Starting"
    /// Set when the per-photo colour correction had to be reset or turned off (see guardColourCorrection).
    var colourNote: String? = nil
    /// Training on a Linux worker: the GPU it runs on (changes when the worker moves the job).
    var gpu: String? = nil
}

enum TrainerError: LocalizedError {
    case noViews, cancelled, outOfMemory(String), diverged(String)
    var errorDescription: String? {
        switch self {
        case .noViews: return "The dataset has no usable training images."
        case .cancelled: return "Training was cancelled."
        case .outOfMemory(let s): return "Not enough GPU memory: \(s)"
        case .diverged(let s): return "Training diverged: \(s)"
        }
    }
}

/// 3D Gaussian Splatting optimiser running entirely on Metal.
///
/// Pipeline per step: preprocess (project, SH colour, tile bounds) → depth radix sort →
/// tile-key duplication in depth order → stable tile sort → per-tile forward raster →
/// fused L1 + D-SSIM (+ depth L1) loss and gradient → backward raster (SIMD-reduced atomics)
/// → analytic preprocess backward → Adam → 3DGS-MCMC noise. Densification (MCMC relocation
/// or classic ADC) runs on the CPU over the same unified-memory buffers.
final class MetalTrainer: @unchecked Sendable {
    let ctx: MetalContext
    private(set) var config: TrainingConfig
    /// Appearance correction was requested but switched off because every photo has the same exposure.
    private(set) var appearanceAutoOff = false
    let dataset: PreparedDataset
    private(set) var viewSpecs: [ViewSpec] = []
    private var trainSpecs: [ViewSpec] = []
    private var evalSpecs: [ViewSpec] = []
    private var imageStore: ViewImageStore!
    private var renderOut: MTLBuffer?
    private var lastProgressiveFactor = 1

    // parameters: 0 pos(3) 1 logScale(3) 2 quat(4) 3 opacityLogit(1) 4 sh(48)
    static let widths = [3, 3, 4, 1, 48]
    private(set) var n = 0
    private var params: [MTLBuffer] = []
    private var grads: [MTLBuffer] = []
    /// Adam moments (exp_avg, exp_avg_sq) per parameter group. fp32: `widths[k]` floats per splat. Compact
    /// (config.optimizerPrecision == "compact"): bf16 per value, except SH whose rows pack bf16 DC moments with
    /// int8 / uint8 codes for the 45 rest coefficients (layout in TrainShaders `adam_sh_compact`). Row strides
    /// in bytes come from `momentRowBytes`; densification moves whole rows, and all-zero rows mean fresh moments.
    private var m1: [MTLBuffer] = []
    private var m2: [MTLBuffer] = []
    private let compactMoments: Bool
    /// Bytes per splat of (m1, m2) for parameter group k.
    private func momentRowBytes(_ k: Int) -> (Int, Int) {
        guard compactMoments else { return (Self.widths[k] * 4, Self.widths[k] * 4) }
        return k == 4 ? (Self.shMomentRowM, Self.shMomentRowV) : (Self.widths[k] * 2, Self.widths[k] * 2)
    }
    /// Must match SH_MROW / SH_VROW in TrainShaders.
    static let shMomentRowM = 52, shMomentRowV = 56
    /// Peak MTLDevice.currentAllocatedSize sampled during run() (bytes).
    private(set) var peakAllocatedBytes = 0
    private var alive: MTLBuffer!
    private var gradStats: MTLBuffer!  // accum, count, maxRadius
    private var capacity = 0

    // per-gaussian scratch
    private var p2d: MTLBuffer!, conicO: MTLBuffer!, rgbd: MTLBuffer!, rects: MTLBuffer!
    private var tilesTouched: MTLBuffer!, depthKeys: MTLBuffer!, sortVals: MTLBuffer!
    private var counts: MTLBuffer!, offsets: MTLBuffer!, acc: MTLBuffer!
    private var filter3dBuf: MTLBuffer!
    private var filter3dCams: MTLBuffer?
    private var filter3dCamCount: UInt32 = 0
    private let total: MTLBuffer
    // per-tile-instance
    private var tileKeys: MTLBuffer?, tileVals: MTLBuffer?
    private var tileCapacity = 0
    // per-pixel
    private var ranges: MTLBuffer!, img: MTLBuffer!, finalT: MTLBuffer!, nContrib: MTLBuffer!, gradImg: MTLBuffer!
    private var normalBuf: MTLBuffer?
    private var planes: MTLBuffer!, tmp: MTLBuffer!, mu: MTLBuffer!, dmaps: MTLBuffer!
    private let stats: MTLBuffer
    // transient robustness
    private var resid: MTLBuffer!, weights: MTLBuffer!
    // Per-photo appearance correction (config.appearanceCorrection): 12 floats per view (3×3 M + b),
    // the raw render it was applied to, the GPU-reduced gradient, and CPU-side Adam moments.
    private var rawImg: MTLBuffer!, apParams: MTLBuffer!, apGrad: MTLBuffer!
    /// Correction used for views without their own (held-out views): the average learned one (see meanAppearance).
    private var apHoldout: MTLBuffer?
    private var apM1: [Float] = [], apM2: [Float] = [], apSteps: [Int] = [], apInit: [Float] = []
    /// Per-photo camera pose refinement (config.poseRefinement): 64-stripe GPU accumulator + CPU PoseRefiner.
    static let poseStripes = 64
    private var poseAcc: MTLBuffer!
    private(set) var poseRefiner: PoseRefiner?
    /// Learned skybox (config.skybox): background of every pixel = panorama(view direction). nil = constant background.
    private(set) var skybox: TrainSkybox?
    /// dL/dT_final per pixel when the skybox is on (sky_backward → rasterize_backward).
    private var skyDT: MTLBuffer!
    /// Moving-object masking is only trusted when every surface is seen from several nearby views.
    private(set) var transientEnabled = false
    /// Median over photos of the gap to the most similar other photo (degrees of view direction plus
    /// camera offset as an angle at scene scale). ~5° = dense capture, >15° = sparse.
    private(set) var medianViewGap: Double = 0

    static func medianNearestViewGap(_ cams: [DatasetCamera], sceneExtent: Float) -> Double {
        guard cams.count > 2 else { return 0 }
        let pos = cams.map { $0.center }, fwd = cams.map { $0.forward }
        let ext = max(sceneExtent, 1e-3)
        var gaps: [Double] = []
        // Subsample big sets (O(n²)): every k-th photo against all.
        let stride = max(1, cams.count / 400)
        for i in Swift.stride(from: 0, to: cams.count, by: stride) {
            var best = Double.infinity
            for j in cams.indices where j != i {
                let ang = acos(Double(min(1, max(-1, simd_dot(fwd[i], fwd[j]))))) * 180 / .pi
                let off = Double(simd_distance(pos[i], pos[j]) / ext) * 180 / .pi
                best = min(best, ang + off)
            }
            gaps.append(best)
        }
        gaps.sort()
        return gaps[gaps.count / 2]
    }
    private let residHist: MTLBuffer
    private let outlierCount: MTLBuffer
    private var transientThreshold: Float = -1
    private(set) var transientFraction: Float = 0
    /// Depth-normal loss per valid pixel (smoothed) and the fraction of pixels it covers.
    private(set) var normalLoss: Float = 0, normalCoverage: Float = 0
    private let emptyDepth: MTLBuffer
    private var maxPixels = 0
    private let sorter: GPURadixSort
    private let tileSorter: GPURadixSort
    private let scan: GPUScan
    private let ssimWindow: [Float]

    private var rng: SplitMix64
    private var order: [Int] = []
    private var orderPos = 0
    private(set) var step = 0

    /// SPLAT_TRAIN_MEMLOG: prints the process footprint (what macOS counts against RAM and swap) and the GPU
    /// allocation at each phase, to find where a run peaks.
    private let memLogOn = ProcessInfo.processInfo.environment["SPLAT_TRAIN_MEMLOG"] != nil
    func memLog(_ phase: String) {
        guard memLogOn else { return }
        fputs(String(format: "memphase: %@  footprint %.0f MB  GPU allocated %.0f MB\n", phase,
                     Double(MetalTrainer.footprintBytes()) / 1_048_576, Double(ctx.device.currentAllocatedSize) / 1_048_576), stderr)
    }
    static func footprintBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : 0
    }
    private var sceneExtent: Float = 1
    private var lastStats = (loss: Float(0), psnr: Float(0))
    private var adamStep = 0

    // control
    private let controlLock = NSLock()
    private var _cancelled = false
    private var _paused = false
    var isCancelled: Bool { controlLock.lock(); defer { controlLock.unlock() }; return _cancelled }
    var isPaused: Bool { controlLock.lock(); defer { controlLock.unlock() }; return _paused }
    func cancel() { controlLock.lock(); _cancelled = true; controlLock.unlock() }
    func setPaused(_ p: Bool) { controlLock.lock(); _paused = p; controlLock.unlock() }

    /// Serialises access to the parameter buffers between the training loop and preview readers.
    let paramLock = NSLock()

    init(dataset: PreparedDataset, config: TrainingConfig, ctx: MetalContext = .shared) {
        self.ctx = ctx
        self.dataset = dataset
        self.config = config
        compactMoments = config.optimizerPrecision == "compact"
        sorter = GPURadixSort(ctx: ctx)
        tileSorter = GPURadixSort(ctx: ctx)
        scan = GPUScan(ctx: ctx)
        total = ctx.buffer(16)
        stats = ctx.buffer(64)
        residHist = ctx.buffer(256 * 4, label: "residHist")
        outlierCount = ctx.buffer(16, label: "outliers")
        emptyDepth = ctx.buffer(16)
        rng = SplitMix64(seed: UInt64(config.seed))
        var w = (0..<11).map { i -> Float in let d = Float(i - 5); return exp(-d * d / (2 * 1.5 * 1.5)) }
        let s = w.reduce(0, +); w = w.map { $0 / s }
        ssimWindow = w
        sceneExtent = max(dataset.manifest.sceneExtent, 1e-3)
    }

    // MARK: setup

    func prepare(progress: (String) -> Void) throws {
        // No depth sensor in this dataset: predicted depth (Depth Anything V2, fitted to the scene) for the
        // flat-surfaces loss — the Linux worker's depthPriors, on this Mac.
        var priors: [Int: MonoDepth.Map] = [:]
        var cams = dataset.manifest.cameras
        if let ids = config.cameraIds { let s = Set(ids); cams = cams.filter { s.contains($0.id) } }
        #if os(iOS)
        let priorsAllowed = false   // the phone's training budget has no room for the depth model (jetsam)
        #else
        let priorsAllowed = true
        #endif
        if priorsAllowed, config.normalWeight > 0, config.depthPriors == "auto" || config.depthPriors == "on",
           !cams.contains(where: { $0.depth != nil && !($0.holdout ?? false) }) {
            let pts = (dataset.pointCloudURL).flatMap { try? PLYCodec.readPointCloud(url: $0) }?.points ?? []
            do {
                priors = try MonoDepth.priors(dataset: dataset, cameras: cams.filter { !($0.holdout ?? false) }, points: pts,
                                              log: { progress($0) }, progress: { f in progress(String(format: "Predicting depth %.0f %%", f * 100)) })
                progress("Predicted depth for \(priors.count) of \(cams.count) photos (flat-surfaces loss)")
            } catch {
                progress("Predicted depth unavailable (\(error.localizedDescription)); training without it")
            }
        }
        memLog("before images")
        progress("Loading images")
        viewSpecs = try TrainingDataLoader.loadSpecs(dataset: dataset, config: config, ctx: ctx, priors: priors)
        imageStore = ViewImageStore(ctx: ctx)
        memLog("images loaded")
        trainSpecs = viewSpecs.filter { !$0.holdout }
        evalSpecs = viewSpecs.filter { $0.holdout }
        if trainSpecs.isEmpty { trainSpecs = viewSpecs }
        guard !trainSpecs.isEmpty else { throw TrainerError.noViews }
        medianViewGap = Self.medianNearestViewGap(trainSpecs.map { $0.camera }, sceneExtent: sceneExtent)
        transientEnabled = config.transientMasking && medianViewGap <= Double(config.transientMaxViewGap)
        if config.transientMasking && !transientEnabled {
            progress(String(format: "Sparse coverage (photos ~%.0f° apart): not ignoring moving objects, real scenery would be mistaken for them", medianViewGap))
        }
        maxPixels = viewSpecs.map { $0.width * $0.height }.max() ?? 0
        allocPixelBuffers()
        buildFilter3DCams()
        let skyPhotos = trainSpecs.filter { $0.hasSky }.count
        if config.skybox == "on" || (config.skybox == "auto" && skyPhotos > 0) {
            let u = dataset.manifest.upVector
            let up = u.count == 3 ? SIMD3<Float>(u[0], u[1], u[2]) : SIMD3<Float>(0, -1, 0)
            skybox = TrainSkybox(up: up, height: config.skyboxResolution, ctx: ctx)
            progress("Learned skybox \(2 * config.skyboxResolution)×\(config.skyboxResolution) at infinity; \(skyPhotos) photos have a sky mask (splats kept out, weight \(config.skyAlphaWeight))")
        }
        progress("Initialising gaussians")
        let cloud: GaussianCloud
        if let pURL = dataset.pointCloudURL, FileManager.default.fileExists(atPath: pURL.path),
           let pc = try? PLYCodec.readPointCloud(url: pURL), pc.count > 10 {
            cloud = GaussianInitializer.fromPoints(pc, config: config)
        } else {
            let c = dataset.manifest.sceneCenter
            cloud = GaussianInitializer.random(count: config.randomInitCount, center: SIMD3(c[0], c[1], c[2]), extent: sceneExtent, config: config)
        }
        load(config.backgroundShell > 0 ? addBackgroundShell(cloud, count: config.backgroundShell) : cloud)
    }

    /// Far-field shell (config.backgroundShell): splats spread evenly over a sphere 3 scene sizes out, coloured
    /// like the average of the scene. Distant land and sky seen past the edge of the capture get somewhere to
    /// live, instead of being faked by huge hazy splats at the edge or floaters in front of the cameras.
    private func addBackgroundShell(_ g0: GaussianCloud, count n: Int) -> GaussianCloud {
        var g = g0
        let cams = trainSpecs.map { $0.camera.center }
        let centre = cams.isEmpty ? SIMD3<Float>(dataset.manifest.sceneCenter[0], dataset.manifest.sceneCenter[1], dataset.manifest.sceneCenter[2])
            : cams.reduce(SIMD3<Float>(repeating: 0), +) / Float(cams.count)
        let r = 3 * sceneExtent
        var dc = [Float](repeating: 0, count: 3)
        let m = max(g0.count, 1)
        for i in 0..<g0.count { for c in 0..<3 { dc[c] += g0.sh[i * GaussianCloud.shStride + c] } }
        dc = dc.map { $0 / Float(m) }
        let spacing = sqrt(4 * Float.pi * r * r / Float(n))
        let ls = log(spacing * 0.6)
        let golden = Float.pi * (3 - sqrt(5))
        for k in 0..<n {
            let y = 1 - 2 * (Float(k) + 0.5) / Float(n), rad = sqrt(max(0, 1 - y * y)), th = golden * Float(k)
            let p = centre + r * SIMD3(rad * cos(th), y, rad * sin(th))
            g.positions += [p.x, p.y, p.z]
            g.scales += [ls, ls, ls]
            g.rotations += [1, 0, 0, 0]
            g.opacities += [0]                                   // 0.5
            var sh = [Float](repeating: 0, count: GaussianCloud.shStride)
            sh[0] = dc[0]; sh[1] = dc[1]; sh[2] = dc[2]
            g.sh += sh
        }
        return g
    }

    /// Continues an interrupted run: its checkpoint's splats at the step it was saved. Call after `prepare`.
    /// Continues an interrupted run: its checkpoint's splats at the step it was saved, plus optimiser moments and
    /// colour-correction grids from `optimizerURL` when present and matching (ROADMAP Q4). Call after `prepare`.
    func resume(from cloud: GaussianCloud, step s: Int, optimizerURL: URL? = nil) {
        paramLock.lock(); defer { paramLock.unlock() }
        load(cloud)
        step = min(max(0, s), config.iterations)
        if let optimizerURL { _ = loadOptimizerStateUnlocked(from: optimizerURL) }
    }

    /// The current splats and the step they belong to, for a resumable checkpoint.
    func checkpoint() -> (cloud: GaussianCloud, step: Int) {
        paramLock.lock(); defer { paramLock.unlock() }
        return (snapshotUnlocked(), step)
    }

    /// Captures splats, step, and full optimiser/colour-grid state atomically under a single `paramLock`
    /// so `cloud.count` always matches the saved Adam moments even while densification is running (ROADMAP Q4).
    func checkpointWithOptimizer() -> (cloud: GaussianCloud, step: Int, optimizerState: Data) {
        paramLock.lock(); defer { paramLock.unlock() }
        return (snapshotUnlocked(), step, encodeOptimizerStateUnlocked())
    }

    private static let optStateMagic: [UInt8] = Array("SWOPT001".utf8)

    /// Encodes Adam moments, step counters, and appearance/bilateral-grid state (caller holds `paramLock`).
    private func encodeOptimizerStateUnlocked() -> Data {
        var out = Data()
        func appendVal<T>(_ v: T) {
            var x = v
            withUnsafeBytes(of: &x) { out.append(contentsOf: $0) }
        }
        func appendArr<T>(_ a: [T]) {
            a.withUnsafeBytes { out.append(contentsOf: $0) }
        }
        let curStep = Int32(step), curAdam = Int32(adamStep), curN = Int32(n)
        let compactFlag: UInt8 = compactMoments ? 1 : 0
        let hasAp: UInt8 = (config.appearanceCorrection && apParams != nil) ? 1 : 0
        let hasBg: UInt8 = (config.bilateralGrid && bgGrid != nil) ? 1 : 0
        let hasPose: UInt8 = (config.poseRefinement && poseRefiner != nil) ? 1 : 0
        let nv = Int32(viewSpecs.count)
        let bgUpd = Int32(bgUpdates)
        out.append(contentsOf: Self.optStateMagic)
        appendVal(curStep); appendVal(curAdam); appendVal(curN)
        appendVal(compactFlag); appendVal(hasAp); appendVal(hasBg); appendVal(hasPose)
        appendVal(nv); appendVal(bgUpd)
        for k in 0..<5 {
            let ra = Int(curN) * momentRowBytes(k).0, rb = Int(curN) * momentRowBytes(k).1
            if ra > 0 { out.append(m1[k].contents().assumingMemoryBound(to: UInt8.self), count: ra) }
            if rb > 0 { out.append(m2[k].contents().assumingMemoryBound(to: UInt8.self), count: rb) }
        }
        if hasAp == 1 {
            out.append(apParams.contents().assumingMemoryBound(to: UInt8.self), count: Int(nv) * 48)
            appendArr(apM1); appendArr(apM2); appendArr(apSteps.map(Int32.init))
        }
        if hasBg == 1, let bgGrid {
            out.append(bgGrid.contents().assumingMemoryBound(to: UInt8.self), count: Int(nv) * Self.bgSize * 4)
            appendArr(bgM1); appendArr(bgM2); appendArr(bgSteps.map(Int32.init))
        }
        if hasPose == 1, let pr = poseRefiner {
            appendArr(pr.e); appendArr(pr.m); appendArr(pr.v); appendVal(Int32(pr.steps))
        }
        return out
    }

    /// Saves Adam moments, step counters, and appearance/bilateral-grid state atomically alongside a checkpoint PLY
    /// (ROADMAP Q4).
    func saveOptimizerState(to url: URL) throws {
        paramLock.lock()
        let data = encodeOptimizerStateUnlocked()
        paramLock.unlock()
        try Self.writeAtomically(data, to: url)
    }

    static func writeAtomically(_ data: Data, to url: URL) throws {
        let fm = FileManager.default
        let dir = url.deletingLastPathComponent()
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let tmp = dir.appendingPathComponent(".\(url.lastPathComponent).tmp-\(UUID().uuidString.prefix(8))")
        var ok = false
        defer { if !ok { try? fm.removeItem(at: tmp) } }
        try data.write(to: tmp, options: [])
        if fm.fileExists(atPath: url.path) { _ = try fm.replaceItemAt(url, withItemAt: tmp) }
        else { try fm.moveItem(at: tmp, to: url) }
        ok = true
    }

    /// Restores saved Adam moments and colour-correction grids when they match the current splat count, precision
    /// and view count. Returns true if restored, false if absent or incompatible (leaving fresh zero moments).
    private func loadOptimizerStateUnlocked(from url: URL) -> Bool {
        guard let data = try? Data(contentsOf: url, options: .mappedIfSafe), data.count >= 32 else { return false }
        return data.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            var off = 0
            func need(_ bytes: Int) -> Bool { off + bytes <= raw.count }
            guard need(8), memcmp(base, Self.optStateMagic, 8) == 0 else { return false }
            off += 8
            func readVal<T>(_ type: T.Type) -> T? {
                let sz = MemoryLayout<T>.size
                guard need(sz) else { return nil }
                let v = base.advanced(by: off).loadUnaligned(as: T.self)
                off += sz
                return v
            }
            guard let savedStep = readVal(Int32.self), let savedAdam = readVal(Int32.self), let savedN = readVal(Int32.self),
                  let savedCompact = readVal(UInt8.self), let hasAp = readVal(UInt8.self), let hasBg = readVal(UInt8.self),
                  let hasPose = readVal(UInt8.self), let savedNV = readVal(Int32.self), let savedBgUpd = readVal(Int32.self) else { return false }
            guard Int(savedN) == n, (savedCompact != 0) == compactMoments, Int(savedNV) == viewSpecs.count else { return false }
            _ = savedStep
            // Verify total remaining size before mutating GPU buffers.
            var expected = 0
            for k in 0..<5 { expected += n * (momentRowBytes(k).0 + momentRowBytes(k).1) }
            if hasAp == 1 { expected += Int(savedNV) * (48 + 48 + 48 + 4) }
            if hasBg == 1 { expected += Int(savedNV) * (Self.bgSize * 4 * 3 + 4) }
            if hasPose == 1 { expected += Int(savedNV) * 9 * 8 * 3 + 4 }
            guard need(expected) else { return false }
            for k in 0..<5 {
                let ra = n * momentRowBytes(k).0, rb = n * momentRowBytes(k).1
                if ra > 0 { memcpy(m1[k].contents(), base.advanced(by: off), ra); off += ra }
                if rb > 0 { memcpy(m2[k].contents(), base.advanced(by: off), rb); off += rb }
            }
            if hasAp == 1 {
                let nv = Int(savedNV)
                let pBytes = nv * 48
                if config.appearanceCorrection, apParams != nil {
                    memcpy(apParams.contents(), base.advanced(by: off), pBytes); off += pBytes
                    apM1.withUnsafeMutableBytes { memcpy($0.baseAddress!, base.advanced(by: off), pBytes) }; off += pBytes
                    apM2.withUnsafeMutableBytes { memcpy($0.baseAddress!, base.advanced(by: off), pBytes) }; off += pBytes
                    var st = [Int32](repeating: 0, count: nv)
                    st.withUnsafeMutableBytes { memcpy($0.baseAddress!, base.advanced(by: off), nv * 4) }; off += nv * 4
                    apSteps = st.map(Int.init)
                } else { off += pBytes * 3 + nv * 4 }
            }
            if hasBg == 1 {
                let nv = Int(savedNV)
                let gBytes = nv * Self.bgSize * 4
                if config.bilateralGrid, let bgGrid {
                    memcpy(bgGrid.contents(), base.advanced(by: off), gBytes); off += gBytes
                    bgM1.withUnsafeMutableBytes { memcpy($0.baseAddress!, base.advanced(by: off), gBytes) }; off += gBytes
                    bgM2.withUnsafeMutableBytes { memcpy($0.baseAddress!, base.advanced(by: off), gBytes) }; off += gBytes
                    var st = [Int32](repeating: 0, count: nv)
                    st.withUnsafeMutableBytes { memcpy($0.baseAddress!, base.advanced(by: off), nv * 4) }; off += nv * 4
                    bgSteps = st.map(Int.init)
                    bgUpdates = Int(savedBgUpd)
                } else { off += gBytes * 3 + nv * 4 }
            }
            if hasPose == 1 {
                let nv = Int(savedNV)
                let pBytes = nv * 9 * 8
                if config.poseRefinement, var pr = poseRefiner {
                    pr.e.withUnsafeMutableBytes { memcpy($0.baseAddress!, base.advanced(by: off), pBytes) }; off += pBytes
                    pr.m.withUnsafeMutableBytes { memcpy($0.baseAddress!, base.advanced(by: off), pBytes) }; off += pBytes
                    pr.v.withUnsafeMutableBytes { memcpy($0.baseAddress!, base.advanced(by: off), pBytes) }; off += pBytes
                    pr.steps = Int(base.advanced(by: off).loadUnaligned(as: Int32.self)); off += 4
                    poseRefiner = pr
                } else { off += pBytes * 3 + 4 }
            }
            adamStep = max(0, Int(savedAdam))
            return true
        }
    }

    /// Replaces all parameters (also used to resume from a checkpoint).
    func load(_ cloud: GaussianCloud) {
        n = cloud.count
        allocGaussianBuffers(max(n, 1))
        let arrays = [cloud.positions, cloud.scales, cloud.rotations, cloud.opacities, cloud.sh]
        for k in 0..<5 {
            arrays[k].withUnsafeBytes { src in memcpy(params[k].contents(), src.baseAddress!, src.count) }
            memset(m1[k].contents(), 0, m1[k].length); memset(m2[k].contents(), 0, m2[k].length)
        }
        memset(alive.contents(), 1, max(n, 1))
        memset(gradStats.contents(), 0, gradStats.length)
        // Resuming a run that learns a skybox: continue from the saved panorama.
        if skybox != nil, let s = cloud.skybox, let t = TrainSkybox(s, ctx: ctx) { skybox = t }
        if config.filter3D { updateFilter3D() }
    }

    private struct Filter3DCam { var r0, r1, r2, bounds: SIMD4<Float> }

    private func buildFilter3DCams() {
        guard config.filter3D, !trainSpecs.isEmpty else { filter3dCams = nil; filter3dCamCount = 0; return }
        var cams: [Filter3DCam] = []
        cams.reserveCapacity(trainSpecs.count)
        for v in trainSpecs {
            let w2c = v.worldToCam
            func row(_ r: Int) -> SIMD4<Float> { SIMD4(w2c[0][r], w2c[1][r], w2c[2][r], w2c[3][r]) }
            let c = v.camera
            let limx = 1.15 * 0.5 * Float(v.width) / max(c.fx, 1)
            let limy = 1.15 * 0.5 * Float(v.height) / max(c.fy, 1)
            cams.append(Filter3DCam(r0: row(0), r1: row(1), r2: row(2), bounds: SIMD4(limx, limy, min(c.fx, c.fy), 0)))
        }
        filter3dCams = ctx.device.makeBuffer(bytes: cams, length: MemoryLayout<Filter3DCam>.stride * cams.count, options: .storageModeShared)
        filter3dCamCount = UInt32(cams.count)
    }

    /// Recomputes each splat's 3D smoothing variance s_f² = 0.2 / max(f / z)² across all training cameras.
    private func updateFilter3D() {
        guard config.filter3D, let camBuf = filter3dCams, filter3dCamCount > 0, n > 0 else { return }
        var nc = filter3dCamCount, nn = UInt32(n), fv: Float = 0.2
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setBuffer(params[0], offset: 0, index: 0)
        enc.setBuffer(camBuf, offset: 0, index: 1)
        enc.setBytes(&nc, length: 4, index: 2)
        enc.setBytes(&nn, length: 4, index: 3)
        enc.setBytes(&fv, length: 4, index: 4)
        enc.setBuffer(filter3dBuf, offset: 0, index: 5)
        enc.dispatch1D(ctx.pipeline("compute_filter3d"), count: n)
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    }

    /// Uses the skybox saved with `g` (or none) as the background, e.g. to evaluate a splat loaded from a file.
    private func useSkybox(of g: GaussianCloud) {
        skybox = g.skybox.flatMap { TrainSkybox($0, ctx: ctx) }
    }

    /// Encodes pred += T_final · sky(dir) (the raster ran with a black background).
    private func encodeSkyComposite(_ enc: MTLComputeCommandEncoder, v: TrainView, worldToCam: simd_float4x4? = nil, rp: inout RasterParams) {
        guard let skybox else { return }
        var sp = skybox.params(for: v, worldToCam: worldToCam, penalty: 0)
        enc.setBuffer(img, offset: 0, index: 0); enc.setBuffer(finalT, offset: 0, index: 1)
        enc.setBuffer(skybox.tex, offset: 0, index: 2)
        enc.setBytes(&sp, length: MemoryLayout<SkyParams>.stride, index: 3)
        enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 4)
        dispatch2D(enc, "sky_composite", v.width, v.height)
        enc.memoryBarrier(scope: .buffers)
    }

    private func allocGaussianBuffers(_ count: Int) {
        let cap = Int(Double(count) * 1.1) + 1024
        func mk(_ bytes: Int, _ l: String) -> MTLBuffer { ctx.buffer(bytes, label: l) }
        params = Self.widths.enumerated().map { mk(cap * $0.element * 4, "param\($0.offset)") }
        grads = Self.widths.enumerated().map { mk(cap * $0.element * 4, "grad\($0.offset)") }
        m1 = (0..<5).map { mk(cap * momentRowBytes($0).0, "adamM\($0)") }
        m2 = (0..<5).map { mk(cap * momentRowBytes($0).1, "adamV\($0)") }
        alive = mk(cap, "alive")
        gradStats = mk(cap * 12, "gradStats")
        p2d = mk(cap * 8, "p2d"); conicO = mk(cap * 16, "conicO"); rgbd = mk(cap * 16, "rgbd")
        rects = mk(cap * 16, "rects"); tilesTouched = mk(cap * 4, "tiles"); depthKeys = mk(cap * 4, "dkeys")
        sortVals = mk(cap * 4, "svals"); counts = mk(cap * 4, "counts"); offsets = mk(cap * 4, "offsets")
        acc = mk(cap * 48, "acc")
        filter3dBuf = mk(cap * 4, "filter3d")
        memset(filter3dBuf.contents(), 0, cap * 4)
        capacity = cap
    }

    /// Bytes per splat of capacity held in per-splat buffers (parameters, gradients, Adam state, scratch).
    func perSplatBufferBytes() -> (total: Int, moments: Int) {
        guard capacity > 0 else { return (0, 0) }
        let moments = (m1 + m2).reduce(0) { $0 + $1.length }
        var all = (params + grads).reduce(moments) { $0 + $1.length }
        for b in [alive, gradStats, p2d, conicO, rgbd, rects, tilesTouched, depthKeys, sortVals, counts, offsets, acc] as [MTLBuffer?] {
            all += b?.length ?? 0
        }
        return (all / capacity, moments / capacity)
    }

    private func allocPixelBuffers() {
        let hw = maxPixels
        var tiles = 1
        for v in viewSpecs {
            let tx: Int = (v.width + 15) / 16, ty: Int = (v.height + 15) / 16
            tiles = max(tiles, tx * ty)
        }
        ranges = ctx.buffer(tiles * 8, label: "ranges")
        img = ctx.buffer(hw * 16, label: "img"); finalT = ctx.buffer(hw * 4, label: "finalT")
        nContrib = ctx.buffer(hw * 4, label: "nContrib"); gradImg = ctx.buffer(hw * 16, label: "gradImg")
        planes = ctx.buffer(hw * 15 * 4, label: "planes"); tmp = ctx.buffer(hw * 15 * 4, label: "tmp")
        resid = ctx.buffer(hw * 4, label: "resid"); weights = ctx.buffer(hw * 4, label: "weights")
        mu = ctx.buffer(hw * 15 * 4, label: "mu"); dmaps = ctx.buffer(hw * 9 * 4, label: "dmaps")
        rawImg = ctx.buffer(hw * 12, label: "rawImg"); apGrad = ctx.buffer(64, label: "apGrad")
        poseAcc = ctx.buffer(Self.poseStripes * 16 * 4, label: "poseAcc")
        skyDT = ctx.buffer(hw * 4, label: "skyDT")
        if config.poseRefinement {
            poseRefiner = PoseRefiner(viewCount: viewSpecs.count, lr: Double(config.poseRefinementLR), reg: Double(config.poseRefinementReg))
        }
        if config.appearanceCorrection || config.bilateralGrid, Self.exposureLocked(viewSpecs.map(\.camera)) {
            // Locked exposure (SplatWork Capture): nothing to correct, and the extra freedom costs held-out quality
            // (bedroom, 8k: 21.20 dB with correction, 22.21 dB without) and drifts colours too bright.
            // The local colour grid is covered too, as in the gsplat and Vulkan trainers, which train these
            // captures with no correction at all (ROADMAP Q7, Q11: +0.55 to +0.65 dB on views from a new height).
            config.appearanceCorrection = false
            config.bilateralGrid = false
            appearanceAutoOff = true
        }
        // Local colour correction replaces the global per-photo one (it can express everything that does).
        if config.bilateralGrid { config.appearanceCorrection = false }
        setupAppearance()
        if config.bilateralGrid { setupBilagrid() }
    }

    // MARK: local colour correction (bilateral grid) — same model as the Linux worker

    static let bgSize = 12 * 8 * 16 * 16
    private var bgGrid: MTLBuffer?, bgGrad: MTLBuffer?
    private var bgM1: [Float] = [], bgM2: [Float] = [], bgSteps: [Int] = []
    private var bgUpdates = 0

    private func setupBilagrid() {
        let nv = viewSpecs.count, G = Self.bgSize, cell = 8 * 16 * 16
        let buf = ctx.buffer(max(nv, 1) * G * 4, label: "bilagrid")
        let p = buf.contents().bindMemory(to: Float.self, capacity: nv * G)
        memset(buf.contents(), 0, nv * G * 4)
        for v in 0..<nv { for k in [0, 5, 10] { for c in 0..<cell { p[v * G + k * cell + c] = 1 } } }   // A = I, b = 0
        bgGrid = buf
        bgGrad = ctx.buffer(G * 4, label: "bilagrid grad")
        bgM1 = [Float](repeating: 0, count: nv * G); bgM2 = bgM1; bgSteps = [Int](repeating: 0, count: nv)
    }

    /// Adam on one photo's grid (lr 2e-3, as on the worker) with a total-variation smoothness term (weight 10),
    /// after the GPU summed its gradient. Every 50 updates the average grid over all photos is reset to "no change",
    /// so the splats keep the average lighting and exports need nothing baked in.
    private func updateBilagrid(view vi: Int) {
        guard let bgGrid, let bgGrad else { return }
        let G = Self.bgSize, W = 16, H = 16, D = 8
        let g = bgGrad.contents().bindMemory(to: Float.self, capacity: G)
        let p = bgGrid.contents().bindMemory(to: Float.self, capacity: viewSpecs.count * G).advanced(by: vi * G)
        var grad = [Float](repeating: 0, count: G)
        for i in 0..<G { grad[i] = g[i].isFinite ? g[i] : 0 }
        // TV: weight · Σ_dims mean((g[i+1] − g[i])²)
        let tvW: Float = 10
        for (stride, len) in [(1, W), (W, H), (W * H, D)] {
            let pairs = Float(G / len * (len - 1))
            let s = 2 * tvW / pairs
            for i in 0..<G {
                let pos = (i / stride) % len
                guard pos + 1 < len else { continue }
                let d = p[i + stride] - p[i]
                grad[i + stride] += s * d; grad[i] -= s * d
            }
        }
        bgSteps[vi] += 1
        let t = Float(bgSteps[vi]), lr: Float = 2e-3
        let bc1 = 1 - pow(Float(0.9), t), bc2 = 1 - pow(Float(0.999), t)
        let base = vi * G
        for i in 0..<G {
            let gi = grad[i]
            bgM1[base + i] = 0.9 * bgM1[base + i] + 0.1 * gi
            bgM2[base + i] = 0.999 * bgM2[base + i] + 0.001 * gi * gi
            p[i] -= lr * (bgM1[base + i] / bc1) / (sqrt(bgM2[base + i] / bc2) + 1e-15)
        }
        bgUpdates += 1
        if bgUpdates % 50 == 0 { pinBilagridMean() }
    }

    private func pinBilagridMean() {
        guard let bgGrid else { return }
        let G = Self.bgSize, cell = 8 * 16 * 16
        let train = viewSpecs.indices.filter { !viewSpecs[$0].holdout }
        guard !train.isEmpty else { return }
        let p = bgGrid.contents().bindMemory(to: Float.self, capacity: viewSpecs.count * G)
        var mean = [Float](repeating: 0, count: G)
        for v in train { for i in 0..<G { mean[i] += p[v * G + i] } }
        let inv = 1 / Float(train.count)
        for i in 0..<G {
            let ident: Float = [0, 5, 10].contains(i / cell) ? 1 : 0
            mean[i] = mean[i] * inv - ident
        }
        for v in train { for i in 0..<G { p[v * G + i] -= mean[i] } }
    }

    // MARK: colour-correction safeguard

    /// The per-photo correction is meant for small exposure / white-balance / shadow differences. When the scene
    /// can't fit the photos (a wrong camera solve), it can end up supplying the colour itself: the splats lose their
    /// own colour and each photo is painted by its correction (the Drone sample: held-out PSNR fell from 14.9 to
    /// 9.3 dB while training PSNR held, 79 % of splats dead, base colours black, a green cast in the viewer).
    /// At each evaluation a few training photos are rendered *without* the correction. When that score falls more
    /// than 3 dB below its best twice running, or the render is far darker than the photos, every grid is reset to
    /// "no change"; the second time, the correction is turned off for the rest of the run. (Comparing training PSNR
    /// with the corrected loss was tried first and fired on healthy runs: the two aren't measured alike.)
    private var ccResets = 0, ccStrikes = 0, ccBest: Float = -.infinity
    private(set) var colourNote: String?

    static let ccDarkRatio: Double = 0.6, ccDropDB: Float = 3, ccWarmup = 4000

    /// Uncorrected render of a few training views against the photos: brightness ratio (masked-in pixels) and PSNR.
    func uncorrectedCheck() throws -> (brightness: Double, psnr: Float)? {
        guard !trainSpecs.isEmpty else { return nil }
        let every = max(1, trainSpecs.count / 8)
        let sample = Swift.stride(from: 0, to: trainSpecs.count, by: every).prefix(8).map { trainSpecs[$0] }
        imageStore.prefetch(sample.prefix(4).map { ($0, 1) })
        var lumR: Double = 0, lumT: Double = 0, psum: Float = 0, c = 0
        for (idx, spec) in sample.enumerated() {
            if idx + 1 < sample.count { imageStore.prefetch(sample[(idx + 1)..<min(sample.count, idx + 4)].map { ($0, 1) }) }
            try autoreleasepool {
                try imageStore.withView(spec) { v in
                    guard let r = try render(view: v) else { return }
                    psum += r.mse > 0 ? -10 * log10(r.mse) : 99; c += 1
                    let px = v.width * v.height, ch = max(3, r.pixels.count / max(px, 1))
                    let t = v.target.contents().bindMemory(to: UInt8.self, capacity: px * 4)
                    for i in Swift.stride(from: 0, to: px, by: 7) where t[i * 4 + 3] > 127 {
                        lumR += Double(r.pixels[i * ch]) + Double(r.pixels[i * ch + 1]) + Double(r.pixels[i * ch + 2])
                        lumT += Double(t[i * 4]) + Double(t[i * 4 + 1]) + Double(t[i * 4 + 2])
                    }
                }
            }
        }
        guard c > 0, lumT > 0 else { return nil }
        return (lumR / lumT, psum / Float(c))
    }
    func uncorrectedBrightness() throws -> Double? { try uncorrectedCheck()?.brightness }

    private func guardColourCorrection() throws {
        guard config.bilateralGrid, bgGrid != nil, step >= Self.ccWarmup, let chk = try uncorrectedCheck() else { return }
        if ProcessInfo.processInfo.environment["SPLAT_CC_LOG"] != nil {
            fputs(String(format: "colour check step %d: uncorrected brightness %.2f, PSNR %.2f dB (best %.2f)\n", step, chk.brightness, chk.psnr, ccBest), stderr)
        }
        let dark = chk.brightness < Self.ccDarkRatio
        let drop = ccBest - chk.psnr
        let dropped = drop > Self.ccDropDB
        ccBest = max(ccBest, chk.psnr)
        ccStrikes = dropped ? ccStrikes + 1 : 0
        guard dark || ccStrikes >= 2 else { return }
        ccStrikes = 0; ccResets += 1; ccBest = -.infinity
        let why = dark ? String(format: "without it the splats render %.0f %% as bright as the photos", 100 * chk.brightness)
                       : String(format: "without it the photos score %.1f dB below their best", drop)
        if ccResets >= 2 {
            config.bilateralGrid = false
            colourNote = "Per-photo colour correction turned off at step \(step): it was taking over the scene's colour (\(why)). This usually means the cameras don't fit the photos — check the camera solve."
        } else {
            resetBilagrid()
            colourNote = "Per-photo colour correction reset at step \(step): it was taking over the scene's colour (\(why))."
        }
        fputs((colourNote ?? "") + "\n", stderr)
    }

    private func resetBilagrid() {
        guard let bgGrid else { return }
        let nv = viewSpecs.count, G = Self.bgSize, cell = 8 * 16 * 16
        let p = bgGrid.contents().bindMemory(to: Float.self, capacity: nv * G)
        memset(bgGrid.contents(), 0, nv * G * 4)
        for v in 0..<nv { for k in [0, 5, 10] { for c in 0..<cell { p[v * G + k * cell + c] = 1 } } }
        bgM1 = [Float](repeating: 0, count: nv * G); bgM2 = bgM1; bgSteps = [Int](repeating: 0, count: nv)
    }

    /// Identity correction per view, scaled by recorded exposure when available:
    /// photo ≈ gain · render with gain = (E_i / E_median)^(1/2.2) (sRGB-ish), clamped to [1/3, 3].
    /// Every photo has a recorded exposure and they're all within 10 % of each other.
    static func exposureLocked(_ cams: [DatasetCamera]) -> Bool {
        let e = cams.map { $0.exposure ?? 0 }
        guard !e.isEmpty, let lo = e.min(), let hi = e.max(), lo > 0 else { return false }
        return hi / lo <= 1.1
    }

    private func setupAppearance() {
        let nv = viewSpecs.count
        apParams = ctx.buffer(max(nv, 1) * 48, label: "appearance")
        apM1 = Array(repeating: 0, count: nv * 12); apM2 = apM1; apSteps = Array(repeating: 0, count: nv)
        let exps = viewSpecs.compactMap { $0.camera.exposure }.filter { $0 > 0 }.sorted()
        let ref = exps.isEmpty ? nil : exps[exps.count / 2]
        let p = apParams.contents().bindMemory(to: Float.self, capacity: nv * 12)
        for (i, v) in viewSpecs.enumerated() {
            var gain: Float = 1
            if let ref, let e = v.camera.exposure, e > 0 { gain = min(3, max(1.0 / 3, Float(pow(e / ref, 1 / 2.2)))) }
            let base = i * 12
            for k in 0..<12 { p[base + k] = 0 }
            p[base + 0] = gain; p[base + 4] = gain; p[base + 8] = gain
        }
        apInit = (0..<nv * 12).map { p[$0] }
        apHoldout = ctx.buffer(48, label: "appearance holdout")
    }

    /// The average per-photo colour correction with each photo's exposure seed divided out (row-major 3×3 +
    /// offset), or nil when appearance correction is off. Splat colours and the corrections share an overall
    /// level that training can't pin down (brighter splats + darker corrections fit equally well); over 30k steps
    /// that drifted the bedroom splat 10–30 levels too bright. Exports bake this average in, and held-out views
    /// are rendered with it, so the splat looks like a typical photo of the capture.
    func meanAppearance() -> [Float]? {
        guard config.appearanceCorrection, let apParams, !viewSpecs.isEmpty, apInit.count == viewSpecs.count * 12 else { return nil }
        let p = apParams.contents().bindMemory(to: Float.self, capacity: viewSpecs.count * 12)
        var m = [Float](repeating: 0, count: 12)
        for i in viewSpecs.indices {
            let g = max(apInit[i * 12], 1e-3)   // exposure seed gain (diagonal)
            for k in 0..<12 { m[k] += p[i * 12 + k] / g }
        }
        return m.map { $0 / Float(viewSpecs.count) }
    }

    /// Adam on one view's 12 correction parameters, after the GPU has reduced their gradient.
    private func updateAppearance(view i: Int) {
        let g = apGrad.contents().bindMemory(to: Float.self, capacity: 12)
        let p = apParams.contents().bindMemory(to: Float.self, capacity: viewSpecs.count * 12)
        if (0..<12).contains(where: { !g[$0].isFinite }) {
            if Self.debugAppearance {
                let pr = (0..<12).map { String(format: "%.3f", p[i * 12 + $0]) }.joined(separator: " ")
                print("non-finite appearance grad view \(i) step \(step) params [\(pr)] grad \((0..<12).map { g[$0] })")
            }
            return
        }
        apSteps[i] += 1
        let t = Float(apSteps[i]), lr = config.appearanceLR, reg = config.appearanceReg
        let bc1 = 1 - pow(Float(0.9), t), bc2 = 1 - pow(Float(0.999), t)
        for k in 0..<12 {
            let j = i * 12 + k
            let gk = g[k] + reg * (p[j] - apInit[j])   // pulled towards the exposure-seeded start
            apM1[j] = 0.9 * apM1[j] + 0.1 * gk
            apM2[j] = 0.999 * apM2[j] + 0.001 * gk * gk
            p[j] -= lr * (apM1[j] / bc1) / (sqrt(apM2[j] / bc2) + 1e-8)
        }
        if Self.debugAppearance, step % 250 == 0 {
            let row = (0..<12).map { String(format: "%.3f", p[i * 12 + $0]) }.joined(separator: " ")
            let gr = (0..<12).map { String(format: "%.1e", g[$0]) }.joined(separator: " ")
            print("appearance view \(i) step \(step): [\(row)]  grad [\(gr)]")
        }
    }
    static let debugAppearance = ProcessInfo.processInfo.environment["SPLAT_DEBUG_APPEARANCE"] != nil

    /// The learned correction of each photo (row-major 3×3 + offset), e.g. for inspection.
    var appearanceCorrections: [[Float]] {
        guard let apParams else { return [] }
        let p = apParams.contents().bindMemory(to: Float.self, capacity: viewSpecs.count * 12)
        return (0..<viewSpecs.count).map { i in (0..<12).map { p[i * 12 + $0] } }
    }

    // MARK: per-view helpers

    private func uniforms(forCamera c: DatasetCamera, worldToCam: simd_float4x4, width: Int, height: Int, shDegree: Int) -> CameraUniforms {
        var u = CameraUniforms.make(worldToCam: worldToCam, intr: SIMD4(c.fx, c.fy, c.cx, c.cy), width: width, height: height, count: n, shDegree: shDegree)
        u.flags = (config.antialiased ? 1 : 0) | (config.filter3D ? 4 : 0)
        u.misc = SIMD4(1.0 / 255.0, 0, 0.3, 0)
        return u
    }

    private func uniforms(for v: TrainView, shDegree: Int) -> CameraUniforms {
        uniforms(forCamera: v.camera, worldToCam: v.worldToCam, width: v.width, height: v.height, shDegree: shDegree)
    }

    private func rasterParams(width: Int, height: Int, hasDepth: Bool, bg: SIMD3<Float>) -> RasterParams {
        var rp = RasterParams()
        rp.width = UInt32(width); rp.height = UInt32(height)
        rp.tilesX = UInt32((width + 15) / 16); rp.tilesY = UInt32((height + 15) / 16)
        rp.bg = SIMD4(bg, 0)
        rp.absGrad = config.absGrad && config.strategy == .adaptive ? 1 : 0
        rp.hasDepth = hasDepth ? 1 : 0
        rp.numGaussians = UInt32(n)
        rp.step = UInt32(step)
        rp.ssimWeight = config.ssimWeight
        rp.depthWeight = config.depthWeight
        rp.invNumPixels = 1 / Float(width * height)
        rp.pad = config.depthEdgeAware ? 1 : 0   // edge-aware depth flag (loss_grad)
        return rp
    }

    private func rasterParams(for v: TrainView, bg: SIMD3<Float>) -> RasterParams {
        rasterParams(width: v.width, height: v.height, hasDepth: v.depth != nil && config.depthWeight > 0 && !v.depthPredicted, bg: bg)
    }

    private var activeSHDegree: Int { min(config.shDegree, step / max(config.shDegreeInterval, 1)) }

    /// Forward pass up to rasterisation. Returns false if nothing is visible.
    private func encodeForward(u: inout CameraUniforms, rp: inout RasterParams) throws -> Bool {
        // Phase 1: preprocess + depth sort + count scan (needs CPU readback of the total).
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setBuffer(params[0], offset: 0, index: 0); enc.setBuffer(params[1], offset: 0, index: 1)
        enc.setBuffer(params[2], offset: 0, index: 2); enc.setBuffer(params[3], offset: 0, index: 3)
        enc.setBuffer(params[4], offset: 0, index: 4)
        enc.setBytes(&u, length: MemoryLayout<CameraUniforms>.stride, index: 5)
        enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 6)
        enc.setBuffer(p2d, offset: 0, index: 7); enc.setBuffer(conicO, offset: 0, index: 8)
        enc.setBuffer(rgbd, offset: 0, index: 9); enc.setBuffer(rects, offset: 0, index: 10)
        enc.setBuffer(tilesTouched, offset: 0, index: 11); enc.setBuffer(depthKeys, offset: 0, index: 12)
        enc.setBuffer(sortVals, offset: 0, index: 13); enc.setBuffer(alive, offset: 0, index: 14)
        enc.setBuffer(filter3dBuf, offset: 0, index: 15)
        enc.dispatch1D(ctx.pipeline("train_preprocess"), count: n)
        enc.memoryBarrier(scope: .buffers)
        sorter.encode(enc, keys: depthKeys, vals: sortVals, count: n, bits: 32)
        enc.setBuffer(sortVals, offset: 0, index: 0); enc.setBuffer(tilesTouched, offset: 0, index: 1)
        enc.setBuffer(counts, offset: 0, index: 2); enc.set(UInt32(n), 3)
        enc.dispatch1D(ctx.pipeline("gather_counts"), count: n)
        enc.memoryBarrier(scope: .buffers)
        scan.encode(enc, input: counts, output: offsets, count: n)
        enc.memoryBarrier(scope: .buffers)
        enc.setBuffer(offsets, offset: 0, index: 0); enc.setBuffer(counts, offset: 0, index: 1)
        enc.setBuffer(total, offset: 0, index: 2); enc.set(UInt32(n), 3)
        enc.dispatch1D(ctx.pipeline("total_count"), count: 1)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { throw TrainerError.outOfMemory(e.localizedDescription) }
        let m = Int(total.contents().load(as: UInt32.self))
        guard m > 0 else { return false }
        if m > tileCapacity {
            let cap = Int(Double(m) * 1.3) + 4096
            tileKeys = ctx.buffer(cap * 4, label: "tileKeys"); tileVals = ctx.buffer(cap * 4, label: "tileVals")
            tileCapacity = cap
        }
        tileCount = m
        return true
    }
    private var tileCount = 0

    private func encodeRaster(_ enc: MTLComputeCommandEncoder, rp: inout RasterParams, peak: MTLBuffer? = nil) {
        let m = tileCount
        let numTiles = Int(rp.tilesX * rp.tilesY)
        enc.setBuffer(sortVals, offset: 0, index: 0); enc.setBuffer(offsets, offset: 0, index: 1)
        enc.setBuffer(rects, offset: 0, index: 2); enc.setBuffer(tileKeys!, offset: 0, index: 3)
        enc.setBuffer(tileVals!, offset: 0, index: 4)
        enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 5)
        enc.set(UInt32(n), 6)
        enc.dispatch1D(ctx.pipeline("duplicate_keys"), count: n)
        enc.memoryBarrier(scope: .buffers)
        tileSorter.encode(enc, keys: tileKeys!, vals: tileVals!, count: m, bits: numTiles > 65536 ? 32 : 16)
        enc.setBuffer(ranges, offset: 0, index: 0); enc.set(UInt32(numTiles * 2), 1); enc.set(UInt32(0), 2)
        enc.dispatch1D(ctx.pipeline("fill_uint"), count: numTiles * 2)
        enc.memoryBarrier(scope: .buffers)
        enc.setBuffer(tileKeys!, offset: 0, index: 0); enc.setBuffer(ranges, offset: 0, index: 1); enc.set(UInt32(m), 2)
        enc.dispatch1D(ctx.pipeline("tile_ranges"), count: m)
        enc.memoryBarrier(scope: .buffers)
        enc.setComputePipelineState(ctx.pipeline(peak == nil ? "rasterize_forward" : "rasterize_peak"))
        enc.setBuffer(ranges, offset: 0, index: 0); enc.setBuffer(tileVals!, offset: 0, index: 1)
        enc.setBuffer(p2d, offset: 0, index: 2); enc.setBuffer(conicO, offset: 0, index: 3)
        if let peak { enc.setBuffer(peak, offset: 0, index: 9) }
        enc.setBuffer(rgbd, offset: 0, index: 4)
        enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 5)
        enc.setBuffer(img, offset: 0, index: 6); enc.setBuffer(finalT, offset: 0, index: 7)
        enc.setBuffer(nContrib, offset: 0, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: Int(rp.tilesX), height: Int(rp.tilesY), depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.memoryBarrier(scope: .buffers)
    }

    private func dispatch2D(_ enc: MTLComputeCommandEncoder, _ name: String, _ w: Int, _ h: Int, _ d: Int = 1) {
        let pso = ctx.pipeline(name)
        enc.setComputePipelineState(pso)
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: d), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
    }

    private func encodeBlur(_ enc: MTLComputeCommandEncoder, src: MTLBuffer, dst: MTLBuffer, planesCount: Int, rp: inout RasterParams, w: Int, h: Int) {
        var win = ssimWindow
        enc.setBuffer(src, offset: 0, index: 0); enc.setBuffer(tmp, offset: 0, index: 1)
        enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 2)
        enc.setBytes(&win, length: 44, index: 3)
        dispatch2D(enc, "blur_h", w, h, planesCount)
        enc.memoryBarrier(scope: .buffers)
        enc.setBuffer(tmp, offset: 0, index: 0); enc.setBuffer(dst, offset: 0, index: 1)
        dispatch2D(enc, "blur_v", w, h, planesCount)
        enc.memoryBarrier(scope: .buffers)
    }

    private func encodeLoss(_ enc: MTLComputeCommandEncoder, v: TrainView, rp: inout RasterParams) {
        let w = v.width, h = v.height
        enc.setBuffer(stats, offset: 0, index: 0); enc.set(UInt32(16), 1)
        enc.dispatch1D(ctx.pipeline("zero_float"), count: 16)
        enc.setBuffer(img, offset: 0, index: 0); enc.setBuffer(v.target, offset: 0, index: 1)
        enc.setBuffer(planes, offset: 0, index: 2)
        enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 3)
        dispatch2D(enc, "ssim_prep", w, h)
        enc.memoryBarrier(scope: .buffers)
        encodeBlur(enc, src: planes, dst: mu, planesCount: 15, rp: &rp, w: w, h: h)
        enc.setBuffer(mu, offset: 0, index: 0); enc.setBuffer(dmaps, offset: 0, index: 1)
        enc.setBuffer(stats, offset: 0, index: 2)
        enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 3)
        enc.setBuffer(planes, offset: 0, index: 4)
        dispatch2D(enc, "ssim_terms", w, h)
        enc.memoryBarrier(scope: .buffers)
    }

    private func encodeLossGrad(_ enc: MTLComputeCommandEncoder, v: TrainView, rp: inout RasterParams) {
        let w = v.width, h = v.height
        encodeBlur(enc, src: dmaps, dst: mu, planesCount: 9, rp: &rp, w: w, h: h)
        enc.setBuffer(planes, offset: 0, index: 0); enc.setBuffer(mu, offset: 0, index: 1)
        enc.setBuffer(img, offset: 0, index: 2); enc.setBuffer(gradImg, offset: 0, index: 3)
        enc.setBuffer(v.depth ?? emptyDepth, offset: 0, index: 4)
        var ds = v.depthSize
        enc.setBytes(&ds, length: 8, index: 5)
        enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 6)
        enc.setBuffer(v.target, offset: 0, index: 7)
        enc.setBuffer(stats, offset: 0, index: 8)
        dispatch2D(enc, "loss_grad", w, h)
        enc.memoryBarrier(scope: .buffers)
    }

    /// Depth-normal consistency against the view's sensor depth (config.normalWeight, from config.normalStart).
    private func encodeNormalLoss(_ enc: MTLComputeCommandEncoder, v: TrainView, rp: inout RasterParams) {
        guard config.normalWeight > 0, step >= config.normalStart, let depth = v.depth else { return }
        let w = v.width, h = v.height
        if normalBuf == nil || normalBuf!.length < w * h * 16 { normalBuf = ctx.buffer(w * h * 16, label: "normal grads") }
        var r = rp; r.normalWeight = config.normalWeight
        var K = SIMD4<Float>(v.camera.fx, v.camera.fy, v.camera.cx, v.camera.cy)
        var ds = v.depthSize
        enc.setBuffer(img, offset: 0, index: 0); enc.setBuffer(finalT, offset: 0, index: 1)
        enc.setBuffer(depth, offset: 0, index: 2); enc.setBytes(&ds, length: 8, index: 3)
        enc.setBytes(&r, length: MemoryLayout<RasterParams>.stride, index: 4)
        enc.setBuffer(v.target, offset: 0, index: 5)
        enc.setBytes(&K, length: 16, index: 6)
        enc.setBuffer(normalBuf, offset: 0, index: 7); enc.setBuffer(stats, offset: 0, index: 8)
        dispatch2D(enc, "normal_loss", w, h)
        enc.memoryBarrier(scope: .buffers)
        enc.setBuffer(gradImg, offset: 0, index: 0); enc.setBuffer(normalBuf, offset: 0, index: 1)
        enc.setBytes(&r, length: MemoryLayout<RasterParams>.stride, index: 2)
        dispatch2D(enc, "normal_gather", w, h)
        enc.memoryBarrier(scope: .buffers)
    }

    // MARK: training step

    private func nextViewSpec() -> ViewSpec {
        if orderPos >= order.count {
            order = Array(0..<trainSpecs.count)
            for i in stride(from: order.count - 1, to: 0, by: -1) { order.swapAt(i, Int(rng.next() % UInt64(i + 1))) }
            orderPos = 0
        }
        let spec = trainSpecs[order[orderPos]]
        orderPos += 1
        // Prefetch the next few views of the shuffled order while the GPU runs this step.
        let lookahead = min(6, order.count - orderPos)
        if lookahead > 0 {
            var upcoming: [(ViewSpec, Int)] = []
            upcoming.reserveCapacity(lookahead)
            for k in 0..<lookahead {
                upcoming.append((trainSpecs[order[orderPos + k]], progressiveFactor(at: step + 1 + k)))
            }
            imageStore.prefetch(upcoming)
        }
        return spec
    }

    private func positionLR() -> Float {
        let t = min(Float(step) / Float(max(config.iterations, 1)), 1)
        return exp(log(config.lrPosition) * (1 - t) + log(config.lrPositionFinal) * t) * sceneExtent
    }

    /// Coarse-to-fine (config.progressiveResolution): ¼ resolution for the first sixth of the densification
    /// window, ½ for the next sixth, then full — early steps only need coarse structure and run several times faster.
    private func progressiveFactor(at s: Int) -> Int {
        guard config.progressiveResolution else { return 1 }
        let half = max(config.densifyStop, 1) / 2
        return s < half / 3 ? 4 : (s < 2 * half / 3 ? 2 : 1)
    }

    @discardableResult
    func trainStep() throws -> (Float, Float) {
        paramLock.lock(); defer { paramLock.unlock() }
        let f = progressiveFactor(at: step)
        if f != lastProgressiveFactor {
            imageStore.evictOtherFactors(keeping: f)
            lastProgressiveFactor = f
        }
        let spec = nextViewSpec()
        let bg: SIMD3<Float>
        switch config.background {
        case .black: bg = .zero
        case .white: bg = .one
        case .random: bg = SIMD3(rng.uniform(), rng.uniform(), rng.uniform())
        }
        let r = try imageStore.withView(spec, factor: f) { v in
            try forwardBackward(view: v, bg: bg, optimize: true)
        }
        step += 1
        let td = CACurrentMediaTime()
        try densifyIfNeeded()
        if Self.profiling {
            profile("7 densify (CPU)", CACurrentMediaTime() - td)
            if step % 500 == 0 { dumpProfile() }
        }
        lastStats = r
        return r
    }

    /// Test hook: loss and analytic gradients for one view, parameters unchanged.
    func debugGradients(viewIndex: Int) throws -> (loss: Float, grads: [[Float]]) {
        paramLock.lock(); defer { paramLock.unlock() }
        let r = try imageStore.withView(viewSpecs[viewIndex]) { v in try forwardBackward(view: v, bg: .zero, optimize: false) }
        let g = (0..<5).map { k in Array(UnsafeBufferPointer(start: ptr(grads[k]), count: n * Self.widths[k])) }
        return (r.0, g)
    }
    func debugLoss(viewIndex: Int) throws -> Float {
        paramLock.lock(); defer { paramLock.unlock() }
        return try imageStore.withView(viewSpecs[viewIndex]) { v in try forwardBackward(view: v, bg: .zero, optimize: false).0 }
    }
    func debugParamPointer(_ k: Int) -> UnsafeMutablePointer<Float> { ptr(params[k]) }
    func debugImage(_ c: Int) -> [Float] { let hw = viewSpecs[0].width * viewSpecs[0].height; return Array(UnsafeBufferPointer(start: ptr(img).advanced(by: c * hw), count: hw)) }
    func debugRanges() -> [UInt32] { Array(UnsafeBufferPointer(start: ranges.contents().bindMemory(to: UInt32.self, capacity: 24), count: 24)) }
    func debugTileInfo() -> (m: Int, keys: [UInt32], vals: [UInt32]) {
        let k = tileKeys!.contents().bindMemory(to: UInt32.self, capacity: tileCount), v = tileVals!.contents().bindMemory(to: UInt32.self, capacity: tileCount)
        return (tileCount, Array(UnsafeBufferPointer(start: k, count: tileCount)), Array(UnsafeBufferPointer(start: v, count: tileCount)))
    }

    // MARK: profiling (SPLAT_PROFILE=1)
    static let profiling = ProcessInfo.processInfo.environment["SPLAT_PROFILE"] != nil
    private var profileTotals: [String: (Double, Int)] = [:]
    private func profile(_ name: String, _ t: Double) {
        let key = name.components(separatedBy: " (").first ?? name
        let e = profileTotals[key] ?? (0, 0); profileTotals[key] = (e.0 + t, e.1 + 1)
    }
    private func dumpProfile() {
        print("  -- profile at step \(step), N=\(n), M=\(tileCount) (avg ms per step)")
        for k in profileTotals.keys.sorted() { let e = profileTotals[k]!; print(String(format: "     %-34@ %7.2f", k as NSString, e.0 / Double(max(step - step0, 1)) * 1000)) }
        profileTotals.removeAll(); step0 = step
    }
    private var step0 = 0

    private func forwardBackward(view v: TrainView, bg: SIMD3<Float>, optimize: Bool) throws -> (Float, Float) {
        let poseActive = config.poseRefinement && optimize && !v.holdout && v.viewIdx >= 0 && step >= config.poseRefinementStart && poseRefiner != nil
        let viewW2c = poseActive ? poseRefiner!.refinedWorldToCam(base: v.worldToCam, viewIdx: v.viewIdx) : v.worldToCam
        var u = uniforms(forCamera: v.camera, worldToCam: viewW2c, width: v.width, height: v.height, shDegree: activeSHDegree)
        var rp = rasterParams(for: v, bg: skybox != nil ? .zero : bg)
        if skybox != nil { rp.sky = 1 }
        let tf0 = CACurrentMediaTime()
        guard try encodeForward(u: &u, rp: &rp) else { return (0, 0) }
        if Self.profiling { profile("1 preprocess+depth sort+scan", CACurrentMediaTime() - tf0) }
        var cb = ctx.queue.makeCommandBuffer()!
        var enc = cb.makeComputeCommandEncoder()!
        func split(_ name: String) {
            guard Self.profiling else { return }
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            profile(name, cb.gpuEndTime - cb.gpuStartTime)
            cb = ctx.queue.makeCommandBuffer()!; enc = cb.makeComputeCommandEncoder()!
        }
        encodeRaster(enc, rp: &rp)
        encodeSkyComposite(enc, v: v, worldToCam: viewW2c, rp: &rp)
        let apIndex = (config.appearanceCorrection && v.viewIdx >= 0) ? v.viewIdx : nil
        let bgIndex = (config.bilateralGrid && optimize && !v.holdout && v.viewIdx >= 0) ? v.viewIdx : nil
        if let bi = bgIndex, let bgGrid {
            enc.setBuffer(img, offset: 0, index: 0); enc.setBuffer(rawImg, offset: 0, index: 1)
            enc.setBuffer(bgGrid, offset: bi * Self.bgSize * 4, index: 2)
            enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 3)
            dispatch2D(enc, "bilagrid_apply", v.width, v.height)
            enc.memoryBarrier(scope: .buffers)
        }
        if let ai = apIndex {
            enc.setBuffer(img, offset: 0, index: 0); enc.setBuffer(rawImg, offset: 0, index: 1)
            enc.setBuffer(apParams, offset: ai * 48, index: 2)
            enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 3)
            dispatch2D(enc, "appearance_apply", v.width, v.height)
            enc.memoryBarrier(scope: .buffers)
        }
        split("2 duplicate+tile sort+forward raster (M=\(tileCount))")
        encodeLoss(enc, v: v, rp: &rp)
        let robust = optimize && transientEnabled
        if robust {
            memset(residHist.contents(), 0, 256 * 4)
            memset(outlierCount.contents(), 0, 4)
            enc.setBuffer(planes, offset: 0, index: 0); enc.setBuffer(v.target, offset: 0, index: 1)
            enc.setBuffer(resid, offset: 0, index: 2); enc.setBuffer(residHist, offset: 0, index: 3)
            enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 4)
            enc.setBuffer(finalT, offset: 0, index: 5)
            dispatch2D(enc, "residual_hist", v.width, v.height)
            enc.memoryBarrier(scope: .buffers)
        }
        encodeLossGrad(enc, v: v, rp: &rp)
        encodeNormalLoss(enc, v: v, rp: &rp)
        if robust && step >= transientStartStep && transientThreshold > 0 {
            var thr = transientThreshold
            enc.setComputePipelineState(ctx.pipeline("transient_weights"))
            enc.setBuffer(resid, offset: 0, index: 0); enc.setBuffer(weights, offset: 0, index: 1)
            enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 2)
            enc.setBytes(&thr, length: 4, index: 3)
            enc.setBuffer(outlierCount, offset: 0, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: Int(rp.tilesX), height: Int(rp.tilesY), depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            enc.setBuffer(gradImg, offset: 0, index: 0); enc.setBuffer(weights, offset: 0, index: 1)
            enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 2)
            dispatch2D(enc, "apply_weights", v.width, v.height)
            enc.memoryBarrier(scope: .buffers)
        }
        if let bi = bgIndex, let bgGrid, let bgGrad {
            memset(bgGrad.contents(), 0, Self.bgSize * 4)
            enc.setBuffer(gradImg, offset: 0, index: 0); enc.setBuffer(rawImg, offset: 0, index: 1)
            enc.setBuffer(bgGrid, offset: bi * Self.bgSize * 4, index: 2)
            enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 3)
            enc.setBuffer(bgGrad, offset: 0, index: 4)
            dispatch2D(enc, "bilagrid_backward", v.width, v.height)
            enc.memoryBarrier(scope: .buffers)
        }
        if let ai = apIndex, optimize {
            memset(apGrad.contents(), 0, 48)
            enc.setBuffer(gradImg, offset: 0, index: 0); enc.setBuffer(rawImg, offset: 0, index: 1)
            enc.setBuffer(apParams, offset: ai * 48, index: 2)
            enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 3)
            enc.setBuffer(apGrad, offset: 0, index: 4)
            dispatch2D(enc, "appearance_backward", v.width, v.height)
            enc.memoryBarrier(scope: .buffers)
        }
        if let skybox {
            // dL/dT_final per pixel (sky colour · g + sky-coverage penalty) and the panorama's gradient.
            let train = optimize && !v.holdout
            if train { memset(skybox.grad.contents(), 0, skybox.count * 4) }
            let pen: Float = (v.sky != nil && v.skyCount > 0 && config.skyAlphaWeight > 0) ? -config.skyAlphaWeight / Float(v.skyCount) : 0
            var sp = skybox.params(for: v, worldToCam: viewW2c, penalty: pen)
            var want: UInt32 = train ? 1 : 0
            enc.setBuffer(gradImg, offset: 0, index: 0); enc.setBuffer(finalT, offset: 0, index: 1)
            enc.setBuffer(skybox.tex, offset: 0, index: 2)
            enc.setBytes(&sp, length: MemoryLayout<SkyParams>.stride, index: 3)
            enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 4)
            enc.setBuffer(skybox.grad, offset: 0, index: 5)
            enc.setBuffer(v.sky ?? skyDT, offset: 0, index: 6)
            enc.setBuffer(skyDT, offset: 0, index: 7)
            enc.setBytes(&want, length: 4, index: 8)
            dispatch2D(enc, "sky_backward", v.width, v.height)
            enc.memoryBarrier(scope: .buffers)
        }
        split("3 SSIM loss + grad")
        // backward raster
        enc.setBuffer(acc, offset: 0, index: 0); enc.set(UInt32(n * 12), 1)
        enc.dispatch1D(ctx.pipeline("zero_float"), count: n * 12)
        enc.memoryBarrier(scope: .buffers)
        enc.setComputePipelineState(ctx.pipeline("rasterize_backward"))
        enc.setBuffer(ranges, offset: 0, index: 0); enc.setBuffer(tileVals!, offset: 0, index: 1)
        enc.setBuffer(p2d, offset: 0, index: 2); enc.setBuffer(conicO, offset: 0, index: 3)
        enc.setBuffer(rgbd, offset: 0, index: 4)
        enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 5)
        enc.setBuffer(finalT, offset: 0, index: 6); enc.setBuffer(nContrib, offset: 0, index: 7)
        enc.setBuffer(gradImg, offset: 0, index: 8); enc.setBuffer(acc, offset: 0, index: 9)
        enc.setBuffer(skyDT, offset: 0, index: 10)
        enc.dispatchThreadgroups(MTLSize(width: Int(rp.tilesX), height: Int(rp.tilesY), depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        split("4 backward raster")
        // preprocess backward
        var reg = SIMD4<Float>(0, 0, 0, 0)
        if config.strategy == .mcmc {
            reg.x = config.opacityReg / Float(max(n, 1))
            reg.y = config.scaleReg / Float(max(3 * n, 1))
        }
        reg.z = config.anisotropyReg / Float(max(n, 1)); reg.w = max(config.anisotropyMaxRatio, 1.5)
        for k in 0..<5 { enc.setBuffer(params[k], offset: 0, index: k) }
        enc.setBytes(&u, length: MemoryLayout<CameraUniforms>.stride, index: 5)
        enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 6)
        enc.setBuffer(acc, offset: 0, index: 7); enc.setBuffer(tilesTouched, offset: 0, index: 8)
        for k in 0..<5 { enc.setBuffer(grads[k], offset: 0, index: 9 + k) }
        enc.setBuffer(gradStats, offset: 0, index: 14)
        enc.setBytes(&reg, length: 16, index: 15)
        var big = SIMD2<Float>(config.bigSplatReg / Float(max(n, 1)), max(config.bigSplatMaxAngle, 0.01))
        enc.setBytes(&big, length: 8, index: 16)
        let binaryOn = config.opacityBinaryReg > 0 && Float(step) >= config.opacityBinaryFrom * Float(config.iterations)
        var reg2 = SIMD4<Float>(config.flatnessReg, binaryOn ? config.opacityBinaryReg : 0, 0, 0) / Float(max(n, 1))
        enc.setBytes(&reg2, length: 16, index: 17)
        enc.setBuffer(filter3dBuf, offset: 0, index: 18)
        if poseActive { memset(poseAcc.contents(), 0, Self.poseStripes * 16 * 4) }
        var pStripes: UInt32 = poseActive ? UInt32(Self.poseStripes) : 0
        enc.setBuffer(poseAcc, offset: 0, index: 19)
        enc.setBytes(&pStripes, length: 4, index: 20)
        enc.dispatchGroups(ctx.pipeline("preprocess_backward"), groups: (n + 255) / 256, threadsPerGroup: 256)
        enc.memoryBarrier(scope: .buffers)
        split("5 preprocess backward")
        if !optimize {
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            let s = stats.contents().bindMemory(to: Float.self, capacity: 16)
            let numel = Float(v.width * v.height * 3)
            let loss = (1 - config.ssimWeight) * s[0] / numel + config.ssimWeight * (1 - s[1] / numel) + config.depthWeight * s[3] / Float(v.width * v.height)
            return (loss, 0)
        }
        // Adam
        adamStep += 1
        let bc1 = 1 - pow(Float(0.9), Float(adamStep)), bc2 = 1 - pow(Float(0.999), Float(adamStep))
        let lrPos = positionLR()
        let lrs: [(Float, Float, UInt32, UInt32)] = [
            (lrPos, lrPos, 1, 1),
            (config.lrScale, config.lrScale, 1, 1),
            (config.lrRotation, config.lrRotation, 1, 1),
            (config.lrOpacity, config.lrOpacity, 1, 1),
            (config.lrColor, config.lrSHRest, 48, 3),
        ]
        let adam = ctx.pipeline(compactMoments ? "adam_step_bf16" : "adam_step")
        for k in 0..<5 {
            // SH under compact state: one thread per splat (per-splat scale of the rest coefficients).
            let perSplat = compactMoments && k == 4
            let count = perSplat ? n : n * Self.widths[k]
            var ap = AdamParams(lr: lrs[k].0, lr2: lrs[k].1, period: lrs[k].2, split: lrs[k].3, bc1: bc1, bc2: bc2, n: UInt32(count),
                                seed: UInt32(truncatingIfNeeded: adamStep &* 0x9E37_79B1) ^ UInt32(truncatingIfNeeded: k &* 0x85EB_CA6B))
            enc.setBuffer(params[k], offset: 0, index: 0); enc.setBuffer(grads[k], offset: 0, index: 1)
            enc.setBuffer(m1[k], offset: 0, index: 2); enc.setBuffer(m2[k], offset: 0, index: 3)
            enc.setBytes(&ap, length: MemoryLayout<AdamParams>.stride, index: 4)
            enc.dispatch1D(perSplat ? ctx.pipeline("adam_sh_compact") : adam, count: count)
        }
        if let skybox, !v.holdout { skybox.encodeStep(enc, ctx: ctx) }
        if config.strategy == .mcmc && config.noiseLR > 0 {
            enc.memoryBarrier(scope: .buffers)
            var np = SIMD4<Float>(config.noiseLR * lrPos, Float(bitPattern: UInt32(truncatingIfNeeded: rng.next())), Float(n), 0)
            for k in 0..<4 { enc.setBuffer(params[k], offset: 0, index: k) }
            enc.setBytes(&np, length: 16, index: 4)
            enc.dispatch1D(ctx.pipeline("mcmc_noise"), count: n)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if Self.profiling { profile("6 adam+noise", cb.gpuEndTime - cb.gpuStartTime) }
        if let e = cb.error { throw TrainerError.outOfMemory(e.localizedDescription) }
        let s = stats.contents().bindMemory(to: Float.self, capacity: 16)
        let numel = Float(v.width * v.height * 3)
        let l1 = s[0] / numel, ssim = s[1] / numel, mse = s[2] / numel
        let loss = (1 - config.ssimWeight) * l1 + config.ssimWeight * (1 - ssim)
        let psnr = mse > 0 ? -10 * log10(mse) : 99
        if Self.debugAppearance, !(loss.isFinite) { print("non-finite loss at step \(step): l1 \(l1) ssim \(ssim) mse \(mse) view \(apIndex ?? -1) size \(v.width)x\(v.height)") }
        if transientEnabled { updateTransientThreshold(pixels: v.width * v.height) }
        if s[7] > 0 { normalLoss = normalLoss * 0.95 + (s[6] / s[7]) * 0.05; normalCoverage = normalCoverage * 0.95 + s[7] / Float(v.width * v.height) * 0.05 }
        if let ai = apIndex, !v.holdout { updateAppearance(view: ai) }
        if let bi = bgIndex { updateBilagrid(view: bi) }
        if poseActive {
            let p = poseAcc.contents().bindMemory(to: Float.self, capacity: Self.poseStripes * 16)
            var g15 = [Double](repeating: 0, count: 15)
            for s in 0..<Self.poseStripes {
                for k in 0..<15 { g15[k] += Double(p[s * 16 + k]) }
            }
            poseRefiner?.step(viewIdx: v.viewIdx, baseWorldToCam: v.worldToCam, grad15: g15)
        }
        return (loss, psnr)
    }

    /// Percentile of this step's residual histogram, smoothed over steps (EMA) so one bad view can't
    /// swing it; used as the inlier threshold for the next step.
    /// Masking starts once textures have had time to converge (≥ 30 % of training).
    private var transientStartStep: Int { max(config.transientStart, Int(Double(config.iterations) * 0.3)) }

    private func updateTransientThreshold(pixels: Int) {
        let h = residHist.contents().bindMemory(to: UInt32.self, capacity: 256)
        var total: UInt64 = 0
        for i in 0..<256 { total += UInt64(h[i]) }
        guard total > 0 else { return }
        // Median residual of this view; transients are far above it, fine texture only modestly.
        let target = total / 2
        var acc: UInt64 = 0, bin = 255
        for i in 0..<256 { acc += UInt64(h[i]); if acc >= target { bin = i; break } }
        let median = (Float(bin) + 0.5) / 512
        // Floor so that a near-perfect fit never starts discarding ordinary noise.
        var tNew = max(median * config.transientSensitivity, 0.10)
        if step >= transientStartStep {
            let out = Float(outlierCount.contents().load(as: UInt32.self)) / Float(max(pixels, 1))
            transientFraction = transientFraction * 0.9 + out * 0.1
            // Safety valve: transients rarely cover more than a quarter of a frame; if far more is being
            // discarded the threshold is too tight for this scene, so relax it.
            if out > 0.25 { tNew = max(tNew, transientThreshold * 1.25) }
        }
        transientThreshold = transientThreshold < 0 ? tNew : transientThreshold * 0.95 + tNew * 0.05
        if ProcessInfo.processInfo.environment["SPLAT_DEBUG_TRANSIENT"] != nil && step % 250 == 0 {
            print(String(format: "    [transient] step %d median %.4f thr %.4f outliers(last) %.2f%%", step, median, transientThreshold,
                         Float(outlierCount.contents().load(as: UInt32.self)) * 100 / Float(max(pixels, 1))))
        }
    }

    // MARK: rendering for previews / evaluation

    /// Renders a training view with the current parameters; returns RGBA8 pixels.
    func render(view v: TrainView, background: SIMD3<Float> = .zero) throws -> (pixels: [UInt8], mse: Float)? {
        paramLock.lock(); defer { paramLock.unlock() }
        return try renderUnlocked(view: v, background: background)
    }

    private func renderUnlocked(view v: TrainView, background: SIMD3<Float> = .zero) throws -> (pixels: [UInt8], mse: Float)? {
        var u = uniforms(for: v, shDegree: activeSHDegree)
        var rp = rasterParams(for: v, bg: skybox != nil ? .zero : background)
        guard try encodeForward(u: &u, rp: &rp) else { return nil }
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        encodeRaster(enc, rp: &rp)
        encodeSkyComposite(enc, v: v, rp: &rp)   // held-out views too: the learned sky is the backdrop
        // Training views: their own colour correction. Held-out views: the average one (what exports bake in),
        // so evaluation during training scores what the exported splat will look like. For a splat loaded from
        // a file (--eval) the average is the identity.
        if config.appearanceCorrection, let apParams {
            var buf: MTLBuffer? = nil, offset = 0
            if v.viewIdx >= 0 && v.viewIdx < viewSpecs.count { buf = apParams; offset = v.viewIdx * 48 }
            else if let m = meanAppearance(), let hb = apHoldout {
                hb.contents().bindMemory(to: Float.self, capacity: 12).update(from: m, count: 12); buf = hb
            }
            if let buf {
                enc.memoryBarrier(scope: .buffers)
                enc.setBuffer(img, offset: 0, index: 0); enc.setBuffer(rawImg, offset: 0, index: 1)
                enc.setBuffer(buf, offset: offset, index: 2)
                enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 3)
                dispatch2D(enc, "appearance_apply", v.width, v.height)
                enc.memoryBarrier(scope: .buffers)
            }
        }
        encodeLoss(enc, v: v, rp: &rp)
        let need = v.width * v.height * 4
        if renderOut == nil || renderOut!.length < need { renderOut = ctx.buffer(need, label: "renderOut") }
        let out = renderOut!
        enc.setBuffer(img, offset: 0, index: 0); enc.setBuffer(out, offset: 0, index: 1)
        enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 2)
        dispatch2D(enc, "render_to_rgba8", v.width, v.height)
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        let s = stats.contents().bindMemory(to: Float.self, capacity: 16)
        let mse = s[2] / Float(v.width * v.height * 3)
        let px = Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: UInt8.self, capacity: need), count: need))
        return (px, mse)
    }

    /// For every splat currently in GPU memory, the most it adds (`α·T`) to any pixel of the training photos
    /// (`trainOnly: true`) or all photos (`trainOnly: false`). Does not decode any images from disk.
    private func peakContributionLive(trainOnly: Bool, progress: ((Double) -> Void)? = nil) throws -> [Float] {
        guard n > 0 else { return [] }
        if config.filter3D { updateFilter3D() }
        let peak = ctx.buffer(max(n, 1) * 4, label: "peak")
        memset(peak.contents(), 0, max(n, 1) * 4)
        let views = trainOnly ? trainSpecs : (trainSpecs + evalSpecs)
        let usePose = config.poseRefinement && step >= config.poseRefinementStart && poseRefiner != nil
        for (k, v) in views.enumerated() {
            if isCancelled { throw TrainerError.cancelled }
            try autoreleasepool {
                paramLock.lock(); defer { paramLock.unlock() }
                let w2c = (usePose && !v.holdout && v.viewIdx >= 0)
                    ? poseRefiner!.refinedWorldToCam(base: v.worldToCam, viewIdx: v.viewIdx)
                    : v.worldToCam
                var u = uniforms(forCamera: v.camera, worldToCam: w2c, width: v.width, height: v.height, shDegree: activeSHDegree)
                var rp = rasterParams(width: v.width, height: v.height, hasDepth: false, bg: .zero)
                if try encodeForward(u: &u, rp: &rp) {
                    let cb = ctx.queue.makeCommandBuffer()!
                    let enc = cb.makeComputeCommandEncoder()!
                    encodeRaster(enc, rp: &rp, peak: peak)
                    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                }
            }
            progress?(Double(k + 1) / Double(max(views.count, 1)))
        }
        let p = peak.contents().bindMemory(to: Float.self, capacity: n)
        return Array(UnsafeBufferPointer(start: p, count: n))
    }

    /// For every splat of `g`, the most it adds to any pixel of any of this dataset's photos (training and
    /// held-out). Below ~1/255 a splat makes no visible difference from any capture viewpoint.
    func peakContribution(cloud g: GaussianCloud, progress: ((Double) -> Void)? = nil) throws -> [Float] {
        load(g)
        step = config.shDegreeInterval * (config.shDegree + 1)
        return try peakContributionLive(trainOnly: false, progress: progress)
    }

    /// Contribution census over every photo: each splat's largest α·T in any pixel (as `peakContribution`), and
    /// the number of photos in which it contributes at least `viewThreshold` somewhere. Real surfaces are drawn
    /// clearly by many photos; a blob hanging in front of a few cameras only by those few.
    func contributionCensus(cloud g: GaussianCloud, viewThreshold: Float,
                            progress: ((Double) -> Void)? = nil) throws -> (peak: [Float], views: [UInt32], photos: Int) {
        load(g)
        step = config.shDegreeInterval * (config.shDegree + 1)
        let m = max(n, 1)
        let peak = ctx.buffer(m * 4, label: "peak"), viewPeak = ctx.buffer(m * 4, label: "view peak"), views = ctx.buffer(m * 4, label: "views")
        memset(peak.contents(), 0, m * 4); memset(views.contents(), 0, m * 4)
        let all = trainSpecs + evalSpecs
        var thr = viewThreshold, nn = UInt32(n)
        for (k, v) in all.enumerated() {
            try autoreleasepool {
                paramLock.lock(); defer { paramLock.unlock() }
                var u = uniforms(forCamera: v.camera, worldToCam: v.worldToCam, width: v.width, height: v.height, shDegree: activeSHDegree)
                var rp = rasterParams(width: v.width, height: v.height, hasDepth: false, bg: .zero)
                if try encodeForward(u: &u, rp: &rp) {
                    let cb = ctx.queue.makeCommandBuffer()!
                    let enc = cb.makeComputeCommandEncoder()!
                    enc.setBuffer(viewPeak, offset: 0, index: 0); enc.set(UInt32(n), 1)
                    enc.dispatch1D(ctx.pipeline("zero_float"), count: n)
                    enc.memoryBarrier(scope: .buffers)
                    encodeRaster(enc, rp: &rp, peak: viewPeak)
                    enc.memoryBarrier(scope: .buffers)
                    enc.setComputePipelineState(ctx.pipeline("peak_accumulate"))
                    enc.setBuffer(viewPeak, offset: 0, index: 0); enc.setBuffer(peak, offset: 0, index: 1)
                    enc.setBuffer(views, offset: 0, index: 2)
                    enc.setBytes(&thr, length: 4, index: 3); enc.setBytes(&nn, length: 4, index: 4)
                    enc.dispatch1D(ctx.pipeline("peak_accumulate"), count: n)
                    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                }
            }
            progress?(Double(k + 1) / Double(max(all.count, 1)))
        }
        return (Array(UnsafeBufferPointer(start: peak.contents().bindMemory(to: Float.self, capacity: n), count: n)),
                Array(UnsafeBufferPointer(start: views.contents().bindMemory(to: UInt32.self, capacity: n), count: n)), all.count)
    }

    /// Renders `g` from every dataset view (training and held out), e.g. to make a synthetic benchmark scene.
    func renderEach(cloud g: GaussianCloud, _ body: (_ camera: DatasetCamera, _ width: Int, _ height: Int, _ rgba: [UInt8]) throws -> Void) throws {
        load(g)
        useSkybox(of: g)
        step = config.shDegreeInterval * (config.shDegree + 1)
        let all = trainSpecs + evalSpecs
        for (idx, spec) in all.enumerated() {
            if idx + 1 < all.count { imageStore.prefetch(all[(idx + 1)..<min(all.count, idx + 5)].map { ($0, 1) }) }
            try autoreleasepool {
                try imageStore.withView(spec) { v in
                    if let r = try render(view: v) { try body(v.camera, v.width, v.height, r.pixels) }
                }
            }
        }
    }

    /// Mean PSNR over the holdout views (or a sample of training views if there are none).
    /// Scores any splat (e.g. from another trainer) on this dataset's held-out photos with the same rasteriser
    /// and exact intrinsics, at full SH degree. Returns mean PSNR and per-view PSNR.
    /// `saveRendersTo`: also writes each held-out render as a JPEG (same file name as the photo), for image metrics
    /// and visual side-by-sides (tools/eval/evaluate.py).
    func evaluate(cloud g: GaussianCloud, saveRendersTo dir: URL? = nil) throws -> (mean: Float, perView: [Float], names: [String], failed: [String]) {
        load(g)
        useSkybox(of: g)
        step = config.shDegreeInterval * (config.shDegree + 1)
        let set = evalSpecs.isEmpty ? Array(trainSpecs.prefix(8)) : evalSpecs
        var per: [Float] = [], names: [String] = [], failed: [String] = []
        if let dir { try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
        for (idx, spec) in set.enumerated() {
            if idx + 1 < set.count { imageStore.prefetch(set[(idx + 1)..<min(set.count, idx + 5)].map { ($0, 1) }) }
            try autoreleasepool {
                try imageStore.withView(spec) { v in
                    if let r = try render(view: v) {
                        per.append(r.mse > 0 ? -10 * log10(r.mse) : 99); names.append(v.camera.image)
                        if let dir {
                            try SystemBenchmark.writeJPEG(r.pixels, width: v.width, height: v.height,
                                                          to: dir.appendingPathComponent((v.camera.image as NSString).lastPathComponent))
                        }
                    }
                    else { failed.append(v.camera.image) }   // nothing rendered (e.g. every splat behind / outside the view)
                }
            }
        }
        return (per.isEmpty ? 0 : per.reduce(0, +) / Float(per.count), per, names, failed)
    }

    /// Geometry against the dataset's depth maps (LiDAR / stereo) on the held-out views: the rendered expected depth
    /// (opaque pixels only) vs the sensor depth, and surface normals from both depth maps. Lower is better for all
    /// but `delta`. Flat walls and floors that render wavy or with floaters show up in the normal error.
    struct GeometryScore { var absRel: Float; var delta105: Float; var normalMeanDeg: Float; var normalMedianDeg: Float; var views: Int }

    func evaluateGeometry(cloud g: GaussianCloud, saveNormalsTo dir: URL? = nil) throws -> GeometryScore? {
        load(g)
        useSkybox(of: g)
        step = config.shDegreeInterval * (config.shDegree + 1)
        let set = (evalSpecs.isEmpty ? Array(trainSpecs.prefix(8)) : evalSpecs).filter { $0.depth != nil }
        var relSum = 0.0, relN = 0, deltaN = 0, angles: [Float] = [], used = 0
        for (idx, spec) in set.enumerated() {
            if idx + 1 < set.count { imageStore.prefetch(set[(idx + 1)..<min(set.count, idx + 5)].map { ($0, 1) }) }
            try autoreleasepool {
                try imageStore.withView(spec) { v in
                    paramLock.lock(); defer { paramLock.unlock() }
                    guard (try renderUnlocked(view: v)) != nil, let dbuf = v.depth else { return }
                    let w = v.width, h = v.height, hw = w * h
                    let planes = img.contents().bindMemory(to: Float.self, capacity: hw * 4)
                    let T = finalT.contents().bindMemory(to: Float.self, capacity: hw)
                    let dw = Int(v.depthSize.x), dh = Int(v.depthSize.y)
                    let sensor = dbuf.contents().bindMemory(to: Float.self, capacity: dw * dh)
                    // Rendered depth sampled at the sensor grid (nearest render pixel to each sensor pixel centre).
                    var rend = [Float](repeating: .nan, count: dw * dh)
                    for y in 0..<dh { for x in 0..<dw {
                        let px = min(w - 1, Int((Float(x) + 0.5) * Float(w) / Float(dw))), py = min(h - 1, Int((Float(y) + 0.5) * Float(h) / Float(dh)))
                        let pid = py * w + px, a = 1 - T[pid]
                        if a > 0.5 { rend[y * dw + x] = planes[3 * hw + pid] / a }
                    } }
                    for i in 0..<(dw * dh) {
                        let t = sensor[i], r = rend[i]
                        guard t > 0, t.isFinite, r.isFinite, r > 0 else { continue }
                        relSum += Double(abs(r - t) / t); relN += 1
                        if max(r / t, t / r) < 1.05 { deltaN += 1 }
                    }
                    // Normals by central differences on the sensor grid (intrinsics scaled to it).
                    let fx = v.camera.fx * Float(dw) / Float(w), fy = v.camera.fy * Float(dh) / Float(h)
                    let cx = (v.camera.cx + 0.5) * Float(dw) / Float(w) - 0.5, cy = (v.camera.cy + 0.5) * Float(dh) / Float(h) - 0.5
                    func point(_ z: Float, _ x: Int, _ y: Int) -> SIMD3<Float> { SIMD3((Float(x) - cx) / fx * z, (Float(y) - cy) / fy * z, z) }
                    func normal(_ d: (Int) -> Float, _ x: Int, _ y: Int) -> SIMD3<Float>? {
                        let zl = d(y * dw + x - 1), zr = d(y * dw + x + 1), zu = d((y - 1) * dw + x), zd = d((y + 1) * dw + x), z0 = d(y * dw + x)
                        guard [zl, zr, zu, zd, z0].allSatisfy({ $0 > 0 && $0.isFinite }) else { return nil }
                        // skip depth discontinuities: only smooth neighbourhoods (surfaces), within 5 % of the centre
                        guard [zl, zr, zu, zd].allSatisfy({ abs($0 - z0) < 0.05 * z0 }) else { return nil }
                        let n = simd_cross(point(zr, x + 1, y) - point(zl, x - 1, y), point(zd, x, y + 1) - point(zu, x, y - 1))
                        let l = simd_length(n); return l > 0 ? n / l : nil
                    }
                    var nsImg = [UInt8](repeating: 0, count: dw * dh * 4), nrImg = nsImg
                    func paint(_ img: inout [UInt8], _ i: Int, _ n: SIMD3<Float>) {
                        let c = (n * -1 + 1) * 127.5   // facing the camera: normals point back towards it
                        img[i * 4] = UInt8(max(0, min(255, c.x))); img[i * 4 + 1] = UInt8(max(0, min(255, c.y))); img[i * 4 + 2] = UInt8(max(0, min(255, c.z))); img[i * 4 + 3] = 255
                    }
                    for y in 1..<(dh - 1) { for x in 1..<(dw - 1) {
                        let ns = normal({ sensor[$0] }, x, y), nr = normal({ rend[$0] }, x, y)
                        if let ns { paint(&nsImg, y * dw + x, ns) }
                        if let nr { paint(&nrImg, y * dw + x, nr) }
                        guard let ns, let nr else { continue }
                        angles.append(acos(min(1, abs(simd_dot(ns, nr)))) * 180 / .pi)
                    } }
                    if let dir {
                        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                        let stem = ((v.camera.image as NSString).lastPathComponent as NSString).deletingPathExtension
                        try SystemBenchmark.writeJPEG(nsImg, width: dw, height: dh, to: dir.appendingPathComponent(stem + "_sensor.jpg"))
                        try SystemBenchmark.writeJPEG(nrImg, width: dw, height: dh, to: dir.appendingPathComponent(stem + "_render.jpg"))
                    }
                    used += 1
                }
            }
        }
        guard relN > 0 else { return nil }
        angles.sort()
        return GeometryScore(absRel: Float(relSum / Double(relN)), delta105: Float(deltaN) / Float(relN),
                             normalMeanDeg: angles.isEmpty ? .nan : angles.reduce(0, +) / Float(angles.count),
                             normalMedianDeg: angles.isEmpty ? .nan : angles[angles.count / 2], views: used)
    }

    func evaluate() throws -> Float {
        let set = evalSpecs.isEmpty ? Array(trainSpecs.prefix(8)) : evalSpecs
        var sum: Float = 0, c = 0
        for (idx, spec) in set.enumerated() {
            if idx + 1 < set.count { imageStore.prefetch(set[(idx + 1)..<min(set.count, idx + 5)].map { ($0, 1) }) }
            try autoreleasepool {
                try imageStore.withView(spec) { v in
                    if let r = try render(view: v) { sum += r.mse > 0 ? -10 * log10(r.mse) : 99; c += 1 }
                }
            }
        }
        return c > 0 ? sum / Float(c) : 0
    }

    // MARK: export

    /// Copies the current parameters into a CPU `GaussianCloud`. When `minOpacity` or `peaks`/`minPeak` are set,
    /// dead or invisible splats are skipped during the copy so a second full cloud is never allocated for filtering.
    /// When `config.filter3D` is active, the 3D smoothing filter is baked into the exported scales and opacities so
    /// every viewer renders the exact alias-free model without format changes.
    func snapshot(minOpacity: Float? = nil, peaks: [Float]? = nil, minPeak: Float = 0) -> GaussianCloud {
        paramLock.lock(); defer { paramLock.unlock() }
        return snapshotUnlocked(minOpacity: minOpacity, peaks: peaks, minPeak: minPeak)
    }

    private func snapshotUnlocked(minOpacity: Float? = nil, peaks: [Float]? = nil, minPeak: Float = 0) -> GaussianCloud {
        if config.filter3D { updateFilter3D() }
        let sf2Ptr = config.filter3D ? ptr(filter3dBuf) : nil
        var g = GaussianCloud()
        g.shDegree = config.shDegree
        g.antialiased = config.antialiased
        func effOpacity(_ i: Int, _ op: UnsafeMutablePointer<Float>, _ sc: UnsafeMutablePointer<Float>) -> Float {
            let oRaw = 1 / (1 + exp(-op[i]))
            guard let sf2Ptr, sf2Ptr[i] > 0 else { return oRaw }
            let sf2 = sf2Ptr[i]
            let sx = exp(sc[i*3]), sy = exp(sc[i*3+1]), sz = exp(sc[i*3+2])
            let c3d = (sx / sqrt(sx*sx + sf2)) * (sy / sqrt(sy*sy + sf2)) * (sz / sqrt(sz*sz + sf2))
            return oRaw * c3d
        }
        let hasPeakFilter = (peaks != nil && peaks!.count == n && minPeak > 0)
        if minOpacity != nil || hasPeakFilter {
            let thr = minOpacity ?? -1
            let op = ptr(params[3]), sc = ptr(params[1])
            var keep: [Int] = []
            keep.reserveCapacity(n)
            for i in 0..<n {
                if minOpacity != nil, effOpacity(i, op, sc) <= thr { continue }
                if hasPeakFilter, peaks![i] < minPeak { continue }
                keep.append(i)
            }
            let m = keep.count
            func gatherArr(_ k: Int) -> [Float] {
                let w = Self.widths[k]
                let src = params[k].contents().bindMemory(to: Float.self, capacity: n * w)
                var out = [Float](repeating: 0, count: m * w)
                out.withUnsafeMutableBufferPointer { dst in
                    for (di, si) in keep.enumerated() {
                        for j in 0..<w { dst[di * w + j] = src[si * w + j] }
                    }
                }
                return out
            }
            g.positions = gatherArr(0); g.scales = gatherArr(1); g.rotations = gatherArr(2); g.opacities = gatherArr(3); g.sh = gatherArr(4)
            if let sf2Ptr {
                for (di, si) in keep.enumerated() where sf2Ptr[si] > 0 {
                    let sf2 = sf2Ptr[si]
                    let sx = exp(g.scales[di*3]), sy = exp(g.scales[di*3+1]), sz = exp(g.scales[di*3+2])
                    let nx = sqrt(sx*sx + sf2), ny = sqrt(sy*sy + sf2), nz = sqrt(sz*sz + sf2)
                    let c3d = (sx / nx) * (sy / ny) * (sz / nz)
                    g.scales[di*3] = log(nx); g.scales[di*3+1] = log(ny); g.scales[di*3+2] = log(nz)
                    g.opacities[di] = GaussianCloud.invSigmoid((1 / (1 + exp(-g.opacities[di]))) * c3d)
                }
            }
            if let mean = meanAppearance() { Self.bakeColourCorrection(mean, into: &g.sh, count: m) }
        } else {
            func arr(_ k: Int) -> [Float] {
                Array(UnsafeBufferPointer(start: params[k].contents().bindMemory(to: Float.self, capacity: n * Self.widths[k]), count: n * Self.widths[k]))
            }
            g.positions = arr(0); g.scales = arr(1); g.rotations = arr(2); g.opacities = arr(3); g.sh = arr(4)
            if let sf2Ptr {
                for i in 0..<n where sf2Ptr[i] > 0 {
                    let sf2 = sf2Ptr[i]
                    let sx = exp(g.scales[i*3]), sy = exp(g.scales[i*3+1]), sz = exp(g.scales[i*3+2])
                    let nx = sqrt(sx*sx + sf2), ny = sqrt(sy*sy + sf2), nz = sqrt(sz*sz + sf2)
                    let c3d = (sx / nx) * (sy / ny) * (sz / nz)
                    g.scales[i*3] = log(nx); g.scales[i*3+1] = log(ny); g.scales[i*3+2] = log(nz)
                    g.opacities[i] = GaussianCloud.invSigmoid((1 / (1 + exp(-g.opacities[i]))) * c3d)
                }
            }
            if let mean = meanAppearance() { Self.bakeColourCorrection(mean, into: &g.sh, count: n) }
        }
        g.skybox = skybox?.export()
        return g
    }

    /// Releases cached decoded images and large training-only GPU buffers (call after `run()` when done with this trainer).
    func releaseBuffers() {
        imageStore?.clearAll()
        renderOut = nil
        tileKeys = nil; tileVals = nil; tileCapacity = 0
        normalBuf = nil
        grads = []; m1 = []; m2 = []
    }

    /// colour' = M·colour + b applied to SH colours (colour = Σ b_k·sh_k + 0.5, sh stored [coef][rgb], 16 coefs):
    /// every coefficient → M·sh_k, and the DC term also gets (M·0.5 + b − 0.5) / C0. Exact for each splat's
    /// colour; for the composited image exact wherever the pixel is opaque.
    static func bakeColourCorrection(_ m: [Float], into sh: inout [Float], count: Int) {
        let c0: Float = 0.28209479177387814
        var off = [Float](repeating: 0, count: 3)
        for r in 0..<3 {
            let rowSum: Float = m[r * 3] + m[r * 3 + 1] + m[r * 3 + 2]
            off[r] = rowSum * 0.5 + m[9 + r] - 0.5
        }
        sh.withUnsafeMutableBufferPointer { s in
            for i in 0..<count {
                for k in 0..<16 {
                    let b = i * 48 + k * 3
                    let x = s[b], y = s[b + 1], z = s[b + 2]
                    for r in 0..<3 { s[b + r] = m[r * 3] * x + m[r * 3 + 1] * y + m[r * 3 + 2] * z }
                }
                for r in 0..<3 { s[i * 48 + r] += off[r] / c0 }
            }
        }
    }

    /// Builds a render scene directly from the training buffers (no CPU copy).
    func makeScene() -> SplatScene {
        paramLock.lock(); defer { paramLock.unlock() }
        return SplatScene(ctx: ctx, count: n, shDegree: config.shDegree, antialiased: config.antialiased,
                          pos: params[0], logScale: params[1], quat: params[2], opacity: params[3], sh: params[4])
    }

    // MARK: densification (CPU, unified memory)

    private func ptr(_ b: MTLBuffer) -> UnsafeMutablePointer<Float> { b.contents().bindMemory(to: Float.self, capacity: b.length / 4) }

    private func densifyIfNeeded() throws {
        let stop = config.densifyStop
        guard step >= config.densifyStart, step <= stop, step % max(config.densifyInterval, 1) == 0 else {
            if config.strategy == .adaptive, config.opacityReset, config.opacityResetInterval > 0, step % config.opacityResetInterval == 0, step > 0, step < stop {
                resetOpacity()
            }
            return
        }
        switch config.strategy {
        case .mcmc: mcmcDensify()
        case .adaptive:
            adaptiveDensify()
            // No reset on the last densify step (gsplat's default strategy stops before it too): with the presets'
            // stop at 80 % of the run, a reset there left a fifth of the run to rebuild every opacity from 0.01.
            if config.opacityReset && config.opacityResetInterval > 0 && step % config.opacityResetInterval == 0 && step < stop { resetOpacity() }
        }
        if config.filter3D { updateFilter3D() }
        // Block training no longer kills gaussians that leave the block: the block's cameras also see
        // neighbouring blocks and background, and deleting those splats every pass made training
        // fight itself (PSNR fell while MCMC kept regrowing them). The region only seeds the
        // initial points and picks cameras; BlockMerger crops each block to the area it owns.
    }

    private static let binoms: [[Float]] = {
        let nMax = 51
        var b = [[Float]](repeating: [Float](repeating: 0, count: nMax), count: nMax)
        for i in 0..<nMax { b[i][0] = 1; if i > 0 { for k in 1...i { b[i][k] = b[i-1][k-1] + (k < i ? b[i-1][k] : 0) } } }
        return b
    }()

    /// 3DGS-MCMC relocation: splitting a gaussian into `ratio` copies that render like the original.
    private static func relocation(opacity o: Float, ratio: Int) -> (newOpacity: Float, scaleCoeff: Float) {
        let r = min(max(ratio, 1), 51)
        let no = min(max(1 - pow(1 - o, 1 / Float(r)), 0.005), 1 - 1e-6)
        var denom: Float = 0
        for i in 1...r {
            for k in 0..<i {
                let term = (k % 2 == 0 ? 1 : -1) / sqrt(Float(k + 1)) * pow(no, Float(k + 1))
                denom += binoms[i - 1][k] * term
            }
        }
        return (no, o / denom)
    }

    private func sampleWeighted(_ weights: [Float], count: Int) -> [Int] {
        var cdf = [Float](repeating: 0, count: weights.count)
        var s: Float = 0
        for i in 0..<weights.count { s += max(weights[i], 0); cdf[i] = s }
        guard s > 0 else { return [] }
        var out: [Int] = []; out.reserveCapacity(count)
        for _ in 0..<count {
            let x = rng.uniform() * s
            var lo = 0, hi = cdf.count - 1
            while lo < hi { let mid = (lo + hi) / 2; if cdf[mid] < x { lo = mid + 1 } else { hi = mid } }
            out.append(lo)
        }
        return out
    }

    private func copyGaussian(from s: Int, to d: Int) {
        for k in 0..<5 {
            let w = Self.widths[k]
            let p = ptr(params[k])
            for j in 0..<w { p[d*w + j] = p[s*w + j] }
        }
    }

    /// Fresh Adam state for splat i (all-zero bytes decode to zero moments in every precision).
    private func zeroMoments(_ i: Int) {
        for k in 0..<5 {
            let (ra, rb) = momentRowBytes(k)
            memset(m1[k].contents() + i * ra, 0, ra); memset(m2[k].contents() + i * rb, 0, rb)
        }
    }

    private func applyRelocation(sources: [Int]) {
        var counts: [Int: Int] = [:]
        for s in sources { counts[s, default: 0] += 1 }
        let op = ptr(params[3]), sc = ptr(params[1])
        for (s, c) in counts {
            let o = 1 / (1 + exp(-op[s]))
            let (no, coeff) = Self.relocation(opacity: o, ratio: c + 1)
            op[s] = GaussianCloud.invSigmoid(no)
            let lc = log(max(coeff, 1e-8))
            for j in 0..<3 { sc[s*3 + j] += lc }
            zeroMoments(s)
        }
    }

    /// ImprovedGS / IGS+ style split: a source and its new copies (m members) are spread evenly along the
    /// source's longest axis (spacing 2σ/m, centred on the source) and only that axis is shortened by √m,
    /// instead of all members sitting on the same spot. Opacity keeps the MCMC relocation formula.
    private func spreadAlongLongAxis(sources: [Int], copies: [Int]) {
        var groups: [Int: [Int]] = [:]
        for (k, s) in sources.enumerated() { groups[s, default: [s]].append(copies[k]) }
        let p = ptr(params[0]), sc = ptr(params[1]), q = ptr(params[2])
        for (s, members) in groups {
            let m = members.count
            guard m > 1 else { continue }
            let ls = SIMD3(sc[s*3], sc[s*3+1], sc[s*3+2])
            let ax = ls.x >= ls.y ? (ls.x >= ls.z ? 0 : 2) : (ls.y >= ls.z ? 1 : 2)
            let sigma = exp(ls[ax])
            // rotation matrix column `ax` of the (w, x, y, z) quaternion = the long axis in world space
            var qw = q[s*4], qx = q[s*4+1], qy = q[s*4+2], qz = q[s*4+3]
            let ql = max(sqrt(qw*qw + qx*qx + qy*qy + qz*qz), 1e-12); qw /= ql; qx /= ql; qy /= ql; qz /= ql
            let u: SIMD3<Float>
            switch ax {
            case 0: u = SIMD3(1 - 2*(qy*qy + qz*qz), 2*(qx*qy + qw*qz), 2*(qx*qz - qw*qy))
            case 1: u = SIMD3(2*(qx*qy - qw*qz), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz + qw*qx))
            default: u = SIMD3(2*(qx*qz + qw*qy), 2*(qy*qz - qw*qx), 1 - 2*(qx*qx + qy*qy))
            }
            let centre = SIMD3(p[s*3], p[s*3+1], p[s*3+2])
            let shrink = log(1 / sqrt(Float(m)))
            for (j, g) in members.enumerated() {
                let t = (Float(j) - Float(m - 1) / 2) * 2 * sigma / Float(m)
                let pos = centre + u * t
                p[g*3] = pos.x; p[g*3+1] = pos.y; p[g*3+2] = pos.z
                sc[g*3 + ax] = ls[ax] + shrink
            }
        }
    }

    /// Error-driven densification (FastGS-style, config.errorDrivenDensify): per splat, how many of the
    /// worst-fitting pixels (top 10 % error in each of 10 sampled training views) it visibly contributes to,
    /// normalised to 0…1. MCMC then places new / relocated splats preferentially where the image is still wrong,
    /// not only where splats are opaque. Refreshed every 500 steps.
    private var errScore: [Float] = []
    private var errScoreStep = -1_000_000

    private func refreshErrorScores() throws {
        guard config.errorDrivenDensify, step - errScoreStep >= 500, !trainSpecs.isEmpty else { return }
        errScoreStep = step
        let counts = ctx.buffer(max(n, 1) * 4, label: "errCount")
        memset(counts.contents(), 0, max(n, 1) * 4)
        for _ in 0..<min(10, trainSpecs.count) {
            let spec = trainSpecs[Int(rng.next() % UInt64(trainSpecs.count))]
            try autoreleasepool {
                try imageStore.withView(spec) { v in
                    guard let r = try renderUnlocked(view: v) else { return }
                    let hw = v.width * v.height
                    let tgt = v.target.contents().bindMemory(to: UInt8.self, capacity: hw * 4)
                    var err = [UInt8](repeating: 0, count: hw), hist = [Int](repeating: 0, count: 256)
                    r.pixels.withUnsafeBufferPointer { px in
                        for p in 0..<hw where tgt[p * 4 + 3] >= 128 {            // masked-out pixels never count
                            let o = p * 4
                            let e = (abs(Int(px[o]) - Int(tgt[o])) + abs(Int(px[o + 1]) - Int(tgt[o + 1])) + abs(Int(px[o + 2]) - Int(tgt[o + 2]))) / 3
                            err[p] = UInt8(min(e, 255)); hist[min(e, 255)] += 1
                        }
                    }
                    // threshold at the 90th percentile of this view's error (at least 4/255, so a near-perfect view adds nothing)
                    let total = hist.reduce(0, +)
                    var acc = 0, thr = 255
                    for b in stride(from: 255, through: 0, by: -1) { acc += hist[b]; if acc >= total / 10 { thr = b; break } }
                    thr = max(thr, 4)
                    let hot = ctx.buffer(hw, label: "hot")
                    let hp = hot.contents().bindMemory(to: UInt8.self, capacity: hw)
                    for p in 0..<hw { hp[p] = err[p] >= thr ? 1 : 0 }
                    // The tile lists of renderUnlocked are still in place: count contributions over the hot pixels.
                    var rp = rasterParams(for: v, bg: .zero)
                    let cb = ctx.queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder()!
                    enc.setComputePipelineState(ctx.pipeline("rasterize_errcount"))
                    enc.setBuffer(ranges, offset: 0, index: 0); enc.setBuffer(tileVals!, offset: 0, index: 1)
                    enc.setBuffer(p2d, offset: 0, index: 2); enc.setBuffer(conicO, offset: 0, index: 3)
                    enc.setBytes(&rp, length: MemoryLayout<RasterParams>.stride, index: 5)
                    enc.setBuffer(counts, offset: 0, index: 9); enc.setBuffer(hot, offset: 0, index: 10)
                    enc.dispatchThreadgroups(MTLSize(width: Int(rp.tilesX), height: Int(rp.tilesY), depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                }
            }
        }
        let c = counts.contents().bindMemory(to: UInt32.self, capacity: n)
        var mx: UInt32 = 1
        for i in 0..<n { mx = max(mx, c[i]) }
        // sqrt: a few splats cover huge error regions; keep the rest distinguishable
        errScore = (0..<n).map { sqrt(Float(c[$0]) / Float(mx)) }
    }

    private func densityWeight(_ i: Int, opacity o: Float) -> Float {
        guard config.errorDrivenDensify, i < errScore.count else { return o }
        return o * (0.25 + errScore[i])
    }

    private func mcmcDensify() {
        try? refreshErrorScores()
        let op = ptr(params[3])
        var dead: [Int] = [], weights = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let o = 1 / (1 + exp(-op[i]))
            if o <= config.pruneOpacity { dead.append(i) } else { weights[i] = densityWeight(i, opacity: o) }
        }
        // relocate dead → sampled alive
        if !dead.isEmpty {
            let src = sampleWeighted(weights, count: dead.count)
            if src.count == dead.count {
                applyRelocation(sources: src)
                for (k, d) in dead.enumerated() { copyGaussian(from: src[k], to: d); zeroMoments(d) }
                if config.longAxisSplit { spreadAlongLongAxis(sources: src, copies: dead) }
            }
        }
        // grow by 5 % up to the cap
        // 5 % per pass (3DGS-MCMC), or faster when that pace could not reach the budget before
        // densification ends (sparse initialisations).
        let passesLeft = max(1, (config.densifyStop - step) / max(config.densifyInterval, 1))
        let linear = n + (config.maxGaussians - n) / passesLeft
        let target = min(config.maxGaussians, max(Int(Double(n) * 1.05), min(linear, n * 2)))
        let add = target - n
        guard add > 0 else { return }
        var w2 = [Float](repeating: 0, count: n)
        for i in 0..<n { w2[i] = densityWeight(i, opacity: 1 / (1 + exp(-op[i]))) }
        let src = sampleWeighted(w2, count: add)
        guard !src.isEmpty else { return }
        applyRelocation(sources: src)
        let newN = n + src.count
        grow(to: newN)
        for (k, s) in src.enumerated() { copyGaussian(from: s, to: n + k); zeroMoments(n + k) }
        memset(alive.contents().advanced(by: n), 1, src.count)
        let base = n
        n = newN
        if config.longAxisSplit { spreadAlongLongAxis(sources: src, copies: (0..<src.count).map { base + $0 }) }
    }

    /// Ensures buffers can hold `count` gaussians, preserving contents.
    private func grow(to count: Int) {
        guard count > capacity else { return }
        let oldParams = params, oldM1 = m1, oldM2 = m2, oldAlive = alive!, oldStats = gradStats!
        let oldN = n
        allocGaussianBuffers(Int(Double(count) * 1.2))
        for k in 0..<5 {
            let bytes = oldN * Self.widths[k] * 4, (ra, rb) = momentRowBytes(k)
            memcpy(params[k].contents(), oldParams[k].contents(), bytes)
            memcpy(m1[k].contents(), oldM1[k].contents(), oldN * ra)
            memcpy(m2[k].contents(), oldM2[k].contents(), oldN * rb)
        }
        memcpy(alive.contents(), oldAlive.contents(), oldN)
        memcpy(gradStats.contents(), oldStats.contents(), oldN * 12)
    }

    /// Rebuilds all gaussian arrays from a list of source indices (used by ADC prune/split).
    private func gather(_ src: [Int], fresh: [Bool]) {
        let newN = src.count
        var newParams: [[Float]] = [], newM1: [[UInt8]] = [], newM2: [[UInt8]] = []
        for k in 0..<5 {
            let w = Self.widths[k], (ra, rb) = momentRowBytes(k)
            let p = ptr(params[k])
            let a = m1[k].contents().assumingMemoryBound(to: UInt8.self), b = m2[k].contents().assumingMemoryBound(to: UInt8.self)
            var np = [Float](repeating: 0, count: newN * w)
            var na = [UInt8](repeating: 0, count: newN * ra), nb = [UInt8](repeating: 0, count: newN * rb)
            for (i, s) in src.enumerated() {
                for j in 0..<w { np[i*w + j] = p[s*w + j] }
                if !fresh[i] {    // fresh rows stay all-zero = zero moments
                    for j in 0..<ra { na[i*ra + j] = a[s*ra + j] }
                    for j in 0..<rb { nb[i*rb + j] = b[s*rb + j] }
                }
            }
            newParams.append(np); newM1.append(na); newM2.append(nb)
        }
        if newN > capacity { allocGaussianBuffers(newN) }
        for k in 0..<5 {
            newParams[k].withUnsafeBytes { memcpy(params[k].contents(), $0.baseAddress!, $0.count) }
            newM1[k].withUnsafeBytes { memcpy(m1[k].contents(), $0.baseAddress!, $0.count) }
            newM2[k].withUnsafeBytes { memcpy(m2[k].contents(), $0.baseAddress!, $0.count) }
        }
        memset(alive.contents(), 1, max(newN, 1))
        memset(gradStats.contents(), 0, gradStats.length)
        n = newN
    }

    private func adaptiveDensify() {
        let gs = ptr(gradStats), sc = ptr(params[1]), op = ptr(params[3]), q = ptr(params[2]), p = ptr(params[0])
        let thr = config.absGrad ? config.densifyGradThreshold * 4 : config.densifyGradThreshold
        let percentDense: Float = 0.01 * sceneExtent
        var src: [Int] = [], fresh: [Bool] = []
        var splits: [(Int, Int)] = []  // (new index, source)
        src.reserveCapacity(n + n / 10)
        let budget = config.maxGaussians
        for i in 0..<n {
            let o = 1 / (1 + exp(-op[i]))
            let maxS = exp(max(sc[i*3], max(sc[i*3+1], sc[i*3+2])))
            // World size only, as gsplat's default strategy. A screen-size rule (wider than 10 % of a photo) was
            // here too: on close-range captures it deleted the splats of every surface a camera stood near, at
            // every densify step, so training PSNR fell for as long as densification ran (ROADMAP Q11).
            let tooBig = step > config.opacityResetInterval && maxS > 0.1 * sceneExtent
            if o < config.pruneOpacity || tooBig { continue }
            let g = gs[i*3+1] > 0 ? gs[i*3] / gs[i*3+1] : 0
            let canGrow = src.count + (n - i) < budget
            if g >= thr && canGrow {
                if maxS <= percentDense {
                    src.append(i); fresh.append(false)
                    src.append(i); fresh.append(true)              // clone
                } else {
                    splits.append((src.count, i)); src.append(i); fresh.append(true)
                    splits.append((src.count, i)); src.append(i); fresh.append(true)
                }
            } else {
                src.append(i); fresh.append(false)
            }
        }
        // Capture source values before gather overwrites buffers.
        var splitData: [(Int, SIMD3<Float>, SIMD3<Float>, SIMD4<Float>)] = []
        for (ni, s) in splits {
            splitData.append((ni, SIMD3(p[s*3], p[s*3+1], p[s*3+2]), SIMD3(sc[s*3], sc[s*3+1], sc[s*3+2]), SIMD4(q[s*4], q[s*4+1], q[s*4+2], q[s*4+3])))
        }
        gather(src, fresh: fresh)
        let np = ptr(params[0]), ns = ptr(params[1])
        for (ni, pos, ls, qq) in splitData {
            let s = SIMD3(exp(ls.x), exp(ls.y), exp(ls.z))
            let qn = simd_normalize(simd_quatf(ix: qq.y, iy: qq.z, iz: qq.w, r: qq.x))
            let e = SIMD3(rng.normal(), rng.normal(), rng.normal()) * s
            let d = qn.act(e)
            np[ni*3] = pos.x + d.x; np[ni*3+1] = pos.y + d.y; np[ni*3+2] = pos.z + d.z
            let l16 = log(Float(1.6))
            ns[ni*3] = ls.x - l16; ns[ni*3+1] = ls.y - l16; ns[ni*3+2] = ls.z - l16
        }
    }

    /// Step of the last opacity reset. For a while after one the splats are nearly transparent by design, so the
    /// held-out score and the colour-correction safeguard (which reads a dark render as "the correction has taken
    /// over") are not meaningful: both wait `opacityRecovery` steps.
    private var lastOpacityReset = -1_000_000
    static let opacityRecovery = 500
    private var recoveringFromReset: Bool { step - lastOpacityReset < Self.opacityRecovery }

    private func resetOpacity() {
        lastOpacityReset = step
        let op = ptr(params[3])
        let cap = GaussianCloud.invSigmoid(0.01)
        for i in 0..<n { op[i] = min(op[i], cap) }
        let (ra, rb) = momentRowBytes(3)
        memset(m1[3].contents(), 0, n * ra); memset(m2[3].contents(), 0, n * rb)
    }

    // MARK: full run

    /// Runs the whole optimisation. `onStatus` is called ~10×/s, `onPreview` every `previewEvery` steps.
    func run(previewEvery: Int = 200,
             onStatus: @escaping (TrainerStatus) -> Void,
             onPreview: ((SplatScene) -> Void)? = nil) throws -> GaussianCloud {
        let start = CACurrentMediaTime()
        let firstStep = step          // > 0 when resuming from a checkpoint
        var lastReport = start
        var status = TrainerStatus(totalSteps: config.iterations)
        var emaLoss: Float = 0, emaPSNR: Float = 0
        var lastEvalStep = -1
        // Divergence guard (ROADMAP milestone 0): stop rather than export a collapsed splat when training PSNR
        // falls > 4 dB below its running best for two consecutive 500-step checks, loss becomes non-finite, or
        // more than half the splats drift > 10× sceneExtent from the scene centre.
        let divGuardOn = ProcessInfo.processInfo.environment["SPLAT_NO_DIVERGENCE_GUARD"] == nil
        let sceneCenter = dataset.manifest.sceneCenter.count == 3
            ? SIMD3<Float>(dataset.manifest.sceneCenter[0], dataset.manifest.sceneCenter[1], dataset.manifest.sceneCenter[2])
            : SIMD3<Float>.zero
        var bestEmaPSNR: Float = -.infinity
        var divStrikes = 0
        while step < config.iterations {
            if isCancelled { throw TrainerError.cancelled }
            while isPaused && !isCancelled { Thread.sleep(forTimeInterval: 0.05) }
            try autoreleasepool {
                let (l, p) = try trainStep()
                if step == 1 || step % 1000 == 0 { memLog("step \(step)") }
                if step % 25 == 0 || step == config.iterations { peakAllocatedBytes = max(peakAllocatedBytes, ctx.device.currentAllocatedSize) }
                emaLoss = step <= 1 ? l : emaLoss * 0.95 + l * 0.05
                emaPSNR = step <= 1 ? p : emaPSNR * 0.95 + p * 0.05
                if divGuardOn && (!l.isFinite || !p.isFinite) {
                    throw TrainerError.diverged("non-finite loss at step \(step). Try lowering the splat cap or switching to Adaptive.")
                }
                if divGuardOn && step >= 2000 && step % 500 == 0 && !recoveringFromReset {
                    if bestEmaPSNR.isFinite && bestEmaPSNR - emaPSNR > 4.0 {
                        divStrikes += 1
                        if divStrikes >= 2 {
                            throw TrainerError.diverged(String(format: "training PSNR fell %.1f dB below its best (%.1f → %.1f dB at step %d). Try lowering the splat cap or switching to Adaptive.",
                                                               bestEmaPSNR - emaPSNR, bestEmaPSNR, emaPSNR, step))
                        }
                    } else {
                        divStrikes = 0
                    }
                    bestEmaPSNR = max(bestEmaPSNR, emaPSNR)
                    // Check for out-of-bounds splat drift (sample up to 50k splats).
                    let bound2 = (10 * sceneExtent) * (10 * sceneExtent)
                    let posP = ptr(params[0])
                    let strideN = max(1, n / 50_000)
                    var sampled = 0, outside = 0
                    var i = 0
                    while i < n {
                        let d = SIMD3(posP[i*3], posP[i*3+1], posP[i*3+2]) - sceneCenter
                        if !d.x.isFinite || !d.y.isFinite || !d.z.isFinite || simd_length_squared(d) > bound2 { outside += 1 }
                        sampled += 1; i += strideN
                    }
                    if sampled > 0 && Float(outside) / Float(sampled) > 0.5 {
                        throw TrainerError.diverged(String(format: "%.0f %% of splats left the scene bounds by step %d. Try lowering the splat cap or checking the camera poses.",
                                                           100 * Float(outside) / Float(sampled), step))
                    }
                }
                if config.evalInterval > 0 && step % config.evalInterval == 0 && !recoveringFromReset {
                    status.evalPSNR = try evaluate()
                    lastEvalStep = step
                    try guardColourCorrection()
                    status.colourNote = colourNote
                }
                if let onPreview, previewEvery > 0, step % previewEvery == 0 { onPreview(makeScene()) }
                let now = CACurrentMediaTime()
                if now - lastReport > 0.1 || step == config.iterations {
                    lastReport = now
                    status.step = step
                    status.loss = emaLoss
                    status.psnr = emaPSNR
                    status.numGaussians = n
                    status.elapsed = now - start
                    status.itersPerSecond = Double(step - firstStep) / max(status.elapsed, 1e-6)
                    status.eta = Double(config.iterations - step) / max(status.itersPerSecond, 1e-6)
                    status.shDegree = activeSHDegree
                    status.transientFraction = transientFraction
                    status.normalLoss = normalLoss; status.normalCoverage = normalCoverage
                    status.phase = step < config.densifyStop ? "Optimising & densifying" : "Refining"
                    onStatus(status)
                }
            }
        }
        if config.evalInterval > 0 && lastEvalStep != step { status.evalPSNR = try evaluate(); onStatus(status) }
        if ProcessInfo.processInfo.environment["SPLAT_TRAIN_MEMLOG"] != nil {
            let b = perSplatBufferBytes()
            fputs(String(format: "memory: optimizerPrecision %@  peak GPU allocated %.1f MB  splats %d (capacity %d)  per-splat buffers %d B/splat (Adam state %d B/splat)\n",
                         config.optimizerPrecision, Double(peakAllocatedBytes) / 1_048_576, n, capacity, b.total, b.moments), stderr)
        }
        imageStore.clearAll()
        renderOut = nil
        memLog("training done")
        // ROADMAP Q2: drop splats that never contribute >= 1/255 to any pixel of any training view.
        // Strictly lossless (+0.00 dB on room and van ordinary/low splits) while removing 8-16% completely
        // invisible splats before writing the PLY.
        var exportPeaks: [Float]? = nil
        let exportPeakThr: Float = 1.0 / 255.0
        if ProcessInfo.processInfo.environment["SPLAT_NO_EXPORT_CLEAN"] == nil, !trainSpecs.isEmpty, n > 0 {
            status.phase = "Cleaning invisible splats"
            onStatus(status)
            exportPeaks = try peakContributionLive(trainOnly: true)
        }
        let dropDead = config.strategy == .mcmc || config.opacityBinaryReg > 0
        let result = snapshot(minOpacity: dropDead ? config.pruneOpacity : nil, peaks: exportPeaks, minPeak: exportPeakThr)
        memLog("snapshot")
        return result
    }
}
