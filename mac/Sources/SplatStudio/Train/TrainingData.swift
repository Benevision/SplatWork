import Foundation
import Metal
import ImageIO
import CoreGraphics
import simd

/// Lightweight metadata for one dataset view; pixels are decoded on demand by `ViewImageStore`.
final class ViewSpec: @unchecked Sendable {
    let viewIdx: Int                   // index in MetalTrainer.viewSpecs (stable across progressive levels)
    let camera: DatasetCamera          // intrinsics scaled to maxImageSize
    let width: Int
    let height: Int
    let worldToCam: simd_float4x4
    let holdout: Bool
    let imageURL: URL
    let maskURL: URL?
    let skyURL: URL?
    let depth: MTLBuffer?              // float, depthWidth × depthHeight (small: ~192 KB at 256×192)
    let depthSize: SIMD2<UInt32>
    let depthPredicted: Bool
    var hasSky: Bool { skyURL != nil }

    init(viewIdx: Int, camera: DatasetCamera, width: Int, height: Int, imageURL: URL, maskURL: URL?, skyURL: URL?,
         depth: MTLBuffer?, depthSize: SIMD2<UInt32>, depthPredicted: Bool, holdout: Bool) {
        self.viewIdx = viewIdx; self.camera = camera; self.width = width; self.height = height
        self.worldToCam = camera.c2w.inverse; self.holdout = holdout
        self.imageURL = imageURL; self.maskURL = maskURL; self.skyURL = skyURL
        self.depth = depth; self.depthSize = depthSize; self.depthPredicted = depthPredicted
    }
}

/// A materialised training view uploaded to the GPU (unified memory, single copy).
final class TrainView: @unchecked Sendable {
    let viewIdx: Int
    let camera: DatasetCamera          // intrinsics scaled to this resolution
    let width: Int
    let height: Int
    let target: MTLBuffer              // uchar4 RGBA; A = mask (255 keep)
    let depth: MTLBuffer?              // float, depthWidth × depthHeight
    let depthSize: SIMD2<UInt32>
    let worldToCam: simd_float4x4
    let holdout: Bool
    /// Sky mask (uchar per pixel, > 127 = sky; learned skybox) and its sky-pixel count, when the photo has one.
    var sky: MTLBuffer?
    var skyCount = 0
    /// The depth map was predicted by a depth model (no sensor): used for the flat-surfaces loss, not the depth loss.
    var depthPredicted = false

    init(viewIdx: Int = -1, camera: DatasetCamera, width: Int, height: Int, target: MTLBuffer, depth: MTLBuffer?, depthSize: SIMD2<UInt32>, holdout: Bool) {
        self.viewIdx = viewIdx; self.camera = camera; self.width = width; self.height = height
        self.target = target; self.depth = depth; self.depthSize = depthSize
        self.worldToCam = camera.c2w.inverse
        self.holdout = holdout
    }
}

/// Bounded LRU + background-prefetching image store for training views.
///
/// Small datasets (total decoded RGBA ≤ budget) stay cached in unified memory after first decode.
/// Large datasets stream from disk via a 4-thread background prefetch queue into a small pool of
/// recycled `MTLBuffer`s, avoiding both gigabytes of resident images and kernel zero-fill churn.
final class ViewImageStore: @unchecked Sendable {
    private struct Key: Hashable { let viewIdx: Int; let factor: Int }
    private struct Entry {
        let view: TrainView
        let bytes: Int
        var lastUse: UInt64
        var inUse: Int
    }
    private final class InFlight {
        let group = DispatchGroup()
        var result: Result<TrainView, Error>?
    }

    let ctx: MetalContext
    let budgetBytes: Int
    private let lock = NSLock()
    private var cache: [Key: Entry] = [:]
    private var inFlight: [Key: InFlight] = [:]
    private var freeBuffers: [Int: [MTLBuffer]] = [:]
    private var cachedBytes = 0
    private var clock: UInt64 = 0
    private var cleared = false
    private let decodeQueue = DispatchQueue(label: "splatwork.viewdecode", qos: .userInitiated, attributes: .concurrent)
    private let decodeLimit = DispatchSemaphore(value: min(max(ProcessInfo.processInfo.activeProcessorCount / 2, 4), 8))
    private static let maxPoolPerSize = 8
    private static let maxInFlight = 8

    init(ctx: MetalContext, budgetBytes: Int? = nil) {
        self.ctx = ctx
        if let b = budgetBytes {
            self.budgetBytes = max(b, 32 * 1024 * 1024)
        } else if let envMB = ProcessInfo.processInfo.environment["SPLAT_IMAGE_CACHE_MB"].flatMap(Int.init), envMB > 0 {
            self.budgetBytes = envMB * 1024 * 1024
        } else {
            #if os(iOS)
            self.budgetBytes = 64 * 1024 * 1024
            #else
            self.budgetBytes = 256 * 1024 * 1024
            #endif
        }
    }

    /// Runs `body` with a pinned, decoded `TrainView` at `1 / factor` resolution.
    func withView<R>(_ spec: ViewSpec, factor: Int = 1, _ body: (TrainView) throws -> R) throws -> R {
        let f = max(factor, 1)
        let v = try checkout(spec, factor: f)
        defer { release(spec, factor: f) }
        return try body(v)
    }

    /// Asynchronously decodes upcoming `(spec, factor)` pairs into the cache while the GPU runs.
    func prefetch(_ items: [(ViewSpec, Int)]) {
        for (spec, rawF) in items {
            let f = max(rawF, 1)
            let key = Key(viewIdx: spec.viewIdx, factor: f)
            lock.lock()
            if cleared || cache[key] != nil || inFlight[key] != nil || inFlight.count >= Self.maxInFlight {
                lock.unlock()
                continue
            }
            let flight = InFlight()
            flight.group.enter()
            inFlight[key] = flight
            lock.unlock()

            decodeQueue.async { [weak self] in
                guard let self else { flight.group.leave(); return }
                self.decodeLimit.wait()
                defer { self.decodeLimit.signal() }
                let res: Result<TrainView, Error> = autoreleasepool {
                    Result { try self.decode(spec, factor: f) }
                }
                self.lock.lock()
                flight.result = res
                self.inFlight.removeValue(forKey: key)
                if !self.cleared, case .success(let v) = res {
                    self.insertLocked(key: key, view: v, pin: false)
                }
                self.lock.unlock()
                flight.group.leave()
            }
        }
    }

    /// Drops cached entries for other progressive-resolution factors and trims unused pooled buffers.
    func evictOtherFactors(keeping factor: Int) {
        let f = max(factor, 1)
        lock.lock()
        let dropKeys = cache.keys.filter { $0.factor != f && (cache[$0]?.inUse ?? 0) == 0 }
        for k in dropKeys {
            if let e = cache.removeValue(forKey: k) { cachedBytes -= e.bytes }
        }
        // Drop pooled buffers that belong to old resolution sizes.
        freeBuffers.removeAll()
        lock.unlock()
    }

    /// Waits for any background decodes and releases all cached and pooled image buffers.
    func clearAll() {
        lock.lock()
        cleared = true
        let pending = Array(inFlight.values)
        lock.unlock()
        for f in pending { f.group.wait() }
        lock.lock()
        cache.removeAll()
        freeBuffers.removeAll()
        cachedBytes = 0
        lock.unlock()
    }

    private func checkout(_ spec: ViewSpec, factor: Int) throws -> TrainView {
        let key = Key(viewIdx: spec.viewIdx, factor: factor)
        while true {
            lock.lock()
            cleared = false
            if var e = cache[key] {
                clock &+= 1; e.lastUse = clock; e.inUse += 1
                cache[key] = e
                lock.unlock()
                return e.view
            }
            if let flight = inFlight[key] {
                lock.unlock()
                flight.group.wait()
                // If another thread evicted it before we re-acquired, or if it failed, check result or loop.
                if case .failure(let err) = flight.result { throw err }
                continue
            }
            let flight = InFlight()
            flight.group.enter()
            inFlight[key] = flight
            lock.unlock()

            let res: Result<TrainView, Error> = autoreleasepool {
                Result { try self.decode(spec, factor: factor) }
            }
            lock.lock()
            flight.result = res
            inFlight.removeValue(forKey: key)
            switch res {
            case .success(let v):
                insertLocked(key: key, view: v, pin: true)
                lock.unlock()
                flight.group.leave()
                return v
            case .failure(let err):
                lock.unlock()
                flight.group.leave()
                throw err
            }
        }
    }

    private func release(_ spec: ViewSpec, factor: Int) {
        let key = Key(viewIdx: spec.viewIdx, factor: factor)
        lock.lock()
        if var e = cache[key] {
            e.inUse = max(0, e.inUse - 1)
            cache[key] = e
        }
        evictLocked()
        lock.unlock()
    }

    private func insertLocked(key: Key, view: TrainView, pin: Bool) {
        let bytes = view.target.length + (view.sky?.length ?? 0)
        clock &+= 1
        if let prev = cache.removeValue(forKey: key) { cachedBytes -= prev.bytes }
        cache[key] = Entry(view: view, bytes: bytes, lastUse: clock, inUse: pin ? 1 : 0)
        cachedBytes += bytes
        evictLocked()
    }

    private func evictLocked() {
        while cachedBytes > budgetBytes {
            var oldestKey: Key? = nil
            var oldestTime: UInt64 = .max
            for (k, e) in cache where e.inUse == 0 {
                if e.lastUse < oldestTime { oldestTime = e.lastUse; oldestKey = k }
            }
            guard let victim = oldestKey, let e = cache.removeValue(forKey: victim) else { break }
            cachedBytes -= e.bytes
            recycleLocked(e.view.target)
            if let s = e.view.sky { recycleLocked(s) }
        }
    }

    private func acquireBuffer(length: Int, label: String) -> MTLBuffer {
        let need = max(length, 16)
        lock.lock()
        if var list = freeBuffers[need], let b = list.popLast() {
            freeBuffers[need] = list
            lock.unlock()
            return b
        }
        lock.unlock()
        return ctx.buffer(need, label: label)
    }

    private func recycleLocked(_ buf: MTLBuffer) {
        let len = buf.length
        var list = freeBuffers[len] ?? []
        if list.count < Self.maxPoolPerSize {
            list.append(buf)
            freeBuffers[len] = list
        }
    }

    private func decode(_ spec: ViewSpec, factor: Int) throws -> TrainView {
        let w = factor > 1 ? max(8, spec.width / factor) : spec.width
        let h = factor > 1 ? max(8, spec.height / factor) : spec.height
        let srcOpts: [CFString: Any] = [kCGImageSourceShouldCache: false]
        guard let src = CGImageSourceCreateWithURL(spec.imageURL as CFURL, srcOpts as CFDictionary) else {
            throw FormatError.invalid("cannot open \(spec.camera.image)")
        }
        let thumbOpts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: max(w, h),
            kCGImageSourceCreateThumbnailWithTransform: false,
            kCGImageSourceShouldCache: false,
            kCGImageSourceShouldCacheImmediately: false,
        ]
        guard let img = CGImageSourceCreateThumbnailAtIndex(src, 0, thumbOpts as CFDictionary)
                ?? CGImageSourceCreateImageAtIndex(src, 0, srcOpts as CFDictionary) else {
            throw FormatError.invalid("cannot decode \(spec.camera.image)")
        }
        let buf = acquireBuffer(length: w * h * 4, label: factor > 1 ? "target/\(factor)" : "target")
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let cg = CGContext(data: buf.contents(), width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: cs,
                                 bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
            throw FormatError.invalid("context")
        }
        cg.interpolationQuality = .high
        cg.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        let px = buf.contents().bindMemory(to: UInt8.self, capacity: w * h * 4)
        for i in 0..<(w * h) { px[i * 4 + 3] = 255 }

        if let mURL = spec.maskURL,
           let msrc = CGImageSourceCreateWithURL(mURL as CFURL, srcOpts as CFDictionary),
           let mimg = CGImageSourceCreateImageAtIndex(msrc, 0, srcOpts as CFDictionary) {
            var gray = [UInt8](repeating: 255, count: w * h)
            let gs = CGColorSpaceCreateDeviceGray()
            gray.withUnsafeMutableBytes { raw in
                if let gc = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w, space: gs,
                                      bitmapInfo: CGImageAlphaInfo.none.rawValue) {
                    gc.draw(mimg, in: CGRect(x: 0, y: 0, width: w, height: h))
                }
            }
            for i in 0..<(w * h) { px[i * 4 + 3] = gray[i] }
        }

        var skyBuf: MTLBuffer? = nil, skyCount = 0
        if let sURL = spec.skyURL,
           let ssrc = CGImageSourceCreateWithURL(sURL as CFURL, srcOpts as CFDictionary),
           let simg = CGImageSourceCreateImageAtIndex(ssrc, 0, srcOpts as CFDictionary) {
            let b = acquireBuffer(length: w * h, label: factor > 1 ? "sky/\(factor)" : "sky")
            memset(b.contents(), 0, w * h)
            if let gc = CGContext(data: b.contents(), width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                                  space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) {
                gc.interpolationQuality = .high
                gc.draw(simg, in: CGRect(x: 0, y: 0, width: w, height: h))
            }
            let sp = b.contents().bindMemory(to: UInt8.self, capacity: w * h)
            for i in 0..<(w * h) where sp[i] > 127 { skyCount += 1 }
            skyBuf = b
        }

        var c = spec.camera
        if factor > 1 {
            let sx = Float(w) / Float(spec.width), sy = Float(h) / Float(spec.height)
            c.fx *= sx; c.fy *= sy; c.cx = (c.cx + 0.5) * sx - 0.5; c.cy = (c.cy + 0.5) * sy - 0.5
            c.width = w; c.height = h
        }
        let view = TrainView(viewIdx: spec.viewIdx, camera: c, width: w, height: h, target: buf,
                             depth: spec.depth, depthSize: spec.depthSize, holdout: spec.holdout)
        view.sky = skyBuf; view.skyCount = skyCount; view.depthPredicted = spec.depthPredicted
        return view
    }
}

enum TrainingDataLoader {
    /// Builds lightweight `ViewSpec` descriptors (scaled intrinsics, file paths, depth buffers) without
    /// eagerly decoding every photo into RAM.
    static func loadSpecs(dataset: PreparedDataset, config: TrainingConfig, ctx: MetalContext,
                          priors: [Int: MonoDepth.Map] = [:]) throws -> [ViewSpec] {
        var cams = dataset.manifest.cameras
        if let ids = config.cameraIds { let s = Set(ids); cams = cams.filter { s.contains($0.id) } }
        let fm = FileManager.default
        var specs: [ViewSpec] = []
        specs.reserveCapacity(cams.count)
        for (idx, cam) in cams.enumerated() {
            try autoreleasepool {
                let url = dataset.url(cam.image)
                guard fm.fileExists(atPath: url.path) else { throw FormatError.invalid("cannot open \(cam.image)") }
                let longest = max(cam.width, cam.height)
                let scale = longest > config.maxImageSize ? Double(config.maxImageSize) / Double(longest) : 1
                let w = max(1, Int((Double(cam.width) * scale).rounded()))
                let h = max(1, Int((Double(cam.height) * scale).rounded()))
                var c = cam
                let sx = Float(w) / Float(cam.width), sy = Float(h) / Float(cam.height)
                c.fx *= sx; c.fy *= sy; c.cx *= sx; c.cy *= sy; c.width = w; c.height = h
                var depthBuf: MTLBuffer? = nil
                var dsize = SIMD2<UInt32>(1, 1)
                if let d = cam.depth, let dw = cam.depthWidth, let dh = cam.depthHeight {
                    let values = try PreparedDataset.readDepth(dataset.url(d), width: dw, height: dh)
                    depthBuf = ctx.buffer(values, label: "depth")
                    dsize = SIMD2(UInt32(dw), UInt32(dh))
                }
                var predicted = false
                if depthBuf == nil, let prior = priors[cam.id] {
                    depthBuf = ctx.buffer(prior.values, label: "predicted depth")
                    dsize = SIMD2(UInt32(prior.width), UInt32(prior.height))
                    predicted = true
                }
                let maskURL = cam.mask.map { dataset.url($0) }
                let skyURL = cam.sky.map { dataset.url($0) }
                specs.append(ViewSpec(viewIdx: idx, camera: c, width: w, height: h, imageURL: url, maskURL: maskURL, skyURL: skyURL,
                                      depth: depthBuf, depthSize: dsize, depthPredicted: predicted, holdout: cam.holdout ?? false))
            }
        }
        return specs
    }
}

/// Builds the initial gaussians from a point cloud (or randomly).
enum GaussianInitializer {
    static func fromPoints(_ pc: PointCloud, config: TrainingConfig) -> GaussianCloud {
        var pts = pc.points, cols = pc.colors
        if let r = config.region {
            let lo = SIMD3(r.min[0], r.min[1], r.min[2]), hi = SIMD3(r.max[0], r.max[1], r.max[2])
            let m = (hi - lo) * r.margin
            var p2: [SIMD3<Float>] = [], c2: [SIMD3<UInt8>] = []
            for (i, p) in pts.enumerated() where all(p .>= lo - m) && all(p .<= hi + m) { p2.append(p); c2.append(i < cols.count ? cols[i] : SIMD3(128, 128, 128)) }
            pts = p2; cols = c2
            if pts.isEmpty {
                // A block with no triangulated points (foliage, sky-facing, textureless): start from a uniform
                // fill of its box instead of nothing (the iPhone trained such a block to 0 splats).
                var rng = SplitMix64(seed: UInt64(config.seed) &+ 11)
                let n = min(50_000, max(config.maxGaussians / 10, 1_000))
                for _ in 0..<n {
                    pts.append(lo - m + SIMD3(rng.uniform(), rng.uniform(), rng.uniform()) * (hi - lo + 2 * m))
                    cols.append(SIMD3(128, 128, 128))
                }
            }
        }
        // Sparse SfM clouds (Apple Object Capture yields ~1–5 k points) are topped up so densification
        // starts from a useful population: jittered copies of real points at their local spacing, plus a
        // light uniform fill of the points' bounding region for background the solver didn't triangulate.
        let floor = min(100_000, max(config.maxGaussians / 10, 1))
        if pts.count > 0 && pts.count < floor {
            var rng = SplitMix64(seed: UInt64(config.seed) &+ 7)
            let d2 = KNN.meanSquaredDistance3(pts)
            var lo = pts[0], hi = pts[0]
            for p in pts { lo = simd_min(lo, p); hi = simd_max(hi, p) }
            let extra = floor - pts.count
            let fillCount = extra / 5
            let base = pts.count
            for k in 0..<(extra - fillCount) {
                let i = k % base
                let sigma = sqrt(max(d2[i], 1e-10))
                pts.append(pts[i] + SIMD3(rng.normal(), rng.normal(), rng.normal()) * sigma)
                cols.append(i < cols.count ? cols[i] : SIMD3(128, 128, 128))
            }
            let ext = hi - lo
            for _ in 0..<fillCount {
                pts.append(lo - ext * 0.25 + SIMD3(rng.uniform(), rng.uniform(), rng.uniform()) * ext * 1.5)
                cols.append(SIMD3(128, 128, 128))
            }
        }
        // Cap the initial count to the budget (keep a uniform random subset).
        if pts.count > config.maxGaussians {
            var rng = SplitMix64(seed: UInt64(config.seed))
            var idx = Array(0..<pts.count)
            for i in 0..<config.maxGaussians { let j = i + Int(rng.next() % UInt64(idx.count - i)); idx.swapAt(i, j) }
            let keep = idx.prefix(config.maxGaussians)
            pts = keep.map { pts[$0] }; cols = keep.map { $0 < cols.count ? cols[$0] : SIMD3(128, 128, 128) }
        }
        let n = pts.count
        var g = GaussianCloud(count: n, shDegree: config.shDegree)
        g.antialiased = config.antialiased
        let d2 = KNN.meanSquaredDistance3(pts)
        let logit = GaussianCloud.invSigmoid(config.initialOpacity)
        for i in 0..<n {
            let p = pts[i]
            g.positions[i*3] = p.x; g.positions[i*3+1] = p.y; g.positions[i*3+2] = p.z
            let s = log(max(sqrt(d2[i]), 1e-7))
            g.scales[i*3] = s; g.scales[i*3+1] = s; g.scales[i*3+2] = s
            g.opacities[i] = logit
            let c = i < cols.count ? SIMD3<Float>(Float(cols[i].x), Float(cols[i].y), Float(cols[i].z)) / 255 : SIMD3(repeating: 0.5)
            g.sh[i*48] = (c.x - 0.5) / GaussianCloud.C0
            g.sh[i*48+1] = (c.y - 0.5) / GaussianCloud.C0
            g.sh[i*48+2] = (c.z - 0.5) / GaussianCloud.C0
        }
        return g
    }

    static func random(count: Int, center: SIMD3<Float>, extent: Float, config: TrainingConfig) -> GaussianCloud {
        var rng = SplitMix64(seed: UInt64(config.seed))
        var pc = PointCloud()
        for _ in 0..<count {
            let p = SIMD3<Float>(rng.uniform() * 2 - 1, rng.uniform() * 2 - 1, rng.uniform() * 2 - 1) * extent * 3 + center
            pc.points.append(p)
            pc.colors.append(SIMD3(UInt8(rng.next() & 255), UInt8(rng.next() & 255), UInt8(rng.next() & 255)))
        }
        return fromPoints(pc, config: config)
    }
}

/// Mean squared distance to the three nearest neighbours, via a uniform hash grid.
enum KNN {
    static func meanSquaredDistance3(_ pts: [SIMD3<Float>]) -> [Float] {
        let n = pts.count
        guard n > 3 else { return [Float](repeating: 0.01, count: n) }
        var lo = pts[0], hi = pts[0]
        for p in pts { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        let ext = simd_max(hi - lo, SIMD3(repeating: 1e-6))
        let vol = ext.x * ext.y * ext.z
        var cell = cbrt(vol / Float(n) * 4)
        if !cell.isFinite || cell <= 0 { cell = max(ext.max() / 100, 1e-6) }
        struct Key: Hashable { var x: Int32; var y: Int32; var z: Int32 }
        func key(_ p: SIMD3<Float>) -> Key {
            let q = (p - lo) / cell
            return Key(x: Int32(q.x), y: Int32(q.y), z: Int32(q.z))
        }
        var grid: [Key: [Int32]] = [:]
        grid.reserveCapacity(n)
        for (i, p) in pts.enumerated() { grid[key(p), default: []].append(Int32(i)) }
        var out = [Float](repeating: 0, count: n)
        let lockedGrid = grid
        DispatchQueue.concurrentPerform(iterations: 64) { chunk in
            let start = n * chunk / 64, end = n * (chunk + 1) / 64
            for i in start..<end {
                let p = pts[i]
                let k = key(p)
                var best = SIMD3<Float>(repeating: .infinity)
                var ring: Int32 = 1
                while true {
                    for dx in -ring...ring { for dy in -ring...ring { for dz in -ring...ring {
                        if ring > 1 && abs(dx) < ring && abs(dy) < ring && abs(dz) < ring { continue }
                        guard let list = lockedGrid[Key(x: k.x + dx, y: k.y + dy, z: k.z + dz)] else { continue }
                        for j in list where Int(j) != i {
                            let d = simd_distance_squared(p, pts[Int(j)])
                            if d < best.z {
                                if d < best.x { best = SIMD3(d, best.x, best.y) }
                                else if d < best.y { best = SIMD3(best.x, d, best.y) }
                                else { best.z = d }
                            }
                        }
                    }}}
                    // Points beyond `ring` cells are at least (ring) * cell away.
                    let bound = Float(ring) * cell
                    if best.z <= bound * bound || ring >= 4 { break }
                    ring += 1
                }
                let m = best.z.isFinite ? (best.x + best.y + best.z) / 3 : (best.x.isFinite ? best.x : cell * cell)
                out[i] = max(m, 1e-12)
            }
        }
        return out
    }
}

struct SplitMix64 {
    var state: UInt64
    init(seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func uniform() -> Float { Float(next() >> 40) / Float(1 << 24) }
    mutating func normal() -> Float {
        let u1 = max(uniform(), 1e-7), u2 = uniform()
        return sqrt(-2 * log(u1)) * cos(2 * .pi * u2)
    }
}
