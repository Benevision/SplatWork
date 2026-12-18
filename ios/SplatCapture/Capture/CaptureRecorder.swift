import CoreImage
import CoreVideo
import Foundation
import ImageIO
import os
import simd

/// Everything needed to persist one keyframe. The pixel buffer is our own copy.
struct KeyframeJob: @unchecked Sendable {
    var timestamp: TimeInterval
    var pixelBuffer: CVPixelBuffer
    /// fx, fy, cx, cy scaled to the pixel buffer's resolution.
    var intrinsics: SIMD4<Float>
    var cameraToWorld: simd_float4x4
    var trackingState: String
    var exposureDuration: Double?
    var iso: Double?
    var sharpness: Float?
    var depth: DepthSample?
    /// Pose / intrinsics (at `depthImageSize`) of the frame the depth came from — differs
    /// from the colour frame only for high-resolution stills that carry no depth.
    var depthCameraToWorld: simd_float4x4
    var depthIntrinsics: SIMD4<Float>
    var depthImageSize: SIMD2<Float>
}

struct CaptureSummary: Sendable {
    let url: URL
    let name: String
    let frameCount: Int
    let bytes: Int64
    let pointCount: Int
    let duration: TimeInterval
    /// Keyframes this recording added to an earlier capture; nil for a new one.
    var added: Int? = nil
}

enum CaptureError: LocalizedError {
    case noFrames
    case cannotCreate(String)
    case cannotContinue(String)
    case nothingAdded

    var errorDescription: String? {
        switch self {
        case .noFrames: "No keyframes were captured, so nothing was saved. Move the phone slowly around the subject while recording."
        case .cannotCreate(let s): "Could not create the capture folder: \(s)"
        case .cannotContinue(let s): "This capture can't be continued: \(s)"
        case .nothingAdded: "No keyframes were added. The capture is unchanged."
        }
    }
}

/// Owns one capture bundle on disk. `submit` is called from the AR delegate queue;
/// all encoding and file IO happens on a private serial queue.
final class CaptureRecorder: @unchecked Sendable {
    let directory: URL
    let name: String
    let settings: CaptureSettings
    let createdAt: Date
    let hasLiDAR: Bool
    /// The capture being added to, as it was before this recording; nil for a new capture.
    private let original: CaptureManifest?
    private let sessionNumber: Int

    private let queue = DispatchQueue(label: "splatcapture.writer", qos: .userInitiated)
    private let pendingCount = OSAllocatedUnfairLock(initialState: 0)
    private let byteCount = OSAllocatedUnfairLock<Int64>(initialState: 0)
    private let savedCount = OSAllocatedUnfairLock(initialState: 0)
    private let maxPending: Int

    // Writer-queue state
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
    private var frames: [ManifestFrame] = []
    private var imageSize: (Int, Int)?
    private var depthSize: (Int, Int)?
    private let fusion: PointFusion?
    private var lastSnapshot: TimeInterval = 0
    private var wroteThumbnail = false
    private var firstTimestamp: TimeInterval?
    private var lastTimestamp: TimeInterval = 0
    /// Files written by this recording: what a discard removes when it continues an earlier capture.
    private var addedFiles: [URL] = []
    /// Added to this session's timestamps, so they come after the earlier frames' (the clock restarts with the phone).
    private var timeOffset: TimeInterval?
    /// Size of this session's images.
    private var sessionImageSize: (Int, Int)?

    /// Delegate-queue only.
    private(set) var submittedCount = 0

    /// ARKit's map of the place (an archived `ARWorldMap`), for continuing the scan later. Stays on the phone.
    static let worldMapName = "worldmap.arkit"
    /// From where each point of points.ply was seen, so a continued scan keeps its coverage colours.
    static let viewsName = "points.views"
    /// Files only this phone has a use for: left out when a capture is sent or shared.
    static let localFiles: Set<String> = [worldMapName, viewsName]
    /// The earlier points.ply of a continued capture, kept until the app is closed so the addition can be undone.
    private var earlierPoints: [(kept: URL, name: String)] = []

    var onPoints: (@Sendable (PointSnapshot) -> Void)?

    /// Keyframes of the capture being continued, for the preview and the coverage hints.
    var earlierPoses: [simd_float4x4] {
        (original?.frames ?? []).compactMap { Self.pose($0.cameraToWorld) }
    }

    /// Frames already in the capture when this recording began.
    var earlierFrames: Int { original?.frames.count ?? 0 }

    init(directory: URL, name: String, settings: CaptureSettings, hasLiDAR: Bool, largeFrames: Bool) throws {
        self.directory = directory
        self.name = name
        self.settings = settings
        self.hasLiDAR = hasLiDAR
        createdAt = Date()
        original = nil
        sessionNumber = 0
        maxPending = largeFrames ? 2 : 4
        fusion = (hasLiDAR && settings.buildPointCloud)
            ? PointFusion(voxelSize: settings.voxelSizeCm / 100,
                          minConfidence: UInt8(settings.minConfidence.rawValue),
                          maxDepth: settings.maxDepth)
            : nil
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: directory.appendingPathComponent("images"), withIntermediateDirectories: true)
            if hasLiDAR {
                try fm.createDirectory(at: directory.appendingPathComponent("depth"), withIntermediateDirectories: true)
                if settings.saveConfidence {
                    try fm.createDirectory(at: directory.appendingPathComponent("confidence"), withIntermediateDirectories: true)
                }
            }
        } catch {
            throw CaptureError.cannotCreate(error.localizedDescription)
        }
    }

    /// Continues a saved capture: new frames, depth and points are added to it, in the same ARKit world (the caller
    /// makes sure of that). Nothing that is already there is rewritten until `finish`.
    init(continuing directory: URL, settings: CaptureSettings, hasLiDAR: Bool, largeFrames: Bool,
         onPoints: (@Sendable (PointSnapshot) -> Void)?) throws {
        let m: CaptureManifest
        do {
            m = try ManifestCoding.decoder().decode(CaptureManifest.self, from: Data(contentsOf: directory.appendingPathComponent("manifest.json")))
        } catch { throw CaptureError.cannotContinue("its manifest couldn't be read.") }
        guard m.source == "iphone" else { throw CaptureError.cannotContinue("it wasn't made with the LiDAR mode of this app.") }
        self.directory = directory
        self.name = m.name
        self.settings = settings
        self.hasLiDAR = hasLiDAR
        createdAt = m.createdAt
        original = m
        sessionNumber = (m.frames.compactMap(\.session).max() ?? 0) + 1
        maxPending = largeFrames ? 2 : 4
        frames = m.frames
        imageSize = (m.imageWidth, m.imageHeight)
        if let w = m.depthWidth, let h = m.depthHeight { depthSize = (w, h) }
        wroteThumbnail = FileManager.default.fileExists(atPath: directory.appendingPathComponent("thumbnail.jpg").path)
        let cloud = SavedCloud(contentsOf: directory.appendingPathComponent("points.ply"),
                               views: directory.appendingPathComponent(Self.viewsName))
        fusion = (hasLiDAR && settings.buildPointCloud)
            ? PointFusion(voxelSize: cloud?.voxel ?? settings.voxelSizeCm / 100,
                          minConfidence: UInt8(settings.minConfidence.rawValue), maxDepth: settings.maxDepth)
            : nil
        do {
            for d in ["images"] + (hasLiDAR ? ["depth"] + (settings.saveConfidence ? ["confidence"] : []) : []) {
                try FileManager.default.createDirectory(at: directory.appendingPathComponent(d), withIntermediateDirectories: true)
            }
        } catch { throw CaptureError.cannotCreate(error.localizedDescription) }
        self.onPoints = onPoints
        // the earlier points, and from where they were seen, go in before the first new frame
        queue.async { [self] in
            guard let fusion, let cloud else { return }
            fusion.seed(cloud)
            onPoints?(fusion.snapshot(maxPoints: 160_000))
        }
    }

    private static func pose(_ c: [Float]) -> simd_float4x4? {
        guard c.count == 16 else { return nil }
        return simd_float4x4(columns: (SIMD4(c[0], c[1], c[2], c[3]), SIMD4(c[4], c[5], c[6], c[7]),
                                       SIMD4(c[8], c[9], c[10], c[11]), SIMD4(c[12], c[13], c[14], c[15])))
    }

    var canAccept: Bool {
        let limit = maxPending
        return pendingCount.withLock { $0 < limit }
    }

    var bytesWritten: Int64 { byteCount.withLock { $0 } }
    var framesSaved: Int { savedCount.withLock { $0 } }

    /// Call from the delegate queue.
    func submit(_ job: KeyframeJob) {
        submittedCount += 1
        pendingCount.withLock { $0 += 1 }
        queue.async { [self] in
            autoreleasepool { process(job) }
            pendingCount.withLock { $0 -= 1 }
        }
    }

    /// Writes points.ply + manifest.json once all queued frames are saved.
    func finish(worldMap: Data? = nil, completion: @escaping @Sendable (Result<CaptureSummary, any Error>) -> Void) {
        queue.async { [self] in
            if original != nil, frames.count == earlierFrames {
                completion(.failure(CaptureError.nothingAdded))      // nothing was written: the capture is as it was
                return
            }
            if frames.isEmpty {
                try? FileManager.default.removeItem(at: directory)
                completion(.failure(CaptureError.noFrames))
                return
            }
            do {
                var points = 0
                if let fusion, fusion.count > 0 {
                    let url = directory.appendingPathComponent("points.ply")
                    if original != nil { keepEarlier(["points.ply", Self.viewsName]) }
                    try fusion.writePLY(to: url)
                    try? fusion.writeViews(to: directory.appendingPathComponent(Self.viewsName))
                    points = fusion.count
                    addBytes(fileSize(url))
                }
                try writeManifest()
                if let worldMap { try? worldMap.write(to: directory.appendingPathComponent(Self.worldMapName), options: .atomic) }
                let summary = CaptureSummary(
                    url: directory, name: name, frameCount: frames.count,
                    bytes: original == nil ? bytesWritten : CaptureStore.directorySize(directory), pointCount: points,
                    duration: lastTimestamp - (firstTimestamp ?? lastTimestamp),
                    added: original == nil ? nil : frames.count - earlierFrames)
                completion(.success(summary))
            } catch {
                completion(.failure(error))
            }
        }
    }

    private func keepEarlier(_ names: [String]) {
        for name in names {
            let kept = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString)-\(name)")
            if (try? FileManager.default.copyItem(at: directory.appendingPathComponent(name), to: kept)) != nil { earlierPoints.append((kept, name)) }
        }
    }

    /// Removes what this recording wrote: the whole capture, or only the added frames of a continued one.
    func discard() {
        queue.async { [self] in
            guard let original else { try? FileManager.default.removeItem(at: directory); return }
            for u in addedFiles { try? FileManager.default.removeItem(at: u) }
            for (kept, name) in earlierPoints {
                _ = try? FileManager.default.replaceItemAt(directory.appendingPathComponent(name), withItemAt: kept)
            }
            earlierPoints = []
            if let data = try? ManifestCoding.encoder().encode(original) {
                try? data.write(to: directory.appendingPathComponent("manifest.json"), options: .atomic)
            }
        }
    }

    // MARK: - Writer queue

    private func process(_ job: KeyframeJob) {
        // Index = position in the manifest, so file numbers stay contiguous even if a frame fails. (A continued
        // capture goes on after its highest number.)
        let index = max(frames.count, (frames.last?.index ?? -1) + 1)
        let w = CVPixelBufferGetWidth(job.pixelBuffer), h = CVPixelBufferGetHeight(job.pixelBuffer)
        if let s = sessionImageSize, s != (w, h) { return } // all frames of a recording share a resolution
        let stem = String(format: "%06d", index)
        let imageRel = "images/\(stem).\(settings.imageFormat.fileExtension)"
        let ci = CIImage(cvPixelBuffer: job.pixelBuffer)
        guard let encoded = encode(ci) else { return }
        guard write(encoded, imageRel) else { return }
        addBytes(Int64(encoded.count))
        sessionImageSize = (w, h)
        if imageSize == nil { imageSize = (w, h) }
        let ownSize = imageSize.map { $0 != (w, h) } ?? false

        var depthRel: String?
        var confRel: String?
        if let depth = job.depth, hasLiDAR {
            if depthSize == nil { depthSize = (depth.width, depth.height) }
            if let ds = depthSize, ds == (depth.width, depth.height) {
                let rel = "depth/\(stem).bin"
                let data = depth.float16Data()
                if write(data, rel) {
                    depthRel = rel
                    addBytes(Int64(data.count))
                }
                if settings.saveConfidence, let c = depth.confidenceData() {
                    let crel = "confidence/\(stem).bin"
                    if write(c, crel) {
                        confRel = crel
                        addBytes(Int64(c.count))
                    }
                }
            }
            if let fusion {
                fusion.integrate(depth: depth, intrinsics: job.depthIntrinsics, imageSize: job.depthImageSize,
                                 cameraToWorld: job.depthCameraToWorld, color: job.pixelBuffer)
                let now = ProcessInfo.processInfo.systemUptime
                if now - lastSnapshot > 0.6, let onPoints {
                    lastSnapshot = now
                    onPoints(fusion.snapshot(maxPoints: 160_000))
                }
            }
        }

        if !wroteThumbnail {
            writeThumbnail(ci)
            wroteThumbnail = true
        }

        let i = job.intrinsics
        if timeOffset == nil {
            let last = original?.frames.map(\.timestamp).max()
            timeOffset = last.map { max(0, $0 + 60 - job.timestamp) } ?? 0
        }
        frames.append(ManifestFrame(
            index: index, timestamp: job.timestamp + (timeOffset ?? 0), image: imageRel,
            depth: depthRel, confidence: confRel,
            intrinsics: [i.x, i.y, i.z, i.w],
            cameraToWorld: job.cameraToWorld.columnMajorArray,
            trackingState: job.trackingState,
            exposureDuration: job.exposureDuration, iso: job.iso,
            sharpness: job.sharpness.map { ($0 * 1000).rounded() / 1000 },
            imageWidth: ownSize ? w : nil, imageHeight: ownSize ? h : nil,
            session: sessionNumber > 0 ? sessionNumber : nil))
        if firstTimestamp == nil { firstTimestamp = job.timestamp }
        lastTimestamp = job.timestamp
        savedCount.withLock { $0 += 1 }

        // Periodic manifest so a crash / kill mid-capture still leaves a usable bundle.
        if frames.count % 25 == 0 { try? writeManifest() }
    }

    private func write(_ data: Data, _ rel: String) -> Bool {
        let u = directory.appendingPathComponent(rel)
        guard (try? data.write(to: u)) != nil else { return false }
        if original != nil { addedFiles.append(u) }
        return true
    }

    private func encode(_ image: CIImage) -> Data? {
        let q = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        let opts: [CIImageRepresentationOption: Any] = [q: settings.imageQuality]
        switch settings.imageFormat {
        case .jpeg:
            return ciContext.jpegRepresentation(of: image, colorSpace: colorSpace, options: opts)
        case .heic:
            return ciContext.heifRepresentation(of: image, format: .RGBA8, colorSpace: colorSpace, options: opts)
        }
    }

    private func writeThumbnail(_ image: CIImage) {
        let scale = 480 / max(image.extent.width, 1)
        // Frames are stored in sensor (landscape) orientation; the UI is portrait.
        let thumb = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale)).oriented(.right)
        let q = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        if let data = ciContext.jpegRepresentation(of: thumb, colorSpace: colorSpace, options: [q: 0.8]) {
            try? data.write(to: directory.appendingPathComponent("thumbnail.jpg"))
            addBytes(Int64(data.count))
        }
    }

    private func writeManifest() throws {
        let (w, h) = imageSize ?? (0, 0)
        let manifest = CaptureManifest(
            name: name, createdAt: createdAt,
            device: original?.device ?? DeviceInfo.modelName, appVersion: DeviceInfo.appVersion,
            hasLiDAR: (hasLiDAR || original?.hasLiDAR == true) && depthSize != nil,
            imageWidth: w, imageHeight: h,
            depthWidth: depthSize?.0, depthHeight: depthSize?.1,
            frames: frames, extraPhotos: original?.extraPhotos, crop: original?.crop)
        let data = try ManifestCoding.encoder().encode(manifest)
        try data.write(to: directory.appendingPathComponent("manifest.json"), options: .atomic)
    }

    private func addBytes(_ n: Int64) { byteCount.withLock { $0 += n } }

    private func fileSize(_ url: URL) -> Int64 {
        ((try? FileManager.default.attributesOfItem(atPath: url.path)[.size]) as? NSNumber)?.int64Value ?? 0
    }
}
