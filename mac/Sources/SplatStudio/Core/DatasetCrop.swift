import CoreGraphics
import Foundation
import ImageIO
import simd

/// What `applyCrop` changed in a dataset, so it can be undone.
struct AppliedCrop: Codable, Hashable {
    var region: CropRegion
    /// `points` before the crop.
    var points: String?
    /// Each camera's own mask before the crop, by camera id (only cameras that had one).
    var masks: [String: String]
    /// Cameras that see (almost) nothing of the box.
    var removed: [DatasetCamera]
}

/// Cropping before training. The box becomes part of the dataset itself, so this Mac, a worker and block training all
/// train on it without knowing about crops:
///
/// * every photo gets a mask that keeps the pixels looking into the box (on top of the mask it had);
/// * photos that don't see the box are left out;
/// * of the starting points, those in the box stay, with a thinned set of the surroundings that are visible through
///   it. Without those, the background would be painted onto the inside of the box.
///
/// Splats that end up outside the box are dropped when the result is saved (`cropped(_:)`).
extension PreparedDataset {
    enum CropError: LocalizedError {
        case nothingSeesIt
        var errorDescription: String? { "The crop box is in a place hardly any photo looks at. Move or enlarge it, or turn the crop off." }
    }

    private static let masksDir = "crop-masks", cropPoints = "crop-points.ply"
    /// Masks don't need the photo's resolution: trainers scale them.
    private static let maskSide = 1024
    /// A photo is left out when less than this share of it looks into the box.
    static let minimumShare: Float = 0.01

    /// The dataset as it was before `applyCrop` (the box itself stays in `manifest.crop`).
    func withoutAppliedCrop() -> PreparedDataset {
        guard let a = manifest.appliedCrop else { return self }
        var d = self
        d.manifest.cameras = (manifest.cameras + a.removed).sorted { $0.id < $1.id }
        for i in d.manifest.cameras.indices {
            let c = d.manifest.cameras[i]
            if c.mask?.hasPrefix(Self.masksDir + "/") == true { d.manifest.cameras[i].mask = a.masks[String(c.id)] }
        }
        d.manifest.points = a.points
        d.manifest.appliedCrop = nil
        d.recomputeSceneBounds()
        return d
    }

    /// The dataset cropped to `manifest.crop`, saved; or as it was before, when there is no crop any more.
    func applyingCrop() throws -> PreparedDataset {
        if let a = manifest.appliedCrop, a.region == manifest.crop,
           manifest.cameras.allSatisfy({ $0.mask.map { FileManager.default.fileExists(atPath: url($0).path) } ?? true }) { return self }
        var d = withoutAppliedCrop()
        let fm = FileManager.default
        try? fm.removeItem(at: url(Self.masksDir))
        try? fm.removeItem(at: url(Self.cropPoints))
        guard let box = manifest.crop, box.isValid else {
            if manifest.appliedCrop != nil { try d.save() }
            return d
        }
        try fm.createDirectory(at: url(Self.masksDir), withIntermediateDirectories: true)
        let cams = d.manifest.cameras
        var shares = [Float](repeating: 0, count: cams.count)
        let lock = NSLock()
        var failure: Error?
        DispatchQueue.concurrentPerform(iterations: cams.count) { i in
            do {
                let s = try autoreleasepool { try d.writeCropMask(cams[i], box: box) }
                lock.lock(); shares[i] = s; lock.unlock()
            } catch { lock.lock(); failure = failure ?? error; lock.unlock() }
        }
        if let failure { throw failure }
        var kept: [DatasetCamera] = [], removed: [DatasetCamera] = [], masks: [String: String] = [:]
        for (c, s) in zip(cams, shares) {
            if s < Self.minimumShare { removed.append(c); continue }
            if let m = c.mask { masks[String(c.id)] = m }
            var k = c
            k.mask = Self.cropMask(c)
            kept.append(k)
        }
        guard kept.count(where: { $0.holdout != true }) >= 3 else {
            try? fm.removeItem(at: url(Self.masksDir))
            throw CropError.nothingSeesIt
        }
        let points = d.manifest.points
        d.manifest.cameras = kept
        if let p = d.pointCloudURL, fm.fileExists(atPath: p.path) {
            let pc = Self.cropPoints(try PLYCodec.readPointCloud(url: p), box: box, cameras: kept)
            if pc.count > 0 {
                try PLYCodec.writePointCloud(pc, to: url(Self.cropPoints))
                d.manifest.points = Self.cropPoints
            }
        }
        d.manifest.appliedCrop = AppliedCrop(region: box, points: points, masks: masks, removed: removed)
        d.recomputeSceneBounds()
        try d.save()
        return d
    }

    /// The splats inside the crop box (all of them without one).
    func cropped(_ g: GaussianCloud) -> GaussianCloud {
        guard let box = manifest.crop, box.isValid else { return g }
        let R = box.boxToWorld.transpose, half = box.size / 2
        let keep = (0..<g.count).map { all(simd_abs(R * (g.position($0) - box.center)) .<= half) }
        return keep.contains(false) ? g.filtered(keep) : g
    }

    private static func cropMask(_ c: DatasetCamera) -> String { "\(masksDir)/\(String(format: "%06d", c.id)).png" }

    /// Writes the mask of the pixels whose ray meets the box, combined with the photo's own mask. Returns the share kept.
    private func writeCropMask(_ c: DatasetCamera, box: CropRegion) throws -> Float {
        let k = min(1, Float(Self.maskSide) / Float(max(c.width, c.height)))
        let w = max(1, Int((Float(c.width) * k).rounded())), h = max(1, Int((Float(c.height) * k).rounded()))
        let sx = Float(c.width) / Float(w), sy = Float(c.height) / Float(h)
        let m = c.c2w, toBox = box.boxToWorld.transpose
        let R = toBox * simd_float3x3(SIMD3(m[0][0], m[0][1], m[0][2]), SIMD3(m[1][0], m[1][1], m[1][2]), SIMD3(m[2][0], m[2][1], m[2][2]))
        let o = toBox * (c.center - box.center), half = box.size / 2
        var px = [UInt8](repeating: 0, count: w * h), n = 0
        let own = c.mask.flatMap { Self.gray(url($0), width: w, height: h) }
        for y in 0..<h {
            let v = ((Float(y) + 0.5) * sy - c.cy) / c.fy
            for x in 0..<w where CropRegion.slab(o, R * SIMD3(((Float(x) + 0.5) * sx - c.cx) / c.fx, v, 1), half) {
                n += 1                                  // counted before the photo's own mask: that isn't about the box
                px[y * w + x] = own.map { $0[y * w + x] } ?? 255
            }
        }
        let share = Float(n) / Float(w * h)
        if share >= Self.minimumShare { try Self.writeGray(px, width: w, height: h, to: url(Self.cropMask(c))) }
        return share
    }

    /// All points in the box, plus evenly thinned ones around it that some photo sees through the box.
    static func cropPoints(_ pc: PointCloud, box: CropRegion, cameras: [DatasetCamera]) -> PointCloud {
        let toBox = box.boxToWorld.transpose, half = box.size / 2
        var out = PointCloud(), around: [Int] = []
        for (i, p) in pc.points.enumerated() {
            if all(simd_abs(toBox * (p - box.center)) .<= half) {
                out.points.append(p); out.colors.append(i < pc.colors.count ? pc.colors[i] : SIMD3(128, 128, 128))
            } else { around.append(i) }
        }
        let wanted = max(20_000, out.points.count / 4)
        // three times as many as wanted are tried: most of the surroundings are usually not seen through the box
        let step = max(1, around.count / (wanted * 3))
        let some = stride(from: 0, to: cameras.count, by: max(1, cameras.count / 64)).map { cameras[$0] }
        let views = some.map { (c: $0, w2c: $0.c2w.inverse, o: toBox * ($0.center - box.center)) }
        var seen = [Bool](repeating: false, count: (around.count + step - 1) / step)
        seen.withUnsafeMutableBufferPointer { flags in
            let f = UncheckedPointer(flags.baseAddress)
            DispatchQueue.concurrentPerform(iterations: flags.count) { k in
                let p = pc.points[around[k * step]]
                f.p?[k] = views.contains { v in
                    let t = v.w2c * SIMD4(p, 1)
                    guard t.z > 1e-4 else { return false }
                    let u = v.c.fx * t.x / t.z + v.c.cx, y = v.c.fy * t.y / t.z + v.c.cy
                    return u >= 0 && y >= 0 && u < Float(v.c.width) && y < Float(v.c.height)
                        && CropRegion.slab(v.o, toBox * (p - v.c.center), half)
                }
            }
        }
        let visible = seen.indices.filter { seen[$0] }
        let thin = max(1, Int((Float(visible.count) / Float(wanted)).rounded(.up)))
        for j in stride(from: 0, to: visible.count, by: thin) {
            let i = around[visible[j] * step]
            out.points.append(pc.points[i]); out.colors.append(i < pc.colors.count ? pc.colors[i] : SIMD3(128, 128, 128))
        }
        return out
    }
    private struct UncheckedPointer: @unchecked Sendable { let p: UnsafeMutablePointer<Bool>?; init(_ p: UnsafeMutablePointer<Bool>?) { self.p = p } }

    private static func gray(_ url: URL, width w: Int, height h: Int) -> [UInt8]? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil), let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
        var px = [UInt8](repeating: 0, count: w * h)
        let ok = px.withUnsafeMutableBytes { raw -> Bool in
            guard let c = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                                    space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
            c.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return ok ? px : nil
    }

    private static func writeGray(_ px: [UInt8], width w: Int, height h: Int, to url: URL) throws {
        guard let data = CGDataProvider(data: Data(px) as CFData),
              let img = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w, space: CGColorSpaceCreateDeviceGray(),
                                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue), provider: data, decode: nil,
                                shouldInterpolate: false, intent: .defaultIntent),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else {
            throw FormatError.invalid("cannot write \(url.lastPathComponent)")
        }
        CGImageDestinationAddImage(dest, img, nil)
        guard CGImageDestinationFinalize(dest) else { throw FormatError.invalid("cannot write \(url.lastPathComponent)") }
    }
}
