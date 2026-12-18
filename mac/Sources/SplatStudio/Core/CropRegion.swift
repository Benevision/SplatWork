import Foundation
import simd

/// A box that can be turned: what a capture, a dataset or the viewer is cropped to. Shared by the Mac app, the trainer
/// module on the iPhone and the capture app (this file is compiled into each), and stored as `crop` in a capture's
/// `manifest.json` and a dataset's `dataset.json` (docs/PROTOCOL.md).
///
/// Everything acts along the box's *own* axes: pulling a face leaves the opposite one where it is, and turning
/// turns about the box's own X, Y or Z.
struct CropRegion: Codable, Hashable, Sendable {
    var center: SIMD3<Float>
    /// Full edge lengths along the box's own X, Y and Z.
    var size: SIMD3<Float>
    /// Unit quaternion x, y, z, w: box axes → scene axes.
    var rotation: SIMD4<Float> = SIMD4(0, 0, 0, 1)

    static let minimumSize: Float = 1e-3

    init(center: SIMD3<Float>, size: SIMD3<Float>, rotation: SIMD4<Float> = SIMD4(0, 0, 0, 1)) {
        self.center = center; self.size = simd_max(size, SIMD3(repeating: Self.minimumSize)); self.rotation = rotation
    }

    init(min lo: SIMD3<Float>, max hi: SIMD3<Float>) { self.init(center: (lo + hi) / 2, size: hi - lo) }

    var quaternion: simd_quatf {
        get { let l = simd_length(rotation); return l > 1e-6 ? simd_quatf(vector: rotation / l) : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1) }
        set { rotation = newValue.normalized.vector }
    }
    /// Columns: the box's own axes in the scene.
    var boxToWorld: simd_float3x3 { simd_float3x3(quaternion) }
    func axis(_ i: Int) -> SIMD3<Float> { boxToWorld[i] }
    var isTurned: Bool { abs(quaternion.real) < 0.99999 }
    /// Usable: finite, with a volume.
    var isValid: Bool {
        func ok(_ v: SIMD3<Float>) -> Bool { v.x.isFinite && v.y.isFinite && v.z.isFinite }
        return ok(center) && ok(size) && simd_reduce_min(size) > 0 && simd_length(rotation) > 0.5 && simd_length(rotation) < 2
    }

    /// Scene position → position from the centre, along the box's own axes.
    func local(_ p: SIMD3<Float>) -> SIMD3<Float> { boxToWorld.transpose * (p - center) }
    func contains(_ p: SIMD3<Float>, margin: Float = 0) -> Bool { all(simd_abs(local(p)) .<= size / 2 + margin) }

    /// The 8 corners; bit 0 / 1 / 2 of the index = positive side of X / Y / Z.
    var corners: [SIMD3<Float>] {
        let R = boxToWorld
        return (0..<8).map { i in
            center + R * (SIMD3<Float>(i & 1 == 0 ? -1 : 1, i & 2 == 0 ? -1 : 1, i & 4 == 0 ? -1 : 1) * size / 2)
        }
    }
    static let edges: [(Int, Int)] = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]

    /// Middle of the face on the positive or negative side of an axis.
    func faceCentre(_ i: Int, positive: Bool) -> SIMD3<Float> { center + axis(i) * (positive ? size[i] / 2 : -size[i] / 2) }

    // MARK: Editing

    /// Moves one face outwards (`distance` > 0) or inwards; the opposite face stays.
    mutating func moveFace(_ i: Int, positive: Bool, by distance: Float) {
        let d = max(distance, Self.minimumSize * 10 - size[i])
        let a = axis(i)
        size[i] += d
        center += a * (positive ? d / 2 : -d / 2)
    }
    /// Slides the box along one of its own axes.
    mutating func slide(_ i: Int, by distance: Float) { center += axis(i) * distance }
    /// Turns the box about one of its own axes, through its centre.
    mutating func turn(_ i: Int, by radians: Float) {
        quaternion = quaternion * simd_quatf(angle: radians, axis: SIMD3(i == 0 ? 1 : 0, i == 1 ? 1 : 0, i == 2 ? 1 : 0))
    }

    /// The same box after the scene is moved by p' = scale · R · p + t.
    func transformed(rotation R: simd_float3x3, translation t: SIMD3<Float> = .zero, scale: Float = 1) -> CropRegion {
        CropRegion(center: scale * (R * center) + t, size: size * scale, rotation: (simd_quatf(R) * quaternion).normalized.vector)
    }

    /// A box around the points, leaving out the outermost `trim` share on each side of each scene axis.
    static func fitting(_ points: [SIMD3<Float>], trim: Float = 0.01, padding: Float = 0.02) -> CropRegion? {
        guard points.count > 1 else { return nil }
        let step = max(1, points.count / 200_000)
        var lo = SIMD3<Float>.zero, hi = SIMD3<Float>.zero
        for a in 0..<3 {
            var v = stride(from: 0, to: points.count, by: step).map { points[$0][a] }.filter(\.isFinite)
            guard v.count > 1 else { return nil }
            v.sort()
            let k = Int(Float(v.count - 1) * trim)
            lo[a] = v[k]; hi[a] = v[v.count - 1 - k]
        }
        let pad = (hi - lo) * padding
        return CropRegion(min: lo - pad, max: hi + pad)
    }

    /// Whether a ray (any length of `direction`) meets the box in front of its origin.
    func meets(origin: SIMD3<Float>, direction: SIMD3<Float>) -> Bool {
        let R = boxToWorld.transpose
        return Self.slab(R * (origin - center), R * direction, size / 2)
    }

    @inline(__always)
    static func slab(_ o: SIMD3<Float>, _ d: SIMD3<Float>, _ half: SIMD3<Float>) -> Bool {
        let inv = 1 / d                       // ±inf where parallel: the comparisons below still hold
        let a = (-half - o) * inv, b = (half - o) * inv
        let near = simd_reduce_max(simd_min(a, b)), far = simd_reduce_min(simd_max(a, b))
        return far >= max(near, 0)
    }
}

/// The parts of the crop box that can be dragged, and what a drag does. Works on view rays, so the Mac's mouse and the
/// phone's finger share it.
enum CropHandle: Hashable, Sendable {
    case face(axis: Int, positive: Bool)
    /// Turns about the box's own axis.
    case ring(axis: Int)
    case centre

    struct Ray: Sendable {
        var origin: SIMD3<Float>
        var direction: SIMD3<Float>
        init(origin: SIMD3<Float>, direction: SIMD3<Float>) { self.origin = origin; self.direction = simd_normalize(direction) }
    }

    /// The box after dragging this handle from `start` to `now`, beginning from the box as it was at `start`.
    /// `slide`: a face moves the whole box instead of resizing it. `snap`: rings turn in 15° steps.
    func drag(_ box: CropRegion, from start: Ray, to now: Ray, slide: Bool = false, snap: Bool = false) -> CropRegion {
        var out = box
        switch self {
        case let .face(i, positive):
            let o = box.faceCentre(i, positive: positive), a = box.axis(i)
            guard let t0 = Self.along(o, a, start), let t1 = Self.along(o, a, now) else { return box }
            if slide { out.slide(i, by: t1 - t0) } else { out.moveFace(i, positive: positive, by: positive ? t1 - t0 : t0 - t1) }
        case let .ring(i):
            guard let angle = Self.angle(box.center, box.axis(i), start, now) else { return box }
            let step: Float = .pi / 12
            out.turn(i, by: snap ? (angle / step).rounded() * step : angle)
        case .centre:
            // in the plane facing the viewer, through the centre
            let n = start.direction
            guard let p0 = Self.hit(box.center, n, start), let p1 = Self.hit(box.center, n, now) else { return box }
            out.center += p1 - p0
        }
        return out
    }

    /// Position along the line o + t·a closest to the ray; nil when the ray runs (nearly) along the line.
    static func along(_ o: SIMD3<Float>, _ a: SIMD3<Float>, _ r: Ray) -> Float? {
        let b = simd_dot(a, r.direction), w = o - r.origin
        let den = 1 - b * b
        guard den > 0.01 else { return nil }
        return (b * simd_dot(r.direction, w) - simd_dot(a, w)) / den
    }

    static func hit(_ p: SIMD3<Float>, _ n: SIMD3<Float>, _ r: Ray) -> SIMD3<Float>? {
        let d = simd_dot(n, r.direction)
        guard abs(d) > 1e-4 else { return nil }
        let t = simd_dot(n, p - r.origin) / d
        return t > 0 ? r.origin + r.direction * t : nil
    }

    /// Signed angle about `axis` through `c` between two rays.
    static func angle(_ c: SIMD3<Float>, _ axis: SIMD3<Float>, _ r0: Ray, _ r1: Ray) -> Float? {
        // a ring seen edge-on has no usable plane: turn by the sideways movement instead
        let facing = abs(simd_dot(axis, r0.direction))
        if facing > 0.15, let p0 = hit(c, axis, r0), let p1 = hit(c, axis, r1) {
            let a = p0 - c, b = p1 - c
            guard simd_length(a) > 1e-6, simd_length(b) > 1e-6 else { return nil }
            return atan2(simd_dot(axis, simd_cross(a, b)), simd_dot(a, b))
        }
        guard let p0 = hit(c, r0.direction, r0), let p1 = hit(c, r0.direction, r1) else { return nil }
        let side = simd_cross(axis, r0.direction)
        let dist = simd_length(c - r0.origin)
        return -simd_dot(p1 - p0, side) / max(dist, 1e-6) * 4
    }

    /// Points of the ring for an axis, at `radius`, starting on the next axis round.
    static func ring(_ box: CropRegion, axis i: Int, radius: Float, segments: Int = 64) -> [SIMD3<Float>] {
        let u = box.axis((i + 1) % 3), v = box.axis((i + 2) % 3)
        return (0...segments).map { k in
            let a = Float(k) / Float(segments) * 2 * .pi
            return box.center + (u * cos(a) + v * sin(a)) * radius
        }
    }
}
