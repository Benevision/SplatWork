import Foundation
import simd

/// Draws the crop box with its axes and drag handles, and finds the handle under the pointer. Everything is laid out in
/// view points (so handles keep their size at any zoom) and emitted as triangles in clip space.
///
/// X is red, Y green, Z blue. A filled disc with the letter sits on the positive face, a ring of the same colour on the
/// negative one; the three circles round the centre turn the box about its own axes, the dot in the middle moves it.
struct CropGizmo {
    static let colors: [SIMD3<Float>] = [SIMD3(1, 0.32, 0.30), SIMD3(0.38, 0.85, 0.36), SIMD3(0.36, 0.60, 1)]
    static let names = ["X", "Y", "Z"]
    static let discRadius: Float = 10, reach: Float = 14, ringRadius: Float = 74

    let box: CropRegion
    let cam: ViewerCamera
    /// View size in points.
    let size: SIMD2<Float>
    private let w2c: simd_float4x4
    private let k: SIMD4<Float>

    init(box: CropRegion, cam: ViewerCamera, size: SIMD2<Float>) {
        self.box = box; self.cam = cam; self.size = size
        w2c = cam.worldToCamera
        k = cam.intrinsics(width: size.x, height: size.y)
    }

    func ray(_ p: SIMD2<Float>) -> CropHandle.Ray {
        let d = SIMD3((p.x - k.z) / k.x, (p.y - k.w) / k.y, 1)
        let R = simd_float3x3(SIMD3(w2c[0][0], w2c[0][1], w2c[0][2]), SIMD3(w2c[1][0], w2c[1][1], w2c[1][2]), SIMD3(w2c[2][0], w2c[2][1], w2c[2][2]))
        return CropHandle.Ray(origin: cam.eye, direction: R.transpose * d)
    }

    private func toCamera(_ p: SIMD3<Float>) -> SIMD3<Float> { let t = w2c * SIMD4(p, 1); return SIMD3(t.x, t.y, t.z) }
    private func screen(_ c: SIMD3<Float>) -> SIMD2<Float> { SIMD2(k.x * c.x / c.z + k.z, k.y * c.y / c.z + k.w) }
    private func project(_ p: SIMD3<Float>) -> SIMD2<Float>? {
        let c = toCamera(p)
        return c.z > cam.near ? screen(c) : nil
    }
    /// How far an axis points at the viewer (1 = straight at them: it can't be dragged along).
    private func facing(_ i: Int, at p: SIMD3<Float>) -> Float { abs(simd_dot(box.axis(i), simd_normalize(p - cam.eye))) }

    /// Radius of the turning circles in the scene; nil when the centre isn't in front of the viewer.
    private var ringWorldRadius: Float? {
        let z = toCamera(box.center).z
        return z > cam.near * 4 ? Self.ringRadius * z / k.y : nil
    }

    private var faces: [(CropHandle, SIMD2<Float>, Float)] {
        (0..<3).flatMap { i in [true, false].compactMap { positive in
            let p = box.faceCentre(i, positive: positive)
            guard facing(i, at: p) < 0.985, let s = project(p) else { return nil }
            return (.face(axis: i, positive: positive), s, toCamera(p).z)
        } }
    }

    // MARK: hit testing

    func handle(at p: SIMD2<Float>) -> CropHandle? {
        let near = faces.filter { simd_distance($0.1, p) <= Self.reach }
        if let f = near.min(by: { simd_distance($0.1, p) < simd_distance($1.1, p) }) { return f.0 }
        guard let r = ringWorldRadius else { return nil }
        if let c = project(box.center), simd_distance(c, p) <= Self.reach { return .centre }
        var best: (Float, Int)?
        for i in 0..<3 {
            for (a, b, front) in ringSegments(i, r) where front {
                let d = Self.distance(p, a, b)
                if d < 7, d < best?.0 ?? .infinity { best = (d, i) }
            }
        }
        return best.map { .ring(axis: $0.1) }
    }

    private func ringSegments(_ i: Int, _ r: Float) -> [(SIMD2<Float>, SIMD2<Float>, Bool)] {
        let pts = CropHandle.ring(box, axis: i, radius: r)
        let view = simd_normalize(box.center - cam.eye)
        let flat = abs(simd_dot(box.axis(i), view)) > 0.92          // seen face-on the whole circle is in front
        return zip(pts, pts.dropFirst()).compactMap { a, b in
            guard let p = project(a), let q = project(b) else { return nil }
            return (p, q, flat || simd_dot((a + b) / 2 - box.center, view) <= 0)
        }
    }

    private static func distance(_ p: SIMD2<Float>, _ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float {
        let d = b - a, l = simd_length_squared(d)
        let t = l > 0 ? min(max(simd_dot(p - a, d) / l, 0), 1) : 0
        return simd_distance(p, a + d * t)
    }

    // MARK: drawing

    /// Triangles in clip space. `active`: the handle under the pointer or being dragged.
    func triangles(active: CropHandle?) -> [LineVertex] {
        var out: [LineVertex] = []
        func emit(_ p: SIMD2<Float>, _ c: SIMD4<Float>) {
            out.append(LineVertex(pos: SIMD3(2 * p.x / size.x - 1, 1 - 2 * p.y / size.y, 0.5), color: c))
        }
        func line(_ a: SIMD2<Float>, _ b: SIMD2<Float>, _ width: Float, _ c: SIMD4<Float>) {
            let d = b - a, l = simd_length(d)
            guard l > 1e-3 else { return }
            let n = SIMD2(-d.y, d.x) / l * width / 2
            for p in [a + n, a - n, b + n, b + n, a - n, b - n] { emit(p, c) }
        }
        func line3(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ width: Float, _ c: SIMD4<Float>) {
            var p = toCamera(a), q = toCamera(b)
            let z = cam.near
            if p.z < z, q.z < z { return }
            if p.z < z { p += (q - p) * ((z - p.z) / (q.z - p.z)) } else if q.z < z { q += (p - q) * ((z - q.z) / (p.z - q.z)) }
            line(screen(p), screen(q), width, c)
        }
        func disc(_ p: SIMD2<Float>, _ inner: Float, _ outer: Float, _ c: SIMD4<Float>) {
            let n = 28
            for j in 0..<n {
                let a = Float(j) / Float(n) * 2 * .pi, b = Float(j + 1) / Float(n) * 2 * .pi
                let u = SIMD2(cos(a), sin(a)), v = SIMD2(cos(b), sin(b))
                for q in [p + u * inner, p + u * outer, p + v * outer, p + u * inner, p + v * outer, p + v * inner] { emit(q, c) }
            }
        }
        func letter(_ i: Int, _ p: SIMD2<Float>, _ c: SIMD4<Float>) {
            let h: Float = 4.6, w: Float = 3.7
            let strokes: [[SIMD2<Float>]] = [
                [[-w, -h], [w, h]], [[w, -h], [-w, h]],                         // X
                [[-w, -h], [0, 0]], [[w, -h], [0, 0]], [[0, -0.5], [0, h]],     // Y
                [[-w, -h], [w, -h]], [[w, -h], [-w, h]], [[-w, h], [w, h]],     // Z
            ]
            for s in [strokes[0..<2], strokes[2..<5], strokes[5..<8]][i] { line(p + s[0], p + s[1], 2, c) }
        }
        let dark = SIMD4<Float>(0, 0, 0, 0.45)

        // the box: the edges along each axis in its colour
        let v = box.corners
        for (n, (a, b)) in CropRegion.edges.enumerated() {
            line3(v[a], v[b], 3.5, dark)
            line3(v[a], v[b], 1.6, SIMD4(Self.colors[n / 4] * 0.5 + SIMD3(1, 0.85, 0.35) * 0.5, 0.95))
        }
        // turning circles
        if let r = ringWorldRadius {
            for i in 0..<3 {
                let on = active == .ring(axis: i)
                for (a, b, front) in ringSegments(i, r) {
                    line(a, b, on ? 4 : 2.2, SIMD4(on ? SIMD3(1, 1, 0.6) : Self.colors[i], front ? 0.95 : 0.22))
                }
            }
            if let c = project(box.center) {
                let on = active == .centre
                disc(c, 0, 7, dark); disc(c, 0, 5.5, SIMD4(on ? SIMD3(1, 1, 0.6) : SIMD3(1, 1, 1), 1))
            }
        }
        // faces, far ones first
        for (h, p, _) in faces.sorted(by: { $0.2 > $1.2 }) {
            guard case let .face(i, positive) = h else { continue }
            let on = active == h, c = SIMD4(on ? SIMD3<Float>(1, 1, 0.6) : Self.colors[i], 1)
            let r = Self.discRadius + (on ? 2 : 0)
            disc(p, 0, r + 1.5, dark)
            if positive { disc(p, 0, r, c); letter(i, p, SIMD4(0.05, 0.05, 0.08, 1)) } else { disc(p, r - 3.5, r, c) }
        }
        return out
    }
}
