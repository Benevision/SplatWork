import Foundation
import simd

/// Geometry of the live 3D preview: where to look at the growing model from, and which dots to leave out so it stays
/// readable. No UI here, so it can be checked on its own. ARKit world, y up, metres.
enum PreviewMath {
    struct Extent: Equatable, Sendable {
        var centre = SIMD3<Float>.zero
        var radius: Float = 1
        /// The phone has model on (nearly) every side: a room filmed from within.
        var surroundsPhone = false
    }

    /// Centre and size of the model, ignoring the outermost 3 % on each side, and whether it surrounds `phone`.
    static func extent(positions: Data, count: Int, phone: SIMD3<Float>) -> Extent {
        guard count > 0 else { return Extent(centre: phone) }
        let step = max(1, count / 4000)
        var xs: [Float] = [], ys: [Float] = [], zs: [Float] = []
        var sectors = [Int](repeating: 0, count: 8)
        positions.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Float.self)
            for i in stride(from: 0, to: count, by: step) {
                let x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2]
                xs.append(x); ys.append(y); zs.append(z)
                let dx = x - phone.x, dz = z - phone.z
                // floor and ceiling say nothing about being inside: only what is level with the phone counts
                if dx * dx + dz * dz > 0.25, abs(y - phone.y) < 0.8 {
                    sectors[max(0, min(7, Int((atan2(dz, dx) + .pi) * (4 / .pi))))] += 1
                }
            }
        }
        func range(_ v: [Float]) -> (Float, Float) {
            let s = v.sorted(); let k = Int(Float(s.count - 1) * 0.03)
            return (s[k], s[s.count - 1 - k])
        }
        let (x0, x1) = range(xs), (y0, y1) = range(ys), (z0, z1) = range(zs)
        let size = SIMD3(x1 - x0, y1 - y0, z1 - z0)
        let level = sectors.reduce(0, +)
        let filled = sectors.filter { $0 * 100 >= max(level, 1) * 2 && $0 >= 5 }.count
        return Extent(centre: SIMD3(x0 + x1, y0 + y1, z0 + z1) / 2, radius: max(0.4, simd_length(size) / 2),
                      surroundsPhone: filled >= 7)
    }

    /// Dots above this height are left out: the ceiling would cover a room seen from above.
    static func cutHeight(_ e: Extent, phone: SIMD3<Float>) -> Float? { e.surroundsPhone ? phone.y + 0.35 : nil }

    /// Compass direction (radians, about y) from the model to the viewer: the side the phone is on, or behind the
    /// phone's view when it is in the middle of the model.
    static func azimuth(_ e: Extent, phone: SIMD3<Float>, forward: SIMD3<Float>) -> Float {
        let d = phone - e.centre
        if !e.surroundsPhone, d.x * d.x + d.z * d.z > 0.09 { return atan2(d.x, d.z) }
        return atan2(-forward.x, -forward.z)
    }

    /// `current` moved towards `target` by `share`, the short way round.
    static func turn(_ current: Float, towards target: Float, share: Float) -> Float {
        var d = (target - current).truncatingRemainder(dividingBy: 2 * .pi)
        if d > .pi { d -= 2 * .pi } else if d < -.pi { d += 2 * .pi }
        return current + d * share
    }

    /// Viewer position that fits model and phone into a square view of `fieldOfView` radians.
    static func eye(_ e: Extent, phone: SIMD3<Float>, azimuth: Float, elevation: Float, fieldOfView: Float) -> SIMD3<Float> {
        let r = max(e.radius, simd_distance(phone, e.centre) + 0.3)
        let d = r / sin(fieldOfView / 2) * 1.02
        return e.centre + SIMD3(sin(azimuth) * cos(elevation), sin(elevation), cos(azimuth) * cos(elevation)) * d
    }

    /// At most `maxPoints` of a snapshot's dots, without those above `cut`.
    static func thin(_ s: PointSnapshot, maxPoints: Int, cut: Float?) -> PointSnapshot {
        let step = max(1, (s.count + maxPoints - 1) / max(1, maxPoints))
        guard step > 1 || cut != nil else { return s }
        var keep: [Int] = []
        keep.reserveCapacity(s.count / step + 1)
        s.positions.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Float.self)
            for i in stride(from: 0, to: s.count, by: step) where cut == nil || p[i * 3 + 1] <= cut! { keep.append(i) }
        }
        func pick(_ d: Data, _ size: Int) -> Data {
            var out = Data(capacity: keep.count * size)
            d.withUnsafeBytes { raw in
                guard let b = raw.baseAddress else { return }
                for i in keep where (i + 1) * size <= raw.count {
                    out.append(b.advanced(by: i * size).assumingMemoryBound(to: UInt8.self), count: size)
                }
            }
            return out
        }
        return PointSnapshot(positions: pick(s.positions, 12), colors: pick(s.colors, 12),
                             directions: pick(s.directions, 1), count: keep.count)
    }
}
