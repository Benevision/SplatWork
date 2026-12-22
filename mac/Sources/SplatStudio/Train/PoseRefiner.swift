import Foundation
import simd

/// Per-photo camera pose refinement during training, matching `PoseRefiner` in `linux/splatworker/trainer.py`
/// and `PoseRefinerModel` in `linux/vktrain/src/models.cpp`.
///
/// Each view owns 9 parameters: 3D translation delta `(tx, ty, tz)` and 6D rotation delta added to the first two
/// rows of the identity matrix (Zhou et al. 2019 Gram-Schmidt orthonormalisation). Applied as `ΔT⁻¹ · w2c`.
struct PoseRefiner {
    let viewCount: Int
    let lr: Double
    let reg: Double
    var e: [Double]      // viewCount × 9
    var m: [Double]      // viewCount × 9
    var v: [Double]      // viewCount × 9
    var steps: Int = 0

    init(viewCount: Int, lr: Double, reg: Double) {
        self.viewCount = viewCount
        self.lr = lr
        self.reg = reg
        let total = max(viewCount, 1) * 9
        self.e = [Double](repeating: 0, count: total)
        self.m = [Double](repeating: 0, count: total)
        self.v = [Double](repeating: 0, count: total)
    }

    /// 6D rotation representation → 3×3 row-major orthonormal matrix.
    static func rot6d(_ a: (Double, Double, Double, Double, Double, Double)) -> [[Double]] {
        func normalize(_ v: inout (Double, Double, Double)) {
            let l = max(sqrt(v.0 * v.0 + v.1 * v.1 + v.2 * v.2), 1e-12)
            v.0 /= l; v.1 /= l; v.2 /= l
        }
        var b1 = (a.0, a.1, a.2)
        let a2 = (a.3, a.4, a.5)
        normalize(&b1)
        let dot = b1.0 * a2.0 + b1.1 * a2.1 + b1.2 * a2.2
        var b2 = (a2.0 - dot * b1.0, a2.1 - dot * b1.1, a2.2 - dot * b1.2)
        normalize(&b2)
        let b3 = (
            b1.1 * b2.2 - b1.2 * b2.1,
            b1.2 * b2.0 - b1.0 * b2.2,
            b1.0 * b2.1 - b1.1 * b2.0
        )
        return [
            [b1.0, b1.1, b1.2],
            [b2.0, b2.1, b2.2],
            [b3.0, b3.1, b3.2],
        ]
    }

    static func rowMajor(_ m: simd_float4x4) -> [[Double]] {
        (0..<4).map { r in (0..<4).map { c in Double(m[c][r]) } }
    }

    static func simdMatrix(_ m: [[Double]]) -> simd_float4x4 {
        var out = matrix_identity_float4x4
        for r in 0..<4 {
            for c in 0..<4 {
                out[c][r] = Float(m[r][c])
            }
        }
        return out
    }

    /// `ΔT⁻¹ · w2c` in row-major Double[4][4].
    static func refinedW2cRowMajor(base w2c: [[Double]], delta d: [Double], offset o: Int = 0) -> [[Double]] {
        let R = rot6d((d[o + 3] + 1, d[o + 4], d[o + 5], d[o + 6], d[o + 7] + 1, d[o + 8]))
        var inv = [[Double]](repeating: [Double](repeating: 0, count: 4), count: 4)
        for r in 0..<3 {
            for c in 0..<3 { inv[r][c] = R[c][r] }
            inv[r][3] = -(R[0][r] * d[o + 0] + R[1][r] * d[o + 1] + R[2][r] * d[o + 2])
        }
        inv[3][3] = 1
        var out = [[Double]](repeating: [Double](repeating: 0, count: 4), count: 4)
        for r in 0..<4 {
            for c in 0..<4 {
                var s = 0.0
                for k in 0..<4 { s += inv[r][k] * w2c[k][c] }
                out[r][c] = s
            }
        }
        return out
    }

    /// Returns the 15 scalar outputs of the refined camera pose: 9 of `W`, 3 of `t`, 3 of `camPos = −Wᵀ t`.
    static func poseOutputs(base w2c: [[Double]], delta d: [Double]) -> [Double] {
        let m = refinedW2cRowMajor(base: w2c, delta: d)
        var out = [Double](repeating: 0, count: 15)
        for r in 0..<3 {
            for c in 0..<3 { out[r * 3 + c] = m[r][c] }
        }
        for r in 0..<3 { out[9 + r] = m[r][3] }
        for k in 0..<3 {
            out[12 + k] = -(m[0][k] * m[0][3] + m[1][k] * m[1][3] + m[2][k] * m[2][3])
        }
        return out
    }

    /// Chain rule from `dL/d(W, t, camPos)` (15 scalars) to `dL/d(delta)` (9 scalars) via central differences.
    static func poseChain(base w2c: simd_float4x4, delta d: [Double], grad15 g15: [Double]) -> [Double] {
        let baseRM = rowMajor(w2c)
        var dd = d
        var out = [Double](repeating: 0, count: 9)
        let h = 1e-6
        for j in 0..<9 {
            dd[j] = d[j] + h; let op = poseOutputs(base: baseRM, delta: dd)
            dd[j] = d[j] - h; let om = poseOutputs(base: baseRM, delta: dd)
            dd[j] = d[j]
            var s = 0.0
            for k in 0..<15 { s += g15[k] * (op[k] - om[k]) / (2 * h) }
            out[j] = s
        }
        return out
    }

    func refinedWorldToCam(base w2c: simd_float4x4, viewIdx: Int) -> simd_float4x4 {
        guard viewIdx >= 0 && viewIdx < viewCount else { return w2c }
        let m = Self.refinedW2cRowMajor(base: Self.rowMajor(w2c), delta: e, offset: viewIdx * 9)
        return Self.simdMatrix(m)
    }

    mutating func step(viewIdx: Int, baseWorldToCam w2c: simd_float4x4, grad15 g15: [Double]) {
        guard viewIdx >= 0 && viewIdx < viewCount else { return }
        guard g15.count == 15, g15.allSatisfy(\.isFinite) else { return }
        let base = viewIdx * 9
        let d = Array(e[base..<(base + 9)])
        let grad = Self.poseChain(base: w2c, delta: d, grad15: g15)
        guard grad.allSatisfy(\.isFinite) else { return }
        let b1 = 0.9, b2 = 0.999, eps = 1e-8
        steps += 1
        let bc1 = 1.0 - pow(b1, Double(steps))
        let bc2 = 1.0 - pow(b2, Double(steps))
        let stepSize = lr * sqrt(bc2) / bc1
        for k in 0..<9 {
            let i = base + k
            let g = grad[k] + (reg > 0 ? 2.0 * reg * e[i] : 0.0)
            if !g.isFinite { return }
            m[i] = b1 * m[i] + (1.0 - b1) * g
            v[i] = b2 * v[i] + (1.0 - b2) * g * g
            e[i] -= stepSize * m[i] / (sqrt(v[i]) + eps)
        }
    }

    /// Maximum translation (meters/scene units) and rotation (degrees) adjustment learned across all views.
    func maxDelta() -> (translation: Double, rotationDeg: Double) {
        var maxT = 0.0, maxDeg = 0.0
        for i in 0..<viewCount {
            let b = i * 9
            let t = sqrt(e[b] * e[b] + e[b + 1] * e[b + 1] + e[b + 2] * e[b + 2])
            if t > maxT { maxT = t }
            let R = Self.rot6d((e[b + 3] + 1, e[b + 4], e[b + 5], e[b + 6], e[b + 7] + 1, e[b + 8]))
            let tr = R[0][0] + R[1][1] + R[2][2]
            let cosA = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
            let deg = acos(cosA) * 180.0 / .pi
            if deg > maxDeg { maxDeg = deg }
        }
        return (maxT, maxDeg)
    }
}
