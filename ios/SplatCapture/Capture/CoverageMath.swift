import Foundation
import simd

/// Capture coverage, for the live overlay and the hints: from how many directions each surface has been seen, and
/// whether the camera has varied its height and looked upward. Splats hold up only from directions the photos came
/// from; views from a height the capture never visited are extrapolation (docs/dev/AUDIT_2026-12-17.md, section 3
/// and Phase E1).
enum CoverageMath {
    /// Direction bins: 8 compass sectors of 45° × 3 elevation bands (camera below, level with, or above the point).
    static let binCount = 24
    /// Elevation band limits, as the sine of the angle from the point up to the camera: below −10° and above +30°.
    static let lowBand: Float = -0.174
    static let highBand: Float = 0.5

    /// The bit for the direction from a surface point to the camera that saw it (ARKit world, y up).
    @inline(__always)
    static func directionBit(_ toCamera: SIMD3<Float>) -> UInt32 {
        let len2 = simd_length_squared(toCamera)
        guard len2 > 1e-8 else { return 0 }
        let s = toCamera.y / len2.squareRoot()
        let band = s < lowBand ? 0 : (s > highBand ? 2 : 1)
        let a = atan2(toCamera.z, toCamera.x)          // −π … π
        let sector = max(0, min(7, Int((a + .pi) * (4 / .pi))))
        return 1 << UInt32(band * 8 + sector)
    }

    /// How well a surface is covered, by the number of distinct directions it was seen from.
    enum Level: Sendable { case single, few, good }

    /// Directions needed for "well covered": at least 90° of spread, or two heights.
    static let goodDirections = 4

    static func level(directions n: Int) -> Level {
        n >= goodDirections ? .good : (n >= 2 ? .few : .single)
    }

    /// Overlay colour (0…1 RGB): red for one direction, amber for 2–3, green for 4 or more.
    static func color(directions n: Int) -> SIMD3<Float> {
        switch level(directions: n) {
        case .single: SIMD3(1.0, 0.25, 0.2)
        case .few: SIMD3(1.0, 0.72, 0.0)
        case .good: SIMD3(0.2, 0.85, 0.35)
        }
    }

    /// Share of points at each level, from a snapshot's per-point direction counts.
    struct SurfaceShares: Equatable, Sendable {
        var single: Float = 0
        var few: Float = 0
        var good: Float = 0
    }

    static func shares(_ directions: Data) -> SurfaceShares {
        guard !directions.isEmpty else { return SurfaceShares() }
        var c = [Int](repeating: 0, count: 3)
        for d in directions {
            switch level(directions: Int(d)) {
            case .single: c[0] += 1
            case .few: c[1] += 1
            case .good: c[2] += 1
            }
        }
        let n = Float(directions.count)
        return SurfaceShares(single: Float(c[0]) / n, few: Float(c[1]) / n, good: Float(c[2]) / n)
    }

    // MARK: Camera height and tilt

    /// Prompt for a low pass below this height range (metres; audit E1).
    static let minHeightSpan: Float = 1.0
    /// Prompt for upward views below this share of keyframes looking more than 10° up (audit E1).
    static let minLookingUp: Float = 0.10
    /// sin 10°: a keyframe "looks up" when its view direction is more than 10° above the horizon.
    static let lookingUpSine: Float = 0.174
    /// No hints before this many keyframes: the start of every capture is narrow.
    static let hintAfterKeyframes = 40

    struct CameraSpread: Equatable, Sendable {
        var keyframes = 0
        /// 5th and 95th percentile of keyframe camera heights (ARKit world y, metres).
        var low: Float = 0
        var high: Float = 0
        /// Share of keyframes looking more than 10° above the horizon.
        var lookingUp: Float = 0

        var heightSpan: Float { high - low }
    }

    static func spread(heights: [Float], forwardY: [Float]) -> CameraSpread {
        guard !heights.isEmpty else { return CameraSpread() }
        let sorted = heights.sorted()
        func pct(_ p: Float) -> Float { sorted[min(sorted.count - 1, Int((Float(sorted.count - 1) * p).rounded()))] }
        let up = forwardY.filter { $0 > lookingUpSine }.count
        return CameraSpread(keyframes: heights.count, low: pct(0.05), high: pct(0.95),
                            lookingUp: forwardY.isEmpty ? 0 : Float(up) / Float(forwardY.count))
    }

    /// The one hint to show while recording, or nil when height and tilt look varied enough.
    static func hint(_ s: CameraSpread) -> String? {
        guard s.keyframes >= hintAfterKeyframes else { return nil }
        if s.heightSpan < minHeightSpan {
            return String(format: "Vary your height: so far all from a %.1f m band. Add a pass from knee height.",
                          s.heightSpan)
        }
        if s.lookingUp < minLookingUp {
            return "Tilt up now and then: only \(Int((s.lookingUp * 100).rounded())) % of photos look upward."
        }
        return nil
    }
}
