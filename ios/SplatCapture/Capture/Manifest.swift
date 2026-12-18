import Foundation

/// `manifest.json` of a `.splatcapture` bundle — see docs/PROTOCOL.md §1.
struct CaptureManifest: Codable, Sendable {
    var format: String = "splatcapture"
    var version: Int = 1
    var source: String? = "iphone"
    var name: String
    var createdAt: Date
    var device: String
    var appVersion: String
    var hasLiDAR: Bool
    var coordinateSystem: String = "arkit"
    var imageWidth: Int
    var imageHeight: Int
    var depthWidth: Int?
    var depthHeight: Int?
    var frames: [ManifestFrame]
    /// Photos added later without a tracked position (ultra-wide surface photos): the camera solver places them.
    var extraPhotos: [ExtraPhoto]? = nil
    /// Only this box (ARKit world) is wanted. Nothing is deleted from the capture.
    var crop: CropRegion? = nil
}

/// A photo taken after the scan with the ultra-wide camera. Its position is unknown until the solver matches it.
struct ExtraPhoto: Codable, Sendable {
    /// Path in the bundle (`extra/000000.jpg`).
    var image: String
    var width: Int
    var height: Int
    /// Focal length in saved-image pixels, from the lens's stated field of view: a starting value for the solver.
    var focal: Float
    var camera: String = "ultrawide"
    var exposureDuration: Double?
    var iso: Double?
}

struct ManifestFrame: Codable, Sendable {
    var index: Int
    var timestamp: Double
    var image: String
    var depth: String?
    var confidence: String?
    /// fx, fy, cx, cy in saved-image pixels.
    var intrinsics: [Float]
    /// 4x4 column-major (simd_float4x4 memory order), ARKit camera convention.
    var cameraToWorld: [Float]
    var trackingState: String
    var exposureDuration: Double?
    var iso: Double?
    var sharpness: Float?
    /// Pixel size, when it differs from the manifest's (a scan continued with another camera format).
    var imageWidth: Int? = nil
    var imageHeight: Int? = nil
    /// 0 (absent) = the first recording; 1, 2, … = added later. Movement between sessions says nothing.
    var session: Int? = nil
}

/// Lenient reader used by the library — tolerates partial / older manifests.
struct ManifestSummary: Decodable, Sendable {
    var name: String?
    var createdAt: Date?
    var device: String?
    var hasLiDAR: Bool?
    var source: String?
    var imageWidth: Int?
    var imageHeight: Int?
    var frames: [FrameStub]?
    var extraPhotos: [FrameStub]?
    var crop: CropRegion?

    struct FrameStub: Decodable, Sendable {}
}

enum ManifestCoding {
    static func encoder() -> JSONEncoder {
        let e = JSONEncoder()
        e.dateEncodingStrategy = .iso8601
        e.outputFormatting = [.withoutEscapingSlashes]
        return e
    }

    static func decoder() -> JSONDecoder {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .iso8601
        return d
    }
}
