import Foundation

enum KeyframeMode: String, Codable, CaseIterable, Identifiable, Sendable {
    case motion, timed
    var id: String { rawValue }
    var label: String { self == .motion ? "Automatic (by movement)" : "Timed interval" }
}

enum ImageFileFormat: String, Codable, CaseIterable, Identifiable, Sendable {
    case jpeg, heic
    var id: String { rawValue }
    var label: String { self == .jpeg ? "JPEG" : "HEIC" }
    var fileExtension: String { self == .jpeg ? "jpg" : "heic" }
}

enum ConfidenceLevel: Int, Codable, CaseIterable, Identifiable, Sendable {
    case low = 0, medium = 1, high = 2
    var id: Int { rawValue }
    var label: String {
        switch self {
        case .low: "Low (keep everything)"
        case .medium: "Medium"
        case .high: "High only"
        }
    }
}

enum OverlayStyle: String, Codable, CaseIterable, Identifiable, Sendable {
    case coverage, color, highlight
    var id: String { rawValue }
    var label: String {
        switch self {
        case .coverage: "Coverage"
        case .color: "True colour"
        case .highlight: "Highlight"
        }
    }
}

/// What the Capture tab records: ARKit poses with LiDAR depth, or synchronised photo pairs from the wide and
/// ultra-wide cameras (no ARKit poses: the Mac solves the cameras, the pair's factory calibration gives the scale).
enum CaptureKind: String, Codable, CaseIterable, Identifiable, Sendable {
    case lidar, stereo
    var id: String { rawValue }
    var label: String { self == .lidar ? "LiDAR" : "Stereo" }
}

/// Immutable snapshot of every capture-related setting, handed to the
/// capture engine (which runs off the main actor) when a session starts.
struct CaptureSettings: Codable, Sendable, Equatable {
    var mode: KeyframeMode = .motion
    /// Metres.
    var minTranslation: Float = 0.07
    /// Degrees.
    var minRotationDegrees: Float = 6
    /// Maximum keyframes per second.
    var maxKeyframeRate: Double = 3
    /// Seconds (timed mode).
    var timedInterval: Double = 0.5

    var requireNormalTracking: Bool = true
    var rejectBlurry: Bool = true
    /// Estimated motion blur (pixels at the saved resolution) above which a frame is rejected.
    var maxMotionBlurPixels: Float = 2.5
    /// Relative sharpness (vs. recent frames) below which a frame is rejected.
    var minRelativeSharpness: Float = 0.55

    /// `VideoFormatOption.id`; nil = ARKit default.
    var videoFormatID: String? = nil
    /// A full-resolution photo per keyframe (photo pipeline: much less motion blur than the video stream in tests).
    var highResolutionStills: Bool = true
    var imageFormat: ImageFileFormat = .jpeg
    var imageQuality: Double = 0.9

    var recordDepth: Bool = true
    var smoothedDepth: Bool = false
    var saveConfidence: Bool = true

    var buildPointCloud: Bool = true
    /// Centimetres.
    var voxelSizeCm: Float = 1.5
    var minConfidence: ConfidenceLevel = .medium
    /// Metres.
    var maxDepth: Float = 4.0

    var lockExposureWhileRecording: Bool = true
    /// Longest shutter allowed when exposure is locked for recording (seconds; 0 = whatever auto-exposure
    /// chose). Blur ruins splats while sensor noise averages out across views, so this favours a fast
    /// shutter: at walking pace 1/60 s smears ~11 px, 1/250 s ~3 px. ISO rises to keep the brightness.
    var maxShutterSeconds: Double = 1.0 / 250
    var autoFocus: Bool = true
    var maxFrames: Int = 1500

    var showOverlay: Bool = true
    /// Coverage colours points by how many directions they were seen from (red 1, amber 2–3, green 4+).
    var overlayStyle: OverlayStyle = .coverage
    var overlayPointSize: Float = 3
    /// Leave out dots that are behind a surface the camera sees now (live LiDAR depth).
    var hideOccludedDots: Bool = true
    /// Live 3D view of the model at the top of the screen (in place of the top-down map while there is LiDAR).
    var showPreview3D: Bool = true
    var showMiniMap: Bool = true
    var haptics: Bool = true

    /// Capture tab mode.
    var kind: CaptureKind = .lidar
    /// Stereo mode: seconds between photo pairs.
    var stereoInterval: Double = 0.8
    /// Stereo mode: also record the dual camera's own depth map with each pair, where the phone supports it.
    var stereoDepth: Bool = true
    /// Both modes: turn the torch on while recording (dim scenes: a fast shutter without maxing out ISO).
    var torchWhileRecording: Bool = false
}

extension CaptureSettings {
    /// True when both settings produce the same ARKit configuration (so tracking need not be reset).
    func sameSessionConfiguration(as o: CaptureSettings) -> Bool {
        videoFormatID == o.videoFormatID && highResolutionStills == o.highResolutionStills
            && recordDepth == o.recordDepth && smoothedDepth == o.smoothedDepth
            && showOverlay == o.showOverlay && autoFocus == o.autoFocus
    }
}
