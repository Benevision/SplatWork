import AVFoundation
import Foundation
import ImageIO

/// Takes full-resolution photos with the ultra-wide camera, to add to a finished LiDAR capture. ARKit doesn't offer
/// that camera and can't run beside it, so these photos have no tracked position: SplatWork's camera solver places
/// them by matching them to the scan's photos. All AVFoundation work runs on `queue`.
final class SurfacePhotoCamera: NSObject, @unchecked Sendable {
    struct Shot: Sendable { var rel: String; var count: Int }

    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "splatcapture.surface")
    private let output = AVCapturePhotoOutput()
    private var device: AVCaptureDevice?
    private var fieldOfView: Float = 0
    private var capture: URL?
    private var taken: [String] = []
    private var busy = false
    private lazy var exposure = CappedExposure(queue: queue, log: { print("[SplatWork Surface photos] \($0)") })

    var onChange: (@Sendable ([String], Bool) -> Void)?
    var onError: (@Sendable (String) -> Void)?

    static var isSupported: Bool { AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back) != nil }

    /// Photos of about 12 MP: more than training uses, and quick to take.
    static let wantedPixels = 13_000_000

    func start(capture: URL, settings: CaptureSettings) {
        queue.async { [self] in
            self.capture = capture
            do {
                if device == nil { try configure() }
                guard let device else { return }
                if (try? device.lockForConfiguration()) != nil {
                    CameraLimits.capShutter(device, seconds: settings.maxShutterSeconds)
                    device.unlockForConfiguration()
                }
                exposure.start(device, seconds: settings.maxShutterSeconds)
                if !session.isRunning { session.startRunning() }
            } catch { onError?(error.localizedDescription) }
        }
    }

    func stop() {
        queue.async { [self] in
            exposure.stop()
            if session.isRunning { session.stopRunning() }
        }
    }

    private func configure() throws {
        guard let d = AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back) else {
            throw StereoCaptureError.unsupported("This iPhone has no ultra-wide camera.")
        }
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        session.sessionPreset = .photo
        let input = try AVCaptureDeviceInput(device: d)
        guard session.canAddInput(input), session.canAddOutput(output) else {
            throw StereoCaptureError.unsupported("The ultra-wide camera couldn't be set up.")
        }
        session.addInput(input)
        session.addOutput(output)
        output.maxPhotoQualityPrioritization = .balanced
        let sizes = d.activeFormat.supportedMaxPhotoDimensions
        func pixels(_ s: CMVideoDimensions) -> Int { Int(s.width) * Int(s.height) }
        if let best = sizes.filter({ pixels($0) <= Self.wantedPixels }).max(by: { pixels($0) < pixels($1) }) {
            output.maxPhotoDimensions = best
        }
        try d.lockForConfiguration()
        if d.isGeometricDistortionCorrectionSupported { d.isGeometricDistortionCorrectionEnabled = true }   // straight lines stay straight
        if d.isFocusModeSupported(.continuousAutoFocus) { d.focusMode = .continuousAutoFocus }
        let corrected = d.isGeometricDistortionCorrectionSupported && d.isGeometricDistortionCorrectionEnabled
        fieldOfView = corrected ? d.activeFormat.geometricDistortionCorrectedVideoFieldOfView : d.activeFormat.videoFieldOfView
        d.unlockForConfiguration()
        // sensor orientation, like the scan's photos
        if let c = output.connection(with: .video), c.isVideoRotationAngleSupported(0) { c.videoRotationAngle = 0 }
        device = d
    }

    func shoot() {
        queue.async { [self] in
            guard !busy, session.isRunning, capture != nil else { return }
            busy = true
            onChange?(taken, true)
            let s = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.jpeg])
            s.maxPhotoDimensions = output.maxPhotoDimensions
            s.photoQualityPrioritization = .balanced
            s.flashMode = .off
            output.capturePhoto(with: s, delegate: self)
        }
    }

    /// Removes the last photo taken here.
    func undo() {
        queue.async { [self] in
            guard !busy, let capture, let last = taken.last else { return }
            do { try CaptureEdits.remove(photo: last, from: capture); taken.removeLast() } catch { onError?(error.localizedDescription) }
            onChange?(taken, false)
        }
    }

    private func save(_ data: Data) throws {
        guard let capture else { return }
        guard let src = CGImageSourceCreateWithData(data as CFData, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
              let w = props[kCGImagePropertyPixelWidth as String] as? Int,
              let h = props[kCGImagePropertyPixelHeight as String] as? Int else { throw CaptureEdits.EditError.unreadable }
        let exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any]
        let fov = fieldOfView > 10 ? fieldOfView : 106
        let focal = Float(max(w, h)) / 2 / tan(fov * .pi / 360)       // the stated field of view is along the long side
        let rel = try CaptureEdits.add(photo: data, to: capture) {
            ExtraPhoto(image: $0, width: w, height: h, focal: focal,
                       exposureDuration: exif?[kCGImagePropertyExifExposureTime as String] as? Double,
                       iso: (exif?[kCGImagePropertyExifISOSpeedRatings as String] as? [Double])?.first)
        }
        taken.append(rel)
    }
}

extension SurfacePhotoCamera: AVCapturePhotoCaptureDelegate {
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: (any Error)?) {
        let data = error == nil ? photo.fileDataRepresentation() : nil
        let message = error?.localizedDescription
        queue.async { [self] in
            if let data { do { try save(data) } catch { onError?(error.localizedDescription) } }
            else { onError?("The photo failed: \(message ?? "no data")") }
            busy = false
            onChange?(taken, false)
        }
    }
}
