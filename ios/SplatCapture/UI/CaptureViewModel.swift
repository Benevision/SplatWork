import Foundation
import Observation
import simd
import UIKit

@MainActor
@Observable
final class CaptureViewModel {
    enum Phase: Equatable {
        case idle
        case recording
        case finishing
    }

    let engine = CaptureEngine()

    private(set) var phase: Phase = .idle
    private(set) var stats = LiveStats()
    private(set) var keyframeCount = 0
    private(set) var keyframePositions: [SIMD3<Float>] = []
    private(set) var lookAtCentroid: SIMD3<Float>?
    /// 24 sectors around the subject; true = a keyframe looked at the subject from that direction.
    private(set) var orbitSectors = [Bool](repeating: false, count: 24)
    /// Camera height range and upward views of this recording's keyframes.
    private(set) var cameraSpread = CoverageMath.CameraSpread()
    /// Share of the point cloud seen from one, 2–3, or 4+ directions (from the latest overlay snapshot).
    private(set) var surfaceShares = CoverageMath.SurfaceShares()
    /// The height or tilt hint to show while recording, if any.
    var coverageHint: String? { isRecording ? CoverageMath.hint(cameraSpread) : nil }
    private(set) var recordingStart: Date?
    private(set) var lastSummary: CaptureSummary?
    var errorMessage: String?
    var autoStopMessage: String?
    var showFinished = false

    /// The saved capture the next recording adds to, if any.
    struct Continuation: Equatable { var url: URL; var name: String }
    private(set) var continuing: Continuation?
    /// Where the model needs filming next ("2 m to your left"), while recording.
    private(set) var coverageNeed: String?

    @ObservationIgnored let preview = LivePreviewScene()
    @ObservationIgnored private var weakSpots: [CoverageMath.WeakSpot] = []
    @ObservationIgnored private var lastRecorder: CaptureRecorder?
    @ObservationIgnored weak var renderer: PointCloudRenderer?
    @ObservationIgnored private var lookAtSum = SIMD3<Float>.zero
    @ObservationIgnored private var lookAtCount = 0
    @ObservationIgnored private var keyframeHeights: [Float] = []
    @ObservationIgnored private var keyframeForwardY: [Float] = []
    @ObservationIgnored private var runningSettings: CaptureSettings?
    @ObservationIgnored private var isSessionRunning = false

    init() {
        engine.onStats = { [weak self] s in
            Task { @MainActor in
                guard let self else { return }
                self.stats = s
                guard self.phase == .recording else { return }
                self.preview.follow(s.cameraTransform)
                let need = self.weakSpots.min { simd_distance($0.position, s.cameraPosition) < simd_distance($1.position, s.cameraPosition) }
                    .map { "Film from more sides: " + CoverageMath.bearing(from: s.cameraPosition, forward: s.cameraForward, to: $0.position) }
                if need != self.coverageNeed { self.coverageNeed = need }
            }
        }
        engine.onKeyframe = { [weak self] e in
            Task { @MainActor in self?.handleKeyframe(e) }
        }
        engine.onPoints = { [weak self] snapshot in
            Task { @MainActor in
                guard let self else { return }
                self.renderer?.update(snapshot)
                guard self.phase == .recording else { return }
                self.surfaceShares = CoverageMath.shares(snapshot.directions)
                // at the start everything has been seen from one side only: no news
                self.weakSpots = self.keyframeCount < 15 ? []
                    : CoverageMath.weakSpots(positions: snapshot.positions, directions: snapshot.directions, count: snapshot.count)
                self.preview.update(snapshot, keyframes: self.keyframePositions, weak: self.weakSpots, phoneAt: self.stats.cameraPosition)
            }
        }
        engine.onAutoStop = { [weak self] reason in
            Task { @MainActor in
                guard let self, self.phase == .recording else { return }
                self.autoStopMessage = "Recording stopped: \(reason)"
                self.stopRecording()
            }
        }
        engine.onError = { [weak self] message in
            Task { @MainActor in self?.errorMessage = message }
        }
    }

    var isRecording: Bool { phase == .recording }

    // MARK: Session

    func startSession(settings: CaptureSettings) {
        guard DeviceInfo.isARSupported else {
            errorMessage = "This device doesn't support ARKit world tracking."
            return
        }
        let needsReset = runningSettings.map { !$0.sameSessionConfiguration(as: settings) } ?? true
        // Only re-run when a session-relevant setting changed or we were paused.
        if !isSessionRunning || needsReset {
            engine.run(settings: settings, reset: needsReset)
            runningSettings = settings
            isSessionRunning = true
            // a restart loses the saved capture's coordinates: find the place again
            if needsReset, let c = continuing { beginContinuing(c.url, name: c.name, settings: settings) }
        }
        renderer?.apply(settings: settings)
        UIApplication.shared.isIdleTimerDisabled = true
    }

    func pauseSession() {
        guard phase == .idle else { return }
        engine.pause()
        isSessionRunning = false
        UIApplication.shared.isIdleTimerDisabled = false
    }

    // MARK: Adding to a saved capture

    /// Makes the next recording add to this capture. The camera has to be running (`startSession`).
    func beginContinuing(_ url: URL, name: String, settings: CaptureSettings) {
        guard phase == .idle else { return }
        continuing = Continuation(url: url, name: name)
        Task {
            do {
                try await engine.prepareToContinue(url, settings: settings)
                let cloud = await Task.detached { SavedCloud(contentsOf: url.appendingPathComponent("points.ply"),
                                                                      views: url.appendingPathComponent(CaptureRecorder.viewsName))?.snapshot(maxPoints: 160_000) }.value
                // the earlier dots, to find the way back by
                if continuing?.url == url, phase == .idle, let cloud { renderer?.update(cloud) }
            } catch {
                continuing = nil
                errorMessage = error.localizedDescription
            }
        }
    }

    func cancelContinuing() {
        guard phase == .idle, continuing != nil else { return }
        continuing = nil
        renderer?.clear()
    }

    // MARK: Recording

    func startRecording(settings: CaptureSettings) {
        guard phase == .idle else { return }
        if CaptureStore.freeSpace < 500_000_000 {
            errorMessage = "Less than 500 MB of storage is free. Delete old captures or free up space first."
            return
        }
        // Make sure the session runs the current settings before recording.
        startSession(settings: settings)
        let recorder: CaptureRecorder
        do {
            recorder = try engine.startRecording(settings: settings, continuing: continuing?.url)
            lastRecorder = recorder
        } catch {
            errorMessage = error.localizedDescription
            return
        }
        keyframeCount = 0
        keyframePositions = []
        orbitSectors = [Bool](repeating: false, count: orbitSectors.count)
        lookAtSum = .zero
        lookAtCount = 0
        lookAtCentroid = nil
        keyframeHeights = []
        keyframeForwardY = []
        cameraSpread = CoverageMath.CameraSpread()
        surfaceShares = CoverageMath.SurfaceShares()
        recordingStart = Date()
        autoStopMessage = nil
        weakSpots = []
        coverageNeed = nil
        preview.clear()
        if continuing == nil { renderer?.clear() }
        for p in recorder.earlierPoses {
            keyframePositions.append(p.position); keyframeHeights.append(p.position.y); keyframeForwardY.append(p.forward.y)
            lookAtSum += p.position + p.forward * 1.5; lookAtCount += 1
        }
        if !keyframePositions.isEmpty { cameraSpread = CoverageMath.spread(heights: keyframeHeights, forwardY: keyframeForwardY) }
        phase = .recording
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
    }

    func stopRecording() {
        guard phase == .recording else { return }
        phase = .finishing
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        engine.stopRecording { [weak self] result in
            Task { @MainActor in self?.finished(result) }
        }
    }

    func discardLastCapture() {
        // through the recorder: for a continued capture only what was added goes
        lastRecorder?.discard()
        lastRecorder = nil
        lastSummary = nil
        showFinished = false
    }

    private func finished(_ result: Result<CaptureSummary, any Error>) {
        phase = .idle
        recordingStart = nil
        coverageNeed = nil
        continuing = nil
        switch result {
        case .success(let s):
            lastSummary = s
            showFinished = true
            UINotificationFeedbackGenerator().notificationOccurred(.success)
        case .failure(let e):
            errorMessage = e.localizedDescription
            renderer?.clear()
        }
    }

    private func handleKeyframe(_ e: KeyframeEvent) {
        guard phase == .recording else { return }
        keyframeCount += 1
        keyframePositions.append(e.position)
        keyframeHeights.append(e.position.y)
        keyframeForwardY.append(e.forward.y)
        cameraSpread = CoverageMath.spread(heights: keyframeHeights, forwardY: keyframeForwardY)
        lookAtSum += e.lookAt
        lookAtCount += 1
        let center = lookAtSum / Float(lookAtCount)
        lookAtCentroid = center
        // Recompute the orbit coverage around the (moving) centroid.
        var sectors = [Bool](repeating: false, count: orbitSectors.count)
        for p in keyframePositions {
            let d = p - center
            guard d.x * d.x + d.z * d.z > 0.01 else { continue }
            let a = atan2(d.z, d.x)
            let idx = Int(((a + .pi) / (2 * .pi)) * Float(sectors.count)) % sectors.count
            sectors[idx] = true
        }
        orbitSectors = sectors
    }
}
