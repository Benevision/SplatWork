import SwiftUI

struct CaptureView: View {
    @Environment(AppSettings.self) private var settings
    @Environment(CaptureLibrary.self) private var library
    @Environment(\.scenePhase) private var scenePhase
    @State private var model = CaptureViewModel()
    @State private var stereoModel = StereoCaptureModel()
    @State private var showLibrary = false
    @State private var showSettings = false
    @State private var flash = false
    @State private var sendTarget: CaptureItem?
    @State private var makeTarget: CaptureItem?
    @State private var photosTarget: CaptureItem?
    /// Chosen in the Library: started once it has closed.
    @State private var addAfterLibrary: CaptureAddition?
    @State private var largePreview = false

    var body: some View {
        ZStack {
            if settings.capture.kind == .stereo {
                StereoCaptureView(model: stereoModel, onLibrary: { openLibrary() }, onSettings: { showSettings = true },
                                  onSend: { sendTarget = $0 })
            } else {
            ARCaptureView(model: model, settings: settings.capture)
                .ignoresSafeArea()

            // Keyframe flash
            RoundedRectangle(cornerRadius: 0)
                .strokeBorder(.white.opacity(flash ? 0.9 : 0), lineWidth: 6)
                .ignoresSafeArea()
                .allowsHitTesting(false)

            VStack(spacing: 10) {
                topBar
                if model.isRecording && (showsPreview3D || settings.capture.showMiniMap) {
                    HStack(alignment: .top, spacing: 8) {
                        if showsPreview3D {
                            LivePreviewPanel(model: model, large: $largePreview)
                        } else {
                            MiniMapView(keyframes: model.keyframePositions,
                                        camera: model.stats.cameraPosition,
                                        forward: model.stats.cameraForward,
                                        center: model.lookAtCentroid,
                                        sectors: model.orbitSectors)
                                .frame(width: 130, height: 130)
                        }
                        if settings.capture.showMiniMap {
                            HeightBandView(spread: model.cameraSpread, current: model.stats.cameraPosition.y)
                                .frame(height: showsPreview3D ? 180 : 130)
                        }
                        if !showsPreview3D { Spacer() }
                    }
                    .animation(.spring(duration: 0.3), value: largePreview)
                    .transition(.scale(scale: 0.8, anchor: .topLeading).combined(with: .opacity))
                }
                if model.isRecording && showsCoverageOverlay {
                    HStack {
                        CoverageLegend(shares: model.surfaceShares)
                        Spacer()
                    }
                    .transition(.opacity)
                }
                Spacer()
                guidanceBanner
                bottomBar
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 8)
            }
            if model.phase == .idle && stereoModel.phase == .idle && model.continuing == nil {
                VStack { modePicker.padding(.top, 50); Spacer() }
            }
        }
        .preferredColorScheme(.dark)
        .statusBarHidden(model.isRecording)
        .animation(.spring(duration: 0.3), value: model.isRecording)
        .animation(.easeInOut(duration: 0.25), value: model.stats.guidance)
        .sensoryFeedback(trigger: model.keyframeCount) { _, new in
            (settings.capture.haptics && new > 0) ? .impact(weight: .light, intensity: 0.6) : nil
        }
        .onChange(of: model.keyframeCount) { _, new in
            guard new > 0 else { return }
            flash = true
            withAnimation(.easeOut(duration: 0.25)) { flash = false }
        }
        .onAppear { activate() }
        .onChange(of: settings.capture) { _, new in
            if new.kind == .stereo { if model.phase == .idle { model.pauseSession() } }
            else if !model.isRecording { stereoModel.stop(); model.startSession(settings: new) }
        }
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .background:
                if model.isRecording {
                    model.autoStopMessage = "Recording stopped because the app went to the background."
                    model.stopRecording()
                }
                if stereoModel.phase == .recording { stereoModel.toggle(settings: settings.capture) }
            case .active:
                if !showLibrary && !showSettings && makeTarget == nil && photosTarget == nil { activate() }
            default: break
            }
        }
        .fullScreenCover(isPresented: $showLibrary, onDismiss: {
            let next = addAfterLibrary
            addAfterLibrary = nil
            if case .photos(let item)? = next { addPhotos(item); return }
            activate()
            if case .scan(let item)? = next { addScan(item) }
        }) {
            LibraryView(onAdd: { addAfterLibrary = $0; showLibrary = false })
        }
        .fullScreenCover(item: $photosTarget, onDismiss: { activate() }) { item in
            SurfacePhotosView(item: item, settings: settings.capture)
        }
        .sheet(isPresented: $showSettings, onDismiss: { activate() }) {
            SettingsView()
        }
        .sheet(isPresented: $model.showFinished) {
            if let summary = model.lastSummary {
                CaptureFinishedSheet(summary: summary,
                                     autoStopMessage: model.autoStopMessage,
                                     spread: model.cameraSpread,
                                     shares: summary.pointCount > 0 ? model.surfaceShares : nil,
                                     onSend: {
                                         model.showFinished = false
                                         Task {
                                             await library.reload()
                                             // Let the summary sheet finish dismissing first.
                                             try? await Task.sleep(for: .milliseconds(500))
                                             sendTarget = library.item(at: summary.url)
                                         }
                                     },
                                     onMakeSplat: {
                                         model.showFinished = false
                                         Task {
                                             await library.reload()
                                             try? await Task.sleep(for: .milliseconds(500))
                                             if let item = library.item(at: summary.url) {
                                                 // training wants the whole GPU: no AR session underneath
                                                 model.pauseSession()
                                                 makeTarget = item
                                             }
                                         }
                                     },
                                     onLibrary: {
                                         model.showFinished = false
                                         openLibrary()
                                     },
                                     onAdd: { photos in
                                         model.showFinished = false
                                         Task {
                                             await library.reload()
                                             try? await Task.sleep(for: .milliseconds(500))
                                             guard let item = library.item(at: summary.url) else { return }
                                             if photos { addPhotos(item) } else { addScan(item) }
                                         }
                                     },
                                     onDiscard: { model.discardLastCapture() })
                    .presentationDetents([.medium, .large])
            }
        }
        .sheet(item: $sendTarget) { item in
            SendToMacView(item: item)
        }
        .fullScreenCover(item: $makeTarget, onDismiss: { activate() }) { item in
            MakeSplatView(item: item)
        }
        .alert("SplatWork Capture", isPresented: Binding(
            get: { model.errorMessage != nil },
            set: { if !$0 { model.errorMessage = nil } })) {
            if model.errorMessage?.contains("Settings") == true {
                Button("Open Settings") {
                    if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                }
            }
            Button("OK", role: .cancel) {}
        } message: {
            Text(model.errorMessage ?? "")
        }
    }

    /// The next recording adds to this capture.
    private func addScan(_ item: CaptureItem) {
        settings.capture.kind = .lidar
        model.startSession(settings: settings.capture)
        model.beginContinuing(item.url, name: item.name, settings: settings.capture)
    }

    private func addPhotos(_ item: CaptureItem) {
        // ARKit and the ultra-wide photo camera can't run together
        model.cancelContinuing()
        model.pauseSession()
        stereoModel.stop()
        photosTarget = item
    }

    private var showsPreview3D: Bool {
        settings.capture.showPreview3D && settings.capture.buildPointCloud && settings.capture.recordDepth && model.stats.hasDepth
    }

    private func openLibrary() {
        model.cancelContinuing()
        model.pauseSession()
        stereoModel.stop()
        showLibrary = true
    }

    /// Runs the camera for the current mode: ARKit for LiDAR captures, the dual-wide camera for stereo.
    private func activate() {
        if settings.capture.kind == .stereo {
            model.pauseSession()
            stereoModel.start(settings: settings.capture)
        } else {
            stereoModel.stop()
            model.startSession(settings: settings.capture)
        }
    }

    private var modePicker: some View {
        @Bindable var s = settings
        return Picker("Mode", selection: $s.capture.kind) {
            ForEach(CaptureKind.allCases) { Text($0.label).tag($0) }
        }
        .pickerStyle(.segmented)
        .frame(width: 200)
        .padding(4)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
    }

    // MARK: - Top

    private var topBar: some View {
        HStack(spacing: 8) {
            trackingPill
            Spacer()
            if model.isRecording, let start = model.recordingStart {
                TimelineView(.periodic(from: start, by: 1)) { ctx in
                    let s = Int(ctx.date.timeIntervalSince(start))
                    Label(String(format: "%d:%02d", s / 60, s % 60), systemImage: "record.circle")
                        .font(.footnote.monospacedDigit().weight(.semibold))
                        .foregroundStyle(.red)
                        .padding(.horizontal, 10).padding(.vertical, 6)
                        .background(.ultraThinMaterial, in: Capsule())
                }
            }
            if settings.capture.showOverlay && settings.capture.buildPointCloud && model.stats.hasDepth {
                overlayToggle
            }
            Text(model.stats.hasDepth ? "LiDAR" : "No depth")
                .font(.caption.weight(.semibold))
                .padding(.horizontal, 10).padding(.vertical, 6)
                .background(.ultraThinMaterial, in: Capsule())
                .foregroundStyle(model.stats.hasDepth ? .green : .secondary)
        }
        .padding(.top, 4)
    }

    private var showsCoverageOverlay: Bool {
        settings.capture.showOverlay && settings.capture.buildPointCloud && settings.capture.overlayStyle == .coverage
            && model.stats.hasDepth
    }

    /// Switches the dots between Coverage colours and the scene's true colours.
    private var overlayToggle: some View {
        @Bindable var s = settings
        let coverage = settings.capture.overlayStyle == .coverage
        return Button {
            s.capture.overlayStyle = coverage ? .color : .coverage
        } label: {
            Label(coverage ? "Coverage" : "Colour", systemImage: coverage ? "circle.hexagongrid.fill" : "paintpalette")
                .font(.caption.weight(.semibold))
                .padding(.horizontal, 10).padding(.vertical, 6)
                .background(.ultraThinMaterial, in: Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(coverage ? "Overlay shows coverage. Show true colour" : "Overlay shows true colour. Show coverage")
    }

    private var trackingPill: some View {
        let (text, color): (String, Color) = switch model.stats.tracking {
        case .normal: ("Tracking", .green)
        case .limited: ("Limited tracking", .yellow)
        case .notAvailable: ("No tracking", .red)
        }
        return HStack(spacing: 6) {
            Circle().fill(color).frame(width: 8, height: 8)
            Text(text).font(.caption.weight(.semibold))
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(.ultraThinMaterial, in: Capsule())
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder
    private var guidanceBanner: some View {
        if let msg = model.stats.guidance.message {
            Label(msg, systemImage: model.stats.guidance.isSevere ? "exclamationmark.triangle.fill" : "info.circle.fill")
                .font(.callout.weight(.semibold))
                .multilineTextAlignment(.center)
                .padding(.horizontal, 14).padding(.vertical, 10)
                .background((model.stats.guidance.isSevere ? Color.orange : Color.black).opacity(0.7),
                            in: RoundedRectangle(cornerRadius: 12))
                .foregroundStyle(.white)
                .transition(.move(edge: .bottom).combined(with: .opacity))
                .id(msg)
        } else if let hint = model.coverageHint {
            Label(hint, systemImage: "arrow.up.and.down.circle.fill")
                .font(.callout.weight(.semibold))
                .multilineTextAlignment(.center)
                .padding(.horizontal, 14).padding(.vertical, 10)
                .background(Color.blue.opacity(0.7), in: RoundedRectangle(cornerRadius: 12))
                .foregroundStyle(.white)
                .transition(.move(edge: .bottom).combined(with: .opacity))
                .id(hint)
        } else if model.phase == .idle, let c = model.continuing {
            Text("Adding to “\(c.name)”. Press record, then film from further back, or wherever it needs more.")
                .font(.footnote).multilineTextAlignment(.center)
                .padding(.horizontal, 12).padding(.vertical, 8)
                .background(.black.opacity(0.5), in: RoundedRectangle(cornerRadius: 12))
                .foregroundStyle(.white.opacity(0.9))
        } else if !model.isRecording && model.phase == .idle {
            Text("Press record, then walk slowly around your subject.")
                .font(.footnote)
                .padding(.horizontal, 12).padding(.vertical, 8)
                .background(.black.opacity(0.5), in: Capsule())
                .foregroundStyle(.white.opacity(0.9))
        }
    }

    // MARK: - Bottom

    private var bottomBar: some View {
        VStack(spacing: 12) {
            if model.isRecording || model.phase == .finishing {
                HStack(spacing: 22) {
                    stat("\(model.stats.keyframes)", "frames")
                    stat(model.stats.bytes.formattedBytes, "stored")
                    if model.stats.rejectedBlurry > 0 {
                        stat("\(model.stats.rejectedBlurry)", "skipped (blur)")
                    }
                }
                .padding(.horizontal, 16).padding(.vertical, 8)
                .background(.ultraThinMaterial, in: Capsule())
            }
            if model.phase == .idle, model.continuing != nil {
                Button("Cancel adding") { model.cancelContinuing() }
                    .font(.footnote.weight(.semibold))
                    .padding(.horizontal, 14).padding(.vertical, 8)
                    .background(.ultraThinMaterial, in: Capsule())
                    .buttonStyle(.plain)
            }
            HStack {
                HStack {
                    circleButton("square.stack.3d.up", label: "Library") { openLibrary() }
                    Spacer()
                }
                .frame(maxWidth: .infinity)
                .opacity(model.phase == .idle ? 1 : 0)
                .disabled(model.phase != .idle)
                RecordButton(phase: model.phase) {
                    if model.isRecording { model.stopRecording() } else { model.startRecording(settings: settings.capture) }
                }
                .disabled(waitingForPlace)
                .opacity(waitingForPlace ? 0.4 : 1)
                HStack(spacing: 10) {
                    Spacer()
                    circleButton("gearshape", label: "Settings") { showSettings = true }
                }
                .frame(maxWidth: .infinity)
                .opacity(model.phase == .idle ? 1 : 0)
                .disabled(model.phase != .idle)
            }
        }
    }

    /// Adding to a saved capture: recording starts once the phone knows where it is.
    private var waitingForPlace: Bool { model.phase == .idle && model.continuing != nil && model.stats.findingPlace }

    private func stat(_ value: String, _ label: String) -> some View {
        VStack(spacing: 0) {
            Text(value).font(.headline.monospacedDigit()).contentTransition(.numericText())
            Text(label).font(.caption2).foregroundStyle(.secondary)
        }
    }

    private func circleButton(_ icon: String, label: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.title3.weight(.semibold))
                .frame(width: 54, height: 54)
                .background(.ultraThinMaterial, in: Circle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }
}

struct RecordButton: View {
    let phase: CaptureViewModel.Phase
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle().strokeBorder(.white, lineWidth: 5).frame(width: 84, height: 84)
                if phase == .finishing {
                    ProgressView().tint(.white).controlSize(.large)
                } else {
                    RoundedRectangle(cornerRadius: phase == .recording ? 8 : 34)
                        .fill(.red)
                        .frame(width: phase == .recording ? 34 : 68, height: phase == .recording ? 34 : 68)
                }
            }
            .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .disabled(phase == .finishing)
        .animation(.spring(duration: 0.3), value: phase)
        .accessibilityLabel(phase == .recording ? "Stop recording" : "Start recording")
    }
}

struct CaptureFinishedSheet: View {
    let summary: CaptureSummary
    let autoStopMessage: String?
    let spread: CoverageMath.CameraSpread
    let shares: CoverageMath.SurfaceShares?
    let onSend: () -> Void
    let onMakeSplat: () -> Void
    let onLibrary: () -> Void
    /// true = ultra-wide photos, false = more LiDAR scanning.
    let onAdd: (Bool) -> Void
    let onDiscard: () -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var confirmDiscard = false

    var body: some View {
        NavigationStack {
            List {
                if let autoStopMessage {
                    Label(autoStopMessage, systemImage: "info.circle").foregroundStyle(.orange)
                }
                Section {
                    LabeledContent("Name", value: summary.name)
                    LabeledContent("Keyframes", value: summary.added.map { "\(summary.frameCount) (\($0) added)" } ?? "\(summary.frameCount)")
                    LabeledContent("Size", value: summary.bytes.formattedBytes)
                    LabeledContent("Duration", value: Duration.seconds(summary.duration).formatted(.time(pattern: .minuteSecond)))
                    if summary.pointCount > 0 {
                        LabeledContent("Point cloud", value: "\(summary.pointCount.formatted()) points")
                    }
                }
                if spread.keyframes > 0 { coverageSection }
                if summary.frameCount < 30 {
                    Label("That's only a few frames. Most scenes need 100–400 keyframes covering every side.",
                          systemImage: "exclamationmark.triangle")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                Section {
                    Button { onMakeSplat() } label: { Label("Make splat", systemImage: "sparkles") }
                    Button { onSend() } label: { Label("Send to Mac", systemImage: "desktopcomputer.and.arrow.down") }
                    Button { onLibrary() } label: { Label("Open Library", systemImage: "square.stack.3d.up") }
                }
                Section {
                    Button { onAdd(false) } label: { Label("Continue LiDAR scan", systemImage: "plus.viewfinder") }
                    if SurfacePhotoCamera.isSupported {
                        Button { onAdd(true) } label: { Label("Add ultra-wide photos", systemImage: "camera.macro") }
                    }
                } header: {
                    Text("Add to this capture")
                } footer: {
                    Text("Surfaces come out cleaner when they were also filmed from further back, with more of them in each photo. "
                         + "Continue the scan from a few steps away, or take some ultra-wide photos.")
                }
                Section {
                    Button(role: .destructive) { confirmDiscard = true } label: {
                        Label(summary.added == nil ? "Discard Capture" : "Remove Added Keyframes", systemImage: "trash")
                    }
                }
            }
            .navigationTitle("Capture saved")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
            }
            .confirmationDialog(summary.added.map { "Remove the \($0) keyframes you just added? The capture goes back to how it was." }
                                    ?? "Discard this capture? This deletes it from the iPhone.",
                                isPresented: $confirmDiscard, titleVisibility: .visible) {
                Button(summary.added == nil ? "Discard" : "Remove", role: .destructive) { onDiscard() }
            }
        }
    }

    /// How varied the viewpoints were: splats hold up only near the heights and directions photographed.
    @ViewBuilder
    private var coverageSection: some View {
        let short = spread.heightSpan < CoverageMath.minHeightSpan
        let fewUp = spread.lookingUp < CoverageMath.minLookingUp
        let thin = (shares?.good ?? 1) < 0.5
        Section {
            LabeledContent("Height range", value: String(format: "%.1f m", spread.heightSpan))
                .foregroundStyle(short ? .orange : .primary)
            LabeledContent("Photos looking up", value: "\(Int((spread.lookingUp * 100).rounded())) %")
                .foregroundStyle(fewUp ? .orange : .primary)
            if let shares {
                LabeledContent("Surfaces seen from 4+ directions", value: "\(Int((shares.good * 100).rounded())) %")
                    .foregroundStyle(thin ? .orange : .primary)
            }
        } header: {
            Text("Coverage")
        } footer: {
            if short || fewUp || thin {
                Text("The splat will look right near the heights and directions you filmed from, and fall apart further "
                     + "away. "
                     + (short ? "Next time, add a pass from knee height and one held high. " : "")
                     + (fewUp ? "Tilt up at some views. " : "")
                     + (thin ? "Red and amber areas in the Coverage overlay were seen from few directions: walk around them." : ""))
            }
        }
    }
}
