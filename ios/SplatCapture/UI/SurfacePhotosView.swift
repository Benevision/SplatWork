import SwiftUI

/// Where an addition to a saved capture comes from.
enum CaptureAddition {
    case scan(CaptureItem), photos(CaptureItem)
}

/// Adds ultra-wide photos to a finished LiDAR capture: a preview, a shutter button and a count.
struct SurfacePhotosView: View {
    let item: CaptureItem
    let settings: CaptureSettings
    @Environment(CaptureLibrary.self) private var library
    @Environment(\.dismiss) private var dismiss
    @State private var camera = SurfacePhotoCamera()
    @State private var taken: [String] = []
    @State private var busy = false
    @State private var flash = false
    @State private var error: String?

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            CameraPreview(session: camera.session).ignoresSafeArea()
            Rectangle().strokeBorder(.white.opacity(flash ? 0.9 : 0), lineWidth: 6).ignoresSafeArea().allowsHitTesting(false)
            VStack(spacing: 12) {
                HStack {
                    Text("Ultra-wide photos").font(.caption.weight(.semibold))
                        .padding(.horizontal, 10).padding(.vertical, 6).background(.ultraThinMaterial, in: Capsule())
                    Spacer()
                    Button("Done") { dismiss() }
                        .font(.callout.weight(.semibold)).padding(.horizontal, 14).padding(.vertical, 7)
                        .background(.ultraThinMaterial, in: Capsule()).buttonStyle(.plain)
                }
                Spacer()
                Text(taken.isEmpty
                     ? "Step back until a whole side fits, hold still and press. Cover each side from 2–4 spots, at different distances. Every photo must show parts you scanned: that is how it gets placed."
                     : "Each photo should overlap the last by about half.")
                    .font(.footnote).multilineTextAlignment(.center)
                    .padding(.horizontal, 12).padding(.vertical, 8)
                    .background(.black.opacity(0.5), in: RoundedRectangle(cornerRadius: 12)).foregroundStyle(.white.opacity(0.9))
                HStack {
                    VStack(spacing: 0) {
                        Text("\(taken.count)").font(.headline.monospacedDigit()).contentTransition(.numericText())
                        Text("added").font(.caption2).foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity)
                    .accessibilityElement(children: .combine)
                    Button { camera.shoot() } label: {
                        ZStack {
                            Circle().strokeBorder(.white, lineWidth: 5).frame(width: 84, height: 84)
                            Circle().fill(.white).frame(width: 68, height: 68).opacity(busy ? 0.4 : 1)
                        }
                        .contentShape(Circle())
                    }
                    .buttonStyle(.plain).disabled(busy).accessibilityLabel("Take photo")
                    Button { camera.undo() } label: {
                        Image(systemName: "arrow.uturn.backward").font(.title3.weight(.semibold))
                            .frame(width: 54, height: 54).background(.ultraThinMaterial, in: Circle())
                    }
                    .buttonStyle(.plain).disabled(busy || taken.isEmpty).opacity(taken.isEmpty ? 0 : 1)
                    .accessibilityLabel("Remove the last photo")
                    .frame(maxWidth: .infinity)
                }
            }
            .padding(.horizontal, 16).padding(.bottom, 8)
        }
        .preferredColorScheme(.dark)
        .sensoryFeedback(.impact(weight: .light), trigger: taken.count)
        .onAppear {
            camera.onChange = { list, isBusy in
                Task { @MainActor in
                    if list.count > taken.count { flash = true; withAnimation(.easeOut(duration: 0.25)) { flash = false } }
                    taken = list; busy = isBusy
                }
            }
            camera.onError = { m in Task { @MainActor in error = m } }
            camera.start(capture: item.url, settings: settings)
        }
        .onDisappear {
            camera.stop()
            Task { await library.reload() }
        }
        .alert("SplatWork Capture", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
            Button("OK", role: .cancel) {}
        } message: { Text(error ?? "") }
    }
}
