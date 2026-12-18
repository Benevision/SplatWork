import SwiftUI
import UIKit

struct LibraryView: View {
    /// Closes the library and adds to a capture on the camera screen.
    var onAdd: (CaptureAddition) -> Void = { _ in }
    @Environment(CaptureLibrary.self) private var library
    @Environment(\.dismiss) private var dismiss
    @State private var renaming: CaptureItem?
    @State private var newName = ""
    @State private var deleting: CaptureItem?
    @State private var sending: CaptureItem?
    @State private var making: CaptureItem?
    @State private var cropping: CaptureItem?
    @State private var exporter = ZipExporter()
    @State private var errorMessage: String?

    var body: some View {
        NavigationStack {
            Group {
                if library.items.isEmpty && !library.isLoading {
                    ContentUnavailableView {
                        Label("No captures yet", systemImage: "camera.metering.matrix")
                    } description: {
                        Text("Close the library and press the record button to make your first capture.")
                    }
                } else {
                    list
                }
            }
            .navigationTitle("Captures")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } }
            }
            .navigationDestination(for: CaptureItem.self) { item in
                CaptureDetailView(item: item, onMakeSplat: { making = $0 }, onSend: { sending = $0 }, onShare: { share($0) },
                                  onRename: { beginRename($0) }, onDelete: { deleting = $0 }, onAdd: onAdd, onCrop: { cropping = $0 })
            }
            .task { await library.reload() }
            .refreshable { await library.reload() }
            .alert("Rename capture", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
                TextField("Name", text: $newName)
                Button("Cancel", role: .cancel) {}
                Button("Rename") {
                    if let r = renaming {
                        do { try library.rename(r, to: newName) } catch { errorMessage = error.localizedDescription }
                    }
                }
            }
            .confirmationDialog(deleting.map { "Delete “\($0.name)”? This can't be undone." } ?? "",
                                isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
                                titleVisibility: .visible) {
                Button("Delete", role: .destructive) {
                    if let d = deleting {
                        do { try library.delete(d) } catch { errorMessage = error.localizedDescription }
                    }
                }
            }
            .sheet(item: $sending) { SendToMacView(item: $0) }
            .fullScreenCover(item: $making) { MakeSplatView(item: $0) }
            .fullScreenCover(item: $cropping) { CropCaptureView(item: $0) }
            .sheet(item: Binding(get: { exporter.readyURL.map(ShareFile.init) },
                                 set: { if $0 == nil { exporter.finishedSharing() } })) { file in
                ActivityView(items: [file.url])
                    .ignoresSafeArea()
            }
            .overlay {
                if exporter.isZipping {
                    VStack(spacing: 12) {
                        ProgressView(value: exporter.progress) { Text("Preparing .zip…") }
                            .frame(width: 220)
                        Button("Cancel") { exporter.cancel() }
                    }
                    .padding(24)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
                }
            }
            .alert("Error", isPresented: Binding(get: { errorMessage != nil || exporter.error != nil },
                                                 set: { if !$0 { errorMessage = nil; exporter.error = nil } })) {
                Button("OK", role: .cancel) {}
            } message: {
                Text(errorMessage ?? exporter.error ?? "")
            }
        }
    }

    private var list: some View {
        List {
            Section {
                ForEach(library.items) { item in
                    NavigationLink(value: item) { CaptureRow(item: item) }
                        .swipeActions(edge: .trailing) {
                            Button(role: .destructive) { deleting = item } label: { Label("Delete", systemImage: "trash") }
                            Button { beginRename(item) } label: { Label("Rename", systemImage: "pencil") }.tint(.blue)
                        }
                        .swipeActions(edge: .leading) {
                            Button { sending = item } label: { Label("Send", systemImage: "desktopcomputer") }.tint(.green)
                        }
                        .contextMenu {
                            if !item.isStereo { Button { making = item } label: { Label("Make splat", systemImage: "sparkles") } }
                            Button { sending = item } label: { Label("Send to Mac", systemImage: "desktopcomputer.and.arrow.down") }
                            Button { share(item) } label: { Label("Share as .zip", systemImage: "square.and.arrow.up") }
                            Button { beginRename(item) } label: { Label("Rename", systemImage: "pencil") }
                            Button(role: .destructive) { deleting = item } label: { Label("Delete", systemImage: "trash") }
                        }
                }
            } footer: {
                Text("\(library.items.count) captures · \(library.totalBytes.formattedBytes) · Free: \(CaptureStore.freeSpace.formattedBytes). Captures are also visible in the Files app under On My iPhone › SplatWork Capture › Captures.")
            }
        }
    }

    private func beginRename(_ item: CaptureItem) {
        newName = item.name
        renaming = item
    }

    private func share(_ item: CaptureItem) {
        exporter.export(item)
    }
}

struct ShareFile: Identifiable {
    let url: URL
    var id: URL { url }
}

struct CaptureRow: View {
    let item: CaptureItem

    var body: some View {
        HStack(spacing: 12) {
            ThumbnailView(url: item.thumbnailURL)
                .frame(width: 64, height: 86)
                .clipShape(RoundedRectangle(cornerRadius: 8))
            VStack(alignment: .leading, spacing: 4) {
                Text(item.name).font(.headline).lineLimit(2)
                Text(item.createdAt.formatted(date: .abbreviated, time: .shortened))
                    .font(.subheadline).foregroundStyle(.secondary)
                HStack(spacing: 10) {
                    Label("\(item.frameCount)", systemImage: "photo.stack")
                    Label(item.bytes.formattedBytes, systemImage: "internaldrive")
                    if item.hasLiDAR { Image(systemName: "dot.radiowaves.forward").accessibilityLabel("LiDAR") }
                }
                .font(.caption).foregroundStyle(.secondary)
                .labelStyle(.titleAndIcon)
            }
        }
        .padding(.vertical, 2)
    }
}

struct ThumbnailView: View {
    let url: URL
    @State private var image: UIImage?

    var body: some View {
        ZStack {
            Rectangle().fill(.quaternary)
            if let image {
                Image(uiImage: image).resizable().scaledToFill()
            } else {
                Image(systemName: "camera.metering.matrix").foregroundStyle(.secondary)
            }
        }
        .task(id: url) {
            let u = url
            let loaded = await Task.detached(priority: .utility) { () -> UIImage? in
                guard let data = try? Data(contentsOf: u) else { return nil }
                return UIImage(data: data)?.preparingForDisplay()
            }.value
            image = loaded
        }
    }
}

struct CaptureDetailView: View {
    let item: CaptureItem
    let onMakeSplat: (CaptureItem) -> Void
    let onSend: (CaptureItem) -> Void
    let onShare: (CaptureItem) -> Void
    let onRename: (CaptureItem) -> Void
    let onDelete: (CaptureItem) -> Void
    let onAdd: (CaptureAddition) -> Void
    let onCrop: (CaptureItem) -> Void
    @Environment(CaptureLibrary.self) private var library

    /// The library item may have been renamed; always show the freshest copy.
    private var current: CaptureItem { library.items.first { $0.createdAt == item.createdAt } ?? item }

    /// The phone's own map of the place is needed to pick the scan up again.
    private var canContinueScan: Bool {
        FileManager.default.fileExists(atPath: current.url.appendingPathComponent(CaptureRecorder.worldMapName).path)
    }

    var body: some View {
        List {
            Section {
                ThumbnailView(url: current.thumbnailURL)
                    .frame(maxWidth: .infinity)
                    .frame(height: 280)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                    .listRowInsets(EdgeInsets())
            }
            Section("Details") {
                LabeledContent("Created", value: current.createdAt.formatted(date: .long, time: .shortened))
                LabeledContent("Keyframes", value: "\(current.frameCount)")
                if current.extraPhotos > 0 { LabeledContent("Ultra-wide photos", value: "\(current.extraPhotos)") }
                if current.isCropped { LabeledContent("Cropped", value: "Yes") }
                LabeledContent("Size", value: current.bytes.formattedBytes)
                if let r = current.resolution { LabeledContent("Resolution", value: r) }
                LabeledContent("Kind", value: current.isStereo ? "Stereo (wide + ultra-wide)" : "LiDAR / ARKit")
                LabeledContent("LiDAR depth", value: current.hasLiDAR ? "Yes" : "No")
                LabeledContent("Point cloud", value: current.hasPointCloud ? "Yes" : "No")
                if let d = current.device { LabeledContent("Device", value: d) }
            }
            if !current.isStereo {
                Section {
                    Button { onAdd(.scan(current)) } label: { Label("Continue LiDAR scan", systemImage: "plus.viewfinder") }
                        .disabled(!canContinueScan)
                    if SurfacePhotoCamera.isSupported {
                        Button { onAdd(.photos(current)) } label: { Label("Add ultra-wide photos", systemImage: "camera.macro") }
                    }
                } header: {
                    Text("Add to this capture")
                } footer: {
                    Text(canContinueScan
                         ? "Film it again from further back, or where the splat came out rough. Ultra-wide photos cover a whole side at once; SplatWork on your Mac or PC works out where they were taken."
                         : "This capture has no saved map of the place, so the LiDAR scan can't be picked up again. Captures made from this version on keep one. Ultra-wide photos can still be added.")
                }
            }
            Section {
                if current.hasPointCloud && !current.isStereo {
                    Button { onCrop(current) } label: { Label(current.isCropped ? "Change crop" : "Crop", systemImage: "crop") }
                }
                if current.isStereo {
                    Label("Stereo captures have no phone-tracked camera positions: send them to SplatWork on your Mac, which solves the cameras.",
                          systemImage: "info.circle").font(.footnote).foregroundStyle(.secondary)
                } else {
                    Button { onMakeSplat(current) } label: {
                        Label(SplatOutput.for(current.url).exists ? "Splat (view or make again)" : "Make splat", systemImage: "sparkles")
                    }
                }
                Button { onSend(current) } label: { Label("Send to Mac", systemImage: "desktopcomputer.and.arrow.down") }
                Button { onShare(current) } label: { Label("Share as .zip (AirDrop, Files…)", systemImage: "square.and.arrow.up") }
                Button { onRename(current) } label: { Label("Rename", systemImage: "pencil") }
                Button(role: .destructive) { onDelete(current) } label: { Label("Delete", systemImage: "trash") }
            }
        }
        .navigationTitle(current.name)
        .navigationBarTitleDisplayMode(.inline)
    }
}

/// Builds a temporary .zip for the share sheet.
@MainActor
@Observable
final class ZipExporter {
    private(set) var isZipping = false
    private(set) var progress = 0.0
    private(set) var readyURL: URL?
    var error: String?
    private var task: Task<Void, Never>?

    func export(_ item: CaptureItem) {
        guard !isZipping else { return }
        isZipping = true
        progress = 0
        let dest = CaptureStore.exportsDirectory.appendingPathComponent("\(item.url.deletingPathExtension().lastPathComponent).zip")
        task = Task { [weak self] in
            do {
                try await CaptureUploader.zip(item.url, to: dest) { p in
                    Task { @MainActor in self?.progress = p }
                }
                try Task.checkCancellation()
                self?.readyURL = dest
            } catch {
                try? FileManager.default.removeItem(at: dest)
                if !(error is CancellationError) && !Task.isCancelled {
                    self?.error = error.localizedDescription
                }
            }
            self?.isZipping = false
        }
    }

    func cancel() {
        task?.cancel()
    }

    func finishedSharing() {
        if let u = readyURL { try? FileManager.default.removeItem(at: u) }
        readyURL = nil
    }
}

struct ActivityView: UIViewControllerRepresentable {
    let items: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }

    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}
