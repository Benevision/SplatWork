import SceneKit
import SwiftUI
import simd

/// Crops a capture to a box in a 3D view of its point cloud. Dragging a coloured handle moves that face; dragging
/// elsewhere turns the view; pinching zooms. The photos stay: the box is saved with the capture, and the splat is made
/// of what is inside.
struct CropCaptureView: View {
    let item: CaptureItem
    @Environment(CaptureLibrary.self) private var library
    @Environment(\.dismiss) private var dismiss
    @State private var model = CropSceneModel()
    @State private var error: String?

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                CropSceneView(model: model)
                    .overlay {
                        if model.state == .loading { ProgressView("Loading the point cloud…") }
                        if model.state == .empty {
                            ContentUnavailableView("No point cloud", systemImage: "circle.grid.3x3",
                                                   description: Text("This capture was made without one, so there is nothing to crop by."))
                        }
                    }
                    .overlay(alignment: .topLeading) { legend.padding(10) }
                controls
            }
            .navigationTitle("Crop")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) { Button("Save") { save(model.box) }.disabled(model.state != .ready) }
            }
            .alert("Error", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
                Button("OK", role: .cancel) {}
            } message: { Text(error ?? "") }
        }
        .interactiveDismissDisabled()
        .task { await model.load(item.url) }
    }

    private var legend: some View {
        HStack(spacing: 10) {
            ForEach(0..<3, id: \.self) { i in
                HStack(spacing: 4) {
                    Circle().fill(Color(CropSceneModel.colors[i])).frame(width: 9, height: 9)
                    Text(["Width", "Height", "Length"][i])
                }
            }
        }
        .font(.caption2.weight(.semibold)).padding(.horizontal, 10).padding(.vertical, 6)
        .background(.black.opacity(0.45), in: Capsule())
    }

    private var controls: some View {
        VStack(spacing: 12) {
            HStack {
                Text(String(format: "%.1f × %.1f × %.1f m", model.box.size.x, model.box.size.y, model.box.size.z))
                    .monospacedDigit()
                Spacer()
                Text("\(Int((model.keptShare * 100).rounded())) % of points kept").foregroundStyle(.secondary)
            }
            .font(.footnote)
            HStack {
                Image(systemName: "rotate.right").accessibilityHidden(true)
                Slider(value: Binding(get: { model.yawDegrees }, set: { model.yawDegrees = $0 }), in: -90...90)
                    .accessibilityLabel("Turn the box")
                Text("\(Int(model.yawDegrees.rounded()))°").font(.footnote.monospacedDigit()).frame(width: 44, alignment: .trailing)
            }
            HStack {
                Button("From above") { model.view(from: .top) }
                Button("From the side") { model.view(from: .side) }
                Spacer()
                Button("Fit all") { model.fit() }
                if item.isCropped { Button("Remove crop", role: .destructive) { save(nil) } }
            }
            .buttonStyle(.bordered).controlSize(.small)
        }
        .padding(16)
        .disabled(model.state != .ready)
    }

    private func save(_ box: CropRegion?) {
        do {
            try CaptureEdits.setCrop(box, of: item.url)
            Task { await library.reload() }
            dismiss()
        } catch { self.error = error.localizedDescription }
    }
}

@MainActor
@Observable
final class CropSceneModel {
    enum State { case loading, ready, empty }
    enum Side { case top, side }
    static let colors: [UIColor] = [.systemRed, .systemGreen, .systemBlue]

    private(set) var state: State = .loading
    private(set) var keptShare: Float = 1
    var box = CropRegion(center: .zero, size: .one) { didSet { if box != oldValue { boxChanged() } } }
    /// Turn about the vertical. The box stays upright on the phone.
    var yawDegrees: Float {
        get { let a = box.axis(0); return atan2(-a.z, a.x) * 180 / .pi }
        set {
            var b = box
            b.quaternion = simd_quatf(angle: newValue * .pi / 180, axis: SIMD3(0, 1, 0))
            box = b
        }
    }

    @ObservationIgnored let scene = SCNScene()
    @ObservationIgnored let cameraNode = SCNNode()
    @ObservationIgnored private var points: [SIMD3<Float>] = []
    @ObservationIgnored private let dots = SCNNode()
    @ObservationIgnored private let edges = SCNNode()
    @ObservationIgnored private var handles: [(CropHandle, SCNNode)] = []
    @ObservationIgnored private var target = SIMD3<Float>.zero
    @ObservationIgnored private var orbit = SIMD2<Float>(0.6, 0.7)       // azimuth, elevation
    @ObservationIgnored private var distance: Float = 5
    @ObservationIgnored private let material = DotGeometry.material()

    init() {
        let c = SCNCamera()
        c.fieldOfView = 50; c.zNear = 0.05; c.zFar = 500
        cameraNode.camera = c
        for n in [cameraNode, dots, edges] { scene.rootNode.addChildNode(n) }
        scene.background.contents = UIColor.black
        for i in 0..<3 {
            for positive in [true, false] {
                let n = SCNNode(geometry: SCNSphere(radius: 1))
                let m = SCNMaterial()
                m.lightingModel = .constant; m.diffuse.contents = Self.colors[i]; m.readsFromDepthBuffer = false
                n.geometry?.materials = [m]
                n.renderingOrder = 30
                scene.rootNode.addChildNode(n)
                handles.append((.face(axis: i, positive: positive), n))
            }
        }
        // points outside the box stay visible, dimmed
        material.shaderModifiers = [.surface: """
        #pragma arguments
        float4x4 cropToBox;
        float4 cropHalf;
        #pragma body
        float4 world = scn_frame.inverseViewTransform * float4(_surface.position, 1.0);
        float3 local = (cropToBox * world).xyz;
        if (any(abs(local) > cropHalf.xyz)) { _surface.diffuse.rgb *= 0.18; }
        """]
    }

    func load(_ capture: URL) async {
        let saved = CaptureEdits.crop(of: capture)
        let cloud = await Task.detached(priority: .userInitiated) { SavedCloud(contentsOf: capture.appendingPathComponent("points.ply")) }.value
        guard let cloud, let all = CropRegion.fitting(cloud.positions) else { state = .empty; return }
        let step = max(1, cloud.positions.count / 60_000)
        points = stride(from: 0, to: cloud.positions.count, by: step).map { cloud.positions[$0] }
        box = saved ?? all
        boxChanged()
        dots.geometry = DotGeometry.make(cloud.snapshot(maxPoints: 250_000), style: .color, pointSize: 3, material: material)
        target = all.center
        distance = simd_length(all.size) * 1.2
        placeCamera()
        state = .ready
    }

    func fit() {
        // along the box's present axes
        let R = box.boxToWorld.transpose
        guard let f = CropRegion.fitting(points.map { R * $0 }) else { return }
        box = CropRegion(center: box.boxToWorld * f.center, size: f.size, rotation: box.rotation)
    }

    func view(from side: Side) {
        orbit = side == .top ? SIMD2(yawDegrees * .pi / 180, 1.55) : SIMD2(yawDegrees * .pi / 180, 0.05)
        target = box.center
        SCNTransaction.begin(); SCNTransaction.animationDuration = 0.3
        placeCamera()
        SCNTransaction.commit()
    }

    func turn(_ d: SIMD2<Float>) {
        orbit.x -= d.x * 0.008
        orbit.y = max(-0.2, min(1.55, orbit.y + d.y * 0.008))
        placeCamera()
    }
    func zoom(_ f: Float) { distance = max(0.3, min(200, distance / max(f, 0.01))); placeCamera() }
    func pan(_ d: SIMD2<Float>, viewHeight: Float) {
        let k = distance * 2 * tan(25 * .pi / 180) / max(viewHeight, 1)
        let t = cameraNode.simdWorldTransform
        target += (-SIMD3(t.columns.0.x, t.columns.0.y, t.columns.0.z) * d.x + SIMD3(t.columns.1.x, t.columns.1.y, t.columns.1.z) * d.y) * k
        placeCamera()
    }

    private func placeCamera() {
        let (a, e) = (orbit.x, orbit.y)
        cameraNode.simdPosition = target + SIMD3(sin(a) * cos(e), sin(e), cos(a) * cos(e)) * distance
        // from straight above, "up" on the screen is away from the viewer
        let up = e > 1.5 ? SIMD3(-sin(a), 0, -cos(a)) : SIMD3<Float>(0, 1, 0)
        cameraNode.simdLook(at: target, up: up, localFront: SIMD3(0, 0, -1))
        sizeHandles()
    }

    private func sizeHandles() {
        for (h, n) in handles {
            guard case let .face(i, positive) = h else { continue }
            n.simdPosition = box.faceCentre(i, positive: positive)
            n.simdScale = SIMD3(repeating: simd_distance(n.simdPosition, cameraNode.simdPosition) * 0.016)
        }
    }

    private func boxChanged() {
        sizeHandles()
        let c = box.corners
        let v = SCNGeometrySource(vertices: c.map { SCNVector3($0) })
        let e = SCNGeometryElement(indices: CropRegion.edges.flatMap { [UInt16($0.0), UInt16($0.1)] }, primitiveType: .line)
        let g = SCNGeometry(sources: [v], elements: [e])
        let m = SCNMaterial(); m.lightingModel = .constant; m.diffuse.contents = UIColor.systemYellow; m.readsFromDepthBuffer = false
        g.materials = [m]
        edges.geometry = g
        edges.renderingOrder = 25
        var toBox = simd_float4x4(simd_quatf(box.boxToWorld.transpose))
        toBox.columns.3 = SIMD4(-(box.boxToWorld.transpose * box.center), 1)
        material.setValue(NSValue(scnMatrix4: SCNMatrix4(toBox)), forKey: "cropToBox")
        material.setValue(NSValue(scnVector4: SCNVector4(SIMD4(box.size / 2, 0))), forKey: "cropHalf")
        if !points.isEmpty { keptShare = Float(points.filter { box.contains($0) }.count) / Float(points.count) }
    }

    /// The handle under a finger, if one is within reach; of two, the nearer to the finger.
    func handle(at p: CGPoint, in view: SCNView) -> CropHandle? {
        handles.compactMap { h, n -> (CropHandle, CGFloat)? in
            let q = view.projectPoint(n.position)
            guard q.z < 1 else { return nil }
            let d = hypot(CGFloat(q.x) - p.x, CGFloat(q.y) - p.y)
            return d < 32 ? (h, d) : nil
        }.min { $0.1 < $1.1 }?.0
    }

    static func ray(_ p: CGPoint, _ view: SCNView) -> CropHandle.Ray {
        let a = SIMD3<Float>(view.unprojectPoint(SCNVector3(Float(p.x), Float(p.y), 0)))
        let b = SIMD3<Float>(view.unprojectPoint(SCNVector3(Float(p.x), Float(p.y), 1)))
        return CropHandle.Ray(origin: a, direction: b - a)
    }
}

private struct CropSceneView: UIViewRepresentable {
    let model: CropSceneModel

    func makeUIView(context: Context) -> SCNView {
        let v = SCNView()
        v.scene = model.scene
        v.pointOfView = model.cameraNode
        v.antialiasingMode = .multisampling2X
        let c = context.coordinator
        let one = UIPanGestureRecognizer(target: c, action: #selector(Coordinator.drag(_:)))
        one.maximumNumberOfTouches = 1
        let two = UIPanGestureRecognizer(target: c, action: #selector(Coordinator.pan(_:)))
        two.minimumNumberOfTouches = 2
        let pinch = UIPinchGestureRecognizer(target: c, action: #selector(Coordinator.pinch(_:)))
        for g in [one, two, pinch] as [UIGestureRecognizer] { g.delegate = c; v.addGestureRecognizer(g) }
        return v
    }
    func updateUIView(_ v: SCNView, context: Context) {}
    func makeCoordinator() -> Coordinator { Coordinator(model) }

    @MainActor
    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        let model: CropSceneModel
        private var grabbed: (handle: CropHandle, box: CropRegion, ray: CropHandle.Ray)?
        init(_ m: CropSceneModel) { model = m }

        func gestureRecognizer(_ a: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith b: UIGestureRecognizer) -> Bool {
            a is UIPinchGestureRecognizer || b is UIPinchGestureRecognizer
        }
        @objc func drag(_ g: UIPanGestureRecognizer) {
            guard let v = g.view as? SCNView, model.state == .ready else { return }
            let t = g.translation(in: v), p = g.location(in: v)
            switch g.state {
            case .began:
                // where the finger first touched, before the drag was recognised
                let start = CGPoint(x: p.x - t.x, y: p.y - t.y)
                grabbed = model.handle(at: start, in: v).map { ($0, model.box, CropSceneModel.ray(start, v)) }
                if grabbed != nil { UISelectionFeedbackGenerator().selectionChanged() }
            case .changed: break
            default: grabbed = nil; return
            }
            if let (h, box, ray) = grabbed { model.box = h.drag(box, from: ray, to: CropSceneModel.ray(p, v)) }
            else { model.turn(SIMD2(Float(t.x), Float(t.y))); g.setTranslation(.zero, in: v) }
        }
        @objc func pan(_ g: UIPanGestureRecognizer) {
            guard let v = g.view else { return }
            let t = g.translation(in: v)
            model.pan(SIMD2(Float(t.x), Float(t.y)), viewHeight: Float(v.bounds.height)); g.setTranslation(.zero, in: v)
        }
        @objc func pinch(_ g: UIPinchGestureRecognizer) { model.zoom(Float(g.scale)); g.scale = 1 }
    }
}
