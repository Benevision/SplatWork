import SceneKit
import SwiftUI
import simd

/// The scene behind the live 3D preview: the model so far in coverage colours, the phone with its view direction, the
/// path filmed, and pulsing rings on the areas that need more coverage. The view follows the phone round the model;
/// dragging turns it further.
@MainActor
final class LivePreviewScene {
    let scene = SCNScene()
    let cameraNode = SCNNode()
    private static let fieldOfView: Float = 40 * .pi / 180
    private let dots = SCNNode()
    private let path = SCNNode()
    private let phone = SCNNode()
    private var rings: [SCNNode] = []
    private let material = DotGeometry.material()
    private let pathMaterial = DotGeometry.material()
    private var extent = PreviewMath.Extent()
    private var azimuth: Float?
    private var hasModel = false
    /// The user's extra turn, by dragging.
    var turn = SIMD2<Float>.zero

    init() {
        let c = SCNCamera()
        c.fieldOfView = CGFloat(Self.fieldOfView * 180 / .pi)
        c.zNear = 0.05; c.zFar = 300
        cameraNode.camera = c
        for n in [cameraNode, dots, path, phone] { scene.rootNode.addChildNode(n) }
        phone.geometry = Self.phoneGeometry()
        phone.isHidden = true
        for _ in 0..<3 {
            let ring = SCNNode(geometry: SCNTorus(ringRadius: 0.5, pipeRadius: 0.05))
            let m = SCNMaterial()
            m.lightingModel = .constant; m.diffuse.contents = UIColor.systemRed; m.readsFromDepthBuffer = false
            ring.geometry?.materials = [m]
            ring.renderingOrder = 20
            ring.isHidden = true
            let holder = SCNNode()
            holder.constraints = [SCNBillboardConstraint()]
            ring.eulerAngles.x = .pi / 2        // a torus lies flat: stand it up to face the viewer
            holder.addChildNode(ring)
            ring.runAction(.repeatForever(.sequence([.scale(to: 1.25, duration: 0.6), .scale(to: 0.8, duration: 0.6)])))
            scene.rootNode.addChildNode(holder)
            rings.append(ring)
        }
    }

    func clear() {
        dots.geometry = nil; path.geometry = nil; phone.isHidden = true; hasModel = false; azimuth = nil; turn = .zero
        rings.forEach { $0.isHidden = true }
    }

    func update(_ s: PointSnapshot, keyframes: [SIMD3<Float>], weak: [CoverageMath.WeakSpot], phoneAt p: SIMD3<Float>) {
        guard s.count > 0 else { return }
        extent = PreviewMath.extent(positions: s.positions, count: s.count, phone: p)
        let thin = PreviewMath.thin(s, maxPoints: 40_000, cut: PreviewMath.cutHeight(extent, phone: p))
        dots.geometry = DotGeometry.make(thin, style: .coverage, pointSize: 2, material: material)
        let pos = keyframes.reduce(into: Data(capacity: keyframes.count * 12)) { d, k in
            for v in [k.x, k.y, k.z] { withUnsafeBytes(of: v) { d.append(contentsOf: $0) } }
        }
        path.geometry = DotGeometry.make(PointSnapshot(positions: pos, colors: Data(), directions: Data(), count: keyframes.count),
                                         style: .highlight, pointSize: 2, material: pathMaterial)
        pathMaterial.diffuse.contents = UIColor.cyan
        hasModel = true
        let size = extent.radius * 0.16
        for (i, ring) in rings.enumerated() {
            ring.isHidden = i >= weak.count
            guard i < weak.count, let holder = ring.parent else { continue }
            holder.simdPosition = weak[i].position
            holder.simdScale = SIMD3(repeating: size)
        }
    }

    /// Moves the phone marker and lets the view follow it. Called about ten times a second.
    func follow(_ transform: simd_float4x4) {
        let p = SIMD3(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z)
        let f = -SIMD3(transform.columns.2.x, transform.columns.2.y, transform.columns.2.z)
        if !hasModel { extent = PreviewMath.Extent(centre: p + f, radius: 1) }
        let want = PreviewMath.azimuth(extent, phone: p, forward: f)
        let a = azimuth.map { PreviewMath.turn($0, towards: want, share: 0.15) } ?? want
        let first = azimuth == nil
        azimuth = a
        let elevation = max(0.05, min(1.5, (extent.surroundsPhone ? 0.95 : 0.5) + turn.y))
        let eye = PreviewMath.eye(extent, phone: p, azimuth: a + turn.x, elevation: elevation, fieldOfView: Self.fieldOfView)
        SCNTransaction.begin()
        SCNTransaction.animationDuration = first ? 0 : 0.12
        phone.isHidden = false
        phone.simdTransform = transform
        phone.simdScale = SIMD3(repeating: max(0.6, extent.radius * 0.35))
        cameraNode.simdPosition = eye
        cameraNode.simdLook(at: extent.centre, up: SIMD3(0, 1, 0), localFront: SIMD3(0, 0, -1))
        SCNTransaction.commit()
    }

    /// The phone as the camera sees: a pyramid opening along its view direction (−Z), in the sensor's landscape shape.
    private static func phoneGeometry() -> SCNGeometry {
        let w: Float = 0.32, h: Float = 0.24, d: Float = 0.45
        let v = [SCNVector3(0, 0, 0), SCNVector3(-w, -h, -d), SCNVector3(w, -h, -d), SCNVector3(w, h, -d), SCNVector3(-w, h, -d)]
        let sides: [UInt16] = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1]
        let edges: [UInt16] = [0, 1, 0, 2, 0, 3, 0, 4, 1, 2, 2, 3, 3, 4, 4, 1]
        let g = SCNGeometry(sources: [SCNGeometrySource(vertices: v)],
                            elements: [SCNGeometryElement(indices: sides, primitiveType: .triangles),
                                       SCNGeometryElement(indices: edges, primitiveType: .line)])
        let fill = SCNMaterial(), line = SCNMaterial()
        for m in [fill, line] { m.lightingModel = .constant; m.isDoubleSided = true; m.readsFromDepthBuffer = false; m.writesToDepthBuffer = false }
        fill.diffuse.contents = UIColor.systemBlue; fill.transparency = 0.35
        line.diffuse.contents = UIColor.white
        g.materials = [fill, line]
        return g
    }
}

/// The preview panel's SceneKit view; dragging turns the model.
struct LivePreviewView: UIViewRepresentable {
    let preview: LivePreviewScene

    func makeUIView(context: Context) -> SCNView {
        let v = SCNView()
        v.scene = preview.scene
        v.pointOfView = preview.cameraNode
        v.backgroundColor = .clear
        v.isOpaque = false
        v.antialiasingMode = .none
        v.preferredFramesPerSecond = 20      // leave the GPU to the camera view
        v.rendersContinuously = true
        v.addGestureRecognizer(UIPanGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.pan(_:))))
        return v
    }

    func updateUIView(_ v: SCNView, context: Context) {}
    func makeCoordinator() -> Coordinator { Coordinator(preview) }

    @MainActor
    final class Coordinator: NSObject {
        let preview: LivePreviewScene
        init(_ p: LivePreviewScene) { preview = p }
        @objc func pan(_ g: UIPanGestureRecognizer) {
            let t = g.translation(in: g.view)
            preview.turn += SIMD2(-Float(t.x) * 0.01, Float(t.y) * 0.008)
            preview.turn.y = max(-1, min(1, preview.turn.y))
            g.setTranslation(.zero, in: g.view)
        }
    }
}

/// The panel at the top of the capture screen: 3D model, what needs filming next, and the share well covered.
struct LivePreviewPanel: View {
    let model: CaptureViewModel
    @Binding var large: Bool

    var body: some View {
        LivePreviewView(preview: model.preview)
            .frame(height: large ? 380 : 180)
            .background(.black.opacity(large ? 0.75 : 0.5))
            .clipShape(RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(.white.opacity(0.15)))
            .overlay(alignment: .topTrailing) {
                Button { large.toggle() } label: {
                    Image(systemName: large ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right")
                        .font(.footnote.weight(.bold)).padding(8).background(.ultraThinMaterial, in: Circle())
                        .padding(6).contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(large ? "Shrink the 3D preview" : "Enlarge the 3D preview")
            }
            .overlay(alignment: .bottomLeading) {
                if let need = model.coverageNeed {
                    Label(need, systemImage: "scope")
                        .font(.caption2.weight(.semibold)).foregroundStyle(.white)
                        .padding(.horizontal, 8).padding(.vertical, 5)
                        .background(Color.red.opacity(0.75), in: Capsule())
                        .padding(6)
                }
            }
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Live 3D preview of the scan")
    }
}
