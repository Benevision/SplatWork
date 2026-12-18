import ARKit
import SceneKit
import SwiftUI

/// Camera feed (ARSCNView) with the fused LiDAR point cloud drawn as dots.
struct ARCaptureView: UIViewRepresentable {
    let model: CaptureViewModel
    let settings: CaptureSettings

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = model.engine.session
        view.automaticallyUpdatesLighting = false
        view.rendersCameraGrain = false
        view.rendersMotionBlur = false
        view.antialiasingMode = .none
        view.preferredFramesPerSecond = 60
        view.scene = SCNScene()
        let renderer = PointCloudRenderer(root: view.scene.rootNode)
        renderer.apply(settings: settings)
        let driver = DotOcclusionDriver(occlusion: renderer.occlusion, session: model.engine.session)
        view.delegate = driver
        context.coordinator.renderer = renderer
        context.coordinator.driver = driver
        model.renderer = renderer
        return view
    }

    func updateUIView(_ view: ARSCNView, context: Context) {
        context.coordinator.renderer?.apply(settings: settings)
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    final class Coordinator {
        var renderer: PointCloudRenderer?
        var driver: DotOcclusionDriver?      // the view holds its delegate weakly
    }
}

/// Feeds each camera frame's LiDAR depth to the dots' occlusion test, on SceneKit's render thread.
final class DotOcclusionDriver: NSObject, ARSCNViewDelegate, @unchecked Sendable {
    private let occlusion: DotOcclusion
    private let session: ARSession
    private var lastFrame: TimeInterval = -1

    init(occlusion: DotOcclusion, session: ARSession) {
        self.occlusion = occlusion
        self.session = session
    }

    func renderer(_ renderer: any SCNSceneRenderer, updateAtTime time: TimeInterval) {
        guard let frame = session.currentFrame, frame.timestamp != lastFrame else { return }
        lastFrame = frame.timestamp
        let camera = frame.camera
        let res = camera.imageResolution
        guard let map = (frame.smoothedSceneDepth ?? frame.sceneDepth)?.depthMap,
              CVPixelBufferGetPixelFormatType(map) == kCVPixelFormatType_DepthFloat32 else {
            occlusion.update(depth: nil, width: 0, height: 0, bytesPerRow: 0, cameraToWorld: camera.transform,
                             intrinsics: .one, imageSize: .one)
            return
        }
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        occlusion.update(depth: CVPixelBufferGetBaseAddress(map), width: CVPixelBufferGetWidth(map),
                         height: CVPixelBufferGetHeight(map), bytesPerRow: CVPixelBufferGetBytesPerRow(map),
                         cameraToWorld: camera.transform,
                         intrinsics: CaptureEngine.intrinsics(camera, width: res.width, height: res.height),
                         imageSize: SIMD2(Float(res.width), Float(res.height)))
    }
}

/// Owns the SceneKit node that displays the accumulated point cloud.
@MainActor
final class PointCloudRenderer {
    private let node = SCNNode()
    private let material = DotGeometry.material()
    let occlusion: DotOcclusion
    private var lastSnapshot: PointSnapshot?
    private var style: OverlayStyle = .coverage
    private var pointSize: Float = 3

    init(root: SCNNode) {
        occlusion = DotOcclusion(material: material)
        node.renderingOrder = 10
        root.addChildNode(node)
    }

    func apply(settings: CaptureSettings) {
        let changed = settings.overlayStyle != style || settings.overlayPointSize != pointSize
        style = settings.overlayStyle
        pointSize = settings.overlayPointSize
        node.isHidden = !settings.showOverlay
        occlusion.enabled = settings.hideOccludedDots
        if changed, let s = lastSnapshot { update(s) }
    }

    func clear() {
        lastSnapshot = nil
        node.geometry = nil
    }

    func update(_ snapshot: PointSnapshot) {
        lastSnapshot = snapshot
        node.geometry = DotGeometry.make(snapshot, style: style, pointSize: pointSize, material: material)
    }
}
