import Foundation
import Metal
import SceneKit
import simd

/// Hides dots that are behind a surface the camera sees now (the far side of a car, the next room), by comparing
/// each dot's distance with the live LiDAR depth map at the pixel it falls on. Runs in the vertex stage of the dot
/// material, so it costs the same however many dots there are.
///
/// The depth map and the camera come from the same frame, so the test doesn't depend on which pose the view renders.
/// Dots off the depth map, or where it has no reading, stay visible.
final class DotOcclusion: @unchecked Sendable {
    /// A dot counts as hidden when it is further than the surface by this much: LiDAR noise and drift of the dots.
    static let marginMetres: Float = 0.10
    static let marginShare: Float = 0.04

    /// SceneKit geometry modifier (Metal). Its arguments take no comments: SceneKit's parser then drops the dots.
    /// - `occWorldToCamera`: the ARKit camera (x right, y up, looks down −Z)
    /// - `occIntrinsics`: fx fy cx cy, as a share of the image's width and height
    /// - `occMargin`: metres, share of the distance, 1 = on
    /// - `occBehind`: a world position behind the camera, where hidden dots go
    static let modifier = """
    #pragma arguments
    texture2d<float> occDepth;
    float4x4 occWorldToCamera;
    float4 occIntrinsics;
    float4 occMargin;
    float4 occBehind;
    #pragma body
    if (occMargin.z > 0.5) {
        float4 world = scn_node.modelTransform * float4(_geometry.position.xyz, 1.0);
        float3 c = (occWorldToCamera * float4(world.xyz, 1.0)).xyz;
        float z = -c.z;
        if (z > 0.05) {
            float2 uv = float2(occIntrinsics.x * c.x / z + occIntrinsics.z, -occIntrinsics.y * c.y / z + occIntrinsics.w);
            if (all(uv > 0.0) && all(uv < 1.0)) {
                int2 size = int2(occDepth.get_width(), occDepth.get_height());
                int2 px = clamp(int2(uv * float2(size)), int2(1), size - 2);
                // the furthest of the pixel and its neighbours: dots on the edge of something near stay steady
                float surface = 0.0;
                bool known = true;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        float d = occDepth.read(uint2(px + int2(dx, dy))).r;
                        known = known && d > 0.0;
                        surface = max(surface, d);
                    }
                }
                if (known && z > surface + occMargin.x + occMargin.y * surface) {
                    _geometry.position = scn_node.inverseModelTransform * float4(occBehind.xyz, 1.0);
                }
            }
        }
    }
    """

    let material: SCNMaterial
    private let device: (any MTLDevice)?
    private var textures: [any MTLTexture] = []
    private var next = 0
    private let lock = NSLock()
    private var isEnabled = true
    private var attached = false

    init(material: SCNMaterial, device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) {
        self.material = material
        self.device = device
    }

    var enabled: Bool {
        get { lock.withLock { isEnabled } }
        set { lock.withLock { isEnabled = newValue } }
    }

    /// Call once per rendered frame, on SceneKit's render thread. `depth`: metres, row by row (0 or NaN = unknown),
    /// or nil when the frame has none. `intrinsics`: fx, fy, cx, cy for an image of `imageSize` aligned with the map.
    func update(depth: UnsafeRawPointer?, width: Int, height: Int, bytesPerRow: Int,
                cameraToWorld: simd_float4x4, intrinsics k: SIMD4<Float>, imageSize: SIMD2<Float>) {
        guard enabled, let depth, width > 2, height > 2, let texture = nextTexture(width, height) else {
            if attached { material.setValue(NSValue(scnVector4: SCNVector4(0, 0, 0, 0)), forKey: "occMargin") }
            return
        }
        texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: depth, bytesPerRow: bytesPerRow)
        let property = SCNMaterialProperty(contents: texture)
        material.setValue(property, forKey: "occDepth")
        material.setValue(NSValue(scnMatrix4: SCNMatrix4(cameraToWorld.inverse)), forKey: "occWorldToCamera")
        material.setValue(Self.vector(k / SIMD4(imageSize.x, imageSize.y, imageSize.x, imageSize.y)), forKey: "occIntrinsics")
        material.setValue(Self.vector(SIMD4(Self.marginMetres, Self.marginShare, 1, 0)), forKey: "occMargin")
        let behind = cameraToWorld * SIMD4<Float>(0, 0, 1000, 1)
        material.setValue(Self.vector(behind), forKey: "occBehind")
        if !attached {      // with every argument set, so the first compiled frame has them
            attached = true
            material.shaderModifiers = [.geometry: Self.modifier]
        }
    }

    /// The dots' geometry needs a texture-coordinate source, though nothing reads it: without one SceneKit draws no
    /// points at all as soon as their material has a texture argument.
    static func textureCoordinates(count: Int) -> SCNGeometrySource {
        SCNGeometrySource(data: Data(count: count * 8), semantic: .texcoord, vectorCount: count, usesFloatComponents: true,
                          componentsPerVector: 2, bytesPerComponent: 4, dataOffset: 0, dataStride: 8)
    }

    private static func vector(_ v: SIMD4<Float>) -> NSValue { NSValue(scnVector4: SCNVector4(v)) }

    /// Three textures in turn: the GPU may still read the last ones.
    private func nextTexture(_ w: Int, _ h: Int) -> (any MTLTexture)? {
        if textures.first.map({ $0.width != w || $0.height != h }) ?? true {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: w, height: h, mipmapped: false)
            d.usage = .shaderRead
            d.storageMode = .shared
            textures = (0..<3).compactMap { _ in device?.makeTexture(descriptor: d) }
            next = 0
        }
        guard textures.count == 3 else { return nil }
        defer { next = (next + 1) % 3 }
        return textures[next]
    }
}
