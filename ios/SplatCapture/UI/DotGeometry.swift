import Foundation
import SceneKit
import UIKit

/// SceneKit point geometry for a `PointSnapshot`: the camera overlay, the live 3D preview and the crop view.
enum DotGeometry {
    /// `material` is set up for `style` and reused, so shader values set on it stay.
    static func make(_ s: PointSnapshot, style: OverlayStyle, pointSize: Float, material: SCNMaterial) -> SCNGeometry? {
        guard s.count > 0 else { return nil }
        let vertices = SCNGeometrySource(
            data: s.positions, semantic: .vertex, vectorCount: s.count,
            usesFloatComponents: true, componentsPerVector: 3, bytesPerComponent: 4, dataOffset: 0, dataStride: 12)
        var sources = [vertices, DotOcclusion.textureCoordinates(count: s.count)]
        switch style {
        case .color:
            sources.append(colorSource(s.colors, s.count))
            material.diffuse.contents = UIColor.white
        case .highlight:
            material.diffuse.contents = UIColor(red: 0.25, green: 0.95, blue: 0.75, alpha: 0.85)
        case .coverage:
            var colors = Data(count: s.count * 12)
            colors.withUnsafeMutableBytes { raw in
                let c = raw.bindMemory(to: Float.self)
                for (i, d) in s.directions.prefix(s.count).enumerated() {
                    let rgb = CoverageMath.color(directions: Int(d))
                    c[i * 3] = rgb.x; c[i * 3 + 1] = rgb.y; c[i * 3 + 2] = rgb.z
                }
            }
            sources.append(colorSource(colors, s.count))
            material.diffuse.contents = UIColor.white
        }
        var indices = Data(count: s.count * 4)
        indices.withUnsafeMutableBytes { raw in
            let p = raw.bindMemory(to: UInt32.self)
            for i in 0..<s.count { p[i] = UInt32(i) }
        }
        let element = SCNGeometryElement(data: indices, primitiveType: .point, primitiveCount: s.count, bytesPerIndex: 4)
        element.pointSize = CGFloat(pointSize)
        element.minimumPointScreenSpaceRadius = CGFloat(max(1, pointSize * 0.5))
        element.maximumPointScreenSpaceRadius = CGFloat(pointSize * 2)
        let g = SCNGeometry(sources: sources, elements: [element])
        g.materials = [material]
        return g
    }

    static func material() -> SCNMaterial {
        let m = SCNMaterial()
        m.lightingModel = .constant
        m.isDoubleSided = true
        m.writesToDepthBuffer = true
        return m
    }

    private static func colorSource(_ data: Data, _ n: Int) -> SCNGeometrySource {
        SCNGeometrySource(data: data, semantic: .color, vectorCount: n, usesFloatComponents: true,
                          componentsPerVector: 3, bytesPerComponent: 4, dataOffset: 0, dataStride: 12)
    }
}
