import XCTest
import simd
@testable import SplatStudio

final class BlockAndMathTests: XCTestCase {

    // MARK: - BlockPartitioner & BlockMerger

    private func makeSyntheticDatasetAndPoints() -> (PreparedDataset, PointCloud) {
        var cameras: [DatasetCamera] = []
        // 16 cameras looking down (-Y up -> +Y down in OpenCV) over a 10x10 XZ grid.
        var id = 0
        for ix in 0..<4 {
            for iz in 0..<4 {
                let x = Float(ix) * 3.0 - 4.5
                let z = Float(iz) * 3.0 - 4.5
                // cameraToWorld (row-major): camera at (x, -5, z), looking toward +Y (world ground at y = 0)
                let c2w: [[Float]] = [
                    [1,  0, 0, x],
                    [0,  0, 1, -5.0],
                    [0, -1, 0, z],
                    [0,  0, 0, 1],
                ]
                let cam = DatasetCamera(
                    id: id,
                    image: "images/\(id).jpg",
                    width: 800,
                    height: 600,
                    fx: 600, fy: 600, cx: 400, cy: 300,
                    cameraToWorld: c2w,
                    holdout: false
                )
                cameras.append(cam)
                id += 1
            }
        }
        var pts: [SIMD3<Float>] = []
        var cols: [SIMD3<UInt8>] = []
        for ix in -10...10 {
            for iz in -10...10 {
                pts.append(SIMD3(Float(ix) * 0.5, 0, Float(iz) * 0.5))
                cols.append(SIMD3(128, 128, 128))
            }
        }
        let manifest = DatasetManifest(
            version: 1,
            sceneCenter: [0, 0, 0],
            sceneExtent: 8,
            upVector: [0, -1, 0],
            points: nil,
            cameras: cameras
        )
        let ds = PreparedDataset(root: URL(fileURLWithPath: "/tmp/synthetic"), manifest: manifest)
        let pc = PointCloud(points: pts, colors: cols)
        return (ds, pc)
    }

    func testBlockPartitionCompletenessDisjointnessAndCameras() {
        let (ds, pc) = makeSyntheticDatasetAndPoints()
        for k in [1, 2, 4] {
            let blocks = BlockPartitioner(blockCount: k, margin: 0.15).partition(dataset: ds, points: pc)
            XCTAssertEqual(blocks.count, k, "Expected \(k) blocks")

            // Every point in R^3 (interior, near splits, and far exterior) must be owned by EXACTLY one block.
            let probeCoords: [Float] = [-100, -5, -2.5, -0.001, 0.0, 0.001, 2.5, 5, 100]
            for x in probeCoords {
                for y in [-50 as Float, 0, 50] {
                    for z in probeCoords {
                        let p = SIMD3(x, y, z)
                        let owners = blocks.filter { $0.owns(p) }
                        XCTAssertEqual(owners.count, 1, "Point \(p) owned by \(owners.count) blocks for k=\(k)")
                    }
                }
            }

            // Every camera must be assigned to at least one block.
            let assigned = Set(blocks.flatMap(\.cameraIds))
            XCTAssertEqual(assigned.count, ds.manifest.cameras.count, "Orphaned cameras for k=\(k)")
        }
    }

    func testBlockMergerDropsMarginOverlapAndPreservesMetadata() {
        let (ds, pc) = makeSyntheticDatasetAndPoints()
        let blocks = BlockPartitioner(blockCount: 2, margin: 0.25).partition(dataset: ds, points: pc)
        XCTAssertEqual(blocks.count, 2)

        // Put identical splats spanning both blocks + overlap margin into BOTH block clouds.
        func cloudCoveringGrid(antialiased: Bool, shDegree: Int) -> GaussianCloud {
            let xs: [Float] = [-4, -2, -0.5, 0.5, 2, 4]
            var g = GaussianCloud(count: xs.count, shDegree: shDegree)
            g.antialiased = antialiased
            for (i, x) in xs.enumerated() {
                g.positions[i*3] = x; g.positions[i*3+1] = 0; g.positions[i*3+2] = 0
                g.opacities[i] = 1.0
            }
            return g
        }
        let c0 = cloudCoveringGrid(antialiased: true, shDegree: 3)
        let c1 = cloudCoveringGrid(antialiased: false, shDegree: 2)
        let merged = BlockMerger.merge([(blocks[0], c0), (blocks[1], c1)])

        // Each of the 6 unique positions should appear exactly once (no double-counting in overlap).
        XCTAssertEqual(merged.count, 6)
        XCTAssertTrue(merged.antialiased)
        XCTAssertEqual(merged.shDegree, 3)
    }

    // MARK: - CropRegion geometry

    func testCropRegionMoveFaceTurnAndRayIntersection() {
        var box = CropRegion(center: SIMD3(1, 2, 3), size: SIMD3(2, 4, 6))
        XCTAssertTrue(box.contains(SIMD3(1.9, 3.9, 5.9)))
        XCTAssertFalse(box.contains(SIMD3(2.1, 2, 3)))

        // Pulling +X face out by 2 must leave -X face fixed at x = 0.
        let negBefore = box.faceCentre(0, positive: false)
        box.moveFace(0, positive: true, by: 2)
        let negAfter = box.faceCentre(0, positive: false)
        XCTAssertEqual(negBefore.x, negAfter.x, accuracy: 1e-5)
        XCTAssertEqual(box.size.x, 4, accuracy: 1e-5)
        XCTAssertEqual(box.center.x, 2, accuracy: 1e-5)

        // Turning 90 deg about Z maps local +X to world +Y.
        var turned = CropRegion(center: .zero, size: SIMD3(4, 2, 2))
        turned.turn(2, by: .pi / 2)
        XCTAssertTrue(turned.isTurned)
        XCTAssertTrue(turned.contains(SIMD3(0, 1.8, 0)))   // long axis now along Y
        XCTAssertFalse(turned.contains(SIMD3(1.8, 0, 0)))  // short axis now along X

        // Ray intersection: hit and miss.
        XCTAssertTrue(turned.meets(origin: SIMD3(0, 0, -5), direction: SIMD3(0, 0, 1)))
        XCTAssertFalse(turned.meets(origin: SIMD3(0, 0, -5), direction: SIMD3(0, 0, -1)))
        XCTAssertFalse(turned.meets(origin: SIMD3(10, 0, -5), direction: SIMD3(0, 0, 1)))

        // Fitting trims extreme outliers.
        var pts = (0..<100).map { i in SIMD3(Float(i) * 0.01, 0, 0) }
        pts.append(SIMD3(1000, 1000, 1000))
        let fitted = CropRegion.fitting(pts, trim: 0.02, padding: 0.0)
        XCTAssertNotNil(fitted)
        XCTAssertLessThan(fitted!.size.x, 2.0)
    }

    // MARK: - GaussianCloud invariants

    func testGaussianCloudFilterTransformAndSigmoid() {
        var g = GaussianCloud(count: 4, shDegree: 2)
        g.antialiased = true
        for i in 0..<4 {
            g.positions[i*3] = Float(i); g.positions[i*3+1] = 0; g.positions[i*3+2] = 0
            g.scales[i*3] = 0; g.scales[i*3+1] = 0; g.scales[i*3+2] = 0
            g.opacities[i] = GaussianCloud.invSigmoid(Float(i + 1) * 0.2)
            g.sh[i * GaussianCloud.shStride] = Float(i) * 0.1
        }
        for i in 0..<4 {
            XCTAssertEqual(g.opacity(i), Float(i + 1) * 0.2, accuracy: 1e-5)
        }

        let f = g.filtered([false, true, false, true])
        XCTAssertEqual(f.count, 2)
        XCTAssertTrue(f.antialiased)
        XCTAssertEqual(f.shDegree, 2)
        XCTAssertEqual(f.position(0).x, 1, accuracy: 1e-6)
        XCTAssertEqual(f.position(1).x, 3, accuracy: 1e-6)
        XCTAssertEqual(f.sh[GaussianCloud.shStride], 0.3, accuracy: 1e-6)

        var t = f
        t.apply(rotation: simd_quatf(angle: .pi / 2, axis: SIMD3(0, 0, 1)), translation: SIMD3(10, 0, 0), scale: 2.0)
        XCTAssertEqual(t.position(0).x, 10, accuracy: 1e-5)
        XCTAssertEqual(t.position(0).y, 2, accuracy: 1e-5)
        XCTAssertEqual(t.scales[0], log(Float(2.0)), accuracy: 1e-5)
    }

    // MARK: - 3DGS-MCMC relocation math

    func testMCMCRelocationInvariants() {
        // ratio = 1 must be exact identity
        let r1 = MetalTrainer.relocation(opacity: 0.6, ratio: 1)
        XCTAssertEqual(r1.newOpacity, 0.6, accuracy: 1e-5)
        XCTAssertEqual(r1.scaleCoeff, 1.0, accuracy: 1e-5)

        // Higher ratio monotonically reduces per-copy opacity and scale, matching 1 - (1 - o)^(1/r).
        var prevO: Float = 1.0
        var prevS: Float = 2.0
        for ratio in [2, 3, 5, 10] {
            let r = MetalTrainer.relocation(opacity: 0.8, ratio: ratio)
            let wantO = 1.0 - pow(Float(1.0 - 0.8), 1.0 / Float(ratio))
            XCTAssertEqual(r.newOpacity, wantO, accuracy: 1e-5)
            XCTAssertGreaterThan(r.scaleCoeff, 0)
            XCTAssertLessThan(r.newOpacity, prevO)
            XCTAssertLessThan(r.scaleCoeff, prevS)
            prevO = r.newOpacity
            prevS = r.scaleCoeff
        }
    }
}
