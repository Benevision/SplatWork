import XCTest
import simd
@testable import SplatStudio

final class SplatStudioTests: XCTestCase {

    // MARK: - Milestone 2: shared/training_defaults.json parity

    func testTrainingConfigMatchesSharedDefaultsSchema() throws {
        let testFile = URL(fileURLWithPath: #filePath)
        let repoRoot = testFile.deletingLastPathComponent() // SplatStudioTests
            .deletingLastPathComponent()                    // Tests
            .deletingLastPathComponent()                    // mac
            .deletingLastPathComponent()                    // repo root
        let schemaURL = repoRoot.appendingPathComponent("shared/training_defaults.json")
        let data = try Data(contentsOf: schemaURL)
        let schema = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let shared = try XCTUnwrap(schema["shared"] as? [String: Any])
        let clientOverrides = try XCTUnwrap(schema["clientOverrides"] as? [String: Any])
        let presets = try XCTUnwrap(schema["presets"] as? [String: [String: Any]])

        let cfgData = try JSONEncoder().encode(TrainingConfig())
        let cfgDict = try XCTUnwrap(JSONSerialization.jsonObject(with: cfgData) as? [String: Any])

        var expected = shared
        for (k, v) in clientOverrides { expected[k] = v }

        for (key, want) in expected {
            let got = cfgDict[key]
            XCTAssertNotNil(got, "TrainingConfig missing key '\(key)'")
            assertJSONValuesEqual(got, want, message: "TrainingConfig.\(key)")
        }

        for (name, wantPreset) in presets {
            let preset = try XCTUnwrap(TrainingConfig.Preset(rawValue: name), "Missing preset '\(name)'")
            let pData = try JSONEncoder().encode(preset.config)
            let pDict = try XCTUnwrap(JSONSerialization.jsonObject(with: pData) as? [String: Any])
            for (key, want) in wantPreset {
                assertJSONValuesEqual(pDict[key], want, message: "Preset.\(name).\(key)")
            }
        }
    }

    func testTrainingConfigTolerantDecoding() throws {
        let json = #"{"iterations": 1234, "unknownFutureKey": 999, "poseRefinement": true, "filter3D": true}"#
        let cfg = try JSONDecoder().decode(TrainingConfig.self, from: Data(json.utf8))
        XCTAssertEqual(cfg.iterations, 1234)
        XCTAssertTrue(cfg.poseRefinement)
        XCTAssertTrue(cfg.filter3D)
        XCTAssertEqual(cfg.maxImageSize, TrainingConfig().maxImageSize)
        XCTAssertEqual(cfg.strategy, .mcmc)
    }

    private func assertJSONValuesEqual(_ got: Any?, _ want: Any?, message: String, file: StaticString = #filePath, line: UInt = #line) {
        if let gb = got as? NSNumber, let wb = want as? NSNumber,
           CFGetTypeID(gb) == CFBooleanGetTypeID() || CFGetTypeID(wb) == CFBooleanGetTypeID() {
            XCTAssertEqual(CFGetTypeID(gb), CFGetTypeID(wb), "\(message): bool vs number mismatch", file: file, line: line)
            XCTAssertEqual(gb.boolValue, wb.boolValue, message, file: file, line: line)
        } else if let gn = got as? NSNumber, let wn = want as? NSNumber {
            XCTAssertEqual(gn.doubleValue, wn.doubleValue, accuracy: max(1e-6 * abs(wn.doubleValue), 1e-9), message, file: file, line: line)
        } else if let gs = got as? String, let ws = want as? String {
            XCTAssertEqual(gs, ws, message, file: file, line: line)
        } else {
            XCTFail("\(message): got \(String(describing: got)) != want \(String(describing: want))", file: file, line: line)
        }
    }

    // MARK: - Security F1: ZipReader path traversal & symlink rejection

    func testZipReaderSafeRelativePath() throws {
        XCTAssertEqual(try ZipReader.safeRelativePath("images/001.jpg"), "images/001.jpg")
        XCTAssertEqual(try ZipReader.safeRelativePath("./images/./001.jpg"), "images/001.jpg")
        for bad in ["/etc/passwd", "../escape.txt", "images/../../escape.txt", "images\\..\\escape.txt", "a\0b"] {
            XCTAssertThrowsError(try ZipReader.safeRelativePath(bad), "Expected unsafePath for '\(bad)'")
        }
    }

    func testZipReaderRejectsTraversalAndSkipsSymlinks() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("splat-ziptest-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        // 1. Archive containing a path-traversal entry must fail before writing outside the destination.
        let evilZip = tmp.appendingPathComponent("evil.zip")
        try makeStoredZip([("../escaped.txt", Data("nope".utf8), 0o100644)]).write(to: evilZip)
        let outEvil = tmp.appendingPathComponent("out-evil")
        XCTAssertThrowsError(try ZipReader.extract(evilZip, to: outEvil, maxBytes: 1_000_000))
        XCTAssertFalse(FileManager.default.fileExists(atPath: tmp.appendingPathComponent("escaped.txt").path))

        // 2. Archive containing a normal file + symlink must extract the file and skip the symlink.
        let symZip = tmp.appendingPathComponent("sym.zip")
        try makeStoredZip([
            ("ok/hello.txt", Data("world".utf8), 0o100644),
            ("ok/link", Data("/etc/passwd".utf8), 0o120777),
        ]).write(to: symZip)
        let outSym = tmp.appendingPathComponent("out-sym")
        try ZipReader.extract(symZip, to: outSym, maxBytes: 1_000_000)
        XCTAssertEqual(try String(contentsOf: outSym.appendingPathComponent("ok/hello.txt"), encoding: .utf8), "world")
        XCTAssertFalse(FileManager.default.fileExists(atPath: outSym.appendingPathComponent("ok/link").path))
    }

    /// Minimal uncompressed ZIP builder for unit tests (supports custom Unix mode for symlink testing).
    private func makeStoredZip(_ entries: [(name: String, data: Data, unixMode: UInt32)]) -> Data {
        func crc32(_ data: Data) -> UInt32 {
            var crc: UInt32 = 0xFFFF_FFFF
            for b in data {
                crc ^= UInt32(b)
                for _ in 0..<8 { crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xEDB8_8320 : (crc >> 1) }
            }
            return ~crc
        }
        func le16(_ v: UInt16) -> Data { var x = v.littleEndian; return Data(bytes: &x, count: 2) }
        func le32(_ v: UInt32) -> Data { var x = v.littleEndian; return Data(bytes: &x, count: 4) }

        var body = Data()
        var cd = Data()
        for e in entries {
            let nameData = Data(e.name.utf8)
            let crc = crc32(e.data)
            let localOff = UInt32(body.count)
            // Local file header
            body.append(le32(0x0403_4b50))
            body.append(le16(20)) // version
            body.append(le16(0))  // flags
            body.append(le16(0))  // stored
            body.append(le16(0)); body.append(le16(0)) // time/date
            body.append(le32(crc))
            body.append(le32(UInt32(e.data.count)))
            body.append(le32(UInt32(e.data.count)))
            body.append(le16(UInt16(nameData.count)))
            body.append(le16(0))
            body.append(nameData)
            body.append(e.data)
            // Central directory header
            cd.append(le32(0x0201_4b50))
            cd.append(le16((3 << 8) | 20)) // Unix creator
            cd.append(le16(20))
            cd.append(le16(0))
            cd.append(le16(0))
            cd.append(le16(0)); cd.append(le16(0))
            cd.append(le32(crc))
            cd.append(le32(UInt32(e.data.count)))
            cd.append(le32(UInt32(e.data.count)))
            cd.append(le16(UInt16(nameData.count)))
            cd.append(le16(0)); cd.append(le16(0))
            cd.append(le16(0)); cd.append(le16(0))
            cd.append(le32(e.unixMode << 16))
            cd.append(le32(localOff))
            cd.append(nameData)
        }
        let cdOff = UInt32(body.count)
        let cdSize = UInt32(cd.count)
        var out = body
        out.append(cd)
        // End of central directory
        out.append(le32(0x0605_4b50))
        out.append(le16(0)); out.append(le16(0))
        out.append(le16(UInt16(entries.count)))
        out.append(le16(UInt16(entries.count)))
        out.append(le32(cdSize))
        out.append(le32(cdOff))
        out.append(le16(0))
        return out
    }

    // MARK: - Q13 & Streaming PLY writer round-trip

    func testPLYStreamingRoundTripAndAntialiasedFlag() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("splat-plytest-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        // 20,000 splats × 248 B ≈ 4.96 MB → exercises multi-chunk flush (> 4 MB chunk size).
        let n = 20_000
        var g = GaussianCloud(count: n, shDegree: 3)
        g.antialiased = true
        for i in 0..<n {
            let fi = Float(i) * 0.001
            g.positions[i*3] = fi; g.positions[i*3+1] = -fi; g.positions[i*3+2] = 0.5
            g.scales[i*3] = -3.0; g.scales[i*3+1] = -2.5; g.scales[i*3+2] = -4.0
            g.rotations[i*4] = 1; g.rotations[i*4+1] = 0; g.rotations[i*4+2] = 0; g.rotations[i*4+3] = 0
            g.opacities[i] = 1.25
            g.sh[i * GaussianCloud.shStride + 0] = 0.25
            g.sh[i * GaussianCloud.shStride + 47] = -0.125
        }
        let urlAA = tmp.appendingPathComponent("aa.ply")
        try PLYCodec.writeGaussians(g, to: urlAA)
        let rAA = try PLYCodec.readGaussians(url: urlAA)
        XCTAssertEqual(rAA.count, n)
        XCTAssertTrue(rAA.antialiased)
        XCTAssertEqual(rAA.positions[0], 0, accuracy: 1e-6)
        XCTAssertEqual(rAA.positions[(n - 1) * 3], Float(n - 1) * 0.001, accuracy: 1e-5)
        XCTAssertEqual(rAA.sh[(n - 1) * GaussianCloud.shStride + 47], -0.125, accuracy: 1e-6)

        // Classic (non-antialiased) PLY must not set the flag.
        var gClassic = GaussianCloud(count: 16, shDegree: 0)
        gClassic.antialiased = false
        let urlClassic = tmp.appendingPathComponent("classic.ply")
        try PLYCodec.writeGaussians(gClassic, to: urlClassic)
        let rClassic = try PLYCodec.readGaussians(url: urlClassic)
        XCTAssertEqual(rClassic.count, 16)
        XCTAssertFalse(rClassic.antialiased)
    }

    // MARK: - Audit D3: PoseRefiner math & finite-difference gradient check

    func testPoseRefinerIdentityAndOrthonormality() {
        let R = PoseRefiner.rot6d((1.2, -0.3, 0.4, 0.2, 0.9, -0.5))
        // R * R^T == I
        for i in 0..<3 {
            for j in 0..<3 {
                let d = R[i][0] * R[j][0] + R[i][1] * R[j][1] + R[i][2] * R[j][2]
                XCTAssertEqual(d, i == j ? 1.0 : 0.0, accuracy: 1e-12)
            }
        }
        // det(R) == +1
        let det = R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
                - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
                + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0])
        XCTAssertEqual(det, 1.0, accuracy: 1e-12)

        // Zero delta preserves base worldToCam exactly.
        let base = simd_float4x4(columns: (
            SIMD4(0, 1, 0, 0),
            SIMD4(-1, 0, 0, 0),
            SIMD4(0, 0, 1, 0),
            SIMD4(1.5, -2.0, 3.25, 1)
        ))
        let pr = PoseRefiner(viewCount: 3, lr: 1e-4, reg: 1e-6)
        let refined = pr.refinedWorldToCam(base: base, viewIdx: 1)
        for c in 0..<4 {
            for r in 0..<4 {
                XCTAssertEqual(refined[c][r], base[c][r], accuracy: 1e-6)
            }
        }
    }

    func testPoseRefinerChainRuleAndStep() {
        let base = simd_float4x4(columns: (
            SIMD4(1, 0, 0, 0),
            SIMD4(0, 0.8, 0.6, 0),
            SIMD4(0, -0.6, 0.8, 0),
            SIMD4(0.5, -1.0, 2.0, 1)
        ))
        let delta: [Double] = [0.02, -0.01, 0.03, 0.01, -0.02, 0.015, 0.005, -0.01, 0.02]
        let weights: [Double] = (0..<15).map { Double($0 + 1) * 0.13 - 0.9 }
        // Linear objective L(o) = sum_k weights[k] * o[k] => dL/do = weights.
        let grad = PoseRefiner.poseChain(base: base, delta: delta, grad15: weights)
        let baseRM = PoseRefiner.rowMajor(base)
        let h = 1e-5
        for j in 0..<9 {
            var dp = delta; dp[j] += h
            var dm = delta; dm[j] -= h
            let lp = zip(weights, PoseRefiner.poseOutputs(base: baseRM, delta: dp)).map(*).reduce(0, +)
            let lm = zip(weights, PoseRefiner.poseOutputs(base: baseRM, delta: dm)).map(*).reduce(0, +)
            XCTAssertEqual(grad[j], (lp - lm) / (2 * h), accuracy: 1e-6)
        }

        // Stepping along gradient decreases L.
        var pr = PoseRefiner(viewCount: 2, lr: 1e-2, reg: 0)
        let l0 = zip(weights, PoseRefiner.poseOutputs(base: baseRM, delta: Array(pr.e[0..<9]))).map(*).reduce(0, +)
        pr.step(viewIdx: 0, baseWorldToCam: base, grad15: weights)
        let l1 = zip(weights, PoseRefiner.poseOutputs(base: baseRM, delta: Array(pr.e[0..<9]))).map(*).reduce(0, +)
        XCTAssertLessThan(l1, l0)
        let md = pr.maxDelta()
        XCTAssertGreaterThan(md.translation, 0)
        XCTAssertGreaterThan(md.rotationDeg, 0)
    }

    // MARK: - AutoClean parity with Linux Studio

    func testAutoCleanRulesMatchLinux() {
        let n = 1000
        var peak = [Float](repeating: 0.5, count: n)
        var views = [UInt32](repeating: 40, count: n)
        for i in 0..<100 { peak[i] = 0.01 }     // invisible
        for i in 100..<150 { views[i] = 5 }     // floaters: < 25 % of 40
        let plan = AutoClean.plan(peak: peak, views: views, opacityLogits: [Float](repeating: 3.0, count: n))
        XCTAssertEqual(plan.invisible, 100)
        XCTAssertEqual(plan.fewViews, 50)
        XCTAssertEqual(plan.typicalViews, 40)
        XCTAssertTrue(plan.remove[0..<150].allSatisfy { $0 })
        XCTAssertTrue(plan.remove[150..<n].allSatisfy { !$0 })

        let invOnly = AutoClean.plan(peak: peak, views: views, opacityLogits: [Float](repeating: 3.0, count: n), fewViewsFraction: 0)
        XCTAssertEqual(invOnly.fewViews, 0)
        XCTAssertEqual(invOnly.invisible, 100)
    }
}
