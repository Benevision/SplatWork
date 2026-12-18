import Foundation

/// Changes to a saved capture's `manifest.json`. Edited as a dictionary, so keys this version doesn't know stay.
enum CaptureEdits {
    enum EditError: LocalizedError {
        case unreadable
        var errorDescription: String? { "The capture's manifest couldn't be read, so nothing was changed." }
    }

    static func update(_ capture: URL, _ change: (inout [String: Any]) throws -> Void) throws {
        let url = capture.appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: url),
              var json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw EditError.unreadable }
        try change(&json)
        try JSONSerialization.data(withJSONObject: json, options: [.withoutEscapingSlashes]).write(to: url, options: .atomic)
    }

    private static func object<T: Encodable>(_ v: T) throws -> Any {
        try JSONSerialization.jsonObject(with: ManifestCoding.encoder().encode(v))
    }

    /// Crops the capture to a box, or (nil) uses all of it again. Photos, depth and points stay as they are.
    static func setCrop(_ crop: CropRegion?, of capture: URL) throws {
        try update(capture) { $0["crop"] = try crop.map(object) }
    }

    static func crop(of capture: URL) -> CropRegion? {
        struct Stub: Decodable { var crop: CropRegion? }
        return (try? Data(contentsOf: capture.appendingPathComponent("manifest.json")))
            .flatMap { try? JSONDecoder().decode(Stub.self, from: $0) }?.crop
    }

    /// Saves a photo under `extra/` and lists it.
    static func add(photo data: Data, to capture: URL, describe: (String) -> ExtraPhoto) throws -> String {
        let dir = capture.appendingPathComponent("extra", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let used = ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []).compactMap { Int($0.prefix(6)) }
        let rel = String(format: "extra/%06d.jpg", (used.max() ?? -1) + 1)
        let file = capture.appendingPathComponent(rel)
        try data.write(to: file)
        do {
            try update(capture) { $0["extraPhotos"] = (($0["extraPhotos"] as? [Any]) ?? []) + [try object(describe(rel))] }
        } catch {
            try? FileManager.default.removeItem(at: file)
            throw error
        }
        return rel
    }

    static func remove(photo rel: String, from capture: URL) throws {
        try update(capture) { json in
            let left = ((json["extraPhotos"] as? [[String: Any]]) ?? []).filter { $0["image"] as? String != rel }
            json["extraPhotos"] = left.isEmpty ? nil : left
        }
        try? FileManager.default.removeItem(at: capture.appendingPathComponent(rel))
    }
}
