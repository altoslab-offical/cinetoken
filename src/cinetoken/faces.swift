// ctfaces: face boxes for thumbnail picking, via Apple's Vision framework (on-device, no model download).
// Usage: ctfaces a.jpg b.jpg ...  ->  one JSON line per image: {"path": ..., "faces": [[x, y, w, h, confidence, quality], ...]}
// quality: Vision's face capture quality 0-1 (sharp, frontal, open eyes, well lit); -1 when unavailable.
// Boxes are normalized 0-1 with the origin at the TOP-left (converted from Vision's bottom-left).
import Foundation
import Vision
import ImageIO

for path in CommandLine.arguments.dropFirst() {
    var faces: [[Double]] = []
    let url = URL(fileURLWithPath: path)
    if let src = CGImageSourceCreateWithURL(url as CFURL, nil),
       let img = CGImageSourceCreateImageAtIndex(src, 0, nil) {
        let req = VNDetectFaceRectanglesRequest()
        let handler = VNImageRequestHandler(cgImage: img, options: [:])
        try? handler.perform([req])
        let found = req.results ?? []
        var quality: [Double] = Array(repeating: -1, count: found.count)
        if !found.isEmpty {
            let q = VNDetectFaceCaptureQualityRequest()
            q.inputFaceObservations = found
            try? handler.perform([q])
            for (k, r) in (q.results ?? []).enumerated() where k < quality.count {
                quality[k] = Double(r.faceCaptureQuality ?? -1)
            }
        }
        for (k, f) in found.enumerated() {
            let b = f.boundingBox
            faces.append([Double(b.minX), Double(1 - b.maxY), Double(b.width), Double(b.height), Double(f.confidence), quality[k]])
        }
    }
    let obj: [String: Any] = ["path": path, "faces": faces]
    if let data = try? JSONSerialization.data(withJSONObject: obj), let s = String(data: data, encoding: .utf8) {
        print(s)
    }
}
