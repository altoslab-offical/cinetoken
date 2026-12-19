// ctvision: faces + on-screen text for benchmark sampling, via Apple's Vision framework (on-device).
// Usage: ctvision a.jpg b.jpg ...  ->  one JSON line per image:
//   {"path": ..., "faces": [[x, y, w, h], ...], "text": [[x, y, w, h, "string"], ...]}
// Boxes are normalized 0-1 with the origin at the TOP-left. Text uses the fast recognizer (captions, titles).
import Foundation
import Vision
import ImageIO

for path in CommandLine.arguments.dropFirst() {
    var faces: [[Any]] = []
    var text: [[Any]] = []
    let url = URL(fileURLWithPath: path)
    if let src = CGImageSourceCreateWithURL(url as CFURL, nil),
       let img = CGImageSourceCreateImageAtIndex(src, 0, nil) {
        let fr = VNDetectFaceRectanglesRequest()
        let tr = VNRecognizeTextRequest()
        tr.recognitionLevel = .fast
        tr.usesLanguageCorrection = false
        let handler = VNImageRequestHandler(cgImage: img, options: [:])
        try? handler.perform([fr, tr])
        for f in fr.results ?? [] {
            let b = f.boundingBox
            faces.append([Double(b.minX), Double(1 - b.maxY), Double(b.width), Double(b.height)])
        }
        var found = tr.results ?? []
        if found.isEmpty {  // the fast reader is Latin-only: Chinese/Japanese captions need the accurate one
            let cjk = VNRecognizeTextRequest()
            cjk.recognitionLevel = .accurate
            cjk.recognitionLanguages = ["zh-Hant", "zh-Hans", "ja-JP"]
            cjk.usesLanguageCorrection = false
            try? VNImageRequestHandler(cgImage: img, options: [:]).perform([cjk])
            found = cjk.results ?? []
        }
        for t in found {
            guard let c = t.topCandidates(1).first, c.confidence >= 0.3 else { continue }
            let b = t.boundingBox
            text.append([Double(b.minX), Double(1 - b.maxY), Double(b.width), Double(b.height), c.string])
        }
    }
    let obj: [String: Any] = ["path": path, "faces": faces, "text": text]
    if let data = try? JSONSerialization.data(withJSONObject: obj), let s = String(data: data, encoding: .utf8) {
        print(s)
    }
}
