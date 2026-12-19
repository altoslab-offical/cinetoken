// sounds <audio file>: what is heard, every 2 s, from Apple's on-device sound classifier (macOS 12+, no download).
// One line per window: start,label=confidence;label=confidence
import AVFoundation
import Foundation
import SoundAnalysis

let keep: Set<String> = [
    "laughter", "giggling", "belly_laugh", "chuckle_chortle", "screaming", "shout", "yell", "battle_cry", "whoop", "children_shouting",
    "cheering", "applause", "crowd", "booing", "gasp", "crying_sobbing", "glass_breaking", "slap_smack", "car_horn",
    "engine_accelerating_revving", "speech", "music", "singing",
]

final class Printer: NSObject, SNResultsObserving {
    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let r = result as? SNClassificationResult else { return }
        let s = r.classifications.filter { keep.contains($0.identifier) && $0.confidence > 0.02 }
            .map { "\($0.identifier)=\(String(format: "%.2f", $0.confidence))" }.joined(separator: ";")
        print("\(String(format: "%.2f", r.timeRange.start.seconds)),\(s)")
    }
    func request(_ request: SNRequest, didFailWithError error: Error) {
        FileHandle.standardError.write("\(error)\n".data(using: .utf8)!)
        exit(1)
    }
}

let analyzer = try SNAudioFileAnalyzer(url: URL(fileURLWithPath: CommandLine.arguments[1]))
let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
request.windowDuration = CMTimeMakeWithSeconds(2, preferredTimescale: 48000)
request.overlapFactor = 0
let printer = Printer()
try analyzer.add(request, withObserver: printer)
analyzer.analyze()
