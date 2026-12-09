// ctcutout: subject cut-out via Apple's Vision foreground-instance mask (macOS 14+, on-device, no model download).
// Usage: ctcutout in.jpg out.png  ->  writes an RGBA PNG (background transparent); prints "ok" or "none".
import Foundation
import Vision
import CoreImage
import ImageIO
import UniformTypeIdentifiers

let args = CommandLine.arguments
guard args.count == 3 else { print("usage: ctcutout in out.png"); exit(2) }
let url = URL(fileURLWithPath: args[1])
guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
      let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { print("none"); exit(1) }
if #available(macOS 14.0, *) {
    let req = VNGenerateForegroundInstanceMaskRequest()
    let handler = VNImageRequestHandler(cgImage: img, options: [:])
    do {
        try handler.perform([req])
        guard let obs = req.results?.first else { print("none"); exit(0) }
        let buf = try obs.generateMaskedImage(ofInstances: obs.allInstances, from: handler, croppedToInstancesExtent: false)
        let ci = CIImage(cvPixelBuffer: buf)
        let ctx = CIContext()
        guard let cg = ctx.createCGImage(ci, from: ci.extent),
              let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: args[2]) as CFURL, UTType.png.identifier as CFString, 1, nil)
        else { print("none"); exit(1) }
        CGImageDestinationAddImage(dest, cg, nil)
        CGImageDestinationFinalize(dest)
        print("ok")
    } catch {
        print("none")
    }
} else {
    print("none")
}
