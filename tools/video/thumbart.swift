// Thumbnail of a tour video from a frame of the video itself (for recordings without a rec.js R.thumb render, the
// v1 remasters): crops the frame (drops the recorder's top-left badge), scales it to W×H and draws the series
// thumbnail art exactly as rec.js thumbArt does — a dark gradient on the left, «ЭКСКУРСИЯ N» and 1–3 big words.
//
//   swift tools/video/thumbart.swift <frame.jpg|png> <out.jpg> <num> "<line 1>|<line 2>" [W H] [cropTop]
//
// cropTop: share of the frame height cut from the top (the badge, 0.125 by default); the width is cut evenly
// on both sides to keep 16:9.
import AppKit
import CoreText
import Foundation

let a = CommandLine.arguments
guard a.count >= 5 else {
  FileHandle.standardError.write("usage: thumbart.swift <frame> <out.jpg> <num> \"line|line\" [W H] [cropTop]\n".data(using: .utf8)!)
  exit(2)
}
let W = a.count > 6 ? Int(a[5])! : 1280, H = a.count > 6 ? Int(a[6])! : 720
let cropTop = a.count > 7 ? Double(a[7])! : 0.125
guard let src = NSImage(contentsOfFile: a[1]), let cg = src.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
  FileHandle.standardError.write("cannot read \(a[1])\n".data(using: .utf8)!)
  exit(1)
}
let fw = Double(cg.width), fh = Double(cg.height)
let ch = fh * (1 - cropTop), cw = ch * 16 / 9
let crop = CGRect(x: (fw - cw) / 2, y: fh * cropTop, width: cw, height: ch).integral
let part = cg.cropping(to: crop)!

let cs = CGColorSpace(name: CGColorSpace.sRGB)!
let g = CGContext(data: nil, width: W, height: H, bitsPerComponent: 8, bytesPerRow: 0, space: cs,
                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
g.interpolationQuality = .high
g.draw(part, in: CGRect(x: 0, y: 0, width: W, height: H))
// CoreGraphics has y up: flip to the canvas coordinates of rec.js (y down)
g.translateBy(x: 0, y: CGFloat(H)); g.scaleBy(x: 1, y: -1)
let w = CGFloat(W), h = CGFloat(H)

// gradient: rgba(8,10,14,0.82) → 0.35 at 60 % → 0 at 0.7 W
let c0 = CGColor(srgbRed: 8 / 255, green: 10 / 255, blue: 14 / 255, alpha: 0.82)
let c1 = CGColor(srgbRed: 8 / 255, green: 10 / 255, blue: 14 / 255, alpha: 0.35)
let c2 = CGColor(srgbRed: 8 / 255, green: 10 / 255, blue: 14 / 255, alpha: 0)
let grad = CGGradient(colorsSpace: cs, colors: [c0, c1, c2] as CFArray, locations: [0, 0.6, 1])!
g.drawLinearGradient(grad, start: .zero, end: CGPoint(x: 0.7 * w, y: 0), options: [.drawsAfterEndLocation])

func text(_ s: String, size: CGFloat, color: CGColor, x: CGFloat, baseline: CGFloat) {
  let font = CTFontCreateWithName("PTSans-Bold" as CFString, size, nil)
  let attr = NSAttributedString(string: s, attributes: [
    NSAttributedString.Key(kCTFontAttributeName as String): font,
    NSAttributedString.Key(kCTForegroundColorAttributeName as String): color,
  ])
  let line = CTLineCreateWithAttributedString(attr)
  g.saveGState()
  g.setShadow(offset: .zero, blur: 0.02 * h, color: CGColor(srgbRed: 0, green: 0, blue: 0, alpha: 0.6))
  // CoreText draws with y up: flip locally around the baseline
  g.textMatrix = CGAffineTransform(scaleX: 1, y: -1)
  g.textPosition = CGPoint(x: x, y: baseline)
  CTLineDraw(line, g)
  g.restoreGState()
}
let x = 0.06 * w
text("ЭКСКУРСИЯ \(a[3])", size: 0.065 * h, color: CGColor(srgbRed: 1, green: 0x8a / 255, blue: 0x7a / 255, alpha: 1), x: x, baseline: 0.24 * h)
for (i, l) in a[4].split(separator: "|").enumerated() {
  text(String(l), size: 0.17 * h, color: CGColor(srgbRed: 1, green: 1, blue: 1, alpha: 1), x: x, baseline: 0.24 * h + 0.04 * h + CGFloat(i + 1) * 0.18 * h)
}

let out = g.makeImage()!
let rep = NSBitmapImageRep(cgImage: out)
let data = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.92])!
try! data.write(to: URL(fileURLWithPath: a[2]))
print("\(a[2]): \(W)×\(H), \(data.count) bytes")
