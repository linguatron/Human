// Draws the texts of a tour video (tools/video/layout.js: sizes and places) as pictures with transparency; compose.py
// lays them over the clean picture. One run makes all the pictures of a video.
//
//   overlays <job.json>
//
// job: { "layout": layout(W, H), "W", "H", "dir": folder, "items": [ {"id", "kind": "title", "kicker", "text"} |
//        {"id", "kind": "label" | "progress", "text"} ] }  →  dir/<id>.png, and on stdout { id: {x, y, w, h, box} }
// (x, y: where the picture goes in the frame; box: the plate itself, for the safe-area check).
import AppKit
import CoreText
import Foundation

let job = try! JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))) as! [String: Any]
let L = job["layout"] as! [String: Any]
let W = job["W"] as! Double, H = job["H"] as! Double, dir = job["dir"] as! String
func num(_ g: String, _ k: String) -> Double { ((L[g] as! [String: Any])[k] as! NSNumber).doubleValue }
let sRGB = CGColorSpace(name: CGColorSpace.sRGB)!
func color(_ r: Double, _ g: Double, _ b: Double, _ a: Double = 1) -> CGColor { CGColor(srgbRed: r / 255, green: g / 255, blue: b / 255, alpha: a) }
let white = color(255, 255, 255), coral = color(255, 138, 122)

func line(_ s: String, _ size: Double, _ c: CGColor) -> CTLine {
  let font = CTFontCreateWithName("PTSans-Bold" as CFString, size.rounded(), nil)
  return CTLineCreateWithAttributedString(NSAttributedString(string: s, attributes: [
    NSAttributedString.Key(kCTFontAttributeName as String): font,
    NSAttributedString.Key(kCTForegroundColorAttributeName as String): c,
  ]))
}
func width(_ s: String, _ size: Double) -> Double { CTLineGetTypographicBounds(line(s, size, white), nil, nil, nil) }

struct Run { let s: String; let size: Double; let color: CGColor; let x: Double; let baseline: Double; let maxW: Double }

/// A dark rounded plate with lines of text, cropped to even pixel coordinates (4:2:0 video).
func plate(_ id: String, x: Double, y: Double, w: Double, h: Double, radius: Double, alpha: Double, _ runs: [Run]) -> [String: Any] {
  let x0 = (floor((x - 2) / 2) * 2), y0 = (floor((y - 2) / 2) * 2)
  let pw = Int(ceil((x + w + 2 - x0) / 2) * 2), ph = Int(ceil((y + h + 2 - y0) / 2) * 2)
  let g = CGContext(data: nil, width: pw, height: ph, bitsPerComponent: 8, bytesPerRow: 0, space: sRGB,
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
  // frame coordinates, y down
  g.translateBy(x: 0, y: CGFloat(ph)); g.scaleBy(x: 1, y: -1); g.translateBy(x: -x0, y: -y0)
  g.addPath(CGPath(roundedRect: CGRect(x: x, y: y, width: w, height: h), cornerWidth: radius, cornerHeight: radius, transform: nil))
  g.setFillColor(color(14, 17, 23, alpha)); g.fillPath()
  for r in runs {
    let l = line(r.s, r.size, r.color), lw = CTLineGetTypographicBounds(l, nil, nil, nil)
    let k = lw > r.maxW ? r.maxW / lw : 1 // a line that is still too long is condensed, as canvas fillText does
    g.saveGState()
    g.translateBy(x: r.x, y: r.baseline); g.scaleBy(x: k, y: -1)
    g.textMatrix = .identity
    g.textPosition = .zero
    CTLineDraw(l, g)
    g.restoreGState()
  }
  let rep = NSBitmapImageRep(cgImage: g.makeImage()!)
  try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(dir)/\(id).png"))
  return ["x": Int(x0), "y": Int(y0), "w": pw, "h": ph, "box": [x, y, x + w, y + h]]
}

func wrap(_ s: String, _ size: Double, _ maxW: Double) -> [String] {
  var out: [String] = [], cur = ""
  for w in s.split(whereSeparator: { $0 == " " }).map(String.init) {
    let t = cur.isEmpty ? w : cur + " " + w
    if width(t, size) > maxW && !cur.isEmpty { out.append(cur); cur = w } else { cur = t }
  }
  return cur.isEmpty ? out : out + [cur]
}

var res: [String: Any] = [:]
for it in job["items"] as! [[String: Any]] {
  let id = it["id"] as! String, kind = it["kind"] as! String, text = it["text"] as! String
  if kind == "title" {
    // the tour's title over the opening flight: a small line above, one or two lines of the title
    let kicker = it["kicker"] as! String
    let size = num(kind, "size"), ks = num(kind, "kicker"), pad = num(kind, "pad"), gap = num(kind, "gap"), top = num(kind, "top")
    let lines = wrap(text, size, num(kind, "maxW") - 2 * pad)
    let tw = max(width(kicker, ks), lines.map { width($0, size) }.max()!)
    let lh = size * 1.15, w = tw + 2 * pad, h = 2 * pad + ks + gap + Double(lines.count) * lh, x = (W - w) / 2
    var runs = [Run(s: kicker, size: ks, color: coral, x: W / 2 - width(kicker, ks) / 2, baseline: top + pad + ks * 0.85, maxW: .infinity)]
    for (i, l) in lines.enumerated() {
      runs.append(Run(s: l, size: size, color: white, x: W / 2 - width(l, size) / 2, baseline: top + pad + ks + gap + size * 0.88 + Double(i) * lh, maxW: .infinity))
    }
    res[id] = plate(id, x: x, y: top, w: w, h: h, radius: num(kind, "radius"), alpha: 0.55, runs)
  } else {
    let label = kind == "label", size = num(kind, "size"), pad = num(kind, "pad"), x = num(kind, "x"), y = num(kind, label ? "top" : "y")
    let maxW = label ? num(kind, "maxW") : Double.infinity
    let w = min(maxW, width(text, size) + 2 * pad), h = size * (label ? 1.2 : 1.15) + 2 * pad
    res[id] = plate(id, x: x, y: y, w: w, h: h, radius: num(kind, "radius"), alpha: label ? 0.62 : 0.55,
                    [Run(s: text, size: size, color: white, x: x + pad, baseline: y + pad + size * (label ? 0.95 : 0.92), maxW: maxW - 2 * pad)])
  }
}
print(String(data: try! JSONSerialization.data(withJSONObject: res, options: [.sortedKeys]), encoding: .utf8)!)
