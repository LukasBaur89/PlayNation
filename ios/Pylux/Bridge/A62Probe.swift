// A62: diagnostischer Feature-Probe (VTFrameProcessor Optical Flow + Low-Latency Super-Resolution).
// Rein diagnostisch: veraendert den A61-Renderpfad NICHT. Wird nur ausgeloest, wenn
// px.a62Probe=1 gesetzt ist, laeuft einmal pro App-Lauf auf einer Background-Queue
// und schreibt das Ergebnis nach Documents/a62_probe.json.
import Foundation
import VideoToolbox
import CoreVideo
import CoreMedia
import CoreImage
import CoreGraphics
import QuartzCore

private func a62fourcc(_ v: OSType) -> String {
    let b: [UInt8] = [UInt8((v >> 24) & 0xff), UInt8((v >> 16) & 0xff), UInt8((v >> 8) & 0xff), UInt8(v & 0xff)]
    for x in b { if x < 32 || x > 126 { return String(format: "0x%08x", v) } }
    return String(format: "%@(0x%08x)", String(bytes: b, encoding: .ascii) ?? "?", v)
}

private func a62san(_ d: Double) -> Double { d.isFinite ? d : -1.0 }

private func a62pct(_ a: [Double], _ p: Double) -> Double {
    if a.isEmpty { return -1.0 }
    let s = a.sorted()
    let f = Double(s.count - 1) * p
    let i = min(s.count - 1, max(0, Int(f.rounded())))
    return s[i]
}

private func a62attrs(_ a: [String: any Sendable]) -> [String: String] {
    var out: [String: String] = [:]
    for (k, v) in a {
        if k == (kCVPixelBufferPixelFormatTypeKey as String), let n = v as? NSNumber {
            out[k] = a62fourcc(n.uint32Value)
        } else if let n = v as? NSNumber {
            out[k] = n.stringValue
        } else if let s = v as? String {
            out[k] = s
        } else {
            out[k] = String(describing: v)
        }
    }
    return out
}

private func a62attach(_ pb: CVPixelBuffer) -> [String: String] {
    var d: [String: String] = [:]
    let keys: [(String, CFString)] = [
        ("transfer", kCVImageBufferTransferFunctionKey),
        ("primaries", kCVImageBufferColorPrimariesKey),
        ("matrix", kCVImageBufferYCbCrMatrixKey)
    ]
    for (name, key) in keys {
        if let v = CVBufferCopyAttachment(pb, key, nil) {
            d[name] = String(describing: v)
        }
    }
    return d
}

private func a62makeBuffer(w: Int, h: Int, fmt: OSType, extra: [String: Any]? = nil) -> CVPixelBuffer? {
    var attrs: [String: Any] = [:]
    if let extra {
        for (k, v) in extra {
            if k == (kCVPixelBufferWidthKey as String) || k == (kCVPixelBufferHeightKey as String) { continue }
            attrs[k] = v
        }
    }
    attrs[kCVPixelBufferIOSurfacePropertiesKey as String] = [String: Any]()
    attrs[kCVPixelBufferMetalCompatibilityKey as String] = true
    var pb: CVPixelBuffer?
    let st = CVPixelBufferCreate(kCFAllocatorDefault, w, h, fmt, attrs as CFDictionary, &pb)
    if st != kCVReturnSuccess { return nil }
    return pb
}

private func a62convert(_ src: CVPixelBuffer, w: Int, h: Int, fmt: OSType) -> CVPixelBuffer? {
    let sw = CVPixelBufferGetWidth(src)
    let sh = CVPixelBufferGetHeight(src)
    if sw == w && sh == h && CVPixelBufferGetPixelFormatType(src) == fmt { return src }
    guard let dst = a62makeBuffer(w: w, h: h, fmt: fmt) else { return nil }
    var session: VTPixelTransferSession?
    guard VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &session) == noErr, let session else { return nil }
    defer { VTPixelTransferSessionInvalidate(session) }
    let st = VTPixelTransferSessionTransferImage(session, from: src, to: dst)
    if st != noErr { return nil }
    return dst
}

private func a62pickFormat(_ supported: [OSType], prefer: [OSType]) -> OSType? {
    for p in prefer where supported.contains(p) { return p }
    return supported.first
}

private func a62flowBufferInfo(_ pb: CVPixelBuffer) -> [String: Any] {
    return ["w": CVPixelBufferGetWidth(pb), "h": CVPixelBufferGetHeight(pb),
            "fmt": a62fourcc(CVPixelBufferGetPixelFormatType(pb)),
            "bpr": CVPixelBufferGetBytesPerRow(pb)]
}

private func a62flowStats(_ pb: CVPixelBuffer, step: Int) -> [String: Any] {
    let w = CVPixelBufferGetWidth(pb)
    let h = CVPixelBufferGetHeight(pb)
    let bpr = CVPixelBufferGetBytesPerRow(pb)
    let fmt = CVPixelBufferGetPixelFormatType(pb)
    if w <= 0 || h <= 0 { return [:] }
    let isTwo = (fmt == kCVPixelFormatType_TwoComponent32Float)
    let isTwoH = (fmt == OSType(0x32433068)) // '2C0h' = TwoComponent16Half: VT-OpticalFlow-Output (1/8-Auflösung)
    let isFour = (fmt == kCVPixelFormatType_128RGBAFloat)
    if !isTwo && !isTwoH && !isFour { return ["err": "unknown flow fmt \(a62fourcc(fmt))"] }
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(pb) else { return [:] }
    var sx = 0.0, sy = 0.0, sm = 0.0
    var n = 0.0
    var mags: [Double] = []
    func acc(_ fx: Double, _ fy: Double) {
        if fx.isFinite && fy.isFinite {
            sx += fx
            sy += fy
            let m = (fx * fx + fy * fy).squareRoot()
            sm += m
            mags.append(m)
            n += 1
        }
    }
    if isTwoH {
        var y = 0
        while y < h {
            let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float16.self)
            var x = 0
            while x < w {
                acc(Double(Float(row[x * 2])), Double(Float(row[x * 2 + 1])))
                x += step
            }
            y += step
        }
    } else {
        let comps = isTwo ? 2 : 4
        var y = 0
        while y < h {
            let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float.self)
            var x = 0
            while x < w {
                acc(Double(row[x * comps]), Double(row[x * comps + 1]))
                x += step
            }
            y += step
        }
    }
    return ["n": Int(n),
            "meanX": a62san(n > 0 ? sx / n : 0),
            "meanY": a62san(n > 0 ? sy / n : 0),
            "meanMag": a62san(n > 0 ? sm / n : 0),
            "p50Mag": a62san(a62pct(mags, 0.5)),
            "p95Mag": a62san(a62pct(mags, 0.95))]
}

private func a62patternValue(_ x: Int, _ y: Int) -> Double {
    let fx = Double(x)
    let fy = Double(y)
    var v = 0.5
    v += 0.22 * sin(fx * 0.21) * cos(fy * 0.17)
    v += 0.16 * sin((fx + fy) * 0.113)
    v += 0.10 * sin(fx * 0.047 - fy * 0.061)
    var hsh = UInt32(truncatingIfNeeded: x &* 374761393 &+ y &* 668265263)
    hsh = (hsh ^ (hsh >> 13)) &* 1274126177
    hsh ^= hsh >> 16
    v += (Double(hsh & 0xffff) / 65535.0 - 0.5) * 0.08
    return min(1.0, max(0.0, v))
}

// Erzeugt ein Testbild Muster(x-dx, y-dy) (Wrap) in einem von VT unterstuetzten Format.
private func a62makePattern(w: Int, h: Int, fmt: OSType, dx: Int, dy: Int) -> CVPixelBuffer? {
    guard let pb = a62makeBuffer(w: w, h: h, fmt: fmt) else { return nil }
    CVPixelBufferLockBaseAddress(pb, [])
    defer { CVPixelBufferUnlockBaseAddress(pb, []) }
    let pf = CVPixelBufferGetPixelFormatType(pb)
    let is16 = (pf == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || pf == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange ||
                pf == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange)
    let planes = CVPixelBufferGetPlaneCount(pb)
    func srcX(_ x: Int) -> Int { ((x - dx) % w + w) % w }
    func srcY(_ y: Int) -> Int { ((y - dy) % h + h) % h }
    if planes == 0 {
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        let rb = CVPixelBufferGetBytesPerRow(pb)
        let bpp = rb / w
        for y in 0..<h {
            let row = base.advanced(by: y * rb)
            let sy = srcY(y)
            for x in 0..<w {
                let v = a62patternValue(srcX(x), sy)
                if bpp == 4 {
                    let b = UInt8(v * 255.0)
                    let pix: UInt32 = 0xFF000000 | (UInt32(b) << 16) | (UInt32(b) << 8) | UInt32(b)
                    row.advanced(by: x * 4).storeBytes(of: pix, as: UInt32.self)
                } else if bpp == 1 {
                    row.advanced(by: x).storeBytes(of: UInt8(v * 255.0), as: UInt8.self)
                } else if bpp == 2 {
                    row.advanced(by: x * 2).storeBytes(of: UInt16(v * 65535.0), as: UInt16.self)
                } else if bpp == 8 {
                    // 64RGBAHalf ('RGhA'): 4x Float16 (Luma, Luma, Luma, 1.0)
                    let h = Float16(v).bitPattern
                    let one = Float16(1.0).bitPattern
                    let p = row.advanced(by: x * 8)
                    p.storeBytes(of: h, as: UInt16.self)
                    p.storeBytes(of: h, toByteOffset: 2, as: UInt16.self)
                    p.storeBytes(of: h, toByteOffset: 4, as: UInt16.self)
                    p.storeBytes(of: one, toByteOffset: 6, as: UInt16.self)
                }
            }
        }
    } else {
        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return nil }
        let yRb = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        for y in 0..<h {
            let row = yBase.advanced(by: y * yRb)
            let sy = srcY(y)
            for x in 0..<w {
                let v = a62patternValue(srcX(x), sy)
                if is16 {
                    row.advanced(by: x * 2).storeBytes(of: UInt16(512.0 + v * 860.0), as: UInt16.self)
                } else {
                    row.advanced(by: x).storeBytes(of: UInt8(v * 255.0), as: UInt8.self)
                }
            }
        }
        if planes > 1, let cBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1) {
            let cRb = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
            let ch = CVPixelBufferGetHeightOfPlane(pb, 1)
            for y in 0..<ch {
                let row = cBase.advanced(by: y * cRb)
                if is16 {
                    let n = cRb / 2
                    for x in 0..<n { row.advanced(by: x * 2).storeBytes(of: UInt16(512), as: UInt16.self) }
                } else {
                    memset(row, 128, cRb)
                }
            }
        }
    }
    return pb
}

// Vision-Teil laeuft auf einer eigenen DispatchQueue (VisionFlowTracker blockiert intern mit Semaphore).
private let a62visionQueue = DispatchQueue(label: "px.a62.vision", qos: .utility)

private func a62visionTest(prev: CVPixelBuffer, cur: CVPixelBuffer, accuracy: Int) -> [String: Any] {
    var out: [String: Any] = ["accuracy": accuracy]
    let tracker = VisionFlowTracker()
    // TrackOpticalFlowRequest ist ein Stream-Tracker: der erste Aufruf (nur prev) liefert
    // typischerweise noch keinen Flow (nil) und dient nur als Referenzframe; der zweite
    // Aufruf auf cur liefert den Flow prev->cur.
    let t0 = CACurrentMediaTime()
    let f1 = tracker.flow(from: prev, accuracy: accuracy)
    let t1 = CACurrentMediaTime()
    let f2 = tracker.flow(from: cur, accuracy: accuracy)
    let t2 = CACurrentMediaTime()
    out["firstMs"] = a62san((t1 - t0) * 1000.0)
    out["secondMs"] = a62san((t2 - t1) * 1000.0)
    out["firstNil"] = (f1 == nil)
    guard let f2 else { out["err"] = "second flow nil"; return out }
    out["gridW"] = CVPixelBufferGetWidth(f2)
    out["gridH"] = CVPixelBufferGetHeight(f2)
    out["fmt"] = a62fourcc(CVPixelBufferGetPixelFormatType(f2))
    out["stats"] = a62flowStats(f2, step: 1)
    return out
}

private func a62visionOnQueue(prev: CVPixelBuffer, cur: CVPixelBuffer, accuracy: Int) async -> [String: Any] {
    await withCheckedContinuation { (cont: CheckedContinuation<[String: Any], Never>) in
        a62visionQueue.async {
            let r = a62visionTest(prev: prev, cur: cur, accuracy: accuracy)
            cont.resume(returning: r)
        }
    }
}

@available(iOS 26.0, *)
private func a62benchFlow(label: String, prev: CVPixelBuffer, cur: CVPixelBuffer, n: Int,
                          quality: VTOpticalFlowConfiguration.QualityPrioritization,
                          revision: VTOpticalFlowConfiguration.Revision) async -> [String: Any] {
    var out: [String: Any] = ["label": label]
    let fw = CVPixelBufferGetWidth(prev)
    let fh = CVPixelBufferGetHeight(prev)
    guard let cfg = VTOpticalFlowConfiguration(frameWidth: fw, frameHeight: fh, qualityPrioritization: quality, revision: revision) else {
        out["err"] = "config init nil"
        return out
    }
    out["cfgW"] = cfg.frameWidth
    out["cfgH"] = cfg.frameHeight
    out["cfgRevision"] = cfg.revision.rawValue
    out["cfgQuality"] = (quality == .quality) ? "quality" : "normal"
    out["supportedPixelFormats"] = cfg.supportedPixelFormats.map { a62fourcc($0) }
    out["sourceAttrs"] = a62attrs(cfg.sourcePixelBufferAttributes)
    out["destAttrs"] = a62attrs(cfg.destinationPixelBufferAttributes)
    let srcFmt = CVPixelBufferGetPixelFormatType(prev)
    out["srcFmt"] = a62fourcc(srcFmt)
    out["srcFmtSupported"] = cfg.supportedPixelFormats.contains(srcFmt)
    var flowFmt: OSType = kCVPixelFormatType_TwoComponent32Float
    var flowW = fw
    var flowH = fh
    var destExtra: [String: Any] = [:]
    for (k, v) in cfg.destinationPixelBufferAttributes {
        destExtra[k] = v
        if k == (kCVPixelBufferPixelFormatTypeKey as String), let num = v as? NSNumber { flowFmt = num.uint32Value }
        if k == (kCVPixelBufferWidthKey as String), let num = v as? NSNumber { flowW = num.intValue }
        if k == (kCVPixelBufferHeightKey as String), let num = v as? NSNumber { flowH = num.intValue }
    }
    out["flowAlloc"] = "\(flowW)x\(flowH) \(a62fourcc(flowFmt))"
    let proc = VTFrameProcessor()
    do { try proc.startSession(configuration: cfg) } catch {
        out["startErr"] = "\(error)"
        return out
    }
    defer { proc.endSession() }
    var times: [Double] = []
    var firstStats: [String: Any]? = nil
    var info: [String: Any]? = nil
    var forwardBuffer: CVPixelBuffer? = nil
    for i in 0..<max(1, n) {
        guard let fwd = a62makeBuffer(w: flowW, h: flowH, fmt: flowFmt, extra: destExtra),
              let bwd = a62makeBuffer(w: flowW, h: flowH, fmt: flowFmt, extra: destExtra) else {
            out["err"] = "flow buffer alloc failed"
            break
        }
        guard let flow = VTFrameProcessorOpticalFlow(forwardFlow: fwd, backwardFlow: bwd) else {
            out["err"] = "VTFrameProcessorOpticalFlow init nil"
            break
        }
        let ts = CMTime(value: CMTimeValue(1000 + i), timescale: 60000)
        guard let fSrc = VTFrameProcessorFrame(buffer: prev, presentationTimeStamp: ts),
              let fNext = VTFrameProcessorFrame(buffer: cur, presentationTimeStamp: ts) else {
            out["err"] = "frame wrap nil"
            break
        }
        guard let params = VTOpticalFlowParameters(sourceFrame: fSrc, nextFrame: fNext, submissionMode: .sequential, destinationOpticalFlow: flow) else {
            out["err"] = "params init nil"
            break
        }
        let t0 = CACurrentMediaTime()
        do {
            _ = try await proc.process(parameters: params)
        } catch {
            out["err"] = "process: \(error)"
            break
        }
        times.append((CACurrentMediaTime() - t0) * 1000.0)
        if i == 0 {
            forwardBuffer = fwd
            info = a62flowBufferInfo(fwd)
        }
    }
    out["n"] = times.count
    out["p50ms"] = a62san(a62pct(times, 0.5))
    out["p95ms"] = a62san(a62pct(times, 0.95))
    out["minMs"] = a62san(times.min() ?? -1.0)
    out["maxMs"] = a62san(times.max() ?? -1.0)
    if let info { out["flowBuffer"] = info }
    if let fb = forwardBuffer {
        firstStats = a62flowStats(fb, step: 8)
        if let s = firstStats { out["forwardStats"] = s }
    }
    return out
}

@available(iOS 26.0, *)
private func a62syntheticDirection(w: Int, h: Int, dx: Int, dy: Int, acc: Int) async -> [String: Any] {
    var out: [String: Any] = ["w": w, "h": h, "shiftX": dx, "shiftY": dy,
                              "note": "B(x,y)=A(x-dx,y-dy) (Wrap): Objekt bewegt sich +dx nach rechts, +dy nach unten"]
    guard let probeCfg = VTOpticalFlowConfiguration(frameWidth: w, frameHeight: h,
                                                     qualityPrioritization: .quality,
                                                     revision: VTOpticalFlowConfiguration.defaultRevision) else {
        out["err"] = "cfg init nil"
        return out
    }
    let prefer: [OSType] = [kCVPixelFormatType_32BGRA,
                            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                            kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                            kCVPixelFormatType_OneComponent8,
                            kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                            kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                            kCVPixelFormatType_32ARGB]
    guard let fmt = a62pickFormat(probeCfg.supportedPixelFormats, prefer: prefer) else {
        out["err"] = "no supported format"
        return out
    }
    out["testFmt"] = a62fourcc(fmt)
    guard let a = a62makePattern(w: w, h: h, fmt: fmt, dx: 0, dy: 0),
          let b = a62makePattern(w: w, h: h, fmt: fmt, dx: dx, dy: dy) else {
        out["err"] = "pattern alloc failed"
        return out
    }
    out["vt"] = await a62benchFlow(label: "synthetic", prev: a, cur: b, n: 1, quality: .quality,
                                   revision: VTOpticalFlowConfiguration.defaultRevision)
    out["vision"] = await a62visionOnQueue(prev: a, cur: b, accuracy: acc)
    return out
}

@available(iOS 26.0, *)
private func a62lsrAttempt(w: Int, h: Int, scale: Float, src: CVPixelBuffer, n: Int) async -> [String: Any] {
    var out: [String: Any] = ["inW": w, "inH": h, "scale": Double(scale)]
    let cfg = VTLowLatencySuperResolutionScalerConfiguration(frameWidth: w, frameHeight: h, scaleFactor: scale)
    out["cfgScaleFactor"] = Double(cfg.scaleFactor)
    out["supportedPixelFormats"] = cfg.supportedPixelFormats.map { a62fourcc($0) }
    out["sourceAttrs"] = a62attrs(cfg.sourcePixelBufferAttributes)
    out["destAttrs"] = a62attrs(cfg.destinationPixelBufferAttributes)
    let srcFmt = CVPixelBufferGetPixelFormatType(src)
    let sw = CVPixelBufferGetWidth(src)
    let sh = CVPixelBufferGetHeight(src)
    var srcBuf: CVPixelBuffer? = nil
    if sw == w && sh == h && cfg.supportedPixelFormats.contains(srcFmt) {
        srcBuf = src
        out["srcMode"] = "direct"
    } else {
        let prefer: [OSType] = [kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                                kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                                kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                                kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                kCVPixelFormatType_32BGRA]
        if let f = a62pickFormat(cfg.supportedPixelFormats, prefer: prefer),
           let c = a62convert(src, w: w, h: h, fmt: f) {
            srcBuf = c
            out["srcMode"] = "converted \(a62fourcc(srcFmt))->\(a62fourcc(f))"
        }
    }
    guard let inBuf = srcBuf else {
        out["err"] = "no compatible source buffer"
        return out
    }
    out["srcBufFmt"] = a62fourcc(CVPixelBufferGetPixelFormatType(inBuf))
    out["p010Direct"] = (sw == w && sh == h && CVPixelBufferGetPixelFormatType(inBuf) == srcFmt && srcFmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)
    var dstFmt: OSType = CVPixelBufferGetPixelFormatType(inBuf)
    var dstExtra: [String: Any] = [:]
    for (k, v) in cfg.destinationPixelBufferAttributes {
        dstExtra[k] = v
        if k == (kCVPixelBufferPixelFormatTypeKey as String), let num = v as? NSNumber { dstFmt = num.uint32Value }
    }
    let outW = Int((Float(w) * scale).rounded())
    let outH = Int((Float(h) * scale).rounded())
    guard let dst = a62makeBuffer(w: outW, h: outH, fmt: dstFmt, extra: dstExtra) else {
        out["err"] = "dst alloc failed \(outW)x\(outH) \(a62fourcc(dstFmt))"
        return out
    }
    out["dstFmt"] = a62fourcc(dstFmt)
    out["outW"] = outW
    out["outH"] = outH
    let proc = VTFrameProcessor()
    do { try proc.startSession(configuration: cfg) } catch {
        out["startErr"] = "\(error)"
        return out
    }
    defer { proc.endSession() }
    var times: [Double] = []
    for i in 0..<max(1, n) {
        let ts = CMTime(value: CMTimeValue(2000 + i), timescale: 60000)
        guard let fSrc = VTFrameProcessorFrame(buffer: inBuf, presentationTimeStamp: ts),
              let fDst = VTFrameProcessorFrame(buffer: dst, presentationTimeStamp: ts) else {
            out["err"] = "frame wrap nil"
            break
        }
        let params = VTLowLatencySuperResolutionScalerParameters(sourceFrame: fSrc, destinationFrame: fDst)
        let t0 = CACurrentMediaTime()
        do {
            _ = try await proc.process(parameters: params)
        } catch {
            out["err"] = "process: \(error)"
            break
        }
        times.append((CACurrentMediaTime() - t0) * 1000.0)
    }
    out["n"] = times.count
    out["p50ms"] = a62san(a62pct(times, 0.5))
    out["p95ms"] = a62san(a62pct(times, 0.95))
    out["minMs"] = a62san(times.min() ?? -1.0)
    out["maxMs"] = a62san(times.max() ?? -1.0)
    out["dstW"] = CVPixelBufferGetWidth(dst)
    out["dstH"] = CVPixelBufferGetHeight(dst)
    out["dstFmtActual"] = a62fourcc(CVPixelBufferGetPixelFormatType(dst))
    out["srcAttach"] = a62attach(inBuf)
    out["dstAttach"] = a62attach(dst)
    return out
}

@available(iOS 26.0, *)
private func a62lsrSection(src: CVPixelBuffer, outW: Int, outH: Int) async -> [String: Any] {
    var out: [String: Any] = [:]
    out["isSupported"] = VTLowLatencySuperResolutionScalerConfiguration.isSupported
    out["maxDims"] = VTLowLatencySuperResolutionScalerConfiguration.maximumDimensions.map { "\($0.width)x\($0.height)" } ?? "-"
    out["minDims"] = VTLowLatencySuperResolutionScalerConfiguration.minimumDimensions.map { "\($0.width)x\($0.height)" } ?? "-"
    for (w, h) in [(1920, 1080), (1280, 720), (960, 540)] {
        let sf = VTLowLatencySuperResolutionScalerConfiguration.supportedScaleFactors(frameWidth: w, frameHeight: h)
        out["scaleFactors_\(w)x\(h)"] = sf.map { Double($0) }
    }
    out["decoderOut"] = "\(outW)x\(outH)"
    if !VTLowLatencySuperResolutionScalerConfiguration.isSupported { return out }
    let sf1080 = VTLowLatencySuperResolutionScalerConfiguration.supportedScaleFactors(frameWidth: 1920, frameHeight: 1080)
    var scales: [Float] = []
    if sf1080.contains(where: { abs($0 - 1.5) < 0.001 }) { scales.append(1.5) }
    for s in sf1080 where !scales.contains(where: { abs($0 - s) < 0.001 }) { scales.append(s) }
    var attempts: [[String: Any]] = []
    if scales.isEmpty {
        for (w, h) in [(1280, 720), (960, 540)] {
            let sf = VTLowLatencySuperResolutionScalerConfiguration.supportedScaleFactors(frameWidth: w, frameHeight: h)
            if let s = sf.last {
                attempts.append(await a62lsrAttempt(w: w, h: h, scale: s, src: src, n: 5))
            }
        }
        if attempts.isEmpty { out["note"] = "keine unterstuetzten Scale-Faktoren gemeldet" }
    } else {
        for s in scales.prefix(2) {
            attempts.append(await a62lsrAttempt(w: 1920, h: 1080, scale: s, src: src, n: 5))
        }
    }
    out["attempts"] = attempts
    return out
}

@available(iOS 26.0, *)
private func a62run(prev: CVPixelBuffer, cur: CVPixelBuffer, outW: Int, outH: Int, accuracy: Int) async -> [String: Any] {
    var out: [String: Any] = [:]
    out["probeVer"] = 2
    out["t"] = Date().timeIntervalSince1970
    out["ios"] = ProcessInfo.processInfo.operatingSystemVersionString
    out["outW"] = outW
    out["outH"] = outH
    out["thermalStart"] = ProcessInfo.processInfo.thermalState.rawValue
    out["lowPowerStart"] = ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0
    out["visionAccuracy"] = accuracy
    out["src"] = ["w": CVPixelBufferGetWidth(cur), "h": CVPixelBufferGetHeight(cur),
                  "fmt": a62fourcc(CVPixelBufferGetPixelFormatType(cur)),
                  "prevW": CVPixelBufferGetWidth(prev), "prevH": CVPixelBufferGetHeight(prev),
                  "prevFmt": a62fourcc(CVPixelBufferGetPixelFormatType(prev))]

    // 1) VT Optical Flow: Verfuegbarkeit, Formate, Benchmark, Qualitaetsvergleich
    var of: [String: Any] = [:]
    of["isSupported"] = VTOpticalFlowConfiguration.isSupported
    of["supportedRevisions"] = Array(VTOpticalFlowConfiguration.supportedRevisions)
    of["defaultRevision"] = VTOpticalFlowConfiguration.defaultRevision.rawValue
    if VTOpticalFlowConfiguration.isSupported {
        let rev = VTOpticalFlowConfiguration.defaultRevision
        if let c = VTOpticalFlowConfiguration(frameWidth: 1920, frameHeight: 1080, qualityPrioritization: .quality, revision: rev) {
            of["supportedPixelFormats1080"] = c.supportedPixelFormats.map { a62fourcc($0) }
            of["sourceAttrs1080"] = a62attrs(c.sourcePixelBufferAttributes)
            of["destAttrs1080"] = a62attrs(c.destinationPixelBufferAttributes)
        } else {
            of["cfg1080"] = "nil"
        }
        // VT Optical Flow akzeptiert nur 64RGBAHalf ('RGhA'); P010/x420 vorher dorthin konvertieren.
        var vtPrev: CVPixelBuffer = prev
        var vtCur: CVPixelBuffer = cur
        if let c = VTOpticalFlowConfiguration(frameWidth: 1920, frameHeight: 1080, qualityPrioritization: .quality, revision: rev) {
            let srcFmt = CVPixelBufferGetPixelFormatType(prev)
            of["vtSrcFmt"] = a62fourcc(srcFmt)
            of["vtSrcFmtSupported"] = c.supportedPixelFormats.contains(srcFmt)
            if !c.supportedPixelFormats.contains(srcFmt) {
                let prefer: [OSType] = [OSType(0x52476841)]
                if let f = a62pickFormat(c.supportedPixelFormats, prefer: prefer),
                   let p2 = a62convert(prev, w: 1920, h: 1080, fmt: f),
                   let c2 = a62convert(cur, w: 1920, h: 1080, fmt: f) {
                    vtPrev = p2; vtCur = c2
                    of["vtConverted"] = "\(a62fourcc(srcFmt))->\(a62fourcc(f))"
                } else {
                    of["vtConverted"] = "failed"
                }
            }
        }
        of["real1080_quality"] = await a62benchFlow(label: "real1080_quality", prev: vtPrev, cur: vtCur, n: 6, quality: .quality, revision: rev)
        of["real1080_normal"] = await a62benchFlow(label: "real1080_normal", prev: vtPrev, cur: vtCur, n: 4, quality: .normal, revision: rev)
        var prev540: CVPixelBuffer? = nil
        var cur540: CVPixelBuffer? = nil
        if let c540 = VTOpticalFlowConfiguration(frameWidth: 960, frameHeight: 540, qualityPrioritization: .quality, revision: rev) {
            of["supportedPixelFormats540"] = c540.supportedPixelFormats.map { a62fourcc($0) }
            let prefer: [OSType] = [kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                                    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                    kCVPixelFormatType_32BGRA,
                                    kCVPixelFormatType_OneComponent8,
                                    kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange]
            if let f = a62pickFormat(c540.supportedPixelFormats, prefer: prefer) {
                prev540 = a62convert(prev, w: 960, h: 540, fmt: f)
                cur540 = a62convert(cur, w: 960, h: 540, fmt: f)
                of["fmt540"] = a62fourcc(f)
            }
        }
        if let p5 = prev540, let c5 = cur540 {
            of["real540_quality"] = await a62benchFlow(label: "real540_quality", prev: p5, cur: c5, n: 6, quality: .quality, revision: rev)
        } else {
            of["real540_quality"] = ["err": "540p config/conversion failed"]
        }
    }
    out["opticalFlow"] = of

    // 2) Vision auf demselben echten Frame-Paar (Vergleich)
    out["visionReal"] = await a62visionOnQueue(prev: prev, cur: cur, accuracy: accuracy)

    // 3) Synthetischer Verschiebetest (Bewegungsrichtung) fuer VT und Vision
    out["synthetic"] = await a62syntheticDirection(w: 1920, h: 1080, dx: 8, dy: 4, acc: accuracy)

    // IQ-016: Leichtgewichts-Modus nur fuer den Low-Latency-Frame-Interpolation-Probe (px.a62LfiOnly=1)
    if UserDefaults.standard.bool(forKey: "px.a62LfiOnly") {
        out["lfiOnly"] = true
        out["lfi"] = await a62lfiSection(prev: prev, cur: cur)
        out["thermalEnd"] = ProcessInfo.processInfo.thermalState.rawValue
        out["lowPowerEnd"] = ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0
        out["done"] = Date().timeIntervalSince1970
        return out
    }
    // 5) Low-Latency Frame Interpolation (iOS 26 VideoToolbox, ML-basiert)
    out["lfi"] = await a62lfiSection(prev: prev, cur: cur)

    // 4) Low-Latency Super-Resolution (1.5x zuerst, dann weitere unterstuetzte Faktoren)
    out["lsr"] = await a62lsrSection(src: cur, outW: outW, outH: outH)

    out["thermalEnd"] = ProcessInfo.processInfo.thermalState.rawValue
    out["lowPowerEnd"] = ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0
    out["done"] = Date().timeIntervalSince1970
    return out
}

// IQ-016: Probe fuer Apples neue ML-basierte Low-Latency-Frame-Interpolation (VideoToolbox, iOS 26).
// Zweck: isSupported auf dem iPad M1, unterstuetzte Pixelformate (HDR-Erhalt?), Latenz pro Zwischenbild,
// und ein echtes Beispiel-Zwischenbild (Phase 0.5) als PNG.
@available(iOS 26.0, *)
private func a62lfiSection(prev: CVPixelBuffer, cur: CVPixelBuffer) async -> [String: Any] {
    var out: [String: Any] = [:]
    out["isSupported"] = VTLowLatencyFrameInterpolationConfiguration.isSupported
    out["maxDim1"] = VTLowLatencyFrameInterpolationConfiguration.maximumDimension(forSpatialScaleFactor: 1) ?? -1
    out["maxPix1"] = VTLowLatencyFrameInterpolationConfiguration.maximumPixelCount(forSpatialScaleFactor: 1) ?? -1
    guard VTLowLatencyFrameInterpolationConfiguration.isSupported else {
        out["note"] = "not supported on this device"
        return out
    }
    guard let cfg = VTLowLatencyFrameInterpolationConfiguration(frameWidth: 1920, frameHeight: 1080, numberOfInterpolatedFrames: 1) else {
        out["cfg"] = "nil"
        return out
    }
    out["cfg"] = "ok"
    out["nInterp"] = cfg.numberOfInterpolatedFrames
    out["supportedPixelFormats"] = cfg.supportedPixelFormats.map { a62fourcc($0) }
    out["sourceAttrs"] = a62attrs(cfg.sourcePixelBufferAttributes)
    out["destAttrs"] = a62attrs(cfg.destinationPixelBufferAttributes)
    let srcFmt = CVPixelBufferGetPixelFormatType(prev)
    out["srcFmt"] = a62fourcc(srcFmt)
    var srcPrev: CVPixelBuffer = prev
    var srcCur: CVPixelBuffer = cur
    let direct = cfg.supportedPixelFormats.contains(srcFmt) && CVPixelBufferGetWidth(prev) == 1920 && CVPixelBufferGetHeight(prev) == 1080
    out["srcDirect"] = direct
    if !direct {
        let prefer: [OSType] = [kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                                kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                                kCVPixelFormatType_32BGRA, kCVPixelFormatType_32ARGB, kCVPixelFormatType_OneComponent8]
        guard let f = a62pickFormat(cfg.supportedPixelFormats, prefer: prefer),
              let p2 = a62convert(prev, w: 1920, h: 1080, fmt: f),
              let c2 = a62convert(cur, w: 1920, h: 1080, fmt: f) else {
            out["err"] = "no compatible source format / convert failed"
            return out
        }
        srcPrev = p2
        srcCur = c2
        out["srcUsed"] = a62fourcc(f)
    } else {
        out["srcUsed"] = a62fourcc(srcFmt)
    }
    var dstFmt: OSType = CVPixelBufferGetPixelFormatType(srcCur)
    var dstExtra: [String: Any] = [:]
    for (k, v) in cfg.destinationPixelBufferAttributes {
        dstExtra[k] = v
        if k == (kCVPixelBufferPixelFormatTypeKey as String), let num = v as? NSNumber { dstFmt = num.uint32Value }
    }
    out["dstFmt"] = a62fourcc(dstFmt)
    guard let dst = a62makeBuffer(w: 1920, h: 1080, fmt: dstFmt, extra: dstExtra) else {
        out["err"] = "dst alloc failed"
        return out
    }
    let proc = VTFrameProcessor()
    do { try proc.startSession(configuration: cfg) } catch {
        out["startErr"] = "\(error)"
        return out
    }
    defer { proc.endSession() }
    var times: [Double] = []
    let n = 5
    for i in 0..<n {
        let tsP = CMTime(value: CMTimeValue(4000 + i), timescale: 60000)
        let tsC = CMTime(value: CMTimeValue(4001 + i), timescale: 60000)
        let tsD = CMTime(value: CMTimeValue(4000 + i), timescale: 60000)
        guard let fPrev = VTFrameProcessorFrame(buffer: srcPrev, presentationTimeStamp: tsP),
              let fCur = VTFrameProcessorFrame(buffer: srcCur, presentationTimeStamp: tsC),
              let fDst = VTFrameProcessorFrame(buffer: dst, presentationTimeStamp: tsD) else {
            out["err"] = "frame wrap nil"
            break
        }
        guard let params = VTLowLatencyFrameInterpolationParameters(sourceFrame: fCur, previousFrame: fPrev, interpolationPhase: [0.5], destinationFrames: [fDst]) else {
            out["err"] = "params init nil"
            break
        }
        let t0 = CACurrentMediaTime()
        do { _ = try await proc.process(parameters: params) } catch {
            out["err"] = "process: \(error)"
            break
        }
        times.append((CACurrentMediaTime() - t0) * 1000.0)
    }
    out["n"] = times.count
    out["p50ms"] = a62san(a62pct(times, 0.5))
    out["p95ms"] = a62san(a62pct(times, 0.95))
    out["minMs"] = a62san(times.min() ?? -1.0)
    out["maxMs"] = a62san(times.max() ?? -1.0)
    out["dstAttach"] = a62attach(dst)
    do {
        let ci = CIImage(cvPixelBuffer: dst)
        if let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            let cs = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
            try CIContext().writePNGRepresentation(of: ci, to: dir.appendingPathComponent("vtlfi_mid.png"), format: .RGBA8, colorSpace: cs)
            out["png"] = "vtlfi_mid.png"
        }
    } catch {
        out["pngErr"] = "\(error)"
    }
    return out
}

private func a62writeJSON(_ obj: [String: Any]) {
    guard let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
    let url = dir.appendingPathComponent("a62_probe.json")
    do {
        let data = try JSONSerialization.data(withJSONObject: obj, options: [])
        try data.write(to: url, options: .atomic)
    } catch {
        let fallback: [String: Any] = ["t": Date().timeIntervalSince1970, "status": "write_error", "err": "\(error)"]
        if let d = try? JSONSerialization.data(withJSONObject: fallback, options: []) {
            try? d.write(to: url, options: .atomic)
        }
    }
}

@available(iOS 26.0, *)
private func a62launch(prev: CVPixelBuffer, cur: CVPixelBuffer, outW: Int, outH: Int) {
    let ud = UserDefaults.standard
    let accuracy = ud.object(forKey: "px.tempVisionAcc") != nil ? ud.integer(forKey: "px.tempVisionAcc") : 1
    Task.detached(priority: .utility) {
        let res = await a62run(prev: prev, cur: cur, outW: outW, outH: outH, accuracy: accuracy)
        a62writeJSON(res)
    }
}

@_cdecl("PXA62ProbeRun")
public func PXA62ProbeRun(_ prevPB: CVPixelBuffer, _ curPB: CVPixelBuffer, _ outW: Int32, _ outH: Int32) {
    if #available(iOS 26.0, *) {
        a62launch(prev: prevPB, cur: curPB, outW: Int(outW), outH: Int(outH))
    } else {
        a62writeJSON(["t": Date().timeIntervalSince1970, "status": "unsupported_os"])
    }
}
