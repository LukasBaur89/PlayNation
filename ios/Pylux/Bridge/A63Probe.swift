// A63.1: PiperSR M1 Reality Benchmark (diagnostisch, kein Live-Pfad).
// Misst PiperSR (Tile-Modell PiperSR_2x 128x128, Full-Frame-Modell PiperSR_2x_video_720p)
// auf dem echten Geraet: ComputeUnits .cpuOnly/.cpuAndNeuralEngine/.all, statische (vorkompilierte)
// vs. dynamisch (zur Laufzeit kompilierte) Gewichte, Tile-Verarbeitung inkl. Zusammenfuegen,
// P50/P95, Speicher, Thermal, Compute-Plan-Zuordnung (MLComputePlan), Bildvergleich.
//
// Modell: PiperSR by ModelPiper (CC BY 4.0) - https://modelpiper.com
// Ausgeloest nur durch px.a63Probe=1 (einmal pro App-Lauf, Background-Task).
import Foundation
import CoreVideo
import CoreMedia
import CoreML
import CoreImage
import QuartzCore
import Darwin

private let a63ciCtx = CIContext(options: nil)

private func a63fourcc(_ v: OSType) -> String {
    let b: [UInt8] = [UInt8((v >> 24) & 0xff), UInt8((v >> 16) & 0xff), UInt8((v >> 8) & 0xff), UInt8(v & 0xff)]
    for x in b { if x < 32 || x > 126 { return String(format: "0x%08x", v) } }
    return String(format: "%@(0x%08x)", String(bytes: b, encoding: .ascii) ?? "?", v)
}

private func a63san(_ d: Double) -> Double { d.isFinite ? d : -1.0 }

private func a63pct(_ a: [Double], _ p: Double) -> Double {
    if a.isEmpty { return -1.0 }
    let s = a.sorted()
    let f = Double(s.count - 1) * p
    let i = min(s.count - 1, max(0, Int(f.rounded())))
    return s[i]
}

private func a63footprintMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<integer_t>.stride)
    let kr = withUnsafeMutablePointer(to: &info) { ptr -> kern_return_t in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr -> kern_return_t in
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
        }
    }
    if kr != KERN_SUCCESS { return -1.0 }
    return Double(info.phys_footprint) / 1048576.0
}

private func a63writeJPEG(_ pb: CVPixelBuffer, _ name: String) {
    guard let cs = CGColorSpace(name: CGColorSpace.sRGB) else { return }
    let ci = CIImage(cvPixelBuffer: pb)
    if let data = a63ciCtx.jpegRepresentation(of: ci, colorSpace: cs) {
        if let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            try? data.write(to: dir.appendingPathComponent(name), options: .atomic)
        }
    }
}

private func a63progress(_ s: String) {
    if let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
        let line = String(format: "%.3f ", Date().timeIntervalSince1970) + s + "\n"
        let url = dir.appendingPathComponent("a63_progress.txt")
        if let h = try? FileHandle(forWritingTo: url) {
            h.seekToEndOfFile(); h.write(line.data(using: .utf8) ?? Data()); try? h.close()
        } else {
            try? line.data(using: .utf8)?.write(to: url, options: .atomic)
        }
    }
}

private func a63makeBGRA(w: Int, h: Int) -> CVPixelBuffer? {
    let attrs: [String: Any] = [
        kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
        kCVPixelBufferMetalCompatibilityKey as String: true
    ]
    var pb: CVPixelBuffer?
    let st = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb)
    if st != kCVReturnSuccess { return nil }
    return pb
}

// P010/PQ/BT.2020 -> sRGB 8-Bit BGRA (getrennter, korrekt normalisierter RGB-Testpfad; P010 bleibt unangetastet).
private func a63sdrBase(from src: CVPixelBuffer, w: Int = 1920, h: Int = 1080) -> CVPixelBuffer? {
    guard let dst = a63makeBGRA(w: w, h: h), let cs = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
    let ci = CIImage(cvPixelBuffer: src)
    a63ciCtx.render(ci, to: dst, bounds: CGRect(x: 0, y: 0, width: w, height: h), colorSpace: cs)
    return dst
}

// Vollbild-Resize (bilinear) BGRA -> BGRA
private func a63resizeBGRA(_ src: CVPixelBuffer, w: Int, h: Int) -> CVPixelBuffer? {
    let sw = CVPixelBufferGetWidth(src)
    let sh = CVPixelBufferGetHeight(src)
    if sw == w && sh == h { return src }
    guard let dst = a63makeBGRA(w: w, h: h) else { return nil }
    CVPixelBufferLockBaseAddress(src, .readOnly)
    CVPixelBufferLockBaseAddress(dst, [])
    defer {
        CVPixelBufferUnlockBaseAddress(dst, [])
        CVPixelBufferUnlockBaseAddress(src, .readOnly)
    }
    guard let sb = CVPixelBufferGetBaseAddress(src), let db = CVPixelBufferGetBaseAddress(dst) else { return nil }
    let ss = CVPixelBufferGetBytesPerRow(src)
    let ds = CVPixelBufferGetBytesPerRow(dst)
    for y in 0..<h {
        let fy = (Double(y) + 0.5) * Double(sh) / Double(h) - 0.5
        let y0 = max(0, min(sh - 1, Int(floor(fy))))
        let y1 = min(sh - 1, y0 + 1)
        let wy = Float(max(0.0, min(1.0, fy - Double(y0))))
        let r0 = sb.advanced(by: y0 * ss).assumingMemoryBound(to: UInt8.self)
        let r1 = sb.advanced(by: y1 * ss).assumingMemoryBound(to: UInt8.self)
        let dro = db.advanced(by: y * ds).assumingMemoryBound(to: UInt8.self)
        for x in 0..<w {
            let fx = (Double(x) + 0.5) * Double(sw) / Double(w) - 0.5
            let x0 = max(0, min(sw - 1, Int(floor(fx))))
            let x1 = min(sw - 1, x0 + 1)
            let wx = Float(max(0.0, min(1.0, fx - Double(x0))))
            for c in 0..<3 {
                let p00 = Float(r0[x0 * 4 + c])
                let p10 = Float(r0[x1 * 4 + c])
                let p01 = Float(r1[x0 * 4 + c])
                let p11 = Float(r1[x1 * 4 + c])
                let top = p00 + (p10 - p00) * wx
                let bot = p01 + (p11 - p01) * wx
                dro[x * 4 + c] = UInt8(max(0.0, min(255.0, top + (bot - top) * wy)))
            }
            dro[x * 4 + 3] = 255
        }
    }
    return dst
}

// Tile-Crop mit Clamp-to-Edge
private func a63cropClamped(_ src: CVPixelBuffer, x0: Int, y0: Int, w: Int, h: Int) -> CVPixelBuffer? {
    let sw = CVPixelBufferGetWidth(src)
    let sh = CVPixelBufferGetHeight(src)
    guard let dst = a63makeBGRA(w: w, h: h) else { return nil }
    CVPixelBufferLockBaseAddress(src, .readOnly)
    CVPixelBufferLockBaseAddress(dst, [])
    defer {
        CVPixelBufferUnlockBaseAddress(dst, [])
        CVPixelBufferUnlockBaseAddress(src, .readOnly)
    }
    guard let sb = CVPixelBufferGetBaseAddress(src), let db = CVPixelBufferGetBaseAddress(dst) else { return nil }
    let ss = CVPixelBufferGetBytesPerRow(src)
    let ds = CVPixelBufferGetBytesPerRow(dst)
    let inside = (x0 >= 0 && y0 >= 0 && x0 + w <= sw && y0 + h <= sh)
    if inside {
        for y in 0..<h {
            memcpy(db.advanced(by: y * ds), sb.advanced(by: (y0 + y) * ss + x0 * 4), w * 4)
        }
        return dst
    }
    for y in 0..<h {
        let sy = max(0, min(sh - 1, y0 + y))
        let srow = sb.advanced(by: sy * ss).assumingMemoryBound(to: UInt8.self)
        let drow = db.advanced(by: y * ds).assumingMemoryBound(to: UInt8.self)
        for x in 0..<w {
            let sx = max(0, min(sw - 1, x0 + x))
            drow[x * 4] = srow[sx * 4]
            drow[x * 4 + 1] = srow[sx * 4 + 1]
            drow[x * 4 + 2] = srow[sx * 4 + 2]
            drow[x * 4 + 3] = 255
        }
    }
    return dst
}

// Kopiert ein Rechteck (rx,ry,w,h) aus BGRA src nach BGRA dst an (dx,dy), mit Clipping.
private func a63blit(_ src: CVPixelBuffer, rx: Int, ry: Int, w: Int, h: Int, dst: CVPixelBuffer, dx: Int, dy: Int) {
    let sw = CVPixelBufferGetWidth(src)
    let sh = CVPixelBufferGetHeight(src)
    let dw = CVPixelBufferGetWidth(dst)
    let dh = CVPixelBufferGetHeight(dst)
    let x0 = max(0, dx), y0 = max(0, dy)
    let x1 = min(dw, dx + w), y1 = min(dh, dy + h)
    if x1 <= x0 || y1 <= y0 { return }
    let cw = x1 - x0, ch = y1 - y0
    let srcX = rx + (x0 - dx), srcY = ry + (y0 - dy)
    if srcX < 0 || srcY < 0 || srcX + cw > sw || srcY + ch > sh { return }
    CVPixelBufferLockBaseAddress(src, .readOnly)
    CVPixelBufferLockBaseAddress(dst, [])
    defer {
        CVPixelBufferUnlockBaseAddress(dst, [])
        CVPixelBufferUnlockBaseAddress(src, .readOnly)
    }
    guard let sb = CVPixelBufferGetBaseAddress(src), let db = CVPixelBufferGetBaseAddress(dst) else { return }
    let ss = CVPixelBufferGetBytesPerRow(src)
    let ds = CVPixelBufferGetBytesPerRow(dst)
    for y in 0..<ch {
        memcpy(db.advanced(by: (y0 + y) * ds + x0 * 4), sb.advanced(by: (srcY + y) * ss + srcX * 4), cw * 4)
    }
}

private func a63timeBlock(maxN: Int, minN: Int, timeCapS: Double, _ body: (Int) throws -> Void) -> [String: Any] {
    var times: [Double] = []
    var err: String? = nil
    let tStart = CACurrentMediaTime()
    var i = 0
    while i < maxN {
        if i >= minN && CACurrentMediaTime() - tStart > timeCapS { break }
        let t0 = CACurrentMediaTime()
        do { try body(i) } catch { err = "\(error)"; break }
        times.append((CACurrentMediaTime() - t0) * 1000.0)
        i += 1
    }
    var o: [String: Any] = ["n": times.count,
                            "p50ms": a63san(a63pct(times, 0.5)),
                            "p95ms": a63san(a63pct(times, 0.95)),
                            "minMs": a63san(times.min() ?? -1.0),
                            "maxMs": a63san(times.max() ?? -1.0)]
    if let e = err { o["err"] = e }
    return o
}

private func a63featureTypeName(_ fd: MLFeatureDescription) -> String {
    if fd.type == .image { return "image" }
    if fd.type == .multiArray { return "multiArray" }
    return "type\(fd.type.rawValue)"
}

private func a63describe(_ m: MLModel) -> [String: Any] {
    var d: [String: Any] = [:]
    for (k, v) in m.modelDescription.inputDescriptionsByName {
        var e: [String: Any] = ["type": a63featureTypeName(v)]
        if let ic = v.imageConstraint { e["w"] = ic.pixelsWide; e["h"] = ic.pixelsHigh }
        if let mc = v.multiArrayConstraint { e["shape"] = mc.shape.map { $0.intValue } }
        d["in_" + k] = e
    }
    for (k, v) in m.modelDescription.outputDescriptionsByName {
        var e: [String: Any] = ["type": a63featureTypeName(v)]
        if let ic = v.imageConstraint { e["w"] = ic.pixelsWide; e["h"] = ic.pixelsHigh }
        if let mc = v.multiArrayConstraint { e["shape"] = mc.shape.map { $0.intValue } }
        d["out_" + k] = e
    }
    return d
}

private func a63devName(_ d: MLComputeDevice) -> String {
    switch d {
    case .cpu: return "cpu"
    case .gpu: return "gpu"
    case .neuralEngine: return "ane"
    default: return "other"
    }
}

private func a63computePlan(url: URL, units: MLComputeUnits) async -> [String: Any] {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = units
    do {
        let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
        switch plan.modelStructure {
        case .program(let prog):
            var counts: [String: Int] = [:]
            var sample: [[String: Any]] = []
            var total = 0
            func walk(_ block: MLModelStructure.Program.Block) {
                for op in block.operations {
                    total += 1
                    var dev = "none"
                    if let u = plan.deviceUsage(for: op) { dev = a63devName(u.preferred) }
                    counts[dev, default: 0] += 1
                    if sample.count < 24 { sample.append(["op": op.operatorName, "dev": dev]) }
                    for b in op.blocks { walk(b) }
                }
            }
            for (_, fn) in prog.functions { walk(fn.block) }
            return ["kind": "program", "totalOps": total, "byDevice": counts, "opsSample": sample]
        case .neuralNetwork(_):
            return ["kind": "neuralNetwork"]
        case .pipeline(_):
            return ["kind": "pipeline"]
        default:
            return ["kind": "unsupported"]
        }
    } catch {
        return ["err": "\(error)"]
    }
}

private func a63loadModel(_ url: URL, _ units: MLComputeUnits) throws -> (MLModel, Double) {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = units
    let t0 = CACurrentMediaTime()
    let m = try MLModel(contentsOf: url, configuration: cfg)
    return (m, (CACurrentMediaTime() - t0) * 1000.0)
}

private func a63tileIO(_ m: MLModel) -> (inName: String, outName: String, inW: Int, inH: Int)? {
    var inName: String? = nil
    var inW = 0, inH = 0
    for (k, v) in m.modelDescription.inputDescriptionsByName where v.type == .image {
        inName = k
        inW = v.imageConstraint?.pixelsWide ?? 0
        inH = v.imageConstraint?.pixelsHigh ?? 0
        break
    }
    var outName: String? = nil
    for (k, v) in m.modelDescription.outputDescriptionsByName where v.type == .image {
        outName = k
        break
    }
    guard let i = inName, let o = outName, inW > 0, inH > 0 else { return nil }
    return (i, o, inW, inH)
}

private func a63tilePredict(_ m: MLModel, inName: String, outName: String, tile: CVPixelBuffer) throws -> CVPixelBuffer? {
    let dict: [String: Any] = [inName: MLFeatureValue(pixelBuffer: tile)]
    let prov = try MLDictionaryFeatureProvider(dictionary: dict)
    let out = try m.prediction(from: prov)
    return out.featureValue(for: outName)?.imageBufferValue
}

// 128px-Tiles mit Overlap (8 px je Seite = 16 px Gesamt), inkl. Crop + Assembly.
private func a63tileFullFrame(model: MLModel, inName: String, outName: String, base: CVPixelBuffer,
                             tile: Int, overlap: Int, maxTiles: Int, timeCapS: Double) -> (res: [String: Any], outPB: CVPixelBuffer?) {
    let W = CVPixelBufferGetWidth(base)
    let H = CVPixelBufferGetHeight(base)
    let step = tile - 2 * overlap
    let nx = (W + step - 1) / step
    let ny = (H + step - 1) / step
    let OW = W * 2, OH = H * 2
    guard let dst = a63makeBGRA(w: OW, h: OH) else { return (["err": "dst alloc failed"], nil) }
    var predTimes: [Double] = []
    var prepMs = 0.0
    var pasteMs = 0.0
    var errMsg: String? = nil
    var tilesDone = 0
    var framesDone = 0
    var frameMsList: [Double] = []
    var curFrameStart = CACurrentMediaTime()
    var curFrameTiles = 0
    var stop = false
    let totalTiles = nx * ny
    while framesDone < 2 && !stop {
        for j in 0..<ny {
            for i in 0..<nx {
                if tilesDone >= maxTiles { stop = true; break }
                if tilesDone >= 6 && CACurrentMediaTime() - curFrameStart > timeCapS { stop = true; break }
                let ox = i * step
                let oy = j * step
                let t0 = CACurrentMediaTime()
                guard let tilePB = a63cropClamped(base, x0: ox - overlap, y0: oy - overlap, w: tile, h: tile) else { errMsg = "crop failed"; stop = true; break }
                prepMs += (CACurrentMediaTime() - t0) * 1000.0
                let tp0 = CACurrentMediaTime()
                var r: CVPixelBuffer? = nil
                do { r = try a63tilePredict(model, inName: inName, outName: outName, tile: tilePB) } catch { errMsg = "predict: \(error)"; stop = true; break }
                predTimes.append((CACurrentMediaTime() - tp0) * 1000.0)
                guard let rpb = r else { errMsg = "output nil"; stop = true; break }
                let tm0 = CACurrentMediaTime()
                a63blit(rpb, rx: 2 * overlap, ry: 2 * overlap, w: step * 2, h: step * 2, dst: dst, dx: ox * 2, dy: oy * 2)
                pasteMs += (CACurrentMediaTime() - tm0) * 1000.0
                tilesDone += 1
                curFrameTiles += 1
                if curFrameTiles == totalTiles {
                    frameMsList.append((CACurrentMediaTime() - curFrameStart) * 1000.0)
                    framesDone += 1
                    curFrameTiles = 0
                    curFrameStart = CACurrentMediaTime()
                }
            }
            if stop { break }
        }
    }
    var res: [String: Any] = ["nx": nx, "ny": ny, "tilesTotal": totalTiles, "tilesDone": tilesDone, "framesDone": framesDone,
                              "tile": tile, "overlapPerSide": overlap, "step": step,
                              "frameMs": a63san(a63pct(frameMsList, 0.5)), "frameMsMin": a63san(frameMsList.min() ?? -1.0),
                              "prepMs": a63san(prepMs), "pasteMs": a63san(pasteMs),
                              "predMeanMs": a63san(predTimes.isEmpty ? -1.0 : predTimes.reduce(0.0, +) / Double(predTimes.count)),
                              "predP50ms": a63san(a63pct(predTimes, 0.5)), "predP95ms": a63san(a63pct(predTimes, 0.95))]
    if let e = errMsg { res["err"] = e }
    return (res, tilesDone >= totalTiles ? dst : nil)
}

private func a63bgraToMultiArray(_ pb: CVPixelBuffer, W: Int, H: Int) -> MLMultiArray? {
    guard let arr = try? MLMultiArray(shape: [NSNumber(value: 1), NSNumber(value: 3), NSNumber(value: H), NSNumber(value: W)], dataType: .float32) else { return nil }
    let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: 3 * W * H)
    let plane = W * H
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
    let stride = CVPixelBufferGetBytesPerRow(pb)
    for y in 0..<H {
        let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self)
        let o = y * W
        for x in 0..<W {
            let b = Float(row[x * 4]) * (1.0 / 255.0)
            let g = Float(row[x * 4 + 1]) * (1.0 / 255.0)
            let r = Float(row[x * 4 + 2]) * (1.0 / 255.0)
            ptr[o + x] = r
            ptr[plane + o + x] = g
            ptr[2 * plane + o + x] = b
        }
    }
    return arr
}

private func a63multiArrayToBGRA(_ ma: MLMultiArray, W: Int, H: Int) -> CVPixelBuffer? {
    guard let dst = a63makeBGRA(w: W, h: H) else { return nil }
    let ptr = ma.dataPointer.bindMemory(to: Float.self, capacity: 3 * W * H)
    let plane = W * H
    CVPixelBufferLockBaseAddress(dst, [])
    defer { CVPixelBufferUnlockBaseAddress(dst, []) }
    guard let base = CVPixelBufferGetBaseAddress(dst) else { return nil }
    let stride = CVPixelBufferGetBytesPerRow(dst)
    for y in 0..<H {
        let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self)
        let o = y * W
        for x in 0..<W {
            let r = ptr[o + x], g = ptr[plane + o + x], b = ptr[2 * plane + o + x]
            row[x * 4] = UInt8(max(0.0, min(255.0, b * 255.0)))
            row[x * 4 + 1] = UInt8(max(0.0, min(255.0, g * 255.0)))
            row[x * 4 + 2] = UInt8(max(0.0, min(255.0, r * 255.0)))
            row[x * 4 + 3] = 255
        }
    }
    return dst
}

private func a63videoIO(_ m: MLModel) -> (inName: String, outName: String)? {
    var inName: String? = nil
    for (k, v) in m.modelDescription.inputDescriptionsByName where v.type == .multiArray {
        inName = k
        break
    }
    var outName: String? = nil
    for (k, v) in m.modelDescription.outputDescriptionsByName where v.type == .multiArray {
        outName = k
        break
    }
    guard let i = inName, let o = outName else { return nil }
    return (i, o)
}

private func a63benchVideoModel(url: URL, base: CVPixelBuffer, unitsList: [(String, MLComputeUnits)],
                               sizes: [(Int, Int, Int, Double)]) -> [String: Any] {
    // sizes: (W, H, maxN, timeCapS)
    var out: [String: Any] = [:]
    for (uname, units) in unitsList {
        do {
            let (m, loadMs) = try a63loadModel(url, units)
            var ures: [String: Any] = ["loadMs": a63san(loadMs), "desc": a63describe(m)]
            guard let io = a63videoIO(m) else { ures["err"] = "no multiarray IO"; out[uname] = ures; continue }
            for (W, H, maxN, cap) in sizes {
                var sres: [String: Any] = ["w": W, "h": H, "maxN": maxN]
                guard let inBGRA = a63resizeBGRA(base, w: W, h: H) else { sres["err"] = "resize failed"; ures["\(W)x\(H)"] = sres; continue }
                // Konvertierung BGRA -> NCHW Float32 (3 Laeufe, Median)
                var convIn: [Double] = []
                var arr: MLMultiArray? = nil
                for _ in 0..<3 {
                    let t0 = CACurrentMediaTime()
                    arr = a63bgraToMultiArray(inBGRA, W: W, H: H)
                    convIn.append((CACurrentMediaTime() - t0) * 1000.0)
                }
                guard let inArr = arr else { sres["err"] = "convIn failed"; ures["\(W)x\(H)"] = sres; continue }
                sres["convInMs"] = a63san(a63pct(convIn, 0.5))
                let fv = MLFeatureValue(multiArray: inArr)
                let pdict: [String: Any] = [io.inName: fv]
                guard let prov = try? MLDictionaryFeatureProvider(dictionary: pdict) else { sres["err"] = "provider failed"; ures["\(W)x\(H)"] = sres; continue }
                // Warm-up separat
                var warm: [Double] = []
                for _ in 0..<2 {
                    let t0 = CACurrentMediaTime()
                    do { _ = try m.prediction(from: prov) } catch { sres["warmErr"] = "\(error)"; break }
                    warm.append((CACurrentMediaTime() - t0) * 1000.0)
                }
                sres["warmupMs"] = warm.map { a63san($0) }
                let pred = a63timeBlock(maxN: maxN, minN: 4, timeCapS: cap) { _ in
                    _ = try m.prediction(from: prov)
                }
                sres["predict"] = pred
                // Letzte Vorhersage fuer Ausgabe-Konvertierung + Bilddump
                do {
                    let o = try m.prediction(from: prov)
                    if let ma = o.featureValue(for: io.outName)?.multiArrayValue {
                        let ow = ma.shape.count >= 4 ? ma.shape[3].intValue : W * 2
                        let oh = ma.shape.count >= 4 ? ma.shape[2].intValue : H * 2
                        sres["outShape"] = ma.shape.map { $0.intValue }
                        let tc0 = CACurrentMediaTime()
                        let opb = a63multiArrayToBGRA(ma, W: ow, H: oh)
                        sres["convOutMs"] = a63san((CACurrentMediaTime() - tc0) * 1000.0)
                        if let pb = opb, W == 1280 && H == 720 && uname == "cpuAndNeuralEngine" {
                            a63writeJPEG(pb, "a63_video720_sr.jpg")
                            sres["imageSaved"] = "a63_video720_sr.jpg"
                        }
                        let p50 = (pred["p50ms"] as? Double) ?? -1.0
                        let cin = (sres["convInMs"] as? Double) ?? 0.0
                        let cout = (sres["convOutMs"] as? Double) ?? 0.0
                        if p50 > 0 { sres["totalP50MsEst"] = a63san(p50 + cin + cout) }
                    } else {
                        sres["outErr"] = "no multiArray output"
                    }
                } catch { sres["outErr"] = "\(error)" }
                ures["\(W)x\(H)"] = sres
                let pn = (pred["n"] as? Int) ?? 0
                let pp50 = a63san((pred["p50ms"] as? Double) ?? -1.0)
                a63progress("video \(uname) \(W)x\(H) n=\(pn) p50=\(pp50)")
            }
            out[uname] = ures
        } catch {
            out[uname] = ["err": "\(error)"]
        }
    }
    return out
}

private func a63run(prev: CVPixelBuffer, cur: CVPixelBuffer, outW: Int, outH: Int) async -> [String: Any] {
    var out: [String: Any] = [:]
    out["probeVer"] = 1
    out["t"] = Date().timeIntervalSince1970
    out["ios"] = ProcessInfo.processInfo.operatingSystemVersionString
    out["outW"] = outW
    out["outH"] = outH
    out["thermalStart"] = ProcessInfo.processInfo.thermalState.rawValue
    out["lowPowerStart"] = ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0
    out["memStartMB"] = a63san(a63footprintMB())
    out["src"] = ["w": CVPixelBufferGetWidth(cur), "h": CVPixelBufferGetHeight(cur), "fmt": a63fourcc(CVPixelBufferGetPixelFormatType(cur))]
    a63progress("start")

    guard let base = a63sdrBase(from: cur) else {
        out["err"] = "sdr base failed"
        return out
    }
    out["baseFmt"] = a63fourcc(CVPixelBufferGetPixelFormatType(base))
    a63writeJPEG(base, "a63_in.jpg")
    a63progress("base ok mem=\(a63footprintMB())")

    let tileURL = Bundle.main.url(forResource: "PiperSR_2x", withExtension: "mlmodelc")
    let videoURL = Bundle.main.url(forResource: "PiperSR_2x_video_720p", withExtension: "mlmodelc")
    let rawURL = Bundle.main.url(forResource: "PiperSR_2x_raw", withExtension: "mlpackage")
    out["bundle"] = ["tile": tileURL?.lastPathComponent ?? "missing",
                     "video": videoURL?.lastPathComponent ?? "missing",
                     "raw": rawURL?.lastPathComponent ?? "missing"]

    let units: [(String, MLComputeUnits)] = [("cpuOnly", .cpuOnly), ("cpuAndNeuralEngine", .cpuAndNeuralEngine), ("all", .all)]

    // ---------- A63.1a: Tile-Modell PiperSR_2x (128x128 -> 256x256, Image I/O) ----------
    var tileRes: [String: Any] = [:]
    if let turl = tileURL {
        // Compute-Plan-Zuordnung (je Konfiguration)
        var plans: [String: Any] = [:]
        for (uname, u) in units {
            plans[uname] = await a63computePlan(url: turl, units: u)
        }
        tileRes["computePlan"] = plans
        a63progress("tile computePlan done")

        guard let tilePB = a63cropClamped(base, x0: 640, y0: 360, w: 128, h: 128) else { tileRes["err"] = "tile crop failed"; out["tile"] = tileRes; return out }
        var staticRes: [String: Any] = [:]
        var savedOut: CVPixelBuffer? = nil
        for (uname, u) in units {
            do {
                let (m, loadMs) = try a63loadModel(turl, u)
                var r: [String: Any] = ["loadMs": a63san(loadMs), "desc": a63describe(m)]
                guard let tio = a63tileIO(m) else { r["err"] = "no image IO"; staticRes[uname] = r; continue }
                // Warm-up separat (5)
                var warm: [Double] = []
                for _ in 0..<5 {
                    let t0 = CACurrentMediaTime()
                    _ = try? a63tilePredict(m, inName: tio.inName, outName: tio.outName, tile: tilePB)
                    warm.append((CACurrentMediaTime() - t0) * 1000.0)
                }
                r["warmupMs"] = warm.map { a63san($0) }
                let maxN = 200
                r["perTile"] = a63timeBlock(maxN: maxN, minN: 20, timeCapS: 40.0) { _ in
                    _ = try a63tilePredict(m, inName: tio.inName, outName: tio.outName, tile: tilePB)
                }
                // Vollbild-Tiling inkl. Crop/Assembly (1920x1080 -> 3840x2160), adaptiv begrenzt
                let cap = (uname == "cpuOnly") ? 10.0 : 18.0
                let ff = a63tileFullFrame(model: m, inName: tio.inName, outName: tio.outName, base: base, tile: 128, overlap: 8, maxTiles: 360, timeCapS: cap)
                r["fullFrameTiled"] = ff.res
                if uname == "cpuAndNeuralEngine", let opb = ff.outPB {
                    savedOut = opb
                    a63writeJPEG(opb, "a63_tile_sr.jpg")
                    r["imageSaved"] = "a63_tile_sr.jpg"
                }
                staticRes[uname] = r
                a63progress("tile static \(uname) ok mem=\(a63footprintMB())")
            } catch {
                staticRes[uname] = ["err": "\(error)"]
            }
        }
        tileRes["static"] = staticRes
        _ = savedOut

        // Dynamische Gewichte: .mlpackage zur Laufzeit mit MLModel.compileModel(at:) kompilieren
        if let raw = rawURL {
            var dyn: [String: Any] = [:]
            do {
                let c0 = CACurrentMediaTime()
                let compiled = try await MLModel.compileModel(at: raw)
                dyn["compileMs"] = a63san((CACurrentMediaTime() - c0) * 1000.0)
                dyn["compiledName"] = compiled.lastPathComponent
                for (uname, u) in [("cpuAndNeuralEngine", MLComputeUnits.cpuAndNeuralEngine), ("all", MLComputeUnits.all), ("cpuOnly", MLComputeUnits.cpuOnly)] {
                    do {
                        let (m, loadMs) = try a63loadModel(compiled, u)
                        var r: [String: Any] = ["loadMs": a63san(loadMs)]
                        guard let tio = a63tileIO(m) else { r["err"] = "no image IO"; dyn[uname] = r; continue }
                        for _ in 0..<5 { _ = try? a63tilePredict(m, inName: tio.inName, outName: tio.outName, tile: tilePB) }
                        r["perTile"] = a63timeBlock(maxN: 200, minN: 20, timeCapS: 30.0) { _ in
                            _ = try a63tilePredict(m, inName: tio.inName, outName: tio.outName, tile: tilePB)
                        }
                        dyn[uname] = r
                    } catch {
                        dyn[uname] = ["err": "\(error)"]
                    }
                }
            } catch {
                dyn["err"] = "compileModel: \(error)"
            }
            tileRes["dynamic"] = dyn
        } else {
            tileRes["dynamic"] = ["err": "raw mlpackage not in bundle"]
        }
    } else {
        tileRes["err"] = "PiperSR_2x.mlmodelc missing"
    }
    out["tile"] = tileRes
    out["memAfterTileMB"] = a63san(a63footprintMB())
    out["thermalAfterTile"] = ProcessInfo.processInfo.thermalState.rawValue
    a63progress("tile done mem=\(a63footprintMB())")

    // ---------- A63.1b: Full-Frame-Modell PiperSR_2x_video_720p (MultiArray) ----------
    if let vurl = videoURL {
        var vres: [String: Any] = [:]
        let p0 = await a63computePlan(url: vurl, units: .cpuAndNeuralEngine)
        vres["computePlan_cpuAndNeuralEngine"] = p0
        // (360p: max 80 Laeufe, 480p: max 40, 720p: max 12; Zeitdeckel 18 s je Groesse/Konfiguration)
        vres["bench"] = a63benchVideoModel(url: vurl, base: base, unitsList: units,
                                           sizes: [(640, 360, 80, 18.0), (854, 480, 40, 18.0), (1280, 720, 12, 18.0)])
        out["video720"] = vres
    } else {
        out["video720"] = ["err": "PiperSR_2x_video_720p.mlmodelc missing"]
    }

    out["memEndMB"] = a63san(a63footprintMB())
    out["thermalEnd"] = ProcessInfo.processInfo.thermalState.rawValue
    out["lowPowerEnd"] = ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0
    out["done"] = Date().timeIntervalSince1970
    a63progress("done mem=\(a63footprintMB())")
    return out
}

private func a63writeJSON(_ obj: [String: Any]) {
    guard let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
    let url = dir.appendingPathComponent("a63_probe.json")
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

private func a63launch(prev: CVPixelBuffer, cur: CVPixelBuffer, outW: Int, outH: Int) {
    Task.detached(priority: .utility) {
        let res = await a63run(prev: prev, cur: cur, outW: outW, outH: outH)
        a63writeJSON(res)
    }
}

@_cdecl("PXA63ProbeRun")
public func PXA63ProbeRun(_ prevPB: CVPixelBuffer, _ curPB: CVPixelBuffer, _ outW: Int32, _ outH: Int32) {
    a63launch(prev: prevPB, cur: curPB, outW: Int(outW), outH: Int(outH))
}
