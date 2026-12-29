import Foundation
import Vision
import CoreVideo
import CoreImage
import CoreML
import QuartzCore
import Accelerate // 6403: vImage-Konvertierungen

// 6396: Apple Vision Dense Optical Flow (iOS 18+).
// pixelBuffer ist erst in der iOS-27-SDK deklariert; der CI-Runner kennt sie
// nicht. Deshalb: flow(at:)-Sampling auf 96x54-Grid -> eigener RGBA32Float-Buffer.
@available(iOS 18.0, *)
public final class VisionFlowTracker {
    private var request: TrackOpticalFlowRequest?
    private var outBuffer: CVPixelBuffer?
    public private(set) var chosenFormat: OSType = 0
    private let gridW = 96
    private let gridH = 54

    public init() {}

    private func makeBuffer() -> CVPixelBuffer? {
        if let b = outBuffer { return b }
        var attrs: [String: Any] = [
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        ]
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, gridW, gridH, kCVPixelFormatType_128RGBAFloat, attrs as CFDictionary, &pb)
        guard status == kCVReturnSuccess, let pb else { return nil }
        outBuffer = pb
        chosenFormat = kCVPixelFormatType_128RGBAFloat
        return pb
    }

    public func flow(from pixelBuffer: CVPixelBuffer, accuracy: Int) -> CVPixelBuffer? {
        if request == nil {
            let req = TrackOpticalFlowRequest()
            if let nf = req.supportedOutputPixelFormatTypes.first(where: { $0 == kCVPixelFormatType_TwoComponent32Float }) {
                req.outputPixelFormatType = nf
            } else if let nf = req.supportedOutputPixelFormatTypes.first(where: { $0 == kCVPixelFormatType_128RGBAFloat }) {
                req.outputPixelFormatType = nf
            }
            req.computationAccuracy = accuracy == 3 ? .veryHigh : accuracy == 2 ? .high : accuracy == 1 ? .medium : .low
            request = req
            _ = makeBuffer()
        }
        guard let req = request, let out = makeBuffer() else { return nil }
        var ok = false
        let sem = DispatchSemaphore(value: 0)
        Task {
            do {
                if let obs = try await req.perform(on: pixelBuffer) { // 6447
                    CVPixelBufferLockBaseAddress(out, [])
                    let base = CVPixelBufferGetBaseAddressOfPlane(out, 0)!
                    let stride = CVPixelBufferGetBytesPerRow(out)
                    var p = base.assumingMemoryBound(to: Float.self)
                    for gy in 0..<gridH {
                        let ny = 1.0 - (Float(gy) + 0.5) / Float(gridH)
                        var row = p
                        for gx in 0..<gridW {
                            let nx = (Float(gx) + 0.5) / Float(gridW)
                            let f = obs.flow(at: NormalizedPoint(x: CGFloat(nx), y: CGFloat(ny)))
                            row[0] = f.0
                            row[1] = f.1 // 6499: flow(at:)-Vektor ist bereits Screen-y-down (cur->prev wie MetalFX); 6415-Negation spiegelte X/Y falsch
                            row[2] = 0
                            row[3] = 1
                            row = row.advanced(by: 4)
                        }
                        p = p.advanced(by: stride / MemoryLayout<Float>.size)
                    }
                    CVPixelBufferUnlockBaseAddress(out, [])
                    ok = true
                }
            } catch {
                ok = false
            }
            sem.signal()
        }
        sem.wait()
        return ok ? out : nil
    }
}

private var sharedVisionBridge: VisionFlowBridge?

@_cdecl("PXVisionSubmit")
public func PXVisionSubmit(_ src: CVPixelBuffer, _ acc: Int32, _ frameNo: Int32) { // 6451
    if #available(iOS 18.0, *) {
        if sharedVisionBridge == nil { sharedVisionBridge = VisionFlowBridge() }
        sharedVisionBridge?.submit(src, accuracy: Int(acc), frameNo: Int(frameNo)) // 6451
    }
}

@_cdecl("PXVisionSnapshotRetain") // A57.1: atomarer Snapshot (PixelBuffer +1 retained, divisor, generation, frameNo, valid); Max-Age anhand frameNo
public func PXVisionSnapshotRetain(_ divisor: UnsafeMutablePointer<UInt64>?, _ generation: UnsafeMutablePointer<UInt64>?, _ frameNo: UnsafeMutablePointer<Int32>?, _ valid: UnsafeMutablePointer<Int32>?, _ currentFrameNo: Int32, _ maxAgeFrames: Int32) -> UnsafeMutableRawPointer? {
    if #available(iOS 18.0, *), let bridge = sharedVisionBridge {
        return bridge.snapshotRetained(divisor: divisor, generation: generation, frameNo: frameNo, valid: valid, currentFrameNo: currentFrameNo, maxAgeFrames: maxAgeFrames)
    }
    valid?.pointee = 0
    return nil
}

@_cdecl("PXVisionInvalidateSession") // A57.1: Bridge-Session bei Vision-Deaktivierung invalidieren (nur Zustandsuebergang)
public func PXVisionInvalidateSession() {
    if #available(iOS 18.0, *), let bridge = sharedVisionBridge {
        bridge.invalidateSession()
    }
}

@_cdecl("PXVisionOK")
public func PXVisionOK() -> Int32 {
    if #available(iOS 18.0, *), let bridge = sharedVisionBridge { return bridge.currentOK() ? 1 : 0 }
    return 0
}

@_cdecl("PXVisionFmt")
public func PXVisionFmt() -> UInt32 {
    if #available(iOS 18.0, *), let bridge = sharedVisionBridge { return bridge.currentFormat() }
    return 0
}

// 6398: PiperSR (ANE-SR) als Detail-Quelle. Async, busy-skip, Divisor wie Vision.
public final class PiperSRBridge {
    private var model: MLModel?
    private var queue = DispatchQueue(label: "px.pipersr", qos: .userInitiated)
    private var busy = false
    private var gen: UInt64 = 0
    private var lastGen: UInt64 = 0
    public var latestPixelBuffer: CVPixelBuffer?
    public var latestDivisor: UInt64 = 1
    public var latestGen: UInt64 = 0 // 6526 monotone Generation fuer HP-Map-Cache
    public var ok: Bool = false
    public var lastMs: Double = 0
    public var inW = 0
    public var inH = 0
    public var isBusy: Bool { busy } // 6482 Single-Flight-Abfrage
    private var inName = ""
    private var outName = ""

    public func ensureLoaded() { _ = loadModel() }

    private func loadModel() -> MLModel? {
        if let model { return model }
        // 6398fix: Xcode kompiliert .mlpackage zu .mlmodelc im Bundle -> zuerst mlmodelc suchen
        var url = Bundle.main.url(forResource: "PiperSR_2x_video_720p", withExtension: "mlmodelc")
        if url == nil { url = Bundle.main.url(forResource: "PiperSR_2x_video_720p", withExtension: "mlpackage") }
        guard let url else {
            UserDefaults.standard.set("url-nil", forKey: "px.piperErr")
            return nil
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        let m: MLModel
        do {
            m = try MLModel(contentsOf: url, configuration: cfg)
        } catch {
            UserDefaults.standard.set("\(error)", forKey: "px.piperErr")
            return nil
        }
        let desc = m.modelDescription
        for (name, fdesc) in desc.inputDescriptionsByName where fdesc.type == .image {
            inName = name
            inW = fdesc.imageConstraint?.pixelsWide ?? 1280
            inH = fdesc.imageConstraint?.pixelsHigh ?? 720
            break
        }
        if inName.isEmpty {
            for (name, fdesc) in desc.inputDescriptionsByName {
                if let mc = fdesc.multiArrayConstraint, mc.shape.count >= 4 {
                    inName = name
                    inH = mc.shape[2].intValue
                    inW = mc.shape[3].intValue
                    break
                }
            }
        }
        if inName.isEmpty, let firstIn = desc.inputDescriptionsByName.keys.first {
            inName = firstIn
            inW = 1280
            inH = 720
        }
        for (name, fdesc) in desc.outputDescriptionsByName where fdesc.type == .image {
            outName = name
            break
        }
        if outName.isEmpty, let firstOut = desc.outputDescriptionsByName.keys.first {
            outName = firstOut
        }
        model = m
        var specParts: [String] = []
        for (name, fd) in desc.inputDescriptionsByName {
            var s = "I:\(name):\(fd.type)"
            if let ic = fd.imageConstraint { s += ":\(ic.pixelsWide)x\(ic.pixelsHigh)" }
            if let mc = fd.multiArrayConstraint { s += ":arr\(mc.shape) \(mc.dataType.rawValue)" }
            specParts.append(s)
        }
        for (name, fd) in desc.outputDescriptionsByName {
            var s = "O:\(name):\(fd.type)"
            if let ic = fd.imageConstraint { s += ":\(ic.pixelsWide)x\(ic.pixelsHigh)" }
            if let mc = fd.multiArrayConstraint { s += ":arr\(mc.shape) \(mc.dataType.rawValue)" }
            specParts.append(s)
        }
        UserDefaults.standard.set(specParts.joined(separator: " | "), forKey: "px.piperSpec")
        UserDefaults.standard.set("in=\(inW)x\(inH) name=\(inName) out=\(outName)", forKey: "px.piperErr")
        return m
    }

    public func submit(_ pixelBuffer: CVPixelBuffer) {
        guard !busy else { return }
        busy = true
        gen &+= 1
        let myGen = gen
        queue.async { [weak self] in
            guard let self else { return }
            defer {
                DispatchQueue.main.async { self.busy = false }
            }
            guard let m = self.loadModel() else { return }
            let t0 = Date()
            // 6398fix6: Tensor-Modell (NCHW Float32) - BGRA-Buffer -> MLMultiArray
            let arr: MLMultiArray
            do {
                arr = try MLMultiArray(shape: [1, 3, NSNumber(value: inH), NSNumber(value: inW)], dataType: .float32)
            } catch {
                UserDefaults.standard.set("arr:\(error.localizedDescription)", forKey: "px.piperErr")
                return
            }
            CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
            guard let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else { return }
            let srcW = CVPixelBufferGetWidth(pixelBuffer)
            let srcH = CVPixelBufferGetHeight(pixelBuffer)
            let stride = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
            let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: inW * inH * 3)
            let plane = inW * inH
            let convOK = false // 6403fix: vImage-Namen existieren in dieser SDK nicht -> Schleife
            if !convOK {
                for y in 0..<min(inH, srcH) {
                    let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self)
                    for x in 0..<min(inW, srcW) {
                        let o = y * inW + x
                        ptr[o] = Float(row[x * 4 + 2]) / 255.0
                        ptr[plane + o] = Float(row[x * 4 + 1]) / 255.0
                        ptr[2 * plane + o] = Float(row[x * 4 + 0]) / 255.0
                    }
                }
            }
            UserDefaults.standard.set(Date().timeIntervalSince(t0) * 1000.0, forKey: "px.piperMsIn") // 6403
            let tPred0 = Date()
            let fv = MLFeatureValue(multiArray: arr)
            let provider: MLDictionaryFeatureProvider
            do {
                provider = try MLDictionaryFeatureProvider(dictionary: [inName: fv])
            } catch {
                UserDefaults.standard.set("prov:\(error.localizedDescription)", forKey: "px.piperErr")
                return
            }
            let out: MLFeatureProvider
            do {
                out = try m.prediction(from: provider)
            } catch {
                UserDefaults.standard.set("pred:\(error.localizedDescription)", forKey: "px.piperErr")
                return
            }
            UserDefaults.standard.set(Date().timeIntervalSince(tPred0) * 1000.0, forKey: "px.piperMsPred") // 6403
            let tOut0 = Date()
            // Output: MultiArray CHW -> BGRA-CVPixelBuffer (6403: vImage)
            var pb: CVPixelBuffer? = nil
            if let ma = out.featureValue(for: outName)?.multiArrayValue {
                let shape = ma.shape.map { $0.intValue }
                if shape.count >= 4 {
                    let oh = shape[2], ow = shape[3]
                    var attrs: [String: Any] = [kCVPixelBufferMetalCompatibilityKey as String: true, kCVPixelBufferIOSurfacePropertiesKey as String: [:]]
                    var obuf: CVPixelBuffer?
                    if CVPixelBufferCreate(kCFAllocatorDefault, ow, oh, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &obuf) == kCVReturnSuccess, let obuf {
                        CVPixelBufferLockBaseAddress(obuf, [])
                        if let obase = CVPixelBufferGetBaseAddressOfPlane(obuf, 0) {
                            let ostride = CVPixelBufferGetBytesPerRowOfPlane(obuf, 0)
                            let srcPtr = ma.dataPointer.bindMemory(to: Float.self, capacity: ow * oh * 3)
                            let oplane = ow * oh
                            let convOK2 = false // 6403fix: s.o.
                            if !convOK2 {
                                for y in 0..<oh {
                                    let orow = obase.advanced(by: y * ostride).assumingMemoryBound(to: UInt8.self)
                                    for x in 0..<ow {
                                        let o = y * ow + x
                                        orow[x * 4 + 0] = UInt8(max(0, min(255, srcPtr[2 * oplane + o] * 255.0)))
                                        orow[x * 4 + 1] = UInt8(max(0, min(255, srcPtr[oplane + o] * 255.0)))
                                        orow[x * 4 + 2] = UInt8(max(0, min(255, srcPtr[o] * 255.0)))
                                        orow[x * 4 + 3] = 255
                                    }
                                }
                            }
                        }
                        CVPixelBufferUnlockBaseAddress(obuf, [])
                        pb = obuf
                    }
                }
            }
            UserDefaults.standard.set(Date().timeIntervalSince(tOut0) * 1000.0, forKey: "px.piperMsOut") // 6403
            self.lastMs = Date().timeIntervalSince(t0) * 1000.0
            DispatchQueue.main.async {
                if let pb {
                    self.latestPixelBuffer = pb
                    let div = self.lastGen == 0 ? 1 : max(1, myGen &- self.lastGen)
                    self.latestDivisor = div
                    self.lastGen = myGen
                    self.latestGen = myGen // 6526
                    self.ok = true
                }
            }
        }
    }
}

private var sharedPiperBridge: PiperSRBridge?

@_cdecl("PXPiperSubmit")
public func PXPiperSubmit(_ src: CVPixelBuffer) {
    if sharedPiperBridge == nil { sharedPiperBridge = PiperSRBridge() }
    sharedPiperBridge?.submit(src)
}

@_cdecl("PXPiperLatest")
public func PXPiperLatest() -> CVPixelBuffer? { sharedPiperBridge?.latestPixelBuffer }

@_cdecl("PXPiperDivisor")
public func PXPiperDivisor() -> UInt64 { sharedPiperBridge?.latestDivisor ?? 1 }

@_cdecl("PXPiperGen") // 6526
public func PXPiperGen() -> UInt64 { sharedPiperBridge?.latestGen ?? 0 }

@_cdecl("PXPiperOK")
public func PXPiperOK() -> Int32 { (sharedPiperBridge?.ok ?? false) ? 1 : 0 }

@_cdecl("PXPiperMs")
public func PXPiperMs() -> Double { sharedPiperBridge?.lastMs ?? 0 }

@_cdecl("PXPiperBusy") // 6482
public func PXPiperBusy() -> Int32 { (sharedPiperBridge?.isBusy ?? false) ? 1 : 0 }

@_cdecl("PXPiperInW")
public func PXPiperInW() -> Int32 {
    if sharedPiperBridge == nil { sharedPiperBridge = PiperSRBridge() }
    sharedPiperBridge?.ensureLoaded()
    return Int32(sharedPiperBridge?.inW ?? 0)
}

@_cdecl("PXPiperInH")
public func PXPiperInH() -> Int32 {
    if sharedPiperBridge == nil { sharedPiperBridge = PiperSRBridge() }
    sharedPiperBridge?.ensureLoaded()
    return Int32(sharedPiperBridge?.inH ?? 0)
}

// 6396fix8: C-Bridge statt NSClassFromString-Raten

@available(iOS 18.0, *)
@objc public final class VisionFlowBridge: NSObject {
    private var tracker: VisionFlowTracker?
    private var queue = DispatchQueue(label: "px.visionflow", qos: .userInitiated)
    private var busy = false
    private var lastCompletedFrameNo: Int? = nil // 6451
    private var gen: UInt64 = 0
    private var session: UInt64 = 0 // A57.1: Epoche gegen Ergebnisse aus einer alten Aktivierungsphase
    // A57: gemeinsamer Lock fuer Publizieren (main) und Snapshot (Render-Queue) -> keine zerrissenen Einzelabfragen mehr
    private let stateLock = NSLock()
    private var latestPixelBuffer: CVPixelBuffer?
    private var latestDivisor: UInt64 = 1
    private var latestGen: UInt64 = 0
    private var latestFrameNo: Int32 = 0
    private var chosenFormat: OSType = 0
    private var ok: Bool = false

    @objc public func submit(_ pixelBuffer: CVPixelBuffer, accuracy: Int, frameNo: Int) { // 6451
        stateLock.lock()
        guard !busy else { stateLock.unlock(); return } // busy-verworfener Submit invalidiert nichts
        busy = true
        gen &+= 1
        let myGen = gen
        let mySession = session
        stateLock.unlock()
        queue.async { [weak self] in
            guard let self else { return }
            if self.tracker == nil { self.tracker = VisionFlowTracker() }
            let pb = self.tracker?.flow(from: pixelBuffer, accuracy: accuracy)
            let fmt = self.tracker?.chosenFormat ?? 0
            DispatchQueue.main.async {
                var oldPB: CVPixelBuffer? = nil
                self.stateLock.lock()
                if self.session == mySession {
                    oldPB = self.latestPixelBuffer
                    if let pb {
                        self.latestPixelBuffer = pb
                        let div: UInt64 = self.lastCompletedFrameNo.map { UInt64(max(1, frameNo - $0)) } ?? 1 // 6451 Frame-Abstand statt Gen-Abstand
                        self.latestDivisor = div
                        self.lastCompletedFrameNo = frameNo
                        self.latestGen = myGen
                        self.latestFrameNo = Int32(frameNo)
                        self.chosenFormat = fmt
                        self.ok = true
                    } else {
                        // A57.1: abgeschlossener, fehlgeschlagener Request invalidiert den zuletzt publizierten Flow (kein unbegrenztes Reuse)
                        self.latestPixelBuffer = nil
                        self.latestGen = myGen
                        self.latestFrameNo = Int32(frameNo)
                        self.latestDivisor = 1
                        self.chosenFormat = fmt
                        self.ok = false
                    }
                } // else: Ergebnis einer alten Session -> verwerfen, nichts publizieren
                self.busy = false
                self.stateLock.unlock()
                _ = oldPB // ARC gibt den alten Buffer ausserhalb des Locks frei
            }
        }
    }

    // A57.1: ein Atomarer Snapshot; liefert +1 retained PixelBuffer (Unmanaged.passRetained) oder nil.
    // maxAgeFrames: maximale Gueltigkeitsdauer anhand der Render-Frame-Nummer (frameNo); negative/zu alte Ergebnisse sind ungueltig.
    public func snapshotRetained(divisor: UnsafeMutablePointer<UInt64>?, generation: UnsafeMutablePointer<UInt64>?, frameNo: UnsafeMutablePointer<Int32>?, valid: UnsafeMutablePointer<Int32>?, currentFrameNo: Int32, maxAgeFrames: Int32) -> UnsafeMutableRawPointer? {
        stateLock.lock()
        divisor?.pointee = latestDivisor
        generation?.pointee = latestGen
        frameNo?.pointee = latestFrameNo
        if ok, latestGen != 0, let pb = latestPixelBuffer {
            let age = Int64(currentFrameNo) - Int64(latestFrameNo)
            if maxAgeFrames > 0, age >= 0, age <= Int64(maxAgeFrames) {
                valid?.pointee = 1
                let raw = Unmanaged.passRetained(pb).toOpaque()
                stateLock.unlock()
                return raw
            }
        }
        valid?.pointee = 0
        stateLock.unlock()
        return nil
    }

    // A57.1: Session wechseln und letzten Flow verwerfen; ein laufender Request einer alten Session wird beim Abschluss verworfen.
    public func invalidateSession() {
        stateLock.lock()
        session &+= 1
        let oldPB = latestPixelBuffer
        latestPixelBuffer = nil
        latestGen = 0
        latestDivisor = 1
        latestFrameNo = 0
        chosenFormat = 0
        ok = false
        lastCompletedFrameNo = nil
        stateLock.unlock()
        _ = oldPB // Freigabe ausserhalb des Locks
    }

    public func currentOK() -> Bool {
        stateLock.lock(); defer { stateLock.unlock() }
        return ok
    }

    public func currentFormat() -> OSType {
        stateLock.lock(); defer { stateLock.unlock() }
        return chosenFormat
    }
}

// IQ-072 (6730): Layered 3D Diorama - Vision-Instanzmaske (ohne Kamera/ARKit).
// 6738: kombiniert Foreground-Instanzmaske + Person-Instanzmaske (mehrere Objekte/Personen),
// persistente Slots (Overlap/Naehe-Matching), TTL-Hold gegen Flackern, weiches Alpha bleibt erhalten.
final class ForegroundMaskBridge {
    private struct Cand {
        var src: Int      // 0 = foreground instance, 1 = person instance
        var rawId: Int
        var area: Int
        var cx: Float
        var cy: Float
    }
    private let queue = DispatchQueue(label: "px.fgmask", qos: .userInitiated)
    private let stateLock = NSLock()
    private var busy = false
    private var gen: UInt64 = 0
    private var session: UInt64 = 0
    private var latestId: CVPixelBuffer? = nil
    private var latestAlpha: CVPixelBuffer? = nil
    private var latestGen: UInt64 = 0
    private var latestFrameNo: Int32 = 0
    private var latestCount: Int32 = 0
    private var latestAreas = [Float](repeating: 0, count: 4)
    private var latestMs: Float = 0
    private var latestAgeT: Double = 0
    private var latestOk = false
    private var latestRawFmt: UInt32 = 0
    private var latestRawW: Int32 = 0
    private var latestRawH: Int32 = 0
    private var cntErr = 0
    private var cntNil = 0
    private var cntEmpty = 0
    private var cntObs = 0
    private var cntPerson = 0
    private var lastUnique = 0
    private var lastScaledW = 0
    private var lastScaledH = 0
    private var lastScaledFmt: UInt32 = 0
    // Slot-Tracking (nur auf queue)
    private let N = 960 * 540
    private let holdTTL = 2
    private var updateIdx = 0
    private var prevId = [UInt8](repeating: 0, count: 960 * 540)
    private var prevAlpha = [UInt8](repeating: 0, count: 960 * 540)
    private var slotCx = [Float](repeating: 0, count: 4)
    private var slotCy = [Float](repeating: 0, count: 4)
    private var slotArea = [Float](repeating: 0, count: 4)
    private var slotLastSeen = [Int](repeating: -1000, count: 4)

    private func makePB(width: Int, height: Int) -> CVPixelBuffer? {
        let attrs: [String: Any] = [
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        ]
        var pb: CVPixelBuffer?
        let st = CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_OneComponent8, attrs as CFDictionary, &pb)
        return (st == kCVReturnSuccess) ? pb : nil
    }

    private func writePB(_ pb: CVPixelBuffer, bytes: [UInt8], w: Int, h: Int) {
        CVPixelBufferLockBaseAddress(pb, [])
        if let base = CVPixelBufferGetBaseAddress(pb) {
            let bpr = CVPixelBufferGetBytesPerRow(pb)
            bytes.withUnsafeBytes { raw in
                if let src = raw.baseAddress {
                    for y in 0..<h {
                        memcpy(base.advanced(by: y * bpr), src.advanced(by: y * w), w)
                    }
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])
    }

    private func readNormalized(_ pb: CVPixelBuffer, dst: inout [UInt8], outW: Int, outH: Int, isID: Bool) -> Bool {
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let supported = (fmt == kCVPixelFormatType_OneComponent8) ||
                        (fmt == kCVPixelFormatType_OneComponent32Float) ||
                        (fmt == kCVPixelFormatType_32BGRA) ||
                        (fmt == kCVPixelFormatType_32ARGB)
        if !supported { return false }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        if w <= 0 || h <= 0 { return false }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return false }
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        dst.withUnsafeMutableBufferPointer { out in
            guard let outBase = out.baseAddress else { return }
            for y in 0..<outH {
                let sy = min(h - 1, y * h / outH)
                let row = base.advanced(by: sy * bpr)
                let outRow = outBase.advanced(by: y * outW)
                for x in 0..<outW {
                    let sx = min(w - 1, x * w / outW)
                    var v = 0
                    if fmt == kCVPixelFormatType_OneComponent8 {
                        v = Int(row.assumingMemoryBound(to: UInt8.self)[sx])
                    } else if fmt == kCVPixelFormatType_OneComponent32Float {
                        let f = row.assumingMemoryBound(to: Float.self)[sx]
                        if isID { v = Int(f.rounded()) } else { v = Int((max(0.0, min(1.0, f)) * 255.0).rounded()) }
                    } else if fmt == kCVPixelFormatType_32BGRA {
                        let p = row.assumingMemoryBound(to: UInt8.self)
                        v = Int(p[sx * 4 + 2])
                    } else if fmt == kCVPixelFormatType_32ARGB {
                        let p = row.assumingMemoryBound(to: UInt8.self)
                        v = Int(p[sx * 4 + 1])
                    }
                    outRow[x] = UInt8(max(0, min(255, v)))
                }
            }
        }
        return true
    }

    private func collect(_ raw: [UInt8], src: Int, minPx: Int) -> [Cand] {
        var cnt = [Int](repeating: 0, count: 256)
        var sx = [Int](repeating: 0, count: 256)
        var sy = [Int](repeating: 0, count: 256)
        raw.withUnsafeBufferPointer { buf in
            if let p = buf.baseAddress {
                for y in 0..<540 {
                    let base = y * 960
                    for x in 0..<960 {
                        let v = Int(p[base + x])
                        if v != 0 { cnt[v] += 1; sx[v] += x; sy[v] += y }
                    }
                }
            }
        }
        var out: [Cand] = []
        for id in 1..<256 where cnt[id] >= minPx {
            let c = cnt[id]
            out.append(Cand(src: src, rawId: id, area: c,
                            cx: (Float(sx[id]) / Float(c) + 0.5) / 960.0,
                            cy: (Float(sy[id]) / Float(c) + 0.5) / 540.0))
        }
        return out
    }

    private func resetSlots() {
        for i in 0..<N { prevId[i] = 0; prevAlpha[i] = 0 }
        for s in 0..<4 { slotCx[s] = 0; slotCy[s] = 0; slotArea[s] = 0; slotLastSeen[s] = -1000 }
    }

    func submit(_ pixelBuffer: CVPixelBuffer, frameNo: Int32, maxInstances: Int) {
        stateLock.lock()
        if busy { stateLock.unlock(); return }
        busy = true
        gen &+= 1
        let myGen = gen
        let mySession = session
        let maxInst = max(1, min(4, maxInstances))
        stateLock.unlock()

        queue.async { [weak self] in
            guard let self else { return }
            let t0 = CACurrentMediaTime()
            let w = 960, h = 540, n = 960 * 540
            let minPx = max(1, Int(Double(n) * 0.003))
            var outId: CVPixelBuffer? = nil
            var outAlpha: CVPixelBuffer? = nil
            var count = 0
            var areas = [Float](repeating: 0, count: 4)
            var ok = false
            var publish = false
            var kind = 0 // 1=objects, 2=personInstances, 3=valid empty, 4=results nil, 5=error
            var unique = 0
            var rawFmt: UInt32 = 0
            var rawW = 0
            var rawH = 0
            var scaledW = 0
            var scaledH = 0
            var scaledFmt: UInt32 = 0
            do {
                let fgReq = VNGenerateForegroundInstanceMaskRequest()
                let pReq = VNGeneratePersonInstanceMaskRequest()
                let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
                try handler.perform([fgReq, pReq])
                let fgResults = fgReq.results
                let pResults = pReq.results
                if fgResults == nil && pResults == nil {
                    kind = 4
                    publish = false
                } else {
                    self.updateIdx += 1
                    var fgRaw = [UInt8](repeating: 0, count: n)
                    var pRaw = [UInt8](repeating: 0, count: n)
                    var fgObs: VNInstanceMaskObservation? = nil
                    var pObs: VNInstanceMaskObservation? = nil
                    if let rr = fgResults, !rr.isEmpty { fgObs = rr.first }
                    if let rr = pResults, !rr.isEmpty { pObs = rr.first }
                    if let o = fgObs {
                        let m = o.instanceMask
                        rawFmt = CVPixelBufferGetPixelFormatType(m); rawW = CVPixelBufferGetWidth(m); rawH = CVPixelBufferGetHeight(m)
                        _ = self.readNormalized(m, dst: &fgRaw, outW: w, outH: h, isID: true)
                    }
                    if let o = pObs {
                        let m = o.instanceMask
                        if rawFmt == 0 { rawFmt = CVPixelBufferGetPixelFormatType(m); rawW = CVPixelBufferGetWidth(m); rawH = CVPixelBufferGetHeight(m) }
                        _ = self.readNormalized(m, dst: &pRaw, outW: w, outH: h, isID: true)
                    }
                    let fgC = self.collect(fgRaw, src: 0, minPx: minPx)
                    let pC = self.collect(pRaw, src: 1, minPx: minPx)
                    // Person-Kandidaten zuerst; Foreground-Kandidaten, die eine Person duplizieren, verwerfen.
                    var fFiltered: [Cand] = []
                    for f in fgC {
                        var dup = false
                        for p in pC {
                            let dx = p.cx - f.cx; let dy = p.cy - f.cy
                            let ratio = Float(f.area) / Float(max(p.area, 1))
                            if dx * dx + dy * dy < 0.05 * 0.05 && ratio > 0.3 && ratio < 3.3 { dup = true; break }
                        }
                        if !dup { fFiltered.append(f) }
                    }
                    let all = (pC + fFiltered).sorted { $0.area > $1.area }
                    let selected = Array(all.prefix(maxInst))
                    var claimed = [Bool](repeating: false, count: 4)
                    var fgMap = [UInt8](repeating: 0, count: 256)
                    var pMap = [UInt8](repeating: 0, count: 256)
                    var fgSel = IndexSet()
                    var pSel = IndexSet()
                    for c in selected {
                        var best = -1
                        var bestD = Float(1e9)
                        for s in 0..<4 where !claimed[s] && self.slotArea[s] > 0.0001 {
                            let dx = c.cx - self.slotCx[s]; let dy = c.cy - self.slotCy[s]
                            let d = sqrt(dx * dx + dy * dy)
                            let ratio = (Float(c.area) / Float(n)) / max(self.slotArea[s], 0.0001)
                            if d < 0.25 && ratio > 0.3 && ratio < 3.3 && d < bestD { bestD = d; best = s }
                        }
                        if best < 0 {
                            for s in 0..<4 where !claimed[s] {
                                if best < 0 || self.slotLastSeen[s] < self.slotLastSeen[best] { best = s }
                            }
                        }
                        if best >= 0 {
                            claimed[best] = true
                            self.slotCx[best] = c.cx; self.slotCy[best] = c.cy
                            self.slotArea[best] = Float(c.area) / Float(n)
                            self.slotLastSeen[best] = self.updateIdx
                            if c.rawId < 256 {
                                if c.src == 1 { pMap[c.rawId] = UInt8(best + 1); pSel.insert(c.rawId) }
                                else { fgMap[c.rawId] = UInt8(best + 1); fgSel.insert(c.rawId) }
                            }
                        }
                    }
                    var alphaFg = [UInt8](repeating: 0, count: n)
                    var alphaP = [UInt8](repeating: 0, count: n)
                    if let o = fgObs, !fgSel.isEmpty {
                        let upb = try o.generateScaledMaskForImage(forInstances: fgSel, from: handler)
                        scaledFmt = CVPixelBufferGetPixelFormatType(upb); scaledW = CVPixelBufferGetWidth(upb); scaledH = CVPixelBufferGetHeight(upb)
                        _ = self.readNormalized(upb, dst: &alphaFg, outW: w, outH: h, isID: false)
                    }
                    if let o = pObs, !pSel.isEmpty {
                        let upb = try o.generateScaledMaskForImage(forInstances: pSel, from: handler)
                        if scaledW == 0 { scaledFmt = CVPixelBufferGetPixelFormatType(upb); scaledW = CVPixelBufferGetWidth(upb); scaledH = CVPixelBufferGetHeight(upb) }
                        _ = self.readNormalized(upb, dst: &alphaP, outW: w, outH: h, isID: false)
                    }
                    var idOut = [UInt8](repeating: 0, count: n)
                    var alphaOut = [UInt8](repeating: 0, count: n)
                    var any = false
                    for i in 0..<n {
                        let sp = pMap[Int(pRaw[i])]
                        let sf = fgMap[Int(fgRaw[i])]
                        let slot = (sp != 0) ? sp : sf
                        if slot != 0 {
                            idOut[i] = slot
                            let ap = (sp != 0) ? alphaP[i] : 0
                            let af = (sf != 0) ? alphaFg[i] : 0
                            alphaOut[i] = max(ap, af)
                            any = true
                        } else {
                            alphaOut[i] = max(alphaP[i], alphaFg[i])
                        }
                    }
                    // TTL-Hold: kurzzeitig nicht erkannte Slots bleiben fuer holdTTL Updates stehen (kein Flackern).
                    var held = [Bool](repeating: false, count: 5)
                    for s in 0..<4 where !claimed[s] {
                        let age = self.updateIdx - self.slotLastSeen[s]
                        if self.slotArea[s] > 0.0001 && age <= self.holdTTL { held[s + 1] = true }
                        else if age > 8 { self.slotArea[s] = 0; self.slotCx[s] = 0; self.slotCy[s] = 0 }
                    }
                    if held[1] || held[2] || held[3] || held[4] {
                        for i in 0..<n where idOut[i] == 0 {
                            let pv = Int(self.prevId[i])
                            if pv >= 1 && pv <= 4 && held[pv] {
                                idOut[i] = UInt8(pv)
                                if self.prevAlpha[i] > alphaOut[i] { alphaOut[i] = self.prevAlpha[i] }
                            }
                        }
                    }
                    any = idOut.contains { $0 != 0 }
                    if any {
                        var cnt = [Int](repeating: 0, count: 4)
                        for v in idOut where v >= 1 && v <= 4 { cnt[Int(v) - 1] += 1 }
                        var active = 0
                        for s in 0..<4 {
                            areas[s] = Float(cnt[s]) / Float(n)
                            if areas[s] >= 0.003 { active += 1 }
                        }
                        if active > 0, let idPB = self.makePB(width: w, height: h), let alphaPB = self.makePB(width: w, height: h) {
                            self.writePB(idPB, bytes: idOut, w: w, h: h)
                            self.writePB(alphaPB, bytes: alphaOut, w: w, h: h)
                            self.prevId = idOut
                            self.prevAlpha = alphaOut
                            outId = idPB
                            outAlpha = alphaPB
                            count = active
                            ok = true
                            publish = true
                            unique = active
                            kind = pC.isEmpty ? 1 : 2
                        }
                    }
                    if !publish {
                        // Gueltige Beobachtung ohne (aktive) Instanz -> Original.
                        for i in 0..<n { self.prevId[i] = 0; self.prevAlpha[i] = 0 }
                        ok = true
                        count = 0
                        publish = true
                        kind = 3
                        unique = 0
                    }
                }
            } catch {
                kind = 5
                publish = false
                ok = false
            }
            let ms = Float((CACurrentMediaTime() - t0) * 1000.0)
            var oldId: CVPixelBuffer? = nil
            var oldAlpha: CVPixelBuffer? = nil
            self.stateLock.lock()
            switch kind {
            case 1: self.cntObs += 1
            case 2: self.cntPerson += 1
            case 3: self.cntEmpty += 1
            case 4: self.cntNil += 1
            case 5: self.cntErr += 1
            default: break
            }
            self.lastUnique = unique
            if scaledW > 0 { self.lastScaledW = scaledW; self.lastScaledH = scaledH; self.lastScaledFmt = scaledFmt }
            if self.session == mySession && publish {
                oldId = self.latestId
                oldAlpha = self.latestAlpha
                self.latestId = outId
                self.latestAlpha = outAlpha
                self.latestGen = myGen
                self.latestFrameNo = frameNo
                self.latestCount = Int32(count)
                self.latestAreas = areas
                self.latestMs = ms
                self.latestAgeT = CACurrentMediaTime()
                self.latestOk = ok
                self.latestRawFmt = rawFmt
                self.latestRawW = Int32(rawW)
                self.latestRawH = Int32(rawH)
            } else {
                oldId = outId
                oldAlpha = outAlpha
            }
            self.busy = false
            self.stateLock.unlock()
            _ = oldId
            _ = oldAlpha
        }
    }

    func isBusy() -> Bool {
        stateLock.lock(); defer { stateLock.unlock() }
        return busy
    }

    func invalidate() {
        stateLock.lock()
        session &+= 1
        let oldId = latestId
        let oldAlpha = latestAlpha
        latestId = nil; latestAlpha = nil; latestGen = 0; latestFrameNo = 0; latestCount = 0
        latestAreas = [Float](repeating: 0, count: 4); latestMs = 0; latestAgeT = 0; latestOk = false
        latestRawFmt = 0; latestRawW = 0; latestRawH = 0
        stateLock.unlock()
        _ = oldId; _ = oldAlpha
        queue.async { [weak self] in self?.resetSlots() }
    }

    func snapshotRetain(gen: UnsafeMutablePointer<UInt64>?, frameNo: UnsafeMutablePointer<Int32>?,
                        valid: UnsafeMutablePointer<Int32>?, count: UnsafeMutablePointer<Int32>?,
                        areas: UnsafeMutablePointer<Float>?, ms: UnsafeMutablePointer<Float>?,
                        ageMs: UnsafeMutablePointer<Float>?, rawFmt: UnsafeMutablePointer<UInt32>?,
                        rawW: UnsafeMutablePointer<Int32>?, rawH: UnsafeMutablePointer<Int32>?,
                        idOut: UnsafeMutablePointer<UnsafeMutableRawPointer?>?,
                        alphaOut: UnsafeMutablePointer<UnsafeMutableRawPointer?>?,
                        currentFrameNo: Int32, maxAgeFrames: Int32) -> Int32 {
        stateLock.lock()
        gen?.pointee = latestGen
        frameNo?.pointee = latestFrameNo
        count?.pointee = latestCount
        valid?.pointee = 0
        idOut?.pointee = nil
        alphaOut?.pointee = nil
        if let a = areas { for i in 0..<4 { a[i] = latestAreas[i] } }
        ms?.pointee = latestMs
        ageMs?.pointee = latestAgeT > 0 ? Float(max(0.0, (CACurrentMediaTime() - latestAgeT) * 1000.0)) : 9999.0
        rawFmt?.pointee = latestRawFmt
        rawW?.pointee = latestRawW
        rawH?.pointee = latestRawH
        if !latestOk || latestGen == 0 { stateLock.unlock(); return 0 }
        let age = Int64(currentFrameNo) - Int64(latestFrameNo)
        if maxAgeFrames > 0 && !(age >= 0 && age <= Int64(maxAgeFrames)) {
            count?.pointee = 0
            stateLock.unlock()
            return 0
        }
        if latestCount > 0 {
            guard let id = latestId, let a = latestAlpha, let idOut, let alphaOut else {
                count?.pointee = 0
                stateLock.unlock()
                return 0
            }
            idOut.pointee = Unmanaged.passRetained(id).toOpaque()
            alphaOut.pointee = Unmanaged.passRetained(a).toOpaque()
        }
        valid?.pointee = 1
        stateLock.unlock()
        return 1
    }

    func copyStats(_ out: UnsafeMutablePointer<Float>?) {
        guard let out else { return }
        stateLock.lock()
        out[0] = Float(cntErr); out[1] = Float(cntNil); out[2] = Float(cntEmpty)
        out[3] = Float(cntObs); out[4] = Float(cntPerson); out[5] = Float(lastUnique)
        out[6] = Float(lastScaledW); out[7] = Float(lastScaledH); out[8] = Float(lastScaledFmt)
        out[9] = Float(latestRawW); out[10] = Float(latestRawH); out[11] = Float(latestRawFmt)
        stateLock.unlock()
    }
}

private let sharedFG3DMask = ForegroundMaskBridge()

@_cdecl("PXFG3DMaskSubmit")
public func PXFG3DMaskSubmit(_ pb: CVPixelBuffer?, _ frameNo: Int32, _ maxInstances: Int32) {
    guard let pb else { return }
    sharedFG3DMask.submit(pb, frameNo: frameNo, maxInstances: Int(maxInstances))
}

@_cdecl("PXFG3DMaskBusy")
public func PXFG3DMaskBusy() -> Int32 {
    return sharedFG3DMask.isBusy() ? 1 : 0
}

@_cdecl("PXFG3DMaskInvalidate")
public func PXFG3DMaskInvalidate() {
    sharedFG3DMask.invalidate()
}

@_cdecl("PXFG3DMaskStats")
public func PXFG3DMaskStats(_ out: UnsafeMutablePointer<Float>?) {
    sharedFG3DMask.copyStats(out)
}

@_cdecl("PXFG3DMaskSnapshotRetain")
public func PXFG3DMaskSnapshotRetain(_ gen: UnsafeMutablePointer<UInt64>?, _ frameNo: UnsafeMutablePointer<Int32>?,
                                    _ valid: UnsafeMutablePointer<Int32>?, _ count: UnsafeMutablePointer<Int32>?,
                                    _ areas: UnsafeMutablePointer<Float>?, _ ms: UnsafeMutablePointer<Float>?,
                                    _ ageMs: UnsafeMutablePointer<Float>?, _ rawFmt: UnsafeMutablePointer<UInt32>?,
                                    _ rawW: UnsafeMutablePointer<Int32>?, _ rawH: UnsafeMutablePointer<Int32>?,
                                    _ idOut: UnsafeMutablePointer<UnsafeMutableRawPointer?>?,
                                    _ alphaOut: UnsafeMutablePointer<UnsafeMutableRawPointer?>?,
                                    _ currentFrameNo: Int32, _ maxAgeFrames: Int32) -> Int32 {
    return sharedFG3DMask.snapshotRetain(gen: gen, frameNo: frameNo, valid: valid, count: count,
                                         areas: areas, ms: ms, ageMs: ageMs, rawFmt: rawFmt,
                                         rawW: rawW, rawH: rawH, idOut: idOut, alphaOut: alphaOut,
                                         currentFrameNo: currentFrameNo, maxAgeFrames: maxAgeFrames)
}
