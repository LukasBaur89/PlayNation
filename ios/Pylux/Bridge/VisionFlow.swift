import Foundation
import Vision
import CoreVideo
import CoreImage
import CoreML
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
