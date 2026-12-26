// IQ-015 Depth-Parallax (Spatial Window v1)
// Head-getrackte 2.5D-Parallaxe: Depth Anything V2 Small (CoreML/ANE) + ARKit TrueDepth Face Tracking.
// Liefert dem Decoder (VideoDecoder.m) eine normalisierte Tiefenkarte (Float16, 518x392) und
// geglaettete Kopf-Offsets. Komplett passiv: Flag px.depthParallax Default AUS -> alles aus.
// Rollback: px.depthParallax=0 (Decoder ruft SetActive(0), Session/Inferenz gestoppt, keine Aenderung am Bild).

import Foundation
import UIKit
import AVFoundation
import ARKit
import CoreML
import CoreImage
import CoreVideo
import os

private let dpLog = Logger(subsystem: "com.playnation.app", category: "DepthParallax")
private let kDPW = 518
private let kDPH = 392
private let kDPCount = kDPW * kDPH

final class DepthParallaxEngine: NSObject, ARSessionDelegate {
    static let shared = DepthParallaxEngine()

    // MARK: - Modell / Inferenz (nur auf inferQueue)
    private let inferQueue = DispatchQueue(label: "px.depthparallax.infer", qos: .userInitiated)
    private let arQueue = DispatchQueue(label: "px.depthparallax.arkit", qos: .userInteractive)
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private var model: MLModel?
    private var argbBuffer: CVPixelBuffer?
    private var inferRunning = false
    private var modelFailT: CFAbsoluteTime = 0
    private var normScratch: [Float] = []
    private var sortScratch: [Float] = []

    // MARK: - Gemeinsamer Zustand (lock)
    private let lock = NSLock()
    private var pendingBuffer: CVPixelBuffer?
    private var active = false
    private var depthHalf = [Float16](repeating: 0, count: kDPCount)
    private var depthGen: UInt64 = 0
    private var depthValid = false
    private var headX: Float = 0
    private var headY: Float = 0
    private var trkState: Int32 = 0
    private var orientRaw: Int = 0 // 1 portrait, 2 portraitUpsideDown, 3 landscapeLeft, 4 landscapeRight
    private var inferN: Int32 = 0
    private var errN: Int32 = 0
    private var inferMsEma: Float = 0
    private var inferMsLast: Float = 0
    private var modelState: Int32 = 0 // 0 nicht geladen, 1 ok, 2 Fehler
    private var loadMs: Float = -1
    private var outFmt: UInt32 = 0
    private var dumpFrames: Int32 = 0

    // MARK: - Kopftracking (nur arQueue bzw. main beim Start/Stop)
    private var session: ARSession?
    private var lastFaceSeen: CFAbsoluteTime = 0
    private var sessionStartT: CFAbsoluteTime = 0
    private var faceWasSeen = false
    private var centerInit = false
    private var centerXM: Float = 0
    private var centerYM: Float = 0
    private var fastXM: Float = 0
    private var fastYM: Float = 0
    private var lastAnchorT: CFAbsoluteTime = 0

    private override init() {
        super.init()
        normScratch = [Float](repeating: 0, count: kDPCount)
        sortScratch = [Float](repeating: 0, count: kDPCount)
    }

    // MARK: - Aktivierung (main)

    func setActive(_ on: Bool) {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            self.active = on
            if !on { self.pendingBuffer = nil }
            self.lock.unlock()
            if on { self.inferQueue.async { [weak self] in self?.loadModelIfNeeded() } }
        }
    }

    // Kopftracking (ARKit TrueDepth) getrennt schaltbar: Depth-Cinematic braucht nur die Inferenz, kein ARKit.
    func setTracking(_ on: Bool) {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            if on { self.startTracking() } else { self.stopTracking() }
        }
    }

    private func currentInterfaceOrientation() -> UIInterfaceOrientation {
        let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
        if let s = scenes.first(where: { $0.activationState == .foregroundActive }) {
            return s.interfaceOrientation
        }
        if let s = scenes.first {
            return s.interfaceOrientation
        }
        return .landscapeRight
    }

    private func startTracking() {
        inferQueue.async { [weak self] in self?.loadModelIfNeeded() }
        guard session == nil else { return }
        guard ARFaceTrackingConfiguration.isSupported else {
            setTrkOnly(5)
            dpLog.info("ARKit face tracking not supported on this device")
            return
        }
        let auth = AVCaptureDevice.authorizationStatus(for: .video)
        if auth == .denied || auth == .restricted {
            setTrkOnly(4)
            dpLog.info("camera access denied/restricted; face tracking off")
            return
        }
        let o = currentInterfaceOrientation()
        var raw = 3
        switch o {
        case .portrait: raw = 1
        case .portraitUpsideDown: raw = 2
        case .landscapeLeft: raw = 3
        case .landscapeRight: raw = 4
        default: raw = 3
        }
        lock.lock()
        orientRaw = raw
        faceWasSeen = false
        centerInit = false
        headX = 0
        headY = 0
        sessionStartT = CACurrentMediaTime()
        lastFaceSeen = 0
        trkState = 1
        lock.unlock()
        let cfg = ARFaceTrackingConfiguration()
        cfg.worldAlignment = .camera
        cfg.isLightEstimationEnabled = false
        cfg.maximumNumberOfTrackedFaces = 1
        let s = ARSession()
        s.delegate = self
        s.delegateQueue = arQueue
        session = s
        s.run(cfg, options: [.resetTracking, .removeExistingAnchors])
        dpLog.info("ARSession face tracking started, orientation raw=\(raw, privacy: .public)")
    }

    private func stopTracking() {
        session?.pause()
        session?.delegate = nil
        session = nil
        lock.lock()
        headX = 0
        headY = 0
        trkState = 0
        faceWasSeen = false
        centerInit = false
        lock.unlock()
    }

    private func setTrkOnly(_ st: Int32) {
        lock.lock()
        trkState = st
        lock.unlock()
    }

    // MARK: - ARSessionDelegate (arQueue)

    func session(_ session: ARSession, didFailWithError error: Error) {
        let auth = AVCaptureDevice.authorizationStatus(for: .video)
        let st: Int32 = (auth == .denied || auth == .restricted) ? 4 : 6
        setTrkOnly(st)
        dpLog.error("ARSession failed (state \(st, privacy: .public)): \(error.localizedDescription, privacy: .public)")
    }

    func session(_ session: ARSession, didAdd anchors: [ARAnchor]) {
        processAnchors(anchors)
    }

    func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) {
        processAnchors(anchors)
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let now = CACurrentMediaTime()
        lock.lock()
        if faceWasSeen {
            if (now - lastFaceSeen) > 0.30 {
                // Gesicht verloren: Parallaxe weich auf 0 fahren (kein Sprung)
                headX *= 0.88
                headY *= 0.88
                if abs(headX) < 0.002 { headX = 0 }
                if abs(headY) < 0.002 { headY = 0 }
                trkState = 3
                if (now - lastFaceSeen) > 0.8 {
                    faceWasSeen = false
                    centerInit = false
                }
            }
        } else if trkState == 1 && (now - sessionStartT) > 2.0 {
            trkState = 3 // laeuft, aber (noch) kein Gesicht gesehen
        }
        lock.unlock()
    }

    private func processAnchors(_ anchors: [ARAnchor]) {
        var face: ARFaceAnchor?
        for a in anchors {
            if let f = a as? ARFaceAnchor {
                face = f
                break
            }
        }
        guard let f = face else { return }
        let t = f.transform.columns.3
        let now = CACurrentMediaTime()
        lock.lock()
        let raw = orientRaw
        // Hardware-Portrait-Achsen (x rechts, y oben) -> Bildschirmachsen (rechts, oben)
        var sx: Float = t.x
        var sy: Float = t.y
        switch raw {
        case 3: sx = t.y; sy = -t.x       // landscapeLeft (Home-Button links)
        case 4: sx = -t.y; sy = t.x       // landscapeRight
        case 2: sx = -t.x; sy = -t.y      // portraitUpsideDown
        default: sx = t.x; sy = t.y       // portrait
        }
        if !centerInit || !faceWasSeen || (now - lastFaceSeen) > 0.6 {
            centerXM = sx
            centerYM = sy
            fastXM = sx
            fastYM = sy
            centerInit = true
            lastAnchorT = 0
        }
        faceWasSeen = true
        lastFaceSeen = now
        var dt: Float = 0.016
        if lastAnchorT > 0 {
            dt = Float(max(0.004, min(0.1, now - lastAnchorT)))
        }
        lastAnchorT = now
        let aFast = 1.0 - expf(-dt / 0.06)   // ~60 ms Glaettung
        fastXM += (sx - fastXM) * aFast
        fastYM += (sy - fastYM) * aFast
        let aSlow = 1.0 - expf(-dt / 6.0)    // Drift-Baseline ~6 s (Ruheposition = kein Effekt)
        centerXM += (sx - centerXM) * aSlow
        centerYM += (sy - centerYM) * aSlow
        let hx = tanhf((fastXM - centerXM) / 0.08)  // 8 cm lateral = 1.0
        let hy = tanhf((fastYM - centerYM) / 0.05)  // 5 cm vertikal = 1.0
        headX = max(-1.0, min(1.0, hx))
        headY = max(-1.0, min(1.0, hy))
        trkState = 2
        lock.unlock()
    }

    // MARK: - Depth Submit / Inferenz

    func submit(_ pb: CVPixelBuffer) {
        lock.lock()
        if !active {
            lock.unlock()
            return
        }
        pendingBuffer = pb
        var start = false
        if !inferRunning {
            inferRunning = true
            start = true
        }
        lock.unlock()
        if start {
            inferQueue.async { [weak self] in self?.drainLoop() }
        }
    }

    private func drainLoop() {
        while true {
            lock.lock()
            let pb = pendingBuffer
            pendingBuffer = nil
            let stillActive = active
            if pb == nil {
                inferRunning = false
                lock.unlock()
                return
            }
            lock.unlock()
            guard let pb, stillActive else { continue }
            loadModelIfNeeded()
            guard let m = model else { continue }
            let t0 = CACurrentMediaTime()
            do {
                try runInference(model: m, pb: pb)
                let ms = Float((CACurrentMediaTime() - t0) * 1000.0)
                lock.lock()
                inferN += 1
                inferMsLast = ms
                inferMsEma = (inferMsEma <= 0) ? ms : (inferMsEma + (ms - inferMsEma) / 8.0)
                lock.unlock()
            } catch {
                lock.lock()
                errN += 1
                let n = errN
                lock.unlock()
                if n <= 3 {
                    dpLog.error("depth inference failed (\(n, privacy: .public)): \(error.localizedDescription, privacy: .public)")
                }
            }
        }
    }

    private func loadModelIfNeeded() {
        if model != nil { return }
        let now = CACurrentMediaTime()
        if modelFailT > 0 && (now - modelFailT) < 10.0 { return }
        guard let url = Bundle.main.url(forResource: "DepthAnythingV2SmallF16", withExtension: "mlmodelc") else {
            lock.lock()
            modelState = 2
            lock.unlock()
            modelFailT = now
            dpLog.error("DepthAnythingV2SmallF16.mlmodelc missing in bundle")
            return
        }
        let t0 = CACurrentMediaTime()
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        do {
            let m = try MLModel(contentsOf: url, configuration: cfg)
            model = m
            let ms = Float((CACurrentMediaTime() - t0) * 1000.0)
            lock.lock()
            modelState = 1
            loadMs = ms
            lock.unlock()
            dpLog.info("depth model loaded in \(ms, privacy: .public) ms")
        } catch {
            let ms = Float((CACurrentMediaTime() - t0) * 1000.0)
            modelFailT = now
            lock.lock()
            modelState = 2
            loadMs = ms
            lock.unlock()
            dpLog.error("depth model load failed: \(error.localizedDescription, privacy: .public)")
        }
    }

    private func ensureARGBBuffer() -> CVPixelBuffer? {
        if let b = argbBuffer { return b }
        var b: CVPixelBuffer?
        let st = CVPixelBufferCreate(kCFAllocatorDefault, kDPW, kDPH, kCVPixelFormatType_32ARGB, nil, &b)
        if st == kCVReturnSuccess, let b {
            argbBuffer = b
            return b
        }
        return nil
    }

    private func runInference(model m: MLModel, pb: CVPixelBuffer) throws {
        guard let inBuf = ensureARGBBuffer() else {
            throw NSError(domain: "px.depthparallax", code: 1)
        }
        let ci = CIImage(cvPixelBuffer: pb)
        ciContext.render(ci, to: inBuf)
        let prov = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: inBuf)])
        let out = try m.prediction(from: prov)
        guard let fv = out.featureValue(for: "depth") else {
            throw NSError(domain: "px.depthparallax", code: 2)
        }
        var got = false
        if let db = fv.imageBufferValue {
            try readDepthBuffer(db, into: &normScratch)
            got = true
        } else if let ma = fv.multiArrayValue {
            readDepthArray(ma, into: &normScratch)
            got = true
        }
        if !got {
            throw NSError(domain: "px.depthparallax", code: 3)
        }
        // Perzentil-Normalisierung (2% / 98%): 0 = fern, 1 = nah (Depth Anything: groesser = naeher)
        for i in 0..<kDPCount { sortScratch[i] = normScratch[i] }
        sortScratch.sort()
        let lo = sortScratch[Int(Double(kDPCount) * 0.02)]
        let hi = sortScratch[Int(Double(kDPCount) * 0.98)]
        let invert = UserDefaults.standard.bool(forKey: "px.depthInvert")
        let range = hi - lo
        var outHalf = [Float16](repeating: 0, count: kDPCount)
        if range > 1e-6 {
            let scale = 1.0 / range
            for i in 0..<kDPCount {
                var v = (normScratch[i] - lo) * scale
                if v < 0 { v = 0 } else if v > 1 { v = 1 }
                if invert { v = 1.0 - v }
                outHalf[i] = Float16(v)
            }
        } else {
            for i in 0..<kDPCount { outHalf[i] = Float16(0.5) }
        }
        lock.lock()
        depthHalf = outHalf
        depthGen &+= 1
        depthValid = true
        dumpFrames += 1
        lock.unlock()
        if UserDefaults.standard.bool(forKey: "px.depthDump") {
            dumpDepth(outHalf, lo: lo, hi: hi, invert: invert)
        }
    }

    private func readDepthBuffer(_ pb: CVPixelBuffer, into dst: inout [Float]) throws {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let rb = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb), w == kDPW, h == kDPH else {
            throw NSError(domain: "px.depthparallax", code: 4)
        }
        lock.lock()
        outFmt = fmt
        lock.unlock()
        if fmt == kCVPixelFormatType_OneComponent16Half {
            let p = base.assumingMemoryBound(to: UInt16.self)
            let stride = rb / 2
            var o = 0
            for y in 0..<h {
                let row = p + y * stride
                for x in 0..<w {
                    let v = Float(Float16(bitPattern: row[x]))
                    dst[o] = v.isFinite ? v : 0
                    o += 1
                }
            }
        } else if fmt == kCVPixelFormatType_OneComponent32Float {
            let p = base.assumingMemoryBound(to: Float32.self)
            let stride = rb / 4
            var o = 0
            for y in 0..<h {
                let row = p + y * stride
                for x in 0..<w {
                    let v = row[x]
                    dst[o] = v.isFinite ? v : 0
                    o += 1
                }
            }
        } else {
            throw NSError(domain: "px.depthparallax", code: 5)
        }
    }

    private func readDepthArray(_ ma: MLMultiArray, into dst: inout [Float]) {
        if ma.count < kDPCount { return }
        let p = ma.dataPointer
        if ma.dataType == .float16 {
            let q = p.assumingMemoryBound(to: UInt16.self)
            for i in 0..<kDPCount {
                let v = Float(Float16(bitPattern: q[i]))
                dst[i] = v.isFinite ? v : 0
            }
        } else if ma.dataType == .float32 {
            let q = p.assumingMemoryBound(to: Float32.self)
            for i in 0..<kDPCount {
                let v = q[i]
                dst[i] = v.isFinite ? v : 0
            }
        } else if ma.dataType == .double {
            let q = p.assumingMemoryBound(to: Double.self)
            for i in 0..<kDPCount {
                let v = Float(q[i])
                dst[i] = v.isFinite ? v : 0
            }
        }
    }

    // Debug: Tiefenkarte einmalig in Documents/depth_last.bin (+json) schreiben (px.depthDump=1, One-Shot)
    private func dumpDepth(_ half: [Float16], lo: Float, hi: Float, invert: Bool) {
        UserDefaults.standard.set(false, forKey: "px.depthDump")
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        let binURL = docs.appendingPathComponent("depth_last.bin")
        var data = Data()
        half.withUnsafeBufferPointer { buf in
            data = Data(buffer: buf)
        }
        do {
            try data.write(to: binURL, options: .atomic)
            let meta: [String: Any] = ["w": kDPW, "h": kDPH, "lo": lo, "hi": hi, "invert": invert ? 1 : 0, "t": Date().timeIntervalSince1970]
            if let js = try? JSONSerialization.data(withJSONObject: meta, options: []) {
                try js.write(to: docs.appendingPathComponent("depth_last.json"), options: .atomic)
            }
        } catch {
            dpLog.error("depth dump failed: \(error.localizedDescription, privacy: .public)")
        }
    }

    // MARK: - Abruf durch den Decoder (Render-Thread)

    func copyLatest(dst: UnsafeMutableRawPointer?, w: UnsafeMutablePointer<Int32>?, h: UnsafeMutablePointer<Int32>?,
                    gen: UnsafeMutablePointer<UInt64>?, copied: UnsafeMutablePointer<Int32>?,
                    hx: UnsafeMutablePointer<Float>?, hy: UnsafeMutablePointer<Float>?, trk: UnsafeMutablePointer<Int32>?) -> Int32 {
        copied?.pointee = 0
        lock.lock()
        hx?.pointee = headX
        hy?.pointee = headY
        trk?.pointee = trkState
        let valid = depthValid
        let g = depthGen
        if valid {
            w?.pointee = Int32(kDPW)
            h?.pointee = Int32(kDPH)
            if let dst, let gen, gen.pointee != g {
                depthHalf.withUnsafeBufferPointer { buf in
                    if let base = buf.baseAddress {
                        memcpy(dst, base, kDPCount * 2)
                    }
                }
                gen.pointee = g
                copied?.pointee = 1
            }
        }
        lock.unlock()
        return valid ? 1 : 0
    }

    func stats(inferEma: UnsafeMutablePointer<Float>?, inferLast: UnsafeMutablePointer<Float>?, inN: UnsafeMutablePointer<Int32>?,
               eN: UnsafeMutablePointer<Int32>?, mState: UnsafeMutablePointer<Int32>?, lMs: UnsafeMutablePointer<Float>?,
               fmt: UnsafeMutablePointer<UInt32>?) -> Int32 {
        lock.lock()
        inferEma?.pointee = inferMsEma
        inferLast?.pointee = inferMsLast
        inN?.pointee = inferN
        eN?.pointee = errN
        mState?.pointee = modelState
        lMs?.pointee = loadMs
        fmt?.pointee = outFmt
        lock.unlock()
        return 1
    }
}

// MARK: - C-Bridge fuer VideoDecoder.m

@_cdecl("PXDepthParallaxSetActive")
public func PXDepthParallaxSetActive(_ on: Int32) {
    DepthParallaxEngine.shared.setActive(on != 0)
}

@_cdecl("PXDepthParallaxSetTracking")
public func PXDepthParallaxSetTracking(_ on: Int32) {
    DepthParallaxEngine.shared.setTracking(on != 0)
}

@_cdecl("PXDepthParallaxSubmit")
public func PXDepthParallaxSubmit(_ pb: CVPixelBuffer?) -> Int32 {
    guard let pb else { return 0 }
    DepthParallaxEngine.shared.submit(pb)
    return 1
}

@_cdecl("PXDepthParallaxCopyLatest")
public func PXDepthParallaxCopyLatest(_ dst: UnsafeMutableRawPointer?, _ w: UnsafeMutablePointer<Int32>?, _ h: UnsafeMutablePointer<Int32>?,
                                      _ gen: UnsafeMutablePointer<UInt64>?, _ copied: UnsafeMutablePointer<Int32>?,
                                      _ hx: UnsafeMutablePointer<Float>?, _ hy: UnsafeMutablePointer<Float>?,
                                      _ trk: UnsafeMutablePointer<Int32>?) -> Int32 {
    return DepthParallaxEngine.shared.copyLatest(dst: dst, w: w, h: h, gen: gen, copied: copied, hx: hx, hy: hy, trk: trk)
}

@_cdecl("PXDepthParallaxStats")
public func PXDepthParallaxStats(_ inferEma: UnsafeMutablePointer<Float>?, _ inferLast: UnsafeMutablePointer<Float>?,
                                 _ inN: UnsafeMutablePointer<Int32>?, _ eN: UnsafeMutablePointer<Int32>?,
                                 _ mState: UnsafeMutablePointer<Int32>?, _ lMs: UnsafeMutablePointer<Float>?,
                                 _ fmt: UnsafeMutablePointer<UInt32>?) -> Int32 {
    return DepthParallaxEngine.shared.stats(inferEma: inferEma, inferLast: inferLast, inN: inN, eN: eN, mState: mState, lMs: lMs, fmt: fmt)
}
