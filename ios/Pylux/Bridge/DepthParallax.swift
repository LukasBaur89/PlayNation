// IQ-017 Depth-Parallax v2 "Light-Head" (Spatial Window v2)
// Leichtes Kopftracking statt ARKit: AVCaptureSession (Frontkamera, 640x480 @ ~15-20 Hz)
// + Vision VNDetectFaceRectanglesRequest (nur Bounding-Box -> Position + Groesse, kein Mesh/ARKit).
// Tiefe: Depth Anything V2 Small (CoreML/ANE, async latest-wins ~15 Hz) + leichte zeitliche Glaettung.
// Ausgabe an VideoDecoder.m (px_dp_warp): normalisierte Tiefenkarte (Float16 518x392) + Kopf-Offsets hx/hy.
// Flag px.depthParallax Default AUS. Rollback: Flag 0 -> alles aus, Bild exakt wie vorher.

import Foundation
import UIKit
import AVFoundation
import Vision
import CoreMedia
import ReplayKit
import CoreML
import CoreImage
import CoreVideo
import CoreMotion
import ARKit
import simd
import os

private let dpLog = Logger(subsystem: "com.playnation.app", category: "DepthParallax")
private let kDPW = 518
private let kDPH = 392
private let kDPCount = kDPW * kDPH

final class DepthParallaxEngine: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    static let shared = DepthParallaxEngine()

    // MARK: - Modell / Inferenz (nur auf inferQueue)
    private let inferQueue = DispatchQueue(label: "px.depthparallax.infer", qos: .userInitiated)
    private let camQueue = DispatchQueue(label: "px.depthparallax.cam", qos: .userInteractive)
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private let visionQueue = DispatchQueue(label: "px.depthparallax.vision", qos: .userInteractive)
    private var model: MLModel?
    private var argbBuffer: CVPixelBuffer?
    private var inferRunning = false
    private var modelFailT: CFAbsoluteTime = 0
    private var normScratch: [Float] = []
    private var sortScratch: [Float] = []
    private var depthPrev: [Float] = []
    private var loEma: Float = 0
    private var hiEma: Float = 0
    private var depthEmaOK = false
    private var depthRangeFrozen = false

    // MARK: - Gemeinsamer Zustand (lock)
    private let lock = NSLock()
    private var pendingBuffer: CVPixelBuffer?
    private var pendingJobID: UInt64 = 0
    private var latestJobID: UInt64 = 0
    private var latestInferStartT: Double = 0
    private var latestReadyT: Double = 0
    private var active = false
    private var depthHalf = [Float16](repeating: 0, count: kDPCount)
    private var depthGen: UInt64 = 0
    private var depthValid = false
    private var headX: Float = 0
    private var headY: Float = 0
    private var headZ: Float = 0
    private var trkState: Int32 = 0
    private var inferN: Int32 = 0
    private var errN: Int32 = 0
    private var inferMsEma: Float = 0
    private var inferMsLast: Float = 0
    private var modelState: Int32 = 0 // 0 nicht geladen, 1 ok, 2 Fehler
    private var loadMs: Float = -1
    private var outFmt: UInt32 = 0
    private var facesSeen: Int32 = 0

    // MARK: - Kopftracking (camQueue; Start/Stop auf main)
    private var camSession: AVCaptureSession?
    private var camOutput: AVCaptureVideoDataOutput?
    private var camStarting = false
    private var lastFaceT: CFAbsoluteTime = 0
    private var visionFX = PXOneEuroFilter1D()
    private var visionFY = PXOneEuroFilter1D()
    private var lastProcT: CFAbsoluteTime = 0
    private var faceWasSeen = false
    private var centerInit = false
    private var centerX: Float = 0
    private var centerY: Float = 0
    private var fastX: Float = 0
    private var fastY: Float = 0
    private var centerSize: Float = 0
    private var fastSize: Float = 0
    private var sizeInit = false
    private var lastSizeT: CFAbsoluteTime = 0

    private override init() {
        super.init()
        normScratch = [Float](repeating: 0, count: kDPCount)
        sortScratch = [Float](repeating: 0, count: kDPCount)
        depthPrev = [Float](repeating: 0, count: kDPCount)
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

    // Leichtes Kopftracking (AVCapture + Vision Face-Rect) getrennt schaltbar: Depth-Cinematic braucht kein Tracking.
    func setTracking(_ on: Bool) {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            if on { self.startCamera() } else { self.stopCamera() }
        }
    }

    private func currentInterfaceOrientation() -> UIInterfaceOrientation {
        let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
        if let s = scenes.first(where: { $0.activationState == .foregroundActive }) {
            return s.interfaceOrientation
        }
        if let s = scenes.first { return s.interfaceOrientation }
        return .landscapeRight
    }

    private func startCamera() {
        inferQueue.async { [weak self] in self?.loadModelIfNeeded() }
        guard camSession == nil && !camStarting else { return }
        let auth = AVCaptureDevice.authorizationStatus(for: .video)
        if auth == .denied || auth == .restricted {
            setTrkOnly(4)
            dpLog.info("camera access denied/restricted; light tracking off")
            return
        }
        if auth == .notDetermined {
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    guard let self else { return }
                    if granted { self.startCamera() } else { self.setTrkOnly(4) }
                }
            }
            return
        }
        guard let dev = AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front)
                ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front) else {
            setTrkOnly(5)
            dpLog.info("no front camera device")
            return
        }
        camStarting = true
        let s = AVCaptureSession()
        s.beginConfiguration()
        s.sessionPreset = .vga640x480
        do {
            let input = try AVCaptureDeviceInput(device: dev)
            if s.canAddInput(input) { s.addInput(input) }
        } catch {
            s.commitConfiguration()
            camStarting = false
            setTrkOnly(6)
            dpLog.error("camera input failed: \(error.localizedDescription, privacy: .public)")
            return
        }
        let out = AVCaptureVideoDataOutput()
        out.alwaysDiscardsLateVideoFrames = true
        out.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        out.setSampleBufferDelegate(self, queue: camQueue)
        if s.canAddOutput(out) { s.addOutput(out) }
        if let c = out.connection(with: .video) {
            let o = currentInterfaceOrientation()
            var ang = 0
            switch o {
            case .portrait: ang = 0
            case .landscapeRight: ang = 90
            case .portraitUpsideDown: ang = 180
            case .landscapeLeft: ang = 270
            default: ang = 0
            }
            if c.isVideoRotationAngleSupported(CGFloat(ang)) { c.videoRotationAngle = CGFloat(ang) }
            if c.isVideoMirroringSupported { c.isVideoMirrored = true }
        }
        do {
            try dev.lockForConfiguration()
            let dur = CMTime(value: 1, timescale: 15)
            if dev.activeFormat.videoSupportedFrameRateRanges.contains(where: { $0.minFrameRate <= 15.0 }) {
                dev.activeVideoMinFrameDuration = dur
                dev.activeVideoMaxFrameDuration = dur
            }
            dev.unlockForConfiguration()
        } catch { /* Rate bleibt Default; Throttle im Delegate */ }
        s.commitConfiguration()
        lock.lock()
        faceWasSeen = false
        centerInit = false
        sizeInit = false
        visionFX.reset(); visionFY.reset()
        headX = 0
        headY = 0
        headZ = 0
        trkState = 1
        lock.unlock()
        camSession = s
        camOutput = out
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            s.startRunning()
            DispatchQueue.main.async {
                guard let self else { return }
                self.camStarting = false
                self.lock.lock()
                if self.camSession === s && self.trkState == 1 { self.trkState = 3 }
                self.lock.unlock()
                dpLog.info("light camera tracker started (640x480, Vision face rect)")
            }
        }
    }

    private func stopCamera() {
        let s = camSession
        let out = camOutput
        camSession = nil
        camOutput = nil
        out?.setSampleBufferDelegate(nil, queue: nil)
        lock.lock()
        headX = 0
        headY = 0
        headZ = 0
        trkState = 0
        faceWasSeen = false
        centerInit = false
        sizeInit = false
        visionFX.reset(); visionFY.reset()
        lock.unlock()
        if let s { DispatchQueue.global(qos: .utility).async { s.stopRunning() } }
    }

    private func setTrkOnly(_ st: Int32) {
        lock.lock()
        trkState = st
        lock.unlock()
    }

    // MARK: - AVCaptureVideoDataOutputSampleBufferDelegate (camQueue)

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        let now = CACurrentMediaTime()
        if now - lastProcT < 0.045 { return } // max ~22 Hz Vision-Calls
        lastProcT = now
        let req = VNDetectFaceRectanglesRequest()
        let handler = VNImageRequestHandler(cmSampleBuffer: sampleBuffer, orientation: .up, options: [:])
        do {
            try handler.perform([req])
        } catch {
            return
        }
        if let f = req.results?.first {
            let bb = f.boundingBox
            processFace(u: Float(bb.midX), v: Float(bb.midY), size: Float(bb.width), now: now)
        } else {
            processNoFace(now: now)
        }
    }

    private func processFace(u: Float, v: Float, size: Float, now: CFAbsoluteTime) {
        // Puffer ist per Connection auf UI-Orientierung gedreht und gespiegelt -> u/v sind Bildschirmachsen
        // (u: 0 links .. 1 rechts, v: 0 unten .. 1 oben). Feintuning per Live-Parameter:
        let ud = UserDefaults.standard
        let flipX: Float = ud.object(forKey: "px.headFlipX") != nil ? ud.float(forKey: "px.headFlipX") : 1.0
        let flipY: Float = ud.object(forKey: "px.headFlipY") != nil ? ud.float(forKey: "px.headFlipY") : 1.0
        let swap: Bool = ud.bool(forKey: "px.headSwap")
        var rx = u - 0.5
        var ry = v - 0.5
        if swap { let t = rx; rx = ry; ry = t }
        rx *= flipX
        ry *= flipY
        lock.lock()
        if !centerInit || !faceWasSeen || (now - lastFaceT) > 0.6 {
            centerX = rx
            centerY = ry
            fastX = rx
            fastY = ry
            visionFX.reset(); visionFY.reset()
            centerInit = true
            lastFaceT = 0
        }
        let prevT = lastFaceT
        faceWasSeen = true
        lastFaceT = now
        // dt aus Kamera-Takt (ca. 15-22 Hz), robust begrenzt
        var dt: Float = 0.055
        if prevT > 0 { dt = Float(max(0.02, min(0.12, now - prevT))) }
        let tauFast: Float = ud.object(forKey: "px.headSmooth") != nil ? max(0.03, min(0.60, ud.float(forKey: "px.headSmooth"))) : 0.14
        let aFast = 1.0 - expf(-dt / tauFast)   // IQ-022: Glaettung fuer Groesse; Kopf-X/Y: One-Euro (siehe unten)
        visionFX.minCutoff = 1.0; visionFX.beta = 0.035; visionFX.dCutoff = 1.0
        visionFY.minCutoff = 1.0; visionFY.beta = 0.035; visionFY.dCutoff = 1.0
        fastX = Float(visionFX.filter(Double(rx), now))
        fastY = Float(visionFY.filter(Double(ry), now))
        let aSlow = 1.0 - expf(-dt / 6.0)    // Drift-Baseline ~6 s (Ruheposition = kein Effekt)
        centerX += (rx - centerX) * aSlow
        centerY += (ry - centerY) * aSlow
        let hx = tanhf((fastX - centerX) / 0.12) // ~0.12 Bildbreiten-Anteil = volle Staerke (ca. 7-9 cm seitlich)
        let hy = tanhf((fastY - centerY) / 0.16) // ca. 5-6 cm vertikal
        // Naehe (Dolly): Gesichtsbreite waechst, wenn der Kopf naeher kommt
        if !sizeInit || (now - lastSizeT) > 0.6 {
            centerSize = size
            fastSize = size
            sizeInit = true
        }
        lastSizeT = now
        fastSize += (size - fastSize) * aFast
        centerSize += (size - centerSize) * aSlow
        let z = tanhf((fastSize - centerSize) / max(0.02 * max(centerSize, 0.08), 0.004))
        // IQ-020: Totzone/Hysterese gegen Mikro-Jitter der Gesichtsbox -> kein Flimmern im Stand
        // IQ-022: Totzone + Ausgangs-Rampe live tunbar (px.headDead, px.headOut)
        let dead: Float = ud.object(forKey: "px.headDead") != nil ? max(0.0, min(0.20, ud.float(forKey: "px.headDead"))) : 0.006
        let tauOut: Float = ud.object(forKey: "px.headOut") != nil ? max(0.02, min(1.0, ud.float(forKey: "px.headOut"))) : 0.16
        let aOut = min(1.0, dt / tauOut)
        let candX = max(-1.0, min(1.0, hx))
        let candY = max(-1.0, min(1.0, hy))
        if fabsf(candX - headX) > dead { headX += (candX - headX) * aOut }
        if fabsf(candY - headY) > dead { headY += (candY - headY) * aOut }
        headZ = max(-1.0, min(1.0, z))
        trkState = 2
        facesSeen &+= 1
        lock.unlock()
    }

    private func processNoFace(now: CFAbsoluteTime) {
        lock.lock()
        if faceWasSeen {
            if (now - lastFaceT) > 0.30 {
                // Gesicht verloren: Parallaxe weich auf 0 (kein Sprung)
                let k: Float = 0.72
                fastX -= (fastX - centerX) * (1.0 - k)
                fastY -= (fastY - centerY) * (1.0 - k)
                fastSize -= (fastSize - centerSize) * (1.0 - k)
                let hx = (fastX - centerX) / 0.12
                let hy = (fastY - centerY) / 0.16
                let z = (fastSize - centerSize) / max(0.02 * max(centerSize, 0.08), 0.004)
                headX = max(-1.0, min(1.0, tanhf(hx)))
                headY = max(-1.0, min(1.0, tanhf(hy)))
                headZ = max(-1.0, min(1.0, tanhf(z)))
                trkState = 3
                if (now - lastFaceT) > 0.9 {
                    faceWasSeen = false
                    centerInit = false
                    sizeInit = false
                }
            }
        } else if trkState == 1 {
            trkState = 3
        }
        lock.unlock()
    }

    // MARK: - Depth Submit / Inferenz

    func submit(_ pb: CVPixelBuffer, jobID: UInt64 = 0) {
        lock.lock()
        if !active {
            lock.unlock()
            return
        }
        pendingBuffer = pb
        pendingJobID = jobID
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
            let jobID = pendingJobID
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
                try runInference(model: m, pb: pb, jobID: jobID)
                let ms = Float((CACurrentMediaTime() - t0) * 1000.0)
                lock.lock()
                inferN += 1
                latestInferStartT = t0
                latestReadyT = t0 + Double(ms) / 1000.0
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

    private func runInference(model m: MLModel, pb: CVPixelBuffer, jobID: UInt64) throws {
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
        let loRaw = sortScratch[Int(Double(kDPCount) * 0.02)]
        let hiRaw = sortScratch[Int(Double(kDPCount) * 0.98)]
        // IQ-020: Percentil-Grenzen zeitlich glaetten (kein globales Atmen der Tiefenskala)
        let lo: Float
        let hi: Float
        lock.lock(); let rangeFrozen = depthRangeFrozen; lock.unlock()
        if rangeFrozen && depthEmaOK {
            lo = loEma; hi = hiEma
        } else if depthEmaOK {
            let l2 = loEma + (loRaw - loEma) * 0.15
            let h2 = hiEma + (hiRaw - hiEma) * 0.15
            loEma = l2; hiEma = h2; lo = l2; hi = h2
        } else {
            lo = loRaw; hi = hiRaw; loEma = loRaw; hiEma = hiRaw; depthEmaOK = true
        }
        let invert = UserDefaults.standard.bool(forKey: "px.depthInvert")
        let smooth: Float = UserDefaults.standard.object(forKey: "px.depthSmooth") != nil ? max(0.0, min(0.8, UserDefaults.standard.float(forKey: "px.depthSmooth"))) : 0.55
        let range = max(hi - lo, 0.05)
        var outHalf = [Float16](repeating: 0, count: kDPCount)
        lock.lock()
        let havePrev = depthValid
        lock.unlock()
        if range > 1e-6 {
            let scale = 1.0 / range
            if smooth > 0.001 && havePrev {
                let wNew = 1.0 - smooth
                for i in 0..<kDPCount {
                    var v = (normScratch[i] - lo) * scale
                    if v < 0 { v = 0 } else if v > 1 { v = 1 }
                    if invert { v = 1.0 - v }
                    let p = depthPrev[i]
                    // nur glaetten, wenn Vorwert plausibel (kein Sprung > 0.5)
                    let diff = v - p
                    let w = (diff > -0.5 && diff < 0.5) ? wNew : 1.0
                    let mixed = v * w + p * (1.0 - w)
                    depthPrev[i] = mixed
                    outHalf[i] = Float16(mixed)
                }
            } else {
                for i in 0..<kDPCount {
                    var v = (normScratch[i] - lo) * scale
                    if v < 0 { v = 0 } else if v > 1 { v = 1 }
                    if invert { v = 1.0 - v }
                    depthPrev[i] = v
                    outHalf[i] = Float16(v)
                }
            }
        } else {
            for i in 0..<kDPCount { outHalf[i] = depthPrev[i] > 0 ? Float16(depthPrev[i]) : Float16(0.5) }
        }
        lock.lock()
        depthHalf = outHalf
        depthGen &+= 1
        latestJobID = jobID
        depthValid = true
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
        }
    }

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

    func resetDepthRange() {
        lock.lock()
        depthEmaOK = false
        loEma = 0
        hiEma = 0
        lock.unlock()
    }

    func setRangeFrozen(_ frozen: Bool) {
        lock.lock()
        depthRangeFrozen = frozen
        lock.unlock()
    }

    func copyLatest(dst: UnsafeMutableRawPointer?, w: UnsafeMutablePointer<Int32>?, h: UnsafeMutablePointer<Int32>?,
                    gen: UnsafeMutablePointer<UInt64>?, copied: UnsafeMutablePointer<Int32>?,
                    hx: UnsafeMutablePointer<Float>?, hy: UnsafeMutablePointer<Float>?, trk: UnsafeMutablePointer<Int32>?,
                    hz: UnsafeMutablePointer<Float>?, jobID: UnsafeMutablePointer<UInt64>?) -> Int32 {
        copied?.pointee = 0
        lock.lock()
        hx?.pointee = headX
        hy?.pointee = headY
        hz?.pointee = headZ
        trk?.pointee = trkState
        let valid = depthValid
        let g = depthGen
        jobID?.pointee = latestJobID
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

    func readVisionHead(_ out: UnsafeMutablePointer<Float>) {
        let now = CACurrentMediaTime()
        lock.lock()
        let st = trkState
        let seen = faceWasSeen
        let age = seen ? max(0.0, (now - lastFaceT) * 1000.0) : 9999.0
        let hx = headX; let hy = headY; let hz = headZ
        lock.unlock()
        out[0] = hx; out[1] = hy; out[2] = hz; out[3] = Float(age); out[4] = Float(st)
    }

    func metaRead(gen: UnsafeMutablePointer<UInt64>?, jobID: UnsafeMutablePointer<UInt64>?, startT: UnsafeMutablePointer<Double>?, readyT: UnsafeMutablePointer<Double>?) -> Int32 {
        lock.lock()
        gen?.pointee = depthGen
        jobID?.pointee = latestJobID
        startT?.pointee = latestInferStartT
        readyT?.pointee = latestReadyT
        lock.unlock()
        return 1
    }

    func stats(inferEma: UnsafeMutablePointer<Float>?, inferLast: UnsafeMutablePointer<Float>?, inN: UnsafeMutablePointer<Int32>?,
               eN: UnsafeMutablePointer<Int32>?, mState: UnsafeMutablePointer<Int32>?, lMs: UnsafeMutablePointer<Float>?,
               fmt: UnsafeMutablePointer<UInt32>?, faces: UnsafeMutablePointer<Int32>?) -> Int32 {
        lock.lock()
        inferEma?.pointee = inferMsEma
        inferLast?.pointee = inferMsLast
        inN?.pointee = inferN
        eN?.pointee = errN
        mState?.pointee = modelState
        lMs?.pointee = loadMs
        fmt?.pointee = outFmt
        faces?.pointee = facesSeen
        lock.unlock()
        return 1
    }
}

// MARK: - C-Bridge fuer VideoDecoder.m


// IQ-071 (6729): In-App-Screen-Recorder (ReplayKit startCapture -> AVAssetWriter MP4) fuer eigene Live-Bildanalyse.
final class PXScreenRecorder {
    static let shared = PXScreenRecorder()
    private let q = DispatchQueue(label: "px.screenrec.queue", qos: .userInitiated)
    private let ci = CIContext(options: nil)
    private var writer: AVAssetWriter?
    private var vInput: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var pool: CVPixelBufferPool?
    private var recording = false
    private var started = false
    private var lastAppendT: Double = 0
    private var outURL: URL?
    private var frameCount = 0
    private var dropCount = 0
    private var vw = 0
    private var vh = 0

    func start(_ path: String) {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.q.async {
                self.writer = nil; self.vInput = nil; self.adaptor = nil; self.pool = nil
                self.started = false; self.lastAppendT = 0; self.frameCount = 0; self.dropCount = 0; self.vw = 0; self.vh = 0
                let url = URL(fileURLWithPath: path)
                try? FileManager.default.removeItem(at: url)
                self.outURL = url
                self.recording = true
            }
            let rec = RPScreenRecorder.shared()
            rec.isMicrophoneEnabled = false
            rec.startCapture(handler: { [weak self] sampleType, sampleBuffer, _ in
                guard sampleType == .video, let self else { return }
                self.q.async { self.handleVideo(sampleBuffer) }
            }, completionHandler: { _ in })
        }
    }

    func stop() {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            RPScreenRecorder.shared().stopCapture { _ in }
            self.q.async {
                self.recording = false
                guard let wr = self.writer, let inp = self.vInput, self.started else { return }
                inp.markAsFinished()
                let sem = DispatchSemaphore(value: 0)
                wr.finishWriting { sem.signal() }
                _ = sem.wait(timeout: .now() + 8)
                self.writer = nil; self.vInput = nil; self.adaptor = nil; self.pool = nil; self.started = false
            }
        }
    }

    private func handleVideo(_ sb: CMSampleBuffer) {
        guard recording, let outURL else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sb)
        let t = CMTimeGetSeconds(pts)
        if !t.isFinite { return }
        if lastAppendT > 0 && (t - lastAppendT) < 0.028 { dropCount += 1; return }
        if writer == nil {
            guard let fmt = CMSampleBufferGetFormatDescription(sb) else { return }
            let dims = CMVideoFormatDescriptionGetDimensions(fmt)
            let w = Int(dims.width), h = Int(dims.height)
            guard w > 0, h > 0 else { return }
            guard let wr = try? AVAssetWriter(outputURL: outURL, fileType: .mp4) else { recording = false; return }
            let settings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: w,
                AVVideoHeightKey: h,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: 10_000_000,
                    AVVideoMaxKeyFrameIntervalKey: 30,
                    AVVideoExpectedSourceFrameRateKey: 30
                ]
            ]
            let inp = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
            inp.expectsMediaDataInRealTime = true
            let attrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: w,
                kCVPixelBufferHeightKey as String: h
            ]
            let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: inp, sourcePixelBufferAttributes: attrs)
            if wr.canAdd(inp) { wr.add(inp) } else { recording = false; return }
            guard wr.startWriting() else { recording = false; return }
            var pl: CVPixelBufferPool?
            var poolAttrs: [String: Any] = attrs
            poolAttrs[kCVPixelBufferMetalCompatibilityKey as String] = true
            CVPixelBufferPoolCreate(kCFAllocatorDefault, nil, poolAttrs as CFDictionary, &pl)
            writer = wr; vInput = inp; adaptor = ad; pool = pl; vw = w; vh = h
        }
        guard let wr = writer, let inp = vInput, let ad = adaptor, let pl = pool else { return }
        if !started {
            wr.startSession(atSourceTime: pts)
            started = true
        }
        if !inp.isReadyForMoreMediaData { dropCount += 1; return }
        guard let src = CMSampleBufferGetImageBuffer(sb) else { return }
        var dst: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pl, &dst)
        guard let dstBuf = dst else { dropCount += 1; return }
        let ciImg = CIImage(cvPixelBuffer: src)
        ci.render(ciImg, to: dstBuf, bounds: CGRect(x: 0, y: 0, width: vw, height: vh), colorSpace: CGColorSpaceCreateDeviceRGB())
        if ad.append(dstBuf, withPresentationTime: pts) {
            lastAppendT = t
            frameCount += 1
        } else {
            dropCount += 1
        }
    }
}

@_cdecl("PXScreenRecStart")
public func PXScreenRecStart(_ path: UnsafePointer<CChar>?) {
    guard let path else { return }
    PXScreenRecorder.shared.start(String(cString: path))
}

@_cdecl("PXScreenRecStop")
public func PXScreenRecStop() {
    PXScreenRecorder.shared.stop()
}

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

@_cdecl("PXVisionHeadRead")
public func PXVisionHeadRead(_ out: UnsafeMutablePointer<Float>?) {
    guard let out = out else { return }
    DepthParallaxEngine.shared.readVisionHead(out)
}

@_cdecl("PXDepthMetaRead")
public func PXDepthMetaRead(_ gen: UnsafeMutablePointer<UInt64>?, _ jobID: UnsafeMutablePointer<UInt64>?, _ startT: UnsafeMutablePointer<Double>?, _ readyT: UnsafeMutablePointer<Double>?) -> Int32 {
    return DepthParallaxEngine.shared.metaRead(gen: gen, jobID: jobID, startT: startT, readyT: readyT)
}

@_cdecl("PXDepthParallaxCopyLatest")
public func PXDepthParallaxCopyLatest(_ dst: UnsafeMutableRawPointer?, _ w: UnsafeMutablePointer<Int32>?, _ h: UnsafeMutablePointer<Int32>?,
                                      _ gen: UnsafeMutablePointer<UInt64>?, _ copied: UnsafeMutablePointer<Int32>?,
                                      _ hx: UnsafeMutablePointer<Float>?, _ hy: UnsafeMutablePointer<Float>?,
                                      _ trk: UnsafeMutablePointer<Int32>?, _ hz: UnsafeMutablePointer<Float>?) -> Int32 {
    return DepthParallaxEngine.shared.copyLatest(dst: dst, w: w, h: h, gen: gen, copied: copied, hx: hx, hy: hy, trk: trk, hz: hz, jobID: nil)
}

@_cdecl("PXDepthParallaxSubmitV2")
public func PXDepthParallaxSubmitV2(_ pb: CVPixelBuffer?, _ jobID: UInt64) -> Int32 {
    guard let pb else { return 0 }
    DepthParallaxEngine.shared.submit(pb, jobID: jobID)
    return 1
}

@_cdecl("PXDepthParallaxCopyLatestV2")
public func PXDepthParallaxCopyLatestV2(_ dst: UnsafeMutableRawPointer?, _ w: UnsafeMutablePointer<Int32>?, _ h: UnsafeMutablePointer<Int32>?,
                                      _ gen: UnsafeMutablePointer<UInt64>?, _ copied: UnsafeMutablePointer<Int32>?,
                                      _ hx: UnsafeMutablePointer<Float>?, _ hy: UnsafeMutablePointer<Float>?,
                                      _ trk: UnsafeMutablePointer<Int32>?, _ hz: UnsafeMutablePointer<Float>?,
                                      _ jobID: UnsafeMutablePointer<UInt64>?) -> Int32 {
    return DepthParallaxEngine.shared.copyLatest(dst: dst, w: w, h: h, gen: gen, copied: copied, hx: hx, hy: hy, trk: trk, hz: hz, jobID: jobID)
}

@_cdecl("PXDepthParallaxSetRangeFrozen")
public func PXDepthParallaxSetRangeFrozen(_ frozen: Int32) {
    DepthParallaxEngine.shared.setRangeFrozen(frozen != 0)
}

@_cdecl("PXDepthParallaxResetDepthRange")
public func PXDepthParallaxResetDepthRange() {
    DepthParallaxEngine.shared.resetDepthRange()
}

@_cdecl("PXDepthParallaxStats")
public func PXDepthParallaxStats(_ inferEma: UnsafeMutablePointer<Float>?, _ inferLast: UnsafeMutablePointer<Float>?,
                                 _ inN: UnsafeMutablePointer<Int32>?, _ eN: UnsafeMutablePointer<Int32>?,
                                 _ mState: UnsafeMutablePointer<Int32>?, _ lMs: UnsafeMutablePointer<Float>?,
                                 _ fmt: UnsafeMutablePointer<UInt32>?, _ faces: UnsafeMutablePointer<Int32>?) -> Int32 {
    return DepthParallaxEngine.shared.stats(inferEma: inferEma, inferLast: inferLast, inN: inN, eN: eN, mState: mState, lMs: lMs, fmt: fmt, faces: faces)
}

// IQ-054 (6698): Device-Motion Parallax via CoreMotion (relative Quaternion -> Roll um Display-Normalachse)
final class DeviceTiltTracker {
    static let shared = DeviceTiltTracker()
    private let mm = CMMotionManager()
    private let lock = NSLock()
    private var q0: CMQuaternion?
    private var ux: Double = 0
    private var active = false
    private var lastT: Double = 0
    private let deadDeg = 0.7
    private let fullDeg = 5.0
    private let tau = 0.03

    func setActive(_ on: Bool) {
        lock.lock()
        if on == active { lock.unlock(); return }
        active = on
        lock.unlock()
        if on {
            q0 = nil; ux = 0; lastT = 0
            guard mm.isDeviceMotionAvailable else { return }
            mm.deviceMotionUpdateInterval = 1.0 / 60.0
            mm.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: .main) { [weak self] dm, _ in self?.onMotion(dm) }
        } else {
            mm.stopDeviceMotionUpdates()
            lock.lock(); q0 = nil; ux = 0; lock.unlock()
        }
    }

    private func onMotion(_ dm: CMDeviceMotion?) {
        guard let dm = dm else { return }
        let q = dm.attitude.quaternion
        lock.lock()
        if q0 == nil { q0 = q; lastT = dm.timestamp; lock.unlock(); return }
        guard let a = q0 else { lock.unlock(); return }
        let bw = a.w, bx = -a.x, by = -a.y, bz = -a.z
        let cw = q.w, cx = q.x, cy = q.y, cz = q.z
        let w = bw * cw - bx * cx - by * cy - bz * cz
        let x = bw * cx + bx * cw + by * cz - bz * cy
        let y = bw * cy - bx * cz + by * cw + bz * cx
        let z = bw * cz + bx * cy - by * cx + bz * cw
        let roll = atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)) * 180.0 / Double.pi
        let ar = abs(roll)
        var eff = 0.0
        if ar > deadDeg { eff = min(1.0, (ar - deadDeg) / (fullDeg - deadDeg)) * (roll < 0 ? -1.0 : 1.0) }
        let now = dm.timestamp
        let dt = lastT > 0 ? max(0.0, min(0.1, now - lastT)) : 0.016
        lastT = now
        let alpha = 1.0 - exp(-dt / tau)
        ux = ux + alpha * (eff - ux)
        lock.unlock()
    }

    func getX() -> Float {
        lock.lock(); defer { lock.unlock() }
        return Float(ux)
    }
}

@_cdecl("PXDeviceTiltSetActive")
public func PXDeviceTiltSetActive(_ on: Int32) {
    DeviceTiltTracker.shared.setActive(on != 0)
}

@_cdecl("PXDeviceTiltGetX")
public func PXDeviceTiltGetX() -> Float {
    DeviceTiltTracker.shared.getX()
}

// IQ-055/058 (6699/6714): ARKit TrueDepth Head Pose Provider (Cyclopean Eye Midpoint, worldAlignment .camera)
// 6714: One-Euro-Filter (minCutoff 1.0 Hz, beta 0.035), Deadzone 1.0 mm, Ringpuffer 4 Samples mit ARFrame-Zeitstempel,
// Pose-Alter <= 80 ms (sonst ungueltig -> keine Parallaxe), max 12 ms Praediktion, max 25 mm Offset.
final class PXOneEuroFilter1D {
    var minCutoff: Double = 1.0
    var beta: Double = 0.035
    var dCutoff: Double = 1.0
    private var xPrev: Double = 0
    private var dxPrev: Double = 0
    private var tPrev: Double = -1
    private var primed = false
    func reset() { primed = false; xPrev = 0; dxPrev = 0; tPrev = -1 }
    private func alpha(_ cutoff: Double, _ dt: Double) -> Double {
        let tau = 1.0 / (2.0 * Double.pi * max(cutoff, 1e-3))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))
    }
    func filter(_ x: Double, _ t: Double) -> Double {
        if !primed || t <= tPrev { primed = true; xPrev = x; dxPrev = 0; tPrev = t; return x }
        let dt = t - tPrev
        let dx = (x - xPrev) / dt
        let aD = alpha(dCutoff, dt)
        let dxHat = aD * dx + (1.0 - aD) * dxPrev
        let cutoff = minCutoff + beta * abs(dxHat)
        let a = alpha(cutoff, dt)
        let xHat = a * x + (1.0 - a) * xPrev
        xPrev = xHat; dxPrev = dxHat; tPrev = t
        return xHat
    }
}

final class PXHeadTracker: NSObject, ARSessionDelegate {
    static let shared = PXHeadTracker()
    private let session = ARSession()
    private let q = DispatchQueue(label: "px.headtracking.queue", qos: .userInteractive)
    private let lock = NSLock()
    private var running = false
    private var refSamples: [SIMD3<Float>] = []
    private var refX: Float = 0
    private var refY: Float = 0
    private var refSet = false
    private var filtX = PXOneEuroFilter1D()
    private var filtY = PXOneEuroFilter1D()
    private var ring: [(x: Float, y: Float, z: Float, t: TimeInterval)] = []
    private var havePose = false
    private var lostCount = 0
    private var recenterCount = 0
    private var wasTracked = false
    private var fpsEma: Double = 0
    private var lastFrameT: TimeInterval = 0

    func start() {
        lock.lock()
        if running { lock.unlock(); return }
        running = true
        refSamples.removeAll(); refSet = false; havePose = false; lostCount = 0; recenterCount = 0; fpsEma = 0; lastFrameT = 0; wasTracked = false
        ring.removeAll(); filtX.reset(); filtY.reset()
        lock.unlock()
        guard ARFaceTrackingConfiguration.isSupported else { return }
        let cfg = ARFaceTrackingConfiguration()
        cfg.worldAlignment = .camera
        cfg.isLightEstimationEnabled = false
        cfg.maximumNumberOfTrackedFaces = 1
        cfg.isWorldTrackingEnabled = false
        session.delegate = self
        session.delegateQueue = q
        session.run(cfg, options: [.resetTracking, .removeExistingAnchors])
    }

    func stop() {
        lock.lock()
        if !running { lock.unlock(); return }
        running = false; havePose = false
        ring.removeAll()
        lock.unlock()
        session.pause()
    }

    func recenter() {
        lock.lock()
        refSamples.removeAll(); refSet = false; recenterCount += 1
        ring.removeAll(); filtX.reset(); filtY.reset()
        lock.unlock()
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let now = ProcessInfo.processInfo.systemUptime
        let face = frame.anchors.compactMap { $0 as? ARFaceAnchor }.first(where: { $0.isTracked })
        let ft = frame.timestamp
        lock.lock()
        guard running else { lock.unlock(); return }
        if lastFrameT > 0 {
            let dt = now - lastFrameT
            if dt > 0.001 { let inst = 1.0 / dt; fpsEma = fpsEma <= 0 ? inst : (fpsEma * 0.9 + inst * 0.1) }
        }
        lastFrameT = now
        if let f = face {
            let lm = f.transform * f.leftEyeTransform
            let rm = f.transform * f.rightEyeTransform
            let le = SIMD3<Float>(lm.columns.3.x, lm.columns.3.y, lm.columns.3.z)
            let re = SIMD3<Float>(rm.columns.3.x, rm.columns.3.y, rm.columns.3.z)
            let eyeRaw = (le + re) * 0.5 * 1000.0
            let eyeZ = abs(eyeRaw.z)
            if eyeZ >= 250 && eyeZ <= 800 {
                let eye = SIMD3<Float>(eyeRaw.x, eyeRaw.y, eyeZ)
                if !refSet {
                    refSamples.append(eye)
                    if refSamples.count >= 30 {
                        let xs = refSamples.map { $0.x }.sorted()
                        let ys = refSamples.map { $0.y }.sorted()
                        refX = xs[xs.count / 2]
                        refY = ys[ys.count / 2]
                        refSet = true
                        filtX.reset(); filtY.reset(); ring.removeAll()
                    }
                }
                if refSet {
                    let rx = Double(eye.x - refX)
                    let ry = Double(eye.y - refY)
                    var fx = Float(filtX.filter(rx, ft))
                    var fy = Float(filtY.filter(ry, ft))
                    if abs(fx) < 1.0 { fx = 0 }
                    if abs(fy) < 1.0 { fy = 0 }
                    ring.append((fx, fy, eyeZ, ft))
                    if ring.count > 4 { ring.removeFirst(ring.count - 4) }
                    havePose = true
                }
                wasTracked = true
            }
        } else if wasTracked {
            lostCount += 1
            wasTracked = false
        }
        lock.unlock()
    }

    func read(_ out: UnsafeMutablePointer<Float>) {
        let now = ProcessInfo.processInfo.systemUptime
        lock.lock()
        let runningL = running
        let validRef = refSet && havePose
        var ageMS = 9999.0
        var x: Float = 0
        var y: Float = 0
        var z: Float = 0
        var valid: Float = 0
        if validRef, let last = ring.last {
            ageMS = max(0.0, (now - last.t) * 1000.0)
            z = last.z
            if ageMS <= 80.0 {
                var px = last.x
                var py = last.y
                if ring.count >= 2 {
                    let prev = ring[ring.count - 2]
                    let dt = last.t - prev.t
                    if dt > 0.002 && dt < 0.2 {
                        let tPred = min(ageMS / 1000.0, 0.012)
                        var vx = (last.x - prev.x) / Float(dt)
                        var vy = (last.y - prev.y) / Float(dt)
                        let vm = sqrt(vx * vx + vy * vy)
                        if vm > 600.0 { let s = 600.0 / vm; vx *= s; vy *= s }
                        px += vx * Float(tPred)
                        py += vy * Float(tPred)
                    }
                }
                let r = sqrt(px * px + py * py)
                if r > 25.0 { let s = 25.0 / r; px *= s; py *= s }
                x = px; y = py; valid = 1
            }
        }
        let fps = Float(fpsEma)
        let lost = Float(lostCount)
        let rec = Float(recenterCount)
        let st: Float = valid > 0.5 ? 2 : (runningL ? 1 : 0)
        lock.unlock()
        out[0] = x; out[1] = y; out[2] = z; out[3] = Float(ageMS); out[4] = fps; out[5] = lost; out[6] = rec; out[7] = valid; out[8] = st
    }
}

@_cdecl("PXHeadTrackingStart")
public func PXHeadTrackingStart() { PXHeadTracker.shared.start() }

@_cdecl("PXHeadTrackingStop")
public func PXHeadTrackingStop() { PXHeadTracker.shared.stop() }

@_cdecl("PXHeadTrackingRecenter")
public func PXHeadTrackingRecenter() { PXHeadTracker.shared.recenter() }

@_cdecl("PXHeadTrackingRead")
public func PXHeadTrackingRead(_ out: UnsafeMutablePointer<Float>?) {
    guard let out = out else { return }
    PXHeadTracker.shared.read(out)
}
