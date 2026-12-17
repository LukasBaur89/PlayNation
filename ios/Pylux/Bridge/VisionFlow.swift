import Foundation
import Vision
import CoreVideo
import CoreImage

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
                if let obs = try await req.perform(on: pixelBuffer) {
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
                            row[1] = f.1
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
public func PXVisionSubmit(_ src: CVPixelBuffer, _ acc: Int32) {
    if #available(iOS 18.0, *) {
        if sharedVisionBridge == nil { sharedVisionBridge = VisionFlowBridge() }
        sharedVisionBridge?.submit(src, accuracy: Int(acc))
    }
}

@_cdecl("PXVisionLatest")
public func PXVisionLatest() -> CVPixelBuffer? {
    if #available(iOS 18.0, *) { return sharedVisionBridge?.latestPixelBuffer }
    return nil
}

@_cdecl("PXVisionDivisor")
public func PXVisionDivisor() -> UInt64 {
    if #available(iOS 18.0, *) { return sharedVisionBridge?.latestDivisor ?? 1 }
    return 1
}

@_cdecl("PXVisionOK")
public func PXVisionOK() -> Int32 {
    if #available(iOS 18.0, *) { return (sharedVisionBridge?.ok ?? false) ? 1 : 0 }
    return 0
}

@_cdecl("PXVisionFmt")
public func PXVisionFmt() -> UInt32 {
    if #available(iOS 18.0, *) { return sharedVisionBridge?.chosenFormat ?? 0 }
    return 0
}

// 6396fix8: C-Bridge statt NSClassFromString-Raten

@available(iOS 18.0, *)
@objc public final class VisionFlowBridge: NSObject {
    private var tracker: VisionFlowTracker?
    private var queue = DispatchQueue(label: "px.visionflow", qos: .userInitiated)
    private var busy = false
    private var lastGen: UInt64 = 0
    private var gen: UInt64 = 0

    @objc public var latestPixelBuffer: CVPixelBuffer?
    @objc public var latestDivisor: UInt64 = 1
    @objc public var chosenFormat: OSType = 0
    @objc public var ok: Bool = false

    @objc public func submit(_ pixelBuffer: CVPixelBuffer, accuracy: Int) {
        guard !busy else { return }
        busy = true
        gen &+= 1
        let myGen = gen
        queue.async { [weak self] in
            guard let self else { return }
            if self.tracker == nil { self.tracker = VisionFlowTracker() }
            let pb = self.tracker?.flow(from: pixelBuffer, accuracy: accuracy)
            DispatchQueue.main.async {
                if let pb {
                    if self.latestPixelBuffer != nil { self.latestPixelBuffer = nil }
                    self.latestPixelBuffer = pb
                    let div = self.lastGen == 0 ? 1 : max(1, myGen &- self.lastGen)
                    self.latestDivisor = div
                    self.lastGen = myGen
                    self.chosenFormat = self.tracker?.chosenFormat ?? 0
                    self.ok = true
                }
                self.busy = false
            }
        }
    }
}
