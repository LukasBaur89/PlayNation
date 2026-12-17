import Foundation
import Vision
import CoreVideo
import CoreImage

// 6396: Apple Vision Dense Optical Flow (iOS 18+, pixelBuffer iOS 27+).
// Stateful: eine Request-Instanz wird sequentiell mit Frames gefuettert.
// Neue Vision-API: perform(on:) async gibt die Observation direkt zurueck.
@available(iOS 18.0, *)
public final class VisionFlowTracker {
    private var request: TrackOpticalFlowRequest?
    public private(set) var chosenFormat: OSType = 0

    public init() {}

    public func flow(from pixelBuffer: CVPixelBuffer, accuracy: Int) -> CVPixelBuffer? {
        if request == nil {
            let req = TrackOpticalFlowRequest()
            if let nf = req.supportedOutputPixelFormatTypes.first(where: { $0 == kCVPixelFormatType_TwoComponent32Float }) {
                req.outputPixelFormatType = nf
                chosenFormat = nf
            } else if let nf = req.supportedOutputPixelFormatTypes.first(where: { $0 == kCVPixelFormatType_128RGBAFloat }) {
                req.outputPixelFormatType = nf
                chosenFormat = nf
            }
            req.computationAccuracy = accuracy == 3 ? .veryHigh : accuracy == 2 ? .high : accuracy == 1 ? .medium : .low
            request = req
        }
        guard let req = request else { return nil }
        var resultPb: CVPixelBuffer? = nil
        let sem = DispatchSemaphore(value: 0)
        Task {
            do {
                let obs = try await req.perform(on: pixelBuffer)
                if #available(iOS 27.0, *) {
                    resultPb = obs.pixelBuffer
                }
            } catch {
                resultPb = nil
            }
            sem.signal()
        }
        sem.wait()
        return resultPb
    }
}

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
