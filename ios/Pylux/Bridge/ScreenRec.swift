import Foundation
import ReplayKit
import AVFoundation
import CoreMedia
import CoreVideo

// 6425: ReplayKit-Aufnahme (Diagnose) ueber die moderne Async-API.
// Start/Stop aus ObjC per NSClassFromString; Zustand in px.recState (Defaults).
@_cdecl("PXScreenRecStart") // 6426 C-Bridge (Muster wie PXVision*)
public func PXScreenRecStart() { ScreenRecHelper.startRecording() }

@_cdecl("PXScreenRecStop") // 6426
public func PXScreenRecStop() { ScreenRecHelper.stopRecording() }

@objc public final class ScreenRecHelper: NSObject {
    @objc public static func startRecording() {
        // 6427: Completion-Paar wie stopRecording(withOutput:) - Async-Start + WithOutput-Stop war ein Mix (Permission-Fehler)
        RPScreenRecorder.shared().startRecording(withMicrophoneEnabled: false) { err in
            UserDefaults.standard.set(err == nil ? "recording" : "startErr:\(err!.localizedDescription)", forKey: "px.recState")
        }
    }

    @objc public static func stopRecording() {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        let dst = docs.appendingPathComponent("rec.mov")
        try? FileManager.default.removeItem(at: dst)
        RPScreenRecorder.shared().stopRecording(withOutput: dst) { err in
            UserDefaults.standard.set(err == nil ? "stopped" : "stopErr:\(err!.localizedDescription)", forKey: "px.recState")
        }
    }
}

// IQ-072 (6733): Robuster Diagnose-Recorder via RPScreenRecorder.startCapture -> AVAssetWriter MP4.
// Der alte startRecording(withMicrophoneEnabled:)-Pfad scheitert auf iOS 26 ("Recording failed to start").
final class PXRec2 {
    static let shared = PXRec2()
    private let q = DispatchQueue(label: "px.rec2.q", qos: .userInitiated)
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var outURL: URL?
    private var recording = false
    private var started = false
    private var frames = 0
    private var drops = 0

    func start() {
        q.async {
            if let w = self.writer {
                if w.status == .writing { w.cancelWriting() }
                self.writer = nil; self.input = nil; self.adaptor = nil; self.started = false
            }
            self.recording = false
            guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
            let url = docs.appendingPathComponent("rec2.mp4")
            try? FileManager.default.removeItem(at: url)
            let settings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: 1920,
                AVVideoHeightKey: 1080,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: 8_000_000,
                    AVVideoMaxKeyFrameIntervalKey: 30
                ]
            ]
            guard let w = try? AVAssetWriter(outputURL: url, fileType: .mp4) else {
                UserDefaults.standard.set("writerFail", forKey: "px.rec2State")
                return
            }
            let inp = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
            inp.expectsMediaDataInRealTime = true
            let attrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA),
                kCVPixelBufferWidthKey as String: 1920,
                kCVPixelBufferHeightKey as String: 1080
            ]
            let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: inp, sourcePixelBufferAttributes: attrs)
            if w.canAdd(inp) { w.add(inp) } else {
                UserDefaults.standard.set("addInputFail", forKey: "px.rec2State")
                return
            }
            self.writer = w; self.input = inp; self.adaptor = ad; self.outURL = url
            self.frames = 0; self.drops = 0; self.started = false; self.recording = true
            UserDefaults.standard.set("starting", forKey: "px.rec2State")
            let rec = RPScreenRecorder.shared()
            rec.isMicrophoneEnabled = false
            rec.startCapture(handler: { [weak self] (sampleType: RPSampleBufferType, sampleBuffer: CMSampleBuffer, error: Error?) in
                guard let self else { return }
                if sampleType == RPSampleBufferType.video {
                    self.q.async { self.append(sampleBuffer) }
                }
            }, completionHandler: { (err: Error?) in
                UserDefaults.standard.set(err == nil ? "recording" : "startErr:\(err!.localizedDescription)", forKey: "px.rec2State")
                if err != nil { self.q.async { self.recording = false } }
            })
        }
    }

    private func append(_ sb: CMSampleBuffer) {
        guard recording, let w = writer, let inp = input, let ad = adaptor else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sb)
        if !pts.isValid { return }
        if !started {
            guard w.status == .unknown, w.startWriting() else { drops += 1; return }
            w.startSession(atSourceTime: pts)
            started = true
        }
        guard w.status == .writing, inp.isReadyForMoreMediaData, let pb = CMSampleBufferGetImageBuffer(sb) else {
            drops += 1
            return
        }
        if ad.append(pb, withPresentationTime: pts) {
            frames += 1
            UserDefaults.standard.set("rec \(frames) drop \(drops)", forKey: "px.rec2State")
        } else {
            drops += 1
        }
    }

    func stop() {
        RPScreenRecorder.shared().stopCapture { (err: Error?) in
            UserDefaults.standard.set(err == nil ? "captureStopped" : "stopErr:\(err!.localizedDescription)", forKey: "px.rec2State")
            self.q.async { self.finish() }
        }
    }

    private func finish() {
        recording = false
        guard let w = writer else { return }
        if started && w.status == .writing {
            input?.markAsFinished()
            let sem = DispatchSemaphore(value: 0)
            w.finishWriting { sem.signal() }
            _ = sem.wait(timeout: .now() + 6)
            if w.status == .failed {
                UserDefaults.standard.set("finishErr:\(w.error?.localizedDescription ?? "?")", forKey: "px.rec2State")
            } else {
                UserDefaults.standard.set("stopped \(frames) drop \(drops)", forKey: "px.rec2State")
            }
        } else {
            if w.status == .writing { w.cancelWriting() }
            UserDefaults.standard.set("stoppedNoStart", forKey: "px.rec2State")
        }
        writer = nil; input = nil; adaptor = nil; started = false
    }
}

@_cdecl("PXRec2Start")
public func PXRec2Start() { PXRec2.shared.start() }

@_cdecl("PXRec2Stop")
public func PXRec2Stop() { PXRec2.shared.stop() }
