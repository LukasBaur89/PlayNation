import Foundation
import ReplayKit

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
