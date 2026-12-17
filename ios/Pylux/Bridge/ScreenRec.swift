import Foundation
import ReplayKit

// 6425: ReplayKit-Aufnahme (Diagnose) ueber die moderne Async-API.
// Start/Stop aus ObjC per NSClassFromString; Zustand in px.recState (Defaults).
@objc public final class ScreenRecHelper: NSObject {
    @objc public static func startRecording() {
        Task {
            do {
                try await RPScreenRecorder.shared().startRecording()
                UserDefaults.standard.set("recording", forKey: "px.recState")
            } catch {
                UserDefaults.standard.set("startErr:\(error.localizedDescription)", forKey: "px.recState")
            }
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
