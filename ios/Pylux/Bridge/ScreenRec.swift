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
        Task {
            do {
                let url = try await RPScreenRecorder.shared().stopRecording()
                guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
                let dst = docs.appendingPathComponent("rec.mov")
                try? FileManager.default.removeItem(at: dst)
                do {
                    try FileManager.default.moveItem(at: url, to: dst)
                } catch {
                    try FileManager.default.copyItem(at: url, to: dst)
                }
                UserDefaults.standard.set("stopped", forKey: "px.recState")
            } catch {
                UserDefaults.standard.set("stopErr:\(error.localizedDescription)", forKey: "px.recState")
            }
        }
    }
}
