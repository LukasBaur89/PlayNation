// A64.1 CoreMLProbe: eigenstaendige Diagnose-App (NICHT im Shipping-Target).
// Misst A64ResidualV0 (mlprogram, 1x5x540x960 -> 1x5x540x960) auf dem echten iPad M1:
// Ladezeit, erste Prediction, Warm-up, P50/P95 (bis 500 Laeufe), Compute-Plan-Zuordnung, Speicher, Thermal.
// Ergebnis: Documents/a64_probe.json
import UIKit
import Foundation
import CoreML
import QuartzCore
import Darwin
import Metal

private func probeFootprintMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<integer_t>.stride)
    let kr = withUnsafeMutablePointer(to: &info) { ptr -> kern_return_t in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr -> kern_return_t in
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
        }
    }
    if kr != KERN_SUCCESS { return -1.0 }
    return Double(info.phys_footprint) / 1048576.0
}
private func san(_ d: Double) -> Double { d.isFinite ? d : -1.0 }
private func pct(_ a: [Double], _ p: Double) -> Double {
    if a.isEmpty { return -1.0 }
    let s = a.sorted()
    let f = Double(s.count - 1) * p
    let i = min(s.count - 1, max(0, Int(f.rounded())))
    return s[i]
}
private func devName(_ d: MLComputeDevice) -> String {
    switch d {
    case .cpu: return "cpu"
    case .gpu: return "gpu"
    case .neuralEngine: return "ane"
    default: return "other"
    }
}
private func computePlan(url: URL, units: MLComputeUnits) -> [String: Any] {
    let cfg = MLModelConfiguration(); cfg.computeUnits = units
    let sem = DispatchSemaphore(value: 0)
    var res: [String: Any] = ["err": "timeout"]
    Task.detached {
        do {
            let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
            var out: [String: Any] = [:]
            switch plan.modelStructure {
            case .program(let prog):
                var counts: [String: Int] = [:]
                var total = 0
                var sample: [[String: Any]] = []
                func walk(_ block: MLModelStructure.Program.Block) {
                    for op in block.operations {
                        total += 1
                        var dev = "none"
                        if let u = plan.deviceUsage(for: op) { dev = devName(u.preferred) }
                        counts[dev, default: 0] += 1
                        if sample.count < 16 { sample.append(["op": op.operatorName, "dev": dev]) }
                        for b in op.blocks { walk(b) }
                    }
                }
                for (_, fn) in prog.functions { walk(fn.block) }
                out = ["kind": "program", "totalOps": total, "byDevice": counts, "opsSample": sample]
            case .neuralNetwork(_):
                out = ["kind": "neuralNetwork"]
            case .pipeline(_):
                out = ["kind": "pipeline"]
            default:
                out = ["kind": "unsupported"]
            }
            res = out
        } catch {
            res = ["err": "\(error)"]
        }
        sem.signal()
    }
    _ = sem.wait(timeout: .now() + 45)
    return res
}
private func writeProbeJSON(_ obj: [String: Any]) {
    guard let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
    let url = dir.appendingPathComponent("a64_probe.json")
    if let d = try? JSONSerialization.data(withJSONObject: obj, options: []) {
        try? d.write(to: url, options: .atomic)
    }
}

private func runProbe(label: UILabel?) {
    var out: [String: Any] = [:]
    out["t"] = Date().timeIntervalSince1970
    out["ios"] = ProcessInfo.processInfo.operatingSystemVersionString
    out["memStartMB"] = san(probeFootprintMB())
    out["thermalStart"] = ProcessInfo.processInfo.thermalState.rawValue
    guard let modelURL = Bundle.main.url(forResource: "A64ResidualV0", withExtension: "mlmodelc") else {
        out["err"] = "model A64ResidualV0.mlmodelc missing"
        writeProbeJSON(out)
        DispatchQueue.main.async { label?.text = "model missing" }
        return
    }
    out["modelURL"] = modelURL.lastPathComponent
    let H = 540, W = 960, C = 5
    let shape: [NSNumber] = [NSNumber(value: 1), NSNumber(value: C), NSNumber(value: H), NSNumber(value: W)]
    guard let inputMA = try? MLMultiArray(shape: shape, dataType: .float32) else {
        out["err"] = "input alloc failed"
        writeProbeJSON(out)
        return
    }
    let n = C * H * W
    let ptr = inputMA.dataPointer.bindMemory(to: Float.self, capacity: n)
    let plane = H * W
    for y in 0..<H {
        for x in 0..<W {
            let fx = Float(x), fy = Float(y)
            let base = 0.5 + 0.22 * sin(fx * 0.051 + fy * 0.031) * cos(fy * 0.041) + 0.10 * sin((fx + fy) * 0.113) + 0.06 * sin(fx * 0.21 - fy * 0.17)
            let b = max(0.0, min(1.0, base))
            for c in 0..<C { ptr[c * plane + y * W + x] = max(0.0, min(1.0, b + Float(c) * 0.011)) }
        }
    }
    let dict: [String: Any] = ["input": inputMA]
    guard let provider = try? MLDictionaryFeatureProvider(dictionary: dict) else {
        out["err"] = "provider create failed"
        writeProbeJSON(out)
        return
    }
    let configs: [(String, MLComputeUnits)] = [("cpuAndNeuralEngine", .cpuAndNeuralEngine), ("all", .all), ("cpuOnly", .cpuOnly)]
    var results: [String: Any] = [:]
    for (cname, cu) in configs {
        var r: [String: Any] = [:]
        let cfg = MLModelConfiguration(); cfg.computeUnits = cu
        let t0 = CACurrentMediaTime()
        var model: MLModel? = nil
        do { model = try MLModel(contentsOf: modelURL, configuration: cfg) } catch { r["loadErr"] = "\(error)" }
        r["loadMs"] = san((CACurrentMediaTime() - t0) * 1000.0)
        r["memAfterLoadMB"] = san(probeFootprintMB())
        if let m = model {
            r["computePlan"] = computePlan(url: modelURL, units: cu)
            var warm: [Double] = []
            for i in 0..<10 {
                let w0 = CACurrentMediaTime()
                do { _ = try m.prediction(from: provider) } catch { r["warmErr"] = "\(error)"; break }
                let wms = (CACurrentMediaTime() - w0) * 1000.0
                if i == 0 { r["firstPredMs"] = san(wms) }
                warm.append(san(wms))
            }
            r["warmupMs"] = warm
            var times: [Double] = []
            let b0 = CACurrentMediaTime()
            for i in 0..<500 {
                if i >= 25 && (CACurrentMediaTime() - b0) > 8.0 { break }
                let x0 = CACurrentMediaTime()
                do {
                    let o = try m.prediction(from: provider)
                    if i == 0 {
                        r["outNames"] = Array(o.featureNames).sorted()
                        if let fv = o.featureValue(for: "output"), let ma = fv.multiArrayValue { r["outShape"] = ma.shape.map { $0.intValue } }
                        if let fv2 = o.featureValue(for: "var_124"), let ma2 = fv2.multiArrayValue { r["outShape2"] = ma2.shape.map { $0.intValue } }
                    }
                } catch { r["predErr"] = "\(error)"; break }
                times.append((CACurrentMediaTime() - x0) * 1000.0)
            }
            r["n"] = times.count
            r["p50ms"] = san(pct(times, 0.5))
            r["p95ms"] = san(pct(times, 0.95))
            r["minMs"] = san(times.min() ?? -1.0)
            r["maxMs"] = san(times.max() ?? -1.0)
            r["meanMs"] = san(times.isEmpty ? -1.0 : times.reduce(0.0, +) / Double(times.count))
        }
        results[cname] = r
        DispatchQueue.main.async { label?.text = "gemessen: \(cname)" }
    }
    out["configs"] = results
    out["memEndMB"] = san(probeFootprintMB())
    out["thermalEnd"] = ProcessInfo.processInfo.thermalState.rawValue
    out["done"] = Date().timeIntervalSince1970
    writeProbeJSON(out)
    DispatchQueue.main.async { label?.text = "CoreMLProbe fertig" }
}

@UIApplicationMain
class AppDelegate: UIResponder, UIApplicationDelegate {
    var window: UIWindow?
    func application(_ application: UIApplication, didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        let w = UIWindow(frame: UIScreen.main.bounds)
        let vc = UIViewController()
        vc.view.backgroundColor = UIColor.black
        let lbl = UILabel(frame: UIScreen.main.bounds)
        lbl.textColor = UIColor.white
        lbl.textAlignment = .center
        lbl.numberOfLines = 0
        lbl.text = "CoreMLProbe startet..."
        vc.view.addSubview(lbl)
        w.rootViewController = vc
        w.makeKeyAndVisible()
        self.window = w
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 1.5) {
            runProbe(label: lbl)
        }
        return true
    }
}
