// A64.2 CoreMLProbe: eigenstaendige Diagnose-App (NICHT im Shipping-Target).
// Vollstaendiger Probe-Pfad auf echten Frame-Inhalten:
//   P010-nahe Luma (r16Unorm, 1920x1080, 10-Bit limited code) + Spatial-Basis (rgba16Float 2732x1537)
//   -> Metal-Pre: 2x2-Pixel-Unshuffle in 4 Kanaele + Spatial-Guidance (960x540)
//   -> CoreML A64ResidualV0 (mlprogram fp16, [1,5,540,960])
//   -> Metal-Post: 4 Residual-Kanaele per Pixel-Shuffle auf 1080p rekonstruieren, bilinear auf 2732x1537,
//      Zuverlaessigkeitsmaske anwenden, kontrolliert auf Spatial-Luma addieren; Chroma/HDR unberuehrt.
// Tests: Pixel-Unshuffle-Exaktheit (echtes Frame + Impuls/Kante/Feinmuster), Residual-Injektion (Konstante,
// Impuls, Muster), Null-Modell-Identitaet (Spatial bleibt bitgenau), End-to-End-Latenz, Speicher, Thermal.
// Ergebnis: Documents/a64_probe.json
import UIKit
import Foundation
import CoreML
import QuartzCore
import Darwin
import Metal

private let A64_LOW_W = 960
private let A64_LOW_H = 540
private let A64_FULL_W = 1920
private let A64_FULL_H = 1080
private let A64_OUT_W = 2732
private let A64_OUT_H = 1537
private let A64_LOW_PLANE = A64_LOW_W * A64_LOW_H
private let A64_BUF_BYTES = 5 * A64_LOW_PLANE * 2

private let a64MSL = """
#include <metal_stdlib>
using namespace metal;

kernel void a64_build_spatial(texture2d<float, access::sample> luma [[texture(0)]],
                              texture2d<float, access::write> spatial [[texture(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 2732 || gid.y >= 1537) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(2732.0, 1537.0);
    float y = luma.sample(s, uv).r;
    spatial.write(float4(y, 0.123 + 0.5 * y, 0.456 + 0.25 * y, 0.75), gid);
}

kernel void a64_pre(texture2d<float, access::read> luma [[texture(0)]],
                    texture2d<float, access::sample> spatial [[texture(1)]],
                    device half *outBuf [[buffer(0)]],
                    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960 || gid.y >= 540) return;
    const int W = 960, plane = 960 * 540;
    uint2 p00 = uint2(gid.x * 2, gid.y * 2);
    float c0 = luma.read(p00).r;
    float c1 = luma.read(p00 + uint2(1, 0)).r;
    float c2 = luma.read(p00 + uint2(0, 1)).r;
    float c3 = luma.read(p00 + uint2(1, 1)).r;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
    float g = spatial.sample(s, uv).r;
    int o = int(gid.y) * W + int(gid.x);
    outBuf[o] = half(c0);
    outBuf[plane + o] = half(c1);
    outBuf[2 * plane + o] = half(c2);
    outBuf[3 * plane + o] = half(c3);
    outBuf[4 * plane + o] = half(g);
}

inline float a64_res_at(const device half *inBuf, int ix, int iy) {
    const int plane = 960 * 540;
    ix = max(0, min(1919, ix));
    iy = max(0, min(1079, iy));
    int lx = ix >> 1;
    int ly = iy >> 1;
    int ch = ((iy & 1) << 1) | (ix & 1);
    return float(inBuf[ch * plane + ly * 960 + lx]);
}

inline float a64_low_at(const device half *inBuf, int ch, int lx, int ly) {
    const int plane = 960 * 540;
    lx = max(0, min(959, lx));
    ly = max(0, min(539, ly));
    return float(inBuf[ch * plane + ly * 960 + lx]);
}

kernel void a64_post(const device half *inBuf [[buffer(0)]],
                     texture2d<float, access::sample> spatialIn [[texture(0)]],
                     texture2d<float, access::write> spatialOut [[texture(1)]],
                     constant float &resScale [[buffer(1)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 2732 || gid.y >= 1537) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(2732.0, 1537.0);
    // Residual: 4 Low-Res-Kanaele -> Pixel-Shuffle auf 1920x1080 -> bilinear auf 2732x1537
    float2 f = uv * float2(1920.0, 1080.0) - 0.5;
    int x0 = max(0, min(1918, int(floor(f.x))));
    int y0 = max(0, min(1078, int(floor(f.y))));
    int x1 = x0 + 1, y1 = y0 + 1;
    float wx = clamp(f.x - float(x0), 0.0, 1.0);
    float wy = clamp(f.y - float(y0), 0.0, 1.0);
    float r00 = a64_res_at(inBuf, x0, y0);
    float r10 = a64_res_at(inBuf, x1, y0);
    float r01 = a64_res_at(inBuf, x0, y1);
    float r11 = a64_res_at(inBuf, x1, y1);
    float r = mix(mix(r00, r10, wx), mix(r01, r11, wx), wy);
    // Maske: Low-Res bilinear
    float2 mf = uv * float2(960.0, 540.0) - 0.5;
    int mx0 = max(0, min(958, int(floor(mf.x))));
    int my0 = max(0, min(538, int(floor(mf.y))));
    int mx1 = mx0 + 1, my1 = my0 + 1;
    float mwx = clamp(mf.x - float(mx0), 0.0, 1.0);
    float mwy = clamp(mf.y - float(my0), 0.0, 1.0);
    float m00 = a64_low_at(inBuf, 4, mx0, my0);
    float m10 = a64_low_at(inBuf, 4, mx1, my0);
    float m01 = a64_low_at(inBuf, 4, mx0, my1);
    float m11 = a64_low_at(inBuf, 4, mx1, my1);
    float mask = clamp(mix(mix(m00, m10, mwx), mix(m01, m11, mwx), mwy), 0.0, 1.0);
    float4 base = spatialIn.sample(s, uv);
    float rr = clamp(r, -resScale, resScale);
    float outp = base.r + mask * rr;
    // Nur Luma (R) aendern; G/B/A (Chroma/Alpha) bleiben unveraendert.
    spatialOut.write(float4(outp, base.g, base.b, base.a), gid);
}
"""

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
private func stats(_ a: [Double]) -> [String: Any] {
    return ["n": a.count, "p50": san(pct(a, 0.5)), "p95": san(pct(a, 0.95)),
            "min": san(a.min() ?? -1.0), "max": san(a.max() ?? -1.0),
            "mean": san(a.isEmpty ? -1.0 : a.reduce(0.0, +) / Double(a.count))]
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

private func mkTex(_ dev: MTLDevice, _ w: Int, _ h: Int, _ fmt: MTLPixelFormat, _ usage: MTLTextureUsage, _ storage: MTLStorageMode = .shared) -> MTLTexture? {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
    d.usage = usage
    d.storageMode = storage
    return dev.makeTexture(descriptor: d)
}
private func readRGBAHalfNonR(_ tex: MTLTexture) -> [Float] {
    let w = tex.width, h = tex.height
    var raw = [UInt16](repeating: 0, count: w * h * 4)
    raw.withUnsafeMutableBytes { buf in
        if let p = buf.baseAddress {
            tex.getBytes(p, bytesPerRow: w * 8, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        }
    }
    var out = [Float](repeating: 0, count: w * h * 3)
    for i in 0..<(w * h) {
        out[i * 3 + 0] = Float(Float16(bitPattern: raw[i * 4 + 1]))
        out[i * 3 + 1] = Float(Float16(bitPattern: raw[i * 4 + 2]))
        out[i * 3 + 2] = Float(Float16(bitPattern: raw[i * 4 + 3]))
    }
    return out
}

private func readRGBAHalfR(_ tex: MTLTexture) -> [Float] {
    let w = tex.width, h = tex.height
    var raw = [UInt16](repeating: 0, count: w * h * 4)
    raw.withUnsafeMutableBytes { buf in
        if let p = buf.baseAddress {
            tex.getBytes(p, bytesPerRow: w * 8, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        }
    }
    var out = [Float](repeating: 0, count: w * h)
    for i in 0..<(w * h) {
        out[i] = Float(Float16(bitPattern: raw[i * 4]))
    }
    return out
}
private final class A64Metal {
    let dev: MTLDevice
    let queue: MTLCommandQueue
    let pBuild: MTLComputePipelineState
    let pPre: MTLComputePipelineState
    let pPost: MTLComputePipelineState
    let luma: MTLTexture
    let synLuma: MTLTexture
    let spatialIn: MTLTexture
    let spatialOut: MTLTexture
    let preBuf: MTLBuffer
    let postBuf: MTLBuffer
    let luma8: [UInt8]
    let lumaCodes: [UInt16]

    init?() {
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { return nil }
        guard let lib = try? d.makeLibrary(source: a64MSL, options: nil),
              let fBuild = lib.makeFunction(name: "a64_build_spatial"),
              let fPre = lib.makeFunction(name: "a64_pre"),
              let fPost = lib.makeFunction(name: "a64_post"),
              let pb = try? d.makeComputePipelineState(function: fBuild),
              let pp = try? d.makeComputePipelineState(function: fPre),
              let ps = try? d.makeComputePipelineState(function: fPost) else { return nil }
        guard let lt = mkTex(d, A64_FULL_W, A64_FULL_H, .r16Unorm, [.shaderRead]),
              let st = mkTex(d, A64_FULL_W, A64_FULL_H, .r16Unorm, [.shaderRead]),
              let si = mkTex(d, A64_OUT_W, A64_OUT_H, .rgba16Float, [.shaderRead, .shaderWrite]),
              let so = mkTex(d, A64_OUT_W, A64_OUT_H, .rgba16Float, [.shaderRead, .shaderWrite]),
              let b1 = d.makeBuffer(length: A64_BUF_BYTES, options: .storageModeShared),
              let b2 = d.makeBuffer(length: A64_BUF_BYTES, options: .storageModeShared) else { return nil }
        self.dev = d; self.queue = q; self.pBuild = pb; self.pPre = pp; self.pPost = ps
        self.luma = lt; self.synLuma = st; self.spatialIn = si; self.spatialOut = so
        self.preBuf = b1; self.postBuf = b2

        // Echtes 1920x1080-Luma (grau, 8 Bit) aus dem Bundle -> 10-Bit-limited P010-Code in r16Unorm (MSB-aligned)
        var data: Data? = nil
        if let p = Bundle.main.path(forResource: "A64RealLuma1920x1080", ofType: "raw") {
            data = try? Data(contentsOf: URL(fileURLWithPath: p))
        }
        var gray = [UInt8](repeating: 0, count: A64_FULL_W * A64_FULL_H)
        if let d0 = data, d0.count == gray.count { d0.copyBytes(to: &gray, count: gray.count) }
        var codes = [UInt16](repeating: 0, count: gray.count)
        var u16 = [UInt16](repeating: 0, count: gray.count)
        for i in 0..<gray.count {
            let c = UInt16(64.0 + 876.0 * Double(gray[i]) / 255.0 + 0.5)
            codes[i] = c
            u16[i] = c << 6
        }
        self.luma8 = gray
        self.lumaCodes = codes
        u16.withUnsafeBytes { raw in
            if let p = raw.baseAddress { lt.replace(region: MTLRegionMake2D(0, 0, A64_FULL_W, A64_FULL_H), mipmapLevel: 0, withBytes: p, bytesPerRow: A64_FULL_W * 2) }
        }
        // Synthetisches Testbild: Impuls (2x2), Kante, Feinmuster
        var syn = [UInt16](repeating: UInt16(64 << 6), count: gray.count)
        let setPx: (Int, Int, UInt16) -> Void = { x, y, code in
            if x >= 0 && x < A64_FULL_W && y >= 0 && y < A64_FULL_H { syn[y * A64_FULL_W + x] = code << 6 }
        }
        setPx(100, 100, 900); setPx(101, 100, 300); setPx(100, 101, 600); setPx(101, 101, 200)
        for y in 380..<421 { for x in 100..<1800 { setPx(x, y, x < 960 ? 200 : 800) } }
        for y in 600..<680 { for x in 600..<760 { setPx(x, y, ((x + y) & 1) == 0 ? 900 : 100) } }
        syn.withUnsafeBytes { raw in
            if let p = raw.baseAddress { st.replace(region: MTLRegionMake2D(0, 0, A64_FULL_W, A64_FULL_H), mipmapLevel: 0, withBytes: p, bytesPerRow: A64_FULL_W * 2) }
        }
        // Spatial-Basis aus echtem Luma-Inhalt aufbauen (RGBA16Float 2732x1537)
        buildSpatial()
    }

    private func dispatch(_ cb: MTLCommandBuffer, _ pipe: MTLComputePipelineState, _ w: Int, _ h: Int, _ cfg: (MTLComputeCommandEncoder) -> Void) {
        guard let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pipe)
        cfg(enc)
        let tw = max(1, min(pipe.threadExecutionWidth, w))
        let th = max(1, min(pipe.maxTotalThreadsPerThreadgroup / tw, h))
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
        enc.endEncoding()
    }

    private func buildSpatial() {
        guard let cb = queue.makeCommandBuffer() else { return }
        dispatch(cb, pBuild, A64_OUT_W, A64_OUT_H) { e in
            e.setTexture(self.luma, index: 0)
            e.setTexture(self.spatialIn, index: 1)
        }
        cb.commit(); cb.waitUntilCompleted()
    }

    func runPre(lumaTex: MTLTexture? = nil, outBuf: MTLBuffer? = nil, wait: Bool = true) -> (gpuMs: Double, wallMs: Double) {
        guard let cb = queue.makeCommandBuffer() else { return (-1, -1) }
        let t0 = CACurrentMediaTime()
        dispatch(cb, pPre, A64_LOW_W, A64_LOW_H) { e in
            e.setTexture(lumaTex ?? self.luma, index: 0)
            e.setTexture(self.spatialIn, index: 1)
            e.setBuffer(outBuf ?? self.preBuf, offset: 0, index: 0)
        }
        cb.commit()
        if wait { cb.waitUntilCompleted() }
        return ((cb.gpuEndTime - cb.gpuStartTime) * 1000.0, (CACurrentMediaTime() - t0) * 1000.0)
    }

    func runPost(buf: MTLBuffer, scale: Float) -> (gpuMs: Double, wallMs: Double) {
        guard let cb = queue.makeCommandBuffer() else { return (-1, -1) }
        let t0 = CACurrentMediaTime()
        var s = scale
        dispatch(cb, pPost, A64_OUT_W, A64_OUT_H) { e in
            e.setBuffer(buf, offset: 0, index: 0)
            e.setTexture(self.spatialIn, index: 0)
            e.setTexture(self.spatialOut, index: 1)
            e.setBytes(&s, length: 4, index: 1)
        }
        cb.commit(); cb.waitUntilCompleted()
        return ((cb.gpuEndTime - cb.gpuStartTime) * 1000.0, (CACurrentMediaTime() - t0) * 1000.0)
    }
}

private func fillPostBuf(_ ptr: UnsafeMutablePointer<UInt16>, constRes: [Float]?, mask: (Int, Int) -> Float, res: ((Int, Int, Int) -> Float)? = nil) {
    for y in 0..<A64_LOW_H {
        for x in 0..<A64_LOW_W {
            let o = y * A64_LOW_W + x
            for c in 0..<4 {
                let v = res?(x, y, c) ?? constRes?[c] ?? 0.0
                ptr[c * A64_LOW_PLANE + o] = Float16(v).bitPattern
            }
            ptr[4 * A64_LOW_PLANE + o] = Float16(mask(x, y)).bitPattern
        }
    }
}

private func runMetalSection() -> [String: Any] {
    var res: [String: Any] = [:]
    guard let mtl = A64Metal() else { res["err"] = "metal init failed"; return res }
    res["device"] = mtl.dev.name
    res["realFrameSource"] = "A64RealLuma1920x1080.raw (dataset3/ref/f043.png, gray8 -> P010 10-bit limited)"
    res["realFrameLoaded"] = mtl.luma8.contains { $0 != 0 }
    res["formats"] = ["luma": "r16Unorm 1920x1080", "spatial": "rgba16Float 2732x1537", "residualBuf": "half[5,540,960]"]

    // ---- 1) Pre: Pixel-Unshuffle-Exaktheit auf echtem Frame
    _ = mtl.runPre()
    let prePtr = mtl.preBuf.contents().bindMemory(to: UInt16.self, capacity: 5 * A64_LOW_PLANE)
    var maxPreErr = 0.0
    var checked = 0
    var guideMin = Double.greatestFiniteMagnitude, guideMax = -Double.greatestFiniteMagnitude, guideSum = 0.0
    for y in stride(from: 0, to: A64_LOW_H, by: 17) {
        for x in stride(from: 0, to: A64_LOW_W, by: 19) {
            let o = y * A64_LOW_W + x
            for c in 0..<4 {
                let sx = x * 2 + (c & 1), sy = y * 2 + ((c >> 1) & 1)
                let expect = Double(mtl.lumaCodes[sy * A64_FULL_W + sx]) / 1023.984
                let got = Double(Float(Float16(bitPattern: prePtr[c * A64_LOW_PLANE + o])))
                let e = abs(got - expect)
                if e > maxPreErr { maxPreErr = e }
                checked += 1
            }
            let g = Double(Float(Float16(bitPattern: prePtr[4 * A64_LOW_PLANE + o])))
            if g < guideMin { guideMin = g }
            if g > guideMax { guideMax = g }
            guideSum += g
        }
    }
    res["preRealFrame"] = ["desc": "2x2 Pixel-Unshuffle echtes Frame: preBuf[c] == Luma[2x+dx,2y+dy]",
                           "checkedValues": checked, "maxAbsErr": san(maxPreErr),
                           "guideMin": san(guideMin), "guideMax": san(guideMax), "guideMean": san(guideSum / Double(checked)), "passed": maxPreErr < 0.002]

    // ---- 2) Pre: synthetisches Impuls/Kante/Feinmuster
    _ = mtl.runPre(lumaTex: mtl.synLuma)
    var synErr = 0.0
    let tests: [(Int, Int, Int, UInt16)] = [
        (50, 50, 0, 900), (50, 50, 1, 300), (50, 50, 2, 600), (50, 50, 3, 200),
        (479, 200, 0, 200), (479, 200, 1, 200), (480, 200, 0, 800), (480, 200, 1, 800),
        (300, 300, 0, 900), (300, 300, 1, 100), (300, 300, 2, 100), (300, 300, 3, 900)
    ]
    for (lx, ly, ch, code) in tests {
        let expect = Double(code) / 1023.984
        let got = Double(Float(Float16(bitPattern: prePtr[ch * A64_LOW_PLANE + ly * A64_LOW_W + lx])))
        let e = abs(got - expect)
        if e > synErr { synErr = e }
    }
    res["preSynthetic"] = ["desc": "Impuls 2x2 (900/300/600/200), Kante 200|800, 1px-Schachbrett 900/100 -> Unshuffle exakt",
                           "tests": tests.count, "maxAbsErr": san(synErr), "passed": synErr < 0.002]

    // ---- 3) Post: Residual-Injektion (Konstante, Impuls, Muster)
    let base = readRGBAHalfR(mtl.spatialIn)
    let baseChroma = readRGBAHalfNonR(mtl.spatialIn)
    let postPtr = mtl.postBuf.contents().bindMemory(to: UInt16.self, capacity: 5 * A64_LOW_PLANE)

    // 3a) Maske links 1 / rechts 0, alle 4 Residuen +0.05
    fillPostBuf(postPtr, constRes: [0.05, 0.05, 0.05, 0.05], mask: { x, _ in x < 480 ? 1.0 : 0.0 })
    _ = mtl.runPost(buf: mtl.postBuf, scale: 0.12)
    var out = readRGBAHalfR(mtl.spatialOut)
    var leftSum = 0.0, leftMax = 0.0, rightMax = 0.0
    var leftN = 0.0, rightN = 0.0
    for y in 0..<A64_OUT_H {
        for x in 0..<A64_OUT_W {
            let o = y * A64_OUT_W + x
            let d = Double(out[o] - base[o])
            if x < 1350 { leftSum += d; leftN += 1; if d > leftMax { leftMax = d } }
            else if x > 1380 { if abs(d) > rightMax { rightMax = abs(d) }; rightN += 1 }
        }
    }
    res["postInjectMask"] = ["desc": "links x<1350 Maske=1 Residuum=+0.05 (erwartet +0.05), rechts x>1380 Maske=0 (erwartet 0); 1350..1380 = bilineare Maskenblende",
                             "leftMeanDiff": san(leftSum / max(1.0, leftN)), "leftMaxDiff": san(leftMax),
                             "rightMaxAbsDiff": san(rightMax), "leftN": Int(leftN), "rightN": Int(rightN),
                             "passed": abs(leftSum / max(1.0, leftN) - 0.05) < 0.002 && leftMax <= 0.052 && rightMax < 0.001]

    // 3b) Impuls: ein Low-Res-Pixel (480,270) mit 4 verschiedenen Residual-Kanaelen, Maske 1
    fillPostBuf(postPtr, constRes: nil, mask: { x, y in (x == 480 && y == 270) ? 1.0 : 0.0 },
                res: { x, y, c in (x == 480 && y == 270) ? [0.02, 0.04, 0.06, 0.08][c] : 0.0 })
    _ = mtl.runPost(buf: mtl.postBuf, scale: 0.12)
    out = readRGBAHalfR(mtl.spatialOut)
    var impMax = 0.0, impPeakX = -1, impPeakY = -1, impOutside = 0.0
    var impMinX = A64_OUT_W, impMaxX = -1, impMinY = A64_OUT_H, impMaxY = -1
    for y in 0..<A64_OUT_H {
        for x in 0..<A64_OUT_W {
            let d = abs(Double(out[y * A64_OUT_W + x] - base[y * A64_OUT_W + x]))
            if d > 1e-4 {
                if x < impMinX { impMinX = x }; if x > impMaxX { impMaxX = x }
                if y < impMinY { impMinY = y }; if y > impMaxY { impMaxY = y }
            }
            if x >= 1350 && x <= 1380 && y >= 750 && y <= 785 {
                if d > impMax { impMax = d; impPeakX = x; impPeakY = y }
            } else if d > impOutside { impOutside = d }
        }
    }
    let impPass = impMax > 0.01 && impMax <= 0.081 && impOutside < 0.001 &&
        impMinX >= 1350 && impMaxX <= 1380 && impMinY >= 750 && impMaxY <= 785
    res["postInjectImpulse"] = ["desc": "ein Low-Res-Pixel (480,270), Residuen 0.02/0.04/0.06/0.08, Maske=1 -> lokalisierter Peak",
                                "maxAbsDiffNear": san(impMax), "peakX": impPeakX, "peakY": impPeakY,
                                "outsideBBoxMaxAbsDiff": san(impOutside),
                                "bbox": [impMinX, impMinY, impMaxX, impMaxY], "passed": impPass]

    // 3c) Muster: Maske 1, Kanaele alternierend +-0.02/+-0.04 (Feinmuster/negative Residuen)
    fillPostBuf(postPtr, constRes: nil, mask: { _, _ in 1.0 }, res: { x, y, c in
        let s: Float = ((x + y) & 1) == 0 ? 1.0 : -1.0
        return c == 0 ? 0.02 * s : (c == 1 ? -0.02 * s : (c == 2 ? 0.04 * s : -0.04 * s))
    })
    _ = mtl.runPost(buf: mtl.postBuf, scale: 0.12)
    out = readRGBAHalfR(mtl.spatialOut)
    var patSum = 0.0, patMax = 0.0, patNonFinite = 0, patClampHit = 0
    for i in 0..<out.count {
        let d = Double(out[i] - base[i])
        if !d.isFinite { patNonFinite += 1 }
        let a = abs(d)
        if a > patMax { patMax = a }
        if a > 0.1205 { patClampHit += 1 }
        patSum += a
    }
    res["postInjectPattern"] = ["desc": "Maske=1, alternierende Residuen +-0.02/+-0.04, Clamp +-0.12",
                                "meanAbsDiff": san(patSum / Double(out.count)), "maxAbsDiff": san(patMax),
                                "nonFinite": patNonFinite, "clampViolations": patClampHit,
                                "passed": patNonFinite == 0 && patMax <= 0.1205]

    // ---- 4) GPU-Timing isoliert (je 100 Laeufe, echte Groessen/Formate)
    var preGpu: [Double] = [], preWall: [Double] = [], postGpu: [Double] = [], postWall: [Double] = []
    _ = mtl.runPre()
    for _ in 0..<10 { _ = mtl.runPre() }
    for _ in 0..<100 {
        let r = mtl.runPre(); preGpu.append(r.gpuMs); preWall.append(r.wallMs)
    }
    fillPostBuf(postPtr, constRes: [0.05, 0.05, 0.05, 0.05], mask: { _, _ in 1.0 })
    for _ in 0..<10 { _ = mtl.runPost(buf: mtl.postBuf, scale: 0.12) }
    for _ in 0..<100 {
        let r = mtl.runPost(buf: mtl.postBuf, scale: 0.12); postGpu.append(r.gpuMs); postWall.append(r.wallMs)
    }
    res["preGpu"] = stats(preGpu); res["preWall"] = stats(preWall)
    res["postGpu"] = stats(postGpu); res["postWall"] = stats(postWall)

    // ---- 5) End-to-End + Null-Modell-Identitaet
    guard let mainURL = Bundle.main.url(forResource: "A64ResidualV0", withExtension: "mlmodelc"),
          let zeroURL = Bundle.main.url(forResource: "A64ResidualV0_zero", withExtension: "mlmodelc") else {
        res["err"] = "model mlmodelc missing"; return res
    }
    do {
        let cfg = MLModelConfiguration(); cfg.computeUnits = .cpuAndNeuralEngine
        let mainModel = try MLModel(contentsOf: mainURL, configuration: cfg)
        let zeroModel = try MLModel(contentsOf: zeroURL, configuration: cfg)
        let shape: [NSNumber] = [1, NSNumber(value: 5), NSNumber(value: A64_LOW_H), NSNumber(value: A64_LOW_W)]
        let inMA = try MLMultiArray(shape: shape, dataType: .float16)
        res["inputDataTypeRaw"] = inMA.dataType.rawValue
        res["inputStrides"] = inMA.strides.map { $0.intValue }
        let inNoCopy = mtl.dev.makeBuffer(bytesNoCopy: inMA.dataPointer, length: A64_BUF_BYTES, options: .storageModeShared, deallocator: nil)
        let inBuf: MTLBuffer = inNoCopy ?? mtl.dev.makeBuffer(bytes: inMA.dataPointer, length: A64_BUF_BYTES, options: .storageModeShared)!
        let inZero = inNoCopy != nil
        res["zeroCopyInput"] = inZero
        res["outWrapOk"] = 0; res["outWrapFallback"] = 0
        // Provider einmal anlegen; MLMultiArray-Inhalt wird pro Frame per Metal-Pre ueberschrieben (wie ein festes Feature-Backing)
        let e2eProv = try MLDictionaryFeatureProvider(dictionary: ["input": inMA])
        res["providerReused"] = true

        // Warm-up 15 Runden kompletter Pfad (Pipeline/ANE/GPU einschwingen)
        for iter in 0..<15 {
            _ = mtl.runPre(outBuf: inBuf)
            if !inZero { memcpy(inMA.dataPointer, inBuf.contents(), A64_BUF_BYTES) }
            let o = try mainModel.prediction(from: e2eProv)
            guard let ma = o.featureValue(for: "output")?.multiArrayValue, ma.dataType == .float16, ma.count == 5 * A64_LOW_PLANE else {
                res["outErr"] = "main output missing/wrong shape"; break
            }
            if iter == 0 { res["outputDataTypeRaw"] = ma.dataType.rawValue; res["outputStrides"] = ma.strides.map { $0.intValue } }
            if let ob = mtl.dev.makeBuffer(bytesNoCopy: ma.dataPointer, length: A64_BUF_BYTES, options: .storageModeShared, deallocator: nil) {
                withExtendedLifetime(ma) { _ = mtl.runPost(buf: ob, scale: 0.12) }
            } else {
                memcpy(mtl.postBuf.contents(), ma.dataPointer, A64_BUF_BYTES)
                _ = mtl.runPost(buf: mtl.postBuf, scale: 0.12)
            }
        }
        var tPreG: [Double] = [], tPostG: [Double] = [], tPred: [Double] = [], tTotal: [Double] = []
        var tPreW: [Double] = [], tPostW: [Double] = [], tProv: [Double] = [], tBind: [Double] = []
        for _ in 0..<80 {
            let t0 = CACurrentMediaTime()
            let rp = mtl.runPre(outBuf: inBuf)
            if !inZero { memcpy(inMA.dataPointer, inBuf.contents(), A64_BUF_BYTES) }
            let c0 = CACurrentMediaTime()
            let p0 = CACurrentMediaTime()
            let p1 = p0
            let o = try mainModel.prediction(from: e2eProv)
            let p2 = CACurrentMediaTime()
            guard let ma = o.featureValue(for: "output")?.multiArrayValue, ma.dataType == .float16, ma.count == 5 * A64_LOW_PLANE else {
                throw NSError(domain: "A64Probe", code: 2, userInfo: [NSLocalizedDescriptionKey: "bad output"])
            }
            var useBuf: MTLBuffer? = mtl.dev.makeBuffer(bytesNoCopy: ma.dataPointer, length: A64_BUF_BYTES, options: .storageModeShared, deallocator: nil)
            if useBuf != nil { res["outWrapOk"] = (res["outWrapOk"] as? Int ?? 0) + 1 }
            else {
                memcpy(mtl.postBuf.contents(), ma.dataPointer, A64_BUF_BYTES)
                useBuf = mtl.postBuf
                res["outWrapFallback"] = (res["outWrapFallback"] as? Int ?? 0) + 1
            }
            let c1 = CACurrentMediaTime()
            var rq = (gpuMs: -1.0, wallMs: -1.0)
            withExtendedLifetime(ma) { rq = mtl.runPost(buf: useBuf!, scale: 0.12) }
            let t1 = CACurrentMediaTime()
            tPreG.append(rp.gpuMs); tPostG.append(rq.gpuMs); tPred.append((p2 - p1) * 1000.0)
            tPreW.append((c0 - t0) * 1000.0); tPostW.append((t1 - c1) * 1000.0)
            tProv.append((p1 - p0) * 1000.0); tBind.append((c1 - p2) * 1000.0)
            tTotal.append((t1 - t0) * 1000.0)
        }
        res["e2e"] = ["n": tTotal.count,
                      "preGpu": stats(tPreG), "postGpu": stats(tPostG), "infer": stats(tPred),
                      "preWall": stats(tPreW), "postWall": stats(tPostW),
                      "providerCpu": stats(tProv), "bindCpu": stats(tBind), "totalWall": stats(tTotal)]

        // Null-Modell (tail=0): Residuum exakt 0, Maske exakt 0.5 -> Post-Ausgang == Spatial-Eingang
        _ = mtl.runPre()
        memcpy(inMA.dataPointer, mtl.preBuf.contents(), A64_BUF_BYTES)
        let provZ = try MLDictionaryFeatureProvider(dictionary: ["input": inMA])
        let oz = try zeroModel.prediction(from: provZ)
        guard let maz = oz.featureValue(for: "output")?.multiArrayValue, maz.dataType == .float16, maz.count == 5 * A64_LOW_PLANE else {
            res["identity"] = ["err": "zero output bad"]; return res
        }
        memcpy(mtl.postBuf.contents(), maz.dataPointer, A64_BUF_BYTES)
        let zPtr = maz.dataPointer.bindMemory(to: UInt16.self, capacity: 5 * A64_LOW_PLANE)
        var maxResOut = 0.0, sumMask = 0.0
        for o in 0..<A64_LOW_PLANE {
            for c in 0..<4 {
                let v = Double(Float(Float16(bitPattern: zPtr[c * A64_LOW_PLANE + o])).magnitude)
                if v > maxResOut { maxResOut = v }
            }
            sumMask += Double(Float(Float16(bitPattern: zPtr[4 * A64_LOW_PLANE + o])))
        }
        let zeroMaskMean = sumMask / Double(A64_LOW_PLANE)
        _ = mtl.runPost(buf: mtl.postBuf, scale: 0.12)
        let idOut = readRGBAHalfR(mtl.spatialOut)
        let idChroma = readRGBAHalfNonR(mtl.spatialOut)
        var idMax = 0.0, idChanged = 0, chromaMax = 0.0
        for i in 0..<idOut.count {
            let d = abs(Double(idOut[i] - base[i]))
            if d > idMax { idMax = d }
            if d > 1e-4 { idChanged += 1 }
        }
        for i in 0..<idChroma.count {
            let d = abs(Double(idChroma[i] - baseChroma[i]))
            if d > chromaMax { chromaMax = d }
        }
        res["identity"] = ["desc": "Null-Modell (tail=0): Residuum=0, Maske=0.5 -> Post-Ausgang muss Spatial unveraendert lassen (R=Y, G/B/A=Chroma/Alpha)",
                           "outputResidualMaxAbs": san(maxResOut), "outputMaskMean": san(zeroMaskMean),
                           "spatialMaxAbsDiff": san(idMax), "spatialChangedPixels": idChanged,
                           "chromaMaxAbsDiff": san(chromaMax), "pixels": idOut.count,
                           "passed": maxResOut == 0.0 && abs(zeroMaskMean - 0.5) < 0.001 && idMax < 1e-4 && chromaMax == 0.0]
    } catch {
        res["err"] = "e2e: \(error)"
    }
    return res
}

private func runModelBench(modelURL: URL, inputMA: MLMultiArray, configs: [(String, MLComputeUnits)]) -> [String: Any] {
    var results: [String: Any] = [:]
    let dict: [String: Any] = ["input": inputMA]
    guard let provider = try? MLDictionaryFeatureProvider(dictionary: dict) else { return results }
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
                        if let fv = o.featureValue(for: "output"), let ma = fv.multiArrayValue {
                            r["outShape"] = ma.shape.map { $0.intValue }
                            r["outDataTypeRaw"] = ma.dataType.rawValue
                        }
                    }
                } catch { r["predErr"] = "\(error)"; break }
                times.append((CACurrentMediaTime() - x0) * 1000.0)
            }
            r["n"] = times.count
            r["p50ms"] = san(pct(times, 0.5)); r["p95ms"] = san(pct(times, 0.95))
            r["minMs"] = san(times.min() ?? -1.0); r["maxMs"] = san(times.max() ?? -1.0)
            r["meanMs"] = san(times.isEmpty ? -1.0 : times.reduce(0.0, +) / Double(times.count))
        }
        results[cname] = r
    }
    return results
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
    // CoreML-Benchmark mit synthetischem [1,5,540,960]-Input (unabhaengig vom Metal-Teil)
    guard let inputMA = try? MLMultiArray(shape: [1, NSNumber(value: 5), NSNumber(value: A64_LOW_H), NSNumber(value: A64_LOW_W)], dataType: .float16) else {
        out["err"] = "input alloc failed"; writeProbeJSON(out); return
    }
    let ptr = inputMA.dataPointer.bindMemory(to: UInt16.self, capacity: 5 * A64_LOW_PLANE)
    for y in 0..<A64_LOW_H {
        for x in 0..<A64_LOW_W {
            let fx = Float(x), fy = Float(y)
            let base = 0.5 + 0.22 * sin(fx * 0.051 + fy * 0.031) * cos(fy * 0.041) + 0.10 * sin((fx + fy) * 0.113) + 0.06 * sin(fx * 0.21 - fy * 0.17)
            let b = max(0.0, min(1.0, base))
            for c in 0..<5 { ptr[c * A64_LOW_PLANE + y * A64_LOW_W + x] = Float16(max(0.0, min(1.0, b + Float(c) * 0.011))).bitPattern }
        }
    }
    let configs: [(String, MLComputeUnits)] = [("cpuAndNeuralEngine", .cpuAndNeuralEngine), ("all", .all), ("cpuOnly", .cpuOnly)]
    out["configs"] = runModelBench(modelURL: modelURL, inputMA: inputMA, configs: configs)
    DispatchQueue.main.async { label?.text = "CoreML fertig, Metal..." }
    out["metal"] = runMetalSection()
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
        lbl.text = "CoreMLProbe A64.2 startet..."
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
