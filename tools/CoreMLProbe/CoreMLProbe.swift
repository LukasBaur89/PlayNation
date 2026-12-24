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
import MetalFX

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
    if (resScale <= 0.0) {
        // Deadline-/Fehler-Fallback: Original-Spatial unveraendert (kein Zugriff auf Residual-Buffer)
        float4 base = spatialIn.sample(s, uv);
        spatialOut.write(base, gid);
        return;
    }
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

// A64.19: V2-spezifischer Post-Pfad, maskenlos: 4 Residualkanaele, kein Maskenkanal,
// keine Ersatzmaske. Zusaetzlich atomarer Zaehler fuer nicht-finite Ausgabepixel.
kernel void a64_post_v2(const device half *inBuf [[buffer(0)]],
                        texture2d<float, access::sample> spatialIn [[texture(0)]],
                        texture2d<float, access::write> spatialOut [[texture(1)]],
                        constant float &resScale [[buffer(1)]],
                        device atomic_uint *nanCount [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 2732 || gid.y >= 1537) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(2732.0, 1537.0);
    if (resScale <= 0.0) {
        // Deadline-/Fehler-Fallback: Original-Spatial unveraendert (kein Zugriff auf Residual-Buffer)
        float4 base = spatialIn.sample(s, uv);
        spatialOut.write(base, gid);
        return;
    }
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
    float4 base = spatialIn.sample(s, uv);
    float rr = clamp(r, -resScale, resScale);
    float outp = base.r + rr;
    if (!isfinite(outp)) { atomic_fetch_add_explicit(nanCount, 1u, memory_order_relaxed); }
    // Nur Luma (R) aendern; G/B/A (Chroma/Alpha) bleiben unveraendert.
    spatialOut.write(float4(outp, base.g, base.b, base.a), gid);
}

kernel void a64_fill_src(texture2d<float, access::read> luma [[texture(0)]],
                         texture2d<float, access::write> src [[texture(1)]],
                         constant float &tint [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1920 || gid.y >= 1080) return;
    float y = luma.read(gid).r;
    float g = 0.10 + 0.55 * y + tint;
    float b = 0.35 + 0.35 * y - 0.5 * tint;
    src.write(float4(y, g, b, 0.75), gid);
}

kernel void a64_validate(texture2d<float, access::read> base [[texture(0)]],
                         texture2d<float, access::read> outTex [[texture(1)]],
                         device atomic_uint *errCount [[buffer(0)]],
                         constant uint &frameTag [[buffer(1)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid >= 16) return;
    uint q = tid & 3;
    uint x = (q == 0) ? 3 : ((q == 1) ? 911 : ((q == 2) ? 1821 : 2728));
    uint r = tid >> 2;
    uint y = (r == 0) ? 3 : ((r == 1) ? 517 : ((r == 2) ? 1029 : 1533));
    float4 b = base.read(uint2(x, y));
    float4 o = outTex.read(uint2(x, y));
    // G/B/A muessen exakt die Spatial-Basis des Frames sein (Chroma/Alpha-Schutz).
    if (b.g != o.g || b.b != o.b || b.a != o.a) {
        atomic_fetch_add_explicit(errCount, 1u, memory_order_relaxed);
    }
    if (!isfinite(o.r) || !isfinite(o.g) || !isfinite(o.b) || !isfinite(o.a)) {
        atomic_fetch_add_explicit(errCount, 1u, memory_order_relaxed);
    }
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
private func writeDocJSON(_ name: String, _ obj: [String: Any]) {
    guard let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
    let url = dir.appendingPathComponent(name)
    if let d = try? JSONSerialization.data(withJSONObject: obj, options: []) {
        try? d.write(to: url, options: .atomic)
    }
}
private func writeProbeJSON(_ obj: [String: Any]) {
    writeDocJSON("a64_probe.json", obj)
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

    func dispatch(_ cb: MTLCommandBuffer, _ pipe: MTLComputePipelineState, _ w: Int, _ h: Int, _ cfg: (MTLComputeCommandEncoder) -> Void) {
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
                    var shapes: ([Int], Int, [String])? = nil
                    try autoreleasepool {
                        let o = try m.prediction(from: provider)
                        if i == 0 {
                            let names = Array(o.featureNames).sorted()
                            var shp: [Int] = []
                            var dt = -1
                            if let fv = o.featureValue(for: "output"), let ma = fv.multiArrayValue {
                                shp = ma.shape.map { $0.intValue }
                                dt = Int(ma.dataType.rawValue)
                            }
                            shapes = (shp, dt, names)
                        }
                    }
                    if i == 0, let sh = shapes {
                        r["outNames"] = sh.2
                        r["outShape"] = sh.0
                        r["outDataTypeRaw"] = sh.1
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

// ============================================================================
// A64.4a: Speicher/Pool + CB-Timing + Async-vs-Sync (CoreMLProbe, kein Shipping)
// ============================================================================

private enum A64PredMode {
    case asyncTask
    case syncWorker
}

private struct A64CBStats {
    var encode: Double = -1.0
    var kernelSched: Double = -1.0
    var queueWait: Double = -1.0
    var gpuExec: Double = -1.0
    var callbackLat: Double = -1.0
    var commitToCb: Double = -1.0
}

private func a64CBStats(_ cb: MTLCommandBuffer, encodeStart: Double, commitHost: Double, callbackEntry: Double) -> A64CBStats {
    var s = A64CBStats()
    s.encode = (commitHost - encodeStart) * 1000.0
    s.commitToCb = (callbackEntry - commitHost) * 1000.0
    let ks = cb.kernelStartTime, ke = cb.kernelEndTime, gs = cb.gpuStartTime, ge = cb.gpuEndTime
    if ks > 0.0 && ke >= ks && gs >= ke && ge >= gs {
        s.kernelSched = (ke - ks) * 1000.0
        s.queueWait = (gs - ke) * 1000.0
        s.gpuExec = (ge - gs) * 1000.0
        s.callbackLat = (callbackEntry - ge) * 1000.0
    } else if gs > 0.0 && ge >= gs {
        s.queueWait = (gs - commitHost) * 1000.0
        s.gpuExec = (ge - gs) * 1000.0
        s.callbackLat = (callbackEntry - ge) * 1000.0
    }
    return s
}

private func a64Pct(_ a: [Double], _ p: Double) -> Double {
    if a.isEmpty { return -1.0 }
    let s = a.sorted()
    let idx = min(s.count - 1, max(0, Int((Double(s.count - 1) * p).rounded())))
    return s[idx]
}
private func a64Dist(_ a: [Double]) -> [String: Any] {
    if a.isEmpty { return ["n": 0, "p50": -1.0, "p95": -1.0, "p99": -1.0, "min": -1.0, "max": -1.0, "mean": -1.0] }
    let mean = a.reduce(0.0, +) / Double(a.count)
    return ["n": a.count, "p50": san(a64Pct(a, 0.5)), "p95": san(a64Pct(a, 0.95)),
            "p99": san(a64Pct(a, 0.99)), "min": san(a.min() ?? -1.0), "max": san(a.max() ?? -1.0), "mean": san(mean)]
}

private final class A64Slot {
    let index: Int
    let inputMA: MLMultiArray
    let inputBuf: MTLBuffer
    let provider: MLDictionaryFeatureProvider
    let spatialSrc: MTLTexture
    let spatialBase: MTLTexture
    let spatialFinal: MTLTexture
    let scaler: any MTLFXSpatialScaler
    var busy = false
    var frameID = -1
    var generation = 0

    init?(index: Int, dev: MTLDevice) {
        self.index = index
        let shape: [NSNumber] = [1, NSNumber(value: 5), NSNumber(value: A64_LOW_H), NSNumber(value: A64_LOW_W)]
        guard let ma = try? MLMultiArray(shape: shape, dataType: .float16),
              let ib = dev.makeBuffer(bytesNoCopy: ma.dataPointer, length: A64_BUF_BYTES, options: .storageModeShared, deallocator: nil),
              let prov = try? MLDictionaryFeatureProvider(dictionary: ["input": ma]),
              let ss = mkTex(dev, A64_FULL_W, A64_FULL_H, .rgba16Float, [.shaderRead, .shaderWrite], .private),
              let sb = mkTex(dev, A64_OUT_W, A64_OUT_H, .rgba16Float, [.shaderRead, .shaderWrite, .renderTarget], .private),
              let sf = mkTex(dev, A64_OUT_W, A64_OUT_H, .rgba16Float, [.shaderRead, .shaderWrite], .private),
              let sc = A64Pipeline.makeScaler(dev: dev) else { return nil }
        self.inputMA = ma; self.inputBuf = ib; self.provider = prov
        self.spatialSrc = ss; self.spatialBase = sb; self.spatialFinal = sf
        self.scaler = sc
    }
}

private final class A64Phase {
    let name: String
    let deadlineMs: Double
    let lock = NSLock()
    let done = DispatchGroup()
    var modeName = ""
    var startWall = 0.0
    var endWall = 0.0
    var framesScheduled = 0
    var framesCompleted = 0
    var inFlight = 0
    var maxInFlight = 0
    var predsInFlight = 0
    var maxPredsInFlight = 0
    var overlapSchedules = 0
    var lateCallbacks = 0
    var forcedMisses = 0
    var slotBusyFallbacks = 0
    var fallbackDrops = 0
    var bypassFrames = 0
    var staleResiduals = 0
    var modelErrors = 0
    var totalLat: [Double] = []
    var wakeDelay: [Double] = []
    var schedDelay: [Double] = []
    var preChain: [Double] = []
    var inferLat: [Double] = []
    var postChain: [Double] = []
    var spatialPreGpu: [Double] = []
    var postGpu: [Double] = []
    var frameIntervals: [Double] = []
    var lastArrival = -1.0
    var preEncode: [Double] = []
    var preKernelSched: [Double] = []
    var preQueueWait: [Double] = []
    var preGpuExec: [Double] = []
    var preCallbackLat: [Double] = []
    var preCommitToCb: [Double] = []
    var postEncode: [Double] = []
    var postKernelSched: [Double] = []
    var postQueueWait: [Double] = []
    var postGpuExec: [Double] = []
    var postCallbackLat: [Double] = []
    var postCommitToCb: [Double] = []
    var memStart = 0.0
    var memMax = 0.0
    var memEnd = 0.0
    var validateErrStart: UInt32 = 0
    var validateErrEnd: UInt32 = 0
    // A64.19b: detaillierte Frame-0-Instrumentierung (Kaltstart)
    var frame0: [String: Any] = [:]

    init(name: String, deadlineMs: Double) {
        self.name = name
        self.deadlineMs = deadlineMs
    }
}

private final class A64Pipeline {
    let dev: MTLDevice
    let queue: MTLCommandQueue
    let model: MLModel
    let modelName: String
    let maskless: Bool
    let modelLoadMs: Double
    let predOpts = MLPredictionOptions()
    let pFill: MTLComputePipelineState
    let pPre: MTLComputePipelineState
    let pPost: MTLComputePipelineState
    let pValidate: MTLComputePipelineState
    let luma: MTLTexture
    var slots: [A64Slot] = []
    let validateBuf: MTLBuffer
    let dummyBuf: MTLBuffer
    let nanBuf: MTLBuffer
    let lock = NSLock()
    let syncQueue = DispatchQueue(label: "a64.sync.worker", qos: .userInitiated)
    var predMode: A64PredMode = .asyncTask

    static func makeScaler(dev: MTLDevice) -> (any MTLFXSpatialScaler)? {
        let d = MTLFXSpatialScalerDescriptor()
        d.inputWidth = A64_FULL_W
        d.inputHeight = A64_FULL_H
        d.outputWidth = A64_OUT_W
        d.outputHeight = A64_OUT_H
        d.colorTextureFormat = .rgba16Float
        d.outputTextureFormat = .rgba16Float
        d.colorProcessingMode = .linear
        return d.makeSpatialScaler(device: dev)
    }

    init?(modelURL: URL, modelName: String = "A64ResidualV0", maskless: Bool = false) {
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue(),
              let lib = try? d.makeLibrary(source: a64MSL, options: nil),
              let fFill = lib.makeFunction(name: "a64_fill_src"),
              let fPre = lib.makeFunction(name: "a64_pre"),
              let fPost = lib.makeFunction(name: maskless ? "a64_post_v2" : "a64_post"),
              let fVal = lib.makeFunction(name: "a64_validate"),
              let pf = try? d.makeComputePipelineState(function: fFill),
              let pp = try? d.makeComputePipelineState(function: fPre),
              let psh = try? d.makeComputePipelineState(function: fPost),
              let pv = try? d.makeComputePipelineState(function: fVal),
              let lt = mkTex(d, A64_FULL_W, A64_FULL_H, .r16Unorm, [.shaderRead], .shared),
              let vb = d.makeBuffer(length: 4, options: .storageModeShared),
              let db = d.makeBuffer(length: 4, options: .storageModeShared),
              let nb = d.makeBuffer(length: 4, options: .storageModeShared) else { return nil }
        let cfg = MLModelConfiguration(); cfg.computeUnits = .cpuAndNeuralEngine
        let tLoad0 = CACurrentMediaTime()
        guard let m = try? MLModel(contentsOf: modelURL, configuration: cfg) else { return nil }
        let loadMs = (CACurrentMediaTime() - tLoad0) * 1000.0
        self.dev = d; self.queue = q; self.model = m; self.modelName = modelName
        self.maskless = maskless
        self.modelLoadMs = loadMs
        self.pFill = pf; self.pPre = pp; self.pPost = psh; self.pValidate = pv
        self.luma = lt; self.validateBuf = vb; self.dummyBuf = db; self.nanBuf = nb
        // Echtes Luma in 10-Bit-limited P010-Code (r16Unorm, MSB-aligned)
        var gray = [UInt8](repeating: 0, count: A64_FULL_W * A64_FULL_H)
        if let p = Bundle.main.path(forResource: "A64RealLuma1920x1080", ofType: "raw"),
           let data = try? Data(contentsOf: URL(fileURLWithPath: p)), data.count == gray.count {
            data.copyBytes(to: &gray, count: gray.count)
        }
        var u16 = [UInt16](repeating: 0, count: gray.count)
        for i in 0..<gray.count {
            let c = UInt16(64.0 + 876.0 * Double(gray[i]) / 255.0 + 0.5)
            u16[i] = c << 6
        }
        u16.withUnsafeBytes { raw in
            if let p = raw.baseAddress { lt.replace(region: MTLRegionMake2D(0, 0, A64_FULL_W, A64_FULL_H), mipmapLevel: 0, withBytes: p, bytesPerRow: A64_FULL_W * 2) }
        }
        for i in 0..<2 {
            guard let s = A64Slot(index: i, dev: d) else { return nil }
            slots.append(s)
        }
        guard let cb = q.makeCommandBuffer() else { return nil }
        let tints: [Float] = [0.0, 0.28]
        for i in 0..<2 {
            var t = tints[i]
            dispatch(cb, pf, A64_FULL_W, A64_FULL_H) { e in
                e.setTexture(lt, index: 0)
                e.setTexture(self.slots[i].spatialSrc, index: 1)
                e.setBytes(&t, length: 4, index: 0)
            }
        }
        cb.commit(); cb.waitUntilCompleted()
        memset(vb.contents(), 0, 4)
        memset(nb.contents(), 0, 4)
    }

    func nanInfPixels() -> UInt32 {
        return nanBuf.contents().load(as: UInt32.self)
    }

    func dispatch(_ cb: MTLCommandBuffer, _ pipe: MTLComputePipelineState, _ w: Int, _ h: Int, _ cfg: (MTLComputeCommandEncoder) -> Void) {
        guard let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pipe)
        cfg(enc)
        let tw = max(1, min(pipe.threadExecutionWidth, w))
        let th = max(1, min(pipe.maxTotalThreadsPerThreadgroup / tw, h))
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
        enc.endEncoding()
    }

    func validationErrors() -> UInt32 {
        validateBuf.contents().load(as: UInt32.self)
    }
    func isSlotFree(_ idx: Int) -> Bool {
        lock.lock(); let v = !slots[idx].busy; lock.unlock(); return v
    }

    // A64.19b: kontrollierte Initialisierung vor Streambeginn (nicht Teil der Frame-Statistik).
    // Ein Pass = Spatial-Scaler + Pre-CB, eine synchrone Prediction, danach Post-CB; Zeiten werden
    // separat in warmupPasses protokolliert.
    func warmupPass(slotIdx: Int) -> [String: Any] {
        let slot = slots[slotIdx]
        var res: [String: Any] = [:]
        guard let cb = queue.makeCommandBuffer() else { res["err"] = "cb"; return res }
        slot.scaler.colorTexture = slot.spatialSrc
        slot.scaler.outputTexture = slot.spatialBase
        slot.scaler.encode(commandBuffer: cb)
        dispatch(cb, pPre, A64_LOW_W, A64_LOW_H) { e in
            e.setTexture(self.luma, index: 0)
            e.setTexture(slot.spatialBase, index: 1)
            e.setBuffer(slot.inputBuf, offset: 0, index: 0)
        }
        let tPre0 = CACurrentMediaTime(); cb.commit(); cb.waitUntilCompleted()
        res["preMs"] = san((CACurrentMediaTime() - tPre0) * 1000.0)
        var output: MLFeatureProvider? = nil
        let p0 = CACurrentMediaTime()
        do { output = try model.prediction(from: slot.provider, options: predOpts) } catch { res["predErr"] = "\(error)" }
        res["inferMs"] = san((CACurrentMediaTime() - p0) * 1000.0)
        res["predOk"] = output != nil
        let outCh = maskless ? 4 : 5
        guard let o = output, let ma = o.featureValue(for: "output")?.multiArrayValue,
              ma.dataType == .float16, ma.count == outCh * A64_LOW_PLANE,
              let nb = dev.makeBuffer(bytesNoCopy: ma.dataPointer, length: outCh * A64_LOW_PLANE * 2, options: .storageModeShared, deallocator: nil),
              let cb2 = queue.makeCommandBuffer() else { res["postSkipped"] = true; return res }
        var sc: Float = 0.12
        let post0 = CACurrentMediaTime()
        dispatch(cb2, pPost, A64_OUT_W, A64_OUT_H) { e in
            e.setBuffer(nb, offset: 0, index: 0)
            e.setTexture(slot.spatialBase, index: 0)
            e.setTexture(slot.spatialFinal, index: 1)
            e.setBytes(&sc, length: 4, index: 1)
            if self.maskless { e.setBuffer(self.nanBuf, offset: 0, index: 2) }
        }
        cb2.commit(); cb2.waitUntilCompleted()
        res["postMs"] = san((CACurrentMediaTime() - post0) * 1000.0)
        withExtendedLifetime(o) { }
        return res
    }

    private func encodePost(slot: A64Slot, output: MLFeatureProvider?, scale: Float, phase: A64Phase, arrival: Double, tPredStart: Double, tPredDone: Double) {
        let encodeStart = CACurrentMediaTime()
        var sc = scale
        var buf: MTLBuffer = dummyBuf
        var outputKeep: MLFeatureProvider? = nil
        if sc > 0.0 {
            // A64.19: V2 maskenlos erwartet 4 Kanaele [1,4,540,960]; V1/V0 unveraendert 5 Kanaele inkl. Maske
            let outCh = maskless ? 4 : 5
            let outBytes = outCh * A64_LOW_PLANE * 2
            if let o = output, let ma = o.featureValue(for: "output")?.multiArrayValue,
               ma.dataType == .float16, ma.count == outCh * A64_LOW_PLANE,
               let nb = dev.makeBuffer(bytesNoCopy: ma.dataPointer, length: outBytes, options: .storageModeShared, deallocator: nil) {
                buf = nb
                outputKeep = o
            } else {
                // Ungueltige Ausgabe -> sicherer Fallback auf Original-Spatial
                sc = 0.0
                buf = dummyBuf
            }
        }
        guard let cb = queue.makeCommandBuffer() else {
            lock.lock(); slot.busy = false; lock.unlock()
            phase.lock.lock(); phase.framesCompleted += 1; phase.inFlight = max(0, phase.inFlight - 1); phase.modelErrors += 1; phase.lock.unlock()
            phase.done.leave(); return
        }
        dispatch(cb, pPost, A64_OUT_W, A64_OUT_H) { e in
            e.setBuffer(buf, offset: 0, index: 0)
            e.setTexture(slot.spatialBase, index: 0)
            e.setTexture(slot.spatialFinal, index: 1)
            e.setBytes(&sc, length: 4, index: 1)
            if self.maskless { e.setBuffer(self.nanBuf, offset: 0, index: 2) }
        }
        var tag = UInt32(truncatingIfNeeded: slot.frameID)
        dispatch(cb, pValidate, 16, 1) { e in
            e.setTexture(slot.spatialBase, index: 0)
            e.setTexture(slot.spatialFinal, index: 1)
            e.setBuffer(self.validateBuf, offset: 0, index: 0)
            e.setBytes(&tag, length: 4, index: 1)
        }
        let commitHost = CACurrentMediaTime()
        let scaleUsed = sc
        cb.addCompletedHandler { [weak self, weak phase] cbuf in
            let callbackEntry = CACurrentMediaTime()
            let st = a64CBStats(cbuf, encodeStart: encodeStart, commitHost: commitHost, callbackEntry: callbackEntry)
            withExtendedLifetime(outputKeep) { }
            withExtendedLifetime(buf) { }
            guard let self, let phase else { return }
            let mem = probeFootprintMB()
            phase.lock.lock()
            phase.framesCompleted += 1
            phase.inFlight = max(0, phase.inFlight - 1)
            phase.totalLat.append((callbackEntry - arrival) * 1000.0)
            if tPredDone > 0.0 { phase.postChain.append((callbackEntry - tPredDone) * 1000.0) }
            phase.postGpu.append(st.gpuExec >= 0.0 ? st.gpuExec : max(0.0, (cbuf.gpuEndTime - cbuf.gpuStartTime) * 1000.0))
            phase.postEncode.append(st.encode); phase.postKernelSched.append(st.kernelSched)
            phase.postQueueWait.append(st.queueWait); phase.postGpuExec.append(st.gpuExec)
            phase.postCallbackLat.append(st.callbackLat); phase.postCommitToCb.append(st.commitToCb)
            if slot.frameID == 0 {
                phase.frame0["postCbSinceArrivalMs"] = san((callbackEntry - arrival) * 1000.0)
                phase.frame0["postChainMs"] = tPredDone > 0.0 ? san((callbackEntry - tPredDone) * 1000.0) : -1.0
                phase.frame0["postGpuMs"] = san(st.gpuExec)
                phase.frame0["postEncodeMs"] = san(st.encode)
                phase.frame0["postKernelSchedMs"] = san(st.kernelSched)
                phase.frame0["postQueueWaitMs"] = san(st.queueWait)
                phase.frame0["postCallbackLatMs"] = san(st.callbackLat)
                phase.frame0["postCommitToCbMs"] = san(st.commitToCb)
                phase.frame0["postScale"] = Double(scaleUsed)
            }
            if mem > phase.memMax { phase.memMax = mem }
            phase.lock.unlock()
            self.lock.lock(); slot.busy = false; self.lock.unlock()
            phase.done.leave()
        }
        cb.commit()
    }

    private func completePrediction(slot: A64Slot, id: Int, gen: Int, phase: A64Phase, arrival: Double, t0: Double, t1: Double, output: MLFeatureProvider?, error: Error?) {
        phase.lock.lock()
        phase.predsInFlight = max(0, phase.predsInFlight - 1)
        phase.lock.unlock()
        lock.lock()
        let valid = slot.busy && slot.frameID == id && slot.generation == gen
        lock.unlock()
        if !valid {
            phase.lock.lock()
            phase.staleResiduals += 1
            phase.framesCompleted += 1
            phase.inFlight = max(0, phase.inFlight - 1)
            phase.lock.unlock()
            phase.done.leave()
            return
        }
        phase.lock.lock()
        phase.inferLat.append((t1 - t0) * 1000.0)
        let late = ((t1 - arrival) * 1000.0) > phase.deadlineMs
        if late { phase.lateCallbacks += 1; phase.bypassFrames += 1 }
        if error != nil { phase.modelErrors += 1; phase.bypassFrames += 1 }
        if id == 0 {
            phase.frame0["inferMs"] = san((t1 - t0) * 1000.0)
            phase.frame0["predDoneSinceArrivalMs"] = san((t1 - arrival) * 1000.0)
            phase.frame0["late"] = late
            phase.frame0["predError"] = (error != nil)
            phase.frame0["bypass"] = (error != nil || output == nil || late)
        }
        phase.lock.unlock()
        if error != nil || output == nil || late {
            encodePost(slot: slot, output: nil, scale: 0.0, phase: phase, arrival: arrival, tPredStart: t0, tPredDone: t1)
        } else {
            encodePost(slot: slot, output: output, scale: 0.12, phase: phase, arrival: arrival, tPredStart: t0, tPredDone: t1)
        }
    }

    private func startPrediction(slot: A64Slot, id: Int, gen: Int, phase: A64Phase, arrival: Double) {
        let t0 = CACurrentMediaTime()
        phase.lock.lock()
        phase.predsInFlight += 1
        if phase.predsInFlight > phase.maxPredsInFlight { phase.maxPredsInFlight = phase.predsInFlight }
        if id == 0 { phase.frame0["predStartSinceArrivalMs"] = san((t0 - arrival) * 1000.0) }
        phase.lock.unlock()
        let opts = self.predOpts
        let mode = self.predMode
        if mode == .syncWorker {
            // Synchrones Prediction auf dediziertem seriellen Worker; Frame-/Main-Thread bleibt frei.
            syncQueue.async { [self] in
                var output: MLFeatureProvider? = nil
                var err: Error? = nil
                autoreleasepool {
                    do { output = try self.model.prediction(from: slot.provider, options: opts) } catch { err = error }
                }
                let t1 = CACurrentMediaTime()
                autoreleasepool {
                    self.completePrediction(slot: slot, id: id, gen: gen, phase: phase, arrival: arrival, t0: t0, t1: t1, output: output, error: err)
                }
            }
        } else {
            Task.detached(priority: .userInitiated) { [self] in
                var output: MLFeatureProvider? = nil
                var err: Error? = nil
                do {
                    output = try await self.model.prediction(from: slot.provider, options: opts)
                } catch {
                    err = error
                }
                let t1 = CACurrentMediaTime()
                autoreleasepool {
                    self.completePrediction(slot: slot, id: id, gen: gen, phase: phase, arrival: arrival, t0: t0, t1: t1, output: output, error: err)
                }
            }
        }
    }

    private func scheduleSlot(id: Int, slotIdx: Int, phase: A64Phase, arrival: Double, skipPrediction: Bool, forcedSkip: Bool) {
        let slot = slots[slotIdx]
        phase.done.enter()
        lock.lock()
        if slot.busy {
            lock.unlock()
            phase.lock.lock()
            phase.framesScheduled += 1; phase.inFlight += 1
            if phase.inFlight > phase.maxInFlight { phase.maxInFlight = phase.inFlight }
            phase.framesCompleted += 1; phase.inFlight -= 1; phase.fallbackDrops += 1
            phase.lock.unlock()
            phase.done.leave()
            return
        }
        slot.busy = true
        slot.frameID = id
        slot.generation += 1
        let gen = slot.generation
        lock.unlock()

        let encodeStart = CACurrentMediaTime()
        phase.lock.lock()
        phase.framesScheduled += 1
        phase.inFlight += 1
        if phase.inFlight > phase.maxInFlight { phase.maxInFlight = phase.inFlight }
        if phase.predsInFlight > 0 { phase.overlapSchedules += 1 }
        if phase.lastArrival >= 0 { phase.frameIntervals.append((arrival - phase.lastArrival) * 1000.0) }
        phase.lastArrival = arrival
        phase.schedDelay.append((encodeStart - arrival) * 1000.0)
        if forcedSkip { phase.forcedMisses += 1; phase.bypassFrames += 1 }
        else if skipPrediction { phase.bypassFrames += 1 }
        if id == 0 {
            phase.frame0["scheduleSinceArrivalMs"] = san((encodeStart - arrival) * 1000.0)
            phase.frame0["skipPrediction"] = skipPrediction
            phase.frame0["forcedSkip"] = forcedSkip
        }
        phase.lock.unlock()

        guard let cb = queue.makeCommandBuffer() else {
            lock.lock(); slot.busy = false; lock.unlock()
            phase.lock.lock(); phase.framesCompleted += 1; phase.inFlight = max(0, phase.inFlight - 1); phase.modelErrors += 1; phase.lock.unlock()
            phase.done.leave(); return
        }
        slot.scaler.colorTexture = slot.spatialSrc
        slot.scaler.outputTexture = slot.spatialBase
        slot.scaler.encode(commandBuffer: cb)
        dispatch(cb, pPre, A64_LOW_W, A64_LOW_H) { e in
            e.setTexture(self.luma, index: 0)
            e.setTexture(slot.spatialBase, index: 1)
            e.setBuffer(slot.inputBuf, offset: 0, index: 0)
        }
        let commitHost = CACurrentMediaTime()
        cb.addCompletedHandler { [weak self, weak phase] cbuf in
            let callbackEntry = CACurrentMediaTime()
            let st = a64CBStats(cbuf, encodeStart: encodeStart, commitHost: commitHost, callbackEntry: callbackEntry)
            guard let self, let phase else { return }
            phase.lock.lock()
            phase.preChain.append((callbackEntry - arrival) * 1000.0)
            phase.spatialPreGpu.append(st.gpuExec >= 0.0 ? st.gpuExec : max(0.0, (cbuf.gpuEndTime - cbuf.gpuStartTime) * 1000.0))
            phase.preEncode.append(st.encode); phase.preKernelSched.append(st.kernelSched)
            phase.preQueueWait.append(st.queueWait); phase.preGpuExec.append(st.gpuExec)
            phase.preCallbackLat.append(st.callbackLat); phase.preCommitToCb.append(st.commitToCb)
            if id == 0 {
                phase.frame0["preCbSinceArrivalMs"] = san((callbackEntry - arrival) * 1000.0)
                phase.frame0["preGpuMs"] = san(st.gpuExec >= 0.0 ? st.gpuExec : max(0.0, (cbuf.gpuEndTime - cbuf.gpuStartTime) * 1000.0))
                phase.frame0["preEncodeMs"] = san(st.encode)
                phase.frame0["preKernelSchedMs"] = san(st.kernelSched)
                phase.frame0["preQueueWaitMs"] = san(st.queueWait)
                phase.frame0["preCallbackLatMs"] = san(st.callbackLat)
                phase.frame0["preCommitToCbMs"] = san(st.commitToCb)
                phase.frame0["preSkipped"] = skipPrediction
            }
            phase.lock.unlock()
            if skipPrediction {
                self.encodePost(slot: slot, output: nil, scale: 0.0, phase: phase, arrival: arrival, tPredStart: 0.0, tPredDone: 0.0)
            } else {
                self.startPrediction(slot: slot, id: id, gen: gen, phase: phase, arrival: arrival)
            }
        }
        cb.commit()
    }

    func runPhase(name: String, frames: Int, paced: Bool, forcedSkipID: Int? = nil, warmup: Bool = false) -> [String: Any] {
        let phase = A64Phase(name: name, deadlineMs: 33.3)
        phase.modeName = (predMode == .syncWorker) ? "syncWorker" : "asyncTask"
        // A64.19b: kontrollierte Initialisierung VOR Streambeginn (nicht in der Frame-Statistik)
        var warmupPasses: [[String: Any]] = []
        if warmup {
            for _ in 0..<3 {
                let wp: [String: Any] = autoreleasepool { () -> [String: Any] in
                    return self.warmupPass(slotIdx: 0)
                }
                warmupPasses.append(wp)
            }
        }
        phase.validateErrStart = validationErrors()
        let nanStart = maskless ? nanInfPixels() : 0
        let mem0 = probeFootprintMB()
        phase.memStart = mem0; phase.memMax = mem0
        phase.startWall = CACurrentMediaTime()
        let start = phase.startWall
        var timebase = mach_timebase_info_data_t()
        mach_timebase_info(&timebase)
        let ticksPerSec = 1_000_000_000.0 * Double(timebase.denom) / Double(max(1, timebase.numer))
        let startTicks = mach_absolute_time()
        var id = 0
        while id < frames {
            autoreleasepool {
                if paced {
                    let planned = start + Double(id) / 30.0
                    let deadline = startTicks + UInt64((Double(id) / 30.0 * ticksPerSec).rounded())
                    _ = mach_wait_until(deadline)
                    // A64.5: Ankunft = tatsaechlicher Thread-Wake; geplante Zeit separat als Wake-Delay
                    let actualArrival = CACurrentMediaTime()
                    phase.lock.lock()
                    phase.wakeDelay.append((actualArrival - planned) * 1000.0)
                    phase.lock.unlock()
                    let arrival = actualArrival
                    let s = id % 2
                    var skip = (forcedSkipID == id)
                    let forced = skip
                    if !isSlotFree(s) {
                        phase.lock.lock(); phase.slotBusyFallbacks += 1; phase.lock.unlock()
                        while !isSlotFree(s) { usleep(100) }
                        skip = true
                    }
                    scheduleSlot(id: id, slotIdx: s, phase: phase, arrival: arrival, skipPrediction: skip, forcedSkip: forced)
                } else {
                    let s = id % 2
                    while !isSlotFree(s) { usleep(100) }
                    let arrival = CACurrentMediaTime()
                    let skip = (forcedSkipID == id)
                    scheduleSlot(id: id, slotIdx: s, phase: phase, arrival: arrival, skipPrediction: skip, forcedSkip: skip)
                }
            }
            id += 1
        }
        phase.done.wait()
        phase.endWall = CACurrentMediaTime()
        phase.memEnd = probeFootprintMB()
        phase.validateErrEnd = validationErrors()
        let errDelta = phase.validateErrEnd &- phase.validateErrStart
        let nanDelta = maskless ? (nanInfPixels() &- nanStart) : 0
        let totalD = a64Dist(phase.totalLat)
        let p95 = (totalD["p95"] as? Double) ?? -1.0
        let p99 = (totalD["p99"] as? Double) ?? -1.0
        let inferP95 = a64Pct(phase.inferLat, 0.95)
        let wall = max(0.001, phase.endWall - phase.startWall)
        let deadlineMisses = phase.lateCallbacks + phase.forcedMisses + phase.slotBusyFallbacks + phase.modelErrors
        let pathGate = p95 <= 30.0 && p99 <= 33.3 && phase.staleResiduals == 0 && errDelta == 0
        let inferGate = inferP95 <= 15.0 && inferP95 > 0.0
        // A64.19-Gates (Gesamtpipeline): P95/P99 <= 33,33 ms, 0 Deadline-Misses, 0 Stale/ungueltig, 0 NaN/Inf, >=500 Frames
        let gateP95 = p95 > 0.0 && p95 <= 33.33
        let gateP99 = p99 > 0.0 && p99 <= 33.33
        let gateDeadline = deadlineMisses == 0
        let gateStale = phase.staleResiduals == 0
        let gateValid = errDelta == 0
        let gateNan = nanDelta == 0
        let gateFrames = phase.framesCompleted >= 500
        let gatesA6419: [String: Any] = ["p95Le33_33": gateP95, "p99Le33_33": gateP99,
                                         "deadlineMissesZero": gateDeadline, "staleZero": gateStale,
                                         "validationZero": gateValid, "nanInfZero": gateNan,
                                         "framesGe500": gateFrames,
                                         "all": gateP95 && gateP99 && gateDeadline && gateStale && gateValid && gateNan && gateFrames]
        // A64.19b: Steady-State ab Frame 1 (erster Eintrag jeder Messreihe = Frame 0 entfernt);
        // Gesamtstatistik oben enthaelt weiterhin alle Frames inkl. Frame 0.
        let steadyTotal = a64Dist(Array(phase.totalLat.dropFirst()))
        let steadyInfer = a64Dist(Array(phase.inferLat.dropFirst()))
        let steadyPre = a64Dist(Array(phase.preChain.dropFirst()))
        let steadyPost = a64Dist(Array(phase.postChain.dropFirst()))
        let steadyPostGpu = a64Dist(Array(phase.postGpu.dropFirst()))
        let f0Late = (phase.frame0["late"] as? Bool) ?? false
        let f0Err = (phase.frame0["predError"] as? Bool) ?? false
        let f0Deadline = (f0Late || f0Err) ? 1 : 0
        let steadyDeadline = max(0, deadlineMisses - f0Deadline)
        let steadyFrames = max(0, phase.framesCompleted - 1)
        let sp95 = (steadyTotal["p95"] as? Double) ?? -1.0
        let sp99 = (steadyTotal["p99"] as? Double) ?? -1.0
        let steadyGateAll = (sp95 > 0.0 && sp95 <= 33.33) && (sp99 > 0.0 && sp99 <= 33.33) &&
            steadyDeadline == 0 && phase.staleResiduals == 0 && errDelta == 0 && nanDelta == 0 && steadyFrames >= 500
        let steadyGate: [String: Any] = ["p95Le33_33": sp95 > 0.0 && sp95 <= 33.33,
                                         "p99Le33_33": sp99 > 0.0 && sp99 <= 33.33,
                                         "deadlineMissesZero": steadyDeadline == 0,
                                         "staleZero": phase.staleResiduals == 0,
                                         "validationZero": errDelta == 0,
                                         "nanInfZero": nanDelta == 0,
                                         "framesGe500": steadyFrames >= 500,
                                         "all": steadyGateAll]
        let steady: [String: Any] = ["definition": "Frames 1..N-1 (erster Messreihen-Eintrag = Frame 0 entfernt)",
                                     "frames": steadyFrames,
                                     "latencyTotalMs": steadyTotal, "inferMs": steadyInfer,
                                     "preChainMs": steadyPre, "postChainMs": steadyPost,
                                     "postGpuMs": steadyPostGpu,
                                     "deadlineMisses": steadyDeadline,
                                     "lateCallbacks": max(0, phase.lateCallbacks - (f0Late ? 1 : 0)),
                                     "staleResiduals": phase.staleResiduals, "validationErrors": errDelta,
                                     "nanInfPixels": nanDelta, "gatesA6419": steadyGate]
        let preCB: [String: Any] = [
            "schedDelayMs": a64Dist(phase.schedDelay), "encodeMs": a64Dist(phase.preEncode),
            "kernelSchedMs": a64Dist(phase.preKernelSched), "queueWaitMs": a64Dist(phase.preQueueWait),
            "gpuExecMs": a64Dist(phase.preGpuExec), "callbackLatMs": a64Dist(phase.preCallbackLat),
            "commitToCbMs": a64Dist(phase.preCommitToCb)]
        let postCB: [String: Any] = [
            "encodeMs": a64Dist(phase.postEncode), "kernelSchedMs": a64Dist(phase.postKernelSched),
            "queueWaitMs": a64Dist(phase.postQueueWait), "gpuExecMs": a64Dist(phase.postGpuExec),
            "callbackLatMs": a64Dist(phase.postCallbackLat), "commitToCbMs": a64Dist(phase.postCommitToCb)]
        return ["name": name, "model": modelName, "predMode": phase.modeName, "paced": paced, "targetFps": paced ? 30 : -1,
                "latencyMeasuredFrom": "actualThreadWake", "framesRequested": frames,
                "framesScheduled": phase.framesScheduled, "framesCompleted": phase.framesCompleted,
                "wallSeconds": san(wall), "effectiveFps": san(Double(phase.framesCompleted) / wall),
                "maxInFlight": phase.maxInFlight, "maxPredictionsInFlight": phase.maxPredsInFlight,
                "overlapSchedules": phase.overlapSchedules,
                "deadlineMs": phase.deadlineMs, "deadlineMisses": deadlineMisses,
                "lateCallbacks": phase.lateCallbacks, "forcedMisses": phase.forcedMisses,
                "slotBusyFallbacks": phase.slotBusyFallbacks, "modelErrors": phase.modelErrors,
                "bypassFrames": phase.bypassFrames, "fallbackDrops": phase.fallbackDrops,
                "staleResiduals": phase.staleResiduals, "validationErrors": errDelta,
                "memoryMB": ["start": san(phase.memStart), "max": san(phase.memMax), "end": san(phase.memEnd),
                             "growth": san(phase.memEnd - phase.memStart)],
                "memoryTargets": ["persistentUnder300MB": phase.memEnd < 300.0,
                                  "peakUnder350MB": phase.memMax < 350.0,
                                  "growthUnder1MB": abs(phase.memEnd - phase.memStart) < 1.0],
                "latencyTotalMs": totalD,
                "wakeDelayMs": a64Dist(phase.wakeDelay),
                "preChainMs": a64Dist(phase.preChain), "inferMs": a64Dist(phase.inferLat),
                "postChainMs": a64Dist(phase.postChain), "spatialPreGpuMs": a64Dist(phase.spatialPreGpu),
                "postGpuMs": a64Dist(phase.postGpu), "frameIntervalMs": a64Dist(phase.frameIntervals),
                "preCBTimingMs": preCB, "postCBTimingMs": postCB,
                "inferTargetP95_15": inferGate,
                "pathGateP95_30_P99_33_3_noStale": pathGate,
                "modelMaskless": maskless, "outputChannels": maskless ? 4 : 5,
                "nanInfPixels": nanDelta, "gatesA6419": gatesA6419,
                "inferFirstMs": san(phase.inferLat.first ?? -1.0),
                "totalFirstMs": san(phase.totalLat.first ?? -1.0),
                "modelLoadMs": san(modelLoadMs),
                "frame0": phase.frame0,
                "steadyState": steady,
                "warmupPerformed": warmup,
                "warmupPasses": warmupPasses]
    }
}

private func runPipelineSection(modelURL: URL, v1URL: URL?, v2URL: URL?) -> [String: Any] {
    var out: [String: Any] = [:]
    out["note"] = "A64.19b: Kaltstart-Isolation; V1 (5 Kanaele, Maske, unveraendert) und V2-Init (maskenlos, 4 Kanaele) unter identischen Bedingungen; je 1800 Frames @30Hz Sync-Worker, kein Forced-Skip, kein Ergebnis-Cleanup. Kalt (ohne Initialisierung) und Warm (3 kontrollierte Initialisierungspasses vor Streambeginn, nicht in Frame-Statistik). Gesamtstatistik inkl. Frame 0; Steady-State ab Frame 1 separat; Frame 0 separat instrumentiert."
    let n = 1800
    if let v1 = v1URL {
        out["v1Cold1800"] = autoreleasepool { () -> [String: Any] in
            guard let p = A64Pipeline(modelURL: v1, modelName: "A64ResidualV1_C24") else { return ["err": "v1 init failed"] }
            p.predMode = .syncWorker
            return p.runPhase(name: "v1Cold1800_30Hz", frames: n, paced: true, warmup: false)
        }
        writeDocJSON("a64_pipeline_progress.json", out)
    }
    if let v2 = v2URL {
        out["v2Cold1800"] = autoreleasepool { () -> [String: Any] in
            guard let p = A64Pipeline(modelURL: v2, modelName: "A64ResidualV2_C24_maskless", maskless: true) else { return ["err": "v2 init failed"] }
            p.predMode = .syncWorker
            return p.runPhase(name: "v2Cold1800_30Hz", frames: n, paced: true, warmup: false)
        }
        writeDocJSON("a64_pipeline_progress.json", out)
    }
    if let v1 = v1URL {
        out["v1Warm1800"] = autoreleasepool { () -> [String: Any] in
            guard let p = A64Pipeline(modelURL: v1, modelName: "A64ResidualV1_C24") else { return ["err": "v1 init failed"] }
            p.predMode = .syncWorker
            return p.runPhase(name: "v1Warm1800_30Hz", frames: n, paced: true, warmup: true)
        }
        writeDocJSON("a64_pipeline_progress.json", out)
    }
    if let v2 = v2URL {
        out["v2Warm1800"] = autoreleasepool { () -> [String: Any] in
            guard let p = A64Pipeline(modelURL: v2, modelName: "A64ResidualV2_C24_maskless", maskless: true) else { return ["err": "v2 init failed"] }
            p.predMode = .syncWorker
            return p.runPhase(name: "v2Warm1800_30Hz", frames: n, paced: true, warmup: true)
        }
        writeDocJSON("a64_pipeline_progress.json", out)
    }
    return out
}

private func runV2Parity(modelURL: URL) -> [String: Any] {
    var out: [String: Any] = [:]
    let inN = 5 * A64_LOW_PLANE, outN = 4 * A64_LOW_PLANE
    guard let inURL = Bundle.main.url(forResource: "A64V2ParityInput", withExtension: "f16"),
          let refURL = Bundle.main.url(forResource: "A64V2ParityRef", withExtension: "f32"),
          let inData = try? Data(contentsOf: inURL), inData.count == inN * 2,
          let refData = try? Data(contentsOf: refURL), refData.count == outN * 4,
          let ma = try? MLMultiArray(shape: [1, 5, NSNumber(value: A64_LOW_H), NSNumber(value: A64_LOW_W)], dataType: .float16) else {
        out["err"] = "parity files missing/invalid"; return out
    }
    inData.withUnsafeBytes { raw in
        if let p = raw.baseAddress { memcpy(ma.dataPointer, p, inN * 2) }
    }
    let cfg = MLModelConfiguration(); cfg.computeUnits = .cpuAndNeuralEngine
    let t0 = CACurrentMediaTime()
    let model: MLModel
    do { model = try MLModel(contentsOf: modelURL, configuration: cfg) } catch { out["loadErr"] = "\(error)"; return out }
    out["loadMs"] = san((CACurrentMediaTime() - t0) * 1000.0)
    guard let prov = try? MLDictionaryFeatureProvider(dictionary: ["input": ma]) else { out["err"] = "provider failed"; return out }
    var ref = [Float](repeating: 0, count: outN)
    ref.withUnsafeMutableBytes { dst in
        refData.withUnsafeBytes { raw in
            if let dp = dst.baseAddress, let sp = raw.baseAddress { memcpy(dp, sp, outN * 4) }
        }
    }
    var runs: [[Float]] = []
    var predMs: [Double] = []
    var shapes: [Int] = []; var dtRaw = -1
    for r in 0..<4 {
        let p0 = CACurrentMediaTime()
        do {
            let o = try model.prediction(from: prov)
            predMs.append((CACurrentMediaTime() - p0) * 1000.0)
            guard let fv = o.featureValue(for: "output"), let oma = fv.multiArrayValue else { out["err"] = "no output"; return out }
            if r == 0 { shapes = oma.shape.map { $0.intValue }; dtRaw = Int(oma.dataType.rawValue) }
            guard oma.dataType == .float16, oma.count == outN,
                  oma.shape.map({ $0.intValue }) == [1, 4, A64_LOW_H, A64_LOW_W] else {
                out["outFormatErr"] = "unexpected shape/type"; out["outShape"] = shapes; out["outDataTypeRaw"] = dtRaw; return out
            }
            let ptr = oma.dataPointer.bindMemory(to: UInt16.self, capacity: outN)
            var fl = [Float](repeating: 0, count: outN)
            for i in 0..<outN { fl[i] = Float(Float16(bitPattern: ptr[i])) }
            runs.append(fl)
        } catch { out["predErr"] = "\(error)"; return out }
    }
    out["outShape"] = shapes; out["outDataTypeRaw"] = dtRaw; out["predMs"] = predMs
    guard let first = runs.first else { return out }
    var nonFinite = 0, maxDet = 0.0
    for r in runs {
        for i in 0..<outN {
            if !r[i].isFinite { nonFinite += 1 }
            let dd = abs(Double(r[i]) - Double(first[i])); if dd > maxDet { maxDet = dd }
        }
    }
    var absSum = 0.0, sqSum = 0.0, maxAbs = 0.0, refAbs = 0.0
    for i in 0..<outN {
        let e = Double(first[i]) - Double(ref[i])
        absSum += abs(e); sqSum += e * e; if abs(e) > maxAbs { maxAbs = abs(e) }; refAbs += abs(Double(ref[i]))
    }
    let n = outN
    let mae = absSum / Double(n), rmse = (sqSum / Double(n)).squareRoot(), refMean = refAbs / Double(n)
    out["n"] = n; out["nonFinite"] = nonFinite; out["finite"] = nonFinite == 0
    out["mae"] = san(mae); out["rmse"] = san(rmse); out["maxAbs"] = san(maxAbs)
    out["refAbsMean"] = san(refMean); out["relMae"] = san(mae / max(1e-12, refMean))
    out["maxRunToRunAbs"] = san(maxDet); out["deterministic"] = maxDet == 0.0
    out["inputFile"] = "A64V2ParityInput.f16"; out["refFile"] = "A64V2ParityRef.f32"
    return out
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
    let v1URL = Bundle.main.url(forResource: "A64ResidualV1", withExtension: "mlmodelc")
    out["v1ModelURL"] = v1URL?.lastPathComponent ?? "missing"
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
    out["configs"] = autoreleasepool { runModelBench(modelURL: modelURL, inputMA: inputMA, configs: configs) }
    if let v1 = v1URL {
        out["configsV1"] = autoreleasepool { runModelBench(modelURL: v1, inputMA: inputMA, configs: [("cpuAndNeuralEngine", .cpuAndNeuralEngine)]) }
    }
    let v2URL = Bundle.main.url(forResource: "A64ResidualV2", withExtension: "mlmodelc")
    out["v2ModelURL"] = v2URL?.lastPathComponent ?? "missing"
    if let v2 = v2URL {
        // A64.18: isoliertes M1-Profil + Paritaet CoreML vs PyTorch float32 (V2-Init, 4 Kanaele, keine Maske)
        out["configsV2"] = autoreleasepool { runModelBench(modelURL: v2, inputMA: inputMA, configs: configs) }
        out["parityV2"] = autoreleasepool { runV2Parity(modelURL: v2) }
    }
    DispatchQueue.main.async { label?.text = "CoreML fertig, A64.5 V0/V1 Pipeline..." }
    out["pipelinePending"] = true
    writeProbeJSON(out)
    out["pipeline"] = autoreleasepool { runPipelineSection(modelURL: modelURL, v1URL: v1URL, v2URL: v2URL) }
    out.removeValue(forKey: "pipelinePending")
    out["memAfterPipelineMB"] = san(probeFootprintMB())
    writeProbeJSON(out)
    DispatchQueue.main.async { label?.text = "A64.5 Pipeline fertig, Metal-Funktionstests..." }
    out["metal"] = autoreleasepool { runMetalSection() }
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
        UIApplication.shared.isIdleTimerDisabled = true
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 1.5) {
            runProbe(label: lbl)
        }
        return true
    }
}
