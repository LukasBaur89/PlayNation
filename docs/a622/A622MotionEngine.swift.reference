// A62.2: Eigene hierarchische Metal-Motion-Engine (DIAGNOSE, kein Live-Pfad).
// L0 60x34 (Grob-Suche +-4 px, 5x5-SAD) -> L1 120x68 (lokale Suche +-2) -> L2 240x135 (Suche +-2,
// Konfidenz aus Best/Mittel-Distanz, Scene-Cut-Metrik) -> Lucas-Kanade-Subpixel (240x135, 2 Iterationen).
// Wiederverwendete K2-Kernel: px_mv_blend (zeitliche Glaettung) und px_mv_expand_depth (dichtes MV + Depth).
// px_mv_smooth ist als luma-gefuehrte 3x3-Glaettung auf L2 uebernommen (a622_smooth), da der Probe-Pfad
// keine vollaufloesende RGB-Textur besitzt; px_mv_est (altes 96x54-Raster) ist durch die hierarchische Suche ersetzt.
// Eingang: P010-Luma (R16Unorm) direkt; Ausgang: Motion-Grid 240x135 in Full-Res-Pixeln (cur->prev, MetalFX-Konvention).
// Ausgeloest nur durch px.a622Probe=1 (einmal pro App-Lauf, Background-Task).
import Foundation
import Metal
import CoreVideo
import CoreMedia
import QuartzCore
import Darwin

private let a622W = 1920
private let a622H = 1080
private let a622L2W = 240
private let a622L2H = 135
private let a622L1W = 120
private let a622L1H = 68
private let a622L0W = 60
private let a622L0H = 34

private let a622MSL = """
#include <metal_stdlib>
using namespace metal;

kernel void a622_pyr_l2(texture2d<float, access::sample> ySrc [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        constant uint2 &gsize [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= gsize.x || gid.y >= gsize.y) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 g = float2(gsize);
    float2 uv = (float2(gid) + 0.5) / g;
    float2 o = 0.25 / g;
    float v = 0.25 * (ySrc.sample(s, uv + float2(o.x, o.y)).r + ySrc.sample(s, uv + float2(-o.x, o.y)).r
                    + ySrc.sample(s, uv + float2(o.x, -o.y)).r + ySrc.sample(s, uv + float2(-o.x, -o.y)).r);
    dst.write(float4(v, 0.0, 0.0, 1.0), gid);
}

kernel void a622_down2(texture2d<float, access::sample> src [[texture(0)]],
                       texture2d<float, access::write> dst [[texture(1)]],
                       constant uint2 &gsize [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= gsize.x || gid.y >= gsize.y) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 g = float2(gsize);
    float2 uv = (float2(gid) + 0.5) / g;
    float2 o = 0.25 / g;
    float v = 0.25 * (src.sample(s, uv + float2(o.x, o.y)).r + src.sample(s, uv + float2(-o.x, o.y)).r
                    + src.sample(s, uv + float2(o.x, -o.y)).r + src.sample(s, uv + float2(-o.x, -o.y)).r);
    dst.write(float4(v, 0.0, 0.0, 1.0), gid);
}

kernel void a622_search0(texture2d<float, access::sample> prevT [[texture(0)]],
                         texture2d<float, access::sample> curT [[texture(1)]],
                         texture2d<float, access::write> flowOut [[texture(2)]],
                         constant uint2 &gsize [[buffer(0)]],
                         constant float2 &scale [[buffer(1)]],
                         constant float &radius [[buffer(2)]],
                         constant float &penalty [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= gsize.x || gid.y >= gsize.y) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 g = float2(gsize);
    float2 inv = 1.0 / g;
    float2 p = float2(gid);
    float cw[25];
    for (int j = -2; j <= 2; j++) {
        for (int i = -2; i <= 2; i++) {
            cw[(j + 2) * 5 + (i + 2)] = curT.sample(s, (p + float2(float(i), float(j)) + 0.5) * inv).r;
        }
    }
    int R = int(radius + 0.5);
    float bestCost = 1e9;
    float2 best = float2(0.0);
    for (int dy = -R; dy <= R; dy++) {
        for (int dx = -R; dx <= R; dx++) {
            float2 d = float2(float(dx), float(dy));
            float err = 0.0;
            for (int j = -2; j <= 2; j++) {
                for (int i = -2; i <= 2; i++) {
                    float pr = prevT.sample(s, (p + float2(float(i), float(j)) + d + 0.5) * inv).r;
                    err += abs(cw[(j + 2) * 5 + (i + 2)] - pr);
                }
            }
            float cost = err + penalty * (abs(float(dx)) + abs(float(dy)));
            if (cost < bestCost) { bestCost = cost; best = d; }
        }
    }
    flowOut.write(float4(best * scale, 0.0, 1.0), gid);
}

kernel void a622_search1(texture2d<float, access::sample> prevT [[texture(0)]],
                         texture2d<float, access::sample> curT [[texture(1)]],
                         texture2d<float, access::sample> flowIn [[texture(2)]],
                         texture2d<float, access::write> flowOut [[texture(3)]],
                         constant uint2 &gsize [[buffer(0)]],
                         constant float2 &scale [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= gsize.x || gid.y >= gsize.y) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 g = float2(gsize);
    float2 inv = 1.0 / g;
    float2 p = float2(gid);
    float2 uv = (p + 0.5) * inv;
    float2 init = flowIn.sample(s, uv).rg;
    float2 base = init / scale;
    float cw[25];
    for (int j = -2; j <= 2; j++) {
        for (int i = -2; i <= 2; i++) {
            cw[(j + 2) * 5 + (i + 2)] = curT.sample(s, (p + float2(float(i), float(j)) + 0.5) * inv).r;
        }
    }
    float bestErr = 1e9;
    float2 best = base;
    for (int dy = -3; dy <= 3; dy++) {
        for (int dx = -3; dx <= 3; dx++) {
            float2 d = base + float2(float(dx), float(dy));
            float err = 0.0;
            for (int j = -2; j <= 2; j++) {
                for (int i = -2; i <= 2; i++) {
                    float pr = prevT.sample(s, (p + float2(float(i), float(j)) + d + 0.5) * inv).r;
                    err += abs(cw[(j + 2) * 5 + (i + 2)] - pr);
                }
            }
            if (err < bestErr) { bestErr = err; best = d; }
        }
    }
    flowOut.write(float4(best * scale, 0.0, 1.0), gid);
}

kernel void a622_search2(texture2d<float, access::sample> prevT [[texture(0)]],
                         texture2d<float, access::sample> curT [[texture(1)]],
                         texture2d<float, access::sample> flowIn [[texture(2)]],
                         texture2d<float, access::write> flowOut [[texture(3)]],
                         texture2d<float, access::write> auxOut [[texture(4)]],
                         constant uint2 &gsize [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= gsize.x || gid.y >= gsize.y) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 g = float2(gsize);
    float2 inv = 1.0 / g;
    float2 p = float2(gid);
    float2 base = flowIn.sample(s, (p + 0.5) * inv).rg;
    float cw[25];
    for (int j = -2; j <= 2; j++) {
        for (int i = -2; i <= 2; i++) {
            cw[(j + 2) * 5 + (i + 2)] = curT.sample(s, (p + float2(float(i), float(j)) + 0.5) * inv).r;
        }
    }
    float bestErr = 1e9;
    float2 best = base;
    float sumErr = 0.0;
    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            float2 d = base + float2(float(dx), float(dy));
            float err = 0.0;
            for (int j = -2; j <= 2; j++) {
                for (int i = -2; i <= 2; i++) {
                    float pr = prevT.sample(s, (p + float2(float(i), float(j)) + d + 0.5) * inv).r;
                    err += abs(cw[(j + 2) * 5 + (i + 2)] - pr);
                }
            }
            sumErr += err;
            if (err < bestErr) { bestErr = err; best = d; }
        }
    }
    float meanErr = sumErr / 25.0;
    float conf = clamp((meanErr - bestErr) / (meanErr + 1e-5), 0.0, 1.0);
    flowOut.write(float4(best, 0.0, 1.0), gid);
    auxOut.write(float4(conf, bestErr / 25.0, 0.0, 1.0), gid);
}

kernel void a622_lk(texture2d<float, access::sample> prevT [[texture(0)]],
                    texture2d<float, access::sample> curT [[texture(1)]],
                    texture2d<float, access::read> flowIn [[texture(2)]],
                    texture2d<float, access::write> flowOut [[texture(3)]],
                    constant uint2 &gsize [[buffer(0)]],
                    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= gsize.x || gid.y >= gsize.y) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 g = float2(gsize);
    float2 inv = 1.0 / g;
    float2 p = float2(gid);
    float2 v = flowIn.read(gid).rg;
    float A00 = 1e-4, A01 = 0.0, A11 = 1e-4, bx = 0.0, by = 0.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 q = p + float2(float(i), float(j)) + v;
            float2 quv = (q + 0.5) * inv;
            float I  = prevT.sample(s, quv).r;
            float Ixp = prevT.sample(s, quv + float2(inv.x, 0.0)).r;
            float Ixm = prevT.sample(s, quv - float2(inv.x, 0.0)).r;
            float Iyp = prevT.sample(s, quv + float2(0.0, inv.y)).r;
            float Iym = prevT.sample(s, quv - float2(0.0, inv.y)).r;
            float gx = 0.5 * (Ixp - Ixm);
            float gy = 0.5 * (Iyp - Iym);
            float c = curT.sample(s, (p + float2(float(i), float(j)) + 0.5) * inv).r;
            float It = I - c;
            A00 += gx * gx; A01 += gx * gy; A11 += gy * gy; bx -= gx * It; by -= gy * It;
        }
    }
    float det = A00 * A11 - A01 * A01;
    float2 d = float2(0.0);
    if (det > 1e-9) { d = float2(A11 * bx - A01 * by, A00 * by - A01 * bx) / det; }
    d = clamp(d, float2(-0.75), float2(0.75));
    v += d;
    v = clamp(v, float2(-48.0), float2(48.0));
    flowOut.write(float4(v, 0.0, 1.0), gid);
}

kernel void a622_flowout(texture2d<float, access::read> flowIn [[texture(0)]],
                         texture2d<float, access::read> auxIn [[texture(1)]],
                         texture2d<float, access::write> gridOut [[texture(2)]],
                         constant uint2 &gsize [[buffer(0)]],
                         constant float &outScale [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= gsize.x || gid.y >= gsize.y) return;
    float2 v = flowIn.read(gid).rg;
    float4 a = auxIn.read(gid);
    float conf = a.r;
    float sad = a.g;
    if (conf < 0.02) { v = float2(0.0); }
    gridOut.write(float4(v * outScale, conf, sad), gid);
}

kernel void a622_smooth(texture2d<float, access::sample> gridIn [[texture(0)]],
                        texture2d<float, access::sample> lumaCur [[texture(1)]],
                        texture2d<float, access::write> gridOut [[texture(2)]],
                        constant uint2 &gsize [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= gsize.x || gid.y >= gsize.y) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 g = float2(gsize);
    float2 uv = (float2(gid) + 0.5) / g;
    float lc = lumaCur.sample(s, uv).r;
    float4 c4 = gridIn.sample(s, uv);
    float2 acc = c4.rg * 2.0;
    float wsum = 2.0;
    const int2 noff[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
    for (int k = 0; k < 4; k++) {
        float2 nuv = uv + float2(float(noff[k].x), float(noff[k].y)) / g;
        float ln = lumaCur.sample(s, nuv).r;
        float dl = ln - lc;
        float w = exp(-(dl * dl) / 0.002);
        acc += gridIn.sample(s, nuv).rg * w;
        wsum += w;
    }
    gridOut.write(float4(acc / wsum, c4.b, c4.a), gid);
}

// Aus VideoDecoder.m uebernommen (K2-Kernel): zeitliche MV-Glaettung am Grid.
kernel void px_mv_blend(texture2d<float, access::sample> cur [[texture(0)]],
                        texture2d<float, access::sample> prev [[texture(1)]],
                        texture2d<float, access::write> dst [[texture(2)]],
                        constant uint2 &gsize [[buffer(0)]],
                        constant float &alpha [[buffer(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= gsize.x || gid.y >= gsize.y) return;
    constexpr sampler sm(coord::normalized, filter::nearest, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(gsize);
    float2 c = cur.sample(sm, uv).rg;
    float2 p = prev.sample(sm, uv).rg;
    dst.write(float4(mix(p, c, alpha), 0.0, 1.0), gid);
}

// Aus VideoDecoder.m uebernommen (K2-Kernel): Expand + Parallaxen-Tiefe in einem Pass.
kernel void px_mv_expand_depth(texture2d<float, access::sample> grid [[texture(0)]],
                               texture2d<float, access::write> mvOut [[texture(1)]],
                               texture2d<float, access::write> depthOut [[texture(2)]],
                               constant uint2 &isize [[buffer(0)]],
                               constant float2 &gmv [[buffer(1)]],
                               constant float &mvsign [[buffer(2)]],
                               constant float &depthMix [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= isize.x || gid.y >= isize.y) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(isize);
    float2 v = grid.sample(s, uv).rg;
    float2 mv = v * mvsign;
    mvOut.write(float4(mv.x, mv.y, 0.0, 1.0), gid);
    float rel = length(mv - gmv);
    float d = mix(1.0, clamp(0.8 / (rel * 2.0 + 0.8), 0.0, 1.0), depthMix);
    depthOut.write(float4(d, 0.0, 0.0, 1.0), gid);
}

// A62.3: Reduktion fuer Live-Telemetrie/Scene-Cut (SAD-Summe, Konfidenz-Summe, Invalid-Zaehler) in 16-Byte-Buffer.
kernel void a622_reduce(texture2d<float, access::read> gridIn [[texture(0)]],
                        device atomic_uint *out [[buffer(0)]],
                        constant uint2 &gsize [[buffer(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= gsize.x || gid.y >= gsize.y) return;
    float4 g = gridIn.read(gid);
    float sad = clamp(g.a, 0.0, 1.0);
    float conf = clamp(g.b, 0.0, 1.0);
    uint s = uint(sad * 100000.0);
    uint c = uint(conf * 10000.0);
    uint inv = (g.b < 0.02) ? 1u : 0u;
    atomic_fetch_add_explicit(out + 0, s, memory_order_relaxed);
    atomic_fetch_add_explicit(out + 1, c, memory_order_relaxed);
    atomic_fetch_add_explicit(out + 2, inv, memory_order_relaxed);
}
"""

private func a622san(_ d: Double) -> Double { d.isFinite ? d : -1.0 }

private func a622pct(_ a: [Double], _ p: Double) -> Double {
    if a.isEmpty { return -1.0 }
    let s = a.sorted()
    let f = Double(s.count - 1) * p
    let i = min(s.count - 1, max(0, Int(f.rounded())))
    return s[i]
}

private func a622fourcc(_ v: OSType) -> String {
    let b: [UInt8] = [UInt8((v >> 24) & 0xff), UInt8((v >> 16) & 0xff), UInt8((v >> 8) & 0xff), UInt8(v & 0xff)]
    for x in b { if x < 32 || x > 126 { return String(format: "0x%08x", v) } }
    return String(format: "%@(0x%08x)", String(bytes: b, encoding: .ascii) ?? "?", v)
}

private func a622progress(_ s: String) {
    if let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
        let line = String(format: "%.3f ", Date().timeIntervalSince1970) + s + "\n"
        let url = dir.appendingPathComponent("a622_progress.txt")
        if let h = try? FileHandle(forWritingTo: url) {
            h.seekToEndOfFile(); h.write(line.data(using: .utf8) ?? Data()); try? h.close()
        } else {
            try? line.data(using: .utf8)?.write(to: url, options: .atomic)
        }
    }
}

final class A622Engine {
    let dev: MTLDevice
    let queue: MTLCommandQueue
    let texCache: CVMetalTextureCache
    let pPyrL2: MTLComputePipelineState
    let pDown2: MTLComputePipelineState
    let pSearch0: MTLComputePipelineState
    let pSearch1: MTLComputePipelineState
    let pSearch2: MTLComputePipelineState
    let pLK: MTLComputePipelineState
    let pFlowOut: MTLComputePipelineState
    let pSmooth: MTLComputePipelineState
    let pBlend: MTLComputePipelineState
    let pExpand: MTLComputePipelineState
    let pReduce: MTLComputePipelineState
    let redBufs: [MTLBuffer]
    var redIdx = 0
    var lastRedIdx = 0
    // Luma-Pyramide (r32Float)
    let prevL2, curL2, prevL1, curL1, prevL0, curL0: MTLTexture
    // Flow (rg32Float)
    let flowL0, flowL1, flowA, flowB, aux: MTLTexture
    // Grid (rgba32Float 240x135): rg = full-res Flow, b = Konfidenz, a = SAD
    let gridCur, gridPost, gridBlend, gridPrev: MTLTexture
    // Dichter Expand (nur fuer Wiederverwendung px_mv_expand_depth)
    let mvDense, depthDense: MTLTexture

    static func makeTex(_ dev: MTLDevice, _ w: Int, _ h: Int, _ fmt: MTLPixelFormat) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .shared
        return dev.makeTexture(descriptor: d)
    }

    init?() {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { return nil }
        guard let lib = try? dev.makeLibrary(source: a622MSL, options: nil) else { return nil }
        func pipe(_ name: String) -> MTLComputePipelineState? {
            guard let f = lib.makeFunction(name: name) else { return nil }
            return try? dev.makeComputePipelineState(function: f)
        }
        guard let pp0 = pipe("a622_pyr_l2"), let pd = pipe("a622_down2"), let ps0 = pipe("a622_search0"),
              let ps1 = pipe("a622_search1"), let ps2 = pipe("a622_search2"), let plk = pipe("a622_lk"),
              let pfo = pipe("a622_flowout"), let psm = pipe("a622_smooth"), let pbl = pipe("px_mv_blend"),
              let pex = pipe("px_mv_expand_depth"), let pred = pipe("a622_reduce") else { return nil }
        self.dev = dev; self.queue = q
        self.pPyrL2 = pp0; self.pDown2 = pd; self.pSearch0 = ps0; self.pSearch1 = ps1; self.pSearch2 = ps2
        self.pLK = plk; self.pFlowOut = pfo; self.pSmooth = psm; self.pBlend = pbl; self.pExpand = pex; self.pReduce = pred
        var rbufs: [MTLBuffer] = []
        for _ in 0..<3 {
            guard let b = dev.makeBuffer(length: 16, options: .storageModeShared) else { return nil }
            rbufs.append(b)
        }
        self.redBufs = rbufs
        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache)
        guard let tc = cache else { return nil }
        self.texCache = tc
        guard let tPrevL2 = A622Engine.makeTex(dev, a622L2W, a622L2H, .r32Float),
              let tCurL2 = A622Engine.makeTex(dev, a622L2W, a622L2H, .r32Float),
              let tPrevL1 = A622Engine.makeTex(dev, a622L1W, a622L1H, .r32Float),
              let tCurL1 = A622Engine.makeTex(dev, a622L1W, a622L1H, .r32Float),
              let tPrevL0 = A622Engine.makeTex(dev, a622L0W, a622L0H, .r32Float),
              let tCurL0 = A622Engine.makeTex(dev, a622L0W, a622L0H, .r32Float),
              let tFlowL0 = A622Engine.makeTex(dev, a622L0W, a622L0H, .rg32Float),
              let tFlowL1 = A622Engine.makeTex(dev, a622L1W, a622L1H, .rg32Float),
              let tFlowA = A622Engine.makeTex(dev, a622L2W, a622L2H, .rg32Float),
              let tFlowB = A622Engine.makeTex(dev, a622L2W, a622L2H, .rg32Float),
              let tAux = A622Engine.makeTex(dev, a622L2W, a622L2H, .rg32Float),
              let tGridCur = A622Engine.makeTex(dev, a622L2W, a622L2H, .rgba32Float),
              let tGridPost = A622Engine.makeTex(dev, a622L2W, a622L2H, .rgba32Float),
              let tGridBlend = A622Engine.makeTex(dev, a622L2W, a622L2H, .rgba32Float),
              let tGridPrev = A622Engine.makeTex(dev, a622L2W, a622L2H, .rgba32Float),
              let tMvDense = A622Engine.makeTex(dev, a622W, a622H, .rg32Float),
              let tDepthDense = A622Engine.makeTex(dev, a622W, a622H, .r32Float) else { return nil }
        self.prevL2 = tPrevL2; self.curL2 = tCurL2; self.prevL1 = tPrevL1; self.curL1 = tCurL1
        self.prevL0 = tPrevL0; self.curL0 = tCurL0
        self.flowL0 = tFlowL0; self.flowL1 = tFlowL1; self.flowA = tFlowA; self.flowB = tFlowB; self.aux = tAux
        self.gridCur = tGridCur; self.gridPost = tGridPost; self.gridBlend = tGridBlend; self.gridPrev = tGridPrev
        self.mvDense = tMvDense; self.depthDense = tDepthDense
    }

    func lumaTexture(_ pb: CVPixelBuffer) -> (CVMetalTexture, MTLTexture)? {
        var ref: CVMetalTexture?
        let st = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, texCache, pb, nil, .r16Unorm, a622W, a622H, 0, &ref)
        if st != kCVReturnSuccess || ref == nil { return nil }
        guard let r = ref, let t = CVMetalTextureGetTexture(r) else { return nil }
        return (r, t)
    }

    private func ck(_ cb: MTLCommandBuffer, _ pipe: MTLComputePipelineState, _ w: Int, _ h: Int, _ cfg: (MTLComputeCommandEncoder) -> Void) {
        guard let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pipe)
        cfg(enc)
        let tw = min(pipe.threadExecutionWidth, w)
        let th = max(1, min(pipe.maxTotalThreadsPerThreadgroup / max(1, tw), h))
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
        enc.endEncoding()
    }

    private func encLumaPyramid(_ cb: MTLCommandBuffer, y: MTLTexture) {
        var g2 = SIMD2<UInt32>(UInt32(a622L2W), UInt32(a622L2H))
        ck(cb, pPyrL2, a622L2W, a622L2H) { e in e.setTexture(y, index: 0); e.setTexture(self.curL2, index: 1); e.setBytes(&g2, length: 8, index: 0) }
        var g1 = SIMD2<UInt32>(UInt32(a622L1W), UInt32(a622L1H))
        ck(cb, pDown2, a622L1W, a622L1H) { e in e.setTexture(self.curL2, index: 0); e.setTexture(self.curL1, index: 1); e.setBytes(&g1, length: 8, index: 0) }
        var g0 = SIMD2<UInt32>(UInt32(a622L0W), UInt32(a622L0H))
        ck(cb, pDown2, a622L0W, a622L0H) { e in e.setTexture(self.curL1, index: 0); e.setTexture(self.curL0, index: 1); e.setBytes(&g0, length: 8, index: 0) }
    }

    private func encPrevPyramid(_ cb: MTLCommandBuffer, y: MTLTexture) {
        var g2 = SIMD2<UInt32>(UInt32(a622L2W), UInt32(a622L2H))
        ck(cb, pPyrL2, a622L2W, a622L2H) { e in e.setTexture(y, index: 0); e.setTexture(self.prevL2, index: 1); e.setBytes(&g2, length: 8, index: 0) }
        var g1 = SIMD2<UInt32>(UInt32(a622L1W), UInt32(a622L1H))
        ck(cb, pDown2, a622L1W, a622L1H) { e in e.setTexture(self.prevL2, index: 0); e.setTexture(self.prevL1, index: 1); e.setBytes(&g1, length: 8, index: 0) }
        var g0 = SIMD2<UInt32>(UInt32(a622L0W), UInt32(a622L0H))
        ck(cb, pDown2, a622L0W, a622L0H) { e in e.setTexture(self.prevL1, index: 0); e.setTexture(self.prevL0, index: 1); e.setBytes(&g0, length: 8, index: 0) }
    }

    // Kern-Pipeline: Pyramide -> L0/L1/L2-Suche -> LK (2 Iterationen) -> Flow-Out -> Glaettung
    func encodeCore(_ cb: MTLCommandBuffer, prevY: MTLTexture, curY: MTLTexture) {
        encPrevPyramid(cb, y: prevY)
        encLumaPyramid(cb, y: curY)
        var g0 = SIMD2<UInt32>(UInt32(a622L0W), UInt32(a622L0H))
        var scale0 = SIMD2<Float>(Float(a622L2W) / Float(a622L0W), Float(a622L2H) / Float(a622L0H))
        var radius: Float = 4.0
        var pen0: Float = 0.02
        ck(cb, pSearch0, a622L0W, a622L0H) { e in
            e.setTexture(self.prevL0, index: 0); e.setTexture(self.curL0, index: 1); e.setTexture(self.flowL0, index: 2)
            e.setBytes(&g0, length: 8, index: 0); e.setBytes(&scale0, length: 8, index: 1); e.setBytes(&radius, length: 4, index: 2)
            e.setBytes(&pen0, length: 4, index: 3)
        }
        var g1 = SIMD2<UInt32>(UInt32(a622L1W), UInt32(a622L1H))
        var scale1 = SIMD2<Float>(Float(a622L2W) / Float(a622L1W), Float(a622L2H) / Float(a622L1H))
        ck(cb, pSearch1, a622L1W, a622L1H) { e in
            e.setTexture(self.prevL1, index: 0); e.setTexture(self.curL1, index: 1); e.setTexture(self.flowL0, index: 2); e.setTexture(self.flowL1, index: 3)
            e.setBytes(&g1, length: 8, index: 0); e.setBytes(&scale1, length: 8, index: 1)
        }
        var g2 = SIMD2<UInt32>(UInt32(a622L2W), UInt32(a622L2H))
        ck(cb, pSearch2, a622L2W, a622L2H) { e in
            e.setTexture(self.prevL2, index: 0); e.setTexture(self.curL2, index: 1); e.setTexture(self.flowL1, index: 2)
            e.setTexture(self.flowA, index: 3); e.setTexture(self.aux, index: 4)
            e.setBytes(&g2, length: 8, index: 0)
        }
        // LK: flowA -> flowB, flowB -> flowA (2 Iterationen)
        ck(cb, pLK, a622L2W, a622L2H) { e in
            e.setTexture(self.prevL2, index: 0); e.setTexture(self.curL2, index: 1); e.setTexture(self.flowA, index: 2); e.setTexture(self.flowB, index: 3)
            e.setBytes(&g2, length: 8, index: 0)
        }
        ck(cb, pLK, a622L2W, a622L2H) { e in
            e.setTexture(self.prevL2, index: 0); e.setTexture(self.curL2, index: 1); e.setTexture(self.flowB, index: 2); e.setTexture(self.flowA, index: 3)
            e.setBytes(&g2, length: 8, index: 0)
        }
        var outScale: Float = 8.0
        ck(cb, pFlowOut, a622L2W, a622L2H) { e in
            e.setTexture(self.flowA, index: 0); e.setTexture(self.aux, index: 1); e.setTexture(self.gridCur, index: 2)
            e.setBytes(&g2, length: 8, index: 0); e.setBytes(&outScale, length: 4, index: 1)
        }
        ck(cb, pSmooth, a622L2W, a622L2H) { e in
            e.setTexture(self.gridCur, index: 0); e.setTexture(self.curL2, index: 1); e.setTexture(self.gridPost, index: 2)
            e.setBytes(&g2, length: 8, index: 0)
        }
    }

    // Post: zeitliche Glaettung (px_mv_blend) -> dichter Expand (px_mv_expand_depth) -> Prev-Grid kopieren
    func encodePost(_ cb: MTLCommandBuffer, alpha: Float) {
        var g2 = SIMD2<UInt32>(UInt32(a622L2W), UInt32(a622L2H))
        var a = alpha
        ck(cb, pBlend, a622L2W, a622L2H) { e in
            e.setTexture(self.gridPost, index: 0); e.setTexture(self.gridPrev, index: 1); e.setTexture(self.gridBlend, index: 2)
            e.setBytes(&g2, length: 8, index: 0); e.setBytes(&a, length: 4, index: 1)
        }
        var isz = SIMD2<UInt32>(UInt32(a622W), UInt32(a622H))
        var gmv = SIMD2<Float>(0.0, 0.0)
        var signF: Float = 1.0
        var dm: Float = 0.5
        ck(cb, pExpand, a622W, a622H) { e in
            e.setTexture(self.gridBlend, index: 0); e.setTexture(self.mvDense, index: 1); e.setTexture(self.depthDense, index: 2)
            e.setBytes(&isz, length: 8, index: 0); e.setBytes(&gmv, length: 8, index: 1)
            e.setBytes(&signF, length: 4, index: 2); e.setBytes(&dm, length: 4, index: 3)
        }
        if let blit = cb.makeBlitCommandEncoder() {
            blit.copy(from: gridBlend, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                      sourceSize: MTLSize(width: a622L2W, height: a622L2H, depth: 1),
                      to: gridPrev, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
            blit.endEncoding()
        }
    }

    func readGrid(_ tex: MTLTexture) -> [Float] {
        var buf = [Float](repeating: 0, count: a622L2W * a622L2H * 4)
        buf.withUnsafeMutableBytes { raw in
            if let p = raw.baseAddress {
                tex.getBytes(p, bytesPerRow: a622L2W * 16, from: MTLRegionMake2D(0, 0, a622L2W, a622L2H), mipmapLevel: 0)
            }
        }
        return buf
    }

    func readRG(_ tex: MTLTexture, _ w: Int, _ h: Int) -> [Float] {
        var buf = [Float](repeating: 0, count: w * h * 2)
        buf.withUnsafeMutableBytes { raw in
            if let p = raw.baseAddress {
                tex.getBytes(p, bytesPerRow: w * 8, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
            }
        }
        return buf
    }

    // A62.3 Live: Core + Telemetrie-Reduktion + Post (px_mv_blend + px_mv_expand_depth + Prev-Blit) in EINEN CommandBuffer.
    func encodeLive(_ cb: MTLCommandBuffer, prevY: MTLTexture, curY: MTLTexture, alpha: Float) -> Bool {
        encodeCore(cb, prevY: prevY, curY: curY)
        let idx = redIdx
        redIdx = (redIdx + 1) % redBufs.count
        lastRedIdx = idx
        let buf = redBufs[idx]
        let p = buf.contents().bindMemory(to: UInt32.self, capacity: 4)
        p[0] = 0; p[1] = 0; p[2] = 0; p[3] = 0
        var g2 = SIMD2<UInt32>(UInt32(a622L2W), UInt32(a622L2H))
        ck(cb, pReduce, a622L2W, a622L2H) { e in
            e.setTexture(self.gridPost, index: 0)
            e.setBuffer(buf, offset: 0, index: 0)
            e.setBytes(&g2, length: 8, index: 1)
        }
        encodePost(cb, alpha: alpha)
        return true
    }

    func readReduce(_ idx: Int) -> (conf: Double, sad: Double, inv: Double) {
        guard idx >= 0 && idx < redBufs.count else { return (0.0, 1.0, 1.0) }
        let p = redBufs[idx].contents().bindMemory(to: UInt32.self, capacity: 4)
        let n = Double(a622L2W * a622L2H)
        let sad = Double(p[0]) / 100000.0 / n
        let conf = Double(p[1]) / 10000.0 / n
        let inv = Double(p[2]) / n
        return (conf, sad, inv)
    }
}

// A62.3: Live-Engine fuer den Decoder (Umschaltung px.motionEngine 0=Vision / 1=Metal-Engine).
// Encodet in den CommandBuffer des Decoders; Telemetrie/Scene-Cut wird im Completion-Handler reduziert.
@objc(PXA622LiveEngine)
public final class PXA622LiveEngine: NSObject {
    private let eng: A622Engine?
    private let lock = NSLock()
    private var failed = false
    private var pendingCut = false
    private var statConf = 0.0
    private var statSad = 0.0
    private var statInv = 0.0
    private var statCut: Int = 0

    public override init() {
        self.eng = A622Engine()
        super.init()
    }

    @objc public var isReady: Bool {
        lock.lock(); defer { lock.unlock() }
        return eng != nil && !failed
    }

    @objc public var motionTexture: MTLTexture? { eng?.mvDense }
    @objc public var depthTexture: MTLTexture? { eng?.depthDense }

    @objc public var lastConf: Double { lock.lock(); defer { lock.unlock() }; return statConf }
    @objc public var lastSad: Double { lock.lock(); defer { lock.unlock() }; return statSad }
    @objc public var lastInv: Double { lock.lock(); defer { lock.unlock() }; return statInv }
    @objc public var lastCut: Int32 { lock.lock(); defer { lock.unlock() }; return Int32(statCut) }

    @objc public func resetState() {
        lock.lock()
        pendingCut = false
        statCut = 0
        lock.unlock()
    }

    @objc public func consumePendingCut() -> Bool {
        lock.lock(); defer { lock.unlock() }
        let c = pendingCut
        pendingCut = false
        return c
    }

    @objc(stepWithPrev:cur:commandBuffer:alpha:)
    public func step(prev: CVPixelBuffer?, cur: CVPixelBuffer, commandBuffer cb: MTLCommandBuffer, alpha: Float) -> Bool {
        guard let eng = eng else { return false }
        lock.lock(); let bad = failed; lock.unlock()
        if bad { return false }
        guard let lp = eng.lumaTexture(prev ?? cur), let lc = eng.lumaTexture(cur) else { return false }
        guard eng.encodeLive(cb, prevY: lp.1, curY: lc.1, alpha: alpha) else { return false }
        let bidx = eng.lastRedIdx
        cb.addCompletedHandler { [weak self] cbuf in
            guard let self = self else { return }
            if cbuf.status == .error {
                self.lock.lock(); self.failed = true; self.lock.unlock()
                return
            }
            let st = eng.readReduce(bidx)
            let cut = (st.sad > 0.03) || (st.conf < 0.45)
            self.lock.lock()
            self.statConf = st.conf
            self.statSad = st.sad
            self.statInv = st.inv
            self.statCut = cut ? 1 : 0
            if cut { self.pendingCut = true }
            self.lock.unlock()
            _ = lp; _ = lc // CVMetalTexture-Refs bis zum GPU-Abschluss halten
        }
        return true
    }
}

private func a622meanRG(_ px: [Float], _ w: Int, _ h: Int) -> [Double] {
    let m = 3
    if w <= 2 * m || h <= 2 * m { return [0.0, 0.0] }
    var sx = 0.0, sy = 0.0, n = 0.0
    for y in m..<(h - m) {
        for x in m..<(w - m) {
            let o = (y * w + x) * 2
            sx += Double(px[o]); sy += Double(px[o + 1]); n += 1
        }
    }
    let d = max(1.0, n)
    return [a622san(sx / d), a622san(sy / d)]
}

// Statistik ueber den inneren Bereich des 240x135-Grids (Rand 6 px ausgeschlossen).
private func a622gridStats(_ px: [Float], w: Int = a622L2W, h: Int = a622L2H) -> [String: Any] {
    var sx = 0.0, sy = 0.0, sm = 0.0, sc = 0.0, ssad = 0.0
    var n = 0.0, inv = 0.0
    var mags: [Double] = []
    let m = 6
    for y in m..<(h - m) {
        for x in m..<(w - m) {
            let o = (y * w + x) * 4
            let vx = Double(px[o]), vy = Double(px[o + 1])
            let conf = Double(px[o + 2]), sad = Double(px[o + 3])
            sx += vx; sy += vy
            let mag = (vx * vx + vy * vy).squareRoot()
            sm += mag; mags.append(mag)
            sc += conf; ssad += sad
            if conf < 0.02 { inv += 1 }
            n += 1
        }
    }
    guard n > 0 else { return [:] }
    let confM = sc / n
    let sadM = ssad / n
    return ["n": Int(n),
            "meanX": a622san(sx / n), "meanY": a622san(sy / n),
            "meanMag": a622san(sm / n), "p50Mag": a622san(a622pct(mags, 0.5)), "p95Mag": a622san(a622pct(mags, 0.95)),
            "confMean": a622san(confM), "sadMean": a622san(sadM), "invalidFrac": a622san(inv / n),
            "cut": (sadM > 0.03) || (confM < 0.45)]
}

// Fehler gegen bekannten Soll-Flow (full-res px, cur->prev)
private func a622gridError(_ px: [Float], ex: Double, ey: Double, w: Int = a622L2W, h: Int = a622L2H) -> [String: Any] {
    var se = 0.0, n = 0.0
    var errs: [Double] = []
    let m = 6
    for y in m..<(h - m) {
        for x in m..<(w - m) {
            let o = (y * w + x) * 4
            let dx = Double(px[o]) - ex, dy = Double(px[o + 1]) - ey
            let e = (dx * dx + dy * dy).squareRoot()
            se += e; errs.append(e); n += 1
        }
    }
    guard n > 0 else { return [:] }
    return ["meanErrPx": a622san(se / n), "p50ErrPx": a622san(a622pct(errs, 0.5)), "p95ErrPx": a622san(a622pct(errs, 0.95))]
}

private func a622hash2(_ ix: Int, _ iy: Int, _ seed: Int) -> Double {
    var h = UInt32(truncatingIfNeeded: ix &* 374761393 &+ iy &* 668265263 &+ seed &* 982451653)
    h = (h ^ (h >> 13)) &* 1274126177
    h ^= h >> 16
    return Double(h & 0xffff) / 65535.0
}

private func a622vnoise(_ x: Int, _ y: Int, _ cell: Int, _ seed: Int) -> Double {
    let gx = Int(floor(Double(x) / Double(cell)))
    let gy = Int(floor(Double(y) / Double(cell)))
    let fx = Double(x) / Double(cell) - Double(gx)
    let fy = Double(y) / Double(cell) - Double(gy)
    let sx = fx * fx * (3.0 - 2.0 * fx)
    let sy = fy * fy * (3.0 - 2.0 * fy)
    let a = a622hash2(gx, gy, seed)
    let b = a622hash2(gx + 1, gy, seed)
    let c = a622hash2(gx, gy + 1, seed)
    let d = a622hash2(gx + 1, gy + 1, seed)
    let top = a + (b - a) * sx
    let bot = c + (d - c) * sx
    return top + (bot - top) * sy
}

// Nicht-periodische Mehrskalen-Textur (Value-Noise) statt ebener Wellen (keine Symmetrie-Mehrdeutigkeiten).
private func a622patValue(_ x: Int, _ y: Int, _ seed: Int) -> Double {
    let v = 0.45 * a622vnoise(x, y, 64, seed) + 0.30 * a622vnoise(x, y, 16, seed + 11)
          + 0.20 * a622vnoise(x, y, 4, seed + 23) + 0.05 * a622hash2(x, y, seed + 37)
    return min(1.0, max(0.0, v * 0.8 + 0.1))
}

// Synthetisches P010-Frame: Muster(x-dx, y-dy) mit Wrap (Objekt bewegt sich +dx/+dy von prev nach cur).
private func a622makeSynth(dx: Int, dy: Int, seed: Int) -> CVPixelBuffer? {
    let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
                                kCVPixelBufferMetalCompatibilityKey as String: true]
    var pb: CVPixelBuffer?
    let st = CVPixelBufferCreate(kCFAllocatorDefault, a622W, a622H, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, attrs as CFDictionary, &pb)
    if st != kCVReturnSuccess { return nil }
    guard let buf = pb else { return nil }
    CVPixelBufferLockBaseAddress(buf, [])
    defer { CVPixelBufferUnlockBaseAddress(buf, []) }
    if let yb = CVPixelBufferGetBaseAddressOfPlane(buf, 0) {
        let rb = CVPixelBufferGetBytesPerRowOfPlane(buf, 0)
        for y in 0..<a622H {
            let row = yb.advanced(by: y * rb).assumingMemoryBound(to: UInt16.self)
            let sy = ((y - dy) % a622H + a622H) % a622H
            for x in 0..<a622W {
                let sx = ((x - dx) % a622W + a622W) % a622W
                let v = a622patValue(sx, sy, seed)
                row[x] = UInt16(v * 1023.0) << 6
            }
        }
    }
    if let cb = CVPixelBufferGetBaseAddressOfPlane(buf, 1) {
        let rb = CVPixelBufferGetBytesPerRowOfPlane(buf, 1)
        let ch = CVPixelBufferGetHeightOfPlane(buf, 1)
        for y in 0..<ch {
            let row = cb.advanced(by: y * rb).assumingMemoryBound(to: UInt16.self)
            let n = rb / 2
            for x in 0..<n { row[x] = 32768 }
        }
    }
    return buf
}

private let a622visionQueue = DispatchQueue(label: "px.a622.vision", qos: .utility)

private func a622visionFlow(prev: CVPixelBuffer, cur: CVPixelBuffer, accuracy: Int) -> [String: Any] {
    let tracker = VisionFlowTracker()
    _ = tracker.flow(from: prev, accuracy: accuracy)
    let t0 = CACurrentMediaTime()
    guard let f2 = tracker.flow(from: cur, accuracy: accuracy) else { return ["err": "second flow nil"] }
    let ms = (CACurrentMediaTime() - t0) * 1000.0
    let w = CVPixelBufferGetWidth(f2), h = CVPixelBufferGetHeight(f2)
    let bpr = CVPixelBufferGetBytesPerRow(f2)
    var vals: [Float] = []
    CVPixelBufferLockBaseAddress(f2, .readOnly)
    if let base = CVPixelBufferGetBaseAddress(f2) {
        let bpp = w > 0 ? bpr / w : 0
        if bpp == 16 {
            for y in 0..<h {
                let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float.self)
                for x in 0..<w { vals.append(row[x * 4]); vals.append(row[x * 4 + 1]) }
            }
        } else if bpp == 8 {
            for y in 0..<h {
                let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float.self)
                for x in 0..<w { vals.append(row[x * 2]); vals.append(row[x * 2 + 1]) }
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(f2, .readOnly)
    if vals.count != w * h * 2 { return ["err": "unexpected vision fmt"] }
    return ["w": w, "h": h, "ms": a622san(ms), "vals": vals]
}

private func a622visionOnQueue(prev: CVPixelBuffer, cur: CVPixelBuffer, accuracy: Int) async -> [String: Any] {
    await withCheckedContinuation { (cont: CheckedContinuation<[String: Any], Never>) in
        a622visionQueue.async {
            let r = a622visionFlow(prev: prev, cur: cur, accuracy: accuracy)
            cont.resume(returning: r)
        }
    }
}

private func a622compare(engineGrid: [Float], vision: [String: Any]) -> [String: Any] {
    guard let vals = vision["vals"] as? [Float], let vw = vision["w"] as? Int, let vh = vision["h"] as? Int, vw > 0, vh > 0 else {
        return ["err": "no vision values"]
    }
    var sumCos = 0.0, sumMagE = 0.0, sumMagV = 0.0, n = 0.0, good = 0.0
    var sumVx = 0.0, sumVy = 0.0, sumEx = 0.0, sumEy = 0.0
    for gy in 0..<vh {
        for gx in 0..<vw {
            let fx = Double(vals[(gy * vw + gx) * 2])
            let fy = Double(vals[(gy * vw + gx) * 2 + 1])
            // Engine-Grid (240x135) an der Vision-Grid-Position (96x54) abtasten
            let ex0 = min(a622L2W - 1, max(0, Int((Double(gx) + 0.5) * Double(a622L2W) / Double(vw))))
            let ey0 = min(a622L2H - 1, max(0, Int((Double(gy) + 0.5) * Double(a622L2H) / Double(vh))))
            let o = (ey0 * a622L2W + ex0) * 4
            let ex = Double(engineGrid[o]), ey = Double(engineGrid[o + 1])
            let me = (ex * ex + ey * ey).squareRoot()
            let mv = (fx * fx + fy * fy).squareRoot()
            sumMagE += me; sumMagV += mv
            sumEx += ex; sumEy += ey; sumVx += fx; sumVy += fy
            if me > 0.05 && mv > 0.001 {
                let c = (ex * fx + ey * fy) / (me * mv)
                sumCos += c
                if c > 0.5 { good += 1 }
            }
            n += 1
        }
    }
    guard n > 0 else { return [:] }
    let vScaleX = Double(a622W) / 343.0
    let vScaleY = Double(a622H) / 210.0
    return ["n": Int(n),
            "engineMeanMagPx": a622san(sumMagE / n), "visionMeanMagRaw": a622san(sumMagV / n),
            "visionMeanMagCalPx": a622san(sumMagV / n * (vScaleX + vScaleY) * 0.5),
            "meanCos": a622san(sumCos / max(1.0, n)), "fracCosGt05": a622san(good / n),
            "engineMeanVec": [a622san(sumEx / n), a622san(sumEy / n)],
            "visionMeanVecRaw": [a622san(sumVx / n), a622san(sumVy / n)],
            "visionMeanVecCalPx": [a622san(sumVx / n * vScaleX), a622san(sumVy / n * vScaleY)]]
}

private func a622run(prev: CVPixelBuffer, cur: CVPixelBuffer, outW: Int, outH: Int) async -> [String: Any] {
    var out: [String: Any] = [:]
    out["probeVer"] = 1
    out["t"] = Date().timeIntervalSince1970
    out["ios"] = ProcessInfo.processInfo.operatingSystemVersionString
    out["outW"] = outW; out["outH"] = outH
    out["thermalStart"] = ProcessInfo.processInfo.thermalState.rawValue
    out["lowPowerStart"] = ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0
    out["src"] = ["w": CVPixelBufferGetWidth(cur), "h": CVPixelBufferGetHeight(cur), "fmt": a622fourcc(CVPixelBufferGetPixelFormatType(cur)),
                  "prevFmt": a622fourcc(CVPixelBufferGetPixelFormatType(prev)), "prevW": CVPixelBufferGetWidth(prev), "prevH": CVPixelBufferGetHeight(prev)]
    let ud = UserDefaults.standard
    let accuracy = ud.object(forKey: "px.tempVisionAcc") != nil ? ud.integer(forKey: "px.tempVisionAcc") : 1
    out["visionAccuracy"] = accuracy
    out["engine"] = ["levels": "L0 60x34 r4 (+penalty 0.02) -> L1 120x68 r3 -> L2 240x135 r2 -> LK 240x135 x2 -> smooth; out full-res px cur->prev",
                     "search": "5x5 SAD; L0-Penalty 0.02/px", "post": "px_mv_blend(alpha 0.45) + px_mv_expand_depth(mvsign +1)"]
    a622progress("start")
    guard let eng = A622Engine() else { out["err"] = "engine init failed"; return out }
    a622progress("engine init ok")

    // 1) Synthetische Bewegungstests + Scene-Cut (CVMetalTexture-Refs bis Ende der Schleife halten)
    var syn: [String: Any] = [:]
    if let a = a622makeSynth(dx: 0, dy: 0, seed: 1), let b8 = a622makeSynth(dx: 8, dy: 4, seed: 1),
       let b24 = a622makeSynth(dx: 24, dy: 12, seed: 1), let b48 = a622makeSynth(dx: 48, dy: 24, seed: 1),
       let b96 = a622makeSynth(dx: 96, dy: 64, seed: 1), let bU = a622makeSynth(dx: 0, dy: 0, seed: 7) {
        var holds: [(CVMetalTexture, MTLTexture)] = []
        var grids: [String: [Float]] = [:]
        func runSyn(_ p: CVPixelBuffer, _ c: CVPixelBuffer, _ key: String, _ ex: Double, _ ey: Double, _ withErr: Bool) {
            guard let tp = eng.lumaTexture(p), let tc = eng.lumaTexture(c), let cb = eng.queue.makeCommandBuffer() else {
                syn[key] = ["err": "luma/cb"]; return
            }
            holds.append(tp); holds.append(tc)
            eng.encodeCore(cb, prevY: tp.1, curY: tc.1)
            cb.commit(); cb.waitUntilCompleted()
            let px = eng.readGrid(eng.gridPost)
            grids[key] = px
            var r = a622gridStats(px)
            if withErr { r["error"] = a622gridError(px, ex: ex, ey: ey) }
            let l0 = eng.readRG(eng.flowL0, a622L0W, a622L0H)
            let l1 = eng.readRG(eng.flowL1, a622L1W, a622L1H)
            r["L0meanL2px"] = a622meanRG(l0, a622L0W, a622L0H)
            r["L1meanL2px"] = a622meanRG(l1, a622L1W, a622L1H)
            syn[key] = r
        }
        runSyn(a, b8, "shift_8_4", -8.0, -4.0, true)
        runSyn(a, b24, "shift_24_12", -24.0, -12.0, true)
        runSyn(a, b48, "shift_48_24", -48.0, -24.0, true)
        runSyn(a, b96, "shift_96_64", -96.0, -64.0, true)
        runSyn(a, bU, "scene_cut_unrelated", 0.0, 0.0, false)
        runSyn(a, a, "static_identical", 0.0, 0.0, false)
        _ = holds.count
        // Vision auf denselben synthetischen Paaren (Vergleich Bewegungsrichtung/-groesse)
        var vcSyn: [String: Any] = [:]
        for (key, curB) in [("shift_24_12", b24), ("shift_96_64", b96)] {
            let vis = await a622visionOnQueue(prev: a, cur: curB, accuracy: accuracy)
            if vis["err"] == nil, let g = grids[key] {
                var c = a622compare(engineGrid: g, vision: vis)
                c["visionMs"] = (vis["ms"] as? Double) ?? -1.0
                vcSyn[key] = c
            } else {
                vcSyn[key] = ["err": vis["err"] ?? "vision failed"]
            }
        }
        out["visionSynthetic"] = vcSyn
    } else {
        syn["err"] = "synthetic buffer allocation failed"
    }
    out["synthetic"] = syn
    a622progress("synthetic done")

    // 2) Echtes Frame-Paar: Timing (Core + Post getrennt), danach Stats + Vision-Vergleich
    guard let lp = eng.lumaTexture(prev), let lc = eng.lumaTexture(cur) else {
        out["err"] = "luma texture (real) failed"
        return out
    }
    let holdP = lp.0, pY = lp.1, holdC = lc.0, cY = lc.1
    // Warm-up (5, nicht gewertet)
    for _ in 0..<5 {
        if let cb1 = eng.queue.makeCommandBuffer() { eng.encodeCore(cb1, prevY: pY, curY: cY); cb1.commit(); cb1.waitUntilCompleted() }
        if let cb2 = eng.queue.makeCommandBuffer() { eng.encodePost(cb2, alpha: 0.45); cb2.commit(); cb2.waitUntilCompleted() }
    }
    var coreGpu: [Double] = [], postGpu: [Double] = [], wallTotal: [Double] = []
    for _ in 0..<30 {
        let t0 = CACurrentMediaTime()
        var gCore = -1.0, gPost = -1.0
        if let cb1 = eng.queue.makeCommandBuffer() {
            eng.encodeCore(cb1, prevY: pY, curY: cY)
            cb1.commit(); cb1.waitUntilCompleted()
            gCore = (cb1.gpuEndTime - cb1.gpuStartTime) * 1000.0
        }
        if let cb2 = eng.queue.makeCommandBuffer() {
            eng.encodePost(cb2, alpha: 0.45)
            cb2.commit(); cb2.waitUntilCompleted()
            gPost = (cb2.gpuEndTime - cb2.gpuStartTime) * 1000.0
        }
        wallTotal.append((CACurrentMediaTime() - t0) * 1000.0)
        coreGpu.append(gCore); postGpu.append(gPost)
    }
    let realPx = eng.readGrid(eng.gridPost)
    var realStats = a622gridStats(realPx)
    let totalGpu = zip(coreGpu, postGpu).map { $0.0 + $0.1 }
    realStats["timing"] = ["n": coreGpu.count,
                           "coreGpuP50ms": a622san(a622pct(coreGpu, 0.5)), "coreGpuP95ms": a622san(a622pct(coreGpu, 0.95)),
                           "coreGpuMinMs": a622san(coreGpu.min() ?? -1.0), "coreGpuMaxMs": a622san(coreGpu.max() ?? -1.0),
                           "postGpuP50ms": a622san(a622pct(postGpu, 0.5)), "postGpuP95ms": a622san(a622pct(postGpu, 0.95)),
                           "totalGpuP50ms": a622san(a622pct(totalGpu, 0.5)), "totalGpuP95ms": a622san(a622pct(totalGpu, 0.95)),
                           "totalGpuMinMs": a622san(totalGpu.min() ?? -1.0), "totalGpuMaxMs": a622san(totalGpu.max() ?? -1.0),
                           "wallP50ms": a622san(a622pct(wallTotal, 0.5)), "wallP95ms": a622san(a622pct(wallTotal, 0.95))]
    out["real"] = realStats
    a622progress("timing done")
    _ = holdP; _ = holdC

    // 3) Vision-Vergleich auf demselben echten Paar
    let vis = await a622visionOnQueue(prev: prev, cur: cur, accuracy: accuracy)
    var vc: [String: Any] = [:]
    if vis["err"] == nil {
        vc = a622compare(engineGrid: realPx, vision: vis)
        vc["visionMs"] = vis["ms"] ?? -1.0
        vc["visionW"] = vis["w"] ?? 0
        vc["visionH"] = vis["h"] ?? 0
    } else {
        vc["err"] = vis["err"] ?? "vision failed"
    }
    out["visionCompare"] = vc

    out["thermalEnd"] = ProcessInfo.processInfo.thermalState.rawValue
    out["lowPowerEnd"] = ProcessInfo.processInfo.isLowPowerModeEnabled ? 1 : 0
    out["done"] = Date().timeIntervalSince1970
    a622progress("done")
    return out
}

private func a622writeJSON(_ obj: [String: Any]) {
    guard let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
    let url = dir.appendingPathComponent("a622_probe.json")
    do {
        let data = try JSONSerialization.data(withJSONObject: obj, options: [])
        try data.write(to: url, options: .atomic)
    } catch {
        let fallback: [String: Any] = ["t": Date().timeIntervalSince1970, "status": "write_error", "err": "\(error)"]
        if let d = try? JSONSerialization.data(withJSONObject: fallback, options: []) {
            try? d.write(to: url, options: .atomic)
        }
    }
}

private func a622launch(prev: CVPixelBuffer, cur: CVPixelBuffer, outW: Int, outH: Int) {
    Task.detached(priority: .utility) {
        let res = await a622run(prev: prev, cur: cur, outW: outW, outH: outH)
        a622writeJSON(res)
    }
}

@_cdecl("PXA622ProbeRun")
public func PXA622ProbeRun(_ prevPB: CVPixelBuffer, _ curPB: CVPixelBuffer, _ outW: Int32, _ outH: Int32) {
    a622launch(prev: prevPB, cur: curPB, outW: Int(outW), outH: Int(outH))
}
