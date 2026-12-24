// A64.7b: echte MetalFX-Spatial-Basis fuer 60-Frame-GOP-Clip exportieren + BGR10A2-Kanalreihenfolge-Selbsttest.
// Shipping-Default: BGR10A2Unorm Input/Output, .hdr, 1920x1080 -> 2732x1537.
// Input: Documents/A64Stream60.yuv (yuv420p10le, 50 fps, 60 Frames, PTS/Display-Reihenfolge) falls vorhanden,
// sonst gebundleter Einzelframe. Output: Documents/spatial_base_rgb10_60.bin (60 * 2732*1537 uint32 gepackt R|G<<10|B<<20|A<<30).
import UIKit
import Foundation
import Metal
import MetalFX
import QuartzCore

private let W = 1920, H = 1080, OW = 2732, OH = 1537
private let kWY = W * H * 2, kWC = (W / 2) * (H / 2) * 2
private let kFrameBytes = kWY + 2 * kWC
private let kOutFrameBytes = OW * OH * 4
private let kMaxFrames = 60

private let msl = """
#include <metal_stdlib>
using namespace metal;
kernel void exp_yuv_to_rgba(texture2d<float, access::sample> texY [[texture(0)]],
                            texture2d<float, access::sample> texC [[texture(1)]],
                            texture2d<float, access::write> outTex [[texture(2)]],
                            constant uint2 &size [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= size.x || gid.y >= size.y) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(size);
    float y = texY.sample(s, uv).r; float2 c = texC.sample(s, uv).rg;
    float yy = (y * 1023.0 - 64.0) / 876.0;
    float cb = (c.x * 1023.0 - 512.0) / 896.0;
    float cr = (c.y * 1023.0 - 512.0) / 896.0;
    float3 rgb;
    rgb.r = yy + 1.4746 * cr;
    rgb.g = yy - 0.1646 * cb - 0.5714 * cr;
    rgb.b = yy + 1.8814 * cb;
    outTex.write(float4(rgb, 1.0), gid);
}
inline uint exp_pack(float4 c) {
    uint r = uint(round(clamp(c.r, 0.0, 1.0) * 1023.0));
    uint g = uint(round(clamp(c.g, 0.0, 1.0) * 1023.0));
    uint b = uint(round(clamp(c.b, 0.0, 1.0) * 1023.0));
    uint a = uint(round(clamp(c.a, 0.0, 1.0) * 3.0));
    return (r & 1023u) | ((g & 1023u) << 10) | ((b & 1023u) << 20) | ((a & 3u) << 30);
}
kernel void exp_pack_rgb10(texture2d<float, access::read> tex [[texture(0)]],
                           device uint32_t *outBuf [[buffer(0)]], constant uint &outW [[buffer(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 2732 || gid.y >= 1537) return;
    outBuf[gid.y * outW + gid.x] = exp_pack(tex.read(gid));
}
kernel void exp_selftest_write(texture2d<float, access::write> tex [[texture(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid > 3) return;
    float4 c = float4(0.0);
    if (gid == 0) c = float4(1, 0, 0, 1);       // Rot + Alpha voll
    else if (gid == 1) c = float4(0, 1, 0, 1);  // Gruen + Alpha voll
    else if (gid == 2) c = float4(0, 0, 1, 1);  // Blau + Alpha voll
    else c = float4(0, 0, 0, 1);                // Schwarz + Alpha voll
    tex.write(c, uint2(gid, 0));
}
kernel void exp_selftest_pack(texture2d<float, access::read> tex [[texture(0)]],
                              device uint32_t *outBuf [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid > 3) return;
    outBuf[gid] = exp_pack(tex.read(uint2(gid, 0)));
}
"""

private func docURL(_ name: String) -> URL? {
    FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent(name)
}
private func writeMeta(_ obj: [String: Any], _ name: String) {
    if let u = docURL(name), let d = try? JSONSerialization.data(withJSONObject: obj, options: []) { try? d.write(to: u, options: .atomic) }
}

private func runExport() {
    var meta: [String: Any] = ["t": Date().timeIntervalSince1970, "config": "shipping-default BGR10A2Unorm/HDR 1920x1080->2732x1537"]
    do {
        guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { throw NSError(domain: "exp", code: 1) }
        meta["device"] = dev.name
        guard let lib = try? dev.makeLibrary(source: msl, options: nil),
              let fYuv = lib.makeFunction(name: "exp_yuv_to_rgba"), let fPack = lib.makeFunction(name: "exp_pack_rgb10"),
              let fSw = lib.makeFunction(name: "exp_selftest_write"), let fSp = lib.makeFunction(name: "exp_selftest_pack"),
              let pYuv = try? dev.makeComputePipelineState(function: fYuv), let pPack = try? dev.makeComputePipelineState(function: fPack),
              let pSw = try? dev.makeComputePipelineState(function: fSw), let pSp = try? dev.makeComputePipelineState(function: fSp)
        else { throw NSError(domain: "exp", code: 2) }
        func mk(_ fmt: MTLPixelFormat, _ w: Int, _ h: Int, _ usage: MTLTextureUsage, _ storage: MTLStorageMode) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
            d.usage = usage; d.storageMode = storage; return dev.makeTexture(descriptor: d)
        }
        func dispatch(_ cb: MTLCommandBuffer, _ pipe: MTLComputePipelineState, _ w: Int, _ h: Int, _ cfg: (MTLComputeCommandEncoder) -> Void) {
            guard let e = cb.makeComputeCommandEncoder() else { return }
            e.setComputePipelineState(pipe); cfg(e)
            let tw = max(1, min(pipe.threadExecutionWidth, w)); let th = max(1, min(pipe.maxTotalThreadsPerThreadgroup / tw, h))
            e.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1)); e.endEncoding()
        }
        // 1) BGR10A2-Kanalreihenfolge-Selbsttest (logisches Rot/Gruen/Blau/Alpha schreiben -> via texture.read + Packen zuruecklesen)
        guard let stTex = mk(.bgr10a2Unorm, 4, 1, [.shaderRead, .shaderWrite], .shared), let stBuf = dev.makeBuffer(length: 16, options: .storageModeShared), let stCb = queue.makeCommandBuffer() else { throw NSError(domain: "exp", code: 3) }
        dispatch(stCb, pSw, 4, 1) { e in e.setTexture(stTex, index: 0) }
        dispatch(stCb, pSp, 4, 1) { e in e.setTexture(stTex, index: 0); e.setBuffer(stBuf, offset: 0, index: 0) }
        stCb.commit(); stCb.waitUntilCompleted()
        let sp = stBuf.contents().bindMemory(to: UInt32.self, capacity: 4)
        let expected: [UInt32] = [1023 | (3 << 30), (1023 << 10) | (3 << 30), (1023 << 20) | (3 << 30), (3 << 30)]
        var selfTestOk = true
        for i in 0..<4 { if sp[i] != expected[i] { selfTestOk = false } }
        meta["channel_selftest"] = ["passed": selfTestOk, "raw_hex": (0..<4).map { String(format: "0x%08X", sp[$0]) },
                                    "expected_hex": expected.map { String(format: "0x%08X", $0) },
                                    "note": "logical RGBA write to BGR10A2Unorm -> texture.read -> packed R|G<<10|B<<20|A<<30"]

        // 2) Input laden: bevorzugt gepushter 60-Frame-Stream in Documents, sonst gebundleter Einzelframe
        var frames = 1
        var inputDesc = "bundle-single"
        var data: Data
        if let u60 = docURL("A64Stream60.yuv"), FileManager.default.fileExists(atPath: u60.path),
           let d60 = try? Data(contentsOf: u60, options: .mappedIfSafe), d60.count >= kFrameBytes {
            data = d60; frames = min(kMaxFrames, d60.count / kFrameBytes); inputDesc = "Documents/A64Stream60.yuv"
        } else {
            guard let path = Bundle.main.path(forResource: "A64StreamYUV", ofType: "yuv") else { throw NSError(domain: "exp", code: 4) }
            data = try Data(contentsOf: URL(fileURLWithPath: path)); frames = 1
        }
        meta["input"] = inputDesc; meta["frame_count"] = frames; meta["frame_bytes_in"] = kFrameBytes; meta["frame_bytes_out"] = kOutFrameBytes
        let all = [UInt8](data)
        guard let yTex = mk(.r16Unorm, W, H, [.shaderRead], .shared), let cTex = mk(.rg16Unorm, W / 2, H / 2, [.shaderRead], .shared),
              let rgbIn = mk(.bgr10a2Unorm, W, H, [.shaderRead, .shaderWrite], .private),
              let spOut = mk(.bgr10a2Unorm, OW, OH, [.shaderRead, .shaderWrite, .renderTarget], .private),
              let outBuf = dev.makeBuffer(length: kOutFrameBytes, options: .storageModeShared) else { throw NSError(domain: "exp", code: 5) }
        let desc = MTLFXSpatialScalerDescriptor()
        desc.inputWidth = W; desc.inputHeight = H; desc.outputWidth = OW; desc.outputHeight = OH
        desc.colorTextureFormat = .bgr10a2Unorm; desc.outputTextureFormat = .bgr10a2Unorm; desc.colorProcessingMode = .hdr
        guard let scaler = desc.makeSpatialScaler(device: dev) else { throw NSError(domain: "exp", code: 6) }
        let outName = frames > 1 ? "spatial_base_rgb10_60.bin" : "spatial_base_rgb10.bin"
        guard let outUrl = docURL(outName) else { throw NSError(domain: "exp", code: 7) }
        FileManager.default.createFile(atPath: outUrl.path, contents: nil)
        let fh = try FileHandle(forWritingTo: outUrl)
        defer { try? fh.close() }
        var y16 = [UInt16](repeating: 0, count: W * H)
        var c16 = [UInt16](repeating: 0, count: (W / 2) * (H / 2) * 2)
        var frameYMin = [Int](), frameYMax = [Int]()
        for f in 0..<frames {
            let base = f * kFrameBytes
            func u16(_ o: Int) -> Int { Int(all[o]) | (Int(all[o + 1]) << 8) }
            var mn = 2047, mx = -1
            for i in 0..<(W * H) {
                let v = min(1023, max(0, u16(base + i * 2)))
                if v < mn { mn = v }; if v > mx { mx = v }
                y16[i] = UInt16(v) << 6
            }
            let uOff = base + kWY, vOff = base + kWY + kWC
            for i in 0..<((W / 2) * (H / 2)) {
                let u = min(1023, max(0, u16(uOff + i * 2))); let v = min(1023, max(0, u16(vOff + i * 2)))
                c16[i * 2] = UInt16(u) << 6; c16[i * 2 + 1] = UInt16(v) << 6
            }
            frameYMin.append(mn); frameYMax.append(mx)
            y16.withUnsafeBytes { b in if let p = b.baseAddress { yTex.replace(region: MTLRegionMake2D(0, 0, W, H), mipmapLevel: 0, withBytes: p, bytesPerRow: W * 2) } }
            c16.withUnsafeBytes { b in if let p = b.baseAddress { cTex.replace(region: MTLRegionMake2D(0, 0, W / 2, H / 2), mipmapLevel: 0, withBytes: p, bytesPerRow: (W / 2) * 4) } }
            guard let cb = queue.makeCommandBuffer() else { throw NSError(domain: "exp", code: 8) }
            var sz = uint2(UInt32(W), UInt32(H))
            dispatch(cb, pYuv, W, H) { e in e.setTexture(yTex, index: 0); e.setTexture(cTex, index: 1); e.setTexture(rgbIn, index: 2); e.setBytes(&sz, length: MemoryLayout<uint2>.stride, index: 0) }
            scaler.colorTexture = rgbIn; scaler.outputTexture = spOut; scaler.encode(commandBuffer: cb)
            var ow = UInt32(OW)
            dispatch(cb, pPack, OW, OH) { e in e.setTexture(spOut, index: 0); e.setBuffer(outBuf, offset: 0, index: 0); e.setBytes(&ow, length: 4, index: 1) }
            cb.commit(); cb.waitUntilCompleted()
            if cb.status != .completed { throw NSError(domain: "exp", code: 9, userInfo: [NSLocalizedDescriptionKey: "frame \(f) cb \(cb.status.rawValue)"]) }
            let chunk = Data(bytes: outBuf.contents(), count: kOutFrameBytes)
            try fh.write(contentsOf: chunk)
            writeMeta(["t": Date().timeIntervalSince1970, "ok_still_running": true, "frame": f + 1, "frames": frames, "file": outName, "selftest": selfTestOk], "a64_export_progress.json")
        }
        try fh.synchronize()
        meta["ok"] = true; meta["file"] = outName; meta["frames_written"] = frames; meta["bytes"] = frames * kOutFrameBytes
        meta["width"] = OW; meta["height"] = OH; meta["y_min_per_frame"] = frameYMin; meta["y_max_per_frame"] = frameYMax
    } catch {
        meta["ok"] = false; meta["err"] = "\(error)"
    }
    meta["done"] = Date().timeIntervalSince1970
    writeMeta(meta, "a64_export_done.json")
}

@UIApplicationMain
class AppDelegate: UIResponder, UIApplicationDelegate {
    var window: UIWindow?
    func application(_ application: UIApplication, didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        let w = UIWindow(frame: UIScreen.main.bounds); let vc = UIViewController(); vc.view.backgroundColor = .black
        let lbl = UILabel(frame: UIScreen.main.bounds); lbl.textColor = .white; lbl.textAlignment = .center; lbl.numberOfLines = 0
        lbl.text = "SpatialExport A64.7b laeuft..."; vc.view.addSubview(lbl); w.rootViewController = vc; w.makeKeyAndVisible(); self.window = w
        UIApplication.shared.isIdleTimerDisabled = true
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 1.0) { runExport(); DispatchQueue.main.async { lbl.text = "SpatialExport fertig" } }
        return true
    }
}
