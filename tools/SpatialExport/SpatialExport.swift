// A64.7: echte MetalFX-Spatial-Basis auf M1 mit Shipping-Default-Konfiguration exportieren.
// Shipping Default (px.floatMid/px.hdrLinear aus): BGR10A2Unorm Input/Output, colorProcessingMode .hdr,
// 1920x1080 -> 2732x1537. Input: A64StreamYUV.yuv (yuv420p10le 1920x1080) via Shipping-YUV->RGB-Matrix.
import UIKit
import Foundation
import Metal
import MetalFX
import QuartzCore

private let W = 1920, H = 1080, OW = 2732, OH = 1537
private let kWY = W * H * 2
private let kWC = (W / 2) * (H / 2) * 2
private let kFrameBytes = kWY + 2 * kWC // Y + U + V (u16 planes)

private let msl = """
#include <metal_stdlib>
using namespace metal;

kernel void exp_yuv_to_rgba(texture2d<float, access::sample> texY [[texture(0)]],
                            texture2d<float, access::sample> texC [[texture(1)]],
                            texture2d<float, access::write> outTex [[texture(2)]],
                            constant uint2 &size [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= size.x || gid.y >= size.y) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(size);
    float y = texY.sample(s, uv).r;
    float2 c = texC.sample(s, uv).rg;
    // identisch zu px_yuv_to_rgba (tenBit=1, use2020=1, chromaMode=0, jit=0)
    float yy = (y * 1023.0 - 64.0) / 876.0;
    float cb = (c.x * 1023.0 - 512.0) / 896.0;
    float cr = (c.y * 1023.0 - 512.0) / 896.0;
    float3 rgb;
    rgb.r = yy + 1.4746 * cr;
    rgb.g = yy - 0.1646 * cb - 0.5714 * cr;
    rgb.b = yy + 1.8814 * cb;
    outTex.write(float4(rgb, 1.0), gid);
}

kernel void exp_pack_rgb10(texture2d<float, access::read> tex [[texture(0)]],
                           device uint32_t *outBuf [[buffer(0)]],
                           constant uint &outW [[buffer(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 2732 || gid.y >= 1537) return;
    float4 c = tex.read(gid);
    uint r = uint(round(clamp(c.r, 0.0, 1.0) * 1023.0));
    uint g = uint(round(clamp(c.g, 0.0, 1.0) * 1023.0));
    uint b = uint(round(clamp(c.b, 0.0, 1.0) * 1023.0));
    uint a = uint(round(clamp(c.a, 0.0, 1.0) * 3.0));
    outBuf[gid.y * outW + gid.x] = (r & 1023u) | ((g & 1023u) << 10) | ((b & 1023u) << 20) | ((a & 3u) << 30);
}
"""

private func docURL(_ name: String) -> URL? {
    FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent(name)
}

private func runExport() {
    var meta: [String: Any] = ["t": Date().timeIntervalSince1970, "config": "shipping-default BGR10A2Unorm/HDR 1920x1080->2732x1537"]
    do {
        guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { throw NSError(domain: "exp", code: 1) }
        meta["device"] = dev.name
        guard let path = Bundle.main.path(forResource: "A64StreamYUV", ofType: "yuv") else { throw NSError(domain: "exp", code: 2) }
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        if data.count != kFrameBytes { throw NSError(domain: "exp", code: 3, userInfo: [NSLocalizedDescriptionKey: "size \(data.count) != \(kFrameBytes)"]) }
        let raw = [UInt8](data)
        func u16(_ o: Int) -> Int { Int(raw[o]) | (Int(raw[o + 1]) << 8) }
        var y16 = [UInt16](repeating: 0, count: W * H)
        for i in 0..<(W * H) { y16[i] = UInt16(max(0, min(1023, u16(i * 2)))) << 6 }
        var c16 = [UInt16](repeating: 0, count: (W / 2) * (H / 2) * 2)
        let uOff = kWY, vOff = kWY + kWC
        for i in 0..<((W / 2) * (H / 2)) {
            let u = max(0, min(1023, u16(uOff + i * 2)))
            let v = max(0, min(1023, u16(vOff + i * 2)))
            c16[i * 2] = UInt16(u) << 6
            c16[i * 2 + 1] = UInt16(v) << 6
        }
        func mk(_ fmt: MTLPixelFormat, _ w: Int, _ h: Int, _ usage: MTLTextureUsage, _ storage: MTLStorageMode) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
            d.usage = usage; d.storageMode = storage
            return dev.makeTexture(descriptor: d)
        }
        guard let yTex = mk(.r16Unorm, W, H, [.shaderRead], .shared),
              let cTex = mk(.rg16Unorm, W / 2, H / 2, [.shaderRead], .shared),
              let rgbIn = mk(.bgr10a2Unorm, W, H, [.shaderRead, .shaderWrite], .private),
              let spOut = mk(.bgr10a2Unorm, OW, OH, [.shaderRead, .shaderWrite, .renderTarget], .private),
              let outBuf = dev.makeBuffer(length: OW * OH * 4, options: .storageModeShared) else { throw NSError(domain: "exp", code: 4) }
        y16.withUnsafeBytes { b in if let p = b.baseAddress { yTex.replace(region: MTLRegionMake2D(0, 0, W, H), mipmapLevel: 0, withBytes: p, bytesPerRow: W * 2) } }
        c16.withUnsafeBytes { b in if let p = b.baseAddress { cTex.replace(region: MTLRegionMake2D(0, 0, W / 2, H / 2), mipmapLevel: 0, withBytes: p, bytesPerRow: (W / 2) * 4) } }
        guard let lib = try? dev.makeLibrary(source: msl, options: nil),
              let fYuv = lib.makeFunction(name: "exp_yuv_to_rgba"),
              let fPack = lib.makeFunction(name: "exp_pack_rgb10"),
              let pYuv = try? dev.makeComputePipelineState(function: fYuv),
              let pPack = try? dev.makeComputePipelineState(function: fPack) else { throw NSError(domain: "exp", code: 5) }
        let desc = MTLFXSpatialScalerDescriptor()
        desc.inputWidth = W; desc.inputHeight = H; desc.outputWidth = OW; desc.outputHeight = OH
        desc.colorTextureFormat = .bgr10a2Unorm; desc.outputTextureFormat = .bgr10a2Unorm
        desc.colorProcessingMode = .hdr
        guard let scaler = desc.makeSpatialScaler(device: dev) else { throw NSError(domain: "exp", code: 6) }
        guard let cb = queue.makeCommandBuffer() else { throw NSError(domain: "exp", code: 7) }
        func dispatch(_ pipe: MTLComputePipelineState, _ w: Int, _ h: Int, _ gridW: Int, _ gridH: Int, _ cfg: (MTLComputeCommandEncoder) -> Void) {
            guard let e = cb.makeComputeCommandEncoder() else { return }
            e.setComputePipelineState(pipe); cfg(e)
            let tw = max(1, min(pipe.threadExecutionWidth, gridW))
            let th = max(1, min(pipe.maxTotalThreadsPerThreadgroup / tw, gridH))
            e.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
            e.endEncoding()
        }
        var sz = uint2(UInt32(W), UInt32(H))
        dispatch(pYuv, W, H, W, H) { e in
            e.setTexture(yTex, index: 0); e.setTexture(cTex, index: 1); e.setTexture(rgbIn, index: 2)
            e.setBytes(&sz, length: MemoryLayout<uint2>.stride, index: 0)
        }
        scaler.colorTexture = rgbIn
        scaler.outputTexture = spOut
        scaler.encode(commandBuffer: cb)
        var outW = UInt32(OW)
        dispatch(pPack, OW, OH, OW, OH) { e in
            e.setTexture(spOut, index: 0); e.setBuffer(outBuf, offset: 0, index: 0)
            e.setBytes(&outW, length: 4, index: 1)
        }
        cb.commit(); cb.waitUntilCompleted()
        if cb.status != .completed { throw NSError(domain: "exp", code: 8, userInfo: [NSLocalizedDescriptionKey: "cb status \(cb.status.rawValue) \(String(describing: cb.error))"]) }
        let outData = Data(bytes: outBuf.contents(), count: OW * OH * 4)
        guard let outUrl = docURL("spatial_base_rgb10.bin") else { throw NSError(domain: "exp", code: 9) }
        try outData.write(to: outUrl, options: .atomic)
        meta["ok"] = true
        meta["bytes"] = outData.count
        meta["width"] = OW; meta["height"] = OH
        meta["file"] = outUrl.lastPathComponent
        meta["input_y_minmax"] = [Int(y16.map { Int($0 >> 6) }.min() ?? 0), Int(y16.map { Int($0 >> 6) }.max() ?? 0)]
    } catch {
        meta["ok"] = false; meta["err"] = "\(error)"
    }
    meta["done"] = Date().timeIntervalSince1970
    if let u = docURL("a64_export_done.json"), let d = try? JSONSerialization.data(withJSONObject: meta, options: []) {
        try? d.write(to: u, options: .atomic)
    }
}

@UIApplicationMain
class AppDelegate: UIResponder, UIApplicationDelegate {
    var window: UIWindow?
    func application(_ application: UIApplication, didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        let w = UIWindow(frame: UIScreen.main.bounds)
        let vc = UIViewController(); vc.view.backgroundColor = .black
        let lbl = UILabel(frame: UIScreen.main.bounds); lbl.textColor = .white; lbl.textAlignment = .center; lbl.numberOfLines = 0
        lbl.text = "SpatialExport A64.7 laeuft..."
        vc.view.addSubview(lbl); w.rootViewController = vc; w.makeKeyAndVisible(); self.window = w
        UIApplication.shared.isIdleTimerDisabled = true
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 1.0) {
            runExport()
            DispatchQueue.main.async { lbl.text = "SpatialExport fertig" }
        }
        return true
    }
}
