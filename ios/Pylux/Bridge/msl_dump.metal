#include <metal_stdlib>
using namespace metal;
kernel void px_dp_extract(texture2d<float, access::sample> src [[texture(0)]],
                          texture2d<float, access::write> dst [[texture(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float3 c = clamp(src.sample(s, uv).rgb, 0.0, 1.0);
    float3 g = pow(c, float3(1.0 / 2.2));
    dst.write(float4(g, 1.0), gid);
}
kernel void px_dp_warp(texture2d<float, access::sample> src [[texture(0)]],
                       texture2d<float, access::sample> depth [[texture(1)]],
                       texture2d<float, access::write> dst [[texture(2)]],
                       constant float4 &p0 [[buffer(0)]],
                       constant float4 &p1 [[buffer(1)]],
                       constant float4 &p2 [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float d = clamp(depth.sample(s, uv).r, 0.0, 1.0);
    if (p1.w > 0.5) {
        float2 tx = float2(1.0 / 518.0, 1.0 / 392.0) * 2.5;
        float da = depth.sample(s, clamp(uv + float2(-tx.x, -tx.y), float2(0.0), float2(1.0))).r;
        float db = depth.sample(s, clamp(uv + float2(tx.x, -tx.y), float2(0.0), float2(1.0))).r;
        float dc = depth.sample(s, clamp(uv + float2(-tx.x, tx.y), float2(0.0), float2(1.0))).r;
        float dd = depth.sample(s, clamp(uv + float2(tx.x, tx.y), float2(0.0), float2(1.0))).r;
        float lo = min(min(da, db), min(dc, dd));
        float hi = max(max(da, db), max(dc, dd));
        float rng = hi - lo;
        if (rng > 0.04) { d = clamp((d - lo) / rng, 0.0, 1.0); }
    }
    d = pow(d, max(p1.x, 0.05));
    float mask = 1.0;
    if (p1.y > 0.5) {
        float2 q = float2(uv.x, 1.0 - uv.y);
        float mx = 1.0 - smoothstep(0.17, 0.25, q.x);
        float my = 1.0 - smoothstep(0.20, 0.30, q.y);
        mask = 1.0 - mx * my;
    }
    float dd = max(d - p1.z, 0.0);
    float dband = max(p2.w, 0.0);
    if (dband > 0.003) { float bu = clamp((d - p1.z) / dband, 0.0, 1.0); dd = (1.0 - p1.z) * bu * bu * (3.0 - 2.0 * bu); }
    float2 spx = float2(p0.x * p0.z, -p0.y * p0.w) * dd * mask;
    float zf = clamp(1.0 + (p2.x * p2.y + p2.z) * dd, 0.55, 1.9);
    float2 uv2 = float2(0.5) + (uv - float2(0.5) - spx / float2(1920.0, 1080.0)) / zf;
    uv2 = clamp(uv2, float2(0.0), float2(1.0));
    float bleedTol = p1.w;
    if (bleedTol > 0.0005) { float d2 = clamp(depth.sample(s, uv2).r, 0.0, 1.0); if (fabs(d2 - d) > bleedTol) { uv2 = uv; } }
    float4 c = src.sample(s, uv2);
    dst.write(c, gid);
}
kernel void px_dp_cine(texture2d<float, access::sample> src [[texture(0)]],
                       texture2d<float, access::sample> depth [[texture(1)]],
                       texture2d<float, access::write> dst [[texture(2)]],
                       constant float4 &p0 [[buffer(0)]],
                       constant float4 &p1 [[buffer(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float4 c0 = src.sample(s, uv);
    float d0 = clamp(depth.sample(s, uv).r, 0.0, 1.0);
    float focusNear = p0.x; float focusRange = max(p0.y, 0.01); float maxBlur = p0.z; float hazeStr = p0.w;
    float b = 1.0 - smoothstep(focusNear - focusRange, focusNear, d0);
    float3 rgb;
    if (b > 0.003 && maxBlur > 0.05) {
        float radius = b * maxBlur;
        float3 acc = c0.rgb; float wsum = 1.0;
        const int NT = 16;
        for (int i = 0; i < NT; ++i) {
            float fi = (float(i) + 0.5) / float(NT);
            float rr = sqrt(fi) * radius;
            float ang = float(i) * 2.39996323;
            float2 off = float2(cos(ang), sin(ang)) * rr / float2(1920.0, 1080.0);
            float2 uv2 = clamp(uv + off, float2(0.0), float2(1.0));
            float dn = clamp(depth.sample(s, uv2).r, 0.0, 1.0);
            float wn = clamp(1.0 - max(d0 - dn, 0.0) * 8.0, 0.05, 1.0);
            float3 cn = src.sample(s, uv2).rgb;
            acc += cn * wn; wsum += wn;
        }
        rgb = acc / wsum;
    } else { rgb = c0.rgb; }
    if (hazeStr > 0.0005) {
        float hz = hazeStr * (1.0 - smoothstep(0.08, 0.45, d0));
        float Y = dot(rgb, float3(0.2627, 0.6780, 0.0593));
        rgb = mix(rgb, float3(Y) * p1.xyz, hz);
    }
    dst.write(float4(max(rgb, float3(0.0)), 1.0), gid);
}
kernel void px_dp_shade(texture2d<float, access::sample> src [[texture(0)]],
                        texture2d<float, access::sample> depth [[texture(1)]],
                        texture2d<float, access::write> dst [[texture(2)]],
                        constant float4 &p0 [[buffer(0)]],
                        constant float4 &p1 [[buffer(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float4 c = src.sample(s, uv);
    float d = clamp(depth.sample(s, uv).r, 0.0, 1.0);
    float2 e = float2(1.6 / 518.0, 1.6 / 392.0);
    float dx = depth.sample(s, clamp(uv + float2(e.x, 0.0), float2(0.0), float2(1.0))).r - depth.sample(s, clamp(uv - float2(e.x, 0.0), float2(0.0), float2(1.0))).r;
    float dy = depth.sample(s, clamp(uv + float2(0.0, e.y), float2(0.0), float2(1.0))).r - depth.sample(s, clamp(uv - float2(0.0, e.y), float2(0.0), float2(1.0))).r;
    float3 n = normalize(float3(-dx * p0.w, -dy * p0.w, 1.0));
    float3 Ld = normalize(float3(p1.x, p1.y, p1.z));
    float rel = clamp((dot(n, Ld) - Ld.z) / max(Ld.z, 1e-3), -1.0, 1.0);
    float amt = clamp(p0.x, 0.0, 0.2);
    float m = clamp(1.0 + amt * rel, 1.0 - amt, 1.0 + amt);
    float3 rgb = c.rgb * m;
    float bg = 1.0 - smoothstep(0.12, 0.55, d);
    if (p0.y > 0.0001) { float Y = dot(rgb, float3(0.2627, 0.6780, 0.0593)); rgb = mix(rgb, float3(Y), clamp(p0.y, 0.0, 0.3) * bg); }
    if (p0.z > 0.0001) { float k = clamp(p0.z, 0.0, 3.0); rgb *= mix(float3(1.0), float3(1.0 - 0.02 * k, 1.0 - 0.005 * k, 1.0 + 0.02 * k), bg); }
    dst.write(float4(max(rgb, float3(0.0)), 1.0), gid);
}
kernel void px_dp_stereo(texture2d<float, access::sample> src [[texture(0)]],
                         texture2d<float, access::sample> depth [[texture(1)]],
                         texture2d<float, access::write> dst [[texture(2)]],
                         constant float4 &p0 [[buffer(0)]],
                         constant float4 &p1 [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float d = clamp(depth.sample(s, uv).r, 0.0, 1.0);
    float mask = 1.0;
    if (p1.x > 0.5) {
        float2 q = float2(uv.x, 1.0 - uv.y);
        float mx = 1.0 - smoothstep(0.17, 0.25, q.x);
        float my = 1.0 - smoothstep(0.20, 0.30, q.y);
        mask = 1.0 - mx * my;
    }
    float dd = max(d - p0.y, 0.0) * mask;
    float disp = p0.x * dd / float(w);
    float4 Lc = src.sample(s, clamp(uv - float2(disp, 0.0), float2(0.0), float2(1.0)));
    float4 Rc = src.sample(s, clamp(uv + float2(disp, 0.0), float2(0.0), float2(1.0)));
    dst.write(float4(Lc.r, Rc.g, Rc.b, 1.0), gid);
}
kernel void px_dp_edgefx(texture2d<float, access::sample> src [[texture(0)]],
                         texture2d<float, access::sample> depth [[texture(1)]],
                         texture2d<float, access::write> dst [[texture(2)]],
                         constant float4 &p0 [[buffer(0)]],
                         constant float4 &p1 [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float4 c = src.sample(s, uv);
    float d = clamp(depth.sample(s, uv).r, 0.0, 1.0);
    float2 rp = float2(p0.w / float(w), p0.w / float(h));
    float halo = 0.0;
    float2 dirs[8] = { float2(1.0, 0.0), float2(-1.0, 0.0), float2(0.0, 1.0), float2(0.0, -1.0), float2(0.7071, 0.7071), float2(-0.7071, 0.7071), float2(0.7071, -0.7071), float2(-0.7071, -0.7071) };
    for (int i = 0; i < 8; ++i) {
        float dn = clamp(depth.sample(s, clamp(uv + dirs[i] * rp, float2(0.0), float2(1.0))).r, 0.0, 1.0);
        halo = max(halo, dn - d);
    }
    float thr = max(p0.z, 0.02);
    float shadow = smoothstep(thr, thr * 2.2, halo) * p0.x;
    float rim = 0.0;
    float2 Ld = float2(p1.x, p1.y); float ll = length(Ld);
    if (ll > 0.001) {
        float dnL = clamp(depth.sample(s, clamp(uv + (Ld / ll) * rp, float2(0.0), float2(1.0))).r, 0.0, 1.0);
        rim = smoothstep(thr, thr * 2.0, d - dnL) * p0.y;
    }
    if (p1.z > 0.5) {
        float2 q = float2(uv.x, 1.0 - uv.y);
        float mx = 1.0 - smoothstep(0.17, 0.25, q.x);
        float my = 1.0 - smoothstep(0.20, 0.30, q.y);
        float mm = mx * my; shadow *= (1.0 - mm); rim *= (1.0 - mm);
    }
    float3 rgb = c.rgb;
    rgb *= (1.0 - shadow);
    rgb *= (1.0 + rim);
    dst.write(float4(max(rgb, float3(0.0)), 1.0), gid);
}
inline float pxGuideD(texture2d<float, access::sample> dLow, texture2d<float, access::sample> coeff, texture2d<float, access::sample> guide, float2 uv, float pw, float gOn) {
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float d = dLow.sample(s, uv).r;
    if (!isfinite(d)) return -1.0;
    d = clamp(d, 0.0, 1.0);
    if (gOn > 0.5) {
        float2 ab = coeff.sample(s, uv).rg;
        float3 c = guide.sample(s, uv).rgb;
        float Yl = dot(c, float3(0.2126, 0.7152, 0.0722));
        float Yn = clamp(Yl / max(pw, 0.01), 0.0, 16.0);
        if (!isfinite(Yn)) Yn = 0.0;
        float Y8 = log2(1.0 + Yn) / log2(17.0);
        float q = ab.x * Y8 + ab.y;
        if (isfinite(q)) d = clamp(q, 0.0, 1.0);
    }
    return d;
}
kernel void px_dp_mpx_analyze(texture2d<float, access::sample> depthTex [[texture(0)]],
                              texture2d<float, access::sample> flowTex [[texture(1)]],
                              texture2d<float, access::sample> confTex [[texture(2)]],
                              texture2d<float, access::read> cutTex [[texture(3)]],
                              texture2d<float, access::read> blackTex [[texture(4)]],
                              texture2d<float, access::sample> rawTex [[texture(5)]],
                              device float *outP [[buffer(0)]],
                              constant float4 &p [[buffer(1)]],
                              constant float4 *hudRects [[buffer(2)]],
                              constant float4 &hudMask [[buffer(3)]],
                              constant float4 &p2 [[buffer(4)]],
                              constant float4 &p3 [[buffer(5)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1u || gid.y >= 1u) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float minPan = p.y; float maxPan = p.z; float maxExtra = p.w;
    float gain = p2.x; float minRel = p2.y; float gmvX = p2.z; float gmvY = p2.w;
    float minRawCf = p3.x;
    float cut = cutTex.read(uint2(0u, 0u)).r; float blk = blackTex.read(uint2(0u, 0u)).r;
    int hm = int(hudMask.x + 0.5);
    float histD[16]; for (int i = 0; i < 16; ++i) histD[i] = 0.0;
    float histFx[64]; for (int i = 0; i < 64; ++i) histFx[i] = 0.0;
    float histFy[64]; for (int i = 0; i < 64; ++i) histFy[i] = 0.0;
    float sumD = 0.0; float sumConf = 0.0; float cntAll = 0.0; float cntRaw = 0.0;
    bool blocked = (cut > 0.5) || (blk > 0.5);
    if (!blocked) {
        for (int y = 0; y < 25; ++y) { for (int x = 0; x < 33; ++x) {
            float2 uv = float2((float(x) + 0.5) / 33.0, (float(y) + 0.5) / 25.0);
            bool hud = false;
            for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) { hud = true; break; } } }
            if (hud) continue;
            float d = depthTex.sample(s, uv).r; if (!isfinite(d)) continue; d = clamp(d, 0.0, 1.0);
            float cf = clamp(confTex.sample(s, uv).r, 0.0, 1.0);
            float rawCf = clamp(rawTex.sample(s, uv).g, 0.0, 1.0);
            float2 f = flowTex.sample(s, uv).rg;
            int binD = clamp(int(d * 16.0), 0, 15); histD[binD] += 1.0;
            sumD += d; sumConf += cf; cntAll += 1.0;
            if (isfinite(rawCf) && rawCf >= minRawCf) {
                cntRaw += 1.0;
                int bx = clamp(int((f.x + 8.0) * 4.0), 0, 63); histFx[bx] += 1.0;
                int by = clamp(int((f.y + 8.0) * 4.0), 0, 63); histFy[by] += 1.0;
            }
        } }
    }
    float q33 = 0.0; float q67 = 0.0;
    if (cntAll > 0.0) {
        float t33 = cntAll * 0.33; float t67 = cntAll * 0.67; float acc = 0.0; bool g33 = false; bool g67 = false;
        for (int i = 0; i < 16; ++i) { acc += histD[i]; float center = (float(i) + 0.5) / 16.0; if (!g33 && acc >= t33) { q33 = center; g33 = true; } if (!g67 && acc >= t67) { q67 = center; g67 = true; } }
    }
    float smX = 0.0; float smY = 0.0;
    if (cntRaw > 0.0) {
        float t50 = cntRaw * 0.5; float acc = 0.0; bool gx = false; bool gy = false;
        for (int i = 0; i < 64; ++i) {
            if (!gx) { acc += histFx[i]; if (acc >= t50) { smX = (float(i) + 0.5) / 4.0 - 8.0; gx = true; } }
            float accY = 0.0;
        }
        acc = 0.0;
        for (int i = 0; i < 64; ++i) { acc += histFy[i]; if (acc >= t50) { smY = (float(i) + 0.5) / 4.0 - 8.0; gy = true; break; } }
    }
    float meanDepth = cntAll > 0.0 ? sumD / cntAll : 0.0;
    float meanConf = cntAll > 0.0 ? sumConf / cntAll : 0.0;
    float qGap = q67 - q33;
    float sumN = 0.0; float sumF = 0.0; int nN = 0; int nF = 0; int nNPre = 0; int nFPre = 0;
    if (!blocked && cntAll > 0.0) {
        for (int y = 0; y < 25; ++y) { for (int x = 0; x < 33; ++x) {
            float2 uv = float2((float(x) + 0.5) / 33.0, (float(y) + 0.5) / 25.0);
            bool hud = false;
            for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) { hud = true; break; } } }
            if (hud) continue;
            float d = depthTex.sample(s, uv).r; if (!isfinite(d)) continue; d = clamp(d, 0.0, 1.0);
            float rawCf = clamp(rawTex.sample(s, uv).g, 0.0, 1.0);
            float2 f = flowTex.sample(s, uv).rg;
            if (d <= q33) { nFPre += 1; if (isfinite(rawCf) && rawCf >= minRawCf) { sumF += f.x; nF += 1; } }
            if (d >= q67) { nNPre += 1; if (isfinite(rawCf) && rawCf >= minRawCf) { sumN += f.x; nN += 1; } }
        } }
    }
    float toSrc = 1920.0 / 259.0;
    float smSrcX = smX * toSrc; float smSrcY = smY * toSrc;
    float gmvValid = ((fabs(gmvX) + fabs(gmvY)) > 1e-4) ? 1.0 : 0.0;
    float vecErr = sqrt((gmvX - smSrcX) * (gmvX - smSrcX) + (gmvY - smSrcY) * (gmvY - smSrcY));
    bool useGmv = (gmvValid > 0.5) && (cntRaw >= 12.0) && (cntRaw >= 0.25 * cntAll) && (vecErr <= 0.75);
    float camX = useGmv ? gmvX : smSrcX; float camY = useGmv ? gmvY : smSrcY;
    float panPx = sqrt(camX * camX + camY * camY);
    float tPan = clamp((panPx - minPan) / max(maxPan - minPan, 1e-3), 0.0, 1.0);
    float panAct = tPan * tPan * (3.0 - 2.0 * tPan);
    float valid = 0.0; float shiftPx = 0.0; float relPx = 0.0; float reason = 0.0; float relAct = 0.0;
    if (blocked) { reason = (cut > 0.5) ? 6.0 : 7.0; }
    else if (cntAll < 1.0) { reason = 8.0; }
    else if (qGap < 0.05) { reason = 3.0; }
    else if (cntRaw < 1.0) { reason = 4.0; }
    else if (nN < 8) { reason = 1.0; }
    else if (nF < 8) { reason = 2.0; }
    else if (panPx > 8.0) { reason = 9.0; }
    else if (panAct <= 0.0) { reason = 5.0; }
    else {
        float fN = sumN / float(nN); float fF = sumF / float(nF);
        float fRel = fN - fF; relPx = fRel * toSrc;
        float tRel = clamp((fabs(relPx) - minRel) / max(1.0 - minRel, 1e-3), 0.0, 1.0);
        relAct = tRel * tRel * (3.0 - 2.0 * tRel);
        if (fabs(relPx) < minRel) { reason = 5.0; }
        else {
            float dir = (fRel < 0.0) ? 1.0 : -1.0;
            shiftPx = clamp(dir * gain * fabs(relPx) * panAct * relAct, -maxExtra, maxExtra);
            valid = 1.0; reason = 0.0;
        }
    }
    outP[0] = valid; outP[1] = shiftPx; outP[2] = panPx; outP[3] = relPx;
    outP[4] = float(nN); outP[5] = float(nF); outP[6] = meanDepth; outP[7] = q33; outP[8] = q67; outP[9] = qGap;
    outP[10] = meanConf; outP[11] = smX; outP[12] = gmvX; outP[13] = gmvY; outP[14] = panAct; outP[15] = float(nNPre);
    outP[16] = float(nFPre); outP[17] = float(nN); outP[18] = float(nF); outP[19] = reason;
    outP[20] = gmvValid; outP[21] = relAct; outP[22] = smY; outP[23] = cntRaw;
}
kernel void px_depth_jbu(texture2d<float, access::sample> depthLow [[texture(0)]],
                         texture2d<float, access::sample> srcOrig [[texture(1)]],
                         texture2d<float, access::write> outD [[texture(2)]],
                         constant float4 &p [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    constexpr sampler sn(coord::normalized, filter::nearest, address::clamp_to_edge);
    float sigY = max(p.x, 1e-4); float sigD = max(p.y, 1e-4); float eps = max(p.z, 1e-6); float cl = max(p.w, 0.0);
    float kY = 0.5 / (sigY * sigY); float kD = 0.5 / (sigD * sigD);
    float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
    float2 dp = uv * float2(518.0, 392.0) - 0.5;
    int x0 = int(floor(dp.x)); int y0 = int(floor(dp.y));
    float fx = dp.x - float(x0); float fy = dp.y - float(y0);
    float3 w3 = float3(0.2126, 0.7152, 0.0722);
    float Yp = dot(srcOrig.sample(s, uv).rgb, w3);
    Yp = log2(1.0 + clamp(Yp, 0.0, 16.0)) / log2(17.0);
    float d4[4]; float y4[4]; float b4[4];
    float dB = 0.0; float dMin = 1.0; float dMax = 0.0;
    for (int j = 0; j < 2; ++j) { for (int i = 0; i < 2; ++i) {
        int k = j * 2 + i;
        int xi = clamp(x0 + i, 0, 517); int yi = clamp(y0 + j, 0, 391);
        float bi = (i == 0 ? (1.0 - fx) : fx) * (j == 0 ? (1.0 - fy) : fy);
        float2 duv = (float2(xi, yi) + 0.5) / float2(518.0, 392.0);
        float di = clamp(depthLow.sample(sn, duv).r, 0.0, 1.0);
        float Yi = dot(srcOrig.sample(sn, duv).rgb, w3);
        Yi = log2(1.0 + clamp(Yi, 0.0, 16.0)) / log2(17.0);
        d4[k] = di; y4[k] = Yi; b4[k] = bi;
        dB += bi * di; if (di < dMin) dMin = di; if (di > dMax) dMax = di;
    } }
    float sumW = 0.0; float sumD = 0.0;
    for (int k = 0; k < 4; ++k) {
        float bi = b4[k]; if (bi < 1e-5) continue;
        float dy = y4[k] - Yp; float dd = d4[k] - dB;
        float wgt = bi * exp(-(dy * dy) * kY - (dd * dd) * kD);
        sumW += wgt; sumD += wgt * d4[k];
    }
    float dJ = (sumW > eps) ? (sumD / sumW) : dB;
    dJ = clamp(dJ, clamp(dMin - cl, 0.0, 1.0), clamp(dMax + cl, 0.0, 1.0));
    outD.write(float4(clamp(dJ, 0.0, 1.0), 0.0, 0.0, 1.0), gid);
}
kernel void px_bghist_clear(device atomic_uint *bctr [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid < 16u) atomic_store_explicit(&bctr[tid], 0u, memory_order_relaxed);
}
kernel void px_bgh_motion_stats(texture2d<float, access::read> flow [[texture(0)]],
                                texture2d<float, access::read> conf [[texture(1)]],
                                texture2d<float, access::read> sad [[texture(2)]],
                                texture2d<float, access::read> cut [[texture(3)]],
                                texture2d<float, access::read> dbg [[texture(4)]],
                                device float *out [[buffer(0)]],
                                uint tid [[thread_position_in_grid]]) {
    if (tid >= 1u) return;
    float sumSad = 0.0; float sumConf = 0.0; float sumFx = 0.0; float sumFy = 0.0; float sumMag = 0.0;
    int validBlocks = 0; int validConf = 0; int n = 33 * 25;
    float sum[8]; float cntLt[8]; float cntGt[8]; int hist[160];
    for (int m = 0; m < 8; ++m) { sum[m] = 0.0; cntLt[m] = 0.0; cntGt[m] = 0.0; for (int b = 0; b < 20; ++b) hist[m * 20 + b] = 0; }
    int afterSAD = 0; int afterCF = 0; int afterCT = 0; int afterCJ = 0; int finalConf = 0;
    for (int y = 0; y < 25; ++y) { for (int x = 0; x < 33; ++x) {
        float2 f = flow.read(uint2(x, y)).rg;
        float c = conf.read(uint2(x, y)).r;
        float2 sv = sad.read(uint2(x, y)).rg;
        float4 dg = dbg.read(uint2(x, y));
        float s1 = sv.r; float cfRaw = sv.g; float s2 = dg.r; float uniqF = dg.g; float CT = dg.b; float CJ = dg.a;
        float sadExp = exp(-s1 / 0.06);
        sumSad += s1; sumConf += c;
        sumFx += f.x; sumFy += f.y; sumMag += length(f);
        if (c > 0.5 && s1 < 1.0) validBlocks += 1;
        if (c > 0.5) validConf += 1;
        float vals[8]; vals[0]=s1; vals[1]=s2; vals[2]=uniqF; vals[3]=sadExp; vals[4]=cfRaw; vals[5]=CT; vals[6]=CJ; vals[7]=c;
        for (int m = 0; m < 8; ++m) {
            float v = vals[m]; if (!isfinite(v)) v = 0.0;
            sum[m] += v; if (v < 0.05) cntLt[m] += 1.0; if (v > 0.5) cntGt[m] += 1.0;
            int bi = clamp(int(clamp(v, 0.0, 0.9999) * 20.0), 0, 19); hist[m * 20 + bi] += 1;
        }
        if (sadExp >= 0.5) afterSAD += 1;
        if (cfRaw >= 0.5) afterCF += 1;
        if (cfRaw >= 0.5 && CT >= 0.5) afterCT += 1;
        if (cfRaw >= 0.5 && CT >= 0.5 && CJ >= 0.5) afterCJ += 1;
        if (c >= 0.5) finalConf += 1;
    } }
    float inv = 1.0 / float(n);
    out[0] = cut.read(uint2(0, 0)).r;
    out[1] = float(validBlocks) * inv;
    out[2] = float(validConf) * inv;
    out[3] = sumSad * inv;
    out[4] = sumConf * inv;
    out[5] = sumFx * inv;
    out[6] = sumFy * inv;
    out[7] = sumMag * inv;
    out[8] = float(validBlocks);
    out[9] = float(validConf);
    out[10] = float(n);
    for (int m = 0; m < 8; ++m) {
        int base = 11 + m * 5;
        out[base + 0] = sum[m] * inv;
        int t50 = int(0.5 * float(n)); int t90 = int(0.9 * float(n)); int cum = 0; float p50 = 0.0; float p90 = 1.0; bool f50 = false; bool f90 = false;
        for (int b = 0; b < 20; ++b) {
            cum += hist[m * 20 + b];
            if (!f50 && cum >= t50) { p50 = (float(b) + 0.5) / 20.0; f50 = true; }
            if (!f90 && cum >= t90) { p90 = (float(b) + 0.5) / 20.0; f90 = true; break; }
        }
        out[base + 1] = p50; out[base + 2] = p90;
        out[base + 3] = cntLt[m] * inv; out[base + 4] = cntGt[m] * inv;
    }
    out[51] = float(n); out[52] = float(afterSAD); out[53] = float(afterCF); out[54] = float(afterCT); out[55] = float(afterCJ); out[56] = float(finalConf);
}
kernel void px_bghist_update(texture2d<float, access::sample> src [[texture(0)]],
                             texture2d<float, access::read> depthRef [[texture(1)]],
                             texture2d<float, access::sample> histPrevC [[texture(2)]],
                             texture2d<float, access::read> histPrevD [[texture(3)]],
                             texture2d<float, access::read> histPrevV [[texture(4)]],
                             texture2d<float, access::sample> flowTex [[texture(5)]],
                             texture2d<float, access::sample> confTex [[texture(6)]],
                             texture2d<float, access::sample> cutTex [[texture(7)]],
                             texture2d<float, access::write> histCurC [[texture(8)]],
                             texture2d<float, access::write> histCurD [[texture(9)]],
                             texture2d<float, access::write> histCurV [[texture(10)]],
                             device float *stats [[buffer(0)]],
                             device atomic_uint *bctr [[buffer(1)]],
                             constant float4 &p0 [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tgBg; threadgroup atomic_uint tgCarry; threadgroup atomic_uint tgFCut; threadgroup atomic_uint tgFBnd; threadgroup atomic_uint tgFConf; threadgroup atomic_uint tgFPrev; threadgroup atomic_uint tgFDep;
    if (tid == 0u) {
        atomic_store_explicit(&tgBg, 0u, memory_order_relaxed); atomic_store_explicit(&tgCarry, 0u, memory_order_relaxed);
        atomic_store_explicit(&tgFCut, 0u, memory_order_relaxed); atomic_store_explicit(&tgFBnd, 0u, memory_order_relaxed);
        atomic_store_explicit(&tgFConf, 0u, memory_order_relaxed); atomic_store_explicit(&tgFPrev, 0u, memory_order_relaxed);
        atomic_store_explicit(&tgFDep, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid.x < 960u && gid.y < 540u) {
        constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
        float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
        float q67 = stats[1];
        float layerValid = stats[4];
        float soft = 0.08;
        // 6719: optionaler FG-Schwellwert aus normiertem dn (p0.w = dLo, 0 = alter q67-Modus fuer Layered-Pfad)
        if (p0.w > 0.05) {
            float qLo = (stats[10] > 0.0 || stats[11] > 0.0) ? stats[10] : stats[8];
            float qHi = (stats[10] > 0.0 || stats[11] > 0.0) ? stats[11] : stats[9];
            float sp = max(qHi - qLo, 0.05);
            q67 = qLo + p0.w * sp;
            soft = max(sp * 0.12, 0.01);
        }
        float t0 = q67 - 0.5 * soft; float t1 = q67 + 0.5 * soft;
        float d = clamp(depthRef.read(gid).r, 0.0, 1.0);
        bool okLayer = isfinite(q67) && q67 > 0.02 && q67 < 0.98 && (p0.w > 0.05 || layerValid > 0.5);
        bool isFG = okLayer ? (smoothstep(t0, t1, d) >= 0.5) : false;
        bool cut = p0.z > 0.5;
        if (!cut) { float c = cutTex.sample(s, float2(0.5, 0.5)).r; if (c > 0.5) cut = true; }
        if (!okLayer) cut = true;
        if (!isFG) {
            float4 c = src.sample(s, uv);
            histCurC.write(c, gid);
            histCurD.write(float4(d, 0.0, 0.0, 1.0), gid);
            histCurV.write(float4(1.0, 0.0, 0.0, 1.0), gid);
            atomic_fetch_add_explicit(&tgBg, 1u, memory_order_relaxed);
        } else {
            int fail = 0; bool carried = false;
            float2 puv = float2(0.0); float pd = 1.0;
            if (cut) fail = 1;
            else {
                // 6719: Zwei-Layer: Platte unter FG zuerst an GLEICHER Position weiterhalten (Kamera fast statisch, BG hinter FG)
                if (p0.w > 0.05) {
                    uint2 pg0 = uint2(clamp(int(uv.x * 960.0), 0, 959), clamp(int(uv.y * 540.0), 0, 539));
                    float pv0 = histPrevV.read(pg0).r;
                    float pd0 = histPrevD.read(pg0).r;
                    if (pv0 >= 0.5 && isfinite(pd0) && pd0 < d - p0.y) {
                        carried = true;
                        float4 pc0 = histPrevC.sample(s, uv);
                        histCurC.write(pc0, gid);
                        histCurD.write(float4(pd0, 0.0, 0.0, 1.0), gid);
                        histCurV.write(float4(1.0, 0.0, 0.0, 1.0), gid);
                        atomic_fetch_add_explicit(&tgCarry, 1u, memory_order_relaxed);
                    }
                }
                if (!carried) {
                float2 fl = flowTex.sample(s, uv).rg;
                float cf = clamp(confTex.sample(s, uv).r, 0.0, 1.0);
                puv = uv + fl / float2(259.0, 196.0);
                if (!(puv.x >= 0.0 && puv.x <= 1.0 && puv.y >= 0.0 && puv.y <= 1.0)) fail = 2;
                else if (cf < p0.x) fail = 3;
                else {
                    uint2 pg = uint2(clamp(int(puv.x * 960.0), 0, 959), clamp(int(puv.y * 540.0), 0, 539));
                    float pv = histPrevV.read(pg).r;
                    pd = histPrevD.read(pg).r;
                    if (pv < 0.5) fail = 4;
                    else if (!(isfinite(pd) && pd < d - p0.y)) fail = 5;
                    else {
                        carried = true;
                        float4 pc = histPrevC.sample(s, puv);
                        histCurC.write(pc, gid);
                        histCurD.write(float4(pd, 0.0, 0.0, 1.0), gid);
                        histCurV.write(float4(1.0, 0.0, 0.0, 1.0), gid);
                        atomic_fetch_add_explicit(&tgCarry, 1u, memory_order_relaxed);
                    }
                }
                }
            }
            if (!carried) {
                histCurC.write(float4(0.0, 0.0, 0.0, 1.0), gid);
                histCurD.write(float4(1.0, 0.0, 0.0, 1.0), gid);
                histCurV.write(float4(0.0, 0.0, 0.0, 1.0), gid);
                if (fail == 1) atomic_fetch_add_explicit(&tgFCut, 1u, memory_order_relaxed);
                else if (fail == 2) atomic_fetch_add_explicit(&tgFBnd, 1u, memory_order_relaxed);
                else if (fail == 3) atomic_fetch_add_explicit(&tgFConf, 1u, memory_order_relaxed);
                else if (fail == 4) atomic_fetch_add_explicit(&tgFPrev, 1u, memory_order_relaxed);
                else atomic_fetch_add_explicit(&tgFDep, 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint v;
        v = atomic_load_explicit(&tgBg, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&bctr[0], v, memory_order_relaxed);
        v = atomic_load_explicit(&tgCarry, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&bctr[1], v, memory_order_relaxed);
        v = atomic_load_explicit(&tgFCut, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&bctr[2], v, memory_order_relaxed);
        v = atomic_load_explicit(&tgFBnd, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&bctr[3], v, memory_order_relaxed);
        v = atomic_load_explicit(&tgFConf, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&bctr[4], v, memory_order_relaxed);
        v = atomic_load_explicit(&tgFPrev, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&bctr[5], v, memory_order_relaxed);
        v = atomic_load_explicit(&tgFDep, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&bctr[6], v, memory_order_relaxed);
    }
}
kernel void px_ff3d_stats(device atomic_uint *histIn [[buffer(0)]],
                           device float *st [[buffer(1)]],
                           uint tid [[thread_position_in_grid]]) {
    if (tid >= 1u) return;
    float h[64]; float N = 0.0;
    for (int i = 0; i < 64; ++i) { h[i] = float(atomic_load_explicit(&histIn[i], memory_order_relaxed)); N += h[i]; }
    float q05 = 0.0; float q95 = 1.0;
    if (N >= 1.0) {
        for (int ti = 0; ti < 2; ++ti) {
            float tq = (ti == 0) ? 0.05 : 0.95;
            float target = tq * (N - 1.0);
            float cum = 0.0; float res = 1.0;
            for (int b = 0; b < 64; ++b) {
                float hb = h[b]; if (hb <= 0.0) continue;
                if (cum + hb > target) { float al = (target - cum) / hb; res = (float(b) + clamp(al, 0.0, 1.0)) / 64.0; break; }
                cum += hb;
            }
            if (ti == 0) q05 = res; else q95 = res;
        }
    }
    st[8] = q05; st[9] = q95;
    float sq05 = st[10]; float sq95 = st[11]; float jump = 0.0;
    if (!(sq05 > 0.0) && !(sq95 > 0.0)) { sq05 = q05; sq95 = q95; }
    else { if (fabs(q05 - sq05) > 0.25 || fabs(q95 - sq95) > 0.25) jump = 1.0; sq05 = sq05 * 0.78 + q05 * 0.22; sq95 = sq95 * 0.78 + q95 * 0.22; }
    st[10] = sq05; st[11] = sq95; st[12] = 0.0; st[13] = jump;
}
kernel void px_ff3d_surface(texture2d<float, access::read> depthRef [[texture(0)]],
                            texture2d<float, access::sample> src [[texture(1)]],
                            texture2d<float, access::write> normalOut [[texture(2)]],
                            device float *stats [[buffer(0)]],
                            constant float4 &p0 [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    float depthSpan = p0.x; float sigD = max(p0.y, 1e-4); float sigL = max(p0.z, 1e-4); float edgeThr = max(p0.w, 1e-4);
    float q05 = stats[8]; float q95 = stats[9]; float invSpan = 1.0 / max(q95 - q05, 1e-4);
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    int2 g = int2(gid);
    float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
    float d = depthRef.read(gid).r;
    if (!isfinite(d)) { normalOut.write(float4(0.0, 0.0, 1.0, 0.0), gid); return; }
    d = clamp(d, 0.0, 1.0);
    int2 gL = clamp(g + int2(-1, 0), int2(0), int2(959, 539)); int2 gR = clamp(g + int2(1, 0), int2(0), int2(959, 539));
    int2 gU = clamp(g + int2(0, -1), int2(0), int2(959, 539)); int2 gD = clamp(g + int2(0, 1), int2(0), int2(959, 539));
    float dl = clamp(depthRef.read(uint2(gL)).r, 0.0, 1.0); float dr = clamp(depthRef.read(uint2(gR)).r, 0.0, 1.0);
    float du = clamp(depthRef.read(uint2(gU)).r, 0.0, 1.0); float dd = clamp(depthRef.read(uint2(gD)).r, 0.0, 1.0);
    bool validL = fabs(dl - d) <= edgeThr; bool validR = fabs(dr - d) <= edgeThr;
    bool validU = fabs(du - d) <= edgeThr; bool validD = fabs(dd - d) <= edgeThr;
    float a = 16.0 / 9.0;
    float3 w3 = float3(0.2126, 0.7152, 0.0722);
    float Yc = dot(src.sample(s, uv).rgb, w3); Yc = log2(1.0 + clamp(Yc, 0.0, 16.0)) / log2(17.0);
    float2 uvL = (float2(gL) + 0.5) / float2(960.0, 540.0); float2 uvR = (float2(gR) + 0.5) / float2(960.0, 540.0);
    float2 uvU = (float2(gU) + 0.5) / float2(960.0, 540.0); float2 uvD = (float2(gD) + 0.5) / float2(960.0, 540.0);
    float Yl = dot(src.sample(s, uvL).rgb, w3); Yl = log2(1.0 + clamp(Yl, 0.0, 16.0)) / log2(17.0);
    float Yr = dot(src.sample(s, uvR).rgb, w3); Yr = log2(1.0 + clamp(Yr, 0.0, 16.0)) / log2(17.0);
    float Yu = dot(src.sample(s, uvU).rgb, w3); Yu = log2(1.0 + clamp(Yu, 0.0, 16.0)) / log2(17.0);
    float Yd = dot(src.sample(s, uvD).rgb, w3); Yd = log2(1.0 + clamp(Yd, 0.0, 16.0)) / log2(17.0);
    float wL = exp(-((dl - d) * (dl - d)) / (2.0 * sigD * sigD) - ((Yl - Yc) * (Yl - Yc)) / (2.0 * sigL * sigL));
    float wR = exp(-((dr - d) * (dr - d)) / (2.0 * sigD * sigD) - ((Yr - Yc) * (Yr - Yc)) / (2.0 * sigL * sigL));
    float wU = exp(-((du - d) * (du - d)) / (2.0 * sigD * sigD) - ((Yu - Yc) * (Yu - Yc)) / (2.0 * sigL * sigL));
    float wD = exp(-((dd - d) * (dd - d)) / (2.0 * sigD * sigD) - ((Yd - Yc) * (Yd - Yc)) / (2.0 * sigL * sigL));
    if (!validL) wL = 0.0; if (!validR) wR = 0.0; if (!validU) wU = 0.0; if (!validD) wD = 0.0;
    float dNc = clamp((d - q05) * invSpan, 0.0, 1.0);
    float3 Pc = float3(2.0 * a * (uv.x - 0.5), 1.0 - 2.0 * uv.y, depthSpan * (dNc - 0.5));
    float dNl = clamp((dl - q05) * invSpan, 0.0, 1.0); float dNr = clamp((dr - q05) * invSpan, 0.0, 1.0);
    float dNu = clamp((du - q05) * invSpan, 0.0, 1.0); float dNd = clamp((dd - q05) * invSpan, 0.0, 1.0);
    float3 PL = float3(2.0 * a * (uvL.x - 0.5), 1.0 - 2.0 * uvL.y, depthSpan * (dNl - 0.5));
    float3 PR = float3(2.0 * a * (uvR.x - 0.5), 1.0 - 2.0 * uvR.y, depthSpan * (dNr - 0.5));
    float3 PU = float3(2.0 * a * (uvU.x - 0.5), 1.0 - 2.0 * uvU.y, depthSpan * (dNu - 0.5));
    float3 PD = float3(2.0 * a * (uvD.x - 0.5), 1.0 - 2.0 * uvD.y, depthSpan * (dNd - 0.5));
    float3 Tx; float relX = 0.0;
    if (validL && validR) { Tx = (PR - PL) * 0.5; relX = clamp((wL + wR) * 0.5, 0.0, 1.0); }
    else if (validR) { Tx = PR - Pc; relX = clamp(wR, 0.0, 1.0); }
    else if (validL) { Tx = Pc - PL; relX = clamp(wL, 0.0, 1.0); }
    else { Tx = float3(1.0, 0.0, 0.0); relX = 0.0; }
    float3 Ty; float relY = 0.0;
    if (validU && validD) { Ty = (PU - PD) * 0.5; relY = clamp((wU + wD) * 0.5, 0.0, 1.0); }
    else if (validU) { Ty = PU - Pc; relY = clamp(wU, 0.0, 1.0); }
    else if (validD) { Ty = Pc - PD; relY = clamp(wD, 0.0, 1.0); }
    else { Ty = float3(0.0, 1.0, 0.0); relY = 0.0; }
    float3 N = cross(Tx, Ty);
    float nl = length(N);
    float conf = clamp(min(relX, relY), 0.0, 1.0);
    if (nl > 1e-8) { N = N / nl; if (N.z < 0.0) N = -N; } else { N = float3(0.0, 0.0, 1.0); conf = 0.0; }
    normalOut.write(float4(N.x, N.y, N.z, conf), gid);
}
kernel void px_ff3d_comp(texture2d<float, access::sample> src [[texture(0)]],
                         texture2d<float, access::sample> black [[texture(1)]],
                         texture2d<float, access::write> dst [[texture(2)]],
                         constant float4 *hudRects [[buffer(0)]],
                         constant float4 &hudMask [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float4 c0 = src.read(gid);
    int hm = int(hudMask.x + 0.5);
    for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) { dst.write(c0, gid); return; } } }
    if (black.sample(s, float2(0.5, 0.5)).r > 0.5) { dst.write(c0, gid); return; }
    dst.write(c0, gid);
}
kernel void px_flicker_acc(texture2d<float, access::sample> tex [[texture(0)]],
                           device float *prev [[buffer(0)]],
                           device float *cur [[buffer(1)]],
                           device atomic_uint *out [[buffer(2)]],
                           constant float4 &p0 [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint gw = uint(max(p0.x, 2.0)); uint gh = uint(max(p0.y, 2.0));
    if (gid.x >= gw || gid.y >= gh) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(gw), float(gh));
    float3 c = tex.sample(s, uv).rgb;
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    uint idx = gid.y * gw + gid.x;
    float p = prev[idx];
    cur[idx] = l;
    if (p0.w > 0.5) {
        float d = fabs(l - p);
        uint di = (uint)min(round(d * 4000.0), 60000.0);
        atomic_fetch_add_explicit(&out[0], di, memory_order_relaxed);
        atomic_fetch_max_explicit(&out[1], di, memory_order_relaxed);
    }
}
kernel void px_layer_hist_clear(device atomic_uint *hist [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid < 64u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
}
kernel void px_layer_hist(texture2d<float, access::read> depthRef [[texture(0)]],
                          device atomic_uint *hist [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint lh[64];
    if (tid < 64u) atomic_store_explicit(&lh[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid.x < 960u && gid.y < 540u) {
        float d = depthRef.read(gid).r;
        if (isfinite(d)) {
            uint bin = min(uint(clamp(d, 0.0, 1.0) * 64.0), 63u);
            atomic_fetch_add_explicit(&lh[bin], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        uint c = atomic_load_explicit(&lh[tid], memory_order_relaxed);
        if (c > 0u) atomic_fetch_add_explicit(&hist[tid], c, memory_order_relaxed);
    }
}
kernel void px_layer_stats(texture2d<float, access::read> depthRef [[texture(0)]],
                           device atomic_uint *histIn [[buffer(0)]],
                           device float *st [[buffer(1)]],
                           device atomic_uint *ctr [[buffer(2)]],
                           uint tid [[thread_position_in_grid]]) {
    if (tid >= 1u) return;
    float h[64]; float N = 0.0;
    for (int i = 0; i < 64; ++i) { h[i] = float(atomic_load_explicit(&histIn[i], memory_order_relaxed)); N += h[i]; }
    float q05 = 0.0; float q10 = 0.05; float q33 = 0.0; float q67 = 1.0; float q90 = 0.95; float q95 = 1.0;
    if (N >= 1.0) {
        for (int ti = 0; ti < 6; ++ti) {
            float tq = (ti == 0) ? 0.05 : ((ti == 1) ? 0.10 : ((ti == 2) ? 0.33 : ((ti == 3) ? 0.67 : ((ti == 4) ? 0.90 : 0.95))));
            float target = tq * (N - 1.0);
            float cum = 0.0; float res = 1.0;
            for (int b = 0; b < 64; ++b) {
                float hb = h[b]; if (hb <= 0.0) continue;
                if (cum + hb > target) { float al = (target - cum) / hb; res = (float(b) + clamp(al, 0.0, 1.0)) / 64.0; break; }
                cum += hb;
            }
            if (ti == 0) q05 = res; else if (ti == 1) q10 = res; else if (ti == 2) q33 = res; else if (ti == 3) q67 = res; else if (ti == 4) q90 = res; else q95 = res;
        }
    }
    float gap = q67 - q33;
    float fgFrac = 0.0;
    if (N >= 1.0) {
        float cumL = 0.0; int b67 = clamp(int(q67 * 64.0), 0, 63);
        for (int b = 0; b < b67; ++b) cumL += h[b];
        fgFrac = clamp((N - cumL) / N, 0.0, 1.0);
    }
    bool valid = (N >= 1000.0) && (gap >= 0.08) && (fgFrac >= 0.05) && (fgFrac <= 0.65);
    st[0] = q33; st[1] = q67; st[2] = gap; st[3] = fgFrac; st[4] = valid ? 1.0 : 0.0;
    float cx = 0.5; float cy = 0.5; float cn = 0.0;
    if (valid) {
        float sx = 0.0; float sy = 0.0; float cnt = 0.0;
        for (int gy = 4; gy < 540; gy += 8) { for (int gx = 4; gx < 960; gx += 8) {
            float dd = depthRef.read(uint2(gx, gy)).r;
            if (isfinite(dd) && dd > q67) { sx += float(gx) + 0.5; sy += float(gy) + 0.5; cnt += 1.0; }
        } }
        cn = cnt;
        if (cnt >= 20.0) { cx = clamp((sx / cnt) / 960.0, 0.08, 0.92); cy = clamp((sy / cnt) / 540.0, 0.08, 0.92); }
    }
    st[5] = cx; st[6] = cy; st[7] = cn;
    st[8] = q05; st[9] = q95; st[14] = q10; st[15] = q90;
    for (int ci = 0; ci < 64; ++ci) atomic_store_explicit(&ctr[ci], 0u, memory_order_relaxed);
    atomic_store_explicit(&ctr[0], valid ? 1u : 0u, memory_order_relaxed);
}
inline float pxLayerSnapMask(texture2d<float, access::sample> depth, texture2d<float, access::sample> src,
                             float2 uv, float q67, float soft, float snapMax, float alignMin) {
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float t0 = q67 - 0.5 * soft; float t1 = q67 + 0.5 * soft;
    float dC = clamp(depth.sample(s, uv).r, 0.0, 1.0);
    float a = smoothstep(t0, t1, dC);
    if (a <= 0.001 || a >= 0.999) return a;
    float2 tx = float2(1.0 / 960.0, 1.0 / 540.0);
    float dL = clamp(depth.sample(s, clamp(uv - float2(tx.x, 0.0), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dR = clamp(depth.sample(s, clamp(uv + float2(tx.x, 0.0), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dU = clamp(depth.sample(s, clamp(uv - float2(0.0, tx.y), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dD = clamp(depth.sample(s, clamp(uv + float2(0.0, tx.y), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float2 g = float2(dR - dL, dD - dU);
    float gl = length(g);
    if (!(gl > 1e-4)) return a;
    float2 n = g / gl;
    float2 stepv = float2(n.x * tx.x, n.y * tx.y);
    float3 w3 = float3(0.2126, 0.7152, 0.0722);
    float bestK = 0.0; float bestMag = 0.0;
    for (int k = -1; k <= 1; ++k) {
        float2 p = uv + stepv * float(k);
        float2 sA = stepv * 0.5;
        float yl = dot(src.sample(s, clamp(p - sA, float2(0.0), float2(1.0))).rgb, w3);
        float yr = dot(src.sample(s, clamp(p + sA, float2(0.0), float2(1.0))).rgb, w3);
        float mag = fabs(yr - yl);
        if (mag > bestMag) { bestMag = mag; bestK = float(k); }
    }
    float2 pc = uv + stepv * bestK;
    float2 s2 = stepv;
    float yl2 = dot(src.sample(s, clamp(pc - s2, float2(0.0), float2(1.0))).rgb, w3);
    float yr2 = dot(src.sample(s, clamp(pc + s2, float2(0.0), float2(1.0))).rgb, w3);
    float yU = dot(src.sample(s, clamp(pc - float2(0.0, tx.y) * 0.5, float2(0.0), float2(1.0))).rgb, w3);
    float yD = dot(src.sample(s, clamp(pc + float2(0.0, tx.y) * 0.5, float2(0.0), float2(1.0))).rgb, w3);
    float2 rg = float2(yr2 - yl2, yD - yU);
    float rgl = length(rg);
    float align = (rgl > 1e-5) ? fabs(dot(rg / rgl, n)) : 0.0;
    if (!(bestMag > 0.02) || align < alignMin) return a;
    float kUse = clamp(bestK, -snapMax, snapMax);
    float2 snapUV = clamp(uv - stepv * kUse, float2(0.0), float2(1.0));
    float dS = clamp(depth.sample(s, snapUV).r, 0.0, 1.0);
    return smoothstep(t0, t1, dS);
}
kernel void px_layer_comp(texture2d<float, access::sample> src [[texture(0)]],
                          texture2d<float, access::sample> depth [[texture(1)]],
                          texture2d<float, access::write> dst [[texture(2)]],
                          texture2d<float, access::sample> black [[texture(3)]],
                          texture2d<float, access::sample> histC [[texture(4)]],
                          texture2d<float, access::sample> histV [[texture(5)]],
                          constant float4 *hudRects [[buffer(0)]],
                          constant float4 &hudMask [[buffer(1)]],
                          constant float4 &p1 [[buffer(2)]],
                          constant float4 &p2 [[buffer(3)]],
                          device float *stats [[buffer(4)]],
                          device atomic_uint *ctr [[buffer(5)]],
                          constant float4 &p3 [[buffer(6)]],
                          constant float4 &p4 [[buffer(7)]],
                          constant float4 &p5 [[buffer(8)]],
                          constant float4 &p6 [[buffer(9)]],
                          uint2 gid [[thread_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tgHole; threadgroup atomic_uint tgFill; threadgroup atomic_uint tgFG; threadgroup atomic_uint tgBG; threadgroup atomic_uint tgDual; threadgroup atomic_uint tgNeither; threadgroup atomic_uint tgSnap;
    if (tid == 0u) {
        atomic_store_explicit(&tgHole, 0u, memory_order_relaxed); atomic_store_explicit(&tgFill, 0u, memory_order_relaxed);
        atomic_store_explicit(&tgFG, 0u, memory_order_relaxed); atomic_store_explicit(&tgBG, 0u, memory_order_relaxed);
        atomic_store_explicit(&tgDual, 0u, memory_order_relaxed); atomic_store_explicit(&tgNeither, 0u, memory_order_relaxed);
        atomic_store_explicit(&tgSnap, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x < w && gid.y < h) {
        constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
        float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
        float4 c0 = src.sample(s, uv);
        float4 outc = c0;
        bool bypass = false;
        int hm = int(hudMask.x + 0.5);
        for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) { bypass = true; break; } } }
        if (black.sample(s, float2(0.5, 0.5)).r > 0.5) bypass = true;
        bool hole = false; bool filled = false; bool fillTemporal = false; int fillDist = 0; bool failOob = false; bool failNoCand = false;
        bool fallback = false; bool vFGc = false; bool vBGc = false; bool snapChanged = false; float aFGshade = 0.0; bool shadeOk = false;
        if (!bypass) {
            uint layerValid = atomic_load_explicit(&ctr[0], memory_order_relaxed);
            float q67 = stats[1];
            if (layerValid != 0u && isfinite(q67) && q67 > 0.02 && q67 < 0.98) {
                float soft = max(p1.w, 0.01);
                float t0 = q67 - 0.5 * soft; float t1 = q67 + 0.5 * soft;
                float dC = clamp(depth.sample(s, uv).r, 0.0, 1.0);
                float gain = clamp(p2.x * 20.0, 0.0, 4.0);
                float n = clamp((dC - q67) / max(1.0 - q67, 0.05), 0.0, 1.0);
                float f = clamp((q67 - dC) / max(q67, 0.05), 0.0, 1.0);
                float shFG = min(p1.x, p1.x * gain * n);
                float shBG = min(p1.y, p1.y * gain * f);
                float rel = shFG + shBG; float relMax = max(p1.z, 0.0);
                if (rel > relMax && rel > 1e-6) { float sc = relMax / rel; shFG *= sc; shBG *= sc; }
                float2 ctrUV = float2(clamp(p3.y, 0.0, 1.0), clamp(p3.z, 0.0, 1.0));
                float fgCXs = stats[5]; float fgCYs = stats[6];
                float2 ctrFG = (isfinite(fgCXs) && isfinite(fgCYs) && fgCXs > 0.001 && fgCYs > 0.001) ? float2(clamp(fgCXs, 0.08, 0.92), clamp(fgCYs, 0.08, 0.92)) : ctrUV;
                float zGain = clamp(p3.x, 0.0, 0.15);
                float zNear = smoothstep(0.25, 0.95, n);
                float bgW = max(f, 0.25);
                float sFG = 1.0 + zGain * zNear;
                float sBG = 1.0 + zGain * 0.20 * bgW;
                float q05d = stats[8]; float q95d = stats[9];
                float wDev = clamp((dC - q05d) / max(q95d - q05d, 0.05), 0.0, 1.0);
                float devPx = (p6.x > 0.5) ? (p6.y * p6.z * pow(wDev, 1.3)) : 0.0;
                float2 devUV = float2(devPx / 1920.0, 0.0);
                float2 uvFG = clamp(ctrFG + (uv - ctrFG) / max(sFG, 1.0) + float2(shFG / 1920.0, 0.0) + devUV, float2(0.0), float2(1.0));
                float2 uvBG = clamp(ctrUV + (uv - ctrUV) / max(sBG, 1.0) - float2(shBG / 1920.0, 0.0) + devUV, float2(0.0), float2(1.0));
                float dAtFG = clamp(depth.sample(s, uvFG).r, 0.0, 1.0);
                float aFGraw = smoothstep(t0, t1, dAtFG);
                float dAtBG = clamp(depth.sample(s, uvBG).r, 0.0, 1.0);
                float aBGraw = smoothstep(t0, t1, dAtBG);
                float4 cFG = src.sample(s, uvFG);
                int mode = int(clamp(p4.x, 0.0, 2.0) + 0.5);
                float aFGm = aFGraw; float aBGm = aBGraw;
                if (mode >= 2 && p4.y > 0.5) {
                    float aFGs = pxLayerSnapMask(depth, src, uvFG, q67, soft, p4.z, p4.w);
                    float aBGs = pxLayerSnapMask(depth, src, uvBG, q67, soft, p4.z, p4.w);
                    snapChanged = (fabs(aFGs - aFGraw) > 0.25 || fabs(aBGs - aBGraw) > 0.25);
                    aFGm = aFGs; aBGm = aBGs;
                }
                bool vFG = (aFGm >= 0.5); bool vBG = (aBGm < 0.5);
                vFGc = vFG; vBGc = vBG; aFGshade = aFGraw;
                if (mode == 0) {
                    if (aFGraw >= 0.9995) {
                        outc = cFG; outc.a = 1.0; shadeOk = true;
                    } else {
                        float4 cBG = c0;
                        bool needHole = (aBGraw >= 0.5);
                        bool fillOk = true;
                        if (!needHole) {
                            cBG = src.sample(s, uvBG);
                        } else {
                            hole = true; fillOk = false;
                            if (p2.w > 0.5 && histV.sample(s, uvBG).r >= 0.5) {
                                cBG = histC.sample(s, uvBG); fillOk = true; fillTemporal = true;
                            } else {
                                int R = int(p2.z + 0.5); if (R < 1) R = 1; if (R > 24) R = 24;
                                bool oobR = false; bool oobL = false;
                                for (int k = 1; k <= R; ++k) {
                                    float qx = uvBG.x + float(k) / 1920.0;
                                    if (qx > 1.0) { oobR = true; break; }
                                    float2 q = float2(qx, uvBG.y);
                                    float dq = clamp(depth.sample(s, q).r, 0.0, 1.0);
                                    if (smoothstep(t0, t1, dq) < 0.5) { cBG = src.sample(s, q); fillOk = true; fillDist = k; break; }
                                }
                                if (!fillOk) {
                                    for (int k = 1; k <= R; ++k) {
                                        float qx = uvBG.x - float(k) / 1920.0;
                                        if (qx < 0.0) { oobL = true; break; }
                                        float2 q = float2(qx, uvBG.y);
                                        float dq = clamp(depth.sample(s, q).r, 0.0, 1.0);
                                        if (smoothstep(t0, t1, dq) < 0.5) { cBG = src.sample(s, q); fillOk = true; fillDist = k; break; }
                                    }
                                }
                                if (!fillOk) { if (oobR && oobL) failOob = true; else failNoCand = true; }
                            }
                        }
                        if (needHole && !fillOk) {
                            outc = c0;
                        } else if (aFGraw <= 0.0005) {
                            outc = cBG; outc.a = 1.0; shadeOk = true;
                        } else {
                            outc = cFG * aFGraw + cBG * (1.0 - aFGraw);
                            outc.a = 1.0; shadeOk = true;
                        }
                        filled = hole && fillOk;
                        if (needHole && !fillOk) shadeOk = false;
                    }
                } else {
                    float4 cBG = src.sample(s, uvBG);
                    if (vFG && !vBG) { outc = cFG; shadeOk = true; aFGshade = 1.0; }
                    else if (!vFG && vBG) { outc = cBG; shadeOk = true; aFGshade = 0.0; }
                    else if (vFG && vBG) { bool fgWins = (dAtFG >= dAtBG); outc = fgWins ? cFG : cBG; shadeOk = true; aFGshade = fgWins ? 1.0 : 0.0; }
                    else { outc = c0; fallback = true; shadeOk = false; }
                    outc.a = 1.0;
                }
                if (shadeOk && (p3.w > 0.0005 || p5.x > 0.5)) {
                    float2 stx = float2(1.25 / 960.0, 1.25 / 540.0);
                    float dL = clamp(depth.sample(s, clamp(uv - float2(stx.x, 0.0), float2(0.0), float2(1.0))).r, 0.0, 1.0);
                    float dR = clamp(depth.sample(s, clamp(uv + float2(stx.x, 0.0), float2(0.0), float2(1.0))).r, 0.0, 1.0);
                    float dU = clamp(depth.sample(s, clamp(uv - float2(0.0, stx.y), float2(0.0), float2(1.0))).r, 0.0, 1.0);
                    float dD = clamp(depth.sample(s, clamp(uv + float2(0.0, stx.y), float2(0.0), float2(1.0))).r, 0.0, 1.0);
                    float dMaxN = max(max(dL, dR), max(dU, dD));
                    float halo = max(0.0, dMaxN - dC);
                    if (p3.w > 0.0005) {
                        float sh = clamp(p3.w * smoothstep(0.035, 0.075, halo) * (0.35 + 0.65 * (1.0 - aFGshade)), 0.0, 0.15);
                        outc.rgb *= (1.0 - sh);
                    }
                    if (p5.x > 0.5) {
                        float sens = clamp(p5.z, 0.0, 120.0); float str = clamp(p5.y, 0.0, 2.5);
                        float edgeGate = 1.0 - smoothstep(0.03, 0.08, halo);
                        float3 N = normalize(float3(-sens * (dR - dL), -sens * (dD - dU), 1.0));
                        float3 Ldir = normalize(float3(-0.35, -0.45, 0.82));
                        float Ld = max(dot(N, Ldir), 0.0);
                        float f = clamp(1.0 + str * edgeGate * (Ld - Ldir.z), 0.85, 1.15);
                        outc.rgb = clamp(outc.rgb * f, 0.0, 4.0);
                    }
                }
            }
        }
        dst.write(outc, gid);
        if (hole) { atomic_fetch_add_explicit(&tgHole, 1u, memory_order_relaxed); if (filled) atomic_fetch_add_explicit(&tgFill, 1u, memory_order_relaxed); }
        if (filled && fillTemporal) atomic_fetch_add_explicit(&ctr[6], 1u, memory_order_relaxed);
        if (filled && !fillTemporal) { atomic_fetch_add_explicit(&ctr[3], (uint)fillDist, memory_order_relaxed); uint dbin = 8u + uint(min(fillDist, 24)); atomic_fetch_add_explicit(&ctr[dbin], 1u, memory_order_relaxed); atomic_fetch_add_explicit(&ctr[7], 1u, memory_order_relaxed); }
        if (failOob) atomic_fetch_add_explicit(&ctr[4], 1u, memory_order_relaxed);
        if (failNoCand) atomic_fetch_add_explicit(&ctr[5], 1u, memory_order_relaxed);
        if (vFGc) atomic_fetch_add_explicit(&tgFG, 1u, memory_order_relaxed);
        if (vBGc) atomic_fetch_add_explicit(&tgBG, 1u, memory_order_relaxed);
        if (vFGc && vBGc) atomic_fetch_add_explicit(&tgDual, 1u, memory_order_relaxed);
        if (!vFGc && !vBGc) atomic_fetch_add_explicit(&tgNeither, 1u, memory_order_relaxed);
        if (snapChanged) atomic_fetch_add_explicit(&tgSnap, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint v;
        v = atomic_load_explicit(&tgHole, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&ctr[1], v, memory_order_relaxed);
        v = atomic_load_explicit(&tgFill, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&ctr[2], v, memory_order_relaxed);
        v = atomic_load_explicit(&tgFG, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&ctr[32], v, memory_order_relaxed);
        v = atomic_load_explicit(&tgBG, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&ctr[33], v, memory_order_relaxed);
        v = atomic_load_explicit(&tgDual, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&ctr[34], v, memory_order_relaxed);
        v = atomic_load_explicit(&tgNeither, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&ctr[35], v, memory_order_relaxed);
        v = atomic_load_explicit(&tgSnap, memory_order_relaxed); if (v > 0u) atomic_fetch_add_explicit(&ctr[36], v, memory_order_relaxed);
    }
}
kernel void px_dp_combined(texture2d<float, access::sample> src [[texture(0)]],
                            texture2d<float, access::sample> depth [[texture(1)]],
                            texture2d<float, access::write> dst [[texture(2)]],
                            texture2d<float, access::sample> coeff [[texture(3)]],
                            texture2d<float, access::sample> guide [[texture(4)]],
                            texture2d<float, access::sample> black [[texture(5)]],
                            constant float4 &p0 [[buffer(0)]],
                            constant float4 &p1 [[buffer(1)]],
                            constant float4 &p2 [[buffer(2)]],
                            constant float4 &p3 [[buffer(3)]],
                            constant float4 *hudRects [[buffer(4)]],
                            constant float4 &p5 [[buffer(5)]],
                            constant float4 &p4 [[buffer(6)]],
                            constant float4 &p6 [[buffer(7)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float4 c0 = src.sample(s, uv);
    int hm = int(p5.x + 0.5);
    for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) { dst.write(c0, gid); return; } } }
    if (black.sample(s, float2(0.5, 0.5)).r > 0.5) { dst.write(c0, gid); return; }
    float flatK = clamp(p3.z, 0.0, 1.0); float meshShift = p3.w;
    // depthRefined (960x540): lineare Abtastung + weicher Edge-Fade auf hochaufgeloester Tiefe
    float d = clamp(depth.sample(s, uv).r, 0.0, 1.0);
    float tx = 1.0 / 960.0; float ty = 1.0 / 540.0;
    float dL = clamp(depth.sample(s, clamp(uv - float2(tx, 0.0), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dR = clamp(depth.sample(s, clamp(uv + float2(tx, 0.0), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dU = clamp(depth.sample(s, clamp(uv - float2(0.0, ty), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dD = clamp(depth.sample(s, clamp(uv + float2(0.0, ty), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dMaxN = max(max(dL, dR), max(dU, dD));
    float eH = max(fabs(dR - dL), fabs(dD - dU));
    float fadeH = 1.0 - smoothstep(0.04, 0.10, eH);
    // optional DepthBand-Remap (Default 0 = aus)
    float band = p4.x; float pivB = clamp(p4.y, 0.05, 0.90);
    if (band > 0.003) { float bu = clamp((d - pivB) / band, 0.0, 1.0); float dd = (1.0 - pivB) * bu * bu * (3.0 - 2.0 * bu); d = clamp(dd / max(1.0 - pivB, 0.05), 0.0, 1.0); }
    float pivot = clamp(p0.x, 0.05, 0.90); float gam = max(p0.y, 0.05); float maxS = clamp(p0.z, 1.0, 1.25); float K = maxS - 1.0;
    float q = clamp((d - pivot) / max(1.0 - pivot, 0.05), 0.0, 1.0);
    float z = pow(max(q, 0.0), gam);
    float mg = clamp(p1.y, 0.0, 1.0) * flatK * fadeH;
    float scale = clamp(1.0 + K * z * mg, 1.0, maxS);
    float2 center = float2(clamp(p1.z, 0.0, 1.0), clamp(p1.w, 0.0, 1.0));
    float2 radial = uv - center;
    float2 srcUV = center + radial / scale;
    float kR = max(p2.z, 1.01);
    float dcl = clamp(d, 0.0, 1.0);
    float Z = 1.0 / (1.0 + dcl * (kR - 1.0));
    float disparity = clamp((1.0 / Z - 1.0) / (kR - 1.0), 0.0, 1.0);
    if (p2.w > 0.5) disparity = smoothstep(0.25, 0.90, dcl);
    disparity *= fadeH;
    float2 finalUV = srcUV;
    finalUV.x = srcUV.x + (meshShift * disparity) / 1920.0;
    finalUV = clamp(finalUV, float2(0.0), float2(1.0));
    float4 c = src.sample(s, finalUV);
    if (p6.x > 0.5) {
        float eConf = smoothstep(0.04, 0.10, eH);
        float bgSide = (d < dMaxN - 0.04) ? 1.0 : 0.0;
        float2 g = float2(dR - dL, dD - dU);
        float gl = length(g) + 1e-6;
        float2 ld = normalize(float2(-0.6, -0.8));
        float dirW = clamp(0.5 + 0.5 * dot(g / gl, ld), 0.0, 1.0);
        float darken = clamp((p6.y * dirW + p6.z) * bgSide * eConf, 0.0, p6.w);
        c.rgb *= (1.0 - darken);
    }
    dst.write(c, gid);
}
kernel void px_dp_immersion(texture2d<float, access::sample> src [[texture(0)]],
                            texture2d<float, access::sample> depth [[texture(1)]],
                            texture2d<float, access::write> dst [[texture(2)]],
                            texture2d<float, access::sample> coeff [[texture(3)]],
                            texture2d<float, access::sample> guide [[texture(4)]],
                            texture2d<float, access::sample> black [[texture(5)]],
                            constant float4 &p0 [[buffer(0)]],
                            constant float4 &p1 [[buffer(1)]],
                            constant float4 &p2 [[buffer(2)]],
                            constant float4 &p3 [[buffer(3)]],
                            constant float4 *hudRects [[buffer(4)]],
                            constant float4 &p5 [[buffer(5)]],
                            constant float4 &p6 [[buffer(6)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float4 c0 = src.sample(s, uv);
    int hm = int(p5.x + 0.5);
    for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) { dst.write(c0, gid); return; } } }
    if (black.sample(s, float2(0.5, 0.5)).r > 0.5) { dst.write(c0, gid); return; }
    float gOn = p3.x; float pw = max(p3.y, 0.01); float flatK = clamp(p3.z, 0.0, 1.0);
    float d = pxGuideD(depth, coeff, guide, uv, pw, gOn);
    if (d < 0.0) { dst.write(c0, gid); return; }
    float pivot = clamp(p0.x, 0.05, 0.90);
    float gam = max(p0.y, 0.05);
    float maxS = clamp(p0.z, 1.0, 1.25);
    float K = maxS - 1.0;
    float q = clamp((d - pivot) / max(1.0 - pivot, 0.05), 0.0, 1.0);
    float z = pow(max(q, 0.0), gam);
    float2 tx = float2(1.0 / 518.0, 1.0 / 392.0);
    float dxa = clamp(depth.sample(s, clamp(uv + float2(tx.x, 0.0), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dxb = clamp(depth.sample(s, clamp(uv - float2(tx.x, 0.0), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dya = clamp(depth.sample(s, clamp(uv + float2(0.0, tx.y), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dyb = clamp(depth.sample(s, clamp(uv - float2(0.0, tx.y), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float edge = max(fabs(dxa - dxb), fabs(dya - dyb));
    float thr = max(p0.w, 0.005);
    float edgeConf = 1.0 - smoothstep(thr, thr * 2.0, edge);
    float conf = mix(1.0, edgeConf, clamp(p1.x, 0.0, 1.0));
    float mg = clamp(p1.y, 0.0, 1.0) * flatK;
    float scale = clamp(1.0 + K * z * conf * mg, 1.0, maxS);
    float2 center = float2(clamp(p1.z, 0.0, 1.0), clamp(p1.w, 0.0, 1.0));
    float2 radial = uv - center;
    float mpxOn = clamp(p6.x, 0.0, 1.0); float mpxAmp = p6.y; float mpxPiv = clamp(p6.z, 0.05, 0.95); float mpxGam = max(p6.w, 0.05);
    float2 srcUV = center + radial / scale;
    { float qm = clamp((d - mpxPiv) / max(1.0 - mpxPiv, 0.05), -1.0, 1.0); srcUV.x += mpxAmp * mpxOn * conf * pow(abs(qm), mpxGam) * ((qm >= 0.0) ? 1.0 : -1.0); }
    if (srcUV.x < 0.0 || srcUV.x > 1.0 || srcUV.y < 0.0 || srcUV.y > 1.0) { dst.write(c0, gid); return; }
    float d2 = pxGuideD(depth, coeff, guide, srcUV, pw, gOn);
    if (d2 < 0.0) { dst.write(c0, gid); return; }
    float q2 = clamp((d2 - pivot) / max(1.0 - pivot, 0.05), 0.0, 1.0);
    float scale2 = clamp(1.0 + K * pow(max(q2, 0.0), gam) * conf * mg, 1.0, maxS);
    srcUV = center + radial / scale2;
    { float qm2 = clamp((d2 - mpxPiv) / max(1.0 - mpxPiv, 0.05), -1.0, 1.0); srcUV.x += mpxAmp * mpxOn * conf * pow(abs(qm2), mpxGam) * ((qm2 >= 0.0) ? 1.0 : -1.0); }
    if (srcUV.x < 0.0 || srcUV.x > 1.0 || srcUV.y < 0.0 || srcUV.y > 1.0) { dst.write(c0, gid); return; }
    float4 c = src.sample(s, srcUV);
    dst.write(c, gid);
}
kernel void px_dp_guide_ab(texture2d<float, access::sample> depth [[texture(0)]],
                           texture2d<float, access::sample> guide [[texture(1)]],
                           texture2d<float, access::write> coeff [[texture(2)]],
                           constant float4 &p0 [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 259 || gid.y >= 196) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(259.0, 196.0);
    int R = int(clamp(p0.y, 1.0, 3.0));
    float eps = max(p0.x, 0.00001);
    float mY = 0.0; float mD = 0.0; float mYY = 0.0; float mYD = 0.0; int n = 0;
    float2 t = float2(1.0 / 259.0, 1.0 / 196.0);
    for (int dy = -R; dy <= R; ++dy) {
        for (int dx = -R; dx <= R; ++dx) {
            float2 u2 = clamp(uv + float2(float(dx), float(dy)) * t, float2(0.0), float2(1.0));
            float d = clamp(depth.sample(s, u2).r, 0.0, 1.0);
            float3 c = guide.sample(s, u2).rgb;
            float Yl = dot(c, float3(0.2126, 0.7152, 0.0722));
            float Yn = clamp(Yl / max(p0.z, 0.01), 0.0, 16.0);
            if (!isfinite(Yn)) Yn = 0.0;
            float Y = log2(1.0 + Yn) / log2(17.0);
            mY += Y; mD += d; mYY += Y * Y; mYD += Y * d; n += 1;
        }
    }
    float inv = 1.0 / float(n);
    float meanY = mY * inv; float meanD = mD * inv;
    float varY = max(mYY * inv - meanY * meanY, 0.0);
    float covYD = mYD * inv - meanY * meanD;
    float a = covYD / (varY + eps);
    float b = meanD - a * meanY;
    coeff.write(float4(a, b, 0.0, 0.0), gid);
}
kernel void px_dp_guide_apply(texture2d<float, access::sample> guide [[texture(0)]],
                              texture2d<float, access::sample> coeff [[texture(1)]],
                              texture2d<float, access::write> dst [[texture(2)]],
                              constant float4 &p0 [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float2 ab = coeff.sample(s, uv).rg;
    float3 c = guide.sample(s, uv).rgb;
    float Y = dot(c, float3(0.2627, 0.6780, 0.0593));
    float q = clamp(ab.x * Y + ab.y, 0.0, 1.0);
    dst.write(float4(q, 0.0, 0.0, 1.0), gid);
}
inline float pxBlockSAD(texture2d<float, access::read> cur, texture2d<float, access::read> prev, int2 origin, int2 off) {
    float sum = 0.0; int cnt = 0;
    for (int y = 0; y < 8; y += 2) { for (int x = 0; x < 8; x += 2) {
        int2 p = origin + int2(x, y); int2 q = p + off;
        if (p.x < 0 || p.y < 0 || p.x >= 259 || p.y >= 196) continue;
        if (q.x < 0 || q.y < 0 || q.x >= 259 || q.y >= 196) continue;
        sum += fabs(cur.read(uint2(p)).r - prev.read(uint2(q)).r); cnt += 1;
    } }
    if (cnt < 8) return 10.0;
    return sum / float(cnt);
}
kernel void px_dp_luma(texture2d<float, access::sample> src [[texture(0)]],
                       texture2d<float, access::write> dst [[texture(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 259 || gid.y >= 196) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(259.0, 196.0);
    float3 c = src.sample(s, uv).rgb;
    float Yl = dot(c, float3(0.2126, 0.7152, 0.0722));
    float Yn = clamp(Yl, 0.0, 16.0);
    if (!isfinite(Yn)) Yn = 0.0;
    float Y8 = log2(1.0 + Yn) / log2(17.0);
    dst.write(float4(Y8, 0.0, 0.0, 1.0), gid);
}
kernel void px_dp_block_struct(texture2d<float, access::read> cur [[texture(0)]],
                               texture2d<float, access::write> structT [[texture(1)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 33 || gid.y >= 25) return;
    int2 origin = int2(gid) * 8;
    float Jxx = 0.0; float Jyy = 0.0; float Jxy = 0.0; int n = 0;
    for (int y = 0; y < 8; ++y) { for (int x = 0; x < 8; ++x) {
        int2 p = origin + int2(x, y);
        if (p.x < 1 || p.x > 257 || p.y < 1 || p.y > 194) continue;
        float ym = cur.read(uint2(p.x - 1, p.y)).r;
        float yp = cur.read(uint2(p.x + 1, p.y)).r;
        float yt = cur.read(uint2(p.x, p.y - 1)).r;
        float yb = cur.read(uint2(p.x, p.y + 1)).r;
        float gx = (yp - ym) * 0.5; float gy = (yb - yt) * 0.5;
        Jxx += gx * gx; Jyy += gy * gy; Jxy += gx * gy; n += 1;
    } }
    if (n < 8) { structT.write(float4(-1.0, -1.0, 0.0, 1.0), gid); return; }
    float inv = 1.0 / float(n);
    float jxx = Jxx * inv; float jyy = Jyy * inv; float jxy = Jxy * inv;
    float T = jxx + jyy;
    float disc = sqrt(max(0.0, (jxx - jyy) * (jxx - jyy) + 4.0 * jxy * jxy));
    float lmin = 0.5 * (jxx + jyy - disc);
    structT.write(float4(max(T, 0.0), max(lmin, 0.0), 0.0, 1.0), gid);
}
kernel void px_dp_blockmatch(texture2d<float, access::read> cur [[texture(0)]],
                             texture2d<float, access::read> prev [[texture(1)]],
                             texture2d<float, access::write> flow [[texture(2)]],
                             texture2d<float, access::write> conf [[texture(3)]],
                             texture2d<float, access::write> sadT [[texture(4)]],
                             texture2d<float, access::read> structT [[texture(5)]],
                             texture2d<float, access::write> confDbg [[texture(6)]],
                             constant float4 &tp [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 33 || gid.y >= 25) return;
    int2 origin = int2(gid) * 8;
    float sads[33]; int2 offs[33]; int n = 0;
    for (int oy = -4; oy <= 4; oy += 2) { for (int ox = -4; ox <= 4; ox += 2) {
        int2 off = int2(ox, oy); offs[n] = off; sads[n] = pxBlockSAD(cur, prev, origin, off); n += 1;
    } }
    int bi = 0; for (int i = 1; i < n; ++i) { if (sads[i] < sads[bi]) bi = i; }
    int2 coarseBest = offs[bi];
    for (int oy = -1; oy <= 1; ++oy) { for (int ox = -1; ox <= 1; ++ox) {
        if (ox == 0 && oy == 0) continue;
        int2 off = coarseBest + int2(ox, oy); offs[n] = off; sads[n] = pxBlockSAD(cur, prev, origin, off); n += 1;
    } }
    bi = 0; for (int i = 1; i < n; ++i) { if (sads[i] < sads[bi]) bi = i; }
    int2 bOff = offs[bi]; float s1 = sads[bi]; float s2 = 10.0;
    for (int i = 0; i < n; ++i) { int2 dd = offs[i] - bOff; if (max(abs(dd.x), abs(dd.y)) > 1 && sads[i] < s2) s2 = sads[i]; }
    flow.write(float4(float(bOff.x), float(bOff.y), 0.0, 0.0), gid);
    float uniqF = clamp((s2 - s1) / max(s2, 0.001), 0.0, 1.0); float sadExp = exp(-s1 / 0.06); float cf = uniqF * sadExp;
    float2 st = structT.read(gid).rg;
    bool sv = isfinite(st.x) && isfinite(st.y) && st.x >= 0.0 && st.y >= 0.0;
    float tLo = tp.x; float tHi = max(tp.y, tLo + 1e-6); float jLo = tp.z; float jHi = max(tp.w, jLo + 1e-9);
    float CT = sv ? smoothstep(tLo, tHi, st.x) : 0.0;
    float CJ = sv ? smoothstep(jLo, jHi, st.y) : 0.0;
    conf.write(float4(cf * CT * CJ, 0.0, 0.0, 0.0), gid);
    confDbg.write(float4(s2, uniqF, CT, CJ), gid);
    sadT.write(float4(s1, cf, 0.0, 0.0), gid);
}
kernel void px_dp_temporal(texture2d<float, access::sample> aiDepth [[texture(0)]],
                           texture2d<float, access::sample> histDepth [[texture(1)]],
                           texture2d<float, access::sample> flowTex [[texture(2)]],
                           texture2d<float, access::sample> confTex [[texture(3)]],
                           texture2d<float, access::sample> lumaCur [[texture(4)]],
                           texture2d<float, access::sample> lumaPrev [[texture(5)]],
                           texture2d<float, access::sample> cutTex [[texture(6)]],
                           texture2d<float, access::write> dst [[texture(7)]],
                           constant float4 &p0 [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 518 || gid.y >= 392) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(518.0, 392.0);
    float ai = clamp(aiDepth.sample(s, uv).r, 0.0, 1.0);
    float2 f259 = flowTex.sample(s, uv).rg;
    float cf = clamp(confTex.sample(s, uv).r, 0.0, 1.0);
    float cut = cutTex.sample(s, float2(0.5, 0.5)).r;
    float2 uv2 = uv + (f259 * 2.0) / float2(518.0, 392.0);
    float h = ai; float wHist = 0.0;
    if (uv2.x >= 0.0 && uv2.x <= 1.0 && uv2.y >= 0.0 && uv2.y <= 1.0) {
        h = clamp(histDepth.sample(s, uv2).r, 0.0, 1.0);
        float2 luv2 = clamp(uv + f259 / float2(259.0, 196.0), float2(0.0), float2(1.0));
        float yc = lumaCur.sample(s, uv).r;
        float yp = lumaPrev.sample(s, luv2).r;
        float photo = exp(-fabs(yc - yp) / 0.06);
        wHist = clamp(p0.x, 0.0, 0.9) * cf * photo * clamp(p0.y, 0.0, 1.0);
        if (cut > 0.5) wHist = 0.0;
    }
    float res = mix(ai, h, wHist);
    dst.write(float4(clamp(res, 0.0, 1.0), 0.0, 0.0, 1.0), gid);
}
inline float pxTdpEdgeAt(texture2d<float, access::sample> depthPrev, float2 uv2, float prop) {
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float dL = depthPrev.sample(s, uv2 + float2(-1.0 / 518.0, 0.0)).r;
    float dR = depthPrev.sample(s, uv2 + float2( 1.0 / 518.0, 0.0)).r;
    float dU = depthPrev.sample(s, uv2 + float2(0.0, -1.0 / 392.0)).r;
    float dD = depthPrev.sample(s, uv2 + float2(0.0,  1.0 / 392.0)).r;
    return max(max(fabs(dR - dL), fabs(dD - dU)), max(fabs(prop - dL), max(fabs(prop - dR), max(fabs(prop - dU), fabs(prop - dD)))));
}
inline bool pxTdpHudAt(float2 uv, constant float4 *hudRects, float hudMaskX) {
    int hm = int(hudMaskX + 0.5);
    for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) return true; } }
    return false;
}
kernel void px_dp_tdp_stats(texture2d<float, access::sample> depthPrev [[texture(0)]],
                            texture2d<float, access::sample> flowTex [[texture(1)]],
                            texture2d<float, access::sample> rawConfTex [[texture(2)]],
                            texture2d<float, access::sample> lumaCur [[texture(3)]],
                            texture2d<float, access::sample> lumaPrev [[texture(4)]],
                            texture2d<float, access::sample> aiDepth [[texture(5)]],
                            texture2d<float, access::read> cutTex [[texture(6)]],
                            texture2d<float, access::read> blackTex [[texture(7)]],
                            texture2d<float, access::sample> visionFlow [[texture(11)]],
                            texture2d<float, access::write> s0 [[texture(8)]],
                            texture2d<float, access::write> s1 [[texture(9)]],
                            constant float4 &p0 [[buffer(0)]],
                            constant float4 &p1 [[buffer(1)]],
                            constant float4 *hudRects [[buffer(2)]],
                            constant float4 &hudMask [[buffer(3)]],
                            constant float4 &p3 [[buffer(4)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 33u || gid.y >= 25u) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float minRaw = p0.x; float photoCut = p0.y; float edgeTh = p0.z;
    float sumAI = 0.0; float sumP = 0.0; float sumAI2 = 0.0; float sumAIP = 0.0; float sumP2 = 0.0; float cnt = 0.0;
    float mnAI = 1.0; float mxAI = 0.0;
    float cut = cutTex.read(uint2(0u, 0u)).r; float blk = blackTex.read(uint2(0u, 0u)).r;
    if (!(cut > 0.5) && !(blk > 0.5)) {
        uint x0 = gid.x * 16u; uint y0 = gid.y * 16u;
        for (int dy = 0; dy < 16; dy += 2) { for (int dx = 0; dx < 16; dx += 2) {
            uint ix = x0 + uint(dx); uint iy = y0 + uint(dy);
            if (ix >= 518u || iy >= 392u) continue;
            float2 uv = (float2(ix, iy) + 0.5) / float2(518.0, 392.0);
            if (pxTdpHudAt(uv, hudRects, hudMask.x)) continue;
            float rawCf = clamp(rawConfTex.sample(s, uv).g, 0.0, 1.0);
            if (rawCf < minRaw) continue;
            float2 fD; if (p3.x > 0.5) { fD = visionFlow.sample(s, uv).rg * p3.yz; } else { float2 f259 = flowTex.sample(s, uv).rg; fD = f259 * 2.0; }
            float2 pf = float2(ix, iy) + fD;
            if (pf.x < 0.0 || pf.y < 0.0 || pf.x > 517.0 || pf.y > 391.0) continue;
            float2 uv2 = uv + fD / float2(518.0, 392.0);
            float prop = clamp(depthPrev.sample(s, uv2).r, 0.0, 1.0);
            float yc = clamp(lumaCur.sample(s, uv).r, 0.0, 1.0);
            float2 luvPrev = clamp(uv2, float2(0.0), float2(1.0));
            float yp = clamp(lumaPrev.sample(s, luvPrev).r, 0.0, 1.0);
            float photo = exp(-fabs(yc - yp) / 0.06);
            if (photo < photoCut) continue;
            float ed = pxTdpEdgeAt(depthPrev, uv2, prop);
            if (ed > edgeTh) continue;
            float ai = clamp(aiDepth.sample(s, uv).r, 0.0, 1.0);
            if (ai < mnAI) mnAI = ai; if (ai > mxAI) mxAI = ai;
            sumAI += ai; sumP += prop; sumAI2 += ai * ai; sumAIP += ai * prop; sumP2 += prop * prop; cnt += 1.0;
        } }
    }
    if (cnt < 0.5) { mnAI = 0.0; mxAI = 0.0; }
    s0.write(float4(sumAI, sumP, sumAI2, sumAIP), gid);
    s1.write(float4(sumP2, cnt, mnAI, mxAI), gid);
}
kernel void px_dp_tdp_align(texture2d<float, access::read> s0 [[texture(0)]],
                            texture2d<float, access::read> s1 [[texture(1)]],
                            texture2d<float, access::read> cutTex [[texture(2)]],
                            texture2d<float, access::read> blackTex [[texture(3)]],
                            device float *outAB [[buffer(0)]],
                            constant float4 &p [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1u || gid.y >= 1u) return;
    float sumAI = 0.0; float sumP = 0.0; float sumAI2 = 0.0; float sumAIP = 0.0; float sumP2 = 0.0; float n = 0.0;
    float mnAI = 1.0; float mxAI = 0.0; uint tileMask = 0u;
    for (int y = 0; y < 25; ++y) { for (int x = 0; x < 33; ++x) {
        float4 a = s0.read(uint2(uint(x), uint(y)));
        float4 b = s1.read(uint2(uint(x), uint(y)));
        sumAI += a.x; sumP += a.y; sumAI2 += a.z; sumAIP += a.w; sumP2 += b.x; n += b.y;
        if (b.y > 0.5) {
            uint tx = uint((x * 4) / 33); uint ty = uint((y * 4) / 25);
            tileMask |= (1u << (ty * 4u + tx));
            if (b.z < mnAI) mnAI = b.z; if (b.w > mxAI) mxAI = b.w;
        }
    } }
    float alignOn = p.x; float minCorr = p.y; float minN = p.z; float minRange = p.w;
    float cut = cutTex.read(uint2(0u, 0u)).r; float blk = blackTex.read(uint2(0u, 0u)).r;
    int tiles = 0; uint tm = tileMask; for (int i = 0; i < 16; ++i) { if ((tm & 1u) != 0u) tiles += 1; tm >>= 1; }
    float rangeAI = mxAI - mnAI;
    float a = 1.0; float b = 0.0; float valid = 0.0;
    if (alignOn > 0.5 && n >= minN && tiles >= 8 && rangeAI >= minRange && !(cut > 0.5) && !(blk > 0.5)) {
        float mA = sumAI / n; float mP = sumP / n;
        float vA = sumAI2 / n - mA * mA; float vP = sumP2 / n - mP * mP; float cov = sumAIP / n - mA * mP;
        if (vA > 1e-5 && vP > 1e-5) {
            float corr = cov / sqrt(vA * vP);
            a = cov / vA; b = mP - a * mA;
            if (!isfinite(a)) a = 1.0; if (!isfinite(b)) b = 0.0;
            a = clamp(a, 0.75, 1.25); b = clamp(b, -0.2, 0.2);
            if (corr >= minCorr) valid = 1.0;
        }
    }
    if (valid < 0.5) { a = 1.0; b = 0.0; }
    outAB[0] = a; outAB[1] = b; outAB[2] = valid; outAB[3] = n;
}
kernel void px_dp_tdp_prop(texture2d<float, access::sample> depthPrev [[texture(0)]],
                           texture2d<float, access::sample> flowTex [[texture(1)]],
                           texture2d<float, access::sample> rawConfTex [[texture(2)]],
                           texture2d<float, access::sample> confTex [[texture(3)]],
                           texture2d<float, access::sample> lumaCur [[texture(4)]],
                           texture2d<float, access::sample> lumaPrev [[texture(5)]],
                           texture2d<float, access::sample> aiDepth [[texture(6)]],
                           texture2d<float, access::read> cutTex [[texture(7)]],
                           texture2d<float, access::read> blackTex [[texture(8)]],
                           texture2d<float, access::write> dstDepth [[texture(9)]],
                           texture2d<float, access::sample> visionFlow [[texture(11)]],
                           texture2d<float, access::write> dstConf [[texture(10)]],
                           device const float *alignAB [[buffer(0)]],
                           constant float4 &p0 [[buffer(1)]],
                           constant float4 &p1 [[buffer(2)]],
                           constant float4 &p2 [[buffer(3)]],
                           constant float4 &p3 [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 518u || gid.y >= 392u) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(518.0, 392.0);
    float ai = clamp(aiDepth.sample(s, uv).r, 0.0, 1.0);
    float propW = clamp(p0.x, 0.0, 1.0); float minRaw = p0.z; float photoCut = p0.w;
    float edgeProt = p1.x; float maxFlow = p1.y; float haveAI = p1.z; float forceReset = p1.w;
    float edgeTh = p2.w;
    float cut = cutTex.read(uint2(0u, 0u)).r; float blk = blackTex.read(uint2(0u, 0u)).r;
    float a = alignAB[0]; float b = alignAB[1]; float av = alignAB[2];
    float aiAl = clamp(a * ai + b, 0.0, 1.0);
    float prop = clamp(depthPrev.sample(s, uv).r, 0.0, 1.0);
    float pconf = 0.0;
    if (!(cut > 0.5) && !(blk > 0.5) && !(forceReset > 0.5)) {
        float2 fD; if (p3.x > 0.5) { fD = visionFlow.sample(s, uv).rg * p3.yz; } else { float2 f259 = flowTex.sample(s, uv).rg; fD = f259 * 2.0; }
        float2 pf = float2(gid) + fD;
        if (pf.x >= 0.0 && pf.y >= 0.0 && pf.x <= 517.0 && pf.y <= 391.0) {
            float2 uv2 = uv + fD / float2(518.0, 392.0);
            prop = clamp(depthPrev.sample(s, uv2).r, 0.0, 1.0);
            float rawCf = clamp(rawConfTex.sample(s, uv).g, 0.0, 1.0);
            float cfProd = clamp(confTex.sample(s, uv).r, 0.0, 1.0);
            float mag = length(fD) * 0.5;
            float yc = clamp(lumaCur.sample(s, uv).r, 0.0, 1.0);
            float2 luvPrev = clamp(uv2, float2(0.0), float2(1.0));
            float yp = clamp(lumaPrev.sample(s, luvPrev).r, 0.0, 1.0);
            float photo = exp(-fabs(yc - yp) / 0.06);
            float ed = pxTdpEdgeAt(depthPrev, uv2, prop);
            if (rawCf >= minRaw && photo >= photoCut && mag <= maxFlow) {
                pconf = cfProd * photo;
                if (ed > edgeTh) pconf *= (1.0 - clamp(edgeProt, 0.0, 1.0));
                pconf = clamp(pconf, 0.0, 1.0);
            }
        }
    }
    float outD = prop; float outC = pconf;
    if (forceReset > 0.5 || cut > 0.5 || blk > 0.5) { outD = ai; outC = 0.5; }
    else if (haveAI > 0.5) {
        if (av > 0.5) {
            if (pconf > 0.01) { float wP = propW * pconf; outD = wP * prop + (1.0 - wP) * aiAl; outC = max(pconf, 0.5); }
            else { outD = aiAl; outC = 0.45; }
        } else { outD = ai; outC = 0.35; }
    } else {
        if (pconf > 0.3) { outD = prop; outC = pconf; }
        else { outD = ai; outC = 0.25; }
    }
    dstDepth.write(float4(clamp(outD, 0.0, 1.0), 0.0, 0.0, 1.0), gid);
    dstConf.write(float4(clamp(outC, 0.0, 1.0), 0.0, 0.0, 0.0), gid);
}
inline float pxSmoothLayer(float d, float a, float b, float m) {
    float rise = (a <= 0.0) ? 1.0 : smoothstep(a, a + m, d);
    float fall = (b >= 1.0) ? 1.0 : (1.0 - smoothstep(b - m, b, d));
    return rise * fall;
}
inline float pxDepthScale(float d, float farS, float midS, float nearS) {
    float r0 = pxSmoothLayer(d, 0.00, 0.45, 0.12);
    float r1 = pxSmoothLayer(d, 0.25, 0.75, 0.12);
    float r2 = pxSmoothLayer(d, 0.55, 1.00, 0.12);
    float sum = r0 + r1 + r2;
    if (!(sum > 1e-5)) return farS;
    float sc = (r0 * farS + r1 * midS + r2 * nearS) / sum;
    if (!isfinite(sc)) return farS;
    return clamp(sc, min(farS, nearS), max(farS, nearS));
}
kernel void px_dp_layers(texture2d<float, access::sample> src [[texture(0)]],
                         texture2d<float, access::sample> depth [[texture(1)]],
                         texture2d<float, access::write> dst [[texture(2)]],
                         texture2d<float, access::sample> coeff [[texture(3)]],
                         texture2d<float, access::sample> guide [[texture(4)]],
                         texture2d<float, access::sample> black [[texture(5)]],
                         texture2d<float, access::read> anchor [[texture(6)]],
                         constant float4 &p0 [[buffer(0)]],
                         constant float4 &p1 [[buffer(1)]],
                         constant float4 &p2 [[buffer(2)]],
                         constant float4 &p3 [[buffer(3)]],
                         constant float4 *hudRects [[buffer(4)]],
                         constant float4 &p5 [[buffer(5)]],
                         constant float4 &p6 [[buffer(6)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float4 c0 = src.sample(s, uv);
    int hm = int(p5.x + 0.5);
    for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) { dst.write(c0, gid); return; } } }
    if (black.sample(s, float2(0.5, 0.5)).r > 0.5) { dst.write(c0, gid); return; }
    float gOn = p3.x; float pw = max(p3.y, 0.01); float flatK = clamp(p3.z, 0.0, 1.0);
    float d = pxGuideD(depth, coeff, guide, uv, pw, gOn);
    if (d < 0.0) { dst.write(c0, gid); return; }
    float dg = pow(clamp(d, 0.0, 1.0), max(p2.y, 0.05));
    float sc = pxDepthScale(dg, p0.x, p0.y, p0.z);
    float2 tx = float2(2.0 / float(w), 2.0 / float(h));
    float dxl = clamp(depth.sample(s, clamp(uv + float2(tx.x, 0.0), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dxr = clamp(depth.sample(s, clamp(uv - float2(tx.x, 0.0), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dyt = clamp(depth.sample(s, clamp(uv + float2(0.0, tx.y), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float dyb = clamp(depth.sample(s, clamp(uv - float2(0.0, tx.y), float2(0.0), float2(1.0))).r, 0.0, 1.0);
    float g = fabs(dxl - dxr) + fabs(dyt - dyb);
    float thr = max(p1.z, 0.005);
    float E = smoothstep(thr, thr * 2.0, g);
    if (p6.x > 0.5) {
        float2 ag = uv * float2(120.0, 68.0) - float2(0.5, 0.5);
        int2 i0 = int2(floor(ag)); float2 fr = ag - float2(i0);
        float sig = max(p6.y, 0.005); float sLo = p6.z; float sHi = max(p6.w, sLo + 0.001);
        float inv2sig2 = 1.0 / (2.0 * sig * sig);
        float wsum = 0.0; float sw = 0.0; float swr = 0.0;
        for (int ay = 0; ay < 2; ++ay) { for (int ax = 0; ax < 2; ++ax) {
            int2 idx = clamp(i0 + int2(ax, ay), int2(0), int2(119, 67));
            float bw = (ax == 0 ? (1.0 - fr.x) : fr.x) * (ay == 0 ? (1.0 - fr.y) : fr.y);
            float4 an = anchor.read(uint2(idx));
            if (!(an.a > 0.5) || !isfinite(an.r) || an.r <= 0.0 || !isfinite(an.g) || !isfinite(an.b)) continue;
            float cA = 1.0 - smoothstep(sLo, sHi, an.b);
            float ddf = an.g - d;
            float compat = exp(-(ddf * ddf) * inv2sig2);
            float ww = bw * compat * cA;
            sw += ww * an.r; swr += ww * an.g; wsum += ww;
        } }
        if (isfinite(wsum) && wsum > 0.02) {
            float anchorScale = sw / wsum; float rA = swr / wsum;
            float cAt = 1.0 - smoothstep(sLo, sHi, rA);
            float trust = clamp((1.0 - E) * cAt, 0.0, 1.0);
            if (isfinite(anchorScale) && isfinite(trust)) sc = mix(sc, anchorScale, trust);
        }
    }
    float C = 1.0 - clamp(p1.w, 0.0, 1.0) * E;
    float fs = 1.0 + C * (sc - 1.0) * flatK;
    float maxS = max(1.0, max(p0.x, max(p0.y, p0.z)));
    if (!isfinite(fs)) { dst.write(c0, gid); return; }
    fs = clamp(fs, 1.0, maxS);
    float2 pivot = float2(clamp(p1.x, 0.0, 1.0), clamp(p1.y, 0.0, 1.0));
    float2 sp = pivot + (uv - pivot) / max(fs, 0.5);
    if (!(sp.x >= 0.0 && sp.x <= 1.0 && sp.y >= 0.0 && sp.y <= 1.0)) { dst.write(c0, gid); return; }
    float4 outc = src.sample(s, sp);
    float amtC = clamp(p3.w, 0.0, 0.08);
    if (amtC > 0.0005) {
        float2 ct = float2(1.0 / 518.0, 1.0 / 392.0);
        float dL = clamp(depth.sample(s, clamp(uv - float2(ct.x, 0.0), float2(0.0), float2(1.0))).r, 0.0, 1.0);
        float dR = clamp(depth.sample(s, clamp(uv + float2(ct.x, 0.0), float2(0.0), float2(1.0))).r, 0.0, 1.0);
        float dU = clamp(depth.sample(s, clamp(uv - float2(0.0, ct.y), float2(0.0), float2(1.0))).r, 0.0, 1.0);
        float dD = clamp(depth.sample(s, clamp(uv + float2(0.0, ct.y), float2(0.0), float2(1.0))).r, 0.0, 1.0);
        float dUL = clamp(depth.sample(s, clamp(uv - ct, float2(0.0), float2(1.0))).r, 0.0, 1.0);
        float dUR = clamp(depth.sample(s, clamp(uv + float2(ct.x, -ct.y), float2(0.0), float2(1.0))).r, 0.0, 1.0);
        float dDL = clamp(depth.sample(s, clamp(uv + float2(-ct.x, ct.y), float2(0.0), float2(1.0))).r, 0.0, 1.0);
        float dDR = clamp(depth.sample(s, clamp(uv + ct, float2(0.0), float2(1.0))).r, 0.0, 1.0);
        float dMaxN = max(max(max(dL, dR), max(dU, dD)), max(max(dUL, dUR), max(dDL, dDR)));
        float halo = max(0.0, dMaxN - d);
        float edgeS = smoothstep(0.08, 0.16, g);
        float haloGate = smoothstep(0.04, 0.12, halo);
        float shadow = min(0.08, amtC * haloGate * (1.0 - 0.5 * edgeS));
        outc.rgb *= (1.0 - shadow);
    }
    dst.write(outc, gid);
}
kernel void px_dp_cut(texture2d<float, access::read> conf [[texture(0)]],
                      texture2d<float, access::read> sadT [[texture(1)]],
                      texture2d<float, access::write> cut [[texture(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1 || gid.y >= 1) return;
    int valid = 0; float sumSad = 0.0; int n = 33 * 25;
    for (int y = 0; y < 25; ++y) { for (int x = 0; x < 33; ++x) {
        float2 sv = sadT.read(uint2(x, y)).rg; float c = sv.g; float s = sv.r;
        if (c > 0.5 && s < 1.0) valid += 1;
        sumSad += s;
    } }
    float frac = float(valid) / float(n); float meanSad = sumSad / float(n);
    float isCut = (frac < 0.20 && meanSad > 0.12) ? 1.0 : 0.0;
    cut.write(float4(isCut, 0.0, 0.0, 1.0), uint2(0, 0));
}
kernel void px_dp_luma_stats(texture2d<float, access::read> luma [[texture(0)]],
                             texture2d<float, access::write> partial [[texture(1)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 64) return;
    int total = 259 * 196; int per = (total + 63) / 64;
    int start = int(gid.x) * per; int endIdx = min(start + per, total);
    float sum = 0.0; float black = 0.0;
    for (int i = start; i < endIdx; ++i) { int x = i % 259; int y = i / 259; float v = luma.read(uint2(x, y)).r; sum += v; if (v * 255.0 <= 2.5) black += 1.0; }
    partial.write(float4(sum, black, 0.0, 0.0), uint2(gid.x, 0));
}
kernel void px_dp_black_update(texture2d<float, access::read> partial [[texture(0)]],
                               texture2d<float, access::read> meanPrev [[texture(1)]],
                               texture2d<float, access::write> meanCur [[texture(2)]],
                               texture2d<float, access::write> blackOut [[texture(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1 || gid.y >= 1) return;
    float sum = 0.0; float bcnt = 0.0;
    for (int i = 0; i < 64; ++i) { float4 pv = partial.read(uint2(i, 0)); sum += pv.r; bcnt += pv.g; }
    float total = float(259 * 196);
    float mean = sum / total; float frac = bcnt / total;
    float4 pv4 = meanPrev.read(uint2(0, 0));
    bool candNow = (mean <= 0.003 && frac >= 0.999);
    bool candPrev = (pv4.x <= 0.003 && pv4.y >= 0.999);
    float isBlack = pv4.z > 0.5 ? 1.0 : 0.0;
    if (candNow && candPrev) isBlack = 1.0; else if (!candNow && !candPrev) isBlack = 0.0;
    meanCur.write(float4(mean, frac, isBlack, 1.0), uint2(0, 0));
    blackOut.write(float4(isBlack, 0.0, 0.0, 1.0), uint2(0, 0));
}
kernel void px_dp_telemetry(texture2d<float, access::read> conf [[texture(0)]],
                            texture2d<float, access::read> sadT [[texture(1)]],
                            texture2d<float, access::sample> cutTex [[texture(2)]],
                            texture2d<float, access::write> telem [[texture(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1 || gid.y >= 1) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float sumCf = 0.0; float sumSad = 0.0; int valid = 0; int n = 33 * 25;
    for (int y = 0; y < 25; ++y) { for (int x = 0; x < 33; ++x) {
        float2 sv = sadT.read(uint2(x, y)).rg; float c = sv.g; float sd = sv.r;
        sumCf += c; sumSad += sd; if (c > 0.5 && sd < 1.0) valid += 1;
    } }
    float cut = cutTex.sample(s, float2(0.5, 0.5)).r;
    telem.write(float4(sumCf / float(n), float(valid) / float(n), sumSad / float(n), cut > 0.5 ? 1.0 : 0.0), uint2(0, 0));
}
kernel void px_dp_struct_telemetry(texture2d<float, access::read> sadT [[texture(0)]],
                                   texture2d<float, access::read> structT [[texture(1)]],
                                   texture2d<float, access::write> outAll [[texture(2)]],
                                   texture2d<float, access::write> outFlow [[texture(3)]],
                                   constant float4 &tp [[buffer(0)]],
                                   constant float4 &tp2 [[buffer(1)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1 || gid.y >= 1) return;
    float tLo = tp.x; float tHi = max(tp.y, tLo + 1e-6); float jLo = tp.z; float jHi = max(tp.w, jLo + 1e-9);
    float hasFlow = tp2.x;
    float aT = 0.0; float aJ = 0.0; float aCT = 0.0; float aCJ = 0.0; int nA = 0;
    float fT = 0.0; float fJ = 0.0; int nF = 0;
    for (int y = 0; y < 25; ++y) { for (int x = 0; x < 33; ++x) {
        float2 st = structT.read(uint2(x, y)).rg;
        bool sv = isfinite(st.x) && isfinite(st.y) && st.x >= 0.0 && st.y >= 0.0;
        if (!sv) continue;
        float CT = smoothstep(tLo, tHi, st.x); float CJ = smoothstep(jLo, jHi, st.y);
        aT += st.x; aJ += st.y; aCT += CT; aCJ += CJ; nA += 1;
        if (hasFlow > 0.5) {
            float2 sd = sadT.read(uint2(x, y)).rg;
            if (sd.g > 0.5 && sd.r < 1.0) { fT += st.x; fJ += st.y; nF += 1; }
        }
    } }
    float invA = nA > 0 ? 1.0 / float(nA) : 0.0;
    float invF = nF > 0 ? 1.0 / float(nF) : 0.0;
    outAll.write(float4(aT * invA, aJ * invA, aCT * invA, aCJ * invA), uint2(0, 0));
    outFlow.write(float4(fT * invF, fJ * invF, 0.0, 0.0), uint2(0, 0));
}
kernel void px_dp_build_anchors(texture2d<float, access::read> depthLow [[texture(0)]],
                                texture2d<float, access::write> anchorT [[texture(1)]],
                                constant float4 &ap [[buffer(0)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 120 || gid.y >= 68) return;
    float2 centerLow = (float2(gid) + 0.5) * float2(518.0 / 120.0, 392.0 / 68.0) - 0.5;
    int2 center = int2(round(centerLow));
    float values[25]; int cnt = 0;
    for (int y = -2; y <= 2; ++y) { for (int x = -2; x <= 2; ++x) {
        int2 p = center + int2(x, y);
        if (p.x < 0 || p.y < 0 || p.x >= 518 || p.y >= 392) continue;
        float dv = depthLow.read(uint2(p)).r;
        if (isfinite(dv) && dv >= 0.0 && dv <= 1.0) { if (cnt < 25) { values[cnt] = dv; cnt += 1; } }
    } }
    if (cnt < 13) { anchorT.write(float4(-1.0, 1.0, 0.0, 0.0), gid); return; }
    for (int i = 1; i < cnt; ++i) { float vv = values[i]; int j = i - 1; while (j >= 0 && values[j] > vv) { values[j + 1] = values[j]; j -= 1; } values[j + 1] = vv; }
    float med = values[cnt / 2];
    float p10 = values[int(floor(float(cnt - 1) * 0.10))];
    float p90 = values[int(floor(float(cnt - 1) * 0.90))];
    float dgA = pow(clamp(med, 0.0, 1.0), max(ap.w, 0.05));
    float aScale = pxDepthScale(dgA, ap.x, ap.y, ap.z);
    if (!isfinite(aScale) || !isfinite(med)) { anchorT.write(float4(-1.0, 1.0, 0.0, 0.0), gid); return; }
    anchorT.write(float4(clamp(aScale, 0.5, 4.0), med, p90 - p10, 1.0), gid);
}
kernel void px_dp_anchor_stats(texture2d<float, access::read> anchorT [[texture(0)]],
                               texture2d<float, access::write> outT [[texture(1)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1 || gid.y >= 1) return;
    float valid = 0.0; float sumSpread = 0.0;
    for (int y = 0; y < 68; ++y) { for (int x = 0; x < 120; ++x) {
        float4 an = anchorT.read(uint2(x, y));
        if (an.a > 0.5 && isfinite(an.r) && an.r > 0.0) { valid += 1.0; sumSpread += an.b; }
    } }
    float nA = float(120 * 68);
    outT.write(float4(valid / nA, valid > 0.5 ? sumSpread / valid : 0.0, 0.0, 1.0), uint2(0, 0));
}
struct PXMeshVert { float2 uv; float depth; float z; float4 clip; };
struct PXMeshVOut { float4 pos [[position]]; float2 uv; };
inline float pxGuideDVert(texture2d<float, access::sample> dLow, texture2d<float, access::sample> coeff, texture2d<float, access::sample> guide, float2 uv, float pw, float gOn) {
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float d = dLow.sample(s, uv, level(0.0)).r;
    if (!isfinite(d)) return -1.0;
    d = clamp(d, 0.0, 1.0);
    if (gOn > 0.5) {
        float2 ab = coeff.sample(s, uv, level(0.0)).rg;
        float3 c = guide.sample(s, uv, level(0.0)).rgb;
        float Yl = dot(c, float3(0.2126, 0.7152, 0.0722));
        float Yn = clamp(Yl / max(pw, 0.01), 0.0, 16.0);
        if (!isfinite(Yn)) Yn = 0.0;
        float Y8 = log2(1.0 + Yn) / log2(17.0);
        float q = ab.x * Y8 + ab.y;
        if (isfinite(q)) d = clamp(q, 0.0, 1.0);
    }
    return d;
}
kernel void px_dp_mesh_vertices(texture2d<float, access::sample> depth [[texture(0)]],
                                texture2d<float, access::sample> coeff [[texture(1)]],
                                texture2d<float, access::sample> guide [[texture(2)]],
                                device PXMeshVert *verts [[buffer(0)]],
                                constant float4 &p0 [[buffer(1)]],
                                constant float4 &p1 [[buffer(2)]],
                                constant float4 &p2 [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint gw = uint(max(p1.x, 2.0)); uint gh = uint(max(p1.y, 2.0));
    if (gid.x >= gw || gid.y >= gh) return;
    uint vid = gid.y * gw + gid.x;
    float2 uv = float2(float(gid.x) / float(gw - 1u), float(gid.y) / float(gh - 1u));
    float2 px = uv * float2(1920.0, 1080.0);
    float d = pxGuideDVert(depth, coeff, guide, uv, p0.y, p0.z);
    PXMeshVert v; v.uv = uv; v.depth = d; v.z = 1.0; v.clip = float4(0.0, 0.0, 1.0, 1.0);
    if (d >= 0.0 && isfinite(d)) {
        float dcl = clamp(d, 0.0, 1.0);
        float k = max(p0.w, 1.01);
        float Z = 1.0 / (1.0 + dcl * (k - 1.0));
        float disparity = clamp((1.0 / Z - 1.0) / (k - 1.0), 0.0, 1.0);
        if (p2.x > 0.5) disparity = smoothstep(0.25, 0.90, dcl);
        float xp = px.x - p0.x * disparity;
        float yp = px.y;
        float xNdc = 2.0 * xp / 1920.0 - 1.0;
        float yNdc = 1.0 - 2.0 * yp / 1080.0;
        float zNdc = (Z - 0.5) / 0.5;
        v.z = Z;
        v.clip = float4(xNdc * Z, yNdc * Z, zNdc * Z, Z);
        if (isfinite(v.clip.x) && isfinite(v.clip.y) && isfinite(v.clip.z) && isfinite(v.clip.w) && v.clip.w > 1e-4) { v.depth = dcl; }
        else { v.depth = -1.0; v.clip = float4(0.0, 0.0, 1.0, 1.0); }
    }
    verts[vid] = v;
}
kernel void px_dp_mesh_indices(const device PXMeshVert *verts [[buffer(0)]],
                               device uint *idx [[buffer(1)]],
                               constant float4 &p0 [[buffer(2)]],
                               constant float4 &p1 [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint gw = uint(max(p1.x, 2.0)); uint gh = uint(max(p1.y, 2.0));
    if (gid.x + 1u >= gw || gid.y + 1u >= gh) return;
    uint a = gid.y * gw + gid.x; uint b = a + 1u; uint c = a + gw; uint d = c + 1u;
    float da = verts[a].depth; float db = verts[b].depth; float dc = verts[c].depth; float dd = verts[d].depth;
    float cut = p0.x;
    bool v1 = isfinite(da) && isfinite(db) && isfinite(dc) && da >= 0.0 && db >= 0.0 && dc >= 0.0 && da <= 1.0 && db <= 1.0 && dc <= 1.0;
    if (v1) { float m = max(max(fabs(da - db), fabs(da - dc)), fabs(db - dc)); v1 = m <= cut; }
    bool v2 = isfinite(db) && isfinite(dc) && isfinite(dd) && db >= 0.0 && dc >= 0.0 && dd >= 0.0 && db <= 1.0 && dc <= 1.0 && dd <= 1.0;
    if (v2) { float m = max(max(fabs(db - dc), fabs(db - dd)), fabs(dc - dd)); v2 = m <= cut; }
    uint base = (gid.y * (gw - 1u) + gid.x) * 6u;
    idx[base + 0] = a; idx[base + 1] = v1 ? c : a; idx[base + 2] = v1 ? b : a;
    idx[base + 3] = b; idx[base + 4] = v2 ? c : b; idx[base + 5] = v2 ? d : b;
}
kernel void px_head3d_prep(texture2d<float, access::sample> depth [[texture(0)]],
                           device float *stats [[buffer(0)]],
                           device float4 *lvl [[buffer(1)]],
                           constant float4 &p0 [[buffer(2)]],
                           constant float4 &p1 [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint gw = uint(max(p0.x, 2.0)); uint gh = uint(max(p0.y, 2.0));
    if (gid.x >= gw || gid.y >= gh) return;
    uint vid = gid.y * gw + gid.x;
    float2 uv = float2(float(gid.x) / float(gw - 1u), float(gid.y) / float(gh - 1u));
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    bool smQ = (stats[10] > 0.0 || stats[11] > 0.0);
    float q05 = smQ ? stats[10] : stats[8];
    float q95 = smQ ? stats[11] : stats[9];
    float d = depth.sample(s, uv, level(0.0)).r;
    if (!isfinite(d)) { lvl[vid] = float4(0.0, 0.0, 0.0, 0.0); return; }
    float span = max(q95 - q05, 0.05);
    float stepx = 1.0 / float(gw - 1u); float stepy = 1.0 / float(gh - 1u);
    float dMin = d; float dMax = d; float dAcc = d; float dCnt = 1.0;
    for (int j = -1; j <= 1; ++j) { for (int i = -1; i <= 1; ++i) {
        if (i == 0 && j == 0) continue;
        float2 u2 = clamp(uv + float2(float(i) * stepx, float(j) * stepy), float2(0.0), float2(1.0));
        float dn = depth.sample(s, u2, level(0.0)).r;
        if (!isfinite(dn)) dn = d;
        dMin = min(dMin, dn); dMax = max(dMax, dn);
        if (fabs(dn - d) <= 0.025) { dAcc += dn; dCnt += 1.0; }
    } }
    float dRange = dMax - dMin;
    float dFilt = dAcc / dCnt;
    float dNraw = clamp((dFilt - q05) / span, 0.0, 1.0);
    float edgeThr = max(p0.z, 0.001);
    float edgeGate = 1.0 - clamp(p0.w, 0.0, 1.0) * smoothstep(edgeThr, edgeThr * 2.0, dRange);
    float reset = stats[12];
    float4 prev = lvl[vid];
    bool havePrev = prev.z > 0.5;
    float alpha = clamp(p1.x, 0.02, 0.75);
    float dead = max(p1.y, 0.0);
    float dN = dNraw;
    if (havePrev && reset < 0.5) { dN = (fabs(dNraw - prev.x) < dead) ? prev.x : (prev.x * (1.0 - alpha) + dNraw * alpha); }
    lvl[vid] = float4(clamp(dN, 0.0, 1.0), edgeGate, 1.0, 0.0);
}
kernel void px_head3d_vertices2(const device float4 *lvl [[buffer(0)]],
                                device PXMeshVert *verts [[buffer(1)]],
                                constant float4 &p0 [[buffer(2)]],
                                constant float4 &p1 [[buffer(3)]],
                                constant float4 &p2 [[buffer(4)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint gw = uint(max(p1.z, 2.0)); uint gh = uint(max(p1.w, 2.0));
    if (gid.x >= gw || gid.y >= gh) return;
    uint vid = gid.y * gw + gid.x;
    float2 uv = float2(float(gid.x) / float(gw - 1u), float(gid.y) / float(gh - 1u));
    float4 lv = lvl[vid];
    float dN = clamp(lv.x, 0.0, 1.0);
    float edgeGate = clamp(lv.y, 0.0, 1.0);
    float zFar = p2.y; float zNear = p2.x;
    float z = mix(zFar, zNear, dN) * edgeGate;
    float W = p1.x; float H = p1.y; float D = max(p0.z, 100.0);
    float sx = (uv.x - 0.5) * W; float sy = (0.5 - uv.y) * H;
    float3 P = float3(sx * (1.0 - z / D), sy * (1.0 - z / D), z);
    float t = D / max(D - z, 10.0);
    float2 scr = float2(p0.x + t * (P.x - p0.x), p0.y + t * (P.y - p0.y));
    float2 ndc = float2(2.0 * scr.x / W, 2.0 * scr.y / H);
    float camDist = max(D - z, 10.0);
    float z01 = clamp((camDist - 50.0) / (1500.0 - 50.0), 0.0, 1.0);
    PXMeshVert v; v.uv = uv; v.depth = dN; v.z = camDist; v.clip = float4(ndc.x * camDist, ndc.y * camDist, z01 * camDist, camDist);
    if (!(isfinite(v.clip.x) && isfinite(v.clip.y) && isfinite(v.clip.z) && isfinite(v.clip.w) && v.clip.w > 1e-3)) { v.depth = -1.0; v.clip = float4(0.0, 0.0, 1.0, 1.0); }
    verts[vid] = v;
}
kernel void px_head3d_vertices(texture2d<float, access::sample> depth [[texture(0)]],
                                device PXMeshVert *verts [[buffer(0)]],
                                device float *stats [[buffer(1)]],
                                constant float4 &p0 [[buffer(2)]],
                                constant float4 &p1 [[buffer(3)]],
                                constant float4 &p2 [[buffer(4)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint gw = uint(max(p1.z, 2.0)); uint gh = uint(max(p1.w, 2.0));
    if (gid.x >= gw || gid.y >= gh) return;
    uint vid = gid.y * gw + gid.x;
    float2 uv = float2(float(gid.x) / float(gw - 1u), float(gid.y) / float(gh - 1u));
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    bool smQ = (stats[10] > 0.0 || stats[11] > 0.0);
    float q05 = smQ ? stats[10] : stats[8];
    float q95 = smQ ? stats[11] : stats[9];
    float d = depth.sample(s, uv, level(0.0)).r;
    if (!isfinite(d)) { PXMeshVert v; v.uv = uv; v.depth = -1.0; v.z = 1.0; v.clip = float4(0.0, 0.0, 1.0, 1.0); verts[vid] = v; return; }
    float span = max(q95 - q05, 0.05);
    float stepx = 1.0 / float(gw - 1u); float stepy = 1.0 / float(gh - 1u);
    float dMin = d; float dMax = d; float dSum = d;
    for (int j = -1; j <= 1; ++j) { for (int i = -1; i <= 1; ++i) {
        if (i == 0 && j == 0) continue;
        float2 u2 = clamp(uv + float2(float(i) * stepx, float(j) * stepy), float2(0.0), float2(1.0));
        float dn = depth.sample(s, u2, level(0.0)).r;
        if (!isfinite(dn)) dn = d;
        dMin = min(dMin, dn); dMax = max(dMax, dn); dSum += dn;
    } }
    float dRange = dMax - dMin;
    float dNraw = clamp((d - q05) / span, 0.0, 1.0);
    float dN = dNraw;
    float edgeThr = max(p2.z, 0.001);
    float edgeGate = 1.0 - clamp(p2.w, 0.0, 1.0) * smoothstep(edgeThr, edgeThr * 2.0, dRange);
    float zFar = p2.y; float zNear = p2.x;
    float z = mix(zFar, zNear, dN) * edgeGate;
    float W = p1.x; float H = p1.y; float D = max(p0.z, 100.0);
    float sx = (uv.x - 0.5) * W; float sy = (0.5 - uv.y) * H;
    float3 P = float3(sx * (1.0 - z / D), sy * (1.0 - z / D), z);
    float t = D / max(D - z, 10.0);
    float2 scr = float2(p0.x + t * (P.x - p0.x), p0.y + t * (P.y - p0.y));
    float2 ndc = float2(2.0 * scr.x / W, 2.0 * scr.y / H);
    float camDist = max(D - z, 10.0);
    float z01 = clamp((camDist - 50.0) / (1500.0 - 50.0), 0.0, 1.0);
    PXMeshVert v; v.uv = uv; v.depth = dNraw; v.z = camDist; v.clip = float4(ndc.x * camDist, ndc.y * camDist, z01 * camDist, camDist);
    if (!(isfinite(v.clip.x) && isfinite(v.clip.y) && isfinite(v.clip.z) && isfinite(v.clip.w) && v.clip.w > 1e-3)) { v.depth = -1.0; v.clip = float4(0.0, 0.0, 1.0, 1.0); }
    verts[vid] = v;
}
kernel void px_head3d_indices(const device PXMeshVert *verts [[buffer(0)]],
                              device uint *idx [[buffer(1)]],
                              constant float4 &p0 [[buffer(2)]],
                              constant float4 &p1 [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint gw = uint(max(p1.z, 2.0)); uint gh = uint(max(p1.w, 2.0));
    if (gid.x + 1u >= gw || gid.y + 1u >= gh) return;
    uint a = gid.y * gw + gid.x; uint b = a + 1u; uint c = a + gw; uint d = c + 1u;
    float da = verts[a].depth; float db = verts[b].depth; float dc = verts[c].depth; float dd = verts[d].depth;
    float thr = p0.x;
    bool discardOn = p0.y > 0.5;
    bool okA = da >= 0.0 && db >= 0.0 && dc >= 0.0 && dd >= 0.0;
    if (!okA) { uint base = (gid.y * (gw - 1u) + gid.x) * 6u; idx[base] = a; idx[base+1] = a; idx[base+2] = a; idx[base+3] = a; idx[base+4] = a; idx[base+5] = a; return; }
    float dA = fabs(da - dd); float dB = fabs(db - dc);
    uint t1a; uint t1b; uint t1c; uint t2a; uint t2b; uint t2c;
    bool v1; bool v2;
    if (dA <= dB) {
        t1a = a; t1b = c; t1c = d; t2a = a; t2b = d; t2c = b;
        v1 = (fabs(da - dc) <= thr) && (fabs(dc - dd) <= thr) && (fabs(dd - da) <= thr);
        v2 = (fabs(da - dd) <= thr) && (fabs(dd - db) <= thr) && (fabs(db - da) <= thr);
    } else {
        t1a = a; t1b = c; t1c = b; t2a = b; t2b = c; t2c = d;
        v1 = (fabs(da - dc) <= thr) && (fabs(dc - db) <= thr) && (fabs(db - da) <= thr);
        v2 = (fabs(db - dc) <= thr) && (fabs(dc - dd) <= thr) && (fabs(dd - db) <= thr);
    }
    if (!discardOn) { v1 = true; v2 = true; }
    uint base = (gid.y * (gw - 1u) + gid.x) * 6u;
    idx[base + 0] = t1a; idx[base + 1] = v1 ? t1b : t1a; idx[base + 2] = v1 ? t1c : t1a;
    idx[base + 3] = t2a; idx[base + 4] = v2 ? t2b : t2a; idx[base + 5] = v2 ? t2c : t2a;
}
vertex PXMeshVOut px_dp_mesh_vertex(const device PXMeshVert *verts [[buffer(0)]], uint vid [[vertex_id]]) {
    PXMeshVert v = verts[vid];
    PXMeshVOut o; o.pos = v.clip; o.uv = v.uv;
    return o;
}
fragment float4 px_dp_mesh_fragment(PXMeshVOut in [[stage_in]],
                                    texture2d<float> source [[texture(0)]],
                                    constant float4 *hudRects [[buffer(0)]],
                                    constant float4 &hudMask [[buffer(1)]]) {
    float2 suv = in.pos.xy / float2(1920.0, 1080.0);
    int hm = int(hudMask.x + 0.5);
    for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (suv.x >= r.x && suv.x <= r.z && suv.y >= r.y && suv.y <= r.w) discard_fragment(); } }
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    return source.sample(s, clamp(in.uv, float2(0.0), float2(1.0)), level(0.0));
}
kernel void px_dp_guide_full(texture2d<float, access::sample> depthLow [[texture(0)]],
                             texture2d<float, access::sample> coeff [[texture(1)]],
                             texture2d<float, access::sample> guide [[texture(2)]],
                             texture2d<float, access::write> depthFull [[texture(3)]],
                             texture2d<float, access::write> validFull [[texture(4)]],
                             constant float4 &p [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960 || gid.y >= 540) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
    float d = depthLow.sample(s, uv, level(0.0)).r;
    if (!isfinite(d)) { depthFull.write(float4(-1.0, 0.0, 0.0, 1.0), gid); validFull.write(float4(0.0, 0.0, 0.0, 1.0), gid); return; }
    d = clamp(d, 0.0, 1.0);
    if (p.x > 0.5) {
        float2 ab = coeff.sample(s, uv, level(0.0)).rg;
        float3 c = guide.sample(s, uv, level(0.0)).rgb;
        float Yl = dot(c, float3(0.2126, 0.7152, 0.0722));
        float Yn = clamp(Yl / max(p.y, 0.01), 0.0, 16.0);
        if (!isfinite(Yn)) Yn = 0.0;
        float Y8 = log2(1.0 + Yn) / log2(17.0);
        float q = ab.x * Y8 + ab.y;
        if (isfinite(q)) d = clamp(q, 0.0, 1.0);
    }
    depthFull.write(float4(d, 0.0, 0.0, 1.0), gid);
    validFull.write(float4(1.0, 0.0, 0.0, 1.0), gid);
}
kernel void px_dp_fill_mask(texture2d<float, access::read> depthFull [[texture(0)]],
                            texture2d<float, access::read> validFull [[texture(1)]],
                            texture2d<float, access::write> maskRaw [[texture(2)]],
                            constant float4 &p [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960 || gid.y >= 540) return;
    int rmask = int(p.x + 0.5); if (rmask < 1) rmask = 1; if (rmask > 12) rmask = 12;
    float lo = p.y;
    if (validFull.read(gid).r < 0.5) { maskRaw.write(float4(0.0, 0.0, 0.0, 1.0), gid); return; }
    float dp = clamp(depthFull.read(gid).r, 0.0, 1.0);
    float maxDelta = 0.0;
    for (int k = 1; k <= rmask; ++k) {
        uint qx = gid.x + uint(k);
        if (qx >= 960u) break;
        if (validFull.read(uint2(qx, gid.y)).r < 0.5) continue;
        float dq = clamp(depthFull.read(uint2(qx, gid.y)).r, 0.0, 1.0);
        float delta = dp - dq;
        if (delta > maxDelta) maxDelta = delta;
    }
    maskRaw.write(float4(maxDelta > lo ? 1.0 : 0.0, 0.0, 0.0, 1.0), gid);
}
kernel void px_dp_fill_dilate(texture2d<float, access::read> maskRaw [[texture(0)]],
                              texture2d<float, access::write> maskDil [[texture(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960 || gid.y >= 540) return;
    float m = 0.0;
    for (int dy = -1; dy <= 1; ++dy) { for (int dx = -1; dx <= 1; ++dx) {
        int2 q = clamp(int2(gid) + int2(dx, dy), int2(0), int2(959, 539));
        m = max(m, maskRaw.read(uint2(q)).r);
    } }
    maskDil.write(float4(m > 0.5 ? 1.0 : 0.0, 0.0, 0.0, 1.0), gid);
}
kernel void px_dp_bg_fill(texture2d<float, access::sample> srcOrig [[texture(0)]],
                          texture2d<float, access::sample> depthFull [[texture(1)]],
                          texture2d<float, access::sample> validFull [[texture(2)]],
                          texture2d<float, access::sample> maskDil [[texture(3)]],
                          texture2d<float, access::write> outT [[texture(4)]],
                          constant float4 *hudRects [[buffer(0)]],
                          constant float4 &hudMask [[buffer(1)]],
                          constant float4 &fp [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1920 || gid.y >= 1080) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    constexpr sampler nst(coord::normalized, filter::nearest, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(1920.0, 1080.0);
    int hm = int(hudMask.x + 0.5);
    for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) { outT.write(srcOrig.sample(lin, uv, level(0.0)), gid); return; } } }
    float4 orig = srcOrig.sample(lin, uv, level(0.0));
    if (validFull.sample(nst, uv, level(0.0)).r < 0.5) { outT.write(orig, gid); return; }
    float dP = clamp(depthFull.sample(lin, uv, level(0.0)).r, 0.0, 1.0);
    if (fp.w > 0.5 && maskDil.sample(nst, uv, level(0.0)).r < 0.5) { outT.write(orig, gid); return; }
    int R = int(fp.x + 0.5); if (R < 1) R = 1; if (R > 24) R = 24;
    float lo = fp.y; float hi = max(fp.z, lo + 1e-5);
    int bestK = 0; float bestScore = 0.0;
    for (int k = 1; k <= R; ++k) {
        int qx = int(gid.x) + k;
        if (qx >= 1920) break;
        float2 quv = (float2(float(qx), float(gid.y)) + 0.5) / float2(1920.0, 1080.0);
        bool qHud = false;
        for (int h2 = 0; h2 < 4; ++h2) { if (((hm >> h2) & 1) != 0) { float4 r = hudRects[h2]; if (quv.x >= r.x && quv.x <= r.z && quv.y >= r.y && quv.y <= r.w) { qHud = true; break; } } }
        if (qHud) continue;
        if (validFull.sample(nst, quv, level(0.0)).r < 0.5) continue;
        float dQ = clamp(depthFull.sample(lin, quv, level(0.0)).r, 0.0, 1.0);
        float delta = dP - dQ;
        if (delta <= lo) continue;
        float edge = smoothstep(lo, hi, delta);
        float score = edge / float(k);
        if (score > bestScore) { bestScore = score; bestK = k; }
        if (bestScore >= 1.0 / float(k + 1)) break;
    }
    if (bestK > 0) {
        float2 quv = (float2(float(int(gid.x) + bestK), float(gid.y)) + 0.5) / float2(1920.0, 1080.0);
        outT.write(srcOrig.sample(lin, quv, level(0.0)), gid);
    } else {
        outT.write(orig, gid);
    }
}
inline bool oldrDepthValid(float d) { return isfinite(d) && d >= 0.0 && d <= 1.0; }
inline float oldrEAWDepth(texture2d<float, access::read> depthFull, texture2d<uint, access::read> layerID, float x, uint y, uint L) {
    float fl = floor(x); int x0 = int(fl); float fx = x - fl; int x1 = x0 + 1;
    if (fx < 0.001 || fx > 0.999) {
        int xn = (fx < 0.001) ? x0 : x1;
        if (xn >= 0 && xn <= 959) {
            float d = depthFull.read(uint2(uint(xn), y)).r;
            if (oldrDepthValid(d) && layerID.read(uint2(uint(xn), y)).r == L) return d;
        }
        return -1.0;
    }
    float sum = 0.0; float wsum = 0.0;
    if (x0 >= 0 && x0 <= 959) {
        float d = depthFull.read(uint2(uint(x0), y)).r;
        if (oldrDepthValid(d) && layerID.read(uint2(uint(x0), y)).r == L) { float w = 1.0 - fx; sum += w * d; wsum += w; }
    }
    if (x1 >= 0 && x1 <= 959) {
        float d = depthFull.read(uint2(uint(x1), y)).r;
        if (oldrDepthValid(d) && layerID.read(uint2(uint(x1), y)).r == L) { float w = fx; sum += w * d; wsum += w; }
    }
    if (wsum >= 0.25) return sum / wsum;
    int xn = clamp(int(floor(x + 0.5)), 0, 959);
    float dn = depthFull.read(uint2(uint(xn), y)).r;
    if (oldrDepthValid(dn) && layerID.read(uint2(uint(xn), y)).r == L) return dn;
    return -1.0;
}
struct OLDRCand { bool valid; bool isBase; uint layer; float d; float x; float res; };
kernel void px_dp_oldr_hist_clear(device atomic_uint *hist [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid < 64u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
}
kernel void px_dp_oldr_hist(texture2d<float, access::read> depthLow [[texture(0)]],
                            device atomic_uint *hist [[buffer(0)]],
                            constant float4 *hudRects [[buffer(1)]],
                            constant float4 &hudMask [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint lh[64];
    if (tid < 64u) atomic_store_explicit(&lh[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid.x < 518u && gid.y < 392u) {
        float d = depthLow.read(gid).r;
        bool ok = isfinite(d) && d >= 0.0 && d <= 1.0;
        if (ok) {
            float2 uv = (float2(gid) + 0.5) / float2(518.0, 392.0);
            int hm = int(hudMask.x + 0.5);
            for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) { ok = false; break; } } }
        }
        if (ok) {
            uint bin = min(uint(d * 64.0), 63u);
            atomic_fetch_add_explicit(&lh[bin], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        uint c = atomic_load_explicit(&lh[tid], memory_order_relaxed);
        if (c > 0u) atomic_fetch_add_explicit(&hist[tid], c, memory_order_relaxed);
    }
}
kernel void px_dp_oldr_thresh(device atomic_uint *histIn [[buffer(0)]],
                              device float *th [[buffer(1)]],
                              constant float4 &p0 [[buffer(2)]],
                              constant float4 &p1 [[buffer(3)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= 1u) return;
    float hist[64]; float N = 0.0;
    for (int i = 0; i < 64; ++i) { hist[i] = float(atomic_load_explicit(&histIn[i], memory_order_relaxed)); N += hist[i]; }
    float totalPix = float(518 * 392);
    float validRatio = N / totalPix;
    float prevT = th[0]; float prevInit = th[6];
    float q = 0.0; float q10 = 0.0; float q90 = 0.0;
    if (N >= 1.0) {
        for (int ti = 0; ti < 3; ++ti) {
            float tq = (ti == 0) ? p0.x : ((ti == 1) ? 0.10 : 0.90);
            float target = clamp(tq, 0.0, 1.0) * (N - 1.0);
            float cum = 0.0; float res = 1.0; bool found = false;
            for (int b = 0; b < 64; ++b) {
                float hb = hist[b];
                if (hb <= 0.0) continue;
                if (cum + hb > target) { float alpha = (target - cum) / hb; res = (float(b) + clamp(alpha, 0.0, 1.0)) / 64.0; found = true; break; }
                cum += hb;
            }
            if (ti == 0) q = res; else if (ti == 1) q10 = res; else q90 = res;
        }
    }
    float span = q90 - q10;
    uint enabled = 1u; uint reason = 0u;
    if (N < 1.0) { enabled = 0u; reason = 1u; }
    else if (validRatio < p0.w) { enabled = 0u; reason = 3u; }
    else if (span < p1.x) { enabled = 0u; reason = 2u; }
    else if (!(q > 0.0 && q < 1.0)) { enabled = 0u; reason = 12u; }
    bool cut = p1.y > 0.5;
    float newT = prevT;
    if (N >= 1.0) prevInit = 1.0;
    if (cut && N >= 1.0) { newT = q; enabled = 0u; reason = 6u; }
    else if (N >= 1.0) {
        if (prevInit < 0.5 || prevT <= 0.0) newT = q;
        else {
            float a = clamp(p0.y, 0.0, 0.99);
            float ema = a * prevT + (1.0 - a) * q;
            if (fabs(ema - prevT) >= p0.z) newT = ema;
        }
    }
    th[0] = newT; th[1] = q; th[2] = validRatio; th[3] = span; th[4] = (float)enabled; th[5] = (float)reason; th[6] = prevInit; th[7] = 0.0;
}
kernel void px_dp_oldr_tele_clear(device atomic_uint *c [[buffer(0)]],
                                   constant uint &mask [[buffer(1)]],
                                   uint tid [[thread_position_in_grid]]) {
    if (tid < 4u) { if ((mask & 1u) != 0u) atomic_store_explicit(&c[tid], 0u, memory_order_relaxed); }
    else if (tid < 16u) { if ((mask & 2u) != 0u) atomic_store_explicit(&c[tid], 0u, memory_order_relaxed); }
}
kernel void px_dp_oldr_classify(texture2d<float, access::read> depthFull [[texture(0)]],
                                texture2d<uint, access::write> layerID [[texture(1)]],
                                texture2d<float, access::write> confidence [[texture(2)]],
                                texture2d<uint, access::write> edgeGuard [[texture(3)]],
                                device atomic_uint *ctr [[buffer(0)]],
                                device const float *th [[buffer(1)]],
                                constant float4 *hudRects [[buffer(2)]],
                                constant float4 &hudMask [[buffer(3)]],
                                constant float4 &p [[buffer(4)]],
                                uint2 gid [[thread_position_in_grid]],
                                uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint lc[4];
    if (ltid < 4u) atomic_store_explicit(&lc[ltid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid.x < 960u && gid.y < 540u) {
        float edge = 0.0; uint id = 2u; uint eg = 0u;
        float enabled = th[4]; float t = th[0];
        float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
        bool hud = false;
        int hm = int(hudMask.x + 0.5);
        for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) { hud = true; break; } } }
        float d = depthFull.read(gid).r;
        bool valid = isfinite(d) && d >= 0.0 && d <= 1.0 && !hud;
        if (valid && enabled > 0.5) {
            uint xm = gid.x > 0u ? gid.x - 1u : 0u; uint xp = gid.x < 959u ? gid.x + 1u : 959u;
            uint ym = gid.y > 0u ? gid.y - 1u : 0u; uint yp = gid.y < 539u ? gid.y + 1u : 539u;
            float dl = depthFull.read(uint2(xm, gid.y)).r; float dr = depthFull.read(uint2(xp, gid.y)).r;
            float du = depthFull.read(uint2(gid.x, ym)).r; float dd = depthFull.read(uint2(gid.x, yp)).r;
            if (!isfinite(dl) || dl < 0.0) dl = d; if (!isfinite(dr) || dr < 0.0) dr = d; if (!isfinite(du) || du < 0.0) du = d; if (!isfinite(dd) || dd < 0.0) dd = d;
            float g = max(max(fabs(d - dl), fabs(d - dr)), max(fabs(d - du), fabs(d - dd)));
            edge = 1.0 - smoothstep(p.y, p.z, g);
            eg = g >= p.w ? 1u : 0u;
            if (fabs(d - t) <= p.x) id = 2u; else if (eg == 1u) id = 2u; else if (d > t + p.x) id = 1u; else id = 0u;
        }
        layerID.write(uint4(id, 0u, 0u, 1u), gid);
        confidence.write(float4(valid ? edge : 0.0, 0.0, 0.0, 1.0), gid);
        edgeGuard.write(uint4(eg, 0u, 0u, 1u), gid);
        if (valid) {
            atomic_fetch_add_explicit(&lc[0], 1u, memory_order_relaxed);
            if (id == 1u) atomic_fetch_add_explicit(&lc[1], 1u, memory_order_relaxed);
            else if (id == 0u) atomic_fetch_add_explicit(&lc[2], 1u, memory_order_relaxed);
            if (eg == 1u) atomic_fetch_add_explicit(&lc[3], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid < 4u) {
        uint v = atomic_load_explicit(&lc[ltid], memory_order_relaxed);
        if (v > 0u) atomic_fetch_add_explicit(&ctr[ltid], v, memory_order_relaxed);
    }
}
kernel void px_dp_oldr_reproj(texture2d<float, access::read> depthFull [[texture(0)]],
                              texture2d<uint, access::read> layerID [[texture(1)]],
                              texture2d<float, access::read> conf [[texture(2)]],
                              texture2d<ushort, access::write> packedOut [[texture(3)]],
                              device atomic_uint *ctr [[buffer(0)]],
                              constant float4 &fp [[buffer(1)]],
                              constant float4 &fq [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]],
                              uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint lc[6];
    if (ltid < 6u) atomic_store_explicit(&lc[ltid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid.x < 960u && gid.y < 540u) {
        uint px = gid.x; uint py = gid.y; float pf = float(px);
        float S = fp.x; float sBg = fp.y; float sFg = fp.z; float tauZ = fp.w;
        float fgMax = sFg * S * 0.5; float bgMax = sBg * S * 0.5;
        OLDRCand cands[3]; int nc = 0;
        int fgBestK = -1; float fgBestRes = 1e9; float fgBestD = 0.0; float fgBestX = pf;
        for (int k = 0; k <= 5; ++k) {
            float x = pf + 0.5 * float(k);
            if (x > 959.0) break;
            int xi = int(floor(x + 0.5)); if (xi > 959) xi = 959;
            if (layerID.read(uint2(uint(xi), py)).r != 1u) continue;
            if (conf.read(uint2(uint(xi), py)).r < 0.65) continue;
            float dn = depthFull.read(uint2(uint(xi), py)).r;
            if (!oldrDepthValid(dn)) continue;
            float D = fgMax * smoothstep(0.20, 0.90, dn);
            float res = fabs(0.5 * float(k) - D);
            if (res > 0.25) continue;
            if (res < fgBestRes - 1e-6 || (fabs(res - fgBestRes) <= 1e-6 && (fgBestK < 0 || k < fgBestK))) { fgBestRes = res; fgBestK = k; fgBestD = dn; fgBestX = x; }
        }
        if (fgBestK >= 0) {
            float de = oldrEAWDepth(depthFull, layerID, fgBestX, py, 1u);
            if (de >= 0.0) { float D = fgMax * smoothstep(0.20, 0.90, de); if (fabs(fgBestX - pf - D) <= 0.25 + 1e-4) fgBestD = de; else fgBestK = -1; }
            else fgBestK = -1;
        }
        if (fgBestK >= 0) { OLDRCand c; c.valid = true; c.isBase = false; c.layer = 1u; c.d = fgBestD; c.x = fgBestX; c.res = fgBestRes; cands[nc++] = c; }
        int bgBestK = -1; float bgBestRes = 1e9; float bgBestD = 0.0; float bgBestX = pf;
        for (int k = 0; k <= 1; ++k) {
            float x = pf + 0.25 * float(k);
            if (x > 959.0) break;
            int xi = int(floor(x + 0.5)); if (xi > 959) xi = 959;
            if (layerID.read(uint2(uint(xi), py)).r != 0u) continue;
            if (conf.read(uint2(uint(xi), py)).r < 0.65) continue;
            float dn = depthFull.read(uint2(uint(xi), py)).r;
            if (!oldrDepthValid(dn)) continue;
            float D = bgMax * smoothstep(0.20, 0.90, dn);
            float res = fabs(0.25 * float(k) - D);
            if (res > 0.125) continue;
            if (res < bgBestRes - 1e-6 || (fabs(res - bgBestRes) <= 1e-6 && (bgBestK < 0 || k < bgBestK))) { bgBestRes = res; bgBestK = k; bgBestD = dn; bgBestX = x; }
        }
        if (bgBestK >= 0) {
            float de = oldrEAWDepth(depthFull, layerID, bgBestX, py, 0u);
            if (de >= 0.0) { float D = bgMax * smoothstep(0.20, 0.90, de); if (fabs(bgBestX - pf - D) <= 0.125 + 1e-4) bgBestD = de; else bgBestK = -1; }
            else bgBestK = -1;
        }
        if (bgBestK >= 0) { OLDRCand c; c.valid = true; c.isBase = false; c.layer = 0u; c.d = bgBestD; c.x = bgBestX; c.res = bgBestRes; cands[nc++] = c; }
        float dP = depthFull.read(gid).r; uint idP = layerID.read(gid).r;
        if (idP == 2u && oldrDepthValid(dP)) { OLDRCand c; c.valid = true; c.isBase = true; c.layer = 2u; c.d = dP; c.x = pf; c.res = 0.0; cands[nc++] = c; }
        bool hasFg = (fgBestK >= 0); bool hasBg = (bgBestK >= 0);
        uint conflict = (hasFg && hasBg && fabs(fgBestD - bgBestD) > tauZ) ? 1u : 0u;
        int bi = -1;
        for (int i = 0; i < nc; ++i) {
            if (bi < 0) { bi = i; continue; }
            OLDRCand cn = cands[i]; OLDRCand co = cands[bi];
            bool better = false;
            if (cn.d > co.d + tauZ) better = true;
            else if (fabs(cn.d - co.d) <= tauZ) {
                if (cn.isBase && !co.isBase) better = true;
                else if (cn.isBase == co.isBase) {
                    if (!cn.isBase) {
                        if (cn.res < co.res - 1e-6) better = true;
                        else if (fabs(cn.res - co.res) <= 1e-6 && cn.layer < co.layer) better = true;
                    }
                }
            }
            if (better) bi = i;
        }
        uint st = 0u; float outX = pf; uint cat = 4u;
        if (bi >= 0) {
            OLDRCand w = cands[bi]; outX = w.x;
            st = w.isBase ? 3u : (w.layer == 1u ? 1u : 2u);
            cat = w.isBase ? 0u : 1u;
        } else {
            st = oldrDepthValid(dP) ? 4u : 0u;
            cat = (st == 4u) ? 3u : 4u;
            if (fq.x > 0.5f && st == 4u) {
                int q1x = int(px) + 1; int q2x = int(px) + 2;
                if (q2x <= 959) {
                    uint id1 = layerID.read(uint2(uint(q1x), py)).r; uint id2 = layerID.read(uint2(uint(q2x), py)).r;
                    if (id1 == 0u && id2 == 0u) {
                        float c1 = conf.read(uint2(uint(q1x), py)).r; float c2 = conf.read(uint2(uint(q2x), py)).r;
                        float d1 = depthFull.read(uint2(uint(q1x), py)).r; float d2 = depthFull.read(uint2(uint(q2x), py)).r;
                        if (c1 >= fq.z && c2 >= fq.z && oldrDepthValid(d1) && oldrDepthValid(d2) && fabs(d1 - d2) <= fq.w) {
                            outX = float(q1x); st = 5u; cat = 2u;
                        }
                    }
                }
            }
        }
        atomic_fetch_add_explicit(&lc[cat], 1u, memory_order_relaxed);
        if (conflict == 1u) atomic_fetch_add_explicit(&lc[5], 1u, memory_order_relaxed);
        float xHD = 2.0 * outX + 0.5; float yHD = 2.0 * float(py) + 0.5;
        uint Ux = uint(round(clamp(xHD / 1919.0, 0.0, 1.0) * 65535.0));
        uint Uy = uint(round(clamp(yHD / 1079.0, 0.0, 1.0) * 65535.0));
        uint meta = (st & 7u) | ((idP & 3u) << 3) | ((conflict & 1u) << 5);
        packedOut.write(ushort4(ushort(Ux), ushort(Uy), ushort(meta), ushort(0u)), gid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid < 6u) {
        uint v = atomic_load_explicit(&lc[ltid], memory_order_relaxed);
        if (v > 0u) {
            uint gi = (ltid == 0u) ? 5u : ((ltid == 1u) ? 11u : ((ltid == 2u) ? 6u : ((ltid == 3u) ? 7u : ((ltid == 4u) ? 10u : 8u))));
            atomic_fetch_add_explicit(&ctr[gi], v, memory_order_relaxed);
        }
    }
}
kernel void px_dp_oldr_composite(texture2d<float, access::sample> srcOrig [[texture(0)]],
                                 texture2d<ushort, access::read> packed [[texture(1)]],
                                 texture2d<float, access::write> outT [[texture(2)]],
                                 texture2d<float, access::read> conf [[texture(3)]],
                                 constant float4 *hudRects [[buffer(0)]],
                                 constant float4 &hudMask [[buffer(1)]],
                                 constant float4 &cp [[buffer(2)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1920u || gid.y >= 1080u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(1920.0, 1080.0);
    int hm = int(hudMask.x + 0.5);
    for (int hi = 0; hi < 4; ++hi) { if (((hm >> hi) & 1) != 0) { float4 r = hudRects[hi]; if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) { outT.write(srcOrig.sample(lin, uv, level(0.0)), gid); return; } } }
    float lx = (float(gid.x) + 0.5) * 0.5 - 0.5;
    float ly = (float(gid.y) + 0.5) * 0.5 - 0.5;
    int x0 = int(floor(lx)); int y0 = int(floor(ly));
    float fx = lx - float(x0); float fy = ly - float(y0);
    int cx = clamp(int(floor(lx + 0.5)), 0, 959); int cy = clamp(int(floor(ly + 0.5)), 0, 539);
    ushort4 pv[4]; bool okv[4];
    for (int j = 0; j < 2; ++j) { for (int i = 0; i < 2; ++i) {
        int xi = x0 + i; int yi = y0 + j;
        bool inb = (xi >= 0 && xi <= 959 && yi >= 0 && yi <= 539);
        okv[j * 2 + i] = inb;
        pv[j * 2 + i] = inb ? packed.read(uint2(uint(xi), uint(yi))) : ushort4(0, 0, 0, 0);
    } }
    int ci = cx - x0; int cj = cy - y0;
    if (ci < 0) ci = 0; if (ci > 1) ci = 1; if (cj < 0) cj = 0; if (cj > 1) cj = 1;
    ushort4 cRec = pv[cj * 2 + ci];
    uint cMeta = uint(cRec.z); uint cStatus = cMeta & 7u; uint cLayer = (cMeta >> 3) & 3u; uint cConflict = (cMeta >> 5) & 1u;
    int dbg = int(cp.x + 0.5);
    if (dbg > 0) {
        float4 dcol = float4(0.0, 0.0, 0.0, 1.0);
        if (dbg == 1) { dcol = (cLayer == 0u) ? float4(0.0, 0.2, 1.0, 1.0) : ((cLayer == 1u) ? float4(1.0, 0.1, 0.1, 1.0) : float4(0.5, 0.5, 0.5, 1.0)); }
        else if (dbg == 2) { float c = conf.read(uint2(uint(cx), uint(cy))).r; dcol = float4(c, c, c, 1.0); }
        else if (dbg == 3) { if (cStatus == 5u) dcol = float4(0.0, 1.0, 0.0, 1.0); else if (cStatus == 4u) dcol = float4(1.0, 0.0, 0.0, 1.0); else if (cStatus == 0u || cStatus == 6u) dcol = float4(0.0, 0.3, 1.0, 1.0); else if (cStatus == 3u) dcol = float4(0.2, 0.2, 0.2, 1.0); else dcol = float4(0.0, 0.0, 0.0, 1.0); }
        else if (dbg == 4) { if (cConflict == 1u) dcol = float4(1.0, 0.0, 0.0, 1.0); else if (cStatus == 0u || cStatus == 6u) dcol = float4(1.0, 1.0, 1.0, 1.0); else dcol = float4(0.0, 0.0, 0.0, 1.0); }
        outT.write(dcol, gid); return;
    }
    bool stOK = (cStatus == 1u || cStatus == 2u || cStatus == 3u || cStatus == 5u);
    if (!stOK) { outT.write(srcOrig.sample(lin, uv, level(0.0)), gid); return; }
    float sumW = 0.0; float sumUx = 0.0; float sumUy = 0.0;
    for (int j = 0; j < 2; ++j) { for (int i = 0; i < 2; ++i) {
        float w = (i == 0 ? (1.0 - fx) : fx) * (j == 0 ? (1.0 - fy) : fy);
        if (w < 0.001) continue;
        int idx = j * 2 + i;
        if (!okv[idx]) continue;
        uint meta = uint(pv[idx].z); uint stN = meta & 7u; uint layN = (meta >> 3) & 3u;
        bool okN = (stN == 1u || stN == 2u || stN == 3u || stN == 5u);
        if (!okN || layN != cLayer) continue;
        sumW += w; sumUx += w * float(pv[idx].x); sumUy += w * float(pv[idx].y);
    } }
    float Ux; float Uy;
    if (sumW >= 0.25) { Ux = sumUx / sumW; Uy = sumUy / sumW; }
    else { Ux = float(cRec.x); Uy = float(cRec.y); }
    float x1920 = Ux * (1919.0 / 65535.0); float y1080 = Uy * (1079.0 / 65535.0);
    float2 suv = float2((x1920 + 0.5) / 1920.0, (y1080 + 0.5) / 1080.0);
    outT.write(srcOrig.sample(lin, suv, level(0.0)), gid);
}

inline float pxL3dSampleMatteChannel(float4 m, uint slot) {
    return (slot == 0u) ? m.r : ((slot == 1u) ? m.g : ((slot == 2u) ? m.b : m.a));
}

// Perspektivisch genaue uv-Verschiebung: dx_uv = Cx * z/(D-z) / Bildschirmbreite_mm
inline float pxL3dShiftX(float orbitCx, float z, float D, float screenWmm) {
    return orbitCx * (z / max(D - z, 1.0)) / screenWmm;
}
inline float pxL3dShiftY(float orbitCy, float z, float D, float screenHmm) {
    return orbitCy * (z / max(D - z, 1.0)) / screenHmm;
}

// Gemeinsamer Bewegungs-Faktor 0..1 je Instanz:
// - begrenzt relative FG/BG-Verschiebung inkl. Pop-Scale auf maxHolePx (960x540-Pixel)
// - reduziert Orbit+Pop-out, wenn die transformierte BBox sonst aus dem Bild ragen wuerde
inline float pxL3dGain(float orbitCx, float orbitCy, float D, float zi, float cx, float cy,
                       float halfW, float halfH, float popS, float popMax,
                       float maxHole, float screenW, float screenH, float bgFar) {
    float Ds = max(D, 1.0);
    float s = 1.0 + popS * (Ds / max(Ds - zi, 1.0) - 1.0);
    s = clamp(s, 1.0, max(popMax, 1.0));
    float shX = pxL3dShiftX(orbitCx, zi, Ds, screenW) * 960.0;
    float shY = pxL3dShiftY(orbitCy, zi, Ds, screenH) * 540.0;
    float bgX = pxL3dShiftX(orbitCx, bgFar, Ds, screenW) * 960.0;
    float bgY = pxL3dShiftY(orbitCy, bgFar, Ds, screenH) * 540.0;
    float rel = max(fabs(shX - bgX), fabs(shY - bgY)) + (s - 1.0) * max(halfW, halfH);
    float g = 1.0;
    float cap = max(maxHole, 0.5);
    if (rel > cap) g = cap / max(rel, 1e-4);
    for (int it = 0; it < 4; ++it) {
        float se = 1.0 + (s - 1.0) * g;
        float dx = shX * g; float dy = shY * g;
        float x0 = cx * 960.0 + dx - se * halfW;
        float x1 = cx * 960.0 + dx + se * halfW;
        float y0 = cy * 540.0 + dy - se * halfH;
        float y1 = cy * 540.0 + dy + se * halfH;
        if (x0 >= 0.0 && x1 <= 960.0 && y0 >= 0.0 && y1 <= 540.0) break;
        g *= 0.5;
    }
    return clamp(g, 0.0, 1.0);
}

// srcOrig RGBA16F 1920x1080 -> CVPixelBuffer BGRA8 960x540 (SDR, gamma 1/2.2) fuer Vision.
kernel void px_l3d_downsample(texture2d<float, access::sample> src [[texture(0)]],
                              texture2d<float, access::write> dst [[texture(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float3 c = clamp(src.sample(s, uv, level(0.0)).rgb, 0.0, 1.0);
    float3 g = pow(c, float3(1.0 / 2.2));
    dst.write(float4(g, 1.0), gid);
}

// Vision-Ausgaben (R8Unorm-Views auf OneComponent8) -> R8Uint ID 0..4 + R8Unorm Union-Alpha.
kernel void px_l3d_import(texture2d<float, access::read> idIn [[texture(0)]],
                          texture2d<float, access::read> aIn [[texture(1)]],
                          texture2d<uint, access::write> idOut [[texture(2)]],
                          texture2d<float, access::write> aOut [[texture(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    float idf = idIn.read(gid).r * 255.0;
    uint id = uint(clamp(round(idf), 0.0, 4.0));
    float a = clamp(aIn.read(gid).r, 0.0, 1.0);
    idOut.write(uint4(id, 0u, 0u, 1u), gid);
    aOut.write(float4(a, 0.0, 0.0, 1.0), gid);
}

// Union-Alpha + ID -> vier getrennte Alpha-Kanaele (RGBA8Unorm).
// ID-Zuordnung per Nearest-ID (Randpixel mit ID=0 erben die naechste gueltige Instanz-ID).
kernel void px_l3d_matte(texture2d<uint, access::read> idTex [[texture(0)]],
                         texture2d<float, access::read> aTex [[texture(1)]],
                         texture2d<float, access::write> matteOut [[texture(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    float a = clamp(aTex.read(gid).r, 0.0, 1.0);
    if (a <= 0.001) { matteOut.write(float4(0.0), gid); return; }
    uint id = idTex.read(gid).r;
    if (id == 0u) {
        uint bestId = 0u; int bestD2 = 999;
        for (int dy = -4; dy <= 4; ++dy) {
            int yy = int(gid.y) + dy; if (yy < 0 || yy >= 540) continue;
            for (int dx = -4; dx <= 4; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int xx = int(gid.x) + dx; if (xx < 0 || xx >= 960) continue;
                uint nid = idTex.read(uint2(uint(xx), uint(yy))).r;
                if (nid >= 1u && nid <= 4u) {
                    int d2 = dx * dx + dy * dy;
                    if (d2 < bestD2 || (d2 == bestD2 && nid < bestId)) { bestD2 = d2; bestId = nid; }
                }
            }
        }
        id = bestId;
    }
    float4 m = float4(0.0);
    if (id == 1u) m.r = a;
    else if (id == 2u) m.g = a;
    else if (id == 3u) m.b = a;
    else if (id == 4u) m.a = a;
    matteOut.write(m, gid);
}

// RGB-/Depth-gefuehrte Kantennachbearbeitung der weichen Matte.
// 6735: Early-out fuer 0/1-Interior (nur weiche Kantenpixel), 4-Nachbar-Kreuz, kanalweise.
kernel void px_l3d_matte_refine(texture2d<float, access::read> raw [[texture(0)]],
                                texture2d<float, access::sample> src [[texture(1)]],
                                texture2d<float, access::read> depth [[texture(2)]],
                                texture2d<float, access::write> outMatte [[texture(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    float4 c0 = raw.read(gid);
    float cmax = max(max(c0.r, c0.g), max(c0.b, c0.a));
    float cmin = min(min(c0.r, c0.g), min(c0.b, c0.a));
    if (cmax <= 0.004 || cmin >= 0.996) { outMatte.write(c0, gid); return; }
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 inv = float2(1.0 / 960.0, 1.0 / 540.0);
    float2 uv = (float2(gid) + 0.5) * inv;
    float3 w3 = float3(0.2126, 0.7152, 0.0722);
    float lc = dot(src.sample(lin, uv, level(0.0)).rgb, w3);
    float dc = clamp(depth.read(gid).r, 0.0, 1.0);
    float s0 = c0.r, s1 = c0.g, s2 = c0.b, s3 = c0.a;
    float w0 = 1.0, w1 = 1.0, w2 = 1.0, w3s = 1.0;
    for (int k = 0; k < 4; ++k) {
        int dx = (k == 0) ? -1 : ((k == 1) ? 1 : 0);
        int dy = (k == 2) ? -1 : ((k == 3) ? 1 : 0);
        int xx = int(gid.x) + dx; int yy = int(gid.y) + dy;
        if (xx < 0 || xx >= 960 || yy < 0 || yy >= 540) continue;
        uint2 q = uint2(uint(xx), uint(yy));
        float4 cn = raw.read(q);
        float csum = cn.r + cn.g + cn.b + cn.a;
        float2 uvn = (float2(q) + 0.5) * inv;
        float ln = dot(src.sample(lin, uvn, level(0.0)).rgb, w3);
        float dn = clamp(depth.read(q).r, 0.0, 1.0);
        float dl = ln - lc; float dd = dn - dc;
        float w = 0.5 * exp(-(dl * dl) * 900.0) * exp(-(dd * dd) * 1600.0);
        if (!(csum > 0.001 && cn.r <= 0.001)) { s0 += cn.r * w; w0 += w; }
        if (!(csum > 0.001 && cn.g <= 0.001)) { s1 += cn.g * w; w1 += w; }
        if (!(csum > 0.001 && cn.b <= 0.001)) { s2 += cn.b * w; w2 += w; }
        if (!(csum > 0.001 && cn.a <= 0.001)) { s3 += cn.a * w; w3s += w; }
    }
    float4 outM = float4(s0 / max(w0, 1e-4), s1 / max(w1, 1e-4), s2 / max(w2, 1e-4), s3 / max(w3s, 1e-4));
    outMatte.write(outM, gid);
}

// Dilatierte Hole-Maske: separabel (H 5 Reads + V 5 Reads statt 25).
kernel void px_l3d_hole_h(texture2d<float, access::read> aTex [[texture(0)]],
                          texture2d<float, access::write> tmpOut [[texture(1)]],
                          constant float4 &p0 [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    int r = int(clamp(p0.x, 0.0, 8.0) + 0.5);
    float hole = 0.0;
    for (int dx = -r; dx <= r; ++dx) {
        int xx = int(gid.x) + dx;
        if (xx < 0 || xx >= 960) continue;
        float a = aTex.read(uint2(uint(xx), gid.y)).r;
        if (a > 0.02) { hole = 1.0; break; }
    }
    tmpOut.write(float4(hole, 0.0, 0.0, 1.0), gid);
}

kernel void px_l3d_hole_v(texture2d<float, access::read> tmpIn [[texture(0)]],
                          texture2d<float, access::write> holeOut [[texture(1)]],
                          constant float4 &p0 [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    int r = int(clamp(p0.x, 0.0, 8.0) + 0.5);
    float hole = 0.0;
    for (int dy = -r; dy <= r; ++dy) {
        int yy = int(gid.y) + dy;
        if (yy < 0 || yy >= 540) continue;
        float h = tmpIn.read(uint2(gid.x, uint(yy))).r;
        if (h > 0.5) { hole = 1.0; break; }
    }
    holeOut.write(float4(hole, 0.0, 0.0, 1.0), gid);
}

// Normalisierte Tiefe dN = clamp((d - q10) / (q90 - q10), 0, 1); 0=weit, 1=nah.
kernel void px_l3d_make_dn(texture2d<float, access::read> depthRef [[texture(0)]],
                           device float *st [[buffer(0)]],
                           texture2d<float, access::write> dnOut [[texture(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    float d = depthRef.read(gid).r;
    if (!isfinite(d)) d = 0.0;
    float lo = st[14]; float hi = st[15];
    if (!(hi > lo + 0.02)) { lo = st[8]; hi = st[9]; }
    if (!(hi > lo + 0.02)) { lo = 0.0; hi = 1.0; }
    float dn = clamp((d - lo) / (hi - lo), 0.0, 1.0);
    dnOut.write(float4(dn, 0.0, 0.0, 1.0), gid);
}

// BG-Tiefe z_bg in mm = bgFarZ + bgRange * dN_bg ( lokal gemittelt, Hole-Pixel ignoriert ).
// Innerhalb der Hole-Maske wird stattdessen der gefuellte dN aus fillTex.a (Push-Pull) verwendet.
kernel void px_l3d_bg_depth(texture2d<float, access::read> dnTex [[texture(0)]],
                            texture2d<float, access::read> holeTex [[texture(1)]],
                            texture2d<float, access::write> zOut [[texture(2)]],
                            constant float4 &p0 [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    bool centerHole = holeTex.read(gid).r > 0.5;
    int rad = centerHole ? 2 : 1;
    float sum = 0.0; float cnt = 0.0;
    for (int dy = -rad; dy <= rad; ++dy) {
        int yy = int(gid.y) + dy;
        if (yy < 0 || yy >= 540) continue;
        for (int dx = -rad; dx <= rad; ++dx) {
            int xx = int(gid.x) + dx;
            if (xx < 0 || xx >= 960) continue;
            uint2 q = uint2(uint(xx), uint(yy));
            if (holeTex.read(q).r > 0.5) continue;
            sum += dnTex.read(q).r; cnt += 1.0;
        }
    }
    float dn = (cnt > 0.5) ? (sum / cnt) : 0.0;
    float z = p0.z + p0.w * dn;
    zOut.write(float4(z, 0.0, 0.0, 1.0), gid);
}

kernel void px_l3d_inst_clear(device atomic_uint *hist [[buffer(0)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid < 92u) {
        uint v = (tid >= 76u && tid < 84u) ? 0xFFFFFFFFu : 0u;
        atomic_store_explicit(&hist[tid], v, memory_order_relaxed);
    }
}

// Histogramm (16 Bins) + Summen + BBox je Instanz-Slot (0..3), threadgroup-reduziert.
kernel void px_l3d_inst_accum(texture2d<uint, access::read> idTex [[texture(0)]],
                              texture2d<float, access::read> dnTex [[texture(1)]],
                              device atomic_uint *hist [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint lh[64];
    threadgroup atomic_uint lc[4];
    threadgroup atomic_uint lx[4];
    threadgroup atomic_uint ly[4];
    threadgroup atomic_uint lmnx[4];
    threadgroup atomic_uint lmny[4];
    threadgroup atomic_uint lmxx[4];
    threadgroup atomic_uint lmxy[4];
    if (tid < 64u) atomic_store_explicit(&lh[tid], 0u, memory_order_relaxed);
    if (tid < 4u) {
        atomic_store_explicit(&lc[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&lx[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&ly[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&lmnx[tid], 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&lmny[tid], 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&lmxx[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&lmxy[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 q = gid * 2u;
    if (q.x < 960u && q.y < 540u) {
        uint id = idTex.read(q).r;
        if (id >= 1u && id <= 4u) {
            float dn = clamp(dnTex.read(q).r, 0.0, 1.0);
            uint bin = min(uint(dn * 16.0), 15u);
            uint slot = id - 1u;
            atomic_fetch_add_explicit(&lh[slot * 16u + bin], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&lc[slot], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&lx[slot], q.x, memory_order_relaxed);
            atomic_fetch_add_explicit(&ly[slot], q.y, memory_order_relaxed);
            atomic_fetch_min_explicit(&lmnx[slot], q.x, memory_order_relaxed);
            atomic_fetch_min_explicit(&lmny[slot], q.y, memory_order_relaxed);
            atomic_fetch_max_explicit(&lmxx[slot], q.x, memory_order_relaxed);
            atomic_fetch_max_explicit(&lmxy[slot], q.y, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        uint v = atomic_load_explicit(&lh[tid], memory_order_relaxed);
        if (v > 0u) atomic_fetch_add_explicit(&hist[tid], v, memory_order_relaxed);
    }
    if (tid < 4u) {
        uint vc = atomic_load_explicit(&lc[tid], memory_order_relaxed);
        if (vc > 0u) {
            atomic_fetch_add_explicit(&hist[64u + tid], vc, memory_order_relaxed);
            atomic_fetch_add_explicit(&hist[68u + tid], atomic_load_explicit(&lx[tid], memory_order_relaxed), memory_order_relaxed);
            atomic_fetch_add_explicit(&hist[72u + tid], atomic_load_explicit(&ly[tid], memory_order_relaxed), memory_order_relaxed);
            atomic_fetch_min_explicit(&hist[76u + tid], atomic_load_explicit(&lmnx[tid], memory_order_relaxed), memory_order_relaxed);
            atomic_fetch_min_explicit(&hist[80u + tid], atomic_load_explicit(&lmny[tid], memory_order_relaxed), memory_order_relaxed);
            atomic_fetch_max_explicit(&hist[84u + tid], atomic_load_explicit(&lmxx[tid], memory_order_relaxed), memory_order_relaxed);
            atomic_fetch_max_explicit(&hist[88u + tid], atomic_load_explicit(&lmxy[tid], memory_order_relaxed), memory_order_relaxed);
        }
    }
}

// out[slot*8 + {z_i, cx, cy, areaFrac, dNmed, count, halfWpx960, halfHpx960}], out[32]=zFokus, out[33]=aktive Instanzen.
kernel void px_l3d_inst_final(device atomic_uint *hist [[buffer(0)]],
                              device float *out [[buffer(1)]],
                              constant float4 &p0 [[buffer(2)]],
                              constant float4 &p1 [[buffer(3)]],
                              constant float4 &p2 [[buffer(4)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= 1u) return;
    float W = max(p0.x, 1.0); float H = max(p0.y, 1.0); float minArea = p0.z;
    float strideSamples = max(p0.w, 1.0);
    float fgBase = p1.x; float fgRange = p1.y;
    float zlist[4];
    int zn = 0;
    for (int s = 0; s < 4; ++s) {
        float cnt = float(atomic_load_explicit(&hist[64 + s], memory_order_relaxed));
        float area = (cnt * strideSamples) / max(W * H, 1.0);
        float dnmed = 0.0;
        if (cnt >= 1.0) {
            float target = 0.5 * (cnt - 1.0);
            float cum = 0.0;
            for (int b = 0; b < 16; ++b) {
                float hb = float(atomic_load_explicit(&hist[s * 16 + b], memory_order_relaxed));
                if (hb <= 0.0) continue;
                if (cum + hb > target) { float al = (target - cum) / hb; dnmed = (float(b) + clamp(al, 0.0, 1.0)) / 16.0; break; }
                cum += hb;
            }
        }
        int base = s * 8;
        if (cnt >= 1.0 && area >= minArea) {
            float sx = float(atomic_load_explicit(&hist[68 + s], memory_order_relaxed));
            float sy = float(atomic_load_explicit(&hist[72 + s], memory_order_relaxed));
            float mnx = float(atomic_load_explicit(&hist[76 + s], memory_order_relaxed));
            float mny = float(atomic_load_explicit(&hist[80 + s], memory_order_relaxed));
            float mxx = float(atomic_load_explicit(&hist[84 + s], memory_order_relaxed));
            float mxy = float(atomic_load_explicit(&hist[88 + s], memory_order_relaxed));
            float cx = (mxx >= mnx) ? clamp((0.5 * (mnx + mxx) + 0.5) / W, 0.0, 1.0) : clamp((sx / cnt + 0.5) / W, 0.0, 1.0);
            float cy = (mxy >= mny) ? clamp((0.5 * (mny + mxy) + 0.5) / H, 0.0, 1.0) : clamp((sy / cnt + 0.5) / H, 0.0, 1.0);
            float zi = fgBase + fgRange * dnmed;
            float halfW = (mxx >= mnx) ? 0.5 * (mxx - mnx + 1.0) : 0.0;
            float halfH = (mxy >= mny) ? 0.5 * (mxy - mny + 1.0) : 0.0;
            // 6738: EMA-Glaettung gegen Parameter-Flackern (nur wenn Slot vorher aktiv war).
            float prevArea = out[base + 3];
            if (prevArea > 0.000001) {
                float a = clamp(p2.x, 0.02, 1.0);
                cx = out[base + 1] * (1.0 - a) + cx * a;
                cy = out[base + 2] * (1.0 - a) + cy * a;
                halfW = out[base + 6] * (1.0 - a) + halfW * a;
                halfH = out[base + 7] * (1.0 - a) + halfH * a;
                dnmed = out[base + 4] * (1.0 - a) + dnmed * a;
                zi = fgBase + fgRange * dnmed;
                area = prevArea * (1.0 - a) + area * a;
            }
            out[base + 0] = zi; out[base + 1] = cx; out[base + 2] = cy; out[base + 3] = area;
            out[base + 4] = dnmed; out[base + 5] = cnt; out[base + 6] = halfW; out[base + 7] = halfH;
            zlist[zn] = zi; zn += 1;
        } else {
            for (int k = 0; k < 8; ++k) out[base + k] = 0.0;
        }
    }
    for (int a = 0; a < zn; ++a) {
        for (int b = a + 1; b < zn; ++b) {
            if (zlist[b] < zlist[a]) { float t = zlist[a]; zlist[a] = zlist[b]; zlist[b] = t; }
        }
    }
    float zf = 0.0;
    if (zn > 0) zf = (zn % 2 == 1) ? zlist[zn / 2] : 0.5 * (zlist[zn / 2 - 1] + zlist[zn / 2]);
    out[32] = zf; out[33] = float(zn); out[34] = 0.0; out[35] = 0.0;
}

// Single-Frame Push-Pull-Inpainting: Seed (L0), Down (Lk -> Lk+1), Up/Combine (Lk+1 -> Lk).
// RGB + dN (in Alpha) werden gemeinsam propagiert -> bgDepthFill fuer Hole-Bereiche.
kernel void px_l3d_pp_seed(texture2d<float, access::sample> src [[texture(0)]],
                           texture2d<float, access::read> holeTex [[texture(1)]],
                           texture2d<float, access::read> dnTex [[texture(2)]],
                           texture2d<float, access::write> colorOut [[texture(3)]],
                           texture2d<float, access::write> weightOut [[texture(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
    float hole = holeTex.read(gid).r;
    float w = (hole > 0.5) ? 0.0 : 1.0;
    float4 c = float4(0.0);
    if (w > 0.5) {
        float3 rgb = src.sample(lin, uv, level(0.0)).rgb;
        float dn = clamp(dnTex.read(gid).r, 0.0, 1.0);
        c = float4(rgb, dn);
    }
    colorOut.write(c, gid);
    weightOut.write(float4(w, 0.0, 0.0, 1.0), gid);
}

kernel void px_l3d_pp_down(texture2d<float, access::read> colorIn [[texture(0)]],
                           texture2d<float, access::read> weightIn [[texture(1)]],
                           texture2d<float, access::write> colorOut [[texture(2)]],
                           texture2d<float, access::write> weightOut [[texture(3)]],
                           constant float4 &p0 [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint sw = uint(max(p0.x, 1.0)); uint sh = uint(max(p0.y, 1.0));
    uint dw = uint(max(p0.z, 1.0)); uint dh = uint(max(p0.w, 1.0));
    if (gid.x >= dw || gid.y >= dh) return;
    float4 sumC = float4(0.0); float sumW = 0.0;
    for (int k = 0; k < 4; ++k) {
        uint sx = min(gid.x * 2u + uint(k & 1), sw - 1u);
        uint sy = min(gid.y * 2u + uint(k >> 1), sh - 1u);
        float w = weightIn.read(uint2(sx, sy)).r;
        float4 c = colorIn.read(uint2(sx, sy));
        sumC += c * w; sumW += w;
    }
    float4 oc = (sumW > 1e-5) ? (sumC / sumW) : float4(0.0);
    float ow = sumW * 0.25;
    colorOut.write(oc, gid);
    weightOut.write(float4(ow, 0.0, 0.0, 1.0), gid);
}

kernel void px_l3d_pp_up(texture2d<float, access::read> curColor [[texture(0)]],
                         texture2d<float, access::read> curWeight [[texture(1)]],
                         texture2d<float, access::sample> upFill [[texture(2)]],
                         texture2d<float, access::write> fillOut [[texture(3)]],
                         constant float4 &p0 [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint dw = uint(max(p0.x, 1.0)); uint dh = uint(max(p0.y, 1.0));
    if (gid.x >= dw || gid.y >= dh) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(dw), float(dh));
    float4 up = upFill.sample(lin, uv, level(0.0));
    float4 cur = curColor.read(gid);
    float w = clamp(curWeight.read(gid).r, 0.0, 1.0);
    fillOut.write(mix(up, cur, w), gid);
}

// Projizierte Instanz-ID/Alpha-Karte 960x540. Naehere Instanz (groesseres z) gewinnt.
kernel void px_l3d_project(texture2d<float, access::sample> matte [[texture(0)]],
                           texture2d<uint, access::write> idOut [[texture(1)]],
                           texture2d<float, access::write> alphaOut [[texture(2)]],
                           device float *inst [[buffer(0)]],
                           constant float4 &p0 [[buffer(1)]],
                           constant float4 &p1 [[buffer(2)]],
                           constant float4 &p2 [[buffer(3)]],
                           constant float4 &p3 [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
    float breath = max(p3.w, 0.5);
    uv = 0.5 + (uv - 0.5) / breath;
    uint bestId = 0u; float bestA = 0.0; float bestZ = -1e9;
    float D = max(p0.z, 1.0);
    for (uint s = 0u; s < 4u; ++s) {
        int base = int(s) * 8;
        float area = inst[base + 3];
        if (!(area > 1e-6)) continue;
        float zi = inst[base + 0];
        float cx = inst[base + 1]; float cy = inst[base + 2];
        float halfW = inst[base + 6]; float halfH = inst[base + 7];
        float g = pxL3dGain(p0.x, p0.y, D, zi, cx, cy, halfW, halfH, p0.w, p1.x,
                            p1.y, p1.z, p1.w, p2.z + 0.5 * p2.w);
        float sRaw = 1.0 + p0.w * (D / max(D - zi, 1.0) - 1.0);
        sRaw = clamp(sRaw, 1.0, max(p1.x, 1.0));
        float si = 1.0 + (sRaw - 1.0) * g;
        float2 shiftI = float2(pxL3dShiftX(p0.x, zi, D, p1.z), pxL3dShiftY(p0.y, zi, D, p1.w)) * g;
        float2 ctr = float2(cx, cy);
        float2 uvS = ctr + (uv - shiftI - ctr) / max(si, 1e-3);
        if (uvS.x < 0.0 || uvS.x > 1.0 || uvS.y < 0.0 || uvS.y > 1.0) continue;
        if (fabs(uvS.x - cx) > halfW / 960.0 + 0.002 || fabs(uvS.y - cy) > halfH / 540.0 + 0.002) continue;
        float4 m = matte.sample(lin, uvS, level(0.0));
        float a = pxL3dSampleMatteChannel(m, s);
        if (a > 0.02 && zi > bestZ) { bestZ = zi; bestId = s + 1u; bestA = a; }
    }
    idOut.write(uint4(bestId, 0u, 0u, 1u), gid);
    alphaOut.write(float4(bestA, 0.0, 0.0, 1.0), gid);
}

// Aktueller BG an 960x540: srcOrig ausserhalb FG-Matte, Fill auf FG-Bereichen (weiche Matte statt dilatierter Hole-Ring).
kernel void px_l3d_bg_cur(texture2d<float, access::sample> src [[texture(0)]],
                          texture2d<float, access::sample> matteTex [[texture(1)]],
                          texture2d<float, access::sample> fillTex [[texture(2)]],
                          texture2d<float, access::write> outTex [[texture(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
    float4 m = matteTex.sample(lin, uv, level(0.0));
    float fgA = max(max(m.r, m.g), max(m.b, m.a));
    float4 c = (fgA > 0.02) ? fillTex.sample(lin, uv, level(0.0)) : src.sample(lin, uv, level(0.0));
    c.a = 1.0;
    outTex.write(c, gid);
}

// 9-Tap-Apertur-DOF nur fuer Hintergrund (960x540); keine FG-Farben, keine Doppelmischung.
kernel void px_l3d_bg_dof(texture2d<float, access::sample> bgCur [[texture(0)]],
                          texture2d<float, access::read> bgDepth [[texture(1)]],
                          texture2d<float, access::write> dofOut [[texture(2)]],
                          texture2d<float, access::sample> matteTex [[texture(3)]],
                          texture2d<float, access::sample> fillTex [[texture(4)]],
                          device float *inst [[buffer(0)]],
                          constant float4 &p0 [[buffer(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
    float4 c0 = bgCur.sample(lin, uv, level(0.0));
    float zf = inst[32];
    float zbg = p0.z + 0.5 * p0.w; // mittlere BG-Tiefe (starre Hintergrundebene, kein Per-Pixel-Warp)
    float4 m = matteTex.sample(lin, uv, level(0.0));
    float fgA = max(max(m.r, m.g), max(m.b, m.a));
    if (fgA > 0.02) {
        float dn = fillTex.sample(lin, uv, level(0.0)).a;
        zbg = p0.z + p0.w * dn;
    }
    float cocFull = clamp((zf - zbg - 10.0) * 0.08, 0.0, max(p0.x, 0.0));
    float rHalf = min(cocFull * 0.5, max(p0.y, 0.0));
    if (rHalf < 0.05 || zf <= 0.0) { dofOut.write(c0, gid); return; }
    float2 px = float2(1.0 / 960.0, 1.0 / 540.0);
    float4 sum = c0 * 0.2;
    for (int i = 0; i < 8; ++i) {
        float ang = float(i) * 0.78539816339 + 0.3926990817;
        float2 off = float2(cos(ang), sin(ang)) * rHalf * px;
        sum += bgCur.sample(lin, uv + off, level(0.0)) * 0.1;
    }
    dofOut.write(sum, gid);
}

// Finaler 1920x1080-Compositor: BG-Warp + BG-DOF/Haze, FG-Layer(uhr) scharf, HUD/Black-Guard.
kernel void px_l3d_composite(texture2d<float, access::sample> srcOrig [[texture(0)]],
                             texture2d<float, access::sample> bgDepth [[texture(1)]],
                             texture2d<float, access::sample> holeTex [[texture(2)]],
                             texture2d<float, access::sample> fillTex [[texture(3)]],
                             texture2d<float, access::sample> matteTex [[texture(4)]],
                             texture2d<float, access::sample> bgDofTex [[texture(5)]],
                             texture2d<uint, access::read> projIdTex [[texture(6)]],
                             texture2d<float, access::sample> projAlphaTex [[texture(7)]],
                             texture2d<float, access::sample> dnTex [[texture(8)]],
                             texture2d<float, access::sample> blackTex [[texture(9)]],
                             texture2d<float, access::write> dst [[texture(10)]],
                             texture2d<float, access::sample> layerMask [[texture(11)]],
                             texture2d<float, access::sample> partTex [[texture(12)]],
                             constant float4 *hudRects [[buffer(0)]],
                             constant float4 &hudMask [[buffer(1)]],
                             constant float4 &p0 [[buffer(2)]],
                             constant float4 &p1 [[buffer(3)]],
                             constant float4 &p2 [[buffer(4)]],
                             constant float4 &p3 [[buffer(5)]],
                             device float *inst [[buffer(6)]],
                             constant float4 &p4 [[buffer(7)]],
                             constant float4 &p5 [[buffer(8)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1920u || gid.y >= 1080u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    constexpr sampler nearS(coord::normalized, filter::nearest, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(1920.0, 1080.0);
    int hm = int(hudMask.x + 0.5);
    for (int hi = 0; hi < 4; ++hi) {
        if (((hm >> hi) & 1) != 0) {
            float4 r = hudRects[hi];
            if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) {
                dst.write(srcOrig.sample(lin, uv, level(0.0)), gid); return;
            }
        }
    }
    if (blackTex.sample(lin, float2(0.5, 0.5)).r > 0.5) { dst.write(srcOrig.sample(lin, uv, level(0.0)), gid); return; }
    float breath = max(p3.w, 0.5);
    float2 uvD = 0.5 + (uv - 0.5) / breath;

    // 6740: Hintergrund = 3 starre Tiefenbaender (fern/mittel/nah), jedes nur mit eigenem Shift.
    // Kein Per-Pixel-Warp innerhalb eines Bandes -> kein Texturschwimmen; Bänder erzeugen Diorama-Tiefe.
    float D = max(p0.z, 1.0);
    float zbg = p2.z + 0.5 * p2.w;
    float2 shiftBg = float2(pxL3dShiftX(p0.x, zbg, D, p1.z), pxL3dShiftY(p0.y, zbg, D, p1.w));
    float bgScale = max(p3.z, 1.0);
    float2 uvBg = 0.5 + (uvD - shiftBg - 0.5) / bgScale;
    float2 bgUv = clamp(uvBg, float2(0.0), float2(1.0));
    float4 bg;
    if (p2.x > 0.01) {
        bg = bgDofTex.sample(lin, bgUv, level(0.0));
    } else {
        bool gotBg = false;
        for (int lk = 2; lk >= 0; --lk) {
            float dnk = (float(lk) + 0.5) / 3.0;
            float zk = p2.z + p2.w * dnk;
            float2 shk = float2(pxL3dShiftX(p0.x, zk, D, p1.z), pxL3dShiftY(p0.y, zk, D, p1.w));
            float2 uvk = uvD - shk;
            if (uvk.x < 0.0 || uvk.x > 1.0 || uvk.y < 0.0 || uvk.y > 1.0) continue;
            float4 mk = layerMask.sample(nearS, uvk, level(0.0));
            float has = (lk == 0) ? mk.r : ((lk == 1) ? mk.g : mk.b);
            if (has > 0.5) {
                float2 cuv = clamp(uvk, float2(0.0), float2(1.0));
                float4 mm = matteTex.sample(lin, cuv, level(0.0));
                float fgA = max(max(mm.r, mm.g), max(mm.b, mm.a));
                bg = (fgA > 0.02) ? fillTex.sample(lin, cuv, level(0.0)) : srcOrig.sample(lin, cuv, level(0.0));
                // 6741 Depth Cinema Grade: ferne BG-Layer leichte Entsaettigung/Kontrast/Kuehltint, FG unberuehrt.
                if (p4.x > 0.5) {
                    float fk = (lk == 0) ? 0.85 : ((lk == 1) ? 0.50 : 0.18);
                    float Y = dot(bg.rgb, float3(0.2126, 0.7152, 0.0722));
                    float satF = 1.0 + (p4.y - 1.0) * fk;
                    float conF = 1.0 + (p4.z - 1.0) * fk;
                    float3 c = float3(Y) + (bg.rgb - float3(Y)) * satF;
                    c = 0.5 + (c - 0.5) * conF;
                    c *= float3(1.0 - 0.6 * p4.w * fk, 1.0, 1.0 + p4.w * fk);
                    bg.rgb = c;
                }
                gotBg = true;
                break;
            }
        }
        if (!gotBg) {
            float4 mm = matteTex.sample(lin, bgUv, level(0.0));
            float fgA = max(max(mm.r, mm.g), max(mm.b, mm.a));
            bg = (fgA > 0.02) ? fillTex.sample(lin, bgUv, level(0.0)) : srcOrig.sample(lin, bgUv, level(0.0));
        }
    }
    bg.a = 1.0;
    float zf = inst[32];
    float haze = clamp(max(p2.y, 0.0) * smoothstep(20.0, 65.0, zf - zbg), 0.0, 0.1);
    float luma = dot(bg.rgb, float3(0.2126, 0.7152, 0.0722));
    float3 atm = float3(luma * 0.92 + 0.04);
    bg.rgb = mix(bg.rgb, atm, haze);
    // Kontaktschatten: weiche dunkle Silhouette schraeg unter/hinter der Vordergrundkarte.
    float shadowK = clamp(p3.y, 0.0, 0.8);
    if (shadowK > 0.001) {
        float2 shUv = clamp(uvD - float2(0.006, 0.010), float2(0.0), float2(1.0));
        float sh = projAlphaTex.sample(lin, shUv, level(0.0)).r;
        bg.rgb *= (1.0 - shadowK * sh);
    }
    if (p5.x > 0.5) {
        float4 pt = partTex.sample(lin, clamp(uvD, float2(0.0), float2(1.0)), level(0.0));
        float lumBg = dot(bg.rgb, float3(0.2126, 0.7152, 0.0722));
        float vis = 0.35 + 0.65 * (1.0 - smoothstep(0.10, 0.65, lumBg));
        bg.rgb += pt.rgb * (p5.y * vis);
    }
    float3 outRgb = bg.rgb;

    uint2 pg = uint2(min(gid.x >> 1, 959u), min(gid.y >> 1, 539u));
    uint pid = projIdTex.read(pg).r;
    if (pid >= 1u && pid <= 4u) {
        uint slot = pid - 1u;
        int base = int(slot) * 8;
        float area = inst[base + 3];
        if (area > 1e-6) {
            float zi = inst[base + 0];
            float cx = inst[base + 1];
            float cy = inst[base + 2];
            float dnmed = inst[base + 4];
            float halfW = inst[base + 6];
            float halfH = inst[base + 7];
            float g = pxL3dGain(p0.x, p0.y, D, zi, cx, cy, halfW, halfH, p0.w, p1.x,
                                p1.y, p1.z, p1.w, p2.z + 0.5 * p2.w);
            float sRaw = 1.0 + p0.w * (D / max(D - zi, 1.0) - 1.0);
            sRaw = clamp(sRaw, 1.0, max(p1.x, 1.0));
            float si = 1.0 + (sRaw - 1.0) * g;
            float2 shiftI = float2(pxL3dShiftX(p0.x, zi, D, p1.z), pxL3dShiftY(p0.y, zi, D, p1.w)) * g;
            float2 ctr = float2(cx, cy);
            float2 uvS = ctr + (uvD - shiftI - ctr) / max(si, 1e-3);
            if (uvS.x >= 0.0 && uvS.x <= 1.0 && uvS.y >= 0.0 && uvS.y <= 1.0) {
                float4 m = matteTex.sample(lin, uvS, level(0.0));
                float a = clamp(pxL3dSampleMatteChannel(m, slot), 0.0, 1.0);
                float2 uvC = uvS;
                if (p3.x > 0.0) {
                    float dn = dnTex.sample(lin, uvS, level(0.0)).r;
                    float rel = clamp((dn - dnmed) * 40.0, -40.0, 40.0);
                    float zp = zi + p3.x * rel;
                    float2 shiftP = float2(pxL3dShiftX(p0.x, zp, D, p1.z), pxL3dShiftY(p0.y, zp, D, p1.w)) * g;
                    uvC = ctr + (uvD - shiftP - ctr) / max(si, 1e-3);
                    if (uvC.x < 0.0 || uvC.x > 1.0 || uvC.y < 0.0 || uvC.y > 1.0) uvC = uvS;
                }
                float4 fg = srcOrig.sample(lin, clamp(uvC, float2(0.0), float2(1.0)), level(0.0));
                // 6741 Depth Light Wrap: nur am weichen Matte-Rand leichtes Hintergrundlicht in FG mischen.
                float wrapK = clamp(p5.z, 0.0, 0.5);
                if (wrapK > 0.001 && a > 0.001 && a < 0.999) {
                    float edge = clamp(4.0 * a * (1.0 - a), 0.0, 1.0);
                    fg.rgb = mix(fg.rgb, bg.rgb, wrapK * edge);
                }
                outRgb = mix(bg.rgb, fg.rgb, a);
            }
        }
    }
    dst.write(float4(outRgb, 1.0), gid);
}

// Diagnose-Framedump: finaler Composite -> RGBA8 1280x720 (Shared-Textur fuer CPU-JPEG).
kernel void px_l3d_cap8(texture2d<float, access::sample> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float3 col = clamp(src.sample(lin, uv, level(0.0)).rgb, 0.0, 1.0);
    dst.write(float4(pow(col, float3(1.0 / 2.2)), 1.0), gid);
}

// 6740: Hintergrund in 3 Tiefenbaender (RGBA8: R=fern, G=mittel, B=nah) aus dN.
kernel void px_l3d_layers(texture2d<float, access::read> dnTex [[texture(0)]],
                          texture2d<float, access::write> layerOut [[texture(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    float dn = clamp(dnTex.read(gid).r, 0.0, 1.0);
    float4 m = float4(0.0);
    if (dn < 0.3333) m.r = 1.0;
    else if (dn < 0.6667) m.g = 1.0;
    else m.b = 1.0;
    layerOut.write(m, gid);
}

// 6740: globale Hintergrund-Durchschnittsfarbe aus der groebsten Push-Pull-Stufe (16x16 Grid).
kernel void px_l3d_pp_avg(texture2d<float, access::read> colorIn [[texture(0)]],
                          texture2d<float, access::read> weightIn [[texture(1)]],
                          texture2d<float, access::write> avgOut [[texture(2)]],
                          constant float4 &p0 [[buffer(0)]],
                          uint tid [[thread_position_in_grid]]) {
    if (tid >= 1u) return;
    uint w = uint(max(p0.x, 1.0)); uint h = uint(max(p0.y, 1.0));
    int gn = int(clamp(p0.z, 1.0, 32.0));
    float4 sumC = float4(0.0); float sumW = 0.0;
    for (int gy = 0; gy < gn; ++gy) {
        uint y = uint((float(gy) + 0.5) / float(gn) * float(h));
        if (y >= h) y = h - 1u;
        for (int gx = 0; gx < gn; ++gx) {
            uint x = uint((float(gx) + 0.5) / float(gn) * float(w));
            if (x >= w) x = w - 1u;
            float wgt = weightIn.read(uint2(x, y)).r;
            if (wgt > 0.0) { sumC += colorIn.read(uint2(x, y)) * wgt; sumW += wgt; }
        }
    }
    float4 avg = (sumW > 1e-4) ? (sumC / sumW) : float4(0.35, 0.35, 0.35, 0.0);
    avgOut.write(avg, uint2(0, 0));
}

// 6741: Depth-Layer Particle Field (24 Partikel: prep berechnet 24 Positionen, splat zeichnet weiche Punkte).
inline float pxL3dHash(float n) {
    return fract(sin(n * 12.9898 + 78.233) * 43758.5453);
}
kernel void px_l3d_part_prep(device float4 *parts [[buffer(0)]],
                             constant float4 &p0 [[buffer(1)]],
                             constant float4 &p1 [[buffer(2)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid >= 24u) return;
    float fi = float(tid);
    float h1 = pxL3dHash(fi * 1.73 + 0.11);
    float h2 = pxL3dHash(fi * 3.17 + 0.57);
    float h3 = pxL3dHash(fi * 5.31 + 0.93);
    float h4 = pxL3dHash(fi * 7.07 + 0.29);
    float h5 = pxL3dHash(fi * 9.41 + 0.61);
    // Tiefenebenen: fern -38, mittel -22, nah -8 (alle hinter FG)
    float z = (tid < 10u) ? -38.0 : ((tid < 19u) ? -22.0 : -8.0);
    float t = p0.w;
    float speed = max(p1.w, 0.0);
    float vx = (h4 - 0.5) * 0.0016 * speed; // normierte uv/s
    float vy = (h5 - 0.5) * 0.0012 * speed;
    float bx = h1 + vx * t;
    float by = h2 + vy * t;
    // wrap in [0.02,0.98]
    bx = bx - floor(bx / 0.96) * 0.96 + 0.02;
    by = by - floor(by / 0.96) * 0.96 + 0.02;
    float D = max(p0.z, 1.0);
    bx += pxL3dShiftX(p0.x, z, D, p1.x);
    by += pxL3dShiftY(p0.y, z, D, p1.y);
    bx = clamp(bx, 0.0, 1.0); by = clamp(by, 0.0, 1.0);
    // Radius in 480x270-Texturpixeln (wird auf 1080p hochskaliert)
    float radius = (tid < 10u) ? (0.55 + 0.35 * h3) : ((tid < 19u) ? (0.75 + 0.45 * h3) : (1.0 + 0.55 * h3));
    float alpha = clamp(p1.z * (0.55 + 0.45 * h4), 0.0, 0.30);
    parts[tid] = float4(bx * 480.0, by * 270.0, radius, alpha);
}
kernel void px_l3d_part_splat(device float4 *parts [[buffer(0)]],
                              texture2d<float, access::write> outTex [[texture(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 480u || gid.y >= 270u) return;
    float2 px = float2(gid) + 0.5;
    float3 sum = float3(0.0);
    for (int i = 0; i < 24; ++i) {
        float4 pr = parts[i];
        float2 d = px - pr.xy;
        float r2 = dot(d, d);
        float rr = pr.z * 1.6;
        if (r2 > rr * rr) continue;
        float dist = sqrt(r2);
        float a = 1.0 - smoothstep(0.0, rr, dist);
        float core = 1.0 - smoothstep(0.0, max(pr.z * 0.45, 0.35), dist);
        sum += float3(1.0, 0.94, 0.84) * (a * 0.55 + core * 0.45) * pr.w;
    }
    outTex.write(float4(sum, 1.0), gid);
}

// ============================================================================
// IQ-080  Orbit-3D (O3D): Vollbild-3D aus dichter Tiefe (Depth-Anything V2)
// Virtual-Camera-Orbit: jedes Pixel wird nach seiner Tiefe projiziert,
// Hintergrund wird per Push-Pull-Inpainting freigelegt (kein Ghosting).
// ============================================================================
struct PXO3DVert { float2 uv; float dn; float z; float4 clip; };

// IQ-091 6766s: Zeitliche Glaettung des Parallax-Tiefenfelds (EMA) gegen Flimmern bei starkem Parallax
// IQ-091 6766u (ChatGPT-Plan Build 2): Temporal Depth Guard - Historie verwerfen bei Tiefenkanten (lokale Streuung)
// und bei grosser Abweichung zur aktuellen Tiefe (Bewegung/Objektwechsel) -> kein Nachlauf, stabile Kanten
kernel void px_o3d_depth_ema(texture2d<float, access::read> cur [[texture(0)]],
                             texture2d<float, access::sample> prev [[texture(1)]],
                             texture2d<float, access::write> outT [[texture(2)]],
                             constant float4 &p0 [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    float c = cur.read(gid).r;
    if (!isfinite(c)) c = 0.0;
    float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float p = prev.sample(lin, uv, level(0.0)).r;
    if (!isfinite(p)) p = c;
    // IQ-091 6782: Neighborhood-Clamping (TAA-Stil) - die Historie darf nicht aus dem lokalen 3x3-Bereich
    // des aktuellen Bildes laufen. Glaettet (weniger Flimmern) UND verhindert Nachziehen/Nachschatten.
    {
        int ix = int(gid.x), iy = int(gid.y);
        float mn = c, mx = c;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int qx = min(max(ix + dx, 0), 959), qy = min(max(iy + dy, 0), 539);
                float v = cur.read(uint2(uint(qx), uint(qy))).r;
                if (!isfinite(v)) v = c;
                mn = min(mn, v); mx = max(mx, v);
            }
        }
        float tol = 0.008;
        p = clamp(p, mn - tol, mx + tol);
    }
    float a = clamp(p0.x, 0.01, 1.0);
    float k = 0.0;
    if (p0.z > 0.0005) {
        float g = max(p0.z, 0.005);
        float diff = fabs(c - p);
        k = smoothstep(g * 0.5, g, diff);
        // Kanten-Guard: lokale Tiefenstreuung (3x3-Kreuz) -> an harten Tiefenkanten keine Historie
        uint xm = (gid.x > 0u) ? gid.x - 1u : gid.x;
        uint xp = (gid.x < 959u) ? gid.x + 1u : gid.x;
        uint ym = (gid.y > 0u) ? gid.y - 1u : gid.y;
        uint yp = (gid.y < 539u) ? gid.y + 1u : gid.y;
        float cL = cur.read(uint2(xm, gid.y)).r; if (!isfinite(cL)) cL = c;
        float cR = cur.read(uint2(xp, gid.y)).r; if (!isfinite(cR)) cR = c;
        float cU = cur.read(uint2(gid.x, ym)).r; if (!isfinite(cU)) cU = c;
        float cD = cur.read(uint2(gid.x, yp)).r; if (!isfinite(cD)) cD = c;
        float spread = max(max(cL, cR), max(cU, cD)) - min(min(cL, cR), min(cU, cD));
        float kEdge = smoothstep(g * 0.5, g, spread);
        k = max(k, kEdge);
    }
    float hw = (p0.y > 0.5) ? ((1.0 - a) * (1.0 - k)) : 0.0;
    float o = c * (1.0 - hw) + p * hw;
    outT.write(float4(o, 0.0, 0.0, 1.0), gid);
}

// (1) Lokales Tiefen-Minimum horizontal (960x540), Radius R in Texeln
kernel void px_o3d_min_h(texture2d<float, access::read> depthIn [[texture(0)]],
                         texture2d<float, access::write> outT [[texture(1)]],
                         constant float4 &p0 [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    int R = int(p0.x + 0.5); if (R < 1) R = 1; if (R > 24) R = 24;
    float m = 2.0;
    for (int k = -R; k <= R; ++k) {
        int x = clamp(int(gid.x) + k, 0, 959);
        float d = depthIn.read(uint2(uint(x), gid.y)).r;
        if (isfinite(d)) m = min(m, d);
    }
    if (m > 1.5) m = 0.0;
    outT.write(float4(clamp(m, 0.0, 1.0), 0.0, 0.0, 1.0), gid);
}

// (2) Lokales Tiefen-Minimum vertikal -> Fenster-Minimum (2R+1)^2
kernel void px_o3d_min_v(texture2d<float, access::read> minH [[texture(0)]],
                         texture2d<float, access::write> outT [[texture(1)]],
                         constant float4 &p0 [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    int R = int(p0.x + 0.5); if (R < 1) R = 1; if (R > 24) R = 24;
    float m = 2.0;
    for (int k = -R; k <= R; ++k) {
        int y = clamp(int(gid.y) + k, 0, 539);
        float d = minH.read(uint2(gid.x, uint(y))).r;
        if (isfinite(d)) m = min(m, d);
    }
    if (m > 1.5) m = 0.0;
    outT.write(float4(clamp(m, 0.0, 1.0), 0.0, 0.0, 1.0), gid);
}

// (3) Tiefen-Normalisierung + FG-Band-Maske: dnBuf[vid]=dn (0 fern..1 nah),
//     dbgTex: r = Hintergrund-Tiefe (fuer FG-Band: lokales Minimum), g = Maske, b = dn
kernel void px_o3d_prep(texture2d<float, access::read> depthIn [[texture(0)]],
                        texture2d<float, access::read> minV [[texture(1)]],
                        device float *stats [[buffer(0)]],
                        device float *dnOut [[buffer(1)]],
                        texture2d<float, access::write> dbgOut [[texture(2)]],
                        constant float4 &p0 [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    uint vid = gid.y * 960u + gid.x;
    float q05 = stats[8]; float q95 = stats[9];
    if (stats[10] > 0.0 || stats[11] > 0.0) { q05 = stats[10]; q95 = stats[11]; }
    float span = max(q95 - q05, 0.05);
    float dRaw = depthIn.read(gid).r;
    float mRaw = minV.read(gid).r;
    if (!isfinite(dRaw)) dRaw = q05;
    if (!isfinite(mRaw)) mRaw = dRaw;
    float dn = clamp((dRaw - q05) / span, 0.0, 1.0);
    float dnMin = clamp((mRaw - q05) / span, 0.0, 1.0);
    float thr = max(p0.x, 0.0);
    float mask = smoothstep(thr * 0.6, thr * 1.4, dn - dnMin);   // IQ-084: weiche Maske (kein 15-Hz-Hartschalten)
    float dbg = dnMin;
    dnOut[vid] = dn;
    dbgOut.write(float4(dbg, mask, dn, 1.0), gid);
}

// (3b) IQ-091 6760: Perzentil-Normalisierung (q05/q95) gegen Pumpen sichern:
//      langsamer EMA ueber st[14]/st[15] + Begrenzung der Aenderung pro Update.
//      st[10]/st[11] werden ueberschrieben, damit prep (und Telemetrie) den stabilen Wert nutzen.
kernel void px_o3d_stats_stab(device float *st [[buffer(0)]],
                              constant float4 &p0 [[buffer(1)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= 1u) return;
    float a = clamp(p0.x, 0.001, 1.0);
    float m = clamp(p0.y, 0.0005, 0.05);
    float n05 = st[10]; float n95 = st[11];
    if (!(n05 > 0.0) && !(n95 > 0.0)) return;
    float p05 = st[14]; float p95 = st[15];
    if (!(p05 > 0.0) && !(p95 > 0.0)) { st[14] = n05; st[15] = n95; return; }
    float o05 = p05 + clamp(n05 - p05, -m, m) * a;
    float o95 = p95 + clamp(n95 - p95, -m, m) * a;
    st[14] = o05; st[15] = o95;
    st[10] = o05; st[11] = o95;
}

// (3c) IQ-091 6760: stabile Pop-Maske (960x540, R16F):
//      3x3-geglaettete Tiefe -> weiche Schwelle -> Hysterese-EMA (Attack/Release) + Totzone.
//      p0 = { lo, hi, attack, release }, p1.x = 1 wenn Vorzustand gueltig (sonst direkt Zielwert).
kernel void px_o3d_pop(texture2d<float, access::sample> dbg [[texture(0)]],
                       texture2d<float, access::sample> prevPop [[texture(1)]],
                       texture2d<float, access::write> outPop [[texture(2)]],
                       constant float4 &p0 [[buffer(0)]],
                       constant float4 &p1 [[buffer(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 W = float2(960.0, 540.0);
    float2 uv = (float2(gid) + 0.5) / W;
    float2 tx = 1.5 / W;
    float s = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            s += clamp(dbg.sample(lin, uv + float2(float(i), float(j)) * tx, level(0.0)).b, 0.0, 1.0);
        }
    }
    float dn = s / 9.0;
    // IQ-091 6761: BINAERE Pop-Maske mit Hysterese statt kontinuierlichem EMA-Feld.
    // Kontinuierliche Werte erzeugten ein wanderndes Skalierungsfeld (Subpixel-Resampling ->
    // Text-/Kantenflimmern, "Atmen"). Binaer ist der Pop innerhalb eines Objekts ein KONSTANTER
    // radialer Offset; nur an der Silhouette wechselt der Zustand (2-Texel-Rampe durch Bilinear).
    float lo = p0.x; float hi = p0.y;
    float onThr = mix(lo, hi, 0.72);
    float offThr = mix(lo, hi, 0.30);
    // Kanten-Guard: an harten Tiefenkanten (lokale Streuung) Zustand einfrieren -> kein Flackern der Silhouette
    float mn = 1.0; float mx = 0.0;
    for (int j2 = -1; j2 <= 1; ++j2) {
        for (int i2 = -1; i2 <= 1; ++i2) {
            float v2 = clamp(dbg.sample(lin, uv + float2(float(i2), float(j2)) * tx, level(0.0)).b, 0.0, 1.0);
            mn = min(mn, v2); mx = max(mx, v2);
        }
    }
    float edgeHard = smoothstep(0.10, 0.26, mx - mn);
    float prev = (p1.x > 0.5) ? clamp(prevPop.sample(lin, uv, level(0.0)).r, 0.0, 1.0) : 0.0;
    float o;
    if (p1.x < 0.5) {
        o = (dn > onThr) ? 1.0 : 0.0;
    } else if (edgeHard > 0.5) {
        o = prev;                       // Silhouette: Zustand halten
    } else if (dn > onThr) {
        o = 1.0;
    } else if (dn < offThr) {
        o = 0.0;
    } else {
        o = prev;                       // Hysterese-Band: Zustand halten
    }
    outPop.write(float4(clamp(o, 0.0, 1.0), clamp(o, 0.0, 1.0), clamp(o, 0.0, 1.0), 1.0), gid);
}

// (4) Quellbild 1920x1080 -> 960x540, premultipliziert mit Gewicht (1-Maske)
kernel void px_o3d_down(texture2d<float, access::sample> src [[texture(0)]],
                        texture2d<float, access::sample> dbg [[texture(1)]],
                        texture2d<float, access::write> pyr0 [[texture(2)]],
                        constant float4 &p0 [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);
    constexpr sampler sml(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv00 = (float2(gid) * 2.0 + float2(0.5, 0.5)) / float2(1920.0, 1080.0);
    float2 st = float2(1.0 / 1920.0, 1.0 / 1080.0);
    float3 c0 = src.sample(s, uv00).rgb;
    float3 c1 = src.sample(s, uv00 + float2(st.x, 0.0)).rgb;
    float3 c2 = src.sample(s, uv00 + float2(0.0, st.y)).rgb;
    float3 c3 = src.sample(s, uv00 + float2(st.x, st.y)).rgb;
    float3 c = 0.25 * (c0 + c1 + c2 + c3);
    float m = 0.0;
    if (p0.x > 0.5) {
        // IQ-091 6766o: Maske mit Alignment-Offset (p0.yz) sampeln -> Platte folgt der aktuellen Objektposition
        float2 uvm = (float2(gid) + 0.5) / float2(960.0, 540.0) - float2(p0.y, p0.z);
        m = clamp(dbg.sample(sml, uvm, level(0.0)).g, 0.0, 1.0);
    } else {
        m = clamp(dbg.read(gid).g, 0.0, 1.0);
    }
    float w = 1.0 - m;
    if (p0.x < 0.5) w = 1.0;
    pyr0.write(float4(c * w, w), gid);
}

// (5) Push-Pull Pull: 2x2-Mittel (premultipliziertes RGBA)
kernel void px_o3d_pp_down(texture2d<float, access::read> src [[texture(0)]],
                           texture2d<float, access::write> dst [[texture(1)]],
                           constant float4 &p0 [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint dw = dst.get_width(); uint dh = dst.get_height();
    uint sw = src.get_width(); uint sh = src.get_height();
    if (gid.x >= dw || gid.y >= dh) return;
    uint x0 = min(gid.x * 2u, sw - 1u); uint x1 = min(gid.x * 2u + 1u, sw - 1u);
    uint y0 = min(gid.y * 2u, sh - 1u); uint y1 = min(gid.y * 2u + 1u, sh - 1u);
    float4 c = 0.25 * (src.read(uint2(x0, y0)) + src.read(uint2(x1, y0)) + src.read(uint2(x0, y1)) + src.read(uint2(x1, y1)));
    dst.write(c, gid);
}

// (6) Push-Pull Push: eigene Farbe + (1-alpha) * groebere Fuellung
// IQ-091 6766c: mittlere Hintergrundfarbe (1 Thread) fuer Platten-Fallback (nie schwarze Loecher)
kernel void px_o3d_mean(texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid >= 1u) return;
    uint w = src.get_width(); uint h = src.get_height();
    float3 sum = float3(0.0); float sa = 0.0;
    for (uint y = 0; y < h; ++y) {
        for (uint x = 0; x < w; ++x) {
            float4 c = src.read(uint2(x, y));
            sum += c.rgb; sa += c.a;
        }
    }
    float3 mean = sum / max(sa, 1e-4);
    dst.write(float4(mean, 0.0), uint2(0));
}

// IQ-091 6769e: Jump-Flood-Nearest-Valid - jetzt volle 960x540-Aufloesung (10 Jumps) + Seed-Erosion
// (Seeds nur wo Maske <0.08 im Umfeld +-4 px -> keine Objektfarbe als Fill-Quelle, keine 2x2-Bloecke).
kernel void px_o3d_jfa_init(texture2d<float, access::sample> maskT [[texture(0)]],
                            texture2d<uint, access::write> outJump [[texture(1)]],
                            constant float4 &p0 [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    constexpr sampler ns(coord::normalized, filter::nearest, address::clamp_to_edge);
    float2 tx = 1.0 / float2(960.0, 540.0);
    float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0) - float2(p0.x, p0.y);
    // Kanal waehlbar (p0.z: 0 = .r Objektmaske, 1 = .g Near-Maske aus dbg)
    float ch = step(0.5, p0.z);
    float4 q0 = maskT.sample(ns, uv, level(0.0));
    float mxv = mix(q0.r, q0.g, ch);
    for (int r = 1; r <= 2; ++r) {
        float d = float(r) * 2.0;
        float4 qa = maskT.sample(ns, uv + float2(d * tx.x, 0.0), level(0.0));
        float4 qb = maskT.sample(ns, uv - float2(d * tx.x, 0.0), level(0.0));
        float4 qc = maskT.sample(ns, uv + float2(0.0, d * tx.y), level(0.0));
        float4 qd = maskT.sample(ns, uv - float2(0.0, d * tx.y), level(0.0));
        mxv = max(mxv, max(max(mix(qa.r, qa.g, ch), mix(qb.r, qb.g, ch)), max(mix(qc.r, qc.g, ch), mix(qd.r, qd.g, ch))));
    }
    uint2 best = (mxv < 0.08) ? uint2(gid.x, gid.y) : uint2(65535u, 65535u);
    outJump.write(uint4(best, 0u, 0u), gid);
}
kernel void px_o3d_jfa_step(texture2d<uint, access::read> inJ [[texture(0)]],
                            texture2d<uint, access::write> outJ [[texture(1)]],
                            constant float4 &p0 [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    int stepJ = int(p0.x + 0.5);
    float2 here = float2(float(gid.x), float(gid.y));
    uint2 best = inJ.read(gid).xy;
    float bd = 1e30f;
    if (best.x != 65535u) { float2 d = float2(best) - here; bd = dot(d, d); }
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            if (i == 0 && j == 0) continue;
            int qx = int(gid.x) + i * stepJ, qy = int(gid.y) + j * stepJ;
            if (qx < 0 || qx >= 960 || qy < 0 || qy >= 540) continue;
            uint2 s = inJ.read(uint2((uint)qx, (uint)qy)).xy;
            if (s.x == 65535u) continue;
            float2 d = float2(s) - here;
            float d2 = dot(d, d);
            if (d2 < bd) { bd = d2; best = s; }
        }
    }
    outJ.write(uint4(best, 0u, 0u), gid);
}
kernel void px_o3d_jfa_fill(texture2d<uint, access::read> jumpT [[texture(0)]],
                            texture2d<float, access::sample> srcOrig [[texture(1)]],
                            texture2d<float, access::write> nvOut [[texture(2)]],
                            texture2d<float, access::sample> meanT [[texture(3)]],
                            constant float4 &p0 [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    uint2 s = jumpT.read(gid).xy;
    float3 col;
    // IQ-091 6766x: Fill-Distanz begrenzen (p0.x in 960er-Pixeln); zu weit -> mittlere BG-Farbe statt fremder Textur
    // IQ-091 6766z: Konfidenz (alpha) = 1 - dist/maxDist bei gueltigem nahen Seed, 0 bei zu weit/ungueltig
    float dist = 1e9;
    if (s.x != 65535u) dist = length(float2((float)gid.x, (float)gid.y) - float2((float)s.x, (float)s.y));
    int valid = (s.x != 65535u) ? 1 : 0;
    float conf = 1.0;
    if (valid && p0.x > 0.5f) {
        if (dist > p0.x) valid = 0;
        else conf = clamp(1.0 - dist / p0.x, 0.0, 1.0);
    }
    if (!valid) {
        col = meanT.sample(lin, float2(0.5, 0.5), level(0.0)).rgb;
        conf = 0.0;
    } else {
        float2 suv = (float2((float)s.x, (float)s.y) + 0.5) / float2(960.0, 540.0);
        col = srcOrig.sample(lin, suv, level(0.0)).rgb;
    }
    nvOut.write(float4(col, conf), gid);
}

// (6b) Push-Pull Push: eigene Farbe + (1-alpha) * groebere Fuellung; bei leerer Fuellung globale mittlere BG-Farbe
kernel void px_o3d_pp_up(texture2d<float, access::sample> coarse [[texture(0)]],
                         texture2d<float, access::read> own [[texture(1)]],
                         texture2d<float, access::write> dst [[texture(2)]],
                         texture2d<float, access::sample> meanT [[texture(3)]],
                         constant float4 &p0 [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float4 o = own.read(gid);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float4 c = coarse.sample(s, uv);
    if (c.a < 0.02) { float4 mc = meanT.sample(s, float2(0.5, 0.5)); c = float4(mc.rgb, 0.0); }
    float a = clamp(o.a, 0.0, 1.0);
    float4 r;
    r.rgb = o.rgb + (1.0 - a) * c.rgb;
    r.a = a + (1.0 - a) * c.a;
    dst.write(r, gid);
}

// IQ-091 6766v (ChatGPT-Plan Build 3): Bikubisches Catmull-Rom-Sampling mit nur 4 Bilinear-Fetches
// (2 Samples pro Achse mit Gewichts-Zerlegung c1*lerp(p0,p1,u1)+c2*lerp(p2,p3,u2)) -> weniger Texturverlust beim Warp
inline float3 pxO3dCubicRGB(texture2d<float, access::sample> t, sampler s, float2 uv, float2 texSize) {
    float2 pos = uv * texSize - 0.5;
    float2 base = floor(pos);
    float2 f = pos - base;
    float2 f2 = f * f; float2 f3 = f2 * f;
    float2 w0 = -0.5 * f3 + f2 - 0.5 * f;
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * f;
    float2 w3 = 0.5 * f3 - 0.5 * f2;
    float2 c1 = w0 + w1;
    float2 c2 = w2 + w3;
    float2 u1 = float2((fabs(c1.x) > 1e-5) ? (w1.x / c1.x) : 0.5, (fabs(c1.y) > 1e-5) ? (w1.y / c1.y) : 0.5);
    float2 u2 = float2((fabs(c2.x) > 1e-5) ? (w3.x / c2.x) : 0.5, (fabs(c2.y) > 1e-5) ? (w3.y / c2.y) : 0.5);
    float2 x1 = float2((base.x - 0.5 + u1.x) / texSize.x, (base.y - 0.5 + u1.y) / texSize.y);
    float2 x2 = float2((base.x + 1.5 + u2.x) / texSize.x, (base.y + 1.5 + u2.y) / texSize.y);
    float3 sA = t.sample(s, float2(x1.x, x1.y), level(0.0)).rgb;
    float3 sB = t.sample(s, float2(x2.x, x1.y), level(0.0)).rgb;
    float3 sC = t.sample(s, float2(x1.x, x2.y), level(0.0)).rgb;
    float3 sD = t.sample(s, float2(x2.x, x2.y), level(0.0)).rgb;
    return c1.x * c1.y * sA + c2.x * c1.y * sB + c1.x * c2.y * sC + c2.x * c2.y * sD;
}


// 6723b: Lanczos-2 (4-Tap, 4 Bilinear-Fetches) mit schneller Polynom-Naeherung (kein sin, keine Schleifen)
inline float pxO3dFastSinPi(float t) { // t in [0, pi]
    float t2 = t * t;
    return t * (1.0 - t2 * (0.16666667 - t2 * (0.0083333338 - t2 * 0.0001984127)));
}
inline float pxO3dLanc2W(float x) {
    float a = abs(x);
    if (a < 1e-4) return 1.0;
    if (a >= 2.0) return 0.0;
    const float PI = 3.14159265359;
    float sFull = (a < 1.0) ? pxO3dFastSinPi(PI * a) : -pxO3dFastSinPi(PI * (a - 1.0));
    float h = 0.5 * PI * a;
    float sHalf = pxO3dFastSinPi(h);
    return (sFull / (PI * a)) * (sHalf / h);
}
inline float3 pxO3dLanczos2(texture2d<float, access::sample> t, sampler s, float2 uv, float2 texSize) {
    float2 pos = uv * texSize - 0.5;
    float2 base = floor(pos);
    float2 f = pos - base;
    float wx0 = pxO3dLanc2W(-1.0 - f.x); float wx1 = pxO3dLanc2W(-f.x); float wx2 = pxO3dLanc2W(1.0 - f.x); float wx3 = pxO3dLanc2W(2.0 - f.x);
    float wy0 = pxO3dLanc2W(-1.0 - f.y); float wy1 = pxO3dLanc2W(-f.y); float wy2 = pxO3dLanc2W(1.0 - f.y); float wy3 = pxO3dLanc2W(2.0 - f.y);
    float cx1 = wx0 + wx1; float cx2 = wx2 + wx3;
    float cy1 = wy0 + wy1; float cy2 = wy2 + wy3;
    float ux1 = (fabs(cx1) > 1e-5) ? (wx1 / cx1) : 0.5;
    float ux2 = (fabs(cx2) > 1e-5) ? (wx3 / cx2) : 0.5;
    float uy1 = (fabs(cy1) > 1e-5) ? (wy1 / cy1) : 0.5;
    float uy2 = (fabs(cy2) > 1e-5) ? (wy3 / cy2) : 0.5;
    float2 x1 = float2((base.x - 1.0 + ux1) / texSize.x, (base.y - 1.0 + uy1) / texSize.y);
    float2 x2 = float2((base.x + 1.0 + ux2) / texSize.x, (base.y + 1.0 + uy2) / texSize.y);
    float3 sA = t.sample(s, x1, level(0.0)).rgb;
    float3 sB = t.sample(s, float2(x2.x, x1.y), level(0.0)).rgb;
    float3 sC = t.sample(s, float2(x1.x, x2.y), level(0.0)).rgb;
    float3 sD = t.sample(s, x2, level(0.0)).rgb;
    float3 r = cx1 * cy1 * sA + cx2 * cy1 * sB + cx1 * cy2 * sC + cx2 * cy2 * sD;
    return max(r, float3(0.0));
}
// (7) Hintergrund-Schicht (1920x1080): Tiefen-Parallaxe + freigelegte Bereiche
//     aus der inpainted Plate (fill0) statt aus dem Original (kein Doppelbild).
// 6719: bilaterale 3x3-Glaettung des normierten Tiefenfelds (dn = dbg.b, sigma 0.05) fuer stabile FG/BG-Maske
inline float pxO3dDnSmooth(texture2d<float, access::sample> dbg, sampler lin, float2 uv) {
    float dnCe = clamp(dbg.sample(lin, uv, level(0.0)).b, 0.0, 1.0);
    float sumE = 0.0; float wsumE = 0.0;
    float2 txb = float2(1.0 / 960.0, 1.0 / 540.0);
    float inv2s2 = 1.0 / (2.0 * 0.05 * 0.05);
    for (int jj = -1; jj <= 1; jj++) {
        for (int ii = -1; ii <= 1; ii++) {
            float2 uvn = clamp(uv + float2(float(ii), float(jj)) * txb, float2(0.0), float2(1.0));
            float vE = clamp(dbg.sample(lin, uvn, level(0.0)).b, 0.0, 1.0);
            float ddE = vE - dnCe;
            float wE = exp(-(ddE * ddE) * inv2s2);
            sumE += vE * wE; wsumE += wE;
        }
    }
    return sumE / max(wsumE, 1e-5);
}

kernel void px_o3d_bg(texture2d<float, access::sample> srcOrig [[texture(0)]],
                      texture2d<float, access::sample> dbg [[texture(1)]],
                      texture2d<float, access::sample> fill0 [[texture(2)]],
                      texture2d<float, access::write> dst [[texture(3)]],
                      texture2d<float, access::sample> blackTex [[texture(4)]],
                      texture2d<float, access::sample> nvT [[texture(5)]],
                      texture2d<float, access::sample> segT [[texture(6)]],
                      texture2d<float, access::sample> popT [[texture(7)]],
                      texture2d<float, access::sample> plateC [[texture(8)]],
                      texture2d<float, access::sample> plateV [[texture(9)]],
                      constant float4 &p0 [[buffer(0)]],
                      constant float4 &p1 [[buffer(1)]],
                      constant float4 *hudRects [[buffer(2)]],
                      constant float4 &hudMask [[buffer(3)]],
                      constant float4 &p2 [[buffer(4)]],
                      constant float4 &p3 [[buffer(5)]],
                      constant float4 &q0 [[buffer(6)]],
                      constant float4 &q1 [[buffer(7)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1920u || gid.y >= 1080u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(1920.0, 1080.0);
    int hm = int(hudMask.x + 0.5);
    // 6713: HUD-Bypass nur, wenn danach eine FG-Schicht darueber gelegt wird (hudMask.y = 1). Ohne FG-Schicht
    // (px.o3d.mesh=0, keine Maske) wuerde der ungewarpete HUD-Kasten als sichtbares Rechteck ("Fenster")
    // neben dem gewarpten Bild stehen -> dann wird die HUD-Zone genauso gewarpt wie alles andere.
    if (hudMask.y > 0.5) {
        for (int hi = 0; hi < 4; ++hi) {
            if (((hm >> hi) & 1) != 0) {
                float4 r = hudRects[hi];
                if (uv.x >= r.x && uv.x <= r.z && uv.y >= r.y && uv.y <= r.w) { dst.write(srcOrig.sample(lin, uv, level(0.0)), gid); return; }
            }
        }
    }
    if (blackTex.sample(lin, float2(0.5, 0.5)).r > 0.5) { dst.write(srcOrig.sample(lin, uv, level(0.0)), gid); return; }
    // 6719 Zwei-Layer-View-Synthesis (Prototyp, ChatGPT-Plan): FG-Schicht (nah, Maske aus geglaettetem dn) um
    // q0.y px horizontal versetzt, BG-Schicht unversetzt. Freigelegter Spalt (Quelle FG, verschobene FG deckt nicht)
    // kommt aus der temporalen BG-Platte (plateC/plateV, Flow-reprojiziert), sonst lokale horizontale Restloch-Fuellung.
    if (q0.x > 0.5 && q0.y > 0.05) {
        float2 W2 = float2(1920.0, 1080.0);
        float2 pPx2 = uv * W2;
        float2 shPx = float2(q0.y, 0.0);
        float2 uvS = (pPx2 - shPx) / W2;
        float2 uvSc = clamp(uvS, float2(0.0), float2(1.0));
        float dLo = q1.x; float dHi = max(q1.y, q1.x + 0.02);
        float fillR = max(q1.z, 0.0);
        float mQ = smoothstep(dLo, dHi, pxO3dDnSmooth(dbg, lin, uv));
        float aFG = smoothstep(dLo, dHi, pxO3dDnSmooth(dbg, lin, uvSc));
        if (uvS.x < 0.0 || uvS.x > 1.0) aFG = 0.0;
        float3 c0 = srcOrig.sample(lin, uv, level(0.0)).rgb;
        float3 bgc = c0;
        if (mQ > 0.001) {
            float3 fill = c0; float fv = 0.0;
            float pv = plateV.sample(lin, uv, level(0.0)).r;
            if (pv > 0.5) { fill = plateC.sample(lin, uv, level(0.0)).rgb; fv = 1.0; }
            else if (fillR >= 1.0) {
                int R = int(fillR + 0.5);
                for (int k = 1; k <= R; ++k) {
                    float xl = pPx2.x - float(k);
                    if (xl >= 0.0) {
                        float2 uq = float2(xl / W2.x, uv.y);
                        float dq = clamp(dbg.sample(lin, uq, level(0.0)).b, 0.0, 1.0);
                        if (smoothstep(dLo, dHi, dq) < 0.5) {
                            // Spiegelung an der BG-Kante (xl - (k-1)) statt Wiederholspalte -> keine Streifen
                            float xm = clamp(xl - float(k - 1), 0.0, W2.x);
                            float2 um = float2(xm / W2.x, uv.y);
                            float dm = clamp(dbg.sample(lin, um, level(0.0)).b, 0.0, 1.0);
                            float2 uuse = (smoothstep(dLo, dHi, dm) < 0.5) ? um : uq;
                            fill = srcOrig.sample(lin, uuse, level(0.0)).rgb; fv = 1.0; break;
                        }
                    }
                    float xr = pPx2.x + float(k);
                    if (xr <= W2.x) {
                        float2 uq = float2(xr / W2.x, uv.y);
                        float dq = clamp(dbg.sample(lin, uq, level(0.0)).b, 0.0, 1.0);
                        if (smoothstep(dLo, dHi, dq) < 0.5) {
                            float xm = clamp(xr + float(k - 1), 0.0, W2.x);
                            float2 um = float2(xm / W2.x, uv.y);
                            float dm = clamp(dbg.sample(lin, um, level(0.0)).b, 0.0, 1.0);
                            float2 uuse = (smoothstep(dLo, dHi, dm) < 0.5) ? um : uq;
                            fill = srcOrig.sample(lin, uuse, level(0.0)).rgb; fv = 1.0; break;
                        }
                    }
                }
            }
            bgc = mix(c0, fill, fv * mQ);
        }
        float3 fgc;
        if (p2.x > 0.5) fgc = pxO3dCubicRGB(srcOrig, lin, uvSc, W2);
        else fgc = srcOrig.sample(lin, uvSc, level(0.0)).rgb;
        float3 col = mix(bgc, fgc, clamp(aFG, 0.0, 1.0));
        dst.write(float4(col, 1.0), gid);
        return;
    }
    float2 W = float2(1920.0, 1080.0);
    float2 pPx = uv * W;
    float2 E = p0.xy; float D = max(p0.z, 50.0);
    float zNear = p1.x; float zFar = p1.y; float zoom = max(p1.z, 1.0); float fillOn = p1.w;
    float4 db = dbg.sample(lin, uv);
    // IQ-091 6767c (ChatGPT Soft-Depth-Pop): zusaetzlicher Versatz fuer nahe Tiefenregionen (p3 = popXY, dStart, dFull)
    float pt3 = clamp((clamp(db.b, 0.0, 1.0) - p3.z) / max(p3.w - p3.z, 0.01), 0.0, 1.0);
    float popS3 = pt3 * pt3 * (3.0 - 2.0 * pt3);
    // 6713 Kantenflimmern: Pop-/Radial-Staerke aus der STABILEN Pop-Maske (px_o3d_pop: 3x3-geglaettete Tiefe,
    // Hysterese, Kanten-Guard) statt pixelweisem dn. dn-Rauschen an Silhouetten/Tiefenkanten liess die
    // Versatzstaerke frame-zu-frame springen -> Kanten flimmerten. Maske aktiv, wenn hudMask.z > 0.5.
    float popS = popS3;
    if (hudMask.z > 0.5) popS = clamp(popT.sample(lin, uv, level(0.0)).r, 0.0, 1.0);
    // 6717 "weicher Tiefen-Warp" (hudMask.w > 0.5), nach ChatGPT-Empfehlung: kantenerhaltende Glaettung des
    // Tiefenfelds (3x3, Abstand 1 Texel im 960er-Feld, bilateral auf dn mit sigma 0.05): ueber Silhouetten
    // hinweg wird NICHT gemittelt (sonst falsche Objektkante), auf Flaechen schon -> stetiges Versatzfeld
    // ohne harte Schnittlinien, Rauschen ~3x kleiner. Rampe stetig: smoothstep(popD0, popD1, dnS); keine
    // binaere Hysterese. Amplitude ueber popX/popY/radial (klein halten!).
    if (hudMask.w > 0.5) {
        float dnCe = clamp(db.b, 0.0, 1.0);
        float sumE = 0.0; float wsumE = 0.0;
        float2 txb = float2(1.0 / 960.0, 1.0 / 540.0);
        float inv2s2 = 1.0 / (2.0 * 0.05 * 0.05);
        for (int jj = -1; jj <= 1; jj++) {
            for (int ii = -1; ii <= 1; ii++) {
                float2 uvn = clamp(uv + float2(float(ii), float(jj)) * txb, float2(0.0), float2(1.0));
                float vE = clamp(dbg.sample(lin, uvn, level(0.0)).b, 0.0, 1.0);
                float ddE = vE - dnCe;
                float wE = exp(-(ddE * ddE) * inv2s2);
                sumE += vE * wE; wsumE += wE;
            }
        }
        float dnS = sumE / max(wsumE, 1e-5);
        popS = smoothstep(p3.z, p3.w, dnS);
    }
    float2 popOff3 = p3.xy * popS;
    // 6712 Immersion: radialer Tiefen-Pop ("Dolly"). Nahe Tiefenschichten werden um
    // radK (p2.w, 0..0.08) um einen Punkt leicht unter der Bildmitte nach aussen skaliert: man steht einen
    // Schritt weiter IN der Szene, hohe/nahe Strukturen (Gebaeude oben, Baeume, Strassenkanten) wirken
    // praesenter. Nur aktiv, wenn kein FG-Mesh/FastSAM darueber liegt (sonst muesste das Mesh mitziehen).
    float radK = clamp(p2.w, 0.0, 0.10);
    float2 ctrR = float2(0.5, 0.58) * W;
    float2 radOff = (pPx - ctrR) * (radK * popS);
    // IQ-091 6766t (ChatGPT): Parallax-Tiefenkurve d' = d^gamma (p0.w), mehr Staffelung im Mittelgrund ohne mehr Maximalversatz
    float pg = clamp(p0.w, 0.2, 2.0);
    // IQ-091 6774 (ChatGPT): Rand-Feather - Verschiebung an den Bildraendern auf 0 ausblenden (keine Randstreifen)
    float2 ef = smoothstep(float2(0.0), float2(0.030), uv) * smoothstep(float2(0.0), float2(0.030), float2(1.0) - uv);
    float wEdge = clamp(min(ef.x, ef.y), 0.0, 1.0);
    // IQ-091 6775: Masken-Warp-Schutz mit WEICHEM, breitem Auslauf (2.5px- und 7px-Ring):
    // in der Maske w=0 (Original), 4px ausserhalb ~0.45, ab ~9px voll -> keine sichtbare Kante um die Figur
    float prot = 0.0;
    if (p2.z > 0.5) {
        float2 txb = 1.0 / float2(960.0, 540.0);
        float mN = segT.sample(lin, uv, level(0.0)).r;
        float mW = 0.0;
        float2 oN[8] = { float2(2.5, 0.0), float2(-2.5, 0.0), float2(0.0, 2.5), float2(0.0, -2.5), float2(1.8, 1.8), float2(-1.8, 1.8), float2(1.8, -1.8), float2(-1.8, -1.8) };
        float2 oW[8] = { float2(7.0, 0.0), float2(-7.0, 0.0), float2(0.0, 7.0), float2(0.0, -7.0), float2(4.95, 4.95), float2(-4.95, 4.95), float2(4.95, -4.95), float2(-4.95, -4.95) };
        for (int pi = 0; pi < 8; ++pi) {
            mN = max(mN, segT.sample(lin, uv + oN[pi] * txb, level(0.0)).r);
            mW = max(mW, segT.sample(lin, uv + oW[pi] * txb, level(0.0)).r);
        }
        prot = smoothstep(0.05, 0.95, clamp(mN + 0.55 * mW, 0.0, 1.0));
    }
    float wprot = (1.0 - prot) * wEdge;
    float r0 = pow(clamp(db.r, 0.0, 1.0), pg);
    float z0 = mix(zFar, zNear, r0);
    float2 q = pPx + (E * (z0 / max(D - z0, 1.0)) + popOff3 - radOff) * wprot;
    float r1 = pow(clamp(dbg.sample(lin, clamp(q / W, float2(0.0), float2(1.0))).r, 0.0, 1.0), pg);
    float z1 = mix(zFar, zNear, r1);
    q = pPx + (E * (z1 / max(D - z1, 1.0)) + popOff3 - radOff) * wprot;
    float2 c = W * 0.5;
    q = c + (q - c) / zoom;
    q = mix(q, pPx, 1.0 - wprot);
    float2 uq = clamp(q / W, float2(0.0), float2(1.0));
    float3 cs;
    if (p2.x > 0.5) cs = pxO3dCubicRGB(srcOrig, lin, uq, W);
    else cs = srcOrig.sample(lin, uq, level(0.0)).rgb;
    float3 col = cs;
    // 6711: Fill nur wenn aktiv (fillOn = p1.w). Sonst wuerden fill0/nvT (nicht mehr aktualisiert) gesampelt
    // und `mix(cs, cf, 0)` koennte bei NaN in uninitialisierten Texturen das Bild vergiften.
    if (fillOn > 0.5 && wprot > 0.5) {
        float4 ds = dbg.sample(lin, uq);
        float mq = (p2.z > 0.5) ? clamp(segT.sample(lin, uq, level(0.0)).r, 0.0, 1.0) : clamp(ds.g, 0.0, 1.0);
        float4 fl = fill0.sample(lin, uq, level(0.0));
        float3 cf = fl.rgb / max(fl.a, 0.05);
        if (p2.y > 0.5) {
            // IQ-091 6766z: scharfer JFA-Nearest-Valid-Fill wo nah (Konfidenz in nv.a), Pyramide nur als Fallback
            float4 nv = nvT.sample(lin, uq, level(0.0));
            float nvc = clamp(nv.a, 0.0, 1.0);
            cf = mix(cf, nv.rgb, nvc);
        }
        col = mix(cs, cf, mq);
    }
    dst.write(float4(col, 1.0), gid);
}

// (8) FG-Mesh: Vertices (960x540) aus dnBuf + virtueller Kamera (exPx,eyPx,D)
kernel void px_o3d_verts(const device float *dnIn [[buffer(0)]],
                         device PXO3DVert *verts [[buffer(1)]],
                         constant float4 &p0 [[buffer(2)]],
                         constant float4 &p1 [[buffer(3)]],
                         constant float4 &p2 [[buffer(4)]],
                         constant float4 &p3 [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint gw = uint(max(p1.z, 2.0)); uint gh = uint(max(p1.w, 2.0));
    if (gid.x >= gw || gid.y >= gh) return;
    uint vid = gid.y * gw + gid.x;
    float dn = clamp(dnIn[vid], 0.0, 1.0);
    float2 uv = (float2(gid) + 0.5) / float2(float(gw), float(gh));
    float W = p1.x; float H = p1.y;
    float D = max(p0.z, 50.0);
    // IQ-091 6766t (ChatGPT): Parallax-Tiefenkurve d' = d^gamma (p2.z)
    float pg = clamp(p2.z, 0.2, 2.0);
    float z = mix(p2.y, p2.x, pow(dn, pg));
    float2 S = uv * float2(W, H);
    float k = z / max(D - z, 1.0);
    // IQ-091 6767c: Soft-Depth-Pop - zusaetzlicher Versatz fuer nahe Tiefen (p3 = popXY px, dStart, dFull)
    float pt3 = clamp((dn - p3.z) / max(p3.w - p3.z, 0.01), 0.0, 1.0);
    float2 popOff3 = p3.xy * (pt3 * pt3 * (3.0 - 2.0 * pt3));
    float2 O = S - p0.xy * k - popOff3;
    float camDist = D - z;
    float2 ndc = float2(2.0 * O.x / W - 1.0, 1.0 - 2.0 * O.y / H);
    float z01 = clamp((camDist - 200.0) / 400.0, 0.0, 1.0);
    PXO3DVert v;
    v.uv = uv; v.dn = dn; v.z = camDist;
    v.clip = float4(ndc.x * camDist, ndc.y * camDist, z01 * camDist, camDist);
    if (!(isfinite(v.clip.x) && isfinite(v.clip.y) && isfinite(v.clip.z) && v.clip.w > 1.0)) {
        v.clip = float4(0.0, 0.0, 1.0, 1.0); v.dn = -1.0;
    }
    verts[vid] = v;
}

// (9) FG-Index: Diagonale mit kleinerem Tiefensprung; Dreiecke ueber Tiefenkanten
//     werden verworfen (delegieren an die BG-Plate statt zu verschmieren).
kernel void px_o3d_idx(const device float *dnIn [[buffer(0)]],
                       device uint *idx [[buffer(1)]],
                       constant float4 &p0 [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint gw = 960u; uint gh = 540u;
    if (gid.x + 1u >= gw || gid.y + 1u >= gh) return;
    uint a = gid.y * gw + gid.x; uint b = a + 1u; uint c = a + gw; uint d = c + 1u;
    float da = dnIn[a]; float db = dnIn[b]; float dc = dnIn[c]; float dd = dnIn[d];
    float thr = max(p0.x, 0.001); bool discardOn = p0.y > 0.5;
    uint base = (gid.y * (gw - 1u) + gid.x) * 6u;
    uint t1a; uint t1b; uint t1c; uint t2a; uint t2b; uint t2c;
    if (fabs(da - dd) <= fabs(db - dc)) { t1a = a; t1b = d; t1c = b; t2a = a; t2b = c; t2c = d; }
    else { t1a = a; t1b = c; t1c = b; t2a = b; t2b = c; t2c = d; }
    bool v1 = true; bool v2 = true;
    if (discardOn) {
        float m1 = max(max(dnIn[t1a], dnIn[t1b]), dnIn[t1c]); float n1 = min(min(dnIn[t1a], dnIn[t1b]), dnIn[t1c]);
        float m2 = max(max(dnIn[t2a], dnIn[t2b]), dnIn[t2c]); float n2 = min(min(dnIn[t2a], dnIn[t2b]), dnIn[t2c]);
        v1 = (m1 - n1) <= thr; v2 = (m2 - n2) <= thr;
    }
    idx[base + 0] = t1a; idx[base + 1] = v1 ? t1b : t1a; idx[base + 2] = v1 ? t1c : t1a;
    idx[base + 3] = t2a; idx[base + 4] = v2 ? t2b : t2a; idx[base + 5] = v2 ? t2c : t2a;
}

struct PXO3DVOut { float4 pos [[position]]; float2 uv; };
vertex PXO3DVOut px_o3d_vs(const device PXO3DVert *verts [[buffer(0)]], uint vid [[vertex_id]]) {
    PXO3DVert v = verts[vid];
    PXO3DVOut o; o.pos = v.clip; o.uv = v.uv;
    return o;
}
fragment float4 px_o3d_fs(PXO3DVOut in [[stage_in]], texture2d<float> source [[texture(0)]],
                          constant float4 &p0 [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv2 = clamp(in.uv, float2(0.0), float2(1.0));
    if (p0.x > 0.5) return float4(pxO3dCubicRGB(source, s, uv2, float2(p0.y, p0.z)), 1.0);
    return source.sample(s, uv2, level(0.0));
}


// IQ-091 6771: FG-Ebene als scharfer Masken-Layer ueber dem gewarpten BG.
// bgT = gewarpter Hintergrund (bereits inkl. Fill), srcOrig = aktueller Frame, segT = Vision-Objektmaske (aligned).
// Die nahe Ebene wird als Ganzes um d verschoben (wie das Near-Mesh: Ausgabe uv liest Quelle uv+d) und mit
// harter Kante (smoothstep 0.35..0.65) ueber den BG gelegt -> keine Tiefen-Zerrmasche/Streifenband an der Figur.
kernel void px_o3d_fgcomp(texture2d<float, access::sample> bgT [[texture(0)]],
                          texture2d<float, access::sample> srcOrig [[texture(1)]],
                          texture2d<float, access::sample> segT [[texture(2)]],
                          texture2d<float, access::write> dst [[texture(3)]],
                          constant float4 &p0 [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1920u || gid.y >= 1080u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(1920.0, 1080.0);
    float2 d = p0.xy;
    float2 al = p0.zw;
    float2 suv = uv + d;
    float m = 0.0;
    if (suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0) m = clamp(pxO3dCubicRGB(segT, lin, clamp(suv - al, float2(0.0), float2(1.0)), float2(960.0, 540.0)).r, 0.0, 1.0);
    m = smoothstep(0.30, 0.72, m);
    float3 bg = bgT.sample(lin, uv, level(0.0)).rgb;
    float3 fg = pxO3dCubicRGB(srcOrig, lin, clamp(suv, float2(0.0), float2(1.0)), float2(1920.0, 1080.0));
    dst.write(float4(mix(bg, fg, m), 1.0), gid);
}

// (10) Diagnose-Dump: Modus 0=Farbe, 1=Grau (.r), 2=Rohteile (r,g,b), 3=Fill unpremult
kernel void px_o3d_dump(texture2d<float, access::sample> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        constant float4 &p0 [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(); uint h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    float4 c = src.sample(s, uv, level(0.0));
    int mode = int(p0.x + 0.5);
    float3 o;
    if (mode == 1) { float d = clamp(c.r, 0.0, 1.0); o = float3(d, d, d); }
    else if (mode == 2) { o = clamp(c.rgb, 0.0, 1.0); }
    else if (mode == 3) { o = pow(clamp(c.rgb / max(c.a, 0.05), 0.0, 1.0), float3(1.0 / 2.2)); }
    else { o = pow(clamp(c.rgb, 0.0, 1.0), float3(1.0 / 2.2)); }
    dst.write(float4(o, 1.0), gid);
}


// ===== IQ-081b: Statischer "Herausgeloest"-Look (kein Warp, keine Bewegung, kein Skalieren) =====
// px_o3d_gain: 960x540 Gain-Karte aus Tiefe. r = Relief-Licht-Gain, g = Rim-Licht, b = Schatten/AO (0..1). EMA-geglaettet.
inline float pxO3DdnAt(texture2d<float, access::read> t, int x, int y) {
    x = clamp(x, 0, 959); y = clamp(y, 0, 539);
    return clamp(t.read(uint2(uint(x), uint(y))).b, 0.0, 1.0);
}
inline float pxO3DmaskAt(texture2d<float, access::read> t, int x, int y) {
    x = clamp(x, 0, 959); y = clamp(y, 0, 539);
    return clamp(t.read(uint2(uint(x), uint(y))).g, 0.0, 1.0);
}
kernel void px_o3d_gain(texture2d<float, access::read> dbg [[texture(0)]],
                        texture2d<float, access::sample> prevGain [[texture(1)]],
                        texture2d<float, access::write> gainOut [[texture(2)]],
                        constant float4 &p0 [[buffer(0)]],
                        constant float4 &p1 [[buffer(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    int ix = int(gid.x); int iy = int(gid.y);
    float4 c0 = dbg.read(gid);
    float dn = clamp(c0.b, 0.0, 1.0);
    float mHere = clamp(c0.g, 0.0, 1.0);
    // --- Relief-Licht (Normale aus Tiefengradient, Licht von oben-links)
    float dL = pxO3DdnAt(dbg, ix - 1, iy); float dR = pxO3DdnAt(dbg, ix + 1, iy);
    float dU = pxO3DdnAt(dbg, ix, iy - 1); float dD = pxO3DdnAt(dbg, ix, iy + 1);
    float dL2 = pxO3DdnAt(dbg, ix - 2, iy); float dR2 = pxO3DdnAt(dbg, ix + 2, iy);
    float dU2 = pxO3DdnAt(dbg, ix, iy - 2); float dD2 = pxO3DdnAt(dbg, ix, iy + 2);
    float gx = 0.25 * (dR - dL) + 0.125 * (dR2 - dL2);
    float gy = 0.25 * (dD - dU) + 0.125 * (dD2 - dU2);
    float mL = pxO3DmaskAt(dbg, ix - 3, iy); float mR = pxO3DmaskAt(dbg, ix + 3, iy);
    float mU = pxO3DmaskAt(dbg, ix, iy - 3); float mD = pxO3DmaskAt(dbg, ix, iy + 3);
    float edgeBlock = clamp(max(max(mL + mR, mU + mD), mHere), 0.0, 1.0);
    gx = clamp(gx, -0.02, 0.02); gy = clamp(gy, -0.02, 0.02);
    float shade = clamp((gx * 0.55 + gy * 0.60) * p0.y, -0.6, 0.6);
    float gain = clamp(1.0 + p0.x * (1.0 - edgeBlock) * shade, 0.70, 1.40);
    // --- Rim-Licht: FG-Rand, dessen Licht-Nachbar (oben-links) deutlich ferner ist
    float dLt1 = pxO3DdnAt(dbg, ix - 2, iy - 3); float dLt2 = pxO3DdnAt(dbg, ix - 4, iy - 5);
    float rim = smoothstep(0.10, 0.32, dn - min(dLt1, dLt2)) * smoothstep(0.12, 0.30, dn);
    // --- Schlagschatten (Licht oben-links -> Schatten unten-rechts): naeheres Objekt oben-links?
    float sh = 0.0;
    float thr = max(p0.w, 0.04);
    int ox[6] = { 2, 4, 6, 8, 10, 12 }; int oy[6] = { 3, 5, 8, 10, 12, 15 };
    for (int oi = 0; oi < 6; ++oi) {
        int sx = ix - ox[oi]; int sy = iy - oy[oi];
        if (sx < 0 || sy < 0) continue;
        float dS = pxO3DdnAt(dbg, sx, sy);
        float v = smoothstep(thr, thr + 0.20, dS - dn) * (1.0 - 0.13 * float(oi));
        sh = max(sh, v);
    }
    sh *= (1.0 - mHere);
    // --- Kontakt/AO: irgendein deutlich naeheres Objekt im Umkreis (Ring)
    float dmax = 0.0;
    int rx[8] = { 4, -4, 0, 0, 3, 3, -3, -3 };
    int ry[8] = { 0, 0, 4, -4, 3, -3, 3, -3 };
    for (int ri = 0; ri < 8; ++ri) dmax = max(dmax, pxO3DdnAt(dbg, ix + rx[ri], iy + ry[ri]));
    float ao = smoothstep(thr, thr + 0.22, dmax - dn) * (1.0 - mHere);
    float shadow = clamp(max(sh * p1.x, ao * p1.y), 0.0, 1.0);
    float4 raw = float4(gain, clamp(rim, 0.0, 1.0), shadow, 1.0);
    // --- Zeitliche Glaettung (EMA) gegen Flackern
    float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
    float4 prev = prevGain.sample(lin, uv, level(0.0));
    float a = clamp(p0.z, 0.0, 1.0);
    float4 outv = (a >= 0.999) ? raw : mix(prev, raw, a);
    gainOut.write(outv, gid);
}

// OKLab (fuer Chromostereopsis-Farbtiefe, IQ-082)
inline float3 pxO3dLinearToOKLab(float3 c) {
    float3 lms = float3(
        0.4122214708*c.r + 0.5363325363*c.g + 0.0514459929*c.b,
        0.2119034982*c.r + 0.6806995451*c.g + 0.1073969566*c.b,
        0.0883024619*c.r + 0.2817188376*c.g + 0.6299787005*c.b);
    lms = pow(max(lms, float3(0.0)), float3(1.0 / 3.0));
    return float3(
        0.2104542553*lms.x + 0.7936177850*lms.y - 0.0040720468*lms.z,
        1.9779984951*lms.x - 2.4285922050*lms.y + 0.4505937099*lms.z,
        0.0259040371*lms.x + 0.7827717662*lms.y - 0.8086757660*lms.z);
}
inline float3 pxO3dOKLabToLinear(float3 lab) {
    float3 p = float3(
        lab.x + 0.3963377774*lab.y + 0.2158037573*lab.z,
        lab.x - 0.1055613458*lab.y - 0.0638541728*lab.z,
        lab.x - 0.0894841775*lab.y - 1.2914855480*lab.z);
    p = p * p * p;
    return float3(
         4.0767416621*p.x - 3.3077115913*p.y + 0.2309699292*p.z,
        -1.2684380046*p.x + 2.6097574011*p.y - 0.3413193965*p.z,
        -0.0041960863*p.x - 0.7034186147*p.y + 1.7076147010*p.z);
}

// ===== IQ-083: Masken-Schatten (jedes Objekt wirft weichen Schatten nach unten-rechts) =====
kernel void px_o3d_shadow_seed(texture2d<float, access::read> dbg [[texture(0)]],
                               texture2d<float, access::write> outT [[texture(1)]],
                               constant float4 &p0 [[buffer(0)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    int sx = int(gid.x) - int(p0.x + 0.5);
    int sy = int(gid.y) - int(p0.y + 0.5);
    float m = 0.0;
    if (sx >= 0 && sy >= 0 && sx < 960 && sy < 540) m = clamp(dbg.read(uint2(uint(sx), uint(sy))).g, 0.0, 1.0);
    outT.write(float4(m, 0.0, 0.0, 1.0), gid);
}
kernel void px_o3d_blur_h(texture2d<float, access::read> inT [[texture(0)]],
                          texture2d<float, access::write> outT [[texture(1)]],
                          constant float4 &p0 [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    int r = int(clamp(p0.x, 1.0, 12.0) + 0.5);
    float s = 0.0; float n = 0.0;
    for (int d = -r; d <= r; ++d) {
        int xx = clamp(int(gid.x) + d, 0, 959);
        s += inT.read(uint2(uint(xx), gid.y)).r; n += 1.0;
    }
    outT.write(float4(s / n, 0.0, 0.0, 1.0), gid);
}
kernel void px_o3d_blur_v(texture2d<float, access::read> inT [[texture(0)]],
                          texture2d<float, access::write> outT [[texture(1)]],
                          texture2d<float, access::sample> prevSh [[texture(2)]],
                          constant float4 &p0 [[buffer(0)]],
                          constant float4 &p1 [[buffer(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    int r = int(clamp(p0.x, 1.0, 12.0) + 0.5);
    float s = 0.0; float n = 0.0;
    for (int d = -r; d <= r; ++d) {
        int yy = clamp(int(gid.y) + d, 0, 539);
        s += inT.read(uint2(gid.x, uint(yy))).r; n += 1.0;
    }
    float raw = s / max(n, 1.0);
    float a = clamp(p1.x, 0.0, 1.0);
    float outv = raw;
    if (a < 0.999) {
        constexpr sampler lin2(coord::normalized, filter::linear, address::clamp_to_edge);
        float2 uv = (float2(gid) + 0.5) / float2(960.0, 540.0);
        float prev = prevSh.sample(lin2, uv, level(0.0)).r;
        outv = mix(prev, raw, a);
    }
    outT.write(float4(outv, 0.0, 0.0, 1.0), gid);
}

// IQ-091 6766d: Platte = Push-Pull (Coverage-gewichtet) + Nearest-Valid (JFA) wo Push-Pull keine Abdeckung hat
inline float3 pxO3dPlate(texture2d<float, access::sample> pp, texture2d<float, access::sample> nv, sampler s, float2 uv) {
    float4 p = pp.sample(s, uv, level(0.0));
    float c = clamp(p.a, 0.0, 1.0);
    // IQ-091 6769e: Push-Pull-RGB ist premultipliziert (rgb = Farbe*Gewicht) -> korrektes "over":
    return p.rgb + (1.0 - c) * nv.sample(s, uv, level(0.0)).rgb;
}

// px_o3d_static: Vollbild (1920x1080) ohne Warp/Resampling: Quelle * Gain + Rim + Schatten + Luftperspektive + Chromostereopsis
kernel void px_o3d_static(texture2d<float, access::sample> src [[texture(0)]],
                          texture2d<float, access::sample> dbg [[texture(1)]],
                          texture2d<float, access::sample> gainT [[texture(2)]],
                          texture2d<float, access::write> dst [[texture(3)]],
                          texture2d<float, access::sample> blackTex [[texture(4)]],
                          texture2d<float, access::sample> shadowT [[texture(5)]],
                          constant float4 &p0 [[buffer(0)]],
                          constant float4 *hudRects [[buffer(1)]],
                          constant float4 &hudMask [[buffer(2)]],
                          texture2d<float, access::sample> bloomT [[texture(6)]],
                          texture2d<float, access::sample> lumaBlurT [[texture(7)]],
                          texture2d<float, access::sample> aoT [[texture(8)]],
                          texture2d<float, access::sample> popT [[texture(9)]],
                          texture2d<float, access::sample> plateT [[texture(10)]],
                          texture2d<float, access::sample> dofT [[texture(11)]],
                          texture2d<float, access::sample> segT [[texture(12)]],
                          texture2d<float, access::sample> nvT [[texture(13)]],
                          constant float4 &p1 [[buffer(3)]],
                          constant float4 &p2 [[buffer(4)]],
                          constant float4 &p3 [[buffer(5)]],
                          constant float4 &p4 [[buffer(6)]],
                          constant float4 &p5 [[buffer(7)]],
                          constant float4 &p6 [[buffer(8)]],
                          constant float4 &p7 [[buffer(9)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1920u || gid.y >= 1080u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(1920.0, 1080.0);
    int hm = int(hudMask.x + 0.5);
    // IQ-091 6783: KEIN HUD-Fruehreturn mehr im Static-Look. Der Bypass nahm die HUD-Zone (unten links, 0..0.18 x 0.73..1.0)
    // komplett aus dem Look (Grading/Kontrast/Vignette/BG-Tonung) heraus -> sichtbares Ton-Rechteck ("verschobenes Rechteck").
    // Der HUD-Schutz gegen Verschiebung sitzt weiterhin im BG-Warp (dort wird das Originalpixel durchgereicht).
    if (blackTex.sample(lin, float2(0.5, 0.5)).r > 0.5) { dst.write(src.sample(lin, uv, level(0.0)), gid); return; }
    float popS = clamp(p6.w, 0.0, 0.12); // IQ-091 6772: alter Tiefen-Scale-Pop separat steuerbar (vorher = fgBoost -> immer an, verschmierte Kanten)
    float popW = 0.0;
    float3 c;
    if (popS > 0.0005) {
        // IQ-091 6761b: Ebenen-Pop mit QUELLEN-Maske + Hintergrund-Platte (keine Geisterkante, kein Schnitt):
        //  - nahe Ebene wird um sPop um ctrP skaliert und ueber die Platte gelegt; mN = Maske an der Quellposition srcN
        //  - wo die nahe Ebene Platz freigibt (Maske hier 1, mN 0), zeigt der Hintergrund die per Push-Pull
        //    gefuellte Platte (plateT) statt alter Near-Pixel
        //  - ausserhalb von Maske/Platte bleibt das Original texelgenau (kein Resampling)
        float2 ctrP = float2(0.5, 0.46);
        float sPop = 1.0 + popS;
        float2 srcN = ctrP + (uv - ctrP) / sPop;
        float insideN = (srcN.x >= 0.0 && srcN.x <= 1.0 && srcN.y >= 0.0 && srcN.y <= 1.0) ? 1.0 : 0.0;
        float mN = clamp(popT.sample(lin, srcN, level(0.0)).r, 0.0, 1.0) * insideN;
        float mHere = clamp(popT.sample(lin, uv, level(0.0)).r, 0.0, 1.0);
        float edgeFade = smoothstep(0.0, 0.04, uv.x) * smoothstep(0.0, 0.04, 1.0 - uv.x) * smoothstep(0.0, 0.04, uv.y) * smoothstep(0.0, 0.04, 1.0 - uv.y);
        float hudExcl = (uv.x < 0.21 && uv.y > 0.76) ? 0.0 : 1.0;
        for (int hi2 = 0; hi2 < 4; ++hi2) {
            if (((hm >> hi2) & 1) != 0) { float4 r = hudRects[hi2]; if (uv.x >= r.x - 0.02 && uv.x <= r.z + 0.02 && uv.y >= r.y - 0.02 && uv.y <= r.w + 0.02) hudExcl = 0.0; }
        }
        float prot = edgeFade * hudExcl;
        mN *= prot; mHere *= prot;
        popW = mHere;
        float3 origCol = src.sample(lin, uv, level(0.0)).rgb;
        float3 nearCol = src.sample(lin, srcN, level(0.0)).rgb;
        if (mN > 0.999) {
            c = nearCol;
        } else if (mN < 0.001) {
            c = (mHere > 0.001) ? pxO3dPlate(plateT, nvT, lin, uv) : origCol;
        } else {
            float3 baseC = (mHere > 0.001) ? pxO3dPlate(plateT, nvT, lin, uv) : origCol;
            c = mix(baseC, nearCol, mN);
        }
    } else {
        c = src.sample(lin, uv, level(0.0)).rgb;
    }
    // IQ-091 6766: FastSAM-Ebenen-Pop (p6.z = Flag): Figur mit konstanter Translation ueber Hintergrundplatte.
    // aS = verschobene Objektmaske, aH = Originalmaske; wo die Figur Platz freigibt (aH=1, aS=0) -> Platte.
    // IQ-091 6766o: p7.xy = Masken-Alignment (Versatz Snapshot->aktueller Frame), p7.z = Konfidenz (0..1).
    if (p6.z > 0.5) {
        float2 d6 = float2(p6.x, p6.y);
        float2 al7 = float2(p7.x, p7.y);
        float cf7 = smoothstep(0.08, 0.35, clamp(p7.z, 0.0, 1.0));
        float2 srcS = uv - d6;
        float aS = 0.0;
        if (srcS.x >= 0.0 && srcS.x <= 1.0 && srcS.y >= 0.0 && srcS.y <= 1.0) aS = clamp(segT.sample(lin, srcS - al7, level(0.0)).r, 0.0, 1.0) * cf7;
        float aH = clamp(segT.sample(lin, uv - al7, level(0.0)).r, 0.0, 1.0) * cf7;
        float3 fgC = src.sample(lin, srcS, level(0.0)).rgb;
        float3 bgC = c;
        if (aH > 0.001) bgC = pxO3dPlate(plateT, nvT, lin, uv);
        // IQ-091 6766o: Kontaktschatten des verschobenen Objekts auf Platte/Umgebung (Licht oben-links -> Schatten unten-rechts)
        if (cf7 > 0.001) {
            float2 shA = uv - d6 - al7 - float2(0.0025, 0.0045);
            float2 shB = uv - d6 - al7 - float2(0.0050, 0.0090);
            float sh1 = smoothstep(0.25, 0.85, clamp(segT.sample(lin, shA, level(0.0)).r, 0.0, 1.0));
            float sh2 = smoothstep(0.25, 0.85, clamp(segT.sample(lin, shB, level(0.0)).r, 0.0, 1.0));
            float sh = max(sh1, 0.55 * sh2) * (1.0 - aS) * cf7;
            bgC *= (1.0 - 0.45 * sh);
        }
        // IQ-091 6766o: dezente FG-Anhebung (Saettigung/Helligkeit) fuer Ebenentrennung, BG bleibt unveraendert
        float Yf7 = dot(fgC, float3(0.2126, 0.7152, 0.0722));
        fgC = float3(Yf7) + (fgC - float3(Yf7)) * 1.08;
        fgC = fgC * 1.02 + 0.003;
        c = mix(bgC, fgC, aS);
    }
    // IQ-091 6766w (ChatGPT Build 2A): Diagnose-Overlay der (alignten) FastSAM-Maske, ohne Verschiebung (p7.w = Flag)
    if (p7.w > 0.5) {
        float2 alo = float2(p7.x, p7.y);
        float aOv = clamp(segT.sample(lin, uv - alo, level(0.0)).r, 0.0, 1.0);
        c = mix(c, float3(0.05, 0.95, 0.35), 0.60 * aOv);
    }
    float4 gt = gainT.sample(lin, uv, level(0.0));
    float4 db = dbg.sample(lin, uv, level(0.0));
    float dn = clamp(db.b, 0.0, 1.0);
    float3 rgb = c * clamp(gt.r, 0.5, 1.5);
    // IQ-091 6770 (ChatGPT Build 1): Depth-Normal Lighting - Normalen aus Tiefengradient (960er dbg),
    // dezentes gerichtetes Licht von oben-links, Kantenschutz an Tiefenspruengen, nur Formvariation (flach = 0).
    {
        float nlk = clamp(p5.z, 0.0, 0.25);
        if (nlk > 0.0005) {
            float2 dtx = 1.0 / float2(960.0, 540.0);
            float dL = clamp(dbg.sample(lin, uv - float2(dtx.x, 0.0), level(0.0)).b, 0.0, 1.0);
            float dR = clamp(dbg.sample(lin, uv + float2(dtx.x, 0.0), level(0.0)).b, 0.0, 1.0);
            float dU = clamp(dbg.sample(lin, uv - float2(0.0, dtx.y), level(0.0)).b, 0.0, 1.0);
            float dD = clamp(dbg.sample(lin, uv + float2(0.0, dtx.y), level(0.0)).b, 0.0, 1.0);
            float gxN = dR - dL; float gyN = dD - dU;
            float egN = max(fabs(gxN), fabs(gyN));
            float guardN = 1.0 - smoothstep(0.03, 0.10, egN);
            float kN = clamp(p5.w, 1.0, 200.0);
            float3 nN = normalize(float3(-gxN * kN, -gyN * kN, 1.0));
            float3 lN = normalize(float3(-0.42, -0.55, 0.72));
            float lamN = clamp(dot(nN, lN) - lN.z, -0.45, 0.45);
            rgb *= (1.0 + nlk * guardN * lamN);
        }
    }
    // IQ-086: Kontrast-adaptives Schaerfen (CAS-artig, Luma, auf Nachbarschafts-Min/Max geklemmt -> keine Halos, kein Rauschen)
    float shk = clamp(p2.z, 0.0, 1.5) * (1.0 - 0.7 * popW);
    if (shk > 0.001) {
        float2 px = 1.0 / float2(1920.0, 1080.0);
        float3 cL = src.sample(lin, uv + float2(-px.x, 0.0), level(0.0)).rgb;
        float3 cR = src.sample(lin, uv + float2( px.x, 0.0), level(0.0)).rgb;
        float3 cU = src.sample(lin, uv + float2(0.0, -px.y), level(0.0)).rgb;
        float3 cD = src.sample(lin, uv + float2(0.0,  px.y), level(0.0)).rgb;
        float3 W3 = float3(0.2126, 0.7152, 0.0722);
        float Yc = dot(rgb, W3);
        float Yl = dot(cL, W3); float Yr = dot(cR, W3); float Yu = dot(cU, W3); float Yd = dot(cD, W3);
        float mn = min(min(Yl, Yr), min(Yu, Yd));
        float mx = max(max(Yl, Yr), max(Yu, Yd));
        float avg = 0.25 * (Yl + Yr + Yu + Yd);
        float outY = clamp(Yc + shk * (Yc - avg), min(mn, Yc), max(mx, Yc));
        rgb += (outY - Yc);
    }
    // IQ-091 6762: statische Tiefenschaerfe (DoF) - ferner Hintergrund leicht weich, Vordergrund bleibt scharf.
    // Kein Warping/Resampling der Geometrie; Staerke ueber px.o3d.dof (p1.w), 0 = aus.
    float dofk = clamp(p1.w, 0.0, 1.0);
    if (dofk > 0.001) {
        float farW = smoothstep(0.62, 0.18, dn);
        float protD = 1.0;
        if (uv.x < 0.22 && uv.y > 0.75) protD = 0.0;
        for (int hi3 = 0; hi3 < 4; ++hi3) {
            if (((hm >> hi3) & 1) != 0) { float4 r = hudRects[hi3]; if (uv.x >= r.x - 0.02 && uv.x <= r.z + 0.02 && uv.y >= r.y - 0.02 && uv.y <= r.w + 0.02) protD = 0.0; }
        }
        float3 bgSoft = dofT.sample(lin, uv, level(0.0)).rgb;
        rgb = mix(rgb, bgSoft, dofk * farW * protD * 0.9);
    }
    float Y0 = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    rgb += clamp(p0.w, 0.0, 1.0) * clamp(gt.g, 0.0, 1.0) * (0.35 + 0.65 * clamp(Y0, 0.0, 1.2));
    rgb *= (1.0 - clamp(p0.z, 0.0, 1.0) * clamp(gt.b, 0.0, 1.0));
    // IQ-085: Edge-Anchored Layered Shadow (Contact + gerichteter Cast-Schatten, ChatGPT-Spez)
    // IQ-091 6766r: Schatten-Textur nur sampeln, wenn Kontakt-/Cast-Schatten aktiv ist (sonst uninitialisierte Texel -> NaN-Gefahr)
    float4 es = float4(0.0);
    if (p2.x > 0.0001 || p2.y > 0.0001) es = shadowT.sample(lin, uv, level(0.0));
    float aC = clamp(p2.x, 0.0, 0.9) * clamp(es.r, 0.0, 1.0);
    float aS = clamp(p2.y, 0.0, 0.9) * clamp(es.g, 0.0, 1.0);
    rgb *= (1.0 - aC) * (1.0 - aS);
    // IQ-088: Interreflexion - Farbe des Vordergrunds auf angrenzenden Hintergrund (minimal)
    float ik = clamp(p3.w, 0.0, 0.3);
    if (ik > 0.001 && aC > 0.001) {
        float2 sdir = normalize(float2(0.25, 0.97));
        float3 fgC = src.sample(lin, clamp(uv + sdir * float2(1.3 / 1920.0, 1.3 / 1080.0), float2(0.0), float2(1.0)), level(0.0)).rgb;
        rgb += ik * (aC / max(clamp(p2.x, 0.05, 1.0), 0.05)) * fgC;
    }
    // IQ-087: Hintergrund-Tonung + Vignette (Saito et al. 2024: geringere Luminanz/Kontrast im Hintergrund -> staerkerer Pseudo-3D-Eindruck)
    float bgW = smoothstep(0.55, 0.25, dn);
    float bgDes = clamp(p3.y, 0.0, 1.0) * bgW;
    float Yb = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    rgb = float3(Yb) + (rgb - float3(Yb)) * (1.0 - 0.45 * bgDes);
    rgb *= (1.0 - clamp(p3.x, 0.0, 0.4) * bgW);
    {
        float2 vv = (uv - 0.5) * float2(1.0, 0.72);
        float vig = clamp(p3.z, 0.0, 0.6) * smoothstep(0.10, 0.42, dot(vv, vv));
        rgb *= (1.0 - 0.6 * vig);
    }
    // IQ-089 C: Atmosphaeren-Fog (Tiefe^2-Kurve, kuehler Dunst mit leichtem Lift)
    float fw = smoothstep(0.50, 0.04, dn);
    float hz = clamp(p0.x, 0.0, 0.5) * fw * fw;
    float Y = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    float3 fogC = float3(Y) * float3(0.90, 0.95, 1.04) + 0.012;
    rgb = mix(rgb, fogC, hz);
    float Y2 = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    float fg = smoothstep(0.55, 0.82, dn) * clamp(p0.y, 0.0, 1.0);
    float fgk = 0.04 * fg;   // linear-RGB-taugliche, sanfte Saettigungsanhebung (FG)
    rgb = float3(Y2) + (rgb - float3(Y2)) * (1.0 + fgk);
    // IQ-082: Depth-conditioned Chromostereopsis (nur Farbkomponenten a/b, L bleibt; Vorschlag ChatGPT)
    float ck = clamp(p1.x, 0.0, 1.0);
    if (ck > 0.001) {
        float z = smoothstep(p1.y, p1.z, dn);
        float3 lab = pxO3dLinearToOKLab(clamp(rgb, 0.0, 1.0));
        float2 farC = float2(-0.03, -0.16);
        float2 nearC = float2(0.18, 0.08);
        float2 dc = mix(farC, nearC, z);
        lab.yz = mix(lab.yz, dc, ck);
        rgb = pxO3dOKLabToLinear(lab);
    }
    // IQ-089 A: SSAO (Tiefen-Okklusion: Falten/Kontakte/Unterseiten abdunkeln)
    float aoS = clamp(aoT.sample(lin, uv, level(0.0)).r, 0.0, 1.0);
    // IQ-091 6781: AO-Bewegungs-Gate (p2.w): Tiefe kommt mit ~15 Hz/Verzoegerung -> bei Bewegung AO ausblenden,
    // damit kein Nachschatten entsteht; im Stand/Slow-Motion voll aktiv.
    float aoGate = clamp(p2.w, 0.0, 1.0);
    rgb *= (1.0 - clamp(p4.x, 0.0, 0.7) * aoS * aoGate);
    // IQ-089 D: Clarity - grossflaechiger Mitteltone-Kontrast, begrenzt (keine Halos)
    float cly = clamp(p4.z, 0.0, 1.5);
    if (cly > 0.001) {
        float Yc0 = dot(rgb, float3(0.2126, 0.7152, 0.0722));
        float Yb0 = lumaBlurT.sample(lin, uv, level(0.0)).r;
        float dY0 = clamp(Yc0 - Yb0, -0.10, 0.10);
        float midW = smoothstep(0.015, 0.12, Yc0) * (1.0 - smoothstep(0.70, 0.98, Yc0));
        rgb += cly * dY0 * midW;
    }
    // IQ-091 6765 (Test C): tiefenabhaengiger lokaler Kontrast (FG etwas mehr, BG etwas weniger)
    // + dezente Farbtemperatur-Staffelung (FG leicht warm, BG leicht kuehl). Keine Unschaerfe, kein Warping.
    {
        float ck5 = clamp(p5.x, 0.0, 0.2);
        float Yc5 = dot(rgb, float3(0.2126, 0.7152, 0.0722));
        if (ck5 > 0.0005) {
            float Yb5 = lumaBlurT.sample(lin, uv, level(0.0)).r;
            float cm5 = 1.0 + ck5 * (2.0 * dn - 1.0);
            float Yn5 = Yb5 + (Yc5 - Yb5) * cm5;
            rgb += (Yn5 - Yc5);
        }
        float tk5 = clamp(p5.y, 0.0, 0.15);
        if (tk5 > 0.0005) {
            float tw5 = 2.0 * dn - 1.0;
            rgb *= float3(1.0 + tk5 * tw5, 1.0 + 0.15 * tk5 * tw5, 1.0 - tk5 * 0.9 * tw5);
        }
    }
    // IQ-089 B: Bloom (Highlights glowen, additiv)
    float bk = clamp(p4.y, 0.0, 1.5);
    if (bk > 0.001) {
        float3 bl = bloomT.sample(lin, uv, level(0.0)).rgb;
        rgb += bk * bl;
    }
    // IQ-089 E: filmische S-Kurve + Split-Tone-Grading (kuehle Schatten, warme Lichter)
    float gk = clamp(p4.w, 0.0, 0.8);
    if (gk > 0.001) {
        float3 cc = clamp(rgb, 0.0, 1.0);
        rgb = mix(rgb, cc * cc * (3.0 - 2.0 * cc), 0.22 * gk / 0.25);
        float Yg = clamp(dot(rgb, float3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        float3 tint = mix(float3(0.97, 0.99, 1.04), float3(1.035, 1.01, 0.965), smoothstep(0.15, 0.85, Yg));
        rgb *= mix(float3(1.0), tint, clamp(gk * 1.6, 0.0, 1.0));
    }
    rgb = clamp(rgb, 0.0, 1.0);
    dst.write(float4(rgb, 1.0), gid);
}

// ===== IQ-089: Realismus-Kernel (SSAO, Bloom, Luma-Blur) =====
kernel void px_o3d_ao(texture2d<float, access::read> dbg [[texture(0)]],
                      texture2d<float, access::write> aoOut [[texture(1)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    float dn = clamp(dbg.read(gid).b, 0.0, 1.0);
    int ox[16] = { 2, -2, 0, 0, 2, -2, 2, -2, 4, -4, 0, 0, 4, -4, 4, -4 };
    int oy[16] = { 0, 0, 2, -2, 2, 2, -2, -2, 0, 0, 4, -4, 4, 4, -4, -4 };
    float occ = 0.0; float wsum = 0.0;
    for (int k = 0; k < 16; ++k) {
        int x = clamp(int(gid.x) + ox[k], 0, 959);
        int y = clamp(int(gid.y) + oy[k], 0, 539);
        float dS = clamp(dbg.read(uint2(uint(x), uint(y))).b, 0.0, 1.0);
        float w = (k < 8) ? 1.0 : 0.6;
        occ += w * max(0.0, dS - dn - 0.025);
        wsum += w;
    }
    float ao = clamp(occ / max(wsum, 1.0) * 4.0, 0.0, 1.0);
    aoOut.write(float4(ao, 0.0, 0.0, 1.0), gid);
}

// IQ-091 6773 (ChatGPT-Recherche GTAO): AO gegen lokale Tiefen-Ebene (Normalen aus Tiefengradient, kantengeschuetzt).
// Okklusion = Ueberschuss des Nachbarn ueber die lokale Ebene; 2 Ringe (3px, 9px @960), 8 Richtungen, feste Muster (kein Rauschen).
kernel void px_o3d_gtao(texture2d<float, access::read> dbg [[texture(0)]],
                        texture2d<float, access::write> aoOut [[texture(1)]],
                        constant float4 &p0 [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    int ix = int(gid.x), iy = int(gid.y);
    float c = clamp(dbg.read(uint2(uint(ix), uint(iy))).b, 0.0, 1.0);
    float dL = clamp(dbg.read(uint2(uint(max(ix - 1, 0)), uint(iy))).b, 0.0, 1.0);
    float dR = clamp(dbg.read(uint2(uint(min(ix + 1, 959)), uint(iy))).b, 0.0, 1.0);
    float dU = clamp(dbg.read(uint2(uint(ix), uint(max(iy - 1, 0)))).b, 0.0, 1.0);
    float dD = clamp(dbg.read(uint2(uint(ix), uint(min(iy + 1, 539)))).b, 0.0, 1.0);
    float sx = (dR - dL) * 0.5;
    float sy = (dD - dU) * 0.5;
    float edge = max(max(fabs(dR - dL), fabs(dD - dU)), max(fabs(c - dL), fabs(c - dR)));
    float kEdge = 1.0 - smoothstep(p0.y, p0.z, edge);
    sx *= kEdge; sy *= kEdge;
    float occ = 0.0; float wsum = 0.0;
    for (int ring = 0; ring < 2; ++ring) {
        int ro = (ring == 0) ? 3 : 9;
        float rw = (ring == 0) ? 1.0 : 0.55;
        for (int k = 0; k < 8; ++k) {
            float ang = (float(k) + 0.5 * float(ring)) * 0.7853982;
            int ox = int(round(cos(ang) * float(ro)));
            int oy = int(round(sin(ang) * float(ro)));
            if (ox == 0 && oy == 0) continue;
            int qx = min(max(ix + ox, 0), 959);
            int qy = min(max(iy + oy, 0), 539);
            float dS = clamp(dbg.read(uint2(uint(qx), uint(qy))).b, 0.0, 1.0);
            float dPred = c + sx * float(ox) + sy * float(oy);
            // IQ-091 6780: dn ist auf 0..1 normiert -> typische Tiefenunterschiede pro Texel sind 0.001-0.01.
            // Alte Schwelle 0.010 / Faktor 6 verschluckte alles (AO blieb ~0 -> unsichtbar). Jetzt Bias 0.002, Faktor 80.
            float d = dS - dPred - 0.002;
            occ += rw * clamp(d * 80.0, 0.0, 1.0);
            wsum += rw;
        }
    }
    float ao = clamp(occ / max(wsum, 1e-3) * clamp(p0.x, 0.0, 4.0), 0.0, 1.0);
    aoOut.write(float4(ao, 0.0, 0.0, 1.0), gid);
}

kernel void px_o3d_bloom_pre(texture2d<float, access::sample> src [[texture(0)]],
                             texture2d<float, access::write> dst [[texture(1)]],
                             constant float4 &p0 [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 480u || gid.y >= 270u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(480.0, 270.0);
    float2 tx = float2(0.5 / 1920.0, 0.5 / 1080.0);
    float3 c = 0.25 * (src.sample(lin, uv + float2(-tx.x, -tx.y), level(0.0)).rgb + src.sample(lin, uv + float2(tx.x, -tx.y), level(0.0)).rgb + src.sample(lin, uv + float2(-tx.x, tx.y), level(0.0)).rgb + src.sample(lin, uv + float2(tx.x, tx.y), level(0.0)).rgb);
    float Y = dot(c, float3(0.2126, 0.7152, 0.0722));
    float thr = clamp(p0.x, 0.3, 0.98);
    float k = clamp((Y - thr) / max(1.0 - thr, 0.02), 0.0, 1.0);
    dst.write(float4(c * k, 1.0), gid);
}
kernel void px_o3d_bloom_blur(texture2d<float, access::sample> inT [[texture(0)]],
                              texture2d<float, access::write> outT [[texture(1)]],
                              constant float4 &p0 [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 480u || gid.y >= 270u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(480.0, 270.0);
    float2 dir = float2(p0.x, p0.y) / float2(480.0, 270.0);
    float3 acc = float3(0.0); float wsum = 0.0;
    for (int i = -4; i <= 4; ++i) {
        float w = exp(-float(i * i) / 8.0);
        acc += w * inT.sample(lin, uv + dir * float(i), level(0.0)).rgb;
        wsum += w;
    }
    outT.write(float4(acc / max(wsum, 1e-3), 1.0), gid);
}
kernel void px_o3d_lumblur(texture2d<float, access::sample> src [[texture(0)]],
                           texture2d<float, access::write> dst [[texture(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 480u || gid.y >= 270u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(480.0, 270.0);
    float2 tx = float2(1.0 / 480.0, 1.0 / 270.0);
    float s = 0.0; float ws = 0.0;
    for (int j = -3; j <= 3; ++j) {
        for (int i = -3; i <= 3; ++i) {
            float w = exp(-float(i * i + j * j) / 8.0);
            float3 c = src.sample(lin, uv + float2(float(i) * 1.5 * tx.x, float(j) * 1.5 * tx.y), level(0.0)).rgb;
            s += w * dot(c, float3(0.2126, 0.7152, 0.0722));
            ws += w;
        }
    }
    dst.write(float4(s / max(ws, 1e-3), 0.0, 0.0, 1.0), gid);
}

// ===== IQ-085: Edge-Anchored Layered Shadow (Contact Shadow + Directional Cast Shadow) =====
// Kantenextraktion (960x540): gerichtete FG-Kanten, die ihren Schatten nach unten-rechts werfen
kernel void px_o3d_edge(texture2d<float, access::read> dbg [[texture(0)]],
                        texture2d<float, access::write> edgeOut [[texture(1)]],
                        constant float4 &p0 [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    int ix = int(gid.x); int iy = int(gid.y);
    float dL = pxO3DdnAt(dbg, ix - 1, iy); float dR = pxO3DdnAt(dbg, ix + 1, iy);
    float dU = pxO3DdnAt(dbg, ix, iy - 1); float dD = pxO3DdnAt(dbg, ix, iy + 1);
    float gx = 0.5 * (dR - dL); float gy = 0.5 * (dD - dU);
    float gm = sqrt(gx * gx + gy * gy);
    float2 n = float2(gx, gy) / max(gm, 1e-4);
    float edge = smoothstep(p0.z, p0.w, gm);
    float2 dir = normalize(float2(p0.x, p0.y));
    float f = max(0.0, dot(n, -dir));
    float efg = edge * f * f;
    edgeOut.write(float4(efg, 0.0, 0.0, 1.0), gid);
}

// Schattenfelder (960x540): r = Contact (direkt an Silhouette), g = Cast (gerichtete Extrusion)
kernel void px_o3d_edgeshadow(texture2d<float, access::sample> dbg [[texture(0)]],
                              texture2d<float, access::sample> edgeT [[texture(1)]],
                              texture2d<float, access::write> outT [[texture(2)]],
                              constant float4 &p0 [[buffer(0)]],
                              constant float4 &p1 [[buffer(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 W = float2(960.0, 540.0);
    float2 uv0 = (float2(gid) + 0.5) / W;
    float2 dir = normalize(float2(p0.x, p0.y));
    float2 texel = 1.0 / W;
    // IQ-091 6763: Echte gerichtete Tiefen-Occlusion-Suche (ChatGPT-Empfehlung) statt 8-Tap-Kantenextrusion.
    // Fuer Empfaenger p wird entlang -dir (zur Lichtquelle) geprueft, ob ein NAEHERES Objekt (hoeheres dn)
    // den Lichtweg blockiert. MAX-Akkumulation (nicht Summe/Extrusion) -> keine doppelten Nachschatten.
    float recvD = clamp(dbg.sample(lin, uv0, level(0.0)).b, 0.0, 1.0);
    float thr = max(p0.z, 0.004);
    float gateHi = max(p0.w, thr + 0.01);
    float2 eoff = dir * texel * 1.6;
    // IQ-091 6764: Occlusion NUR von echten Tiefenkanten (lokale Spruenge) - sonst wuerden
    // zusammenhaengende Flaechen mit Tiefengefaelle (Boden/Wand in Perspektive) ueberall Schatten erzeugen.
    float contact = 0.0;
    float tc = max(p1.x, 0.5);
    for (int i = 0; i < 4; ++i) {
        float t = tc + float(i) * 1.2;
        float2 q = uv0 - dir * t * texel;
        if (q.x < 0.0 || q.x > 1.0 || q.y < 0.0 || q.y > 1.0) continue;
        float dq = clamp(dbg.sample(lin, q, level(0.0)).b, 0.0, 1.0);
        float ea = clamp(dbg.sample(lin, q + eoff, level(0.0)).b, 0.0, 1.0);
        float eb = clamp(dbg.sample(lin, q - eoff, level(0.0)).b, 0.0, 1.0);
        float edgeW = smoothstep(0.02, 0.07, abs(ea - eb));
        float occ = smoothstep(thr, thr + 0.03, dq - recvD) * edgeW;
        contact = max(contact, occ * exp(-t / 5.0));
    }
    float cast = 0.0;
    float cs = max(p1.y, 1.0);
    float st = max(p1.z, 1.0);
    float attK = max(p1.w, 1.0);
    for (int i = 0; i < 8; ++i) {
        float t = cs + float(i) * st;
        float2 q = uv0 - dir * t * texel;
        if (q.x < 0.0 || q.x > 1.0 || q.y < 0.0 || q.y > 1.0) continue;
        float dq = clamp(dbg.sample(lin, q, level(0.0)).b, 0.0, 1.0);
        float ea = clamp(dbg.sample(lin, q + eoff, level(0.0)).b, 0.0, 1.0);
        float eb = clamp(dbg.sample(lin, q - eoff, level(0.0)).b, 0.0, 1.0);
        float edgeW = smoothstep(0.02, 0.07, abs(ea - eb));
        float occ = smoothstep(thr, gateHi, dq - recvD) * edgeW;
        cast = max(cast, occ * exp(-t / attK));
    }
    outT.write(float4(clamp(contact, 0.0, 1.0), clamp(cast, 0.0, 1.0), 0.0, 1.0), gid);
}

// ===== IQ-088: Contact-Hardening (Cast weichzeichnen, Contact scharf) =====
// IQ-091 6762: Shadow-Feld mit zeitlicher EMA gegen Kantenflimmern (p0.x = Alpha, prevT = Vorframe)
kernel void px_o3d_eshblur(texture2d<float, access::sample> inT [[texture(0)]],
                           texture2d<float, access::write> outT [[texture(1)]],
                           texture2d<float, access::sample> prevT [[texture(2)]],
                           constant float4 &p0 [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 960u || gid.y >= 540u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 W = float2(960.0, 540.0);
    float2 uv = (float2(gid) + 0.5) / W;
    float2 tx = 1.0 / W;
    float4 c0 = inT.sample(lin, uv, level(0.0));
    float4 cL = inT.sample(lin, uv - float2(tx.x, 0.0), level(0.0));
    float4 cR = inT.sample(lin, uv + float2(tx.x, 0.0), level(0.0));
    float4 cU = inT.sample(lin, uv - float2(0.0, tx.y), level(0.0));
    float4 cD = inT.sample(lin, uv + float2(0.0, tx.y), level(0.0));
    float castBlur = (4.0 * c0.g + cL.g + cR.g + cU.g + cD.g) / 8.0;
    float conRaw = clamp(c0.r, 0.0, 1.0);
    float casRaw = clamp(castBlur, 0.0, 1.0);
    float a = clamp(p0.x, 0.01, 1.0);
    float4 prv = prevT.sample(lin, uv, level(0.0));
    float con = mix(clamp(prv.r, 0.0, 1.0), conRaw, a);
    float cas = mix(clamp(prv.g, 0.0, 1.0), casRaw, a);
    outT.write(float4(con, cas, 0.0, 1.0), gid);
}

// IQ-091 6762: Hintergrund-Downsample (1920x1080 -> 480x270) fuer statische Tiefenschaerfe (DoF)
kernel void px_o3d_bgdown(texture2d<float, access::sample> src [[texture(0)]],
                          texture2d<float, access::write> dst [[texture(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 480u || gid.y >= 270u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(480.0, 270.0);
    float2 h = float2(0.5 / 1920.0, 0.5 / 1080.0);
    float3 c = 0.25 * (src.sample(lin, uv + float2(-h.x, -h.y), level(0.0)).rgb + src.sample(lin, uv + float2(h.x, -h.y), level(0.0)).rgb +
                       src.sample(lin, uv + float2(-h.x, h.y), level(0.0)).rgb + src.sample(lin, uv + float2(h.x, h.y), level(0.0)).rgb);
    dst.write(float4(c, 1.0), gid);
}

// IQ-091 6784 (ChatGPT Build 2): Detail-Rekonstruktion NACH dem Upscaling (Luma-Band G0.7 - G1.8).
// Adaptive Verstaerkung nur wo mittlere Struktur vorhanden ist, geclampt (kein Halo/Rauschen), Chroma bleibt unangetastet.
kernel void px_o3d_detail(texture2d<float, access::sample> src [[texture(0)]],
                          texture2d<float, access::write> dst [[texture(1)]],
                          constant float4 &p0 [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint W = dst.get_width(); uint H = dst.get_height();
    if (gid.x >= W || gid.y >= H) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(W), float(H));
    float2 tx = 1.0 / float2(float(W), float(H));
    float3 W3 = float3(0.2126, 0.7152, 0.0722);
    float3 c = src.sample(lin, uv, level(0.0)).rgb;
    float ys = 0.0;
    ys += dot(src.sample(lin, uv + float2( 0.7,  0.7) * tx, level(0.0)).rgb, W3);
    ys += dot(src.sample(lin, uv + float2(-0.7,  0.7) * tx, level(0.0)).rgb, W3);
    ys += dot(src.sample(lin, uv + float2( 0.7, -0.7) * tx, level(0.0)).rgb, W3);
    ys += dot(src.sample(lin, uv + float2(-0.7, -0.7) * tx, level(0.0)).rgb, W3);
    ys *= 0.25;
    float yl = 0.0;
    yl += dot(src.sample(lin, uv + float2( 1.8, 0.0) * tx, level(0.0)).rgb, W3);
    yl += dot(src.sample(lin, uv + float2(-1.8, 0.0) * tx, level(0.0)).rgb, W3);
    yl += dot(src.sample(lin, uv + float2(0.0,  1.8) * tx, level(0.0)).rgb, W3);
    yl += dot(src.sample(lin, uv + float2(0.0, -1.8) * tx, level(0.0)).rgb, W3);
    yl *= 0.25; // 6705: 4 Achsentaps statt 8 (9 statt 13 Samples/Pixel, Kosten ~-30%)
    float D = ys - yl;
    float aD = fabs(D);
    float w = smoothstep(0.0015, 0.018, aD);
    float k = p0.x; float maxD = p0.y;
    float delta = clamp(k * D * w, -maxD, maxD);
    float Y = dot(c, W3);
    float Yn = max(Y, 1e-4);
    float3 outC = c * ((Yn + delta) / Yn);
    outC = max(outC, float3(0.0));
    dst.write(float4(outC, 1.0), gid);
}


// 6706: Temporale Detailband-Akkumulation (nur statische Pixel, ohne MV; Vorzeichen-Konsistenz + Luma-Gate gegen Ghosting)
// 6709 v2 (weichere Kanten, gleiche Texturstaerke, gleiche 9 Samples):
//  - Kantengewichteter Achsentiefpass: Taps jenseits einer starken Luma-Kante zaehlen weniger -> kein Ueberspreizen/Halo
//  - Weiche Gates: Luma-Gate als smoothstep, Vorzeichen-Kohaerenz stetig (statt harter Abschaltung)
//  - Kantengerichtete Stabilisierung: an starken Kanten History-Nachbarn entlang der KANTENTANGENTE mitteln
//    (beruhigt Flimmern/Stufigkeit entlang der Kante, ohne quer zur Kante zu verwischen)
//  - Datenabhaengige, weiche Delta-Grenze: an harten Kanten und in lokal sehr flachen Bereichen kleiner
//    (kein Overshoot an Kanten, kein Rauschen in Flaechen), in ruhiger Textur weiter bis maxD (p0.y)
kernel void px_o3d_tdet(texture2d<float, access::sample> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        texture2d<float, access::read> hist [[texture(2)]],
                        texture2d<float, access::write> histOut [[texture(3)]],
                        constant float4 &p0 [[buffer(0)]],
                        constant float4 &p1 [[buffer(1)]],
                        constant float4 &p2 [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint W = dst.get_width(); uint H = dst.get_height();
    if (gid.x >= W || gid.y >= H) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(float(W), float(H));
    float2 tx = 1.0 / float2(float(W), float(H));
    float3 W3 = float3(0.2126, 0.7152, 0.0722);
    float3 c = src.sample(lin, uv, level(0.0)).rgb;
    float Y = dot(c, W3);
    // 1.8-px-Achsentaps: Gradient/Kantenschutz/Range (und altes Detailband)
    float yL = dot(src.sample(lin, uv + float2(-1.8, 0.0) * tx, level(0.0)).rgb, W3);
    float yR = dot(src.sample(lin, uv + float2( 1.8, 0.0) * tx, level(0.0)).rgb, W3);
    float yU = dot(src.sample(lin, uv + float2(0.0, -1.8) * tx, level(0.0)).rgb, W3);
    float yD = dot(src.sample(lin, uv + float2(0.0,  1.8) * tx, level(0.0)).rgb, W3);
    float dL = yL - Y; float dR = yR - Y; float dU = yU - Y; float dD = yD - Y;
    float ys, yl;
    float sigB = (p2.z > 0.001) ? p2.z : 0.040;
    float sigA = (p2.z > 0.001) ? p2.z : 0.030;
    if (p1.y > 0.5) {
        // 6719e: Detailband v2 auf 1-px-Skala: Zentrum minus bilateraler 3x3-Nachbarschaftsmittel (8 Nachbarn)
        float inv2s2b = 1.0 / (2.0 * sigB * sigB);
        float sumN = 0.0; float wsumN = 0.0;
        for (int jj = -1; jj <= 1; jj++) {
            for (int ii = -1; ii <= 1; ii++) {
                if (ii == 0 && jj == 0) continue;
                float yn = dot(src.sample(lin, uv + float2(float(ii), float(jj)) * tx, level(0.0)).rgb, W3);
                float dn = yn - Y;
                float wn = exp(-(dn * dn) * inv2s2b);
                sumN += yn * wn; wsumN += wn;
            }
        }
        ys = Y;
        yl = sumN / max(wsumN, 1e-6);
    } else {
        // 6709: Der Mittelwert der 4 Diagonal-Taps bei (+-0.7,+-0.7)px hat exakt die Bilinear-Gewichte
        // eines EINZELNEN Bilinear-Samples bei +(0.7,0.7)px: (0.09 Mitte, 0.21 R, 0.21 D, 0.49 RD)
        // -> 1 Sample statt 4, mathematisch dasselbe Detailband (3 Samples/Pixel gespart).
        ys = dot(src.sample(lin, uv + float2(0.7, 0.7) * tx, level(0.0)).rgb, W3);
        // Kantengewichteter Achsentiefpass (Luma-Bilateral, sigma p2.z / Default 0.030)
        float inv2s2 = 1.0 / (2.0 * sigA * sigA);
        float wL = exp(-(dL * dL) * inv2s2);
        float wR = exp(-(dR * dR) * inv2s2);
        float wU = exp(-(dU * dU) * inv2s2);
        float wD = exp(-(dD * dD) * inv2s2);
        yl = (wL * yL + wR * yR + wU * yU + wD * yD) / max(wL + wR + wU + wD, 1e-6);
    }
    float D = ys - yl;
    float4 h = hist.read(gid);
    float Dp = h.r; float Yp = h.g;
    float alpha = p0.z; float thr = p0.w;
    int2 gi = int2(gid);
    int2 glm = int2((int)W - 1, (int)H - 1);
    // Weiche Gates: Luma-Naehe + Vorzeichen-Kohaerenz (stetig)
    float lumaOK = 1.0 - smoothstep(thr * 0.6, thr * 2.2, fabs(Y - Yp));
    float dm = fabs(D) * fabs(Dp);
    float coh = (dm > 1e-10) ? clamp((D * Dp) / dm, 0.0, 1.0) : 0.0;
    coh = coh * coh * (3.0 - 2.0 * coh);
    float aT = alpha * lumaOK * coh;
    float Dacc = (p1.x > 0.5f) ? mix(D, Dp, aT) : D;
    // Kantenstaerke + Tangente aus den 4 Achsentaps
    float gx = yR - yL; float gy = yD - yU;
    float gm = sqrt(gx * gx + gy * gy);
    float edgeAmt = smoothstep(0.025, 0.11, gm);
    if (p1.x > 0.5f && edgeAmt > 0.02) {
        float2 tang = float2(-gy, gx) / max(gm, 1e-5);
        // ganzzahlige Nachbarn entlang der Tangente: Hauptachse 1px, Nebenachse nur bei deutlichem Anteil (>0.4) mit
        float2 o1 = float2((fabs(tang.x) > 0.4) ? ((tang.x >= 0.0) ? 1.0 : -1.0) : 0.0,
                           (fabs(tang.y) > 0.4) ? ((tang.y >= 0.0) ? 1.0 : -1.0) : 0.0);
        float2 o2 = -o1;
        float4 ha = hist.read(uint2(clamp(gi + int2(o1), int2(0), glm)));
        float4 hb = hist.read(uint2(clamp(gi + int2(o2), int2(0), glm)));
        float wa = 1.0 - smoothstep(thr * 0.6, thr * 2.2, fabs(Y - ha.g));
        float wb = 1.0 - smoothstep(thr * 0.6, thr * 2.2, fabs(Y - hb.g));
        // nur Nachbarn mit gleichem Vorzeichen des Detailbands mitteln
        float sa = (Dacc * ha.r > 0.0) ? wa : 0.0;
        float sb = (Dacc * hb.r > 0.0) ? wb : 0.0;
        float wn = (sa + sb) * edgeAmt;
        float Dnb = (sa * ha.r + sb * hb.r) / max(sa + sb, 1e-5);
        Dacc = mix(Dacc, Dnb, 0.35 * wn);
    }
    // Datenabhaengige, weiche Grenze: Kanten/Overshoot-Schutz + Rauschbremse in sehr flachen Bereichen
    float rmax = max(max(yL, yR), max(max(yU, yD), Y));
    float rmin = min(min(yL, yR), min(min(yU, yD), Y));
    float rng = rmax - rmin;
    float rngK = (p1.z > 0.001) ? p1.z : 0.55;
    float minL = (p1.w > 0.0001) ? p1.w : 0.0045;
    float edgeKd = (p2.w > 0.0001) ? p2.w : 0.40;
    float lim = min(p0.y * (1.0 - edgeKd * edgeAmt), max(minL, rngK * rng));
    float aD = fabs(Dacc);
    float gLo = p2.x; float gHi = p2.y;
    if (!(gHi > gLo + 0.0002)) { gLo = 0.0015; gHi = 0.018; }
    float w = smoothstep(gLo, gHi, aD);
    float delta = clamp(p0.x * Dacc * w, -lim, lim);
    float Yn = max(Y, 1e-4f);
    float3 outC = c * ((Yn + delta) / Yn);
    outC = max(outC, float3(0.0f));
    dst.write(float4(outC, 1.0f), gid);
    histOut.write(float4(Dacc, Y, 0.0f, 1.0f), gid);
}

// 6720: Screen-Space-Raytracing-Prototyp: Ray-marchte Spiegelungen auf der TDP-Tiefe (2.5D-Pseudogeometrie).
// Nur aktiv mit px.o3d.ssrt > 0; schreibt unveraendert zurueck wenn aus/kein Treffer.
kernel void px_o3d_ssrt(texture2d<float, access::sample> src [[texture(0)]],
                        texture2d<float, access::sample> dbg [[texture(1)]],
                        texture2d<float, access::write> dst [[texture(2)]],
                        constant float4 &p0 [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 1920u || gid.y >= 1080u) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 W = float2(1920.0, 1080.0);
    float2 uv = (float2(gid) + 0.5) / W;
    float4 c0 = src.sample(lin, uv, level(0.0));
    float amount = p0.x;
    if (amount <= 0.001) { dst.write(c0, gid); return; }
    float aspect = W.x / W.y;
    float2 tx = 1.0 / W;
    // Pseudotiefe: dn 0=fern .. 1=nah -> z 3.5 .. 0.5
    float d0 = clamp(dbg.sample(lin, uv, level(0.0)).b, 0.0, 1.0);
    float z0 = 0.5 + (1.0 - d0) * 3.0;
    float3 P = float3((uv.x - 0.5) * aspect * z0, (uv.y - 0.5) * z0, z0);
    float2 o = float2(tx.x * 1.5, 0.0);
    float2 oy = float2(0.0, tx.y * 1.5);
    float dL = clamp(dbg.sample(lin, clamp(uv - o, float2(0.0), float2(1.0)), level(0.0)).b, 0.0, 1.0);
    float dR = clamp(dbg.sample(lin, clamp(uv + o, float2(0.0), float2(1.0)), level(0.0)).b, 0.0, 1.0);
    float dU = clamp(dbg.sample(lin, clamp(uv - oy, float2(0.0), float2(1.0)), level(0.0)).b, 0.0, 1.0);
    float dD = clamp(dbg.sample(lin, clamp(uv + oy, float2(0.0), float2(1.0)), level(0.0)).b, 0.0, 1.0);
    float zL = 0.5 + (1.0 - dL) * 3.0; float zR = 0.5 + (1.0 - dR) * 3.0;
    float zU = 0.5 + (1.0 - dU) * 3.0; float zD = 0.5 + (1.0 - dD) * 3.0;
    float3 PL = float3((uv.x - tx.x * 1.5 - 0.5) * aspect * zL, (uv.y - 0.5) * zL, zL);
    float3 PR = float3((uv.x + tx.x * 1.5 - 0.5) * aspect * zR, (uv.y - 0.5) * zR, zR);
    float3 PU = float3((uv.x - 0.5) * aspect * zU, (uv.y - tx.y * 1.5 - 0.5) * zU, zU);
    float3 PD = float3((uv.x - 0.5) * aspect * zD, (uv.y + tx.y * 1.5 - 0.5) * zD, zD);
    float3 N = cross(PR - PL, PD - PU);
    float nl = length(N);
    if (!(nl > 1e-8)) { dst.write(c0, gid); return; }
    N /= nl;
    float3 V = normalize(-P);
    if (dot(N, V) < 0.0) N = -N;
    float3 R = reflect(-V, N);
    float ndv = clamp(dot(N, V), 0.0, 1.0);
    float fres = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
    float hitDbg = 0.0;
    float3 col = c0.rgb;
    if (fres > 0.02) {
        float steps = clamp(p0.y, 4.0, 48.0);
        float thick = max(p0.z, 0.005);
        float tMax = 3.2;
        float dt = tMax / steps;
        float3 O = P + N * 0.03;
        float t = dt;
        float hit = 0.0; float2 huv = uv; float hfade = 0.0;
        for (int i = 1; i <= 48; ++i) {
            if (float(i) > steps) break;
            float3 Q = O + R * t;
            if (Q.z <= 0.05) break;
            float2 quv = float2(Q.x / (aspect * Q.z) + 0.5, Q.y / Q.z + 0.5);
            if (quv.x < 0.0 || quv.x > 1.0 || quv.y < 0.0 || quv.y > 1.0) break;
            float dq = clamp(dbg.sample(lin, quv, level(0.0)).b, 0.0, 1.0);
            float zq = 0.5 + (1.0 - dq) * 3.0;
            float diff = Q.z - zq;
            // Treffer: Strahl kreuzt die Oberflaeche (vorher davor, jetzt dahinter); Toleranz = Dicke + ein Schritt
            if (diff > 0.0) {
                if (diff < thick + dt * max(abs(R.z), 0.05)) { hit = 1.0; huv = quv; hfade = 1.0 - t / tMax; }
                break;
            }
            t += dt;
        }
        if (hit > 0.5) {
            hitDbg = 1.0;
            float edge = smoothstep(0.0, 0.06, huv.x) * smoothstep(0.0, 0.06, 1.0 - huv.x) * smoothstep(0.0, 0.06, huv.y) * smoothstep(0.0, 0.06, 1.0 - huv.y);
            float w = amount * fres * edge * clamp(hfade * 1.5, 0.0, 1.0);
            float3 refl = src.sample(lin, huv, level(0.0)).rgb;
            col = col * (1.0 - 0.35 * w) + refl * w;
        }
    }
    if (p0.w > 0.5) { dst.write(float4(hitDbg, fres, 1.0 - hitDbg, 1.0), gid); return; }
    dst.write(float4(col, 1.0), gid);
}


// 6721: Struktur-/Mikrodetail-Pass (DLSS-5-artiger Detail-Look, Single-Frame):
// 3 Baender (1px Mikro, 2.5px Struktur, 6px lokaler Ton) bilateral, mit Halo-Deckel je Band + Aktivierungs-Gate.
inline float2 pxO3dBilatStat(texture2d<float, access::sample> tex, sampler lin, float2 uv, float2 tx, float radiusPx, float sigma, float Yc) {
    float inv2s2 = 1.0 / (2.0 * sigma * sigma);
    float sum = 0.0; float ws = 0.0; float mn = Yc; float mx = Yc;
    for (int jj = -1; jj <= 1; jj++) {
        for (int ii = -1; ii <= 1; ii++) {
            if (ii == 0 && jj == 0) continue;
            float2 q = uv + float2(float(ii), float(jj)) * (radiusPx * tx);
            float yn = dot(tex.sample(lin, clamp(q, float2(0.0), float2(1.0)), level(0.0)).rgb, float3(0.2126, 0.7152, 0.0722));
            float dn = yn - Yc;
            float w = exp(-(dn * dn) * inv2s2);
            sum += yn * w; ws += w;
            mn = min(mn, yn); mx = max(mx, yn);
        }
    }
    return float2(sum / max(ws, 1e-6), mx - mn);
}

kernel void px_o3d_struct(texture2d<float, access::sample> src [[texture(0)]],
                          texture2d<float, access::write> dst [[texture(1)]],
                          constant float4 &p0 [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint W = dst.get_width(); uint H = dst.get_height();
    if (gid.x >= W || gid.y >= H) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 Wf = float2(float(W), float(H));
    float2 uv = (float2(gid) + 0.5) / Wf;
    float2 tx = 1.0 / Wf;
    float3 W3 = float3(0.2126, 0.7152, 0.0722);
    float3 c = src.sample(lin, uv, level(0.0)).rgb;
    float Y = dot(c, W3);
    float gain = p0.x;
    if (gain <= 0.001) { dst.write(float4(c, 1.0), gid); return; }
    float2 m1 = pxO3dBilatStat(src, lin, uv, tx, 1.0, 0.040, Y);
    float2 m2 = pxO3dBilatStat(src, lin, uv, tx, 2.5, 0.060, Y);
    float2 m3 = pxO3dBilatStat(src, lin, uv, tx, 6.0, 0.080, Y);
    float D1 = Y - m1.x;
    float D2 = m1.x - m2.x;
    float D3 = m2.x - m3.x;
    float act = fabs(D1) + 0.8 * fabs(D2) + 0.5 * fabs(D3);
    float gate = smoothstep(0.0012, 0.0060, act);
    float lim1 = max(0.010, 0.55 * m1.y);
    float lim2 = max(0.012, 0.55 * m2.y);
    float lim3 = max(0.012, 0.45 * m3.y);
    float d1 = clamp(p0.y * D1, -lim1, lim1);
    float d2 = clamp(p0.z * D2, -lim2, lim2);
    float d3 = clamp(p0.w * D3, -lim3, lim3);
    float delta = gain * gate * (d1 + d2 + d3);
    delta = clamp(delta, -0.16, 0.16);
    float Yn = max(Y, 1e-4);
    float3 outC = c * ((Yn + delta) / Yn);
    outC = max(outC, float3(0.0));
    dst.write(float4(outC, 1.0), gid);
}


// 6722: Eigenes Temporal-Super-Resolution (DLSS-Prinzip, selbst implementiert):
// Jitter-Sampling des 1080p-Eingangs (bikubisch) + bewegungskompensierte History-Reprojektion (TDP-Flow),
// Tiefen-Disocclusion-Check, Neighborhood-Clamp (5-Tap-Box, Gamma), Confidence- und Cut-Gate.
kernel void px_o3d_tsr(texture2d<float, access::sample> src [[texture(0)]],
                       texture2d<float, access::sample> histPrev [[texture(1)]],
                       texture2d<float, access::sample> flowTex [[texture(2)]],
                       texture2d<float, access::sample> confTex [[texture(3)]],
                       texture2d<float, access::sample> cutTex [[texture(4)]],
                       texture2d<float, access::sample> depthTex [[texture(5)]],
                       texture2d<float, access::write> dst [[texture(6)]],
                       texture2d<float, access::write> histOut [[texture(7)]],
                       constant float4 &p0 [[buffer(0)]],
                       constant float4 &p1 [[buffer(1)]],
                       constant float4 &p2 [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint W = dst.get_width(); uint H = dst.get_height();
    if (gid.x >= W || gid.y >= H) return;
    constexpr sampler lin(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 Wf = float2(float(W), float(H));
    float2 uv = (float2(gid) + 0.5) / Wf;
    // 6722c: Jitter VOR dem Upscaling: 1080p-Eingang mit Catmull-Rom + Rekonstruktions-Schaerfung (p2.w) sampeln,
    // danach temporaere Akkumulation ueber Subpixel-Phasen (super-resolution), Flow-History + Clamp.
    float sw = max(p1.w, 1.0); float sh = max(p2.x, 1.0);
    float2 srcUV = clamp(uv + float2(p0.z, p0.w) / float2(sw, sh), float2(0.0), float2(1.0));
    float3 curC = pxO3dLanczos2(src, lin, srcUV, float2(sw, sh));
    float3 curB = src.sample(lin, srcUV, level(0.0)).rgb;
    float3 cur = curC + max(p2.w, 0.0) * (curC - curB);
    float2 itx = float2(1.5 / Wf.x, 0.0); float2 ity = float2(0.0, 1.5 / Wf.y);
    float3 cC = src.sample(lin, clamp(uv, float2(0.0), float2(1.0)), level(0.0)).rgb;
    float3 cL = src.sample(lin, clamp(uv - itx, float2(0.0), float2(1.0)), level(0.0)).rgb;
    float3 cR = src.sample(lin, clamp(uv + itx, float2(0.0), float2(1.0)), level(0.0)).rgb;
    float3 cU = src.sample(lin, clamp(uv - ity, float2(0.0), float2(1.0)), level(0.0)).rgb;
    float3 cD = src.sample(lin, clamp(uv + ity, float2(0.0), float2(1.0)), level(0.0)).rgb;
    float3 mn = min(min(cL, cR), min(min(cU, cD), cC));
    float3 mx = max(max(cL, cR), max(max(cU, cD), cC));
    float3 ext = (mx - mn) * (0.5 * p1.z) + float3(1e-4);
    mn -= ext; mx += ext;
    if (p0.x < 0.5) { dst.write(float4(cur, 1.0), gid); histOut.write(float4(cur, 1.0), gid); return; }
    float cut = cutTex.sample(lin, float2(0.5, 0.5), level(0.0)).r;
    float2 fl = flowTex.sample(lin, uv, level(0.0)).rg;
    float conf = clamp(confTex.sample(lin, uv, level(0.0)).r, 0.0, 1.0);
    // 6722: Jitter-Kompensation zwischen den Frames (History liegt auf dem Jitter-Raster des Vorframes)
    float2 jitCur = float2(p0.z, p0.w);
    float2 jitPrev = float2(p2.y, p2.z);
    float2 prevUV = uv + fl / float2(259.0, 196.0) + (jitCur - jitPrev) / float2(sw, sh);
    bool ok = (cut < 0.5) && (prevUV.x >= 0.0 && prevUV.x <= 1.0 && prevUV.y >= 0.0 && prevUV.y <= 1.0) && (conf > p1.x);
    if (ok) {
        float dC = depthTex.sample(lin, uv, level(0.0)).r;
        float dP = depthTex.sample(lin, prevUV, level(0.0)).r;
        if (!(isfinite(dC) && isfinite(dP))) ok = false;
        else if (dC > dP + p1.y) ok = false; // neues nahes Objekt (Disocclusion)
        // zu grosse Fluss-Spruenge (Flow-Artefakt) ablehnen
        if (ok && (abs(fl.x) > 60.0 || abs(fl.y) > 60.0)) ok = false;
    }
    float alpha = 0.0; float3 hcol = cur;
    if (ok) {
        hcol = histPrev.sample(lin, prevUV, level(0.0)).rgb;
        hcol = clamp(hcol, mn, mx);
        float cw = clamp((conf - p1.x) / max(1.0 - p1.x, 0.05), 0.0, 1.0);
        alpha = clamp(p0.y * cw, 0.0, 0.92);
    }
    float3 outc = mix(cur, hcol, alpha);
    dst.write(float4(outc, 1.0), gid);
    histOut.write(float4(outc, 1.0), gid);
}
