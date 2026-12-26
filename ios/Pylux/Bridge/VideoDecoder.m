// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
// VideoToolbox-based H.264/HEVC decoder

#import "VideoDecoder.h"
#import "ChiakiSessionBridge.h" // IQ-014 Exp1: videoRx snapshot for perf.json
#import <VideoToolbox/VideoToolbox.h>

// 6304: NIS liegt in Swift (NISBridge.swift) und wird ueber C-Funktionen
// angesprochen. So haengt der ObjC-Teil nicht vom generierten Swift-Header ab.
extern void *px_nis_create(void *device, int inW, int inH, int outW, int outH,
                           float sharpness, int hdr);
extern void px_nis_encode(void *handle, void *cb, void *inTex, void *outTex);
extern void px_nis_destroy(void *handle);
#import <AVFoundation/AVFoundation.h>
#include <os/proc.h> // 6360 watchdog
#import <CoreMedia/CoreMedia.h>
#import <CoreImage/CoreImage.h>
#import <ImageIO/ImageIO.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <CoreML/CoreML.h> // A64.20: V2-Init Residual (experimentell, Runtime-Flag px.a64Mode)
#import <QuartzCore/QuartzCore.h> // A64.20a: monotone Zeitbasis CACurrentMediaTime
#import <ReplayKit/ReplayKit.h> // 6423 Diagnose-Aufnahme
#import <objc/message.h> // 6423fix objc_msgSend
#import <Vision/Vision.h> // 6328
#import <CoreVideo/CVMetalTextureCache.h> // 6328
#import <CommonCrypto/CommonDigest.h> // IQ-013 diagnostic AU sha256
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <os/log.h>

#import <os/lock.h> // A42 geschuetzter Render-Snapshot
#include <math.h>
#include <stdatomic.h>
#include <mach/mach.h>
#include <stdio.h>
#include <string.h>
#if __has_include("mc_interface.h")
#import "mc_interface.h"
#define PX_HAVE_MAGICSR 1
#endif
#if __has_include(<libplacebo/log.h>)
#include <libplacebo/config.h>
#include <libplacebo/log.h>
#include <libplacebo/vulkan.h>
#include <libplacebo/renderer.h>
#include <libplacebo/colorspace.h>
#include <libplacebo/filters.h>
#include <libplacebo/cache.h>
#include <libplacebo/shaders/custom.h>
#include <libplacebo/shaders/colorspace.h>
#include <libplacebo/shaders/sampling.h>
#include <libplacebo/tone_mapping.h>
#define PX_HAVE_LIBPLACEBO 1
#include "PXFsrShaders.h"
#endif
#if __has_include(<vulkan/vulkan.h>)
#include <QuartzCore/QuartzCore.h>
#define VK_USE_PLATFORM_METAL_EXT 1
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_metal.h>
#define PX_HAVE_MOLTENVK 1
#endif

static os_log_t g_vdec_log;
static dispatch_queue_t gPXFSRQueue;

// 6223: Diagnose fuer den FSR/MagicSR-Ausgabepfad (dort laeuft libplacebo nicht).
static BOOL g_pWantShot;
// 6261: tatsaechlicher Zustand des temporalen Pfads (nicht nur die Pref).
static int g_pTemporalActive = 0;
static int g_pTemporalRc = 0;

// ============================================================================
// A64.20: V2-Init CoreML-Residualpfad (experimentell; Runtime-Flag px.a64Mode Default AUS)
// Nur 10-Bit-HDR / BGR10A2Unorm / MetalFX Spatial / 2732x1537. Der bestehende Spatial-/V1-
// Pfad bleibt unveraendert; bei Flag aus, Fehler, Busy oder ungueltiger Ausgabe wird das
// unveraenderte Spatial-Bild geliefert (Fallback).
// ============================================================================
enum { PXA64StateIdle = 0, PXA64StateWarming = 1, PXA64StateReady = 2, PXA64StateFailed = 3 };
static os_unfair_lock g_a64Lock = OS_UNFAIR_LOCK_INIT;
static int g_a64State = PXA64StateIdle;
static int g_a64BusyNow = 0;
static int g_a64EnableLast = 0;
static double g_a64LoadMs = -1.0, g_a64WarmMs = -1.0, g_a64WarmPassMs[4] = {-1.0, -1.0, -1.0, -1.0};
static int g_a64WarmN = 0;
static long g_a64Applied = 0, g_a64BypassBusy = 0, g_a64BypassErr = 0, g_a64NonFiniteFrames = 0, g_a64NonFinitePx = 0;
static long g_a64Over3333 = 0;
static const int g_a64MaxN = 16384;
static double g_a64TotalMs[16384];
static int g_a64TotalN = 0;
static double g_a64InferMs[16384];
static int g_a64InferN = 0;

static int PXA64CmpD(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static void PXA64ResetState(void) {
    os_unfair_lock_lock(&g_a64Lock);
    if (g_a64BusyNow == 0 && g_a64State != PXA64StateReady) { g_a64State = PXA64StateIdle; g_a64WarmN = 0; g_a64LoadMs = -1.0; g_a64WarmMs = -1.0; }
    os_unfair_lock_unlock(&g_a64Lock);
}
static void PXA64NoteBusyBypass(void) {
    os_unfair_lock_lock(&g_a64Lock); g_a64BypassBusy++; os_unfair_lock_unlock(&g_a64Lock);
}
static void PXA64NoteErrBypass(double inferMs) {
    os_unfair_lock_lock(&g_a64Lock); g_a64BypassErr++; if (inferMs > 0.0 && g_a64InferN < g_a64MaxN) g_a64InferMs[g_a64InferN++] = inferMs; g_a64BusyNow = 0; os_unfair_lock_unlock(&g_a64Lock);
}
static void PXA64NoteApplied(double totalMs, double inferMs, uint32_t nonFinitePx) {
    os_unfair_lock_lock(&g_a64Lock);
    g_a64Applied++; g_a64BusyNow = 0;
    if (totalMs > 0.0) { if (g_a64TotalN < g_a64MaxN) g_a64TotalMs[g_a64TotalN++] = totalMs; if (totalMs > 33.3333) g_a64Over3333++; }
    if (inferMs > 0.0 && g_a64InferN < g_a64MaxN) g_a64InferMs[g_a64InferN++] = inferMs;
    if (nonFinitePx > 0) { g_a64NonFiniteFrames++; g_a64NonFinitePx += (long)nonFinitePx; }
    os_unfair_lock_unlock(&g_a64Lock);
}
static double PXA64PctCopy(const double *arr, int n, double p) {
    if (n <= 0) return -1.0;
    double *t = (double *)malloc(sizeof(double) * (size_t)n);
    if (!t) return -1.0;
    memcpy(t, arr, sizeof(double) * (size_t)n);
    qsort(t, (size_t)n, sizeof(double), PXA64CmpD);
    double r = t[(int)(p * (double)(n - 1))];
    free(t);
    return r;
}
static NSDictionary *PXA64PerfSnapshot(void) {
    os_unfair_lock_lock(&g_a64Lock);
    int tn = g_a64TotalN, inn = g_a64InferN;
    double *tc = tn > 0 ? (double *)malloc(sizeof(double) * (size_t)tn) : NULL;
    double *ic = inn > 0 ? (double *)malloc(sizeof(double) * (size_t)inn) : NULL;
    if (tc) memcpy(tc, g_a64TotalMs, sizeof(double) * (size_t)tn);
    if (ic) memcpy(ic, g_a64InferMs, sizeof(double) * (size_t)inn);
    NSDictionary *d = @{@"state": @(g_a64State), @"busyNow": @(g_a64BusyNow), @"enable": @(g_a64EnableLast),
                        @"loadMs": @(g_a64LoadMs), @"warmMs": @(g_a64WarmMs), @"warmN": @(g_a64WarmN),
                        @"warmPassMs": @[@(g_a64WarmPassMs[0]), @(g_a64WarmPassMs[1]), @(g_a64WarmPassMs[2])],
                        @"applied": @(g_a64Applied), @"bypassBusy": @(g_a64BypassBusy), @"bypassErr": @(g_a64BypassErr),
                        @"nonFiniteFrames": @(g_a64NonFiniteFrames), @"nonFinitePx": @(g_a64NonFinitePx),
                        @"over33_33": @(g_a64Over3333), @"n": @(tn), @"inferN": @(inn)};
    os_unfair_lock_unlock(&g_a64Lock);
    NSMutableDictionary *m = [d mutableCopy];
    m[@"totalP50"] = @(PXA64PctCopy(tc, tn, 0.50)); m[@"totalP95"] = @(PXA64PctCopy(tc, tn, 0.95));
    m[@"totalP99"] = @(PXA64PctCopy(tc, tn, 0.99));
    double tmax = -1.0; if (tc && tn > 0) { tmax = tc[0]; for (int i = 1; i < tn; i++) if (tc[i] > tmax) tmax = tc[i]; }
    m[@"totalMax"] = @(tmax);
    m[@"inferP50"] = @(PXA64PctCopy(ic, inn, 0.50)); m[@"inferP95"] = @(PXA64PctCopy(ic, inn, 0.95));
    m[@"inferP99"] = @(PXA64PctCopy(ic, inn, 0.99));
    double imax = -1.0; if (ic && inn > 0) { imax = ic[0]; for (int i = 1; i < inn; i++) if (ic[i] > imax) imax = ic[i]; }
    m[@"inferMax"] = @(imax);
    if (tc) free(tc);
    if (ic) free(ic);
    return [m copy];
}

// ---------------------------------------------------------------------------
// A64.20a: Tail-Attribution. Pro angewendetem V2-Frame ein fester Record
// (monotone Uhr CACurrentMediaTime, alle Threads). Es ist immer nur ein
// V2-Frame in flight; die Stufen laufen sequenziell (Render-Thread ->
// Frame-CB-Completion -> A64-Queue -> Post-CB-Completion).
// T0 Render-Einstieg, T1 Pre-CB abgeschickt, T2 Pre-CB fertig (GPU),
// T3 Prediction abgeschickt, T3b Prediction Start (Queue-Wartezeit), T4 Prediction zurueck,
// T5 Post-CB abgeschickt, T6 Post-CB fertig (GPU), T7 Ausgabe an Aufrufer uebergeben.
// ---------------------------------------------------------------------------
typedef struct {
    uint64_t seq;
    uint64_t t0;
    uint64_t t1;
    uint64_t preGpuStart;
    uint64_t preGpuEnd;
    uint64_t t2;
    uint64_t t3;
    uint64_t t3b;
    uint64_t t4;
    uint64_t t5;
    uint64_t postGpuStart;
    uint64_t postGpuEnd;
    uint64_t t6;
    uint64_t t7;
    uint32_t flags;        // 1=applied, 2=late>33.333ms, 4=nonfinite, 8=error, 16=missing
    uint32_t nonFinitePx;
    uint32_t reserved0;
    uint32_t reserved1;
} PXA64TailRec;
static double g_tdEncodeMsEma = 0; // IQ-014 Exp1: EMA of flow+blend encode time (perf tdEncodeMs)
static PXA64TailRec g_a64TailCur;
static uint64_t g_a64TailSeq = 0;
static FILE *g_a64TailFp = NULL;
static inline uint64_t PXA64NowNs(void) { return (uint64_t)(CACurrentMediaTime() * 1000000000.0); }
static void PXA64TailBegin(uint64_t t0ns) {
    memset(&g_a64TailCur, 0, sizeof(g_a64TailCur));
    g_a64TailCur.seq = g_a64TailSeq++;
    g_a64TailCur.t0 = t0ns;
}
static void PXA64TailSetT1(void) { g_a64TailCur.t1 = PXA64NowNs(); }
static void PXA64TailSetT2(CFTimeInterval gs, CFTimeInterval ge) {
    g_a64TailCur.t2 = PXA64NowNs();
    g_a64TailCur.preGpuStart = (gs > 0.0) ? (uint64_t)(gs * 1000000000.0) : 0;
    g_a64TailCur.preGpuEnd = (ge > 0.0) ? (uint64_t)(ge * 1000000000.0) : 0;
}
static void PXA64TailSetT3(void) { g_a64TailCur.t3 = PXA64NowNs(); }
static void PXA64TailSetT3b(void) { g_a64TailCur.t3b = PXA64NowNs(); }
static void PXA64TailSetT4(void) { g_a64TailCur.t4 = PXA64NowNs(); }
static void PXA64TailSetT5(void) { g_a64TailCur.t5 = PXA64NowNs(); }
static void PXA64TailSetT6(CFTimeInterval gs, CFTimeInterval ge) {
    g_a64TailCur.t6 = PXA64NowNs();
    g_a64TailCur.postGpuStart = (gs > 0.0) ? (uint64_t)(gs * 1000000000.0) : 0;
    g_a64TailCur.postGpuEnd = (ge > 0.0) ? (uint64_t)(ge * 1000000000.0) : 0;
}
static void PXA64TailSetT7(void) { g_a64TailCur.t7 = PXA64NowNs(); }
static void PXA64TailFinalize(PXA64TailRec *out, uint32_t nf, int err) {
    PXA64TailRec r = g_a64TailCur;
    uint32_t fl = 1u;
    if (err) fl |= 8u;
    if (nf > 0) fl |= 4u;
    if (r.t7 > r.t0 && (double)(r.t7 - r.t0) > 33333333.333) fl |= 2u;
    if (r.t1 == 0 || r.t2 == 0 || r.t3 == 0 || r.t4 == 0 || r.t5 == 0 || r.t6 == 0 || r.t7 == 0) fl |= 16u;
    r.flags = fl; r.nonFinitePx = nf;
    *out = r;
}
static void PXA64TailAppend(const PXA64TailRec *rec) {
    FILE *f = g_a64TailFp;
    if (!f) {
        NSString *docs = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
        if (!docs.length) return;
        NSString *path = [docs stringByAppendingPathComponent:@"a64_tail.bin"];
        f = fopen(path.fileSystemRepresentation, "ab");
        if (!f) return;
        g_a64TailFp = f;
        fseek(f, 0, SEEK_END);
        if (ftell(f) == 0) { const char magic[8] = {'A','6','4','T','A','I','L','1'}; fwrite(magic, 1, 8, f); }
    }
    fseek(f, 0, SEEK_END);
    fwrite(rec, sizeof(*rec), 1, f);
    fflush(f);
}
// IQ-014 HEVC-Restoration v1 (CoreML Luma, nur Unique-Frames, Default AUS px.hevcRestore)
static _Atomic uint64_t g_hcrApplied = 0, g_hcrBypass = 0, g_hcrErr = 0;
static _Atomic int g_hcrInferUsLast = 0, g_hcrInferUsEma = 0, g_hcrTotalUsEma = 0, g_hcrState = 0;
static double g_hcrLoadMs = -1.0;
static NSDictionary *PXHcrPerfSnapshot(void) {
    return @{@"applied": @(atomic_load(&g_hcrApplied)), @"bypass": @(atomic_load(&g_hcrBypass)), @"err": @(atomic_load(&g_hcrErr)),
             @"inferMsLast": @((double)atomic_load(&g_hcrInferUsLast) / 1000.0), @"inferMsEma": @((double)atomic_load(&g_hcrInferUsEma) / 1000.0),
             @"totalMsEma": @((double)atomic_load(&g_hcrTotalUsEma) / 1000.0), @"loadMs": @(g_hcrLoadMs), @"state": @(g_hcrState)};
}
static NSString *PXHcrShaderSource(void) {
    return @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void px_hcr_pre(texture2d<float, access::read> y [[texture(0)]],\n"
    "                       device half *out [[buffer(0)]],\n"
    "                       uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= 1920u || gid.y >= 1080u) return;\n"
    "    float s = y.read(gid).r;\n"
    "    float yy = clamp((s * 1023.0 - 64.0) / 876.0, 0.0, 1.0);\n"
    "    out[gid.y * 1920u + gid.x] = (half)yy;\n"
    "}\n"
    "kernel void px_hcr_post(device const half *in [[buffer(0)]],\n"
    "                        texture2d<float, access::write> y [[texture(0)]],\n"
    "                        uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= 1920u || gid.y >= 1080u) return;\n"
    "    float yy = float(in[gid.y * 1920u + gid.x]);\n"
    "    float code = clamp(yy * 876.0 + 64.0, 64.0, 940.0);\n"
    "    y.write(float4(code / 1023.0, 0.0, 0.0, 1.0), gid);\n"
    "}\n";
}
static NSString *PXA64ShaderSource(void) {
    return @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "inline float a64_res_at(const device half *p, int ix, int iy) {\n"
    "    const int plane = 960 * 540;\n"
    "    ix = clamp(ix, 0, 1919); iy = clamp(iy, 0, 1079);\n"
    "    int lx = ix >> 1; int ly = iy >> 1; int ch = ((iy & 1) << 1) | (ix & 1);\n"
    "    return float(p[ch * plane + ly * 960 + lx]);\n"
    "}\n"
    "kernel void px_a64_pre(texture2d<float, access::sample> texY [[texture(0)]],\n"
    "                       texture2d<float, access::sample> texC [[texture(1)]],\n"
    "                       texture2d<float, access::read> spatial [[texture(2)]],\n"
    "                       device half *outBuf [[buffer(0)]],\n"
    "                       uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= 960 || gid.y >= 540) return;\n"
    "    const int LW = 960; const int plane = 960 * 540;\n"
    "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
    "    for (int dy = 0; dy < 2; ++dy) {\n"
    "        for (int dx = 0; dx < 2; ++dx) {\n"
    "            float2 puv = (float2(float(2 * int(gid.x) + dx), float(2 * int(gid.y) + dy)) + 0.5) / float2(1920.0, 1080.0);\n"
    "            float y = texY.sample(s, puv).r;\n"
    "            float2 c = texC.sample(s, puv).rg;\n"
    "            float yy = (y * 1023.984375 - 64.0) / 876.0;\n" // A64.20c: exakte Code-Domaene (P010 sample*65535/64), identisch zur korrigierten Offline-Pipeline
    "            float cb = (c.x * 1023.984375 - 512.0) / 896.0;\n"
    "            float cr = (c.y * 1023.984375 - 512.0) / 896.0;\n"
    "            float r = clamp(yy + 1.4746 * cr, 0.0, 1.0);\n"
    "            float g = clamp(yy - 0.1646 * cb - 0.5714 * cr, 0.0, 1.0);\n"
    "            float b = clamp(yy + 1.8814 * cb, 0.0, 1.0);\n"
    "            float yp = 0.2627 * r + 0.6780 * g + 0.0593 * b;\n"
    "            int ch = dy * 2 + dx;\n"
    "            outBuf[ch * plane + int(gid.y) * LW + int(gid.x)] = half(yp);\n"
    "        }\n"
    "    }\n"
    "    float2 suv = (float2(gid) + 0.5) * float2(2732.0 / 960.0, 1537.0 / 540.0) - 0.5;\n"
    "    int sx0 = int(floor(suv.x)); int sy0 = int(floor(suv.y));\n"
    "    float fx = suv.x - float(sx0); float fy = suv.y - float(sy0);\n"
    "    int sx1 = sx0 + 1; int sy1 = sy0 + 1;\n"
    "    sx0 = max(0, min(2731, sx0)); sy0 = max(0, min(1536, sy0));\n"
    "    sx1 = max(0, min(2731, sx1)); sy1 = max(0, min(1536, sy1));\n"
    "    float3 c00 = spatial.read(uint2(sx0, sy0)).rgb;\n"
    "    float3 c10 = spatial.read(uint2(sx1, sy0)).rgb;\n"
    "    float3 c01 = spatial.read(uint2(sx0, sy1)).rgb;\n"
    "    float3 c11 = spatial.read(uint2(sx1, sy1)).rgb;\n"
    "    float3 sp = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);\n"
    "    float gyp = 0.2627 * sp.r + 0.6780 * sp.g + 0.0593 * sp.b;\n"
    "    outBuf[4 * plane + int(gid.y) * LW + int(gid.x)] = half(gyp);\n"
    "}\n"
    "kernel void px_a64_post(texture2d<float, access::read> srcY [[texture(0)]],\n"
    "                        texture2d<float, access::write> dstY [[texture(1)]],\n"
    "                        const device half *res [[buffer(0)]],\n"
    "                        constant float &resScale [[buffer(1)]],\n"
    "                        constant uint2 &size [[buffer(2)]],\n"
    "                        device atomic_uint *nonFiniteCount [[buffer(3)]],\n"
    "                        uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
    "    float2 uv = (float2(gid) + 0.5) / float2(size);\n"
    "    float2 f = uv * float2(1920.0, 1080.0) - 0.5;\n"
    "    int x0 = max(0, min(1918, int(floor(f.x))));\n"
    "    int y0 = max(0, min(1078, int(floor(f.y))));\n"
    "    int x1 = x0 + 1; int y1 = y0 + 1;\n"
    "    float wx = clamp(f.x - float(x0), 0.0, 1.0);\n"
    "    float wy = clamp(f.y - float(y0), 0.0, 1.0);\n"
    "    float r00 = a64_res_at(res, x0, y0);\n"
    "    float r10 = a64_res_at(res, x1, y0);\n"
    "    float r01 = a64_res_at(res, x0, y1);\n"
    "    float r11 = a64_res_at(res, x1, y1);\n"
    "    float rr = mix(mix(r00, r10, wx), mix(r01, r11, wx), wy);\n"
    "    bool ok = isfinite(rr);\n"
    "    float d = ok ? clamp(rr, -resScale, resScale) : 0.0;\n"
    "    if (!ok) { atomic_fetch_add_explicit(nonFiniteCount, 1u, memory_order_relaxed); }\n"
    "    float yOld = srcY.read(gid).r;\n"
    "    float yNew = clamp(yOld + d * (876.0 / 1023.0), 64.0 / 1023.0, 940.0 / 1023.0);\n"
    "    dstY.write(float4(yNew, 0.0, 0.0, 1.0), gid);\n"
    "}\n";
}

// 6244: Live-Kanal fuer ALLE Ausgabepfade. Vorher wurde params.txt nur im
// FSR/MagicSR-Durchlauf gelesen - deshalb liess sich der Ausgabemodus von dort
// aus nicht mehr umschalten (remote.json wird nur im libplacebo-Pfad gelesen).
// Jetzt haengt die Verarbeitung am Display-Tick, der in jedem Modus laeuft.
// 6517 PAE: Photographic Scene Analysis + confidence-gated Bradford chromatic adaptation
// 160x90 Zellanalyse (GPU) -> robuste CPU-Statistik/Neutralanker -> geglaettete Farbanpassungsmatrix
// (im Store-Kernel lumianzerhaltend angewendet). Vibrance/Tone/LocalContrast/Bloom bleiben aus.
#define PX_PAE_GW6517 160
#define PX_PAE_GH6517 90
#define PX_PAE_CELLS6517 (160 * 90)
static atomic_int g_paeSlotState6517[2]; // 0 frei, 1 BUSY (GPU), 2 READY (CPU darf lesen)
static int g_paeSlotInit6517 = 0;
static int g_paeFrameTick6517 = 0;
static int g_paeUpdates6517 = 0;
static id<MTLBuffer> g_paeStatsBuf6517[2];
static float g_paeMat6517[9] = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f }; // finale 3x3-Matrix BT.2020 linear (Zeilen)
static float g_paeOn6517 = 0.0f;
static int g_paeValid6517 = 0;
static int g_paeN6517 = 0;
static double g_paeConf6517 = 0.0, g_paeStrength6517 = 0.0, g_paeTargetStr6517 = 0.0;
static double g_paeWsX6517 = 0.3127, g_paeWsY6517 = 0.3290;
static double g_paeMeasX6517 = 0.0, g_paeMeasY6517 = 0.0;
static double g_paeDxyFull6517 = 0.0, g_paeSpread6517 = 0.0;
static double g_paeGainR6517 = 1.0, g_paeGainB6517 = 1.0;
static double g_paeP10_6517 = 0.0, g_paeP50_6517 = 0.0, g_paeP90_6517 = 0.0, g_paeP99_6517 = 0.0;
static double g_paeChroma6517 = 0.0, g_paeVeg6517 = 0.0, g_paeSky6517 = 0.0, g_paeSkin6517 = 0.0, g_paeNeutralFrac6517 = 0.0;
static int g_paeCut6517 = 0;
// interner Zustand (nur Render-Thread)
static int g_paeStateValid6517 = 0;
static double g_paeWsX6517s = 0.95047, g_paeWsZ6517s = 1.08883; // geglaetteter Szenen-Weisspunkt (XYZ, Y=1)
static double g_paeStrSmooth6517 = 0.0;
static double g_paeHistPrev6517[16];
static int g_paeHistValid6517 = 0;
static CFAbsoluteTime g_paeLastUpdT6517 = 0.0;
static float g_paeScrU6517[PX_PAE_CELLS6517], g_paeScrV6517[PX_PAE_CELLS6517], g_paeScrS6517[PX_PAE_CELLS6517], g_paeScrD6517[PX_PAE_CELLS6517];

static double px_pae_clamp6517(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
static double px_pae_smooth6517(double e0, double e1, double x) {
    double t = px_pae_clamp6517((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
static int px_pae_cmpf6517(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x < y) ? -1 : ((x > y) ? 1 : 0);
}
static void px_pae_mul3_6517(const double A[9], const double B[9], double C[9]) {
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
        C[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j];
}
static void px_pae_matvec3_6517(const double A[9], const double v[3], double o[3]) {
    o[0] = A[0] * v[0] + A[1] * v[1] + A[2] * v[2];
    o[1] = A[3] * v[0] + A[4] * v[1] + A[5] * v[2];
    o[2] = A[6] * v[0] + A[7] * v[1] + A[8] * v[2];
}
static void px_pae_oklab6517(double r, double g, double b, double *L, double *A, double *B) {
    double r7 = 1.6604910021 * r - 0.5876411387 * g - 0.0728498633 * b;
    double g7 = -0.1245504746 * r + 1.1328998971 * g - 0.0083494226 * b;
    double b7 = -0.0181507634 * r - 0.1005788981 * g + 1.1187296613 * b;
    double l = 0.4122214708 * r7 + 0.5363325363 * g7 + 0.0514459929 * b7;
    double m = 0.2119034982 * r7 + 0.6806995451 * g7 + 0.1073969566 * b7;
    double s = 0.0883024619 * r7 + 0.2817188376 * g7 + 0.6299787005 * b7;
    double l_ = cbrt(l), m_ = cbrt(m), s_ = cbrt(s);
    *L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
    *A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
    *B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
}
static double px_pae_histpct6517(const int *h, int nb, long long tot, double q, double lo, double hi) {
    if (tot <= 0) return 0.0;
    long long target = (long long)(q * (double)tot);
    if (target < 0) target = 0;
    if (target >= tot) target = tot - 1;
    long long acc = 0;
    for (int i = 0; i < nb; i++) {
        acc += h[i];
        if (acc > target) { double f = ((double)i + 0.5) / (double)nb; return pow(10.0, lo + f * (hi - lo)); }
    }
    return 0.0;
}
static void PXPAEUpdate6517(const float *cells) {
    if (!cells) return;
    NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
    float pMinNits = [ud objectForKey:@"px.paeNeutralMinNits"] ? [ud floatForKey:@"px.paeNeutralMinNits"] : 8.0f;
    float pMaxNits = [ud objectForKey:@"px.paeNeutralMaxNits"] ? [ud floatForKey:@"px.paeNeutralMaxNits"] : 160.0f;
    float pChromaMax = [ud objectForKey:@"px.paeNeutralChromaMax"] ? [ud floatForKey:@"px.paeNeutralChromaMax"] : 0.018f;
    int pMinSamples = [ud objectForKey:@"px.paeMinNeutralSamples"] ? (int)[ud integerForKey:@"px.paeMinNeutralSamples"] : 128;
    float pEdgeMax = [ud objectForKey:@"px.paeEdgeLimit"] ? [ud floatForKey:@"px.paeEdgeLimit"] : 0.10f;
    float pAdaptStr = [ud objectForKey:@"px.paeAdaptStrength"] ? [ud floatForKey:@"px.paeAdaptStrength"] : 0.12f;
    float pAdaptMax = [ud objectForKey:@"px.paeAdaptMax"] ? [ud floatForKey:@"px.paeAdaptMax"] : 0.20f;
    float pMaxDxy = [ud objectForKey:@"px.paeMaxAdaptDeltaUV"] ? [ud floatForKey:@"px.paeMaxAdaptDeltaUV"] : 0.003f;
    float pAlpha = [ud objectForKey:@"px.paeTemporalAdaptAlpha"] ? [ud floatForKey:@"px.paeTemporalAdaptAlpha"] : 0.08f;
    float pCutTh = [ud objectForKey:@"px.paeSceneCutThreshold"] ? [ud floatForKey:@"px.paeSceneCutThreshold"] : 0.55f;
    if (pAlpha < 0.01f) pAlpha = 0.01f;
    if (pAlpha > 1.0f) pAlpha = 1.0f;
    if (pAdaptStr < 0.0f) pAdaptStr = 0.0f;
    if (pAdaptMax < 0.0f) pAdaptMax = 0.0f;
    if (pAdaptMax > 1.0f) pAdaptMax = 1.0f;
    if (pMinSamples < 4) pMinSamples = 4;

    enum { PAE_HN = 256 };
    const double logLo = -0.30102999566, logSpan = 3.30102999566;
    int lhist[PAE_HN]; memset(lhist, 0, sizeof(lhist));
    long long ltot = 0;
    double chist[16]; for (int ci = 0; ci < 16; ci++) chist[ci] = 0.0;
    long long ctot = 0;
    int nCand = 0, mbHit[40]; for (int mi = 0; mi < 40; mi++) mbHit[mi] = 0;
    double chromaSum = 0.0; int midN = 0, vegN = 0, skyN = 0, skinN = 0;
    const double wr = 0.2627, wg = 0.6780, wb = 0.0593;
    const double m2x[9] = { 0.6369580483, 0.1446169036, 0.1688809752, 0.2627002120, 0.6779980715, 0.0593017165, 0.0, 0.0280726930, 1.0609850577 };
    for (int i = 0; i < PX_PAE_CELLS6517; i++) {
        double r = cells[i * 4 + 0], g = cells[i * 4 + 1], b = cells[i * 4 + 2], edge = cells[i * 4 + 3];
        if (r < 0.0) r = 0.0; if (g < 0.0) g = 0.0; if (b < 0.0) b = 0.0;
        double Yl = wr * r + wg * g + wb * b; double nits = Yl * 1000.0;
        if (nits > 0.5) {
            double fn = (log10(nits) - logLo) / logSpan;
            if (fn < 0.0) fn = 0.0; if (fn > 0.999999) fn = 0.999999;
            lhist[(int)(fn * PAE_HN)]++; ltot++;
            int cb = (int)(fn * 16.0); if (cb < 0) cb = 0; if (cb > 15) cb = 15;
            chist[cb] += 1.0; ctot++;
        }
        double L = 0.0, A = 0.0, B = 0.0; px_pae_oklab6517(r, g, b, &L, &A, &B);
        double C = sqrt(A * A + B * B);
        double h = atan2(B, A) * 57.29577951308232; if (h < 0.0) h += 360.0;
        int gx = i % PX_PAE_GW6517, gy = i / PX_PAE_GW6517;
        if (nits >= 5.0 && nits <= 400.0) {
            chromaSum += C; midN++;
            if (h >= 95.0 && h <= 165.0 && C > 0.02) vegN++;
            if (gy < 45 && h >= 195.0 && h <= 285.0 && C > 0.008 && C < 0.12 && nits > 20.0) skyN++;
            if (h >= 25.0 && h <= 80.0 && C > 0.025 && C < 0.20) skinN++;
        }
        if (nits >= (double)pMinNits && nits <= (double)pMaxNits && C < (double)pChromaMax && edge < (double)pEdgeMax) {
            double X = m2x[0] * r + m2x[1] * g + m2x[2] * b;
            double Y = m2x[3] * r + m2x[4] * g + m2x[5] * b;
            double Z = m2x[6] * r + m2x[7] * g + m2x[8] * b;
            if (Y > 1e-6) {
                double u = px_pae_clamp6517(X / Y, 0.1, 3.0), v = px_pae_clamp6517(Z / Y, 0.1, 3.0);
                g_paeScrU6517[nCand] = (float)u; g_paeScrV6517[nCand] = (float)v;
                int mbx = (gx * 8) / PX_PAE_GW6517, mby = (gy * 5) / PX_PAE_GH6517;
                mbHit[mby * 8 + mbx]++;
                nCand++;
            }
        }
    }
    if (ctot > 0) { for (int ci = 0; ci < 16; ci++) chist[ci] /= (double)ctot; }
    double p10 = px_pae_histpct6517(lhist, PAE_HN, ltot, 0.10, logLo, logLo + logSpan);
    double p50 = px_pae_histpct6517(lhist, PAE_HN, ltot, 0.50, logLo, logLo + logSpan);
    double p90 = px_pae_histpct6517(lhist, PAE_HN, ltot, 0.90, logLo, logLo + logSpan);
    double p99 = px_pae_histpct6517(lhist, PAE_HN, ltot, 0.99, logLo, logLo + logSpan);
    g_paeP10_6517 = p10; g_paeP50_6517 = p50; g_paeP90_6517 = p90; g_paeP99_6517 = p99;
    g_paeChroma6517 = midN > 0 ? chromaSum / (double)midN : 0.0;
    g_paeVeg6517 = midN > 0 ? (double)vegN / (double)midN : 0.0;
    g_paeSky6517 = midN > 0 ? (double)skyN / (double)midN : 0.0;
    g_paeSkin6517 = midN > 0 ? (double)skinN / (double)midN : 0.0;
    g_paeNeutralFrac6517 = (double)nCand / (double)PX_PAE_CELLS6517;
    double cutDist = 0.0;
    if (g_paeHistValid6517) { for (int ci = 0; ci < 16; ci++) cutDist += fabs(chist[ci] - g_paeHistPrev6517[ci]); cutDist *= 0.5; }
    int cut = (g_paeHistValid6517 && cutDist > (double)pCutTh) ? 1 : 0;
    g_paeCut6517 = cut;
    for (int ci = 0; ci < 16; ci++) g_paeHistPrev6517[ci] = chist[ci];
    g_paeHistValid6517 = 1;

    int wasValid = g_paeStateValid6517;
    double medU = 0.95047, medV = 1.08883, spread = 9.0;
    if (nCand >= 4) {
        memcpy(g_paeScrS6517, g_paeScrU6517, (size_t)nCand * sizeof(float));
        qsort(g_paeScrS6517, (size_t)nCand, sizeof(float), px_pae_cmpf6517);
        medU = (double)g_paeScrS6517[nCand / 2];
        memcpy(g_paeScrS6517, g_paeScrV6517, (size_t)nCand * sizeof(float));
        qsort(g_paeScrS6517, (size_t)nCand, sizeof(float), px_pae_cmpf6517);
        medV = (double)g_paeScrS6517[nCand / 2];
        for (int i = 0; i < nCand; i++) {
            double du = (double)g_paeScrU6517[i] - medU, dv = (double)g_paeScrV6517[i] - medV;
            g_paeScrD6517[i] = (float)sqrt(du * du + dv * dv);
        }
        qsort(g_paeScrD6517, (size_t)nCand, sizeof(float), px_pae_cmpf6517);
        spread = (double)g_paeScrD6517[(nCand * 3) / 4];
    }
    double ws_sum = medU + 1.0 + medV;
    double measX = medU / ws_sum, measY = 1.0 / ws_sum;
    g_paeMeasX6517 = (nCand >= 4) ? measX : 0.0;
    g_paeMeasY6517 = (nCand >= 4) ? measY : 0.0;
    double cCount = px_pae_smooth6517((double)pMinSamples, (double)pMinSamples * 4.0, (double)nCand);
    int mbOcc = 0; for (int mi = 0; mi < 40; mi++) if (mbHit[mi] >= 2) mbOcc++;
    double cSpatial = px_pae_clamp6517(((double)mbOcc - 1.0) / 3.0, 0.0, 1.0);
    double cAgree = 1.0 - px_pae_smooth6517(0.02, 0.10, spread);
    double cTemp = 1.0;
    if (wasValid && !cut) {
        double ps = g_paeWsX6517s + 1.0 + g_paeWsZ6517s;
        double pxs = g_paeWsX6517s / ps, pys = 1.0 / ps;
        cTemp = 1.0 - px_pae_smooth6517(0.02, 0.08, hypot(measX - pxs, measY - pys));
    }
    double rawConf = cCount * cSpatial * cAgree;
    double conf = rawConf * ((!wasValid || cut) ? 1.0 : cTemp);
    double alpha = (double)pAlpha;
    if (nCand >= 8) {
        if (!wasValid || cut) { g_paeWsX6517s = medU; g_paeWsZ6517s = medV; }
        else if (rawConf > 0.01) { g_paeWsX6517s += (medU - g_paeWsX6517s) * alpha; g_paeWsZ6517s += (medV - g_paeWsZ6517s) * alpha; }
    }
    double Ws[3] = { g_paeWsX6517s, 1.0, g_paeWsZ6517s };
    static const double MB[9] = { 0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296 };
    static const double MBinv[9] = { 0.9869929, -0.1470543, 0.1599627, 0.4323053, 0.5183603, 0.0492912, -0.0085287, 0.0400428, 0.9684867 };
    static const double RGB2XYZ[9] = { 0.6369580483, 0.1446169036, 0.1688809752, 0.2627002120, 0.6779980715, 0.0593017165, 0.0, 0.0280726930, 1.0609850577 };
    static const double XYZ2RGB[9] = { 1.716651187971268, -0.355670783776392, -0.253366281373660, -0.666684351832489, 1.616481236634939, 0.015768545813911, 0.017639857445311, -0.042770613257809, 0.942103121235474 };
    static const double D65[3] = { 0.95047, 1.0, 1.08883 };
    double lmsS[3], lmsD[3];
    px_pae_matvec3_6517(MB, Ws, lmsS); px_pae_matvec3_6517(MB, D65, lmsD);
    double Dg[9] = { 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int i = 0; i < 3; i++) { double den = fabs(lmsS[i]) > 1e-6 ? lmsS[i] : 1e-6; Dg[i * 3 + i] = lmsD[i] / den; }
    double tmp[9], Axyz[9], Arg[9];
    px_pae_mul3_6517(Dg, MB, tmp);
    px_pae_mul3_6517(MBinv, tmp, Axyz);
    px_pae_mul3_6517(Axyz, RGB2XYZ, tmp);
    px_pae_mul3_6517(XYZ2RGB, tmp, Arg);
    double wsA[3]; px_pae_matvec3_6517(Axyz, Ws, wsA);
    double sw = Ws[0] + Ws[1] + Ws[2];
    double x0 = Ws[0] / sw, y0 = Ws[1] / sw;
    double ss = wsA[0] + wsA[1] + wsA[2];
    double dFull = 0.0;
    if (ss > 1e-9) { double x1 = wsA[0] / ss, y1 = wsA[1] / ss; dFull = hypot(x1 - x0, y1 - y0); }
    double target = (double)pAdaptStr * conf;
    if (target > (double)pAdaptMax) target = (double)pAdaptMax;
    if (target < 0.0) target = 0.0;
    if ((double)pMaxDxy > 1e-6 && dFull > 1e-6) { double lim = (double)pMaxDxy / dFull; if (target > lim) target = lim; }
    double strS;
    if (!wasValid || cut) strS = target; else strS = g_paeStrSmooth6517 + (target - g_paeStrSmooth6517) * alpha;
    if (strS < 0.0) strS = 0.0;
    if (strS > (double)pAdaptMax) strS = (double)pAdaptMax;
    double M[9];
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) { double id = (r == c) ? 1.0 : 0.0; M[r * 3 + c] = id + strS * (Arg[r * 3 + c] - id); }
    for (int i = 0; i < 9; i++) g_paeMat6517[i] = (float)M[i];
    g_paeOn6517 = (strS > 0.0002) ? 1.0f : 0.0f;
    double gr = M[0] + M[1] + M[2], gg = M[3] + M[4] + M[5], gb = M[6] + M[7] + M[8];
    g_paeGainR6517 = fabs(gg) > 1e-6 ? gr / gg : 1.0;
    g_paeGainB6517 = fabs(gg) > 1e-6 ? gb / gg : 1.0;
    double wsm = g_paeWsX6517s + 1.0 + g_paeWsZ6517s;
    g_paeWsX6517 = g_paeWsX6517s / wsm; g_paeWsY6517 = 1.0 / wsm;
    g_paeValid6517 = (nCand >= 8) ? 1 : 0;
    g_paeN6517 = nCand; g_paeConf6517 = conf; g_paeStrength6517 = strS; g_paeTargetStr6517 = target;
    g_paeDxyFull6517 = dFull; g_paeSpread6517 = spread; g_paeStrSmooth6517 = strS;
    g_paeStateValid6517 = 1; g_paeUpdates6517++;
}
static void PXPAEDone6517(int slot) {
    if (slot >= 0 && slot < 2) atomic_store(&g_paeSlotState6517[slot], 2);
}
static int PXPAEPrepare6517(BOOL enabled) {
    if (!g_paeSlotInit6517) { g_paeSlotInit6517 = 1; atomic_init(&g_paeSlotState6517[0], 0); atomic_init(&g_paeSlotState6517[1], 0); }
    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    if (now - g_paeLastUpdT6517 > 2.0) { g_paeStateValid6517 = 0; g_paeHistValid6517 = 0; g_paeStrSmooth6517 = 0.0; g_paeOn6517 = 0.0f; }
    for (int s2 = 0; s2 < 2; s2++) {
        if (atomic_load(&g_paeSlotState6517[s2]) == 2) {
            if (enabled && g_paeStatsBuf6517[s2]) PXPAEUpdate6517((const float *)g_paeStatsBuf6517[s2].contents);
            atomic_store(&g_paeSlotState6517[s2], 0);
        }
    }
    if (!enabled) { g_paeOn6517 = 0.0f; return -1; }
    int pref = g_paeFrameTick6517 & 1, slot = -1;
    if (atomic_load(&g_paeSlotState6517[pref]) == 0) slot = pref;
    else if (atomic_load(&g_paeSlotState6517[pref ^ 1]) == 0) slot = pref ^ 1;
    if (slot < 0 || !g_paeStatsBuf6517[slot]) return -1;
    atomic_store(&g_paeSlotState6517[slot], 1);
    g_paeFrameTick6517++;
    g_paeLastUpdT6517 = now;
    return slot;
}

// 6518 TIE: Texture Integrity Engine - Diagnose (HF-Energie je Stufe, Flat-Sigma, Detail-Delta, Kantenerhalt,
// statischer Temporal-Residual) + schlafende Denoiser (Spatial bilateral luma-gefuehrt, Temporal MC-History).
#define PX_TEX_GW6518 160
#define PX_TEX_GH6518 90
#define PX_TEX_CELLS6518 (160 * 90)
static atomic_int g_texSlotState6518[2]; // 0 frei, 1 BUSY, 2 READY
static int g_texSlotInit6518 = 0, g_texFrameTick6518 = 0, g_texDiagUpdates6518 = 0;
static id<MTLBuffer> g_texDiagBuf6518[2];
static int g_texSlotTmpValid6518[2] = { 0, 0 };
static CFAbsoluteTime g_texLastUpdT6518 = 0.0;
static double g_texHF_A6518 = 0.0, g_texHF_B6518 = 0.0, g_texHF_D6518 = 0.0, g_texHF_P6518 = 0.0;
static double g_texFlatSigma6518 = 0.0, g_texChromaRes6518 = 0.0, g_texTemporalRes6518 = 0.0;
static double g_texEdgePreserve6518 = 1.0, g_texMotion6518 = 0.0, g_texFlatFrac6518 = 0.0;
static int g_texDiagN6518 = 0, g_texDiagTmp6518 = 0;
static double g_texEdgeFrac6519 = 0.0, g_texGradMean6519 = 0.0;
static unsigned g_texDiagRateCnt6518 = 0;
static float g_texScrA6518[PX_TEX_CELLS6518], g_texScrC6518[PX_TEX_CELLS6518], g_texScrT6518[PX_TEX_CELLS6518];
static float g_texCurY6518[PX_TEX_CELLS6518], g_texPrevY6518[PX_TEX_CELLS6518];
static uint8_t g_texCurFlat6518[PX_TEX_CELLS6518], g_texPrevFlat6518[PX_TEX_CELLS6518];
static int g_texPrevValid6518 = 0;
static int px_tex_cmpf6518(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x < y) ? -1 : ((x > y) ? 1 : 0); }
static void PXTEXDiagUpdate6518(const float *cells, int slot) {
    if (!cells) return;
    int nAgg = 0, flatN = 0, edgeN = 0, tempN = 0;
    double sHfA = 0.0, sHfB = 0.0, sHfD = 0.0, sHfP = 0.0, sMv = 0.0, sEf = 0.0, sEs = 0.0, sGAll = 0.0;
    for (int i = 0; i < PX_TEX_CELLS6518; i++) {
        const float *c = cells + i * 12;
        float hfF = c[0], hfS = c[1], hfT = c[2], hfP = c[3];
        float gf = c[4], gs = c[5], hfc = c[6], gmin = c[7];
        float ym = c[8], mvl = c[9];
        if (ym > 0.003f) { sHfA += hfT; sHfB += hfS; sHfD += hfF; sHfP += hfP; nAgg++; sMv += mvl; sGAll += gs; }
        int flat = (gmin < 0.0015f && ym > 0.008f && ym < 0.5f && mvl < 0.75f) ? 1 : 0;
        if (flat) { g_texScrA6518[flatN] = hfF; g_texScrC6518[flatN] = hfc; flatN++; }
        if (gs > 0.004f) { sEf += (double)gf; sEs += (double)gs; edgeN++; }
        if (g_texPrevValid6518 && g_texPrevFlat6518[i] && flat) {
            double dy = fabs((double)ym - (double)g_texPrevY6518[i]) * 1000.0;
            g_texScrT6518[tempN++] = (float)dy;
        }
        g_texCurY6518[i] = ym; g_texCurFlat6518[i] = (uint8_t)flat;
    }
    g_texHF_A6518 = nAgg > 0 ? (sHfA / (double)nAgg) * 1000.0 : 0.0;
    g_texHF_B6518 = nAgg > 0 ? (sHfB / (double)nAgg) * 1000.0 : 0.0;
    g_texHF_D6518 = nAgg > 0 ? (sHfD / (double)nAgg) * 1000.0 : 0.0;
    g_texHF_P6518 = nAgg > 0 ? (sHfP / (double)nAgg) * 1000.0 : 0.0;
    g_texMotion6518 = nAgg > 0 ? sMv / (double)nAgg : 0.0;
    g_texEdgePreserve6518 = (edgeN > 0 && sEs > 1e-9) ? (sEf / sEs) : 1.0;
    double fsig = 0.0, csig = 0.0;
    if (flatN > 8) {
        qsort(g_texScrA6518, (size_t)flatN, sizeof(float), px_tex_cmpf6518);
        qsort(g_texScrC6518, (size_t)flatN, sizeof(float), px_tex_cmpf6518);
        fsig = 1.4826 * (double)g_texScrA6518[flatN / 2] * 1000.0;
        csig = 1.4826 * (double)g_texScrC6518[flatN / 2] * 1000.0;
    }
    g_texFlatSigma6518 = fsig; g_texChromaRes6518 = csig;
    double tres = 0.0;
    if (tempN > 16) {
        qsort(g_texScrT6518, (size_t)tempN, sizeof(float), px_tex_cmpf6518);
        tres = 1.4826 * (double)g_texScrT6518[tempN / 2];
    }
    g_texTemporalRes6518 = tres;
    g_texFlatFrac6518 = (double)flatN / (double)PX_TEX_CELLS6518;
    g_texDiagN6518 = nAgg;
    g_texEdgeFrac6519 = nAgg > 0 ? (double)edgeN / (double)nAgg : 0.0;
    g_texGradMean6519 = nAgg > 0 ? (sGAll / (double)nAgg) * 1000.0 : 0.0;
    g_texDiagTmp6518 = (slot >= 0 && slot < 2) ? g_texSlotTmpValid6518[slot] : 0;
    g_texDiagUpdates6518++;
    memcpy(g_texPrevY6518, g_texCurY6518, sizeof(g_texPrevY6518));
    memcpy(g_texPrevFlat6518, g_texCurFlat6518, sizeof(g_texPrevFlat6518));
    g_texPrevValid6518 = 1;
}
static void PXTEXDiagDone6518(int slot) { if (slot >= 0 && slot < 2) atomic_store(&g_texSlotState6518[slot], 2); }
static int PXTEXDiagPrepare6518(BOOL enabled, BOOL startNew) {
    if (!g_texSlotInit6518) { g_texSlotInit6518 = 1; atomic_init(&g_texSlotState6518[0], 0); atomic_init(&g_texSlotState6518[1], 0); }
    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    if (now - g_texLastUpdT6518 > 2.0) { g_texPrevValid6518 = 0; }
    for (int s2 = 0; s2 < 2; s2++) {
        if (atomic_load(&g_texSlotState6518[s2]) == 2) {
            if (enabled && g_texDiagBuf6518[s2]) PXTEXDiagUpdate6518((const float *)g_texDiagBuf6518[s2].contents, s2);
            atomic_store(&g_texSlotState6518[s2], 0);
        }
    }
    if (!enabled || !startNew) return -1;
    int pref = g_texFrameTick6518 & 1, slot = -1;
    if (atomic_load(&g_texSlotState6518[pref]) == 0) slot = pref;
    else if (atomic_load(&g_texSlotState6518[pref ^ 1]) == 0) slot = pref ^ 1;
    if (slot < 0 || !g_texDiagBuf6518[slot]) return -1;
    atomic_store(&g_texSlotState6518[slot], 1);
    g_texFrameTick6518++;
    g_texLastUpdT6518 = now;
    return slot;
}

// 6520 Auto-Struktur-Gate: Gstruct (mehrskalig) aus Gate-Map 640x360, 160x90-Stichprobe -> P50/P85 ->
// TL = clamp(lowScale*G50, lowMin, lowMax), TH = clamp(highScale*G85, highMin, highMax), EMA + max. Aenderung/Update,
// Reset bei Szenenwechsel. Chroma-Schutz separat (Kantenmaske, 1px dilatiert) im px_rcas_detail.
#define PX_GATE_CELLS6520 (160 * 90)
static atomic_int g_gateSlotState6520[2];
static int g_gateSlotInit6520 = 0;
static id<MTLBuffer> g_gateStatsBuf6520[2];
static unsigned g_gateFrameTick6520 = 0;
static id<MTLBuffer> g_nbrStatsBuf6522[2];
static int g_nbrDiagOn6522 = 0;
static double g_texNbrWeightMean6522 = 0.0, g_texNbrCorrMean6522 = 0.0, g_texNbrDeltaRMS6522 = 0.0;
static double g_gateTL6520 = 0.006, g_gateTH6520 = 0.030;
static int g_gateThreshValid6520 = 0, g_gateUpdates6520 = 0;
static double g_gateG50_6520 = 0.0, g_gateG85_6520 = 0.0;
static double g_gateMean6520 = 0.0, g_gateP25_6520 = 0.0, g_gateP50_6520 = 0.0, g_gateP75_6520 = 0.0, g_gateOpenFrac6520 = 0.0;
static float g_gateLowUse6520 = 0.006f, g_gateHighUse6520 = 0.030f, g_gateChromaMix6520 = 0.85f;
static float g_gateSort6520[PX_GATE_CELLS6520], g_gateGateVals6520[PX_GATE_CELLS6520];
static int px_gate_cmpf6520(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x < y) ? -1 : ((x > y) ? 1 : 0); }
static void PXGateUpdate6520(const float *vals, const float *nbrVals) {
    if (!vals) return;
    NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
    float pLo = [ud objectForKey:@"px.texGatePercentileLow"] ? [ud floatForKey:@"px.texGatePercentileLow"] : 50.0f;
    float pHi = [ud objectForKey:@"px.texGatePercentileHigh"] ? [ud floatForKey:@"px.texGatePercentileHigh"] : 85.0f;
    float sLo = [ud objectForKey:@"px.texGateLowScale"] ? [ud floatForKey:@"px.texGateLowScale"] : 0.85f;
    float sHi = [ud objectForKey:@"px.texGateHighScale"] ? [ud floatForKey:@"px.texGateHighScale"] : 1.15f;
    float loMin = [ud objectForKey:@"px.texGateLowMin"] ? [ud floatForKey:@"px.texGateLowMin"] : 0.0006f;
    float loMax = [ud objectForKey:@"px.texGateLowMax"] ? [ud floatForKey:@"px.texGateLowMax"] : 0.020f;
    float hiMin = [ud objectForKey:@"px.texGateHighMin"] ? [ud floatForKey:@"px.texGateHighMin"] : 0.0022f;
    float hiMax = [ud objectForKey:@"px.texGateHighMax"] ? [ud floatForKey:@"px.texGateHighMax"] : 0.040f;
    float emaA = [ud objectForKey:@"px.texGateThresholdEMA"] ? [ud floatForKey:@"px.texGateThresholdEMA"] : 0.10f;
    float maxCh = [ud objectForKey:@"px.texGateMaxChangePerUpdate"] ? [ud floatForKey:@"px.texGateMaxChangePerUpdate"] : 0.10f;
    if (emaA < 0.01f) emaA = 0.01f;
    if (emaA > 1.0f) emaA = 1.0f;
    if (maxCh < 0.01f) maxCh = 0.01f;
    if (maxCh > 1.0f) maxCh = 1.0f;
    if (pLo < 1.0f) pLo = 1.0f;
    if (pLo > 98.0f) pLo = 98.0f;
    if (pHi < pLo + 1.0f) pHi = pLo + 1.0f;
    if (pHi > 99.0f) pHi = 99.0f;
    memcpy(g_gateSort6520, vals, (size_t)PX_GATE_CELLS6520 * sizeof(float));
    qsort(g_gateSort6520, (size_t)PX_GATE_CELLS6520, sizeof(float), px_gate_cmpf6520);
    int iLo = (int)(((double)pLo / 100.0) * (double)(PX_GATE_CELLS6520 - 1));
    int iHi = (int)(((double)pHi / 100.0) * (double)(PX_GATE_CELLS6520 - 1));
    double g50 = (double)g_gateSort6520[iLo], g85 = (double)g_gateSort6520[iHi];
    g_gateG50_6520 = g50; g_gateG85_6520 = g85;
    double rawTL = (double)sLo * g50; if (rawTL < (double)loMin) rawTL = (double)loMin; if (rawTL > (double)loMax) rawTL = (double)loMax;
    double rawTH = (double)sHi * g85; if (rawTH < (double)hiMin) rawTH = (double)hiMin; if (rawTH > (double)hiMax) rawTH = (double)hiMax;
    if (rawTH < rawTL + 0.002) rawTH = rawTL + 0.002;
    int cut = g_paeCut6517;
    if (!g_gateThreshValid6520 || cut) { g_gateTL6520 = rawTL; g_gateTH6520 = rawTH; }
    else {
        double tl = g_gateTL6520 + (rawTL - g_gateTL6520) * (double)emaA;
        double th = g_gateTH6520 + (rawTH - g_gateTH6520) * (double)emaA;
        double tlLo = g_gateTL6520 * (1.0 - (double)maxCh), tlHi = g_gateTL6520 * (1.0 + (double)maxCh);
        double thLo = g_gateTH6520 * (1.0 - (double)maxCh), thHi = g_gateTH6520 * (1.0 + (double)maxCh);
        if (tl < tlLo) tl = tlLo; if (tl > tlHi) tl = tlHi;
        if (th < thLo) th = thLo; if (th > thHi) th = thHi;
        g_gateTL6520 = tl; g_gateTH6520 = th;
    }
    if (g_gateTH6520 < g_gateTL6520 + 0.002) g_gateTH6520 = g_gateTL6520 + 0.002;
    g_gateThreshValid6520 = 1;
    double tl2 = g_gateTL6520, th2 = g_gateTH6520;
    double gsum = 0.0; int gopen = 0;
    for (int i = 0; i < PX_GATE_CELLS6520; i++) {
        double x = (double)vals[i];
        double t = (x - tl2) / (th2 - tl2);
        if (t < 0.0) t = 0.0; if (t > 1.0) t = 1.0;
        double gv = t * t * (3.0 - 2.0 * t);
        g_gateGateVals6520[i] = (float)gv; gsum += gv; if (gv > 0.5) gopen++;
    }
    g_gateMean6520 = gsum / (double)PX_GATE_CELLS6520;
    g_gateOpenFrac6520 = (double)gopen / (double)PX_GATE_CELLS6520;
    qsort(g_gateGateVals6520, (size_t)PX_GATE_CELLS6520, sizeof(float), px_gate_cmpf6520);
    g_gateP25_6520 = (double)g_gateGateVals6520[PX_GATE_CELLS6520 / 4];
    g_gateP50_6520 = (double)g_gateGateVals6520[PX_GATE_CELLS6520 / 2];
    g_gateP75_6520 = (double)g_gateGateVals6520[(PX_GATE_CELLS6520 * 3) / 4];
    g_gateUpdates6520++;
    if (nbrVals) {
        double sw = 0.0, sc = 0.0, sd = 0.0;
        for (int i = 0; i < PX_GATE_CELLS6520; i++) {
            const float *q = nbrVals + i * 4;
            sw += (double)q[0]; sc += (double)q[1]; sd += (double)q[2] * (double)q[2];
        }
        g_texNbrWeightMean6522 = sw / (double)PX_GATE_CELLS6520;
        g_texNbrCorrMean6522 = sc / (double)PX_GATE_CELLS6520;
        g_texNbrDeltaRMS6522 = sqrt(sd / (double)PX_GATE_CELLS6520);
    } else { g_texNbrWeightMean6522 = 0.0; g_texNbrCorrMean6522 = 0.0; g_texNbrDeltaRMS6522 = 0.0; }
}
static void PXGateStatsDone6520(int slot) { if (slot >= 0 && slot < 2) atomic_store(&g_gateSlotState6520[slot], 2); }
static int PXGateStatsPrepare6520(BOOL enabled, BOOL startNew) {
    if (!g_gateSlotInit6520) { g_gateSlotInit6520 = 1; atomic_init(&g_gateSlotState6520[0], 0); atomic_init(&g_gateSlotState6520[1], 0); }
    for (int s2 = 0; s2 < 2; s2++) {
        if (atomic_load(&g_gateSlotState6520[s2]) == 2) {
            if (enabled && g_gateStatsBuf6520[s2]) PXGateUpdate6520((const float *)g_gateStatsBuf6520[s2].contents, (g_nbrDiagOn6522 && g_nbrStatsBuf6522[s2]) ? (const float *)g_nbrStatsBuf6522[s2].contents : NULL);
            atomic_store(&g_gateSlotState6520[s2], 0);
        }
    }
    if (!enabled || !startNew) return -1;
    int pref = (int)(g_gateFrameTick6520 & 1u), slot = -1;
    if (atomic_load(&g_gateSlotState6520[pref]) == 0) slot = pref;
    else if (atomic_load(&g_gateSlotState6520[pref ^ 1]) == 0) slot = pref ^ 1;
    if (slot < 0 || !g_gateStatsBuf6520[slot]) return -1;
    atomic_store(&g_gateSlotState6520[slot], 1);
    return slot;
}

// 6523 Neutraler Store-Fast-Path: Auswahl nur bei exakt neutralen Look-Parametern (bit-identische Ausgabe).
static int g_storeNeutralSel6523 = 0;
static int g_texHPMode6526 = 0, g_texHPFallback6526 = 0; // 6526 Unified Detail/RCAS Diagnose (0 aus, 1 Piper-Cache, 2 Piper-Neuaufbau, 3 Fallback _texRcas)
static unsigned long long g_texHPBuilds6526 = 0;
static id<MTLTexture> PXMakeHP6526(id<MTLDevice> dev, NSUInteger w, NSUInteger h) { // 6526 R16F HP-Detailmap
    if (!dev || w == 0 || h == 0) return nil;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    return [dev newTextureWithDescriptor:d];
}
static id<MTLComputePipelineState> PXSelectStorePipe6523(id<MTLComputePipelineState> linPipe, id<MTLComputePipelineState> neutralPipe) {
    if (!linPipe || !neutralPipe) return linPipe;
    NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
    BOOL fastCfg = [ud objectForKey:@"px.storeNeutralFast"] ? ([ud integerForKey:@"px.storeNeutralFast"] != 0) : YES;
    if (!fastCfg) { g_storeNeutralSel6523 = 0; return linPipe; }
    float shL = [ud objectForKey:@"px.shadowLift"] ? [ud floatForKey:@"px.shadowLift"] : 0.0f;
    float pwA = [ud objectForKey:@"px.paperWhite"] ? [ud floatForKey:@"px.paperWhite"] : 0.0f;
    float satA = [ud objectForKey:@"px.saturation"] ? [ud floatForKey:@"px.saturation"] : 1.0f;
    float tmA = [ud objectForKey:@"px.tonemap"] ? [ud floatForKey:@"px.tonemap"] : 0.0f;
    float wbRv = [ud objectForKey:@"px.wbR"] ? [ud floatForKey:@"px.wbR"] : 0.93f;
    float wbBv = [ud objectForKey:@"px.wbB"] ? [ud floatForKey:@"px.wbB"] : 1.09f;
    float lcA = [ud objectForKey:@"px.lookContrast"] ? [ud floatForKey:@"px.lookContrast"] : 1.0f;
    float lclA = [ud objectForKey:@"px.lookClarity"] ? [ud floatForKey:@"px.lookClarity"] : 0.0f;
    float ltoeA = [ud objectForKey:@"px.lookToe"] ? [ud floatForKey:@"px.lookToe"] : 0.0f;
    float lmapA = [ud objectForKey:@"px.lookMapStrength"] ? [ud floatForKey:@"px.lookMapStrength"] : 0.0f; // IQ-014: lookMap default OFF again (user veto, ChatGPT round56)
    float llcA = [ud objectForKey:@"px.lookLocalContrast"] ? [ud floatForKey:@"px.lookLocalContrast"] : 0.0f;
    float lrefA = [ud objectForKey:@"px.lookRefStrength"] ? [ud floatForKey:@"px.lookRefStrength"] : 0.0f;
    float ltoneA = [ud objectForKey:@"px.lookRefTone"] ? [ud floatForKey:@"px.lookRefTone"] : 0.0f;
    float ntA = [ud objectForKey:@"px.noiseTone"] ? [ud floatForKey:@"px.noiseTone"] : 0.0f; // IQ-014 noise-aware tone (default off)
    BOOL autoExp = [ud boolForKey:@"px.tempAutoExp"];
    BOOL neutral = shL == 0.0f && pwA == 0.0f && satA == 1.0f && tmA == 0.0f && wbRv == 1.0f && wbBv == 1.0f && lcA == 1.0f && lclA == 0.0f && ltoeA == 0.0f && lmapA == 0.0f && llcA == 0.0f && lrefA == 0.0f && ltoneA == 0.0f && ntA == 0.0f && g_paeOn6517 == 0.0f && !autoExp;
    g_storeNeutralSel6523 = neutral ? 1 : 0;
    return neutral ? neutralPipe : linPipe;
}

// 6525 GPU-Pass-Timing Fallback: nur bei px.perfPassTiming=1 wird der bestehende Encode-Pfad an
// 8 Phasengrenzen auf je eigene Command Buffers (serielle Queue) aufgeteilt; jede CB misst
// GPUEndTime-GPUStartTime im Completion-Handler (EMA 0.10, Maske/Counter gegen Null-Taeuschung).
// Bei perfPassTiming=0 bleibt der Originalpfad (2 CBs, keine Split-Handler) unveraendert.
static int g_ptEnabledLast6525 = 0, g_ptLastWasOn6525 = 0, g_ptPhaseMask6525 = 0;
static unsigned long long g_ptUpdates6525 = 0;
static double g_ptPhaseMs6525[8];
static double g_ptCpu1Ms6525 = 0.0, g_ptCpu2Ms6525 = 0.0;
static void PXPT6525Attach6525(id<MTLCommandBuffer> cb, int phase) {
    if (!cb || phase < 0 || phase > 7) return;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull hcb6525) {
        double s6525 = hcb6525.GPUStartTime, e6525 = hcb6525.GPUEndTime;
        if (e6525 > s6525 && s6525 > 0.0) {
            double ms = (e6525 - s6525) * 1000.0;
            if (ms > 0.0 && ms < 1000.0) {
                int msk = (1 << phase);
                @synchronized ([NSNull null]) {
                    if ((g_ptPhaseMask6525 & msk) == 0) g_ptPhaseMs6525[phase] = ms;
                    else g_ptPhaseMs6525[phase] += (ms - g_ptPhaseMs6525[phase]) * 0.10;
                    g_ptPhaseMask6525 |= msk;
                    if (phase == 7) g_ptUpdates6525++;
                }
            }
        }
    }];
}
static int PXPT6525ValidCount(void) { int n = 0, m = g_ptPhaseMask6525; for (int i = 0; i < 8; i++) if (m & (1 << i)) n++; return n; }
static void PXPT6525Commit6525(id<MTLCommandBuffer> cb, int phase) {
    PXPT6525Attach6525(cb, phase);
    [cb commit];
}
static double PXPT6525Total(void) { double s = 0.0; for (int i = 0; i < 8; i++) s += g_ptPhaseMs6525[i]; return s; }

// 6534 Pass-Timing-Inventur (nur bei px.perfPassTiming=1): MTLComputePassDescriptor/BitPassDescriptor
// sampleBufferAttachments fuer alle aktiven Compute-/Blit-Passes; MetalFX Temporal/Spatial als
// klar gekennzeichnete Intervalle (CB-Dauer minus direkte Nachbar-Summen); Resolve asynchron.
enum {
    PCP6534_YUV = 0, PCP6534_VISION, PCP6534_RMASK, PCP6534_MBLUR, PCP6534_MPREV,
    PCP6534_TEMPORAL, PCP6534_PIPERFEED, PCP6534_SPATIAL, PCP6534_SPATIALDEN,
    PCP6534_GATEMAP, PCP6534_GATESTATS, PCP6534_RCAS, PCP6534_EDGEAA,
    PCP6534_DENOISEOUT, PCP6534_DETAILXFER, PCP6534_PAE, PCP6534_TIEDIAG,
    PCP6534_STORE, PCP6534_EDGEAA_SEP, PCP6534_REFINE_SEP, PCP6534_DETAILMAP, PCP6534_COUNT
};
static const int kPCBuf6534[PCP6534_COUNT] = { 0,0,0,0,0, -1, 1,-1, 1,1,1,1,1,1,1,1,1,1, 1,1, 1 }; // A17: +EdgeAASep,+RefineSep (CB2); A33: +DetailMap (CB2)
static const int kPCS6534[PCP6534_COUNT]   = { 0,2,4,6,8, -1, 0,-1, 2,4,6,8,10,12,14,16,18,20, 10,22, 24 }; // A17: EdgeAASep 10 (exklusiv zu Fusion 10), RefineSep 22; A33: DetailMap 24
static const int kPCE6534[PCP6534_COUNT]   = { 1,3,5,7,9, -1, 1,-1, 3,5,7,9,11,13,15,17,19,21, 11,23, 25 };
static const char *kPCName6534[PCP6534_COUNT] = { "Yuv","VisionConv","ReactiveMask","MaskBlur","MaskPrevBlit","TemporalIncl","PiperFeed","SpatialIncl","SpatialDenoise","GateMap","GateStats","Rcas","EdgeAARefine","DenoiseOut","DetailTransfer","Pae","TieDiag","Store","EdgeAASep","RefineSep","DetailMap" };
static double g_pcMsRing6534[PCP6534_COUNT][192];
static int g_pcMsIdx6534[PCP6534_COUNT], g_pcMsN6534[PCP6534_COUNT];
static unsigned long long g_pcCount6534[PCP6534_COUNT], g_pcDrop6534[PCP6534_COUNT];
static double g_pcEma6534[PCP6534_COUNT], g_pcLast6534[PCP6534_COUNT];
static int g_pcCounterOK6534 = 0, g_pcEnabledLast6534 = 0, g_pcLastWasOn6534 = 0, g_pcValidLast6534 = 0;
static unsigned long long g_pcFramesValid6534 = 0, g_pcFramesDrop6534 = 0;
static double g_pcCb1Ema6534 = 0.0, g_pcCb2Ema6534 = 0.0;
static id<MTLComputeCommandEncoder> PXNewCE6534(id<MTLCommandBuffer> cb, id<MTLCounterSampleBuffer> sb, int startIdx, int endIdx, int passId, uint64_t *mask) {
    if (!sb) return [cb computeCommandEncoder];
    MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
    pd.sampleBufferAttachments[0].sampleBuffer = sb;
    pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)startIdx;
    pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)endIdx;
    if (mask) *mask |= (1ULL << passId);
    return [cb computeCommandEncoderWithDescriptor:pd];
}
static id<MTLBlitCommandEncoder> PXNewBlt6534(id<MTLCommandBuffer> cb, id<MTLCounterSampleBuffer> sb, int startIdx, int endIdx, int passId, uint64_t *mask) {
    if (!sb) return [cb blitCommandEncoder];
    MTLBlitPassDescriptor *pd = [MTLBlitPassDescriptor blitPassDescriptor];
    pd.sampleBufferAttachments[0].sampleBuffer = sb;
    pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)startIdx;
    pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)endIdx;
    if (mask) *mask |= (1ULL << passId);
    return [cb blitCommandEncoderWithDescriptor:pd];
}
static void PC6534Add(int i, double ms) {
    if (i < 0 || i >= PCP6534_COUNT) return;
    if (!(ms >= 0.0 && ms < 1000.0)) { g_pcDrop6534[i]++; return; }
    g_pcLast6534[i] = ms;
    g_pcEma6534[i] = (g_pcCount6534[i] == 0) ? ms : (g_pcEma6534[i] + (ms - g_pcEma6534[i]) * 0.10);
    g_pcCount6534[i]++;
    int idx = g_pcMsIdx6534[i];
    g_pcMsRing6534[i][idx] = ms;
    g_pcMsIdx6534[i] = (idx + 1) % 192;
    if (g_pcMsN6534[i] < 192) g_pcMsN6534[i]++;
}
static NSDictionary *PCSnapshot6534(void) {
    NSMutableDictionary *passes = [NSMutableDictionary dictionaryWithCapacity:PCP6534_COUNT];
    double ema[PCP6534_COUNT]; unsigned long long cnt[PCP6534_COUNT], drp[PCP6534_COUNT];
    unsigned long long frames = 0, drops = 0;
    double cb1 = 0.0, cb2 = 0.0;
    @synchronized ([NSNull null]) {
        frames = g_pcFramesValid6534; drops = g_pcFramesDrop6534;
        cb1 = g_pcCb1Ema6534; cb2 = g_pcCb2Ema6534;
        for (int i = 0; i < PCP6534_COUNT; i++) {
            ema[i] = g_pcEma6534[i]; cnt[i] = g_pcCount6534[i]; drp[i] = g_pcDrop6534[i];
            int n = g_pcMsN6534[i];
            double mean = 0.0, p50 = 0.0, p95 = 0.0;
            if (n > 0) {
                double tmp[192]; double sum = 0.0;
                for (int k = 0; k < n; k++) { tmp[k] = g_pcMsRing6534[i][k]; sum += tmp[k]; }
                mean = sum / (double)n;
                for (int a = 1; a < n; a++) { double v = tmp[a]; int b = a - 1; while (b >= 0 && tmp[b] > v) { tmp[b + 1] = tmp[b]; b--; } tmp[b + 1] = v; }
                int i50 = (int)(0.50 * (double)(n - 1)); int i95 = (int)(0.95 * (double)(n - 1));
                if (i50 < 0) i50 = 0; if (i50 >= n) i50 = n - 1;
                if (i95 < 0) i95 = 0; if (i95 >= n) i95 = n - 1;
                p50 = tmp[i50]; p95 = tmp[i95];
            }
            NSString *nm = [NSString stringWithUTF8String:kPCName6534[i]];
            passes[nm] = @{ @"meanMs": @(mean), @"p50Ms": @(p50), @"p95Ms": @(p95), @"emaMs": @(ema[i]), @"lastMs": @(g_pcLast6534[i]), @"n": @((double)cnt[i]), @"dropped": @((double)drp[i]), @"rate": @(frames ? (double)cnt[i] / (double)frames : 0.0) };
        }
    }
    double s1sum = 0.0, s2sum = 0.0;
    for (int i = 0; i < PCP6534_COUNT; i++) {
        if (i == PCP6534_TEMPORAL || i == PCP6534_SPATIAL) continue;
        double rate = frames ? (double)cnt[i] / (double)frames : 0.0; if (rate > 1.0) rate = 1.0;
        double contrib = ema[i] * rate;
        if (i <= PCP6534_MPREV) s1sum += contrib;
        else s2sum += contrib;
    }
    double tIncl = ema[PCP6534_TEMPORAL], sIncl = ema[PCP6534_SPATIAL];
    double r1 = cb1 - s1sum - tIncl, r2 = cb2 - s2sum - sIncl;
    return @{
        @"passes": passes, @"framesValid": @((double)frames), @"framesDropped": @((double)drops),
        @"cb1Ms": @(cb1), @"cb2Ms": @(cb2),
        @"stage1PassSumMs": @(s1sum), @"stage2PassSumMs": @(s2sum),
        @"stage1ResidualMs": @(r1), @"stage2ResidualMs": @(r2),
        @"temporalInclEmaMs": @(tIncl), @"spatialInclEmaMs": @(sIncl),
        @"yuvEmaMs": @(ema[PCP6534_YUV]), @"storeEmaMs": @(ema[PCP6534_STORE])
    };
}

static void PXApplyLiveParams(void) {
    // 6245: zeitbasiert statt frame-basiert, damit der Aufruf aus einem Timer
    // genauso funktioniert wie aus dem Renderdurchlauf.
    static CFAbsoluteTime lastCall = 0;
    CFAbsoluteTime nowCall = CFAbsoluteTimeGetCurrent();
    if (nowCall - lastCall < 0.4) return;
    lastCall = nowCall;
    NSString *pdoc = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
    NSString *pp = pdoc.length ? [pdoc stringByAppendingPathComponent:@"params.txt"] : nil;
    NSString *txt = pp ? [NSString stringWithContentsOfFile:pp encoding:NSUTF8StringEncoding error:nil] : nil;
    if (!txt.length) return;
    for (NSString *ln in [txt componentsSeparatedByString:@"\n"]) {
        NSRange eq = [ln rangeOfString:@"="];
        if (eq.location == NSNotFound) continue;
        NSString *k = [[ln substringToIndex:eq.location]
                       stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
        NSString *v = [[ln substringFromIndex:eq.location + 1]
                       stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
        NSUserDefaults *ud2 = [NSUserDefaults standardUserDefaults];
        if ([k isEqualToString:@"clean"] || [k isEqualToString:@"cleanStrength"] ||
            [k isEqualToString:@"px.cleanStrength"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.cleanStrength"];
        } else if ([k isEqualToString:@"nis"] || [k isEqualToString:@"px.nis"]) {
            [ud2 setBool:([v intValue] != 0) forKey:@"px.nis"];
        } else if ([k isEqualToString:@"nisSharp"] || [k isEqualToString:@"px.nisSharp"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.nisSharp"];
        } else if ([k isEqualToString:@"easu"] || [k isEqualToString:@"px.easu"]) {
            [ud2 setBool:([v intValue] != 0) forKey:@"px.easu"];
        } else if ([k isEqualToString:@"smaa"] || [k isEqualToString:@"px.smaa"]) {
            [ud2 setBool:([v intValue] != 0) forKey:@"px.smaa"];
        } else if ([k isEqualToString:@"casStrength"] || [k isEqualToString:@"px.casStrength"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.casStrength"];
        } else if ([k isEqualToString:@"freeze"] || [k isEqualToString:@"px.freeze"]) {
            [ud2 setBool:([v intValue] != 0) forKey:@"px.freeze"];
        } else if ([k isEqualToString:@"smaaPost"] || [k isEqualToString:@"px.smaaPost"]) {
            [ud2 setBool:([v intValue] != 0) forKey:@"px.smaaPost"];
        } else if ([k isEqualToString:@"smaaPre"] || [k isEqualToString:@"px.smaaPre"]) {
            [ud2 setBool:([v intValue] != 0) forKey:@"px.smaaPre"];
        } else if ([k isEqualToString:@"casLuma"] || [k isEqualToString:@"px.casLuma"]) {
            [ud2 setBool:([v intValue] != 0) forKey:@"px.casLuma"];
        } else if ([k isEqualToString:@"clar"] || [k isEqualToString:@"px.clar"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.clar"];
        } else if ([k isEqualToString:@"refine"] || [k isEqualToString:@"px.refine"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.refine"];
        } else if ([k isEqualToString:@"adaptiveSharp"] || [k isEqualToString:@"px.adaptiveSharp"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.adaptiveSharp"];
        } else if ([k isEqualToString:@"deblock"] || [k isEqualToString:@"px.deblock"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.deblock"];
        } else if ([k isEqualToString:@"chromaBilateral"] || [k isEqualToString:@"px.chromaBilateral"]) {
            [ud2 setBool:([v intValue] != 0) forKey:@"px.chromaBilateral"];
        } else if ([k isEqualToString:@"chromaPhaseFix"] || [k isEqualToString:@"px.chromaPhaseFix"]) { // 6573: Left-sited Chroma im HDR-Linear-Pfad phasenkorrigiert
            [ud2 setBool:([v intValue] != 0) forKey:@"px.chromaPhaseFix"];
        } else if ([k isEqualToString:@"visualDetail"] || [k isEqualToString:@"px.visualDetail"]) { // 6575: opt-in Visual-Quality-Test Detail (Default 0)
            [ud2 setBool:([v intValue] != 0) forKey:@"px.visualDetail"];
        } else if ([k isEqualToString:@"visualHighlightCool"] || [k isEqualToString:@"px.visualHighlightCool"]) { // 6575: opt-in Highlight-Cool-Look (Default 0)
            [ud2 setBool:([v intValue] != 0) forKey:@"px.visualHighlightCool"];
        } else if ([k isEqualToString:@"smaaQuality"] || [k isEqualToString:@"px.smaaQuality"]) {
            int q = [v intValue];
            if (q < 0) q = 0;
            if (q > 3) q = 3;
            [ud2 setInteger:q forKey:@"px.smaaQuality"];
        } else if ([k isEqualToString:@"temporalDenoise"] || [k isEqualToString:@"tdenoise"] ||
                   [k isEqualToString:@"px.temporalDenoise"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.8f) f = 0.8f;
            [ud2 setFloat:f forKey:@"px.temporalDenoise"];
        } else if ([k isEqualToString:@"magicDenoise"] || [k isEqualToString:@"px.magicDenoise"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 2.0f) f = 2.0f;
            [ud2 setFloat:f forKey:@"px.magicDenoise"];
        } else if ([k isEqualToString:@"fsr1Sharpness"] || [k isEqualToString:@"px.fsr1Sharpness"]) {
            float f = [v floatValue];
            if (f < -0.6f) f = -0.6f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.fsr1Sharpness"];
        } else if ([k isEqualToString:@"magicLanczos"] || [k isEqualToString:@"px.magicLanczos"]) {
            [ud2 setBool:([v intValue] != 0) forKey:@"px.magicLanczos"];
        } else if ([k isEqualToString:@"dnOut"] || [k isEqualToString:@"px.magicDenoiseOut"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 2.0f) f = 2.0f;
            [ud2 setFloat:f forKey:@"px.magicDenoiseOut"];
        } else if ([k isEqualToString:@"bitrate"] || [k isEqualToString:@"bitrateValue"] ||
                   [k isEqualToString:@"px.bitrateValue"]) {
            int br = [v intValue];
            if (br < 2000) br = 2000;
            if (br > 1000000) br = 1000000; // 6322
            [ud2 setInteger:br forKey:@"px.bitrateValue"];
            [ud2 setInteger:2 forKey:@"px.bitrateMode"];
        } else if ([k isEqualToString:@"postSharp"] || [k isEqualToString:@"px.magicPostSharp"]) {
            float f = [v floatValue];
            if (f < -0.6f) f = -0.6f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.magicPostSharp"];
        } else if ([k isEqualToString:@"magicSharpen"] || [k isEqualToString:@"px.magicSharpenLevel"]) {
            int m = [v intValue];
            if (m < 0) m = 0;
            if (m > 5) m = 5;
            [ud2 setInteger:m forKey:@"px.magicSharpenLevel"];
        } else if ([k isEqualToString:@"magicMSAA"] || [k isEqualToString:@"px.magicMSAA"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.magicMSAA"];
        } else if ([k isEqualToString:@"temporal"] || [k isEqualToString:@"px.magicTemporal"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.magicTemporal"];
        } else if ([k isEqualToString:@"edgeAA"] || [k isEqualToString:@"px.edgeAA"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.edgeAA"];
        } else if ([k isEqualToString:@"aaStrength"] || [k isEqualToString:@"px.aaStrength"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.aaStrength"];
        } else if ([k isEqualToString:@"dnLo"] || [k isEqualToString:@"px.magicDnLo"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.2f) f = 0.2f;
            [ud2 setFloat:f forKey:@"px.magicDnLo"];
        } else if ([k isEqualToString:@"dnHi"] || [k isEqualToString:@"px.magicDnHi"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.3f) f = 0.3f;
            [ud2 setFloat:f forKey:@"px.magicDnHi"];
        } else if ([k isEqualToString:@"superRes"]) {
            int m = [v intValue];
            if (m < 0) m = 0;
            if (m > 4) m = 4;
            [ud2 setInteger:m forKey:@"px.superRes"];
        } else if ([k isEqualToString:@"placebo"]) {
            [ud2 setInteger:([v intValue] > 0 ? 1 : 0) forKey:@"px.placebo"];
        } else if ([k isEqualToString:@"stickFilter"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.stickFilter"];
        } else if ([k isEqualToString:@"dzL"] || [k isEqualToString:@"stickDeadzoneL"]) {
            float f = [v floatValue];
            if (f < 0.05f) f = 0.05f;
            if (f > 0.40f) f = 0.40f;
            [ud2 setFloat:f forKey:@"px.stickDeadzoneL"];
        } else if ([k isEqualToString:@"dzR"] || [k isEqualToString:@"stickDeadzoneR"]) {
            float f = [v floatValue];
            if (f < 0.05f) f = 0.05f;
            if (f > 0.40f) f = 0.40f;
            [ud2 setFloat:f forKey:@"px.stickDeadzoneR"];
        } else if ([k isEqualToString:@"dzRY"] || [k isEqualToString:@"stickDeadzoneRY"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.40f) f = 0.40f;
            [ud2 setFloat:f forKey:@"px.stickDeadzoneRY"];
        } else if ([k isEqualToString:@"stickRecal"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.stickRecal"];
        } else if ([k isEqualToString:@"stickMode"] || [k isEqualToString:@"px.stickFilterMode"]) {
            int m = [v intValue];
            if (m < 0) m = 0;
            if (m > 2) m = 2;
            [ud2 setInteger:m forKey:@"px.stickFilterMode"];
        } else if ([k isEqualToString:@"stickConfirm"] || [k isEqualToString:@"px.stickConfirm"]) {
            int m = [v intValue];
            if (m < 2) m = 2;
            if (m > 10) m = 10;
            [ud2 setInteger:m forKey:@"px.stickConfirm"];
        } else if ([k isEqualToString:@"invertRY"] || [k isEqualToString:@"px.invertRY"]) {
            [ud2 setBool:([v intValue] != 0) forKey:@"px.invertRY"];
        } else if ([k isEqualToString:@"hdrAuto"] || [k isEqualToString:@"px.hdrAuto"]) {
            [ud2 setBool:([v intValue] != 0) forKey:@"px.hdrAuto"];
        } else if ([k hasPrefix:@"audioEQ"] || [k hasPrefix:@"px.audioEQ"]) {
            NSString *num = [k hasPrefix:@"px.audioEQ"] ? [k substringFromIndex:10] : [k substringFromIndex:7];
            int idx = [num intValue];
            float f = [v floatValue];
            if (idx >= 0 && idx < 10 && f >= -12.0f && f <= 12.0f) {
                [ud2 setFloat:f forKey:[NSString stringWithFormat:@"px.audioEQ%d", idx]];
            }
        } else if ([k isEqualToString:@"audioBass"] || [k isEqualToString:@"px.audioBass"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 12.0f) f = 12.0f;
            [ud2 setFloat:f forKey:@"px.audioBass"];
        } else if ([k isEqualToString:@"audioRoom"] || [k isEqualToString:@"px.audioRoom"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.audioRoom"];
        } else if ([k isEqualToString:@"audioWidth"] || [k isEqualToString:@"px.audioWidth"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.5f) f = 1.5f;
            [ud2 setFloat:f forKey:@"px.audioWidth"];
        } else if ([k isEqualToString:@"audioBassComp"] || [k isEqualToString:@"px.audioBassComp"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.audioBassComp"];
        } else if ([k isEqualToString:@"audio3D"] || [k isEqualToString:@"px.audio3D"]) {
            [ud2 setBool:([v intValue] != 0) forKey:@"px.audio3D"];
        } else if ([k isEqualToString:@"hdrLinGain"] || [k isEqualToString:@"px.hdrLinGain"]) { // 6331: fehlte im Live-Kanal; 6493 bis 4.0 fuer HDR-Expansion bei niedrigem Quell-Luminanzbereich
            float f = [v floatValue];
            if (f < 0.02f) f = 0.02f;
            if (f > 4.0f) f = 4.0f;
            [ud2 setFloat:f forKey:@"px.hdrLinGain"];
        } else if ([k isEqualToString:@"shadowLift"] || [k isEqualToString:@"px.shadowLift"]) { // 6331
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.10f) f = 0.10f; // 6332: PQ-Domaene, max 0.10
            [ud2 setFloat:f forKey:@"px.shadowLift"];
        } else if ([k isEqualToString:@"paperWhite"] || [k isEqualToString:@"px.paperWhite"]) { // 6333, 6334 bipolar
            float f = [v floatValue];
            if (f < -1.0f) f = -1.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.paperWhite"];
        } else if ([k isEqualToString:@"detailAmt"] || [k isEqualToString:@"px.detailAmt"]) { // 6337
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.5f) f = 1.5f;
            [ud2 setFloat:f forKey:@"px.detailAmt"];
        } else if ([k isEqualToString:@"detailFloor"] || [k isEqualToString:@"px.detailFloor"]) { // 6337
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.05f) f = 0.05f;
            [ud2 setFloat:f forKey:@"px.detailFloor"];
        } else if ([k isEqualToString:@"tpStep"] || [k isEqualToString:@"px.tpStep"]) { // 6497 Testmuster-Schrittweite px/Frame (Default 8)
            int si = [v intValue];
            if (si < 1) si = 1;
            if (si > 64) si = 64;
            [ud2 setInteger:si forKey:@"px.tpStep"];
        } else if ([k isEqualToString:@"hdrTestPattern"] || [k isEqualToString:@"px.hdrTestPattern"]) { // 6477 PQ-Testmuster (0=aus, 1=Grau-Patches, 2=Grau-Rampe, 3=Farb-Patches)
            int m = [v intValue];
            if (m < 0) m = 0;
            if (m > 17) m = 17; // 6514: Modus 18 deaktiviert (Crash-Verdacht 6511/6513; Daten bereits gemessen)
            [ud2 setInteger:m forKey:@"px.hdrTestPattern"];
        } else if ([k isEqualToString:@"piperFreeze"] || [k isEqualToString:@"px.piperFreeze"]) { // 6483 A/B: Piper-Updates einfrieren (letztes gueltiges Ergebnis bleibt)
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.piperFreeze"];
        } else if ([k isEqualToString:@"tbLeadMs"] || [k isEqualToString:@"px.tbLeadMs"]) { // 6501 Vorlauf CMTimebase (HostClock - lead), Default 100 ms
            float f = [v floatValue];
            if (f < 20.0f) f = 20.0f;
            if (f > 150.0f) f = 150.0f;
            [ud2 setFloat:f forKey:@"px.tbLeadMs"];
        } else if ([k isEqualToString:@"ptsGrid"] || [k isEqualToString:@"px.ptsGrid"]) { // 6485 A/B: Phase-Locked 60-Hz-Ausgabe-PTS-Gitter
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.ptsGrid"];
        } else if ([k isEqualToString:@"stage2Shed"] || [k isEqualToString:@"px.stage2Shed"]) { // 6487 A/B: unter Druck optionale Stage-2-Paesse (Piper-Fusion, Spatial-Detail, RCAS) ueberspringen
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.stage2Shed"];
        } else if ([k isEqualToString:@"spatFallback"] || [k isEqualToString:@"px.spatFallback"]) { // 6488 A/B: Extra-Spatial-Detail-Scaler wenn Piper fehlt (Default aus)
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.spatFallback"];
        } else if ([k isEqualToString:@"liveSnapshot"] || [k isEqualToString:@"px.liveSnapshot"]) { // 6488 Monitoring live.jpg (Default aus, opt-in)
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.liveSnapshot"];
        } else if ([k isEqualToString:@"adaptiveTriggers"] || [k isEqualToString:@"px.adaptiveTriggers"]) { // 6510 Adaptive-Trigger-Feedback A/B (Default 1 = an, 0 = aus + reset)
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.adaptiveTriggers"];
        } else if ([k isEqualToString:@"inputRing"] || [k isEqualToString:@"px.inputRing"]) { // 6509 Input-Ring-Export in input.json (Default aus, opt-in)
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.inputRing"];
        } else if ([k isEqualToString:@"perfRings"] || [k isEqualToString:@"px.perfRings"]) { // 6488 Ring-Exporte events/inputs/outputs.json (Default aus, opt-in)
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.perfRings"];
        } else if ([k isEqualToString:@"paeEnabled"] || [k isEqualToString:@"px.paeEnabled"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.paeEnabled"]; // 6517 PAE (Default 1)
                } else if ([k isEqualToString:@"paeAdaptStrength"] || [k isEqualToString:@"px.paeAdaptStrength"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 2.0f) f = 2.0f;
            [ud2 setFloat:f forKey:@"px.paeAdaptStrength"]; // 6517 Bradford-Staerke (Default 0.12)
                } else if ([k isEqualToString:@"paeAdaptMax"] || [k isEqualToString:@"px.paeAdaptMax"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.paeAdaptMax"]; // 6517 max. Mischgewicht (Default 0.20)
                } else if ([k isEqualToString:@"paeNeutralChromaMax"] || [k isEqualToString:@"px.paeNeutralChromaMax"]) {
            float f = [v floatValue];
            if (f < 0.002f) f = 0.002f;
            if (f > 0.08f) f = 0.08f;
            [ud2 setFloat:f forKey:@"px.paeNeutralChromaMax"]; // 6517 OKLab-Chroma-Grenze Neutralkandidaten (Default 0.018)
                } else if ([k isEqualToString:@"paeNeutralMinNits"] || [k isEqualToString:@"px.paeNeutralMinNits"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 200.0f) f = 200.0f;
            [ud2 setFloat:f forKey:@"px.paeNeutralMinNits"]; // 6517 min. Nits Neutralkandidaten (Default 8)
                } else if ([k isEqualToString:@"paeNeutralMaxNits"] || [k isEqualToString:@"px.paeNeutralMaxNits"]) {
            float f = [v floatValue];
            if (f < 10.0f) f = 10.0f;
            if (f > 1000.0f) f = 1000.0f;
            [ud2 setFloat:f forKey:@"px.paeNeutralMaxNits"]; // 6517 max. Nits Neutralkandidaten (Default 160)
                } else if ([k isEqualToString:@"paeMinNeutralSamples"] || [k isEqualToString:@"px.paeMinNeutralSamples"]) {
            int m = [v intValue];
            if (m < 4) m = 4;
            if (m > 5000) m = 5000;
            [ud2 setInteger:m forKey:@"px.paeMinNeutralSamples"]; // 6517 min. Neutrale Zellen (Default 128)
                } else if ([k isEqualToString:@"paeEdgeLimit"] || [k isEqualToString:@"px.paeEdgeLimit"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.paeEdgeLimit"]; // 6517 max. Kantenanteil Zelle (Default 0.10)
                } else if ([k isEqualToString:@"paeMaxAdaptDeltaUV"] || [k isEqualToString:@"px.paeMaxAdaptDeltaUV"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.10f) f = 0.10f;
            [ud2 setFloat:f forKey:@"px.paeMaxAdaptDeltaUV"]; // 6517 max. chromatische Verschiebung (Default 0.003)
                } else if ([k isEqualToString:@"paeTemporalAdaptAlpha"] || [k isEqualToString:@"px.paeTemporalAdaptAlpha"]) {
            float f = [v floatValue];
            if (f < 0.01f) f = 0.01f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.paeTemporalAdaptAlpha"]; // 6517 EMA-Zeitkonstante (Default 0.08)
                } else if ([k isEqualToString:@"paeSceneCutThreshold"] || [k isEqualToString:@"px.paeSceneCutThreshold"]) {
            float f = [v floatValue];
            if (f < 0.05f) f = 0.05f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.paeSceneCutThreshold"]; // 6517 Szenenwechsel-Schwelle Histogramm-L1 (Default 0.55)
                } else if ([k isEqualToString:@"texDiagEnabled"] || [k isEqualToString:@"px.texDiagEnabled"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texDiagEnabled"]; // 6518 TIE Diagnose (Default 1)
                } else if ([k isEqualToString:@"texSpatialEnabled"] || [k isEqualToString:@"px.texSpatialEnabled"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texSpatialEnabled"]; // 6518 TIE Spatial-Denoiser (Default 0)
                } else if ([k isEqualToString:@"texSpatialStrength"] || [k isEqualToString:@"px.texSpatialStrength"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.texSpatialStrength"]; // 6518 TIE Luma-Mischstaerke (Default 0)
                } else if ([k isEqualToString:@"texSpatialRadius"] || [k isEqualToString:@"px.texSpatialRadius"]) {
            int m = [v intValue];
            if (m < 1) m = 1;
            if (m > 2) m = 2;
            [ud2 setInteger:m forKey:@"px.texSpatialRadius"]; // 6518 TIE Radius 1..2 px (Default 1)
                } else if ([k isEqualToString:@"texSpatialSigmaS"] || [k isEqualToString:@"px.texSpatialSigmaS"]) {
            float f = [v floatValue];
            if (f < 0.3f) f = 0.3f;
            if (f > 3.0f) f = 3.0f;
            [ud2 setFloat:f forKey:@"px.texSpatialSigmaS"]; // 6518 TIE Spatial-Sigma (Default 1.0)
                } else if ([k isEqualToString:@"texSpatialSigmaR"] || [k isEqualToString:@"px.texSpatialSigmaR"]) {
            float f = [v floatValue];
            if (f < 0.0005f) f = 0.0005f;
            if (f > 0.1f) f = 0.1f;
            [ud2 setFloat:f forKey:@"px.texSpatialSigmaR"]; // 6518 TIE Range-Sigma linear (Default 0.012)
                } else if ([k isEqualToString:@"texChromaStrength"] || [k isEqualToString:@"px.texChromaStrength"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.texChromaStrength"]; // 6518 TIE Chroma-Mischstaerke (Default 0)
                } else if ([k isEqualToString:@"texTemporalEnabled"] || [k isEqualToString:@"px.texTemporalEnabled"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texTemporalEnabled"]; // 6518 TIE Temporal-Denoiser (Default 0)
                } else if ([k isEqualToString:@"texTemporalMaxAlpha"] || [k isEqualToString:@"px.texTemporalMaxAlpha"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.5f) f = 0.5f;
            [ud2 setFloat:f forKey:@"px.texTemporalMaxAlpha"]; // 6518 TIE max. History-Gewicht (Default 0.12)
                } else if ([k isEqualToString:@"texTemporalResidualLimit"] || [k isEqualToString:@"px.texTemporalResidualLimit"]) {
            float f = [v floatValue];
            if (f < 0.0005f) f = 0.0005f;
            if (f > 0.1f) f = 0.1f;
            [ud2 setFloat:f forKey:@"px.texTemporalResidualLimit"]; // 6518 TIE Residual-Tau linear (Default 0.012)
                } else if ([k isEqualToString:@"texEdgeProtection"] || [k isEqualToString:@"px.texEdgeProtection"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texEdgeProtection"]; // 6518 TIE Kantenschutz (Default 1)
                } else if ([k isEqualToString:@"texEdgeLow"] || [k isEqualToString:@"px.texEdgeLow"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.05f) f = 0.05f;
            [ud2 setFloat:f forKey:@"px.texEdgeLow"]; // 6518 TIE Kantenschutz low (Default 0.004)
                } else if ([k isEqualToString:@"texEdgeHigh"] || [k isEqualToString:@"px.texEdgeHigh"]) {
            float f = [v floatValue];
            if (f < 0.001f) f = 0.001f;
            if (f > 0.1f) f = 0.1f;
            [ud2 setFloat:f forKey:@"px.texEdgeHigh"]; // 6518 TIE Kantenschutz high (Default 0.015)
                } else if ([k isEqualToString:@"texReactiveProtection"] || [k isEqualToString:@"px.texReactiveProtection"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texReactiveProtection"]; // 6518 TIE Reactive-Mask-Schutz (Default 1)
                } else if ([k isEqualToString:@"texSceneCutReset"] || [k isEqualToString:@"px.texSceneCutReset"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texSceneCutReset"]; // 6518 TIE History-Reset bei Szenenwechsel (Default 1)
                } else if ([k isEqualToString:@"texAdaptiveDetail"] || [k isEqualToString:@"px.texAdaptiveDetail"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texAdaptiveDetail"]; // 6519 adaptives Detail-Gating (Default 1)
                } else if ([k isEqualToString:@"texAdaptiveRCAS"] || [k isEqualToString:@"px.texAdaptiveRCAS"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texAdaptiveRCAS"]; // 6519 adaptives RCAS-Gating (Default 1)
                } else if ([k isEqualToString:@"texDetailFlatScale"] || [k isEqualToString:@"px.texDetailFlatScale"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 2.0f) f = 2.0f;
            [ud2 setFloat:f forKey:@"px.texDetailFlatScale"]; // 6519 Detail-Faktor flach (Default 0.30)
                } else if ([k isEqualToString:@"texDetailEdgeScale"] || [k isEqualToString:@"px.texDetailEdgeScale"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 2.0f) f = 2.0f;
            [ud2 setFloat:f forKey:@"px.texDetailEdgeScale"]; // 6519 Detail-Faktor Kante (Default 1.00)
                } else if ([k isEqualToString:@"texRCASFlat"] || [k isEqualToString:@"px.texRCASFlat"]) {
            float f = [v floatValue];
            if (f < -0.6f) f = -0.6f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.texRCASFlat"]; // 6519 RCAS-Pref flach (Default 0.05)
                } else if ([k isEqualToString:@"texRCASEdge"] || [k isEqualToString:@"px.texRCASEdge"]) {
            float f = [v floatValue];
            if (f < -0.6f) f = -0.6f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.texRCASEdge"]; // 6519 RCAS-Pref Kante (Default 0.20)
                } else if ([k isEqualToString:@"texGateGradientLow"] || [k isEqualToString:@"px.texGateGradientLow"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.2f) f = 0.2f;
            [ud2 setFloat:f forKey:@"px.texGateGradientLow"]; // 6519 Gate-Schwelle low linear (Default 0.006)
                } else if ([k isEqualToString:@"texGateGradientHigh"] || [k isEqualToString:@"px.texGateGradientHigh"]) {
            float f = [v floatValue];
            if (f < 0.0005f) f = 0.0005f;
            if (f > 0.5f) f = 0.5f;
            [ud2 setFloat:f forKey:@"px.texGateGradientHigh"]; // 6519 Gate-Schwelle high linear (Default 0.030)
                } else if ([k isEqualToString:@"texGateChromaProtection"] || [k isEqualToString:@"px.texGateChromaProtection"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texGateChromaProtection"]; // 6519 Chromakanten-Schutz (Default 1)
                } else if ([k isEqualToString:@"texDiagRate"] || [k isEqualToString:@"px.texDiagRate"]) {
            int m = [v intValue];
            if (m < 1) m = 1;
            if (m > 120) m = 120;
            [ud2 setInteger:m forKey:@"px.texDiagRate"]; // 6519 TIE-Diagnose jeder N-te Unique-Frame (Default 8)
                } else if ([k isEqualToString:@"texAutoGate"] || [k isEqualToString:@"px.texAutoGate"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texAutoGate"]; // 6520 Auto-Schwellen (Default 1)
                } else if ([k isEqualToString:@"texGatePercentileLow"] || [k isEqualToString:@"px.texGatePercentileLow"]) {
            float f = [v floatValue];
            if (f < 1.0f) f = 1.0f;
            if (f > 98.0f) f = 98.0f;
            [ud2 setFloat:f forKey:@"px.texGatePercentileLow"]; // 6520 P-Low (Default 50)
                } else if ([k isEqualToString:@"texGatePercentileHigh"] || [k isEqualToString:@"px.texGatePercentileHigh"]) {
            float f = [v floatValue];
            if (f < 2.0f) f = 2.0f;
            if (f > 99.0f) f = 99.0f;
            [ud2 setFloat:f forKey:@"px.texGatePercentileHigh"]; // 6520 P-High (Default 85)
                } else if ([k isEqualToString:@"texGateLowScale"] || [k isEqualToString:@"px.texGateLowScale"]) {
            float f = [v floatValue];
            if (f < 0.1f) f = 0.1f;
            if (f > 3.0f) f = 3.0f;
            [ud2 setFloat:f forKey:@"px.texGateLowScale"]; // 6520 TL = Scale*G50 (Default 0.85)
                } else if ([k isEqualToString:@"texGateHighScale"] || [k isEqualToString:@"px.texGateHighScale"]) {
            float f = [v floatValue];
            if (f < 0.1f) f = 0.1f;
            if (f > 3.0f) f = 3.0f;
            [ud2 setFloat:f forKey:@"px.texGateHighScale"]; // 6520 TH = Scale*G85 (Default 1.15)
                } else if ([k isEqualToString:@"texGateLowMin"] || [k isEqualToString:@"px.texGateLowMin"]) {
            float f = [v floatValue];
            if (f < 0.0005f) f = 0.0005f;
            if (f > 0.05f) f = 0.05f;
            [ud2 setFloat:f forKey:@"px.texGateLowMin"]; // 6520 TL min (Default 0.002)
                } else if ([k isEqualToString:@"texGateLowMax"] || [k isEqualToString:@"px.texGateLowMax"]) {
            float f = [v floatValue];
            if (f < 0.001f) f = 0.001f;
            if (f > 0.1f) f = 0.1f;
            [ud2 setFloat:f forKey:@"px.texGateLowMax"]; // 6520 TL max (Default 0.030)
                } else if ([k isEqualToString:@"texGateHighMin"] || [k isEqualToString:@"px.texGateHighMin"]) {
            float f = [v floatValue];
            if (f < 0.001f) f = 0.001f;
            if (f > 0.1f) f = 0.1f;
            [ud2 setFloat:f forKey:@"px.texGateHighMin"]; // 6520 TH min (Default 0.008)
                } else if ([k isEqualToString:@"texGateHighMax"] || [k isEqualToString:@"px.texGateHighMax"]) {
            float f = [v floatValue];
            if (f < 0.002f) f = 0.002f;
            if (f > 0.2f) f = 0.2f;
            [ud2 setFloat:f forKey:@"px.texGateHighMax"]; // 6520 TH max (Default 0.060)
                } else if ([k isEqualToString:@"texGateThresholdEMA"] || [k isEqualToString:@"px.texGateThresholdEMA"]) {
            float f = [v floatValue];
            if (f < 0.01f) f = 0.01f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.texGateThresholdEMA"]; // 6520 EMA Alpha (Default 0.10)
                } else if ([k isEqualToString:@"texGateMaxChangePerUpdate"] || [k isEqualToString:@"px.texGateMaxChangePerUpdate"]) {
            float f = [v floatValue];
            if (f < 0.01f) f = 0.01f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.texGateMaxChangePerUpdate"]; // 6520 max. rel. Aenderung/Update (Default 0.10)
                } else if ([k isEqualToString:@"texGateUpdateRate"] || [k isEqualToString:@"px.texGateUpdateRate"]) {
            int m = [v intValue];
            if (m < 1) m = 1;
            if (m > 60) m = 60;
            [ud2 setInteger:m forKey:@"px.texGateUpdateRate"]; // 6520 Update jeder N-te Frame (Default 8)
                } else if ([k isEqualToString:@"texSpatialFused"] || [k isEqualToString:@"px.texSpatialFused"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texSpatialFused"]; // 6521 Spatial-Denoise in px_rcas_detail fusioniert (Default 1)
                } else if ([k isEqualToString:@"texFusedNeighborCorrection"] || [k isEqualToString:@"px.texFusedNeighborCorrection"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texFusedNeighborCorrection"]; // 6522 Shared-Center-Nachbarkorrektur (Default 1)
                } else if ([k isEqualToString:@"texFusedNeighborBeta"] || [k isEqualToString:@"px.texFusedNeighborBeta"]) {
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.5f) f = 1.5f;
            [ud2 setFloat:f forKey:@"px.texFusedNeighborBeta"]; // 6522 Beta (Default 0.35)
                } else if ([k isEqualToString:@"texFusedNeighborSigmaR"] || [k isEqualToString:@"px.texFusedNeighborSigmaR"]) {
            float f = [v floatValue];
            if (f < 0.0005f) f = 0.0005f;
            if (f > 0.1f) f = 0.1f;
            [ud2 setFloat:f forKey:@"px.texFusedNeighborSigmaR"]; // 6522 SigmaR absolut (Default 0.012)
                } else if ([k isEqualToString:@"storeNeutralFast"] || [k isEqualToString:@"px.storeNeutralFast"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.storeNeutralFast"]; // 6523 neutraler Store-Fast-Path (Default 1)
                } else if ([k isEqualToString:@"texNbrDiag"] || [k isEqualToString:@"px.texNbrDiag"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.texNbrDiag"]; // 6523 Nbr-Probe-Telemetrie nur bei Diagnose (Default 0)
                } else if ([k isEqualToString:@"perfPassTiming"] || [k isEqualToString:@"px.perfPassTiming"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.perfPassTiming"]; // 6525 Diagnose-Split-Timing (Default 0)
                } else if ([k isEqualToString:@"edgeAASeparate"] || [k isEqualToString:@"px.edgeAASeparate"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.edgeAASeparate"]; // A17 Diagnose: 0=Fusion (Default), 1=separater px_edgeaa+px_refine-Pfad
                } else if ([k isEqualToString:@"edgeAADual"] || [k isEqualToString:@"px.edgeAADual"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.edgeAADual"]; // A17 d2 Diagnose: Same-Frame-Dual-Run Einmal-Trigger (Default 0)
                } else if ([k isEqualToString:@"maskPrevLegacyBlit"] || [k isEqualToString:@"px.maskPrevLegacyBlit"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.maskPrevLegacyBlit"]; // A23 Diagnose: 0=A22-Pingpong (Default), 1=originaler MaskPrevBlit
                } else if ([k isEqualToString:@"a23DiagReset"] || [k isEqualToString:@"px.a23DiagReset"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.a23DiagReset"]; // A23 Diagnose: Einmal-Reset von Masken-/Pending-/Temporal-Historie
                } else if ([k isEqualToString:@"rcasReadA26"] || [k isEqualToString:@"px.rcasReadA26"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.rcasReadA26"]; // A26 Diagnose (temporaer): 1=Fallback-HP-Read-Kernel (Default), 0=Original-Sample-Kernel
                } else if ([k isEqualToString:@"storeSplitA28"] || [k isEqualToString:@"px.storeSplitA28"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.storeSplitA28"]; // A28 Diagnose (temporaer): 0=Original kombiniert (Default), 1=getrennter Luma/Chroma-Pass
                } else if ([k isEqualToString:@"detailReuseCenterA30"] || [k isEqualToString:@"px.detailReuseCenterA30"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.detailReuseCenterA30"]; // A30 Diagnose: 0=Original (Default), 1=Same-Texture DetailTransfer-Kernel ohne redundantes Center-Sample
                } else if ([k isEqualToString:@"a45EdgeAABypass"] || [k isEqualToString:@"px.a45EdgeAABypass"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.a45EdgeAABypass"]; // A45 Diagnose v1: 0=Original (Default), 1=EdgeAA-Mischung aus (Refine bleibt eigenstaendig)
                } else if ([k isEqualToString:@"a45RefineBypass"] || [k isEqualToString:@"px.a45RefineBypass"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.a45RefineBypass"]; // A45 Diagnose v2: 0=Original (Default), 1=Refine aus (EdgeAA bleibt)
                } else if ([k isEqualToString:@"a45DetailFlatGateBypass"] || [k isEqualToString:@"px.a45DetailFlatGateBypass"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.a45DetailFlatGateBypass"]; // A45 Diagnose v3: 0=Original (Default), 1=Detail-Flat-Drosselung aus (sDet=1+gateG*(detEdge-1), GateMap/Chroma bleiben)
                } else if ([k isEqualToString:@"a45TempAutoExp"] || [k isEqualToString:@"px.a45TempAutoExp"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.a45TempAutoExp"]; // A45 Diagnose v4: 0=Original (px.tempAutoExp, Default), 1=Temporal-AutoExposure an + Scaler-Neubau/History-Reset
                } else if ([k isEqualToString:@"piperOnA46"] || [k isEqualToString:@"px.piperOnA46"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.piperOnA46"]; // A47 (A46): Piper-Detailpfad 0=aus (Default, Piper/HP-Detail aus Produktionskette entfernt), 1=an (nur nach Domain-Klaerung)
                } else if ([k isEqualToString:@"renderScalePctA41"] || [k isEqualToString:@"px.renderScalePctA41"]) {
            int rsA41 = [v intValue]; if (rsA41 < 50) rsA41 = 50; if (rsA41 > 100) rsA41 = 100; [ud2 setInteger:rsA41 forKey:@"px.renderScalePctA41"]; // A41 Diagnose: interne Zielaufloesung in Prozent (Default 100)
                } else if ([k isEqualToString:@"renderScaleAutoA42"] || [k isEqualToString:@"px.renderScaleAutoA42"]) {
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.renderScaleAutoA42"]; // A42: automatische DRS-Steuerung (Default 0)
                } else if ([k isEqualToString:@"lookContrast"] || [k isEqualToString:@"px.lookContrast"]) { // 6489 Realismus-Look: Luminanz-Kontrast (1.0 = aus)
            float f = [v floatValue];
            if (f < 0.5f) f = 0.5f;
            if (f > 1.4f) f = 1.4f;
            [ud2 setFloat:f forKey:@"px.lookContrast"];
        } else if ([k isEqualToString:@"lookPivot"] || [k isEqualToString:@"px.lookPivot"]) { // 6489 Kontrast-Pivot in nits (Default 203)
            float f = [v floatValue];
            if (f < 50.0f) f = 50.0f;
            if (f > 400.0f) f = 400.0f;
            [ud2 setFloat:f forKey:@"px.lookPivot"];
        } else if ([k isEqualToString:@"lookClarity"] || [k isEqualToString:@"px.lookClarity"]) { // 6492 lokale Klarheit (0 = aus)
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.5f) f = 0.5f;
            [ud2 setFloat:f forKey:@"px.lookClarity"];
        } else if ([k isEqualToString:@"lookToe"] || [k isEqualToString:@"px.lookToe"]) { // 6492 sanfter Shadow-Toe (0 = aus)
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.5f) f = 0.5f;
            [ud2 setFloat:f forKey:@"px.lookToe"];
        } else if ([k isEqualToString:@"lookRefTone"] || [k isEqualToString:@"px.lookRefTone"]) { // 6516 HDR Reference Tone Kurve (0 = aus, 1 = volle Kurve)
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.lookRefTone"];
        } else if ([k isEqualToString:@"lookRefStrength"] || [k isEqualToString:@"px.lookRefStrength"]) { // 6513 PhotorealReferenceTransform Staerke (0 = aus, 1 = volle Korrektur)
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.lookRefStrength"];
        } else if ([k isEqualToString:@"lookLocalContrast"] || [k isEqualToString:@"px.lookLocalContrast"]) { // 6504 lokaler Materialkontrast (0 = aus)
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 0.5f) f = 0.5f;
            [ud2 setFloat:f forKey:@"px.lookLocalContrast"];
        } else if ([k isEqualToString:@"lookMapStrength"] || [k isEqualToString:@"px.lookMapStrength"]) { // 6494 HDR-Mapping-Kurve Strength-Blend (0 = aus, 1 = volle Kurve)
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.lookMapStrength"];
        } else if ([k isEqualToString:@"noiseTone"] || [k isEqualToString:@"px.noiseTone"]) { // IQ-014 noise-aware RefTone master (0=aus Default, 1=an)
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.noiseTone"];
        } else if ([k isEqualToString:@"noiseToneCodes"] || [k isEqualToString:@"px.noiseToneCodes"]) { // IQ-014 PQ threshold in code steps (Default 4)
            float f = [v floatValue];
            if (f < 0.5f) f = 0.5f;
            if (f > 32.0f) f = 32.0f;
            [ud2 setFloat:f forKey:@"px.noiseToneCodes"];
        } else if ([k isEqualToString:@"dupMode"] || [k isEqualToString:@"px.dupMode"]) { // 6495 Duplikat-Politik: 0 = v2 (globalOK+localOK), 1 = Cadence-Pair (Near-Repeat nur direkt nach Unique)
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.dupMode"];
        } else if ([k isEqualToString:@"dupMaxMean8"] || [k isEqualToString:@"px.dupMaxMean8"]) { // 6495 Near-Repeat-Schwelle (8-Bit-Codes, Default 0.05)
            float f = [v floatValue];
            if (f < 0.005f) f = 0.005f;
            if (f > 2.0f) f = 2.0f;
            [ud2 setFloat:f forKey:@"px.dupMaxMean8"];
        } else if ([k isEqualToString:@"saturation"] || [k isEqualToString:@"px.saturation"]) { // 6344
            float f = [v floatValue];
            if (f < 0.65f) f = 0.65f;
            if (f > 1.10f) f = 1.10f;
            [ud2 setFloat:f forKey:@"px.saturation"];
        } else if ([k isEqualToString:@"expReqWidth"] || [k isEqualToString:@"px.expReqWidth"]) { // IQ-014 Exp1: requested stream width override (0=preset)
            [ud2 setInteger:[v integerValue] forKey:@"px.expReqWidth"];
        } else if ([k isEqualToString:@"expReqHeight"] || [k isEqualToString:@"px.expReqHeight"]) { // IQ-014 Exp1
            [ud2 setInteger:[v integerValue] forKey:@"px.expReqHeight"];
        } else if ([k isEqualToString:@"expBitrate"] || [k isEqualToString:@"px.expBitrate"]) { // IQ-014 Exp1: LaunchSpec bwKbpsSent override (0=stored profile)
            [ud2 setInteger:[v integerValue] forKey:@"px.expBitrate"];
        } else if ([k isEqualToString:@"adaptiveResize"] || [k isEqualToString:@"px.adaptiveResize"]) { // IQ-014 Exp1: LaunchSpec adaptiveStreamMode on/off (1=resize an/Default, 0=aus); bridge maps 0 -> disable_adaptive_resize
            [ud2 setBool:([v intValue] != 0) forKey:@"px.adaptiveResize"];
        } else if ([k isEqualToString:@"expEncProfile"] || [k isEqualToString:@"px.expEncProfile"]) { // IQ-014 Exp1: LaunchSpec videoEncoderProfile override (empty = "hw4.1" default)
            if (v.length) [ud2 setObject:v forKey:@"px.expEncProfile"]; else [ud2 removeObjectForKey:@"px.expEncProfile"];
        } else if ([k isEqualToString:@"wbR"] || [k isEqualToString:@"px.wbR"]) { // 6462
            float f = [v floatValue];
            if (f < 0.80f) f = 0.80f;
            if (f > 1.10f) f = 1.10f;
            [ud2 setFloat:f forKey:@"px.wbR"];
        } else if ([k isEqualToString:@"wbB"] || [k isEqualToString:@"px.wbB"]) { // 6462
            float f = [v floatValue];
            if (f < 0.90f) f = 0.90f;
            if (f > 1.25f) f = 1.25f;
            [ud2 setFloat:f forKey:@"px.wbB"];
        } else if ([k isEqualToString:@"tonemap"] || [k isEqualToString:@"px.tonemap"]) { // 6346
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.tonemap"];
        } else if ([k isEqualToString:@"dehaze"] || [k isEqualToString:@"px.dehaze"]) { // 6345
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.dehaze"];
        } else if ([k isEqualToString:@"localContrast"] || [k isEqualToString:@"px.localContrast"]) { // 6353
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.5f) f = 1.5f;
            [ud2 setFloat:f forKey:@"px.localContrast"];
        } else if ([k isEqualToString:@"autoGain"] || [k isEqualToString:@"px.autoGain"]) { // 6354
            [ud2 setBool:([v intValue] != 0) forKey:@"px.autoGain"];
        } else if ([k isEqualToString:@"directRGB"] || [k isEqualToString:@"px.directRGB"]) { // 6356
            [ud2 setBool:([v intValue] != 0) forKey:@"px.directRGB"];
        } else if ([k isEqualToString:@"tempScaler"] || [k isEqualToString:@"px.tempScaler"]) { // 6357
            [ud2 setBool:([v intValue] != 0) forKey:@"px.tempScaler"];
        } else if ([k isEqualToString:@"tempJitter"] || [k isEqualToString:@"px.tempJitter"]) { // 6361
            [ud2 setBool:([v intValue] != 0) forKey:@"px.tempJitter"];
        } else if ([k isEqualToString:@"mvSign"] || [k isEqualToString:@"px.mvSign"]) { // 6364
            float f = [v floatValue];
            if (f < -1.0f) f = -1.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.mvSign"];
        } else if ([k isEqualToString:@"jitSign"] || [k isEqualToString:@"px.jitSign"]) { // 6364
            float f = [v floatValue];
            if (f < -1.0f) f = -1.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.jitSign"];
        } else if ([k isEqualToString:@"denseFlow"] || [k isEqualToString:@"px.denseFlow"]) { // 6367
            [ud2 setBool:([v intValue] != 0) forKey:@"px.denseFlow"];
        } else if ([k isEqualToString:@"tempAutoExp"] || [k isEqualToString:@"px.tempAutoExp"]) { // 6369
            [ud2 setBool:([v intValue] != 0) forKey:@"px.tempAutoExp"];
        } else if ([k isEqualToString:@"tempKernels"] || [k isEqualToString:@"px.tempKernels"]) { // 6369
            [ud2 setBool:([v intValue] != 0) forKey:@"px.tempKernels"];
        } else if ([k isEqualToString:@"tempDepthMode"] || [k isEqualToString:@"px.tempDepthMode"]) { // 6369
            [ud2 setInteger:[v integerValue] forKey:@"px.tempDepthMode"];
        } else if ([k isEqualToString:@"tempResetMode"] || [k isEqualToString:@"px.tempResetMode"]) { // 6369
            [ud2 setInteger:[v integerValue] forKey:@"px.tempResetMode"];
        } else if ([k isEqualToString:@"tempRecreate"] || [k isEqualToString:@"px.tempRecreate"]) { // 6369
            [ud2 setInteger:[v integerValue] forKey:@"px.tempRecreate"];
        } else if ([k isEqualToString:@"tempKernelMask"] || [k isEqualToString:@"px.tempKernelMask"]) { // 6373
            [ud2 setInteger:[v integerValue] forKey:@"px.tempKernelMask"];
        } else if ([k isEqualToString:@"tempMVAlpha"] || [k isEqualToString:@"px.tempMVAlpha"]) { // 6376
            float f = [v floatValue];
            if (f < 0.05f) f = 0.05f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.tempMVAlpha"];
        } else if ([k isEqualToString:@"tempJitterLin"] || [k isEqualToString:@"px.tempJitterLin"]) { // 6378
            [ud2 setBool:([v intValue] != 0) forKey:@"px.tempJitterLin"];
        } else if ([k isEqualToString:@"tempMVDead"] || [k isEqualToString:@"px.tempMVDead"]) { // 6379
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 3.0f) f = 3.0f;
            [ud2 setFloat:f forKey:@"px.tempMVDead"];
        } else if ([k isEqualToString:@"tempJitterScale"] || [k isEqualToString:@"px.tempJitterScale"]) { // 6379
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.5f) f = 1.5f;
            [ud2 setFloat:f forKey:@"px.tempJitterScale"];
        } else if ([k isEqualToString:@"tempJitterPeriod"] || [k isEqualToString:@"px.tempJitterPeriod"]) { // 6379
            [ud2 setInteger:[v integerValue] forKey:@"px.tempJitterPeriod"];
        } else if ([k isEqualToString:@"tempDepthMix"] || [k isEqualToString:@"px.tempDepthMix"]) { // 6379
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.tempDepthMix"];
        } else if ([k isEqualToString:@"tempReactive"] || [k isEqualToString:@"px.tempReactive"]) { // 6380
            [ud2 setBool:([v intValue] != 0) forKey:@"px.tempReactive"];
        } else if ([k isEqualToString:@"tempReactiveAmt"] || [k isEqualToString:@"px.tempReactiveAmt"]) { // 6380
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 10.0f) f = 10.0f; // 6382
            [ud2 setFloat:f forKey:@"px.tempReactiveAmt"];
        } else if ([k isEqualToString:@"tempReactiveUI"] || [k isEqualToString:@"px.tempReactiveUI"]) { // 6380
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.5f) f = 1.5f;
            [ud2 setFloat:f forKey:@"px.tempReactiveUI"];
        } else if ([k isEqualToString:@"tempMaskEMA"] || [k isEqualToString:@"px.tempMaskEMA"]) { // 6383
            float f = [v floatValue];
            if (f < 0.05f) f = 0.05f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.tempMaskEMA"];
        } else if ([k isEqualToString:@"tempMVErrMax"] || [k isEqualToString:@"px.tempMVErrMax"]) { // 6384
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 6.0f) f = 6.0f;
            [ud2 setFloat:f forKey:@"px.tempMVErrMax"];
        } else if ([k isEqualToString:@"tempSpatAmt"] || [k isEqualToString:@"px.tempSpatAmt"]) { // 6397
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.5f) f = 1.5f;
            [ud2 setFloat:f forKey:@"px.tempSpatAmt"];
        } else if ([k isEqualToString:@"tempPiperAmt"] || [k isEqualToString:@"px.tempPiperAmt"]) { // 6398
            float f = [v floatValue];
            if (f < 0.0f) f = 0.0f;
            if (f > 1.5f) f = 1.5f;
            [ud2 setFloat:f forKey:@"px.tempPiperAmt"];
        } else if ([k isEqualToString:@"tempPiperWarp"] || [k isEqualToString:@"px.tempPiperWarp"]) { // 6401
            float f = [v floatValue];
            if (f < -2.0f) f = -2.0f;
            if (f > 2.0f) f = 2.0f;
            [ud2 setFloat:f forKey:@"px.tempPiperWarp"];
        } else if ([k isEqualToString:@"tempVisionFlow"] || [k isEqualToString:@"px.tempVisionFlow"]) { // 6396
            [ud2 setBool:([v intValue] != 0) forKey:@"px.tempVisionFlow"];
        } else if ([k isEqualToString:@"tempVisionAcc"] || [k isEqualToString:@"px.tempVisionAcc"]) { // 6396
            [ud2 setInteger:[v integerValue] forKey:@"px.tempVisionAcc"];
        } else if ([k isEqualToString:@"tempVisionEvery"] || [k isEqualToString:@"px.tempVisionEvery"]) { // 6399
            int ev = [v intValue];
            if (ev < 1) ev = 1;
            if (ev > 6) ev = 6;
            [ud2 setInteger:ev forKey:@"px.tempVisionEvery"];
        } else if ([k isEqualToString:@"tempVisionSign"] || [k isEqualToString:@"px.tempVisionSign"]) { // 6396
            float f = [v floatValue];
            if (f < -1.0f) f = -1.0f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.tempVisionSign"];
        } else if ([k isEqualToString:@"tempVisionScale"] || [k isEqualToString:@"px.tempVisionScale"]) { // 6396
            [ud2 setFloat:[v floatValue] forKey:@"px.tempVisionScale"];
        } else if ([k isEqualToString:@"tempGrid"] || [k isEqualToString:@"px.tempGrid"]) { // 6388
            { int gv = [v integerValue]; [ud2 setInteger:(gv >= 120 ? 128 : (gv >= 88 ? 96 : 48)) forKey:@"px.tempGrid"]; } // 6389
        } else if ([k isEqualToString:@"debugColors"] || [k isEqualToString:@"px.debugColors"]) { // 6385
            [ud2 setBool:([v intValue] != 0) forKey:@"px.debugColors"];
        } else if ([k isEqualToString:@"tempOut1080"] || [k isEqualToString:@"px.tempOut1080"]) { // 6370
            [ud2 setBool:([v intValue] != 0) forKey:@"px.tempOut1080"];
        } else if ([k isEqualToString:@"scalerMode"] || [k isEqualToString:@"px.scalerMode"]) { // A63.0: 0=MetalFX Temporal (A61), 1=MetalFX Spatial Kontrollpfad
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.scalerMode"];
        } else if ([k isEqualToString:@"a61Minimal"] || [k isEqualToString:@"px.a61Minimal"]) { // A61: isolierter Minimal-Rekonstruktionspfad (Temporal direkt auf outW x outH, kein Spatial/Detail/RCAS)
            [ud2 setBool:([v intValue] != 0) forKey:@"px.a61Minimal"];
        } else if ([k isEqualToString:@"a62Probe"] || [k isEqualToString:@"px.a62Probe"]) { // A62: diagnostischer VTFrameProcessor-Probe (Optical Flow + Low-Latency SR), kein Renderpfad-Einfluss
            [ud2 setBool:([v intValue] != 0) forKey:@"px.a62Probe"];
        } else if ([k isEqualToString:@"streamDiag"] || [k isEqualToString:@"px.streamDiag"]) { // A64.7c: nur Metadaten-Diagnose, Default aus, kein Verhaltenseinfluss
            [ud2 setBool:([v intValue] != 0) forKey:@"px.streamDiag"];
        } else if ([k isEqualToString:@"preVtAuDump"] || [k isEqualToString:@"px.preVtAuDump"]) { // IQ-013: opt-in pre-VT HEVC AU diagnostic dump, Default aus
            [ud2 setInteger:([v intValue] != 0 ? 1 : 0) forKey:@"px.preVtAuDump"];
        } else if ([k isEqualToString:@"a64"] || [k isEqualToString:@"a64Mode"] || [k isEqualToString:@"px.a64Mode"]) { // A64.20: V2-Init CoreML-Restpfad (Runtime-Flag, Default aus)
            [ud2 setBool:([v intValue] != 0) forKey:@"px.a64Mode"];
        } else if ([k isEqualToString:@"hevcRestore"] || [k isEqualToString:@"px.hevcRestore"]) { // IQ-014: CoreML HEVC-Restoration v1 (Default aus)
            [ud2 setBool:([v intValue] != 0) forKey:@"px.hevcRestore"];
        } else if ([k isEqualToString:@"a64Reset"] || [k isEqualToString:@"px.a64Reset"]) { // A64.20: Init-Zustand zuruecksetzen (nur wenn nicht busy/ready)
            if ([v intValue] != 0) PXA64ResetState();
        } else if ([k isEqualToString:@"hdrLinear"] || [k isEqualToString:@"px.hdrLinear"]) { // A64.20: Testkonfiguration Shipping-Default (aus)
            [ud2 setBool:([v intValue] != 0) forKey:@"px.hdrLinear"];
        } else if ([k isEqualToString:@"floatMid"] || [k isEqualToString:@"px.floatMid"]) { // A64.20: Testkonfiguration Shipping-Default (aus)
            [ud2 setBool:([v intValue] != 0) forKey:@"px.floatMid"];
        } else if ([k isEqualToString:@"flowAA"] || [k isEqualToString:@"px.flowAA"]) { // 6331
            [ud2 setBool:([v intValue] != 0) forKey:@"px.flowAA"];
        } else if ([k isEqualToString:@"flowScale"] || [k isEqualToString:@"px.flowScale"]) { // 6331
            float f = [v floatValue];
            if (f < 0.1f) f = 0.1f;
            if (f > 1.0f) f = 1.0f;
            [ud2 setFloat:f forKey:@"px.flowScale"];
        } else if ([k isEqualToString:@"tileFlow"] || [k isEqualToString:@"px.tileFlow"]) { // 6335
            [ud2 setBool:([v intValue] != 0) forKey:@"px.tileFlow"];
        } else if ([k isEqualToString:@"frameInterp"] || [k isEqualToString:@"px.frameInterp"]) { // 6338
            [ud2 setBool:([v intValue] != 0) forKey:@"px.frameInterp"];
        } else if ([k isEqualToString:@"dupSkip"] || [k isEqualToString:@"px.dupSkip"]) { // 6408
            [ud2 setBool:([v intValue] != 0) forKey:@"px.dupSkip"];
        } else if ([k isEqualToString:@"dupThresh"] || [k isEqualToString:@"px.dupThresh"]) { // 6408
            [ud2 setFloat:[v floatValue] forKey:@"px.dupThresh"];
        } else if ([k isEqualToString:@"dupFrac"] || [k isEqualToString:@"px.dupFrac"]) { // 6408
            [ud2 setFloat:[v floatValue] forKey:@"px.dupFrac"];
        } else if ([k isEqualToString:@"pacer"] || [k isEqualToString:@"px.pacer"]) { // 6409
            [ud2 setBool:([v intValue] != 0) forKey:@"px.pacer"];
        } else if ([k isEqualToString:@"screenRec"] || [k isEqualToString:@"px.screenRec"]) { // 6424
            [ud2 setBool:([v intValue] != 0) forKey:@"px.screenRec"];
        }
    }
    [[NSFileManager defaultManager] removeItemAtPath:pp error:nil];
}

// 6245: Live-Kanal-Timer. In Modi ohne Placebo-Tick und ohne FSR-Durchlauf
// (z.B. Keine Skalierung) wurde params.txt nie gelesen - der Modus liess sich
// dann nicht mehr zurueckschalten. Der Timer laeuft unabhaengig vom Renderpfad.
static void PXStartLiveParamTimer(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_source_t t = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, q);
        if (!t) return;
        dispatch_source_set_timer(t,
            dispatch_time(DISPATCH_TIME_NOW, 500ull * NSEC_PER_MSEC),
            500ull * NSEC_PER_MSEC, 100ull * NSEC_PER_MSEC);
        dispatch_source_set_event_handler(t, ^{ PXApplyLiveParams(); });
        dispatch_resume(t);
    });
}

static void PXMagicDiag(CVPixelBufferRef pb, int w, int h, int mode) {
    static int frames = 0;
    static CFAbsoluteTime last = 0;
    // 6228: Datei-Ausloeser. In diesem Pfad wird remote.json nicht gelesen;
    // eine Marker-Datei ist der einzige Weg, ein Bild auf Zuruf zu bekommen.
    if (!g_pWantShot) {
        NSString *docs0 = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
        if (docs0.length) {
            NSString *flag = [docs0 stringByAppendingPathComponent:@"shotflag"];
            if ([[NSFileManager defaultManager] fileExistsAtPath:flag]) {
                [[NSFileManager defaultManager] removeItemAtPath:flag error:nil];
                g_pWantShot = YES;
            }
        }
    }
    PXApplyLiveParams();
    frames++;
    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    if (last <= 0) { last = now; return; }
    double dt = now - last;
    if (dt >= 1.0) {
        NSDictionary *d = @{ @"t": @([[NSDate date] timeIntervalSince1970]),
                             @"fps": @(frames / dt),
                             @"w": @(w), @"h": @(h), @"superRes": @(mode),
                             @"rcas": @([[NSUserDefaults standardUserDefaults]
                                         floatForKey:@"px.fsr1Sharpness"]),
                             @"dn": @([[NSUserDefaults standardUserDefaults]
                                       objectForKey:@"px.magicDenoise"]
                                      ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.magicDenoise"]
                                      : 1.0),
                             // 6241: Entkoernung auf der Zielgroesse + Schwellen
                             @"dno": @([[NSUserDefaults standardUserDefaults]
                                        objectForKey:@"px.magicDenoiseOut"]
                                       ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.magicDenoiseOut"]
                                       : 0.0),
                             @"dnlo": @([[NSUserDefaults standardUserDefaults]
                                         objectForKey:@"px.magicDnLo"]
                                        ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.magicDnLo"]
                                        : 0.002),
                             @"dnhi": @([[NSUserDefaults standardUserDefaults]
                                         objectForKey:@"px.magicDnHi"]
                                        ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.magicDnHi"]
                                        : 0.010),
                             @"post": @([[NSUserDefaults standardUserDefaults]
                                        objectForKey:@"px.magicPostSharp"]
                                       ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.magicPostSharp"]
                                       : 0.0),
                             @"sp": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.magicSharpenLevel"]),
                             @"msaa": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.magicMSAA"]),
                             @"temporal": @(g_pTemporalActive),
                             @"trc": @(g_pTemporalRc),
                             @"aa": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.edgeAA"]),
                             @"aaS": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.aaStrength"]
                                      ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.aaStrength"]
                                      : 0.0) };
        NSString *docs = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
        NSData *json = [NSJSONSerialization dataWithJSONObject:d options:0 error:nil];
        if (docs.length && json)
            [json writeToFile:[docs stringByAppendingPathComponent:@"magic.json"] atomically:YES];
        frames = 0; last = now;
    }
    // 6234: Der Bilddump passiert jetzt im Renderer direkt auf der GPU-Textur
    // (PXFSRRenderer.render), nicht mehr hier auf dem CVPixelBuffer.
}

static void PXFSRInitQueue(void);

@interface PyluxVideoDecoder ()
@property (nonatomic, assign) VTDecompressionSessionRef session;
@property (nonatomic, assign) CMVideoFormatDescriptionRef formatDesc;
@property (nonatomic, assign) uint64_t presentationTimeStamp;
@property (nonatomic, strong) AVSampleBufferDisplayLayer *displayLayer;
@property (nonatomic, assign) uint64_t framesDecoded;
@property (nonatomic, assign) BOOL loggedFirstFrame;
@end

// MARK: - PXPlay image post-processing (sharpness / texture / denoise)

static CIContext *gPXFilterContext;
static dispatch_once_t gPXFilterOnce;

static CIContext *PXFilterContext(void) {
    dispatch_once(&gPXFilterOnce, ^{
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        gPXFilterContext = device ? [CIContext contextWithMTLDevice:device] : [CIContext context];
    });
    return gPXFilterContext;
}

/// Applies the three PXPlay sliders to a decoded frame. Returns a new CVPixelBuffer
/// (caller releases) or NULL when all sliders are at zero / the format is unsupported.
static CVPixelBufferRef PXCreateFilteredBuffer(CVPixelBufferRef src) {
    if (!src) return NULL;
    // Upscaling renders on its own async queue; running the synchronous Core
    // Image filters on top of it would block the decoder thread and add latency.
    if ([[NSUserDefaults standardUserDefaults] integerForKey:@"px.superRes"] > 0) return NULL;

    OSType fmt = CVPixelBufferGetPixelFormatType(src);
    BOOL isTenBit = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
                     fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);

    // HDR attachments must be present even when no filter is active.
    if (isTenBit) {
        CVBufferSetAttachment(src, kCVImageBufferColorPrimariesKey,
                              kCVImageBufferColorPrimaries_ITU_R_2020,
                              kCVAttachmentMode_ShouldPropagate);
        CVBufferSetAttachment(src, kCVImageBufferTransferFunctionKey,
                              kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ,
                              kCVAttachmentMode_ShouldPropagate);
        CVBufferSetAttachment(src, kCVImageBufferYCbCrMatrixKey,
                              kCVImageBufferYCbCrMatrix_ITU_R_2020,
                              kCVAttachmentMode_ShouldPropagate);
    }

    NSUserDefaults *defaults = [NSUserDefaults standardUserDefaults];
    double sharpness = [defaults doubleForKey:@"px.sharpness"];
    double texture = [defaults doubleForKey:@"px.texture"];
    double denoise = [defaults doubleForKey:@"px.denoise"];
    if (sharpness < 0.01 && texture < 0.01 && denoise < 0.01) return NULL;

    BOOL supported = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
                      fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ||
                      fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
                      fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange ||
                      fmt == kCVPixelFormatType_32BGRA);
    if (!supported) return NULL;

    CGColorSpaceRef colorSpace = NULL;
    CFTypeRef attachment = CVBufferGetAttachment(src, kCVImageBufferCGColorSpaceKey, NULL);
    if (attachment) colorSpace = (CGColorSpaceRef)CFRetain(attachment);
    if (!colorSpace) {
        colorSpace = isTenBit ? CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ)
                              : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    }

    CIImage *image = [CIImage imageWithCVPixelBuffer:src
                                            options:@{ (id)kCIImageColorSpace: (__bridge id)colorSpace }];
    if (!image) {
        CGColorSpaceRelease(colorSpace);
        return NULL;
    }

    if (denoise >= 0.01) {
        CIFilter *filter = [CIFilter filterWithName:@"CINoiseReduction"];
        [filter setValue:@(denoise * 0.035) forKey:@"inputNoiseLevel"];
        [filter setValue:@(0.4) forKey:@"inputSharpness"];
        [filter setValue:image forKey:kCIInputImageKey];
        if (filter.outputImage) image = filter.outputImage;
    }

    if (texture >= 0.01) {
        CIFilter *unsharp = [CIFilter filterWithName:@"CIUnsharpMask"];
        [unsharp setValue:@(2.5) forKey:@"inputRadius"];
        [unsharp setValue:@(texture * 1.6) forKey:@"inputIntensity"];
        [unsharp setValue:image forKey:kCIInputImageKey];
        if (unsharp.outputImage) image = unsharp.outputImage;

    }

    if (sharpness >= 0.01) {
        CIFilter *unsharp = [CIFilter filterWithName:@"CIUnsharpMask"];
        [unsharp setValue:@(1.0) forKey:@"inputRadius"];
        [unsharp setValue:@(sharpness * 1.3) forKey:@"inputIntensity"];
        [unsharp setValue:image forKey:kCIInputImageKey];
        if (unsharp.outputImage) image = unsharp.outputImage;
    }

    CGRect outExtent = CGRectIntegral(image.extent);
    size_t width = (size_t)MAX(1.0, outExtent.size.width);
    size_t height = (size_t)MAX(1.0, outExtent.size.height);
    NSDictionary *attributes = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (id)kCVPixelBufferPixelFormatTypeKey: @(fmt)
    };
    CVPixelBufferRef destination = NULL;
    CVReturn result = CVPixelBufferCreate(kCFAllocatorDefault, width, height, fmt,
                                          (__bridge CFDictionaryRef)attributes, &destination);
    if (result != kCVReturnSuccess || !destination) {
        CGColorSpaceRelease(colorSpace);
        return NULL;
    }

    if (isTenBit) {
        CVBufferSetAttachment(destination, kCVImageBufferYCbCrMatrixKey,
                              kCVImageBufferYCbCrMatrix_ITU_R_2020,
                              kCVAttachmentMode_ShouldPropagate);
    }

    [PXFilterContext() render:image
              toCVPixelBuffer:destination
                       bounds:CGRectMake(0, 0, width, height)
                   colorSpace:colorSpace];
    CVBufferPropagateAttachments(src, destination);
    CGColorSpaceRelease(colorSpace);
    return destination;
}

// 6098: live monitor. Writes a small JPEG of the decoded frame to
// Documents/live.jpg about once per second, so the PC can pull it over Wi-Fi
// (pymobiledevice3 apps pull --mobdev2-host ... Documents/live.jpg) and follow
// the picture without a cable.
static void PXWriteLiveSnapshot(CVPixelBufferRef src) {
    if (![[NSUserDefaults standardUserDefaults] boolForKey:@"px.liveSnapshot"]) return; // 6488 Monitoring standardmaessig aus (opt-in)
    static CFAbsoluteTime sLast = 0;
    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    if (now - sLast < 1.2) return;
    sLast = now;
    if (!src) return;
    CVPixelBufferRef holdSrc = (CVPixelBufferRef)CFRetain(src);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ // 6409: nicht synchron auf dem VT-Thread
        CIImage *img = [CIImage imageWithCVPixelBuffer:holdSrc];
        if (!img) { CFRelease(holdSrc); return; }
        CGFloat sw = img.extent.size.width, sh = img.extent.size.height;
        if (sw < 2 || sh < 2) { CFRelease(holdSrc); return; }
        CGFloat tw = 480.0, th = 480.0 * sh / sw;
        CIImage *small = [img imageByApplyingTransform:CGAffineTransformMakeScale(tw / sw, th / sh)];
        CIContext *ctx = [CIContext contextWithOptions:nil];
        CGImageRef cg = [ctx createCGImage:small fromRect:CGRectMake(0, 0, tw, th)];
        if (!cg) { CFRelease(holdSrc); return; }
        NSString *docs = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
        if (docs.length) {
            NSString *path = [docs stringByAppendingPathComponent:@"live.jpg"];
            NSURL *url = [NSURL fileURLWithPath:path];
            CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url,
                                                                         CFSTR("public.jpeg"), 1, NULL);
            if (dest) {
                CGImageDestinationAddImage(dest, cg, NULL);
                CGImageDestinationFinalize(dest);
                CFRelease(dest);
            }
        }
        CGImageRelease(cg);
        CFRelease(holdSrc);
    });
}

#pragma mark - AMD FidelityFX FSR 1.0 (EASU + RCAS) in Metal
// Port of AMD FidelityFX Super Resolution 1.0 (ffx_fsr1.h, MIT license,
// Copyright (c) 2021 Advanced Micro Devices, Inc.). PXPlay uses the same
// FSR 1.0 EASU/RCAS algorithm through libplacebo.
// The whole pass runs on the GPU; if anything fails we return NULL and the
// caller displays the untouched decoded frame (never a black screen).

static NSString *PXFSRShaderSource(void) {
    return
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "\n"
     "kernel void px_yuv_to_rgba(texture2d<float, access::sample> texY [[texture(0)]],\n"
     "                           texture2d<float, access::sample> texC [[texture(1)]],\n"
     "                           texture2d<float, access::write> outTex [[texture(2)]],\n"
     "                           constant uint2 &size [[buffer(0)]],\n"
     "                           constant int &tenBit [[buffer(1)]],\n"
     "                           constant int &use2020 [[buffer(2)]],\n"
     "                           constant int &chromaMode [[buffer(3)]],\n"
     "                           constant float2 &jit [[buffer(4)]], // 6453 Ein-Jitter\n"
     "                           uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5 - jit) / float2(size);\n"
     "    float y = texY.sample(s, uv).r;\n"
     "    float2 c;\n"
     "    if (chromaMode != 0) {\n"
     "        // 6288: luma-gefuehrtes Chroma (joint bilateral). Verhindert\n"
     "        // Farbsaume an Kanten, ohne flaechige Farbverlaeufe zu kippen.\n"
     "        float2 cpx = 1.0 / float2(texC.get_width(), texC.get_height());\n"
     "        float2 acc = float2(0.0);\n"
     "        float wacc = 0.0;\n"
     "        for (int j = -1; j <= 1; j += 2) {\n"
     "            for (int i = -1; i <= 1; i += 2) {\n"
     "                float2 off = float2((float)i * 0.25 * cpx.x, (float)j * 0.25 * cpx.y);\n"
     "                float2 cc = texC.sample(s, uv + off).rg;\n"
     "                float yy = texY.sample(s, uv + off).r;\n"
     "                float d = yy - y;\n"
     "                float w = exp(-(d * d) / 0.0015);\n"
     "                acc += cc * w;\n"
     "                wacc += w;\n"
     "            }\n"
     "        }\n"
     "        c = acc / max(wacc, 1e-4);\n"
     "    } else {\n"
     "        c = texC.sample(s, uv).rg;\n"
     "    }\n"
     "    float yy, cb, cr;\n"
     "    if (tenBit != 0) {\n"
     "        yy = (y * 1023.0 - 64.0) / 876.0;\n"
     "        cb = (c.x * 1023.0 - 512.0) / 896.0;\n"
     "        cr = (c.y * 1023.0 - 512.0) / 896.0;\n"
     "    } else {\n"
     "        yy = (y * 255.0 - 16.0) / 219.0;\n"
     "        cb = (c.x * 255.0 - 128.0) / 224.0;\n"
     "        cr = (c.y * 255.0 - 128.0) / 224.0;\n"
     "    }\n"
     "    float3 rgb;\n"
     "    if (use2020 != 0) {\n"
     "        rgb.r = yy + 1.4746 * cr;\n"
     "        rgb.g = yy - 0.1646 * cb - 0.5714 * cr;\n"
     "        rgb.b = yy + 1.8814 * cb;\n"
     "    } else {\n"
     "        rgb.r = yy + 1.5748 * cr;\n"
     "        rgb.g = yy - 0.1873 * cb - 0.4681 * cr;\n"
     "        rgb.b = yy + 1.8556 * cb;\n"
     "    }\n"
     "    outTex.write(float4(rgb, 1.0), gid); // 6321: kein vorzeitiges Clamp; Unorm-Texturen klemmen beim Schreiben selbst\n"
     "}\n"
     "\n"
     "// 6324: Temporal Anti-Shimmer (Opt-in, px.temporalAA). Bewegungsadaptiver\n"
     "// History-Blend: statische Pixel akkumulieren, bewegte nehmen 1:1 das Aktuelle.\n"
     "kernel void px_temporal_accum(texture2d<float, access::sample> cur [[texture(0)]],\n"
     "                              texture2d<float, access::sample> hist [[texture(1)]],\n"
     "                              texture2d<float, access::write> dst [[texture(2)]],\n"
     "                              constant float &strength [[buffer(0)]],\n"
     "                              constant uint2 &size [[buffer(1)]],\n"
     "                              uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    float4 c = cur.read(gid);\n"
     "    float4 h = hist.read(gid);\n"
     "    float diff = max(max(abs(c.r - h.r), abs(c.g - h.g)), abs(c.b - h.b));\n"
     "    float rej = clamp(diff * 14.0, 0.0, 1.0); // 6333: schaerfere Ablehnung = weniger Geist\n"
     "    float alpha = mix(1.0 - 0.45 * strength, 1.0, rej); // 6333\n"
     "    dst.write(mix(h, c, alpha), gid);\n"
     "}\n"
     "\n"
     "// 6328: Temporal-Akkumulation mit Flow-Reprojektion (Opt-in px.flowAA).\n"
     "kernel void px_temporal_accum_flow(texture2d<float, access::sample> cur [[texture(0)]],\n"
     "                                   texture2d<float, access::sample> hist [[texture(1)]],\n"
     "                                   texture2d<float, access::sample> flw [[texture(2)]],\n"
     "                                   texture2d<float, access::write> dst [[texture(3)]],\n"
     "                                   constant float &strength [[buffer(0)]],\n"
     "                                   constant uint2 &size [[buffer(1)]],\n"
     "                                   constant uint2 &flowSize [[buffer(2)]],\n"
     "                                   uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float4 c = cur.read(gid);\n"
     "    float2 fuv = (float2(gid) + 0.5) / float2(size);\n"
     "    float2 fl = flw.sample(s, fuv).rg;\n"
     "    float2 disp = fl * (float2(size) / float2(flowSize));\n"
     "    float2 huv = (float2(gid) - disp + 0.5) / float2(size);\n"
     "    float4 h = hist.sample(s, huv);\n"
     "    float diff = max(max(abs(c.r - h.r), abs(c.g - h.g)), abs(c.b - h.b));\n"
     "    float rej = clamp(diff * 14.0, 0.0, 1.0); // 6333: schaerfere Ablehnung = weniger Geist\n"
     "    float alpha = mix(1.0 - 0.45 * strength, 1.0, rej); // 6333\n"
     "    dst.write(mix(h, c, alpha), gid);\n"
     "}\n"
     "\n"
     "// 6326: PQ <-> linear (1000 cd/m2 = 1.0). EOTF/OETF nach BT.2100.\n"
     "float px_pq_eotf(float e) {\n"
     "    float ep = pow(clamp(e, 0.0, 1.0), 1.0 / 78.84375);\n"
     "    float num = max(ep - 0.8359375, 0.0);\n"
     "    float den = 18.8515625 - 18.6875 * ep;\n"
     "    return 10.0 * pow(num / den, 1.0 / 0.1593017578125);\n"
     "}\n"
     "float px_pq_oetf(float l) {\n"
     "    float lm = pow(clamp(l * 0.1, 0.0, 1.0), 0.1593017578125);\n" // 6481 Einheiten-Fix: px_pq_eotf liefert 1000-nit-Einheiten (1000 nits = 1.0), px_pq_oetf erwartet dieselbe Einheit (l*0.1 = L/10000)
     "    return pow((0.8359375 + 18.8515625 * lm) / (1.0 + 18.6875 * lm), 78.84375);\n"
     "}\n"
      "// 6464: PQ-Domaenen-Hermite-Schulter (Quellpeak ps, Zielpeak pd) - tonemap=0 => Identitaet\n"
      "float px_hdr_shoulder6464(float pq, float ps, float pd) {\n"
      "    if (ps <= pd) return pq;\n"
      "    float m = pd / ps; float k = max(0.0, 1.5 * m - 0.5);\n"
      "    float x = clamp(pq / ps, 0.0, 1.0);\n"
      "    if (x <= k) return pq;\n"
      "    float t = (x - k) / max(1.0 - k, 1e-6);\n"
      "    float t2 = t * t; float t3 = t2 * t;\n"
      "    float y = (2.0 * t3 - 3.0 * t2 + 1.0) * k + (t3 - 2.0 * t2 + t) * (1.0 - k) + (-2.0 * t3 + 3.0 * t2) * m;\n"
      "    return ps * y;\n"
      "}\n"
     "\n"
"kernel void px_yuv_to_rgba_lin(texture2d<float, access::sample> texY [[texture(0)]],\n"
     "                           texture2d<float, access::sample> texC [[texture(1)]],\n"
     "                           texture2d<float, access::write> outTex [[texture(2)]],\n"
     "                           texture2d<float, access::read> texYr [[texture(3)]], // 6575: gleiche yTex als read-Binding fuer Luma-Nachbarn\n"
     "                           constant uint2 &size [[buffer(0)]],\n"
     "                           constant int &tenBit [[buffer(1)]],\n"
     "                           constant int &use2020 [[buffer(2)]],\n"
     "                           constant int &chromaMode [[buffer(3)]],\n"
          "                           constant float &gain [[buffer(4)]],\n"
     "                           constant float2 &jit [[buffer(5)]], // 6453 Ein-Jitter\n"
     "                           constant int &visualDetail [[buffer(6)]], // 6575: px.visualDetail (0/1)\n"
     "                           constant int &visualCool [[buffer(7)]], // 6575: px.visualHighlightCool (0/1)\n"
"                           uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5 - jit) / float2(size);\n"
     "    float y = texY.sample(s, uv).r;\n"
     "    if (visualDetail != 0) {\n"
     "        // 6575: opt-in Visual-Detail: adaptiver Luma-Unsharp vor PQ-EOTF (alpha 1.0, L 0.08, Rauschschwelle + Kantenschutz)\n"
     "        int2 pD = int2(gid); int2 mxD = int2(size) - 1; float ycD = y;\n"
     "        float ylD = texYr.read(uint2(clamp(pD + int2(-1, 0), int2(0), mxD))).r;\n"
     "        float yrD = texYr.read(uint2(clamp(pD + int2(1, 0), int2(0), mxD))).r;\n"
     "        float yuD = texYr.read(uint2(clamp(pD + int2(0, -1), int2(0), mxD))).r;\n"
     "        float ydD = texYr.read(uint2(clamp(pD + int2(0, 1), int2(0), mxD))).r;\n"
     "        float dDetD = ycD - 0.25 * (ylD + yrD + yuD + ydD);\n"
     "        float aDetD = abs(dDetD);\n"
     "        float softD = smoothstep(0.0025, 0.008, aDetD);\n"
     "        float guardD = 1.0 - 0.35 * smoothstep(0.06, 0.20, aDetD);\n"
     "        y = ycD + clamp(dDetD, -0.08, 0.08) * softD * guardD;\n"
     "    }\n"
     "    float2 c;\n"
     "    if (chromaMode == 2) {\n"
     "        // 6573: Left-sited Chroma (HEVC chroma_sample_loc_type=0): +0.25 Chroma-Texel = +0.5 Luma-Pixel horizontal, vertikal unveraendert (size.x = Luma-Breite).\n"
     "        float2 uvC = uv + float2(0.5 / float2(size).x, 0.0);\n"
     "        c = texC.sample(s, uvC).rg;\n"
     "    } else if (chromaMode != 0) {\n"
     "        // 6288: luma-gefuehrtes Chroma (joint bilateral). Verhindert\n"
     "        // Farbsaume an Kanten, ohne flaechige Farbverlaeufe zu kippen.\n"
     "        float2 cpx = 1.0 / float2(texC.get_width(), texC.get_height());\n"
     "        float2 acc = float2(0.0);\n"
     "        float wacc = 0.0;\n"
     "        for (int j = -1; j <= 1; j += 2) {\n"
     "            for (int i = -1; i <= 1; i += 2) {\n"
     "                float2 off = float2((float)i * 0.25 * cpx.x, (float)j * 0.25 * cpx.y);\n"
     "                float2 cc = texC.sample(s, uv + off).rg;\n"
     "                float yy = texY.sample(s, uv + off).r;\n"
     "                float d = yy - y;\n"
     "                float w = exp(-(d * d) / 0.0015);\n"
     "                acc += cc * w;\n"
     "                wacc += w;\n"
     "            }\n"
     "        }\n"
     "        c = acc / max(wacc, 1e-4);\n"
     "    } else {\n"
     "        c = texC.sample(s, uv).rg;\n"
     "    }\n"
     "    float yy, cb, cr;\n"
     "    if (tenBit != 0) {\n"
     "        yy = (y * 1023.0 - 64.0) / 876.0;\n"
     "        cb = (c.x * 1023.0 - 512.0) / 896.0;\n"
     "        cr = (c.y * 1023.0 - 512.0) / 896.0;\n"
     "    } else {\n"
     "        yy = (y * 255.0 - 16.0) / 219.0;\n"
     "        cb = (c.x * 255.0 - 128.0) / 224.0;\n"
     "        cr = (c.y * 255.0 - 128.0) / 224.0;\n"
     "    }\n"
     "    float3 rgb;\n"
     "    if (use2020 != 0) {\n"
     "        rgb.r = yy + 1.4746 * cr;\n"
     "        rgb.g = yy - 0.1646 * cb - 0.5714 * cr;\n"
     "        rgb.b = yy + 1.8814 * cb;\n"
     "    } else {\n"
     "        rgb.r = yy + 1.5748 * cr;\n"
     "        rgb.g = yy - 0.1873 * cb - 0.4681 * cr;\n"
     "        rgb.b = yy + 1.8556 * cb;\n"
     "    }\n"
     "    rgb = float3(px_pq_eotf(rgb.r), px_pq_eotf(rgb.g), px_pq_eotf(rgb.b));\n"
     "    rgb *= gain; // 6327: Exposure des Linear-Pfads (Live-Regler)\n"
     "    if (visualCool != 0) {\n"
     "        // 6575: opt-in Highlight-Cool-Look (nur obere Helligkeiten; kein globaler WB/Gain; lineare RGB-Skalen nach PQ-EOTF)\n"
     "        float LhD = dot(rgb, float3(0.2627, 0.6780, 0.0593)) * 1000.0; // Nits (1000-nit-Einheiten = 1.0)\n"
     "        float whD = smoothstep(100.0, 320.0, LhD);\n"
     "        rgb.r *= (1.0 - 0.03 * whD);\n"
     "        rgb.b *= (1.0 + 0.08 * whD);\n"
     "    }\n"
     "    outTex.write(float4(rgb, 1.0), gid); // 6326: linear (PQ-EOTF, 1000 cd/m2 = 1.0)\n"
     "}\n"
      "float3 px_look6489(float3 c, float contrast, float pivotNits) {\n"
      "    if (contrast <= 0.0001 || fabs(contrast - 1.0) < 0.001) return c;\n"
      "    float pivot = max(pivotNits, 1.0) / 1000.0;\n"
      "    float Y = dot(c, float3(0.2627, 0.6780, 0.0593));\n"
      "    if (Y <= 1e-6) return c;\n"
      "    float mapped = pivot * pow(Y / pivot, contrast);\n"
      "    if (mapped > 0.8) { float e = exp(-(mapped - 0.8) / 0.2); mapped = 0.8 + 0.2 * (1.0 - e); }\n"
      "    float s = mapped / Y;\n"
      "    float3 o = c * s;\n"
      "    float mx = max(o.r, max(o.g, o.b)); if (mx > 1.05) o *= 1.05 / mx;\n"
      "    return max(o, float3(0.0));\n"
      "}\n"
      "float px_lookmap6494_herm(float x, float xi, float xj, float yi, float yj, float mi, float mj) {\n"
      "    float hh = xj - xi; float t = (x - xi) / hh; float t2 = t * t; float t3 = t2 * t; float h00 = 2.0 * t3 - 3.0 * t2 + 1.0; float h10 = t3 - 2.0 * t2 + t; float h01 = -2.0 * t3 + 3.0 * t2; float h11 = t3 - t2; return h00 * yi + h10 * hh * mi + h01 * yj + h11 * hh * mj;\n"
      "}\n"
      "float px_lookmap6494(float l, float s) {\n"
      "    if (s <= 0.0001) return l;\n"
      "    if (l <= 0.0 || l >= 1.0) return l;\n"
      "    float f;\n"
      "    if (l < 0.0020) f = px_lookmap6494_herm(l, 0.0000, 0.0020, 0.00000, 0.00250, 1.134615, 1.478495);\n"
      "    else if (l < 0.0150) f = px_lookmap6494_herm(l, 0.0020, 0.0150, 0.00250, 0.03000, 1.478495, 2.040210);\n"
      "    else if (l < 0.0980) f = px_lookmap6494_herm(l, 0.0150, 0.0980, 0.03000, 0.19000, 2.040210, 1.662068);\n"
      "    else if (l < 0.1730) f = px_lookmap6494_herm(l, 0.0980, 0.1730, 0.19000, 0.30000, 1.662068, 1.577575);\n"
      "    else if (l < 0.1970) f = px_lookmap6494_herm(l, 0.1730, 0.1970, 0.30000, 0.34000, 1.577575, 1.232254);\n"
      "    else if (l < 1.0000) f = px_lookmap6494_herm(l, 0.1970, 1.0000, 0.34000, 1.00000, 1.232254, 0.001684);\n"
      "    else f = px_lookmap6494_herm(l, 0.1970, 1.0000, 0.34000, 1.00000, 1.232254, 0.001684);\n"
      "    return l + s * (f - l);\n"
      "}\n"
     "kernel void px_mv_stats6496(texture2d<float, access::sample> mv [[texture(0)]],\n"
     "                              device float4 *out [[buffer(0)]],\n"
     "                              constant uint2 &sz [[buffer(1)]],\n"
     "                              uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= sz.x || gid.y >= sz.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);\n"
     "    float2 v = mv.sample(s, (float2(gid) + 0.5) / float2(sz)).rg;\n"
     "    out[gid.y * sz.x + gid.x] = float4(v.x, v.y, length(v), 1.0);\n"
     "}\n"
      "float3 px_oklab_to_srgb6513(float L, float A, float B) {\n"
      "    float l_ = L + 0.3963377774 * A + 0.2158037573 * B;\n"
      "    float m_ = L - 0.1055613458 * A - 0.0638541728 * B;\n"
      "    float s_ = L - 0.0894841775 * A - 1.2914855480 * B;\n"
      "    float l = l_ * l_ * l_;\n"
      "    float m = m_ * m_ * m_;\n"
      "    float s = s_ * s_ * s_;\n"
      "    return float3(\n"
      "        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,\n"
      "        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,\n"
      "        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s);\n"
      "}\n"
      "// 6513: PhotorealReferenceTransform Prototyp - hue-selektive Chroma-Korrektur in OKLab (D65, BT.2020->sRGB->OKLab), Haut-/Neutral-Schutz, Gamut-Compression\n"
      "float3 px_lookref6513(float3 c2020, float strength) {\n"
      "    if (strength <= 0.0001) return c2020;\n"
      "    float3 c709 = float3(\n"
      "        1.6604910021 * c2020.r - 0.5876411387 * c2020.g - 0.0728498633 * c2020.b,\n"
      "        -0.1245504746 * c2020.r + 1.1328998971 * c2020.g - 0.0083494226 * c2020.b,\n"
      "        -0.0181507634 * c2020.r - 0.1005788981 * c2020.g + 1.1187296613 * c2020.b);\n"
      "    float l = 0.4122214708 * c709.r + 0.5363325363 * c709.g + 0.0514459929 * c709.b;\n"
      "    float m = 0.2119034982 * c709.r + 0.6806995451 * c709.g + 0.1073969566 * c709.b;\n"
      "    float s = 0.0883024619 * c709.r + 0.2817188376 * c709.g + 0.6299787005 * c709.b;\n"
      "    float l_ = sign(l) * pow(abs(l), 0.3333333333);\n"
      "    float m_ = sign(m) * pow(abs(m), 0.3333333333);\n"
      "    float s_ = sign(s) * pow(abs(s), 0.3333333333);\n"
      "    float L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;\n"
      "    float A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;\n"
      "    float B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;\n"
      "    float C = sqrt(A * A + B * B);\n"
      "    float h = atan2(B, A);\n"
      "    float D2R = 0.0174532925199433;\n"
      "    float d1 = h - 75.0 * D2R; d1 = atan2(sin(d1), cos(d1));\n"
      "    float d2 = h - 125.0 * D2R; d2 = atan2(sin(d2), cos(d2));\n"
      "    float d3 = h - 225.0 * D2R; d3 = atan2(sin(d3), cos(d3));\n"
      "    float ds = h - 50.0 * D2R; ds = atan2(sin(ds), cos(ds));\n"
      "    float r2 = D2R * D2R;\n"
      "    float g1 = exp(-(d1 * d1) / (2.0 * 32.0 * 32.0 * r2));\n"
      "    float g2 = exp(-(d2 * d2) / (2.0 * 25.0 * 25.0 * r2));\n"
      "    float g3 = exp(-(d3 * d3) / (2.0 * 35.0 * 35.0 * r2));\n"
      "    float gs = exp(-(ds * ds) / (2.0 * 18.0 * 18.0 * r2));\n"
      "    float S = 1.0 - 0.30 * g1 - 0.25 * g2 + 0.20 * g3;\n"
      "    float wC = smoothstep(0.01, 0.04, C);\n"
      "    float wSkin = 1.0 - gs;\n"
      "    float Seff = 1.0 + wC * wSkin * strength * (S - 1.0);\n"
      "    A *= Seff; B *= Seff;\n"
      "    float3 rgb = px_oklab_to_srgb6513(L, A, B);\n"
      "    float gmn = min(rgb.r, min(rgb.g, rgb.b)); float gmx = max(rgb.r, max(rgb.g, rgb.b));\n"
      "    if (gmn < 0.0 || gmx > 1.0) { float Yg = 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b; float q = 1.0; if (gmn < 0.0 && (Yg - gmn) > 1e-6) q = min(q, Yg / (Yg - gmn)); if (gmx > 1.0 && (gmx - Yg) > 1e-6) q = min(q, (1.0 - Yg) / (gmx - Yg)); q = clamp(q, 0.0, 1.0); rgb = float3(Yg) + q * (rgb - float3(Yg)); } // 6515 schnelle Gamut-Kompression (Desat zu Luma)\n"

      "    rgb = max(rgb, float3(0.0));\n"
      "    return float3(\n"
      "        0.6274038959 * rgb.r + 0.3292830384 * rgb.g + 0.0433130657 * rgb.b,\n"
      "        0.0690972894 * rgb.r + 0.9195403951 * rgb.g + 0.0113623156 * rgb.b,\n"
      "        0.0163914389 * rgb.r + 0.0880133079 * rgb.g + 0.8955952533 * rgb.b);\n"
      "}\n"
      "float px_looktone_herm6516(float x, float xi, float xj, float yi, float yj, float mi, float mj) {\n"
      "    float hh = xj - xi; float t = (x - xi) / hh; float t2 = t * t; float t3 = t2 * t;\n"
      "    return (2.0 * t3 - 3.0 * t2 + 1.0) * yi + (t3 - 2.0 * t2 + t) * hh * mi + (-2.0 * t3 + 3.0 * t2) * yj + (t3 - t2) * hh * mj;\n"
      "}\n"
      "// 6516: HDR Reference Tone v1 - monotone PCHIP-Hermite in linearen Nits (0.0..1.0 = 0..1000 nits), Anker lt. Referenzkurve\n"
      "float px_looktone6516(float l, float s) {\n"
      "    if (s <= 0.0001 || l <= 0.0) return l;\n"
      "    if (l >= 1.0) return l;\n"
      "    float f;\n"
      "    if (l < 0.0020) f = px_looktone_herm6516(l, 0.0000, 0.0020, 0.00000, 0.00140, 0.660000, 0.743363);\n"
      "    else if (l < 0.0050) f = px_looktone_herm6516(l, 0.0020, 0.0050, 0.00140, 0.00380, 0.743363, 0.817850);\n"
      "    else if (l < 0.0100) f = px_looktone_herm6516(l, 0.0050, 0.0100, 0.00380, 0.00800, 0.817850, 0.865649);\n"
      "    else if (l < 0.0200) f = px_looktone_herm6516(l, 0.0100, 0.0200, 0.00800, 0.01700, 0.865649, 0.921557);\n"
      "    else if (l < 0.0400) f = px_looktone_herm6516(l, 0.0200, 0.0400, 0.01700, 0.03600, 0.921557, 0.974359);\n"
      "    else if (l < 0.0600) f = px_looktone_herm6516(l, 0.0400, 0.0600, 0.03600, 0.05600, 0.974359, 1.145455);\n"
      "    else if (l < 0.1000) f = px_looktone_herm6516(l, 0.0600, 0.1000, 0.05600, 0.11200, 1.145455, 1.360305);\n"
      "    else if (l < 0.1500) f = px_looktone_herm6516(l, 0.1000, 0.1500, 0.11200, 0.17800, 1.360305, 1.186431);\n"
      "    else if (l < 0.2030) f = px_looktone_herm6516(l, 0.1500, 0.2030, 0.17800, 0.23500, 1.186431, 1.003444);\n"
      "    else if (l < 0.3000) f = px_looktone_herm6516(l, 0.2030, 0.3000, 0.23500, 0.32500, 1.003444, 0.938730);\n"
      "    else if (l < 0.4000) f = px_looktone_herm6516(l, 0.3000, 0.4000, 0.32500, 0.42000, 0.938730, 0.960951);\n"
      "    else if (l < 0.6000) f = px_looktone_herm6516(l, 0.4000, 0.6000, 0.42000, 0.61500, 0.960951, 0.975000);\n"
      "    else if (l < 0.8000) f = px_looktone_herm6516(l, 0.6000, 0.8000, 0.61500, 0.81000, 0.975000, 0.962338);\n"
      "    else if (l < 1.0000) f = px_looktone_herm6516(l, 0.8000, 1.0000, 0.81000, 1.00000, 0.962338, 0.937500);\n"
      "    else f = px_looktone_herm6516(l, 0.8000, 1.0000, 0.81000, 1.00000, 0.962338, 0.937500);\n"
      "    return l + s * (f - l);\n"
      "}\n"
      "kernel void px_pae_analyze6517(texture2d<float, access::read> src [[texture(0)]],\n"
      "                               device float4 *out [[buffer(0)]],\n"
      "                               constant uint2 &size [[buffer(1)]],\n"
      "                               uint2 gid [[thread_position_in_grid]]) {\n"
      "    if (gid.x >= 160u || gid.y >= 90u) return;\n"
      "    uint xm = size.x - 1u; uint ym = size.y - 1u;\n"
      "    uint x0 = min((gid.x * size.x) / 160u, xm);\n"
      "    uint x1 = ((gid.x + 1u) * size.x) / 160u; if (x1 <= x0) x1 = x0 + 1u; if (x1 > size.x) x1 = size.x;\n"
      "    uint y0 = min((gid.y * size.y) / 90u, ym);\n"
      "    uint y1 = ((gid.y + 1u) * size.y) / 90u; if (y1 <= y0) y1 = y0 + 1u; if (y1 > size.y) y1 = size.y;\n"
      "    float3 acc = float3(0.0); float ymin = 1e9; float ymax = -1e9;\n"
      "    for (int sy = 0; sy < 3; sy++) {\n"
      "        uint yy = y0 + (uint)(((float)sy + 0.5) * (float)(y1 - y0) / 3.0); if (yy >= y1) yy = y1 - 1u; yy = min(yy, ym);\n"
      "        for (int sx = 0; sx < 3; sx++) {\n"
      "            uint xx = x0 + (uint)(((float)sx + 0.5) * (float)(x1 - x0) / 3.0); if (xx >= x1) xx = x1 - 1u; xx = min(xx, xm);\n"
      "            float3 c = max(src.read(uint2(xx, yy)).rgb, float3(0.0));\n"
      "            float yl = dot(c, float3(0.2627, 0.6780, 0.0593));\n"
      "            acc += c; ymin = min(ymin, yl); ymax = max(ymax, yl);\n"
      "        }\n"
      "    }\n"
      "    float3 rgb = acc * (1.0 / 9.0);\n"
      "    float Y = dot(rgb, float3(0.2627, 0.6780, 0.0593));\n"
      "    float edge = (Y > 1e-5) ? (ymax - ymin) / max(Y, 1e-5) : 0.0;\n"
      "    out[gid.y * 160u + gid.x] = float4(rgb, edge);\n"
      "}\n"
      "kernel void px_texdiag6518(texture2d<float, access::read> finalT [[texture(0)]],\n"
      "                           texture2d<float, access::read> spatT [[texture(1)]],\n"
      "                           texture2d<float, access::read> tmpT [[texture(2)]],\n"
      "                           texture2d<float, access::sample> mvT [[texture(3)]],\n"
      "                           device float4 *out [[buffer(0)]],\n"
      "                           constant uint2 &size [[buffer(1)]],\n"
      "                           constant uint2 &tmpSize [[buffer(2)]],\n"
      "                           constant uint2 &mvSize [[buffer(3)]],\n"
      "                           constant int &mvValid [[buffer(4)]],\n"
      "                           uint2 gid [[thread_position_in_grid]]) {\n"
      "    if (gid.x >= 160u || gid.y >= 90u) return;\n"
      "    constexpr sampler ms(coord::normalized, filter::linear, address::clamp_to_edge);\n"
      "    float3 w3 = float3(0.2627, 0.6780, 0.0593);\n"
      "    uint xm = size.x - 1u; uint ym = size.y - 1u;\n"
      "    uint x0 = min((gid.x * size.x) / 160u, xm);\n"
      "    uint x1 = ((gid.x + 1u) * size.x) / 160u; if (x1 <= x0) x1 = x0 + 1u; if (x1 > size.x) x1 = size.x;\n"
      "    uint y0 = min((gid.y * size.y) / 90u, ym);\n"
      "    uint y1 = ((gid.y + 1u) * size.y) / 90u; if (y1 <= y0) y1 = y0 + 1u; if (y1 > size.y) y1 = size.y;\n"
      "    float accHFf = 0.0; float accHFs = 0.0; float accHFt = 0.0; float accHFd = 0.0; float accHFc = 0.0;\n"
      "    float accGf = 0.0; float accGs = 0.0; float accYf = 0.0; float gmin = 1e9;\n"
      "    int2 mx = int2(size) - 1; int2 tmxv = int2((int)max(tmpSize.x, 1u), (int)max(tmpSize.y, 1u)) - 1;\n"
      "    float2 tdim = float2(max(tmpSize.x, 1u), max(tmpSize.y, 1u));\n"
      "    for (int sy = 0; sy < 3; sy++) {\n"
      "        uint py = y0 + (uint)(((float)sy + 0.5) * (float)(y1 - y0) / 3.0); if (py >= y1) py = y1 - 1u; py = min(py, ym);\n"
      "        for (int sx = 0; sx < 3; sx++) {\n"
      "            uint px = x0 + (uint)(((float)sx + 0.5) * (float)(x1 - x0) / 3.0); if (px >= x1) px = x1 - 1u; px = min(px, xm);\n"
      "            int2 pp = int2(px, py);\n"
      "            int2 l = clamp(pp + int2(-1, 0), int2(0), mx); int2 rr = clamp(pp + int2(1, 0), int2(0), mx);\n"
      "            int2 u = clamp(pp + int2(0, -1), int2(0), mx); int2 dn = clamp(pp + int2(0, 1), int2(0), mx);\n"
      "            float3 cf = finalT.read(uint2(pp)).rgb; float3 cfL = finalT.read(uint2(l)).rgb; float3 cfR = finalT.read(uint2(rr)).rgb; float3 cfU = finalT.read(uint2(u)).rgb; float3 cfD = finalT.read(uint2(dn)).rgb;\n"
      "            float yf = dot(cf, w3); float yfl = dot(cfL, w3); float yfr = dot(cfR, w3); float yfu = dot(cfU, w3); float yfd = dot(cfD, w3);\n"
      "            float hpf = yf - 0.25 * (yfl + yfr + yfu + yfd);\n"
      "            float xf = 0.5 * (yfr - yfl); float yfg = 0.5 * (yfd - yfu); float gf = sqrt(xf * xf + yfg * yfg);\n"
      "            float3 sp = spatT.read(uint2(pp)).rgb; float3 spL = spatT.read(uint2(l)).rgb; float3 spR = spatT.read(uint2(rr)).rgb; float3 spU = spatT.read(uint2(u)).rgb; float3 spD = spatT.read(uint2(dn)).rgb;\n"
      "            float ys = dot(sp, w3); float ysl = dot(spL, w3); float ysr = dot(spR, w3); float ysu = dot(spU, w3); float ysd = dot(spD, w3);\n"
      "            float hps = ys - 0.25 * (ysl + ysr + ysu + ysd);\n"
      "            float xs = 0.5 * (ysr - ysl); float ysg = 0.5 * (ysd - ysu); float gs = sqrt(xs * xs + ysg * ysg);\n"
      "            float3 cfc = cf - float3(yf); float3 cfl = cfL - float3(yfl); float3 cfr = cfR - float3(yfr); float3 cfu = cfU - float3(yfu); float3 cfd = cfD - float3(yfd);\n"
      "            float3 hpcc = cfc - 0.25 * (cfl + cfr + cfu + cfd);\n"
      "            float hpc = sqrt(dot(hpcc, hpcc));\n"
      "            accHFf += hpf * hpf; accHFs += hps * hps; accHFd += (yf - ys) * (yf - ys); accHFc += hpc * hpc;\n"
      "            accGf += gf; accGs += gs; accYf += yf; gmin = min(gmin, gf);\n"
      "            if (tmpSize.x > 0u && tmpSize.y > 0u) {\n"
      "                float2 tuv = float2(((float)px + 0.5) / (float)size.x, ((float)py + 0.5) / (float)size.y);\n"
      "                int2 tp = clamp(int2(tuv * tdim), int2(0), tmxv);\n"
      "                int2 tl = clamp(tp + int2(-1, 0), int2(0), tmxv); int2 tr = clamp(tp + int2(1, 0), int2(0), tmxv);\n"
      "                int2 tu = clamp(tp + int2(0, -1), int2(0), tmxv); int2 td = clamp(tp + int2(0, 1), int2(0), tmxv);\n"
      "                float yt = dot(tmpT.read(uint2(tp)).rgb, w3); float ytl = dot(tmpT.read(uint2(tl)).rgb, w3); float ytr = dot(tmpT.read(uint2(tr)).rgb, w3); float ytu = dot(tmpT.read(uint2(tu)).rgb, w3); float ytd = dot(tmpT.read(uint2(td)).rgb, w3);\n"
      "                float hpt = yt - 0.25 * (ytl + ytr + ytu + ytd);\n"
      "                accHFt += hpt * hpt;\n"
      "            }\n"
      "        }\n"
      "    }\n"
      "    float inv9 = 1.0 / 9.0;\n"
      "    float4 o0 = float4(sqrt(accHFf * inv9), sqrt(accHFs * inv9), sqrt(accHFt * inv9), sqrt(accHFd * inv9));\n"
      "    float4 o1 = float4(accGf * inv9, accGs * inv9, sqrt(accHFc * inv9), gmin);\n"
      "    float mvlen = 0.0;\n"
      "    if (mvValid != 0 && mvSize.x > 0u && mvSize.y > 0u) {\n"
      "        float2 cuv = (float2(x0 + x1, y0 + y1) * 0.5) / float2(size);\n"
      "        mvlen = length(mvT.sample(ms, cuv).rg);\n"
      "    }\n"
      "    float4 o2 = float4(accYf * inv9, mvlen, 0.0, 1.0);\n"
      "    uint oi = (gid.y * 160u + gid.x) * 3u;\n"
      "    out[oi + 0u] = o0; out[oi + 1u] = o1; out[oi + 2u] = o2;\n"
      "}\n"
      "kernel void px_tex_denoise_spatial6518(texture2d<float, access::read> src [[texture(0)]],\n"
      "                                       texture2d<float, access::write> dst [[texture(1)]],\n"
      "                                       constant uint2 &size [[buffer(0)]],\n"
      "                                       constant float &sigS [[buffer(1)]],\n"
      "                                       constant float &sigR [[buffer(2)]],\n"
      "                                       constant float &strL [[buffer(3)]],\n"
      "                                       constant float &strC [[buffer(4)]],\n"
      "                                       constant int &rad [[buffer(5)]],\n"
      "                                       uint2 ip [[thread_position_in_grid]]) {\n"
      "    if (ip.x >= size.x || ip.y >= size.y) return;\n"
      "    float3 w3 = float3(0.2627, 0.6780, 0.0593);\n"
      "    int2 mx = int2(size) - 1; int2 pp = int2(ip);\n"
      "    float3 c0 = src.read(ip).rgb; float y0 = dot(c0, w3);\n"
      "    float inv2s2 = 1.0 / (2.0 * max(sigS, 0.25) * max(sigS, 0.25));\n"
      "    float inv2r2 = 1.0 / (2.0 * max(sigR, 1e-4) * max(sigR, 1e-4));\n"
      "    float3 acc = float3(0.0); float wsum = 0.0;\n"
      "    int r = clamp(rad, 1, 2);\n"
      "    for (int oy = -r; oy <= r; oy++) {\n"
      "        for (int ox = -r; ox <= r; ox++) {\n"
      "            int2 q = clamp(pp + int2(ox, oy), int2(0), mx);\n"
      "            float3 cq = src.read(uint2(q)).rgb;\n"
      "            float yq = dot(cq, w3); float d = yq - y0;\n"
      "            float w = exp(-(float)(ox * ox + oy * oy) * inv2s2) * exp(-(d * d) * inv2r2);\n"
      "            acc += cq * w; wsum += w;\n"
      "        }\n"
      "    }\n"
      "    float3 filt = (wsum > 1e-6) ? (acc / wsum) : c0;\n"
      "    float yf = dot(filt, w3);\n"
      "    float aL = clamp(strL, 0.0, 1.0);\n"
      "    float aC = clamp(max(strL, strC), 0.0, 1.0);\n"
      "    float3 curC = c0 - float3(y0); float3 filC = filt - float3(yf);\n"
      "    float3 outc = float3(y0 + (yf - y0) * aL) + curC + (filC - curC) * aC;\n"
      "    dst.write(float4(max(outc, float3(0.0)), 1.0), ip);\n"
      "}\n"
      "kernel void px_tex_denoise_temporal6518(texture2d<float, access::sample> cur [[texture(0)]],\n"
      "                                        texture2d<float, access::sample> hist [[texture(1)]],\n"
      "                                        texture2d<float, access::sample> mv [[texture(2)]],\n"
      "                                        texture2d<float, access::sample> mask [[texture(3)]],\n"
      "                                        texture2d<float, access::write> dst [[texture(4)]],\n"
      "                                        constant uint2 &tsize [[buffer(0)]],\n"
      "                                        constant uint2 &msize [[buffer(1)]],\n"
      "                                        constant float &maxAlpha [[buffer(2)]],\n"
      "                                        constant float &tau [[buffer(3)]],\n"
      "                                        constant float &eLow [[buffer(4)]],\n"
      "                                        constant float &eHigh [[buffer(5)]],\n"
      "                                        constant int &edgeProt [[buffer(6)]],\n"
      "                                        constant int &reactProt [[buffer(7)]],\n"
      "                                        constant int &resetF [[buffer(8)]],\n"
      "                                        uint2 ip [[thread_position_in_grid]]) {\n"
      "    if (ip.x >= tsize.x || ip.y >= tsize.y) return;\n"
      "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
      "    float3 w3 = float3(0.2627, 0.6780, 0.0593);\n"
      "    float2 uv = (float2(ip) + 0.5) / float2(tsize);\n"
      "    float3 c = max(cur.sample(s, uv).rgb, float3(0.0));\n"
      "    if (resetF != 0) { dst.write(float4(c, 1.0), ip); return; }\n"
      "    float2 m = mv.sample(s, uv).rg;\n"
      "    float2 huv = clamp(uv + m / float2(max(msize.x, 1u), max(msize.y, 1u)), float2(0.0), float2(1.0));\n"
      "    float3 h = max(hist.sample(s, huv).rgb, float3(0.0));\n"
      "    float yc = dot(c, w3); float yh = dot(h, w3);\n"
      "    float dy = fabs(yc - yh);\n"
      "    float3 cc = c - float3(yc); float3 hc = h - float3(yh);\n"
      "    float dc = length(cc - hc);\n"
      "    float res = max(dy, 0.6 * dc);\n"
      "    float cr = exp(-res / max(tau, 1e-5));\n"
      "    float ce = 1.0;\n"
      "    if (edgeProt != 0) {\n"
      "        float2 px = 1.0 / float2(tsize);\n"
      "        float gx = fabs(dot(cur.sample(s, uv + float2(px.x, 0.0)).rgb, w3) - dot(cur.sample(s, uv - float2(px.x, 0.0)).rgb, w3));\n"
      "        float gy = fabs(dot(cur.sample(s, uv + float2(0.0, px.y)).rgb, w3) - dot(cur.sample(s, uv - float2(0.0, px.y)).rgb, w3));\n"
      "        ce = 1.0 - smoothstep(eLow, max(eHigh, eLow + 1e-5), gx + gy);\n"
      "    }\n"
      "    float cm = 1.0 - smoothstep(48.0, 96.0, length(m));\n"
      "    float ck = 1.0;\n"
      "    if (reactProt != 0) { ck = 1.0 - clamp(mask.sample(s, uv).r, 0.0, 1.0); }\n"
      "    float alpha = clamp(maxAlpha, 0.0, 0.5) * cr * ce * cm * ck;\n"
      "    float3 outc = mix(c, h, alpha);\n"
      "    dst.write(float4(max(outc, float3(0.0)), 1.0), ip);\n"
      "}\n"
            "kernel void px_gate_map6520(texture2d<float, access::sample> base [[texture(0)]],\n"
      "                            texture2d<float, access::write> dst [[texture(1)]],\n"
      "                            constant uint2 &bsize [[buffer(0)]],\n"
      "                            uint2 gid [[thread_position_in_grid]]) {\n"
      "    if (gid.x >= 320u || gid.y >= 180u) return;\n"
      "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
      "    float3 wg = float3(0.2627, 0.6780, 0.0593);\n"
      "    float2 bs = float2((float)bsize.x, (float)bsize.y);\n"
      "    float2 gsz = float2(320.0, 180.0);\n"
      "    float2 cell = bs / gsz;\n"
      "    float2 uv = (float2(gid) + 0.5) / gsz;\n"
      "    float2 px = 1.0 / bs;\n"
      "    float2 offs[5] = { float2(0.0, 0.0), float2(cell.x, 0.0), float2(-cell.x, 0.0), float2(0.0, cell.y), float2(0.0, -cell.y) };\n"
      "    float ys[5]; float3 cs[5];\n"
      "    for (int k = 0; k < 5; k++) {\n"
      "        float2 p0 = clamp(uv + offs[k] / bs, float2(0.0), float2(1.0));\n"
      "        float3 c0 = base.sample(s, p0).rgb;\n"
      "        float3 acc = c0 * 0.4; float3 accC = (c0 - float3(dot(c0, wg))) * 0.4;\n"
      "        float3 cl = base.sample(s, clamp(p0 + float2(-px.x, 0.0), float2(0.0), float2(1.0))).rgb;\n"
      "        float3 cr = base.sample(s, clamp(p0 + float2(px.x, 0.0), float2(0.0), float2(1.0))).rgb;\n"
      "        float3 cu = base.sample(s, clamp(p0 + float2(0.0, -px.y), float2(0.0), float2(1.0))).rgb;\n"
      "        float3 cd = base.sample(s, clamp(p0 + float2(0.0, px.y), float2(0.0), float2(1.0))).rgb;\n"
      "        acc += (cl + cr + cu + cd) * 0.15;\n"
      "        accC += ((cl - float3(dot(cl, wg))) + (cr - float3(dot(cr, wg))) + (cu - float3(dot(cu, wg))) + (cd - float3(dot(cd, wg)))) * 0.15;\n"
      "        ys[k] = dot(acc, wg); cs[k] = accC;\n"
      "    }\n"
      "    float gx = 0.5 * (ys[1] - ys[2]) / max(cell.x, 1.0);\n"
      "    float gy = 0.5 * (ys[3] - ys[4]) / max(cell.y, 1.0);\n"
      "    float gStruct = sqrt(gx * gx + gy * gy);\n"
      "    float3 cx = 0.5 * (cs[1] - cs[2]) / max(cell.x, 1.0);\n"
      "    float3 cy = 0.5 * (cs[3] - cs[4]) / max(cell.y, 1.0);\n"
      "    float gChroma = sqrt(dot(cx, cx) + dot(cy, cy));\n"
      "    dst.write(float4(gStruct, gChroma, 0.0, 1.0), gid);\n"
      "}\n"
      "kernel void px_gate_stats6520(texture2d<float, access::sample> gateMap [[texture(0)]],\n"
      "                              texture2d<float, access::sample> base [[texture(1)]],\n"
      "                              device float *out [[buffer(0)]],\n"
      "                              device float4 *outNbr [[buffer(1)]],\n"
      "                              constant uint2 &bsize [[buffer(2)]],\n"
      "                              constant float &nStrL [[buffer(3)]],\n"
      "                              constant float &nStrC [[buffer(4)]],\n"
      "                              constant float &nSigS [[buffer(5)]],\n"
      "                              constant float &nSigR [[buffer(6)]],\n"
      "                              constant float &nBeta [[buffer(7)]],\n"
      "                              constant float &nNbrSigR [[buffer(8)]],\n"
      "                              constant int &nNbrOn [[buffer(9)]],\n"
      "                              uint2 gid [[thread_position_in_grid]]) {\n"
      "    if (gid.x >= 160u || gid.y >= 90u) return;\n"
      "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
      "    float2 uv = (float2(gid) + 0.5) / float2(160.0, 90.0);\n"
      "    float4 g = gateMap.sample(s, uv);\n"
      "    out[gid.y * 160u + gid.x] = g.r;\n"
      "    if (nNbrOn == 0) return;\n"
      "    float3 wgS = float3(0.2627, 0.6780, 0.0593);\n"
      "    float2 px = 1.0 / float2((float)bsize.x, (float)bsize.y);\n"
      "    float3 c0 = base.sample(s, uv).rgb; float y0 = dot(c0, wgS);\n"
      "    float inv2s2 = 1.0 / (2.0 * max(nSigS, 0.25) * max(nSigS, 0.25));\n"
      "    float inv2r2 = 1.0 / (2.0 * max(nSigR, 1e-4) * max(nSigR, 1e-4));\n"
      "    float3 acc = float3(0.0); float wsum = 0.0;\n"
      "    for (int oy = -1; oy <= 1; oy++) {\n"
      "        for (int ox = -1; ox <= 1; ox++) {\n"
      "            float3 cq = base.sample(s, clamp(uv + float2((float)ox, (float)oy) * px, float2(0.0), float2(1.0))).rgb;\n"
      "            float yq = dot(cq, wgS); float dd = yq - y0;\n"
      "            float wgt = exp(-(float)(ox * ox + oy * oy) * inv2s2) * exp(-(dd * dd) * inv2r2);\n"
      "            acc += cq * wgt; wsum += wgt;\n"
      "        }\n"
      "    }\n"
      "    float3 filt = (wsum > 1e-6) ? (acc / wsum) : c0;\n"
      "    float yf = dot(filt, wgS);\n"
      "    float aL = clamp(nStrL, 0.0, 1.0); float aC = clamp(max(nStrL, nStrC), 0.0, 1.0);\n"
      "    float3 curC = c0 - float3(y0); float3 filC = filt - float3(yf);\n"
      "    float3 eFilt = max(float3(y0 + (yf - y0) * aL) + curC + (filC - curC) * aC, float3(0.0));\n"
      "    float3 deltaC = eFilt - c0;\n"
      "    float2 nboff[4] = { float2(0.0, -1.0), float2(-1.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0) };\n"
      "    float wsumN = 0.0; float corrSum = 0.0;\n"
      "    float invSrN = 1.0 / max(nNbrSigR, 1e-4);\n"
      "    for (int i = 0; i < 4; i++) {\n"
      "        float3 nb = base.sample(s, clamp(uv + nboff[i] * px, float2(0.0), float2(1.0))).rgb;\n"
      "        float yn = dot(nb, wgS);\n"
      "        float wn = clamp(exp(-fabs(yn - y0) * invSrN), 0.0, 1.0);\n"
      "        wsumN += wn;\n"
      "        corrSum += length((nBeta * wn) * deltaC) * 1000.0;\n"
      "    }\n"
      "    outNbr[gid.y * 160u + gid.x] = float4(wsumN * 0.25, corrSum * 0.25, length(deltaC) * 1000.0, 1.0);\n"
      "}\n"
"kernel void px_store_p010_lin(texture2d<float, access::read> src [[texture(0)]],\n"
     "                          texture2d<float, access::write> dstY [[texture(1)]],\n"
     "                          texture2d<float, access::write> dstC [[texture(2)]],\n"
     "                          constant uint2 &size [[buffer(0)]],\n"
     "                          constant float &shadowLift [[buffer(1)]], // 6331\n"
     "                          constant float &paperWhite [[buffer(2)]], // 6333\n"
     "                          constant float &saturation [[buffer(3)]], // 6344\n"
     "                          constant float &tonemap [[buffer(4)]], // 6346\n"
     "                          constant float &autoFactor [[buffer(5)]], // 6354\n"
     "                          constant float &wbR [[buffer(6)]], // 6462\n"
     "                          constant float &wbB [[buffer(7)]], // 6462\n"
     "                          constant float &lookContrast [[buffer(8)]], // 6489\n"
     "                          constant float &lookPivot [[buffer(9)]], // 6489\n"
     "                          constant float &lookClarity [[buffer(10)]], // 6492\n"
     "                          constant float &lookToe [[buffer(11)]], // 6492\n"
     "                          constant float &lookMapStrength [[buffer(12)]], // 6494\n"
     "                          constant float &lookLocalContrast [[buffer(13)]], // 6504\n"
     "                          constant float &lookRefStrength [[buffer(14)]], // 6513\n"
     "                          constant float &lookRefTone [[buffer(15)]], // 6516\n"
     "                          constant float &paeOn [[buffer(16)]], // 6517\n"
     "                          constant float4 &paeRow0 [[buffer(17)]], // 6517\n"
     "                          constant float4 &paeRow1 [[buffer(18)]], // 6517\n"
     "                          constant float4 &paeRow2 [[buffer(19)]], // 6517\n"
                          "                          constant float &noiseTone [[buffer(20)]], // IQ-014\n"
                          "                          constant float &noiseToneCodes [[buffer(21)]], // IQ-014\n"
     "                          uint2 ip [[thread_position_in_grid]]) {\n"
     "    if (ip.x >= size.x || ip.y >= size.y) return;\n"
     "    int cx6449 = clamp((int)ip.x, 12, (int)size.x - 13); float xw6449 = 1.0; if (ip.x < 12u) xw6449 = (float)ip.x / 12.0; else if (ip.x > size.x - 13u) xw6449 = (float)(size.x - 1u - ip.x) / 12.0; float3 rgb = mix(src.read(uint2(cx6449, ip.y)).rgb, src.read(ip).rgb, xw6449); // 6449 X-Blend-Rampe // 6444 Y eigene Texel // 6443 Y-Blend-Rampe // 6442 Y-Spiegelung // 6436 Rand-Replikation\n"
      "    rgb *= autoFactor; // 6464 (Legacy autoFactor, 1.0)\n"
      "    { float3 _ys = rgb; float3 _wb = rgb * float3(wbR, 1.0, wbB); rgb = _wb * (dot(_ys, float3(0.2627, 0.6780, 0.0593)) / max(dot(_wb, float3(0.2627, 0.6780, 0.0593)), 1e-6)); } // 6463 lum-neutraler Weissabgleich\n"
      "    { float _yc = dot(rgb, float3(0.2627, 0.6780, 0.0593)); rgb = float3(_yc) + saturation * (rgb - float3(_yc)); } // 6464 Saettigung linear (BT.2020)\n"
      "    if (paeOn > 0.0001) { float3 _po = rgb; float3 _pa = float3(dot(paeRow0.xyz, _po), dot(paeRow1.xyz, _po), dot(paeRow2.xyz, _po)); float _pyi = dot(_po, float3(0.2627, 0.6780, 0.0593)); float _pya = dot(_pa, float3(0.2627, 0.6780, 0.0593)); if (_pya > 1e-7) _pa *= (_pyi / _pya); float _pmin = min(_pa.r, min(_pa.g, _pa.b)); if (_pmin < 0.0) { _pa = float3(_pyi) + (_pa - float3(_pyi)) * (_pyi / max(_pyi - _pmin, 1e-7)); } rgb = max(_pa, float3(0.0)); } // 6517 PAE Farbanpassung (Bradford, lumianzerhaltend, Gamut-Schutz)\n"
      "    { float Ymm = dot(rgb, float3(0.2627, 0.6780, 0.0593)); if (Ymm > 1e-6 && lookMapStrength > 0.0001) { float mo = px_lookmap6494(Ymm, lookMapStrength); rgb *= (mo / Ymm); } } // 6494 HDR-Mapping-Kurve (PCHIP-Anker 0/2/15/98/173/197/1000 nits, Strength-Blend)\n"
      "    if (lookRefStrength > 0.0001) { rgb = px_lookref6513(rgb, lookRefStrength); } // 6513 PhotorealReferenceTransform (OKLab hue-selektiv)\n"
      "    if (lookRefTone > 0.0001) { float Yrt = dot(rgb, float3(0.2627, 0.6780, 0.0593)); if (Yrt > 1e-6) { float mrt = px_looktone6516(Yrt, lookRefTone); rgb *= (mrt / Yrt); } } // 6516 HDR Reference Tone v1 (PCHIP, 1000-nit-Peak erhalten)\n"
       "    { float Ynt = dot(rgb, float3(0.2627, 0.6780, 0.0593)); if (noiseTone > 0.5 && Ynt > 1e-6) { float bAcc=0.0; float bW=0.0; int2 offsNT[8]={int2(-6,0),int2(6,0),int2(0,-6),int2(0,6),int2(-6,-6),int2(6,-6),int2(-6,6),int2(6,6)}; for(int k=0;k<8;k++){ int2 q=clamp(int2(ip)+offsNT[k],int2(0),int2(size)-1); float Yn=dot(src.read(uint2(q)).rgb,float3(0.2627,0.6780,0.0593)); float dn=Yn-Ynt; float wn=exp(-(dn*dn)/0.0036); bAcc+=Yn*wn; bW+=wn; } float bs=bAcc/max(bW,1e-4); float detNT=Ynt-bs; float cbNT=px_looktone6516(bs,1.0); float dltNT=0.002; float bloNT=max(bs-dltNT,0.0); float bhiNT=min(bs+dltNT,1.0); float fpNT=(px_looktone6516(bhiNT,1.0)-px_looktone6516(bloNT,1.0))/max(bhiNT-bloNT,1e-6); float capNT=clamp(fpNT,1.0,1.30); float eNT=px_pq_oetf(bs); float dstNT=noiseToneCodes/876.0; float Tnt=0.5*(px_pq_eotf(min(eNT+dstNT,1.0))-px_pq_eotf(max(eNT-dstNT,0.0))); float visNT=smoothstep(Tnt,3.0*Tnt,abs(detNT)); float gNT=mix(1.0,capNT,visNT); float YoNT=cbNT+detNT*gNT; rgb*=YoNT/max(Ynt,1e-6); } } // IQ-014 noise-aware RefTone (base/detail, PQ-threshold)\n"
      "    if (lookLocalContrast > 0.0001) { float Ylc = dot(rgb, float3(0.2627, 0.6780, 0.0593)); if (Ylc > 1e-6) { int2 pp = int2(ip); float acc = 0.0; float wsum = 0.0; float sg = 0.06; int2 offs[8] = { int2(32, 0), int2(-32, 0), int2(0, 32), int2(0, -32), int2(22, 22), int2(-22, 22), int2(22, -22), int2(-22, -22) }; for (int k = 0; k < 8; k++) { int2 q = clamp(pp + offs[k], int2(0), int2(size) - 1); float Yn = dot(src.read(uint2(q)).rgb, float3(0.2627, 0.6780, 0.0593)); float dd = Yn - Ylc; float wn = exp(-(dd * dd) / (sg * sg)); acc += wn * Yn; wsum += wn; } float Yloc = (wsum > 1e-4) ? (acc / wsum) : Ylc; float env = smoothstep(0.0015, 0.008, Ylc) * (1.0 - smoothstep(0.65, 0.90, Ylc)); float delta = clamp(lookLocalContrast * (Ylc - Yloc) * env, -0.35 * Ylc, 0.35 * Ylc); float Ynew = max(0.0, Ylc + delta); rgb *= (Ynew / Ylc); } } // 6504 lokaler Materialkontrast (8 Nachbarn r32, bilateral sg0.06, Schwarz-/Highlight-Schutz)\n"
      "    if (lookClarity > 0.0001) { float Yc = dot(rgb, float3(0.2627, 0.6780, 0.0593)); if (Yc > 1e-6) { int2 pp = int2(ip); int rr = 6; float Ys = 0.0; for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { if (dx == 0 && dy == 0) continue; int2 q = clamp(pp + int2(dx * rr, dy * rr), int2(0), int2(size) - 1); float3 cn = src.read(uint2(q)).rgb; Ys += dot(cn, float3(0.2627, 0.6780, 0.0593)); } float Yavg = Ys / 8.0; float Ynew = max(0.0, Yc + lookClarity * (Yc - Yavg)); rgb *= (Ynew / Yc); } } // 6492 lokale Klarheit (8 Nachbarn, Radius 6 px)\n"
      "    rgb = px_look6489(rgb, lookContrast, lookPivot); // 6489 Realismus-Kontrast (Luminanz, Pivot nits, sanfte Schulter ab 800 nits)\n"
      "    if (lookToe > 0.0001) { float Yt = dot(rgb, float3(0.2627, 0.6780, 0.0593)); float wt = 1.0 - smoothstep(0.0005, 0.008, Yt); rgb *= (1.0 - lookToe * wt); } // 6492 sanfter Shadow-Toe 0.5-8 nits\n"
      "    { float _ps = px_pq_oetf(1.0); float _pd = px_pq_oetf(1.0 / (1.0 + tonemap * 2.0)); rgb = float3(px_hdr_shoulder6464(px_pq_oetf(rgb.r), _ps, _pd), px_hdr_shoulder6464(px_pq_oetf(rgb.g), _ps, _pd), px_hdr_shoulder6464(px_pq_oetf(rgb.b), _ps, _pd)); } // 6464 absolute-nits PQ-Schulter\n"
     "    float lum0 = dot(rgb, float3(0.2627, 0.6780, 0.0593)); // 6332: Lift in PQ-Domaene\n"
     "    rgb += float3(shadowLift * (1.0 - smoothstep(0.0, 0.30, lum0))); // 6332: nur Tiefen\n"
     "    float pwBell = smoothstep(0.15, 0.45, lum0) * (1.0 - smoothstep(0.65, 0.90, lum0)); // 6333\n"
     "    rgb *= (1.0 - 0.25 * paperWhite * pwBell); // 6333: nur Mitten\n"
     "    float y = 0.2627 * rgb.r + 0.6780 * rgb.g + 0.0593 * rgb.b;\n"
     // 6319: kein Dither-Rauschen mehr im 10-Bit-Store.
     "    float y10 = clamp(64.0 + 876.0 * y, 64.0, 940.0);\n"
     "    dstY.write(float4(y10 / 1023.0, 0.0, 0.0, 1.0), ip);\n"
     "    if ((ip.x & 1u) == 0u && (ip.y & 1u) == 0u) {\n"
     "        int2 mx = int2(size) - 1;\n"
     "        int2 p = int2(clamp((int)ip.x, 12, mx.x - 12), (int)ip.y); // 6444 Y eigene Texel (Chroma) // 6443 Chroma hart (subsampelt) // 6442 Y-Spiegelung (Chroma) // 6436 Rand-Replikation (Chroma)\n"
     "        float3 a = src.read(uint2(p)).rgb;\n"
     "        float3 c = src.read(uint2(clamp(p + int2(1, 0), int2(0), mx))).rgb;\n"
     "        float3 d = src.read(uint2(clamp(p + int2(0, 1), int2(0), mx))).rgb;\n"
     "        float3 e = src.read(uint2(clamp(p + int2(1, 1), int2(0), mx))).rgb;\n"
     "        float3 avg = (a + c + d + e) * 0.25;\n"
      "    avg *= autoFactor; // 6464\n"
      "        { float3 _ys = avg; float3 _wb = avg * float3(wbR, 1.0, wbB); avg = _wb * (dot(_ys, float3(0.2627, 0.6780, 0.0593)) / max(dot(_wb, float3(0.2627, 0.6780, 0.0593)), 1e-6)); } // 6463 lum-neutral\n"
      "        { float _yc = dot(avg, float3(0.2627, 0.6780, 0.0593)); avg = float3(_yc) + saturation * (avg - float3(_yc)); } // 6464 Saettigung linear\n"
      "        if (paeOn > 0.0001) { float3 _po = avg; float3 _pa = float3(dot(paeRow0.xyz, _po), dot(paeRow1.xyz, _po), dot(paeRow2.xyz, _po)); float _pyi = dot(_po, float3(0.2627, 0.6780, 0.0593)); float _pya = dot(_pa, float3(0.2627, 0.6780, 0.0593)); if (_pya > 1e-7) _pa *= (_pyi / _pya); float _pmin = min(_pa.r, min(_pa.g, _pa.b)); if (_pmin < 0.0) { _pa = float3(_pyi) + (_pa - float3(_pyi)) * (_pyi / max(_pyi - _pmin, 1e-7)); } avg = max(_pa, float3(0.0)); } // 6517 PAE Farbanpassung (Chroma)\n"
      "        { float Ymm = dot(avg, float3(0.2627, 0.6780, 0.0593)); if (Ymm > 1e-6 && lookMapStrength > 0.0001) { float mo = px_lookmap6494(Ymm, lookMapStrength); avg *= (mo / Ymm); } } // 6494 HDR-Mapping-Kurve\n"
      "        if (lookRefStrength > 0.0001) { avg = px_lookref6513(avg, lookRefStrength); } // 6513 PhotorealReferenceTransform\n"
      "        if (lookRefTone > 0.0001) { float Yrt = dot(avg, float3(0.2627, 0.6780, 0.0593)); if (Yrt > 1e-6) { float mrt = px_looktone6516(Yrt, lookRefTone); avg *= (mrt / Yrt); } } // 6516 HDR Reference Tone\n"
       "        { float Ynt = dot(avg, float3(0.2627, 0.6780, 0.0593)); if (noiseTone > 0.5 && Ynt > 1e-6) { float bAcc=0.0; float bW=0.0; int2 offsNT[8]={int2(-6,0),int2(6,0),int2(0,-6),int2(0,6),int2(-6,-6),int2(6,-6),int2(-6,6),int2(6,6)}; for(int k=0;k<8;k++){ int2 q=clamp(int2(ip)+offsNT[k],int2(0),int2(size)-1); float Yn=dot(src.read(uint2(q)).rgb,float3(0.2627,0.6780,0.0593)); float dn=Yn-Ynt; float wn=exp(-(dn*dn)/0.0036); bAcc+=Yn*wn; bW+=wn; } float bs=bAcc/max(bW,1e-4); float detNT=Ynt-bs; float cbNT=px_looktone6516(bs,1.0); float dltNT=0.002; float bloNT=max(bs-dltNT,0.0); float bhiNT=min(bs+dltNT,1.0); float fpNT=(px_looktone6516(bhiNT,1.0)-px_looktone6516(bloNT,1.0))/max(bhiNT-bloNT,1e-6); float capNT=clamp(fpNT,1.0,1.30); float eNT=px_pq_oetf(bs); float dstNT=noiseToneCodes/876.0; float Tnt=0.5*(px_pq_eotf(min(eNT+dstNT,1.0))-px_pq_eotf(max(eNT-dstNT,0.0))); float visNT=smoothstep(Tnt,3.0*Tnt,abs(detNT)); float gNT=mix(1.0,capNT,visNT); float YoNT=cbNT+detNT*gNT; avg*=YoNT/max(Ynt,1e-6); } } // IQ-014 noise-aware RefTone (chroma)\n"
      "        if (lookLocalContrast > 0.0001) { float Ylc = dot(avg, float3(0.2627, 0.6780, 0.0593)); if (Ylc > 1e-6) { int2 pp = int2(ip); float acc = 0.0; float wsum = 0.0; float sg = 0.06; int2 offs[8] = { int2(32, 0), int2(-32, 0), int2(0, 32), int2(0, -32), int2(22, 22), int2(-22, 22), int2(22, -22), int2(-22, -22) }; for (int k = 0; k < 8; k++) { int2 q = clamp(pp + offs[k], int2(0), int2(size) - 1); float3 cn = src.read(uint2(q)).rgb; float Yn = dot(cn, float3(0.2627, 0.6780, 0.0593)); float dd = Yn - Ylc; float wn = exp(-(dd * dd) / (sg * sg)); acc += wn * Yn; wsum += wn; } float Yloc = (wsum > 1e-4) ? (acc / wsum) : Ylc; float env = smoothstep(0.0015, 0.008, Ylc) * (1.0 - smoothstep(0.65, 0.90, Ylc)); float delta = clamp(lookLocalContrast * (Ylc - Yloc) * env, -0.35 * Ylc, 0.35 * Ylc); float Ynew = max(0.0, Ylc + delta); avg *= (Ynew / Ylc); } } // 6504 lokaler Materialkontrast (Chroma)\n"
      "        if (lookClarity > 0.0001) { float Yc = dot(avg, float3(0.2627, 0.6780, 0.0593)); if (Yc > 1e-6) { int2 pp = int2(ip); int rr = 6; float Ys = 0.0; for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { if (dx == 0 && dy == 0) continue; int2 q = clamp(pp + int2(dx * rr, dy * rr), int2(0), int2(size) - 1); float3 cn = src.read(uint2(q)).rgb; Ys += dot(cn, float3(0.2627, 0.6780, 0.0593)); } float Yavg = Ys / 8.0; float Ynew = max(0.0, Yc + lookClarity * (Yc - Yavg)); avg *= (Ynew / Yc); } } // 6492 lokale Klarheit (Chroma)\n"
      "        avg = px_look6489(avg, lookContrast, lookPivot); // 6489 Realismus-Kontrast\n"
      "        if (lookToe > 0.0001) { float Yt = dot(avg, float3(0.2627, 0.6780, 0.0593)); float wt = 1.0 - smoothstep(0.0005, 0.008, Yt); avg *= (1.0 - lookToe * wt); } // 6492 Shadow-Toe\n"
      "        { float _ps = px_pq_oetf(1.0); float _pd = px_pq_oetf(1.0 / (1.0 + tonemap * 2.0)); avg = float3(px_hdr_shoulder6464(px_pq_oetf(avg.r), _ps, _pd), px_hdr_shoulder6464(px_pq_oetf(avg.g), _ps, _pd), px_hdr_shoulder6464(px_pq_oetf(avg.b), _ps, _pd)); } // 6464 Schulter\n"
     "        float lumA = dot(avg, float3(0.2627, 0.6780, 0.0593)); // 6332\n"
     "        avg += float3(shadowLift * (1.0 - smoothstep(0.0, 0.30, lumA))); // 6332\n"
     "        float pwBellA = smoothstep(0.15, 0.45, lumA) * (1.0 - smoothstep(0.65, 0.90, lumA)); // 6333\n"
     "        avg *= (1.0 - 0.25 * paperWhite * pwBellA); // 6333\n"
     "        float yy = 0.2627 * avg.r + 0.6780 * avg.g + 0.0593 * avg.b;\n"
     "        float cb = (avg.b - yy) / 1.8814;\n"
     "        float cr = (avg.r - yy) / 1.4746;\n"
     "        float c10b = clamp(512.0 + 896.0 * cb, 64.0, 960.0);\n"
     "        float c10r = clamp(512.0 + 896.0 * cr, 64.0, 960.0);\n"
     "        dstC.write(float4(c10b / 1023.0, c10r / 1023.0, 0.0, 1.0), uint2(ip.x / 2u, ip.y / 2u));\n"
     "    }\n"
     "}\n"
      "kernel void px_store_p010_neutral(texture2d<float, access::read> src [[texture(0)]],\n"
      "                          texture2d<float, access::write> dstY [[texture(1)]],\n"
      "                          texture2d<float, access::write> dstC [[texture(2)]],\n"
      "                          constant uint2 &size [[buffer(0)]],\n"
      "                          constant float &shadowLift [[buffer(1)]],\n"
      "                          constant float &paperWhite [[buffer(2)]],\n"
      "                          constant float &saturation [[buffer(3)]],\n"
      "                          constant float &tonemap [[buffer(4)]],\n"
      "                          constant float &autoFactor [[buffer(5)]],\n"
      "                          constant float &wbR [[buffer(6)]],\n"
      "                          constant float &wbB [[buffer(7)]],\n"
      "                          constant float &lookContrast [[buffer(8)]],\n"
      "                          constant float &lookPivot [[buffer(9)]],\n"
      "                          constant float &lookClarity [[buffer(10)]],\n"
      "                          constant float &lookToe [[buffer(11)]],\n"
      "                          constant float &lookMapStrength [[buffer(12)]],\n"
      "                          constant float &lookLocalContrast [[buffer(13)]],\n"
      "                          constant float &lookRefStrength [[buffer(14)]],\n"
      "                          constant float &lookRefTone [[buffer(15)]],\n"
      "                          constant float &paeOn [[buffer(16)]],\n"
      "                          constant float4 &paeRow0 [[buffer(17)]],\n"
      "                          constant float4 &paeRow1 [[buffer(18)]],\n"
      "                          constant float4 &paeRow2 [[buffer(19)]],\n"
      "                          uint2 ip [[thread_position_in_grid]]) {\n"
      "    // 6523 Neutraler Fast-Path (nur bei wb 1/1, sat 1, Looks aus, tonemap 0, PAE aus, shadowLift/paperWhite 0)\n"
      "    // Bit-identisch: gleiche Reihenfolge/Rundung fuer WB(1/1), Saettigung(1.0), PQ-OETF (Schulter bei tonemap=0 Identitaet).\n"
      "    if (ip.x >= size.x || ip.y >= size.y) return;\n"
      "    float3 rgb;\n"
      "    if (ip.x >= 12u && ip.x <= size.x - 13u) { rgb = src.read(ip).rgb; }\n"
      "    else { int cx6449 = clamp((int)ip.x, 12, (int)size.x - 13); float xw6449 = 1.0; if (ip.x < 12u) xw6449 = (float)ip.x / 12.0; else if (ip.x > size.x - 13u) xw6449 = (float)(size.x - 1u - ip.x) / 12.0; rgb = mix(src.read(uint2(cx6449, ip.y)).rgb, src.read(ip).rgb, xw6449); }\n"
      "    rgb *= autoFactor;\n"
      "    { float _yw = dot(rgb, float3(0.2627, 0.6780, 0.0593)); if (_yw <= 1e-6) { rgb = rgb * (_yw / 1e-6); } }\n"
      "    { float _yc = dot(rgb, float3(0.2627, 0.6780, 0.0593)); rgb = float3(_yc) + 1.0 * (rgb - float3(_yc)); }\n"
      "    rgb = float3(px_pq_oetf(rgb.r), px_pq_oetf(rgb.g), px_pq_oetf(rgb.b));\n"
      "    float y = 0.2627 * rgb.r + 0.6780 * rgb.g + 0.0593 * rgb.b;\n"
      "    float y10 = clamp(64.0 + 876.0 * y, 64.0, 940.0);\n"
      "    dstY.write(float4(y10 / 1023.0, 0.0, 0.0, 1.0), ip);\n"
      "    if ((ip.x & 1u) == 0u && (ip.y & 1u) == 0u) {\n"
      "        int2 mx = int2(size) - 1;\n"
      "        int2 p = int2(clamp((int)ip.x, 12, mx.x - 12), (int)ip.y);\n"
      "        float3 a = src.read(uint2(p)).rgb;\n"
      "        float3 c = src.read(uint2(clamp(p + int2(1, 0), int2(0), mx))).rgb;\n"
      "        float3 d = src.read(uint2(clamp(p + int2(0, 1), int2(0), mx))).rgb;\n"
      "        float3 e = src.read(uint2(clamp(p + int2(1, 1), int2(0), mx))).rgb;\n"
      "        float3 avg = (a + c + d + e) * 0.25;\n"
      "        avg *= autoFactor;\n"
      "        { float _yw = dot(avg, float3(0.2627, 0.6780, 0.0593)); if (_yw <= 1e-6) { avg = avg * (_yw / 1e-6); } }\n"
      "        { float _yc = dot(avg, float3(0.2627, 0.6780, 0.0593)); avg = float3(_yc) + 1.0 * (avg - float3(_yc)); }\n"
      "        avg = float3(px_pq_oetf(avg.r), px_pq_oetf(avg.g), px_pq_oetf(avg.b));\n"
      "        float yy = 0.2627 * avg.r + 0.6780 * avg.g + 0.0593 * avg.b;\n"
      "        float cb = (avg.b - yy) / 1.8814;\n"
      "        float cr = (avg.r - yy) / 1.4746;\n"
      "        float c10b = clamp(512.0 + 896.0 * cb, 64.0, 960.0);\n"
      "        float c10r = clamp(512.0 + 896.0 * cr, 64.0, 960.0);\n"
      "        dstC.write(float4(c10b / 1023.0, c10r / 1023.0, 0.0, 1.0), uint2(ip.x / 2u, ip.y / 2u));\n"
      "    }\n"
      "}\n"
      "\n"
      "// A28: Neutraler P010-Store, aufgeteilt in Luma-Kernel (2732x1537) und Chroma-Kernel (1366x769); mathematisch identisch zu px_store_p010_neutral.\n"
      "kernel void px_store_p010_neutral_luma(texture2d<float, access::read> src [[texture(0)]],\n"
      "                          texture2d<float, access::write> dstY [[texture(1)]],\n"
      "                          texture2d<float, access::write> dstC [[texture(2)]],\n"
      "                          constant uint2 &size [[buffer(0)]],\n"
      "                          constant float &shadowLift [[buffer(1)]],\n"
      "                          constant float &paperWhite [[buffer(2)]],\n"
      "                          constant float &saturation [[buffer(3)]],\n"
      "                          constant float &tonemap [[buffer(4)]],\n"
      "                          constant float &autoFactor [[buffer(5)]],\n"
      "                          constant float &wbR [[buffer(6)]],\n"
      "                          constant float &wbB [[buffer(7)]],\n"
      "                          constant float &lookContrast [[buffer(8)]],\n"
      "                          constant float &lookPivot [[buffer(9)]],\n"
      "                          constant float &lookClarity [[buffer(10)]],\n"
      "                          constant float &lookToe [[buffer(11)]],\n"
      "                          constant float &lookMapStrength [[buffer(12)]],\n"
      "                          constant float &lookLocalContrast [[buffer(13)]],\n"
      "                          constant float &lookRefStrength [[buffer(14)]],\n"
      "                          constant float &lookRefTone [[buffer(15)]],\n"
      "                          constant float &paeOn [[buffer(16)]],\n"
      "                          constant float4 &paeRow0 [[buffer(17)]],\n"
      "                          constant float4 &paeRow1 [[buffer(18)]],\n"
      "                          constant float4 &paeRow2 [[buffer(19)]],\n"
      "                          uint2 ip [[thread_position_in_grid]]) {\n"
      "    // 6523 Neutraler Fast-Path (nur bei wb 1/1, sat 1, Looks aus, tonemap 0, PAE aus, shadowLift/paperWhite 0)\n"
      "    // Bit-identisch: gleiche Reihenfolge/Rundung fuer WB(1/1), Saettigung(1.0), PQ-OETF (Schulter bei tonemap=0 Identitaet).\n"
      "    if (ip.x >= size.x || ip.y >= size.y) return;\n"
      "    float3 rgb;\n"
      "    if (ip.x >= 12u && ip.x <= size.x - 13u) { rgb = src.read(ip).rgb; }\n"
      "    else { int cx6449 = clamp((int)ip.x, 12, (int)size.x - 13); float xw6449 = 1.0; if (ip.x < 12u) xw6449 = (float)ip.x / 12.0; else if (ip.x > size.x - 13u) xw6449 = (float)(size.x - 1u - ip.x) / 12.0; rgb = mix(src.read(uint2(cx6449, ip.y)).rgb, src.read(ip).rgb, xw6449); }\n"
      "    rgb *= autoFactor;\n"
      "    { float _yw = dot(rgb, float3(0.2627, 0.6780, 0.0593)); if (_yw <= 1e-6) { rgb = rgb * (_yw / 1e-6); } }\n"
      "    { float _yc = dot(rgb, float3(0.2627, 0.6780, 0.0593)); rgb = float3(_yc) + 1.0 * (rgb - float3(_yc)); }\n"
      "    rgb = float3(px_pq_oetf(rgb.r), px_pq_oetf(rgb.g), px_pq_oetf(rgb.b));\n"
      "    float y = 0.2627 * rgb.r + 0.6780 * rgb.g + 0.0593 * rgb.b;\n"
      "    float y10 = clamp(64.0 + 876.0 * y, 64.0, 940.0);\n"
      "    dstY.write(float4(y10 / 1023.0, 0.0, 0.0, 1.0), ip);\n"
      "}\n"
      "\n"
      "kernel void px_store_p010_neutral_chroma(texture2d<float, access::read> src [[texture(0)]],\n"
      "                          texture2d<float, access::write> dstY [[texture(1)]],\n"
      "                          texture2d<float, access::write> dstC [[texture(2)]],\n"
      "                          constant uint2 &size [[buffer(0)]],\n"
      "                          constant float &shadowLift [[buffer(1)]],\n"
      "                          constant float &paperWhite [[buffer(2)]],\n"
      "                          constant float &saturation [[buffer(3)]],\n"
      "                          constant float &tonemap [[buffer(4)]],\n"
      "                          constant float &autoFactor [[buffer(5)]],\n"
      "                          constant float &wbR [[buffer(6)]],\n"
      "                          constant float &wbB [[buffer(7)]],\n"
      "                          constant float &lookContrast [[buffer(8)]],\n"
      "                          constant float &lookPivot [[buffer(9)]],\n"
      "                          constant float &lookClarity [[buffer(10)]],\n"
      "                          constant float &lookToe [[buffer(11)]],\n"
      "                          constant float &lookMapStrength [[buffer(12)]],\n"
      "                          constant float &lookLocalContrast [[buffer(13)]],\n"
      "                          constant float &lookRefStrength [[buffer(14)]],\n"
      "                          constant float &lookRefTone [[buffer(15)]],\n"
      "                          constant float &paeOn [[buffer(16)]],\n"
      "                          constant float4 &paeRow0 [[buffer(17)]],\n"
      "                          constant float4 &paeRow1 [[buffer(18)]],\n"
      "                          constant float4 &paeRow2 [[buffer(19)]],\n"
      "                          uint2 ip [[thread_position_in_grid]]) {\n"
      "    // A28: Chroma-Teil isoliert (warp-uniforme Arbeit); gid=(cx,cy) -> Quellkoordinate ip=(2cx,2cy), Rechnung identisch zu px_store_p010_neutral.\n"
      "    uint2 cip = ip * 2u;\n"
      "    if (cip.x >= size.x || cip.y >= size.y) return;\n"
      "        int2 mx = int2(size) - 1;\n"
      "        int2 p = int2(clamp((int)cip.x, 12, mx.x - 12), (int)cip.y);\n"
      "        float3 a = src.read(uint2(p)).rgb;\n"
      "        float3 c = src.read(uint2(clamp(p + int2(1, 0), int2(0), mx))).rgb;\n"
      "        float3 d = src.read(uint2(clamp(p + int2(0, 1), int2(0), mx))).rgb;\n"
      "        float3 e = src.read(uint2(clamp(p + int2(1, 1), int2(0), mx))).rgb;\n"
      "        float3 avg = (a + c + d + e) * 0.25;\n"
      "        avg *= autoFactor;\n"
      "        { float _yw = dot(avg, float3(0.2627, 0.6780, 0.0593)); if (_yw <= 1e-6) { avg = avg * (_yw / 1e-6); } }\n"
      "        { float _yc = dot(avg, float3(0.2627, 0.6780, 0.0593)); avg = float3(_yc) + 1.0 * (avg - float3(_yc)); }\n"
      "        avg = float3(px_pq_oetf(avg.r), px_pq_oetf(avg.g), px_pq_oetf(avg.b));\n"
      "        float yy = 0.2627 * avg.r + 0.6780 * avg.g + 0.0593 * avg.b;\n"
      "        float cb = (avg.b - yy) / 1.8814;\n"
      "        float cr = (avg.r - yy) / 1.4746;\n"
      "        float c10b = clamp(512.0 + 896.0 * cb, 64.0, 960.0);\n"
      "        float c10r = clamp(512.0 + 896.0 * cr, 64.0, 960.0);\n"
      "        dstC.write(float4(c10b / 1023.0, c10r / 1023.0, 0.0, 1.0), uint2(cip.x / 2u, cip.y / 2u));\n"
      "}\n"
      "\n"
     "// 6329: Global-Motion-warpte History-Akkumulation (Opt-in px.flowAA).\n"
     "kernel void px_temporal_accum_gm(texture2d<float, access::sample> cur [[texture(0)]],\n"
     "                                   texture2d<float, access::sample> hist [[texture(1)]],\n"
     "                                   texture2d<float, access::write> dst [[texture(2)]],\n"
     "                                   constant float &strength [[buffer(0)]],\n"
     "                                   constant uint2 &size [[buffer(1)]],\n"
     "                                   constant int2 &shift [[buffer(2)]],\n"
     "                                   uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    float4 c = cur.read(gid);\n"
     "    constexpr sampler sp6336(coord::normalized, filter::linear, address::clamp_to_edge); // 6336\n"
     "    float2 huv = (float2(gid) - float2(shift) + 0.5) / float2(size);\n"
     "    float4 h = hist.sample(sp6336, huv);\n"
     "    float3 mn3 = c.rgb; float3 mx3 = c.rgb;\n"
     "    for (int dy2 = -1; dy2 <= 1; dy2++) {\n"
     "        for (int dx2 = -1; dx2 <= 1; dx2++) {\n"
     "            float3 vv = cur.read((uint2)clamp(int2(gid) + int2(dx2, dy2), int2(0), int2(int(size.x) - 1, int(size.y) - 1))).rgb;\n"
     "            mn3 = min(mn3, vv); mx3 = max(mx3, vv);\n"
     "        }\n"
     "    }\n"
     "    float3 rng3 = mx3 - mn3;\n"
     "    h = float4(clamp(h.rgb, mn3 - rng3 * 0.25 - 0.005, mx3 + rng3 * 0.25 + 0.005), h.a); // 6336\n"
     "    float diff = max(max(abs(c.r - h.r), abs(c.g - h.g)), abs(c.b - h.b));\n"
     "    float lumC = dot(c.rgb, float3(0.2126, 0.7152, 0.0722)); // 6339\n"
     "    float rej = clamp(diff * 14.0, 0.0, 1.0);\n"
     "    float nightMask = 1.0 - smoothstep(0.003, 0.020, lumC); // 6339\n"
     "    rej = max(rej, clamp(diff * 60.0, 0.0, 1.0) * nightMask); // 6339\n"
     "    float alpha = mix(1.0 - 0.45 * strength, 1.0, rej); // 6333\n"
     "    dst.write(mix(h, c, alpha), gid);\n"
     "}\n"
     "\n"
     "// 6335: Kachel-Warp (bilinear zwischen Kachel-Zentren), Ablehnung wie 6333.\n"
     "kernel void px_temporal_accum_tile(texture2d<float, access::sample> cur [[texture(0)]],\n"
     "                                   texture2d<float, access::sample> hist [[texture(1)]],\n"
     "                                   texture2d<float, access::write> dst [[texture(2)]],\n"
     "                                   constant float &strength [[buffer(0)]],\n"
     "                                   constant uint2 &size [[buffer(1)]],\n"
     "                                   constant float2 *tiles [[buffer(2)]], // 8x5, Ausgabepixel\n"
     "                                   uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    float4 c = cur.read(gid);\n"
     "    float2 guv = (float2(gid) + 0.5) / float2(size);\n"
     "    float2 tp = float2(guv.x * 8.0 - 0.5, guv.y * 5.0 - 0.5);\n"
     "    int2 t0 = int2(clamp(floor(tp), float2(0.0), float2(6.0, 3.0)));\n"
     "    float2 fr = clamp(tp - float2(t0), 0.0, 1.0);\n"
     "    float2 s00 = tiles[t0.y * 8 + t0.x];\n"
     "    float2 s10 = tiles[t0.y * 8 + min(t0.x + 1, 7)];\n"
     "    float2 s01 = tiles[min(t0.y + 1, 4) * 8 + t0.x];\n"
     "    float2 s11 = tiles[min(t0.y + 1, 4) * 8 + min(t0.x + 1, 7)];\n"
     "    float2 sh = mix(mix(s00, s10, fr.x), mix(s01, s11, fr.x), fr.y);\n"
     "    constexpr sampler sp6336(coord::normalized, filter::linear, address::clamp_to_edge); // 6336\n"
     "    float2 huv = (float2(gid) - sh + 0.5) / float2(size);\n"
     "    float4 h = hist.sample(sp6336, huv);\n"
     "    float3 mn3 = c.rgb; float3 mx3 = c.rgb;\n"
     "    for (int dy2 = -1; dy2 <= 1; dy2++) {\n"
     "        for (int dx2 = -1; dx2 <= 1; dx2++) {\n"
     "            float3 vv = cur.read((uint2)clamp(int2(gid) + int2(dx2, dy2), int2(0), int2(int(size.x) - 1, int(size.y) - 1))).rgb;\n"
     "            mn3 = min(mn3, vv); mx3 = max(mx3, vv);\n"
     "        }\n"
     "    }\n"
     "    float3 rng3 = mx3 - mn3;\n"
     "    h = float4(clamp(h.rgb, mn3 - rng3 * 0.25 - 0.005, mx3 + rng3 * 0.25 + 0.005), h.a); // 6336\n"
     "    float diff = max(max(abs(c.r - h.r), abs(c.g - h.g)), abs(c.b - h.b));\n"
     "    float lumC = dot(c.rgb, float3(0.2126, 0.7152, 0.0722)); // 6339\n"
     "    float rej = clamp(diff * 14.0, 0.0, 1.0);\n"
     "    float nightMask = 1.0 - smoothstep(0.003, 0.020, lumC); // 6339\n"
     "    rej = max(rej, clamp(diff * 60.0, 0.0, 1.0) * nightMask); // 6339\n"
     "    float alpha = mix(1.0 - 0.45 * strength, 1.0, rej);\n"
     "    dst.write(mix(h, c, alpha), gid);\n"
     "}\n"
     "\n"
     "// 6338: Zwischenbild bei t=0.5 aus Kachel-Vektoren (prev +0.5 / cur -0.5).\n"
     "kernel void px_interp_tile(texture2d<float, access::sample> prv [[texture(0)]],\n"
     "                           texture2d<float, access::sample> cur [[texture(1)]],\n"
     "                           texture2d<float, access::write> dst [[texture(2)]],\n"
     "                           constant uint2 &size [[buffer(0)]],\n"
     "                           constant float2 *tiles [[buffer(1)]], // 8x5, Ausgabepixel, prev->cur\n"
     "                           uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 guv = (float2(gid) + 0.5) / float2(size);\n"
     "    float2 tp = float2(guv.x * 8.0 - 0.5, guv.y * 5.0 - 0.5);\n"
     "    int2 t0 = int2(clamp(floor(tp), float2(0.0), float2(6.0, 3.0)));\n"
     "    float2 fr = clamp(tp - float2(t0), 0.0, 1.0);\n"
     "    float2 s00 = tiles[t0.y * 8 + t0.x];\n"
     "    float2 s10 = tiles[t0.y * 8 + min(t0.x + 1, 7)];\n"
     "    float2 s01 = tiles[min(t0.y + 1, 4) * 8 + t0.x];\n"
     "    float2 s11 = tiles[min(t0.y + 1, 4) * 8 + min(t0.x + 1, 7)];\n"
     "    float2 sh = mix(mix(s00, s10, fr.x), mix(s01, s11, fr.x), fr.y);\n"
     "    float2 f2 = float2(gid);\n"
     "    float3 a = prv.sample(s, (f2 - 0.5 * sh + 0.5) / float2(size)).rgb;\n"
     "    float3 b = cur.sample(s, (f2 + 0.5 * sh + 0.5) / float2(size)).rgb;\n"
     "    float diff = max(max(abs(a.r - b.r), abs(a.g - b.g)), abs(a.b - b.b));\n"
     "    float3 col = mix(a, b, 0.5);\n"
     "    col = diff > 0.30 ? b : col; // 6338: Fast-Motion-Fallback (Bridgeplay-Muster)\n"
     "    dst.write(float4(col, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6345: Dark-Channel (Viertelaufloesung) fuer Dehaze.\n"
     "kernel void px_dark_channel(texture2d<float, access::sample> src [[texture(0)]],\n"
     "                             texture2d<float, access::write> dst [[texture(1)]],\n"
     "                             constant uint2 &dsize [[buffer(0)]],\n"
     "                             uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= dsize.x || gid.y >= dsize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(dsize);\n"
     "    float m = 1e30;\n"
     "    for (int dy = -1; dy <= 1; dy++) {\n"
     "        for (int dx = -1; dx <= 1; dx++) {\n"
     "            float3 v = src.sample(s, uv + float2((float)dx, (float)dy) / float2(dsize)).rgb;\n"
     "            m = min(m, min(v.r, min(v.g, v.b)));\n"
     "        }\n"
     "    }\n"
     "    dst.write(float4(m, 0.0, 0.0, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6345: Atmosphaeren-Stichprobe (64x36 Gitter -> Shared-Buffer fuer CPU-Perzentil).\n"
     "kernel void px_atm_est(texture2d<float, access::read> src [[texture(0)]],\n"
     "                        device float4 *out [[buffer(0)]],\n"
     "                        constant uint2 &ssize [[buffer(1)]],\n"
     "                        uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= 64 || gid.y >= 36) return;\n"
     "    uint2 p = uint2((gid.x + 0.5) * (float2(ssize) / float2(64.0, 36.0)));\n"
     "    p = min(p, ssize - 1);\n"
     "    out[gid.y * 64 + gid.x] = float4(src.read(p).rgb, 1.0);\n"
     "}\n"
     "\n"
     "// 6345: Dehaze-Rekonstruktion J=(I-A)/t+A, t aus Dunkelkanal, Himmel-Schutz.\n"
     "kernel void px_dehaze(texture2d<float, access::sample> cur [[texture(0)]],\n"
     "                      texture2d<float, access::sample> dark [[texture(1)]],\n"
     "                      texture2d<float, access::write> dst [[texture(2)]],\n"
     "                      texture2d<float, access::sample> prevSm [[texture(3)]],\n"
     "                      texture2d<float, access::write> outSm [[texture(4)]],\n"
     "                      constant uint2 &size [[buffer(0)]],\n"
     "                      constant float &strength [[buffer(1)]],\n"
     "                      constant float4 &atm [[buffer(2)]],\n"
     "                      uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(size);\n"
     "    float3 I = cur.sample(s, uv).rgb;\n"
     "    float Draw = dark.sample(s, uv).r;\n"
     "    float Dprev = prevSm.sample(s, uv).r;\n"
     "    float D = mix(Dprev, Draw, 0.5); // 6349: zeitlich geglaettet\n"
     "    if ((gid.x & 3u) == 0 && (gid.y & 3u) == 0) { uint2 dg = gid.xy >> 2u; if (dg.x < outSm.get_width() && dg.y < outSm.get_height()) outSm.write(float4(D, 0.0, 0.0, 1.0), dg); } // 6349\n"
     "    float3 w3 = float3(0.2126, 0.7152, 0.0722);\n"
     "    float Al = max(dot(atm.rgb, w3), 0.01);\n"
     "    float t = clamp(1.0 - 0.95 * (D / Al), 0.25, 1.0);\n"
     "    float3 J = (I - atm.rgb) / t + atm.rgb;\n"
     "    float lumI = dot(I, w3);\n"
     "    float skyProt = 1.0 - 0.7 * smoothstep(Al * 0.85, Al * 1.15, lumI);\n"
     "    float3 col = mix(I, J, strength * skyProt);\n"
     "    dst.write(float4(col, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6353: Lokaler Kontrast (mesoskalig, halo-begrenzt) fuer Textur-Koerper.\n"
     "kernel void px_localcontrast(texture2d<float, access::read> src [[texture(0)]],\n"
     "                             texture2d<float, access::write> dst [[texture(1)]],\n"
     "                             constant uint2 &size [[buffer(0)]],\n"
     "                             constant float &strength [[buffer(1)]],\n"
     "                             uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    int2 p = int2(gid); int2 mxp = int2(size) - 1;\n"
     "    float3 w3 = float3(0.2126, 0.7152, 0.0722);\n"
     "    float3 c = src.read(gid).rgb;\n"
     "    float lc = dot(c, w3);\n"
     "    float acc = lc; float wsum = 1.0;\n"
     "    const int offs[4] = {6, 18, -6, -18}; // 6366: groesserer Radius\n"
     "    for (int i = 0; i < 4; i++) {\n"
     "        acc += dot(src.read((uint2)clamp(p + int2(offs[i], 0), int2(0), mxp)).rgb, w3); wsum += 1.0;\n"
     "        acc += dot(src.read((uint2)clamp(p + int2(0, offs[i]), int2(0), mxp)).rgb, w3); wsum += 1.0;\n"
     "    }\n"
     "    float blur = acc / wsum;\n"
     "    float det = lc - blur;\n"
     "    float adet = abs(det);\n"
     "    float gate = smoothstep(0.002, 0.020, adet) * (1.0 - smoothstep(0.20, 0.55, adet)); // 6366\n"
     "    float d = clamp(det * strength * gate, -0.15, 0.15); // 6366\n"
     "    dst.write(float4(clamp(c + float3(d), 0.0, 8.0), 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6356: RGB-Direkt-Store (linear -> Reinhard -> PQ -> Drawable, kein 4:2:0).\n"
     "kernel void px_direct_rgb10(texture2d<float, access::sample> src [[texture(0)]],\n"
     "                            texture2d<float, access::write> dst [[texture(1)]],\n"
     "                            constant uint2 &dsize [[buffer(0)]],\n"
     "                            constant uint2 &vsize [[buffer(1)]],\n"
     "                            constant float4 &rect [[buffer(2)]],\n"
     "                            constant float &shadowLift [[buffer(3)]],\n"
     "                            constant float &paperWhite [[buffer(4)]],\n"
     "                            constant float &saturation [[buffer(5)]],\n"
     "                            constant float &tonemap [[buffer(6)]],\n"
     "                            constant float &autoFactor [[buffer(7)]],\n"
     "                            uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= dsize.x || gid.y >= dsize.y) return;\n"
     "    float2 vp = (float2(gid) - rect.xy) / max(rect.zw, float2(1.0));\n"
     "    if (vp.x < 0.0 || vp.y < 0.0 || vp.x > 1.0 || vp.y > 1.0) { dst.write(float4(0.0, 0.0, 0.0, 1.0), gid); return; }\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float3 rgb = src.sample(s, vp).rgb;\n"
     "    float tmMx = max(rgb.r, max(rgb.g, rgb.b)) * 1000.0;\n"
     "    float tmF = 1.0 / (1.0 + tonemap * 1.1 * sqrt(max(tmMx * 0.01, 0.0)));\n"
     "    rgb *= tmF * autoFactor;\n"
     "    rgb = float3(px_pq_oetf(rgb.r), px_pq_oetf(rgb.g), px_pq_oetf(rgb.b));\n"
     "    float lum0 = dot(rgb, float3(0.2627, 0.6780, 0.0593));\n"
     "    rgb += float3(shadowLift * (1.0 - smoothstep(0.0, 0.30, lum0)));\n"
     "    float pwBell = smoothstep(0.15, 0.45, lum0) * (1.0 - smoothstep(0.65, 0.90, lum0));\n"
     "    rgb *= (1.0 - 0.25 * paperWhite * pwBell);\n"
     "    float lumS = dot(rgb, float3(0.2126, 0.7152, 0.0722));\n"
     "    rgb = mix(float3(lumS), rgb, saturation);\n"
     "    rgb = mix(rgb, float3(lumS), tonemap * 0.45 * smoothstep(0.38, 0.78, lumS));\n"
     "    dst.write(float4(clamp(rgb, 0.0, 1.0), 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6357: Kachel->MV-Textur (RG, Ausgabepixel-Displacement) fuer Temporal-Scaler.\n"
     "kernel void px_mv_tile(texture2d<float, access::write> dst [[texture(0)]],\n"
     "                       constant uint2 &size [[buffer(0)]],\n"
     "                       constant float2 *tiles [[buffer(1)]], // 8x5, Ausgabepixel (Vorframe)\n"
     "                       uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    float2 guv = (float2(gid) + 0.5) / float2(size);\n"
     "    float2 tp = float2(guv.x * 8.0 - 0.5, guv.y * 5.0 - 0.5);\n"
     "    int2 t0 = int2(clamp(floor(tp), float2(0.0), float2(6.0, 3.0)));\n"
     "    float2 fr = clamp(tp - float2(t0), 0.0, 1.0);\n"
     "    float2 s00 = tiles[t0.y * 8 + t0.x];\n"
     "    float2 s10 = tiles[t0.y * 8 + min(t0.x + 1, 7)];\n"
     "    float2 s01 = tiles[min(t0.y + 1, 4) * 8 + t0.x];\n"
     "    float2 s11 = tiles[min(t0.y + 1, 4) * 8 + min(t0.x + 1, 7)];\n"
     "    float2 sh = mix(mix(s00, s10, fr.x), mix(s01, s11, fr.x), fr.y);\n"
     "    dst.write(float4(sh.x, sh.y, 0.0, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6396: Vision-Flow -> MV-Textur (Skalierung/Vorzeichen als Uniform).\n"
     "kernel void px_vision_convert(texture2d<float, access::sample> flow [[texture(0)]],\n"
     "                              texture2d<float, access::write> dst [[texture(1)]],\n"
     "                              constant uint2 &isize [[buffer(0)]],\n"
     "                              constant float &mvscale [[buffer(1)]],\n"
     "                              uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= isize.x || gid.y >= isize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(isize);\n"
     "    float2 f = flow.sample(s, uv).rg;\n"
     "    dst.write(float4(f.x * mvscale, f.y * mvscale, 0.0, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6358: Dichte MV-Schaetzung (Blocksuche am Luma, grob->fein).\n"
     "kernel void px_mv_est(texture2d<float, access::sample> prev [[texture(0)]],\n"
     "                      texture2d<float, access::sample> cur [[texture(1)]],\n"
     "                      texture2d<float, access::write> dst [[texture(2)]],\n"
     "                      texture2d<float, access::sample> prevGrid [[texture(3)]],\n"
     "                      constant uint2 &isize [[buffer(0)]],\n"
     "                      constant uint2 &gsize [[buffer(1)]],\n"
     "                      constant float &usePrev [[buffer(2)]],\n"
     "                      constant float &deadzone [[buffer(3)]],\n"
     "                      constant float &errMax [[buffer(4)]],\n"
     "                      uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= gsize.x || gid.y >= gsize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 tilePx = float2(isize) / float2(gsize);\n"
     "    float2 center = (float2(gid) + 0.5) * tilePx;\n"
     "    float3 w3 = float3(0.2126, 0.7152, 0.0722);\n"
     "    float2 iszF = float2(isize);\n"
     "    float lc[9];\n"
     "    for (int ty = 0; ty < 3; ty++) {\n"
     "        for (int tx = 0; tx < 3; tx++) {\n"
     "            float2 off = float2(float(tx - 1) * 8.0, float(ty - 1) * 8.0);\n"
     "            lc[ty * 3 + tx] = dot(cur.sample(s, (center + off) / iszF).rgb, w3);\n"
     "        }\n"
     "    }\n"
     "    float2 pred = usePrev > 0.5 ? prevGrid.sample(s, (float2(gid) + 0.5) / float2(gsize)).rg : float2(0.0);\n"
     "    float2 best = pred;\n"
     "    float bestErr = 0.0;\n"
     "    { float e0 = 0.0;\n"
     "      for (int ty = 0; ty < 3; ty++) {\n"
     "          for (int tx = 0; tx < 3; tx++) {\n"
     "              float2 off = float2(float(tx - 1) * 8.0, float(ty - 1) * 8.0);\n"
     "              float lp = dot(prev.sample(s, (center + off - pred) / iszF).rgb, w3);\n"
     "              e0 += abs(lc[ty * 3 + tx] - lp);\n"
     "          }\n"
     "      }\n"
     "      bestErr = e0;\n"
     "    } // 6395 Center-zuerst\n"
     "    for (int dy = -16; dy <= 16; dy += 4) { // 6389: +-16\n"
     "        for (int dx = -16; dx <= 16; dx += 4) { // 6389\n"
     "            float2 disp = pred + float2(float(dx), float(dy));\n"
     "            float err = 0.0;\n"
     "            for (int ty = 0; ty < 3; ty++) {\n"
     "                for (int tx = 0; tx < 3; tx++) {\n"
     "                    float2 off = float2(float(tx - 1) * 8.0, float(ty - 1) * 8.0);\n"
     "                    float lp = dot(prev.sample(s, (center + off - disp) / iszF).rgb, w3);\n"
     "                    err += abs(lc[ty * 3 + tx] - lp);\n"
     "                }\n"
     "            }\n"
     "            if (err < bestErr) { bestErr = err; best = disp; }\n"
     "        }\n"
     "    }\n"
     "    {\n"
     "        float2 c0 = best;\n"
     "        for (int dy = -3; dy <= 3; dy++) {\n"
     "            for (int dx = -3; dx <= 3; dx++) {\n"
     "                float2 disp = c0 + float2(float(dx), float(dy));\n"
     "                float err = 0.0;\n"
     "                for (int ty = 0; ty < 3; ty++) {\n"
     "                    for (int tx = 0; tx < 3; tx++) {\n"
     "                        float2 off = float2(float(tx - 1) * 8.0, float(ty - 1) * 8.0);\n"
     "                        float lp = dot(prev.sample(s, (center + off - disp) / iszF).rgb, w3);\n"
     "                        err += abs(lc[ty * 3 + tx] - lp);\n"
     "                    }\n"
     "                }\n"
     "                if (err < bestErr) { bestErr = err; best = disp; }\n"
     "            }\n"
     "        }\n"
     "    }\n"
     "    {\n"
     "        float eC = bestErr;\n"
     "        float errs[4] = { 0.0, 0.0, 0.0, 0.0 };\n"
     "        float2 dirs[4] = { float2(1.0, 0.0), float2(-1.0, 0.0), float2(0.0, 1.0), float2(0.0, -1.0) };\n"
     "        for (int k = 0; k < 4; k++) {\n"
     "            float2 disp = best + dirs[k];\n"
     "            float err = 0.0;\n"
     "            for (int ty = 0; ty < 3; ty++) {\n"
     "                for (int tx = 0; tx < 3; tx++) {\n"
     "                    float2 off = float2(float(tx - 1) * 8.0, float(ty - 1) * 8.0);\n"
     "                    float lp = dot(prev.sample(s, (center + off - disp) / iszF).rgb, w3);\n"
     "                    err += abs(lc[ty * 3 + tx] - lp);\n"
     "                }\n"
     "            }\n"
     "            errs[k] = err;\n"
     "        }\n"
     "        float denX = max(errs[0] - 2.0 * eC + errs[1], 1e-4);\n"
     "        float denY = max(errs[2] - 2.0 * eC + errs[3], 1e-4);\n"
     "        float oxs = clamp(0.5 * (errs[1] - errs[0]) / denX, -1.0, 1.0);\n"
     "        float oys = clamp(0.5 * (errs[3] - errs[2]) / denY, -1.0, 1.0);\n"
     "        best += float2(oxs, oys);\n"
     "    }\n"
     "    if (bestErr > errMax && dot(best, best) < 36.0) { best = float2(0.0); } // 6384\n"
     "    if (dot(best, best) < deadzone * deadzone) { best = float2(0.0); }\n"
     "    dst.write(float4(best.x, best.y, 0.0, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6376: Zeitliche MV-Glaettung am Grid (gegen Wobbeln durch rauschende MVs).\n"
     "kernel void px_mv_blend(texture2d<float, access::sample> cur [[texture(0)]],\n"
     "                        texture2d<float, access::sample> prev [[texture(1)]],\n"
     "                        texture2d<float, access::write> dst [[texture(2)]],\n"
     "                        constant uint2 &gsize [[buffer(0)]],\n"
     "                        constant float &alpha [[buffer(1)]],\n"
     "                        uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= gsize.x || gid.y >= gsize.y) return;\n"
     "    constexpr sampler sm(coord::normalized, filter::nearest, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(gsize);\n"
     "    float2 c = cur.sample(sm, uv).rg;\n"
     "    float2 p = prev.sample(sm, uv).rg;\n"
     "    dst.write(float4(mix(p, c, alpha), 0.0, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6371: Expand + Parallaxen-Tiefe in einem Pass.\n"
     "kernel void px_mv_expand_depth(texture2d<float, access::sample> grid [[texture(0)]],\n"
     "                               texture2d<float, access::write> mvOut [[texture(1)]],\n"
     "                               texture2d<float, access::write> depthOut [[texture(2)]],\n"
     "                               constant uint2 &isize [[buffer(0)]],\n"
     "                               constant float2 &gmv [[buffer(1)]],\n"
     "                               constant float &mvsign [[buffer(2)]],\n"
     "                               constant float &depthMix [[buffer(3)]],\n"
     "                               uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= isize.x || gid.y >= isize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(isize);\n"
     "    float2 v = grid.sample(s, uv).rg;\n"
     "    float2 mv = v * mvsign;\n"
     "    mvOut.write(float4(mv.x, mv.y, 0.0, 1.0), gid);\n"
     "    float rel = length(mv - gmv);\n"
     "    float d = mix(1.0, clamp(0.8 / (rel * 2.0 + 0.8), 0.0, 1.0), depthMix);\n"
     "    depthOut.write(float4(d, 0.0, 0.0, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6420: konstante Depth 1.0 (far) fuer Dummy-Textur (einmalig bei Erstellung).\n"
     "kernel void px_fill_one(texture2d<float, access::write> dst [[texture(0)]],\n"
     "                        constant uint2 &size [[buffer(0)]],\n"
     "                        uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    dst.write(float4(1.0, 0.0, 0.0, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6358: MV-Raster -> volle Aufloesung (bilinear).\n"
     "kernel void px_mv_expand(texture2d<float, access::sample> grid [[texture(0)]],\n"
     "                         texture2d<float, access::write> dst [[texture(1)]],\n"
     "                         constant uint2 &isize [[buffer(0)]],\n"
     "                         constant float &mvsign [[buffer(1)]], // 6364\n"
     "                         uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= isize.x || gid.y >= isize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(isize);\n"
     "    float2 v = grid.sample(s, uv).rg;\n"
     "    dst.write(float4(v.x * mvsign, v.y * mvsign, 0.0, 1.0), gid); // 6364\n"
     "}\n"
     "\n"
     "// 6385: Debug-Overlay (Problemkarte): R=Diff, G=UI/Statisch-Detail, B=schnell.\n"
     "kernel void px_debug_overlay(texture2d<float, access::sample> img [[texture(0)]],\n"
     "                             texture2d<float, access::sample> dbg [[texture(1)]],\n"
     "                             texture2d<float, access::write> dst [[texture(2)]],\n"
     "                             constant uint2 &isize [[buffer(0)]],\n"
     "                             uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= isize.x || gid.y >= isize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(isize);\n"
     "    float3 c = img.sample(s, uv).rgb;\n"
     "    float4 d = dbg.sample(s, uv);\n"
     "    float3 w3 = float3(0.2126, 0.7152, 0.0722);\n"
     "    float lc = dot(c, w3);\n"
     "    float2 px1 = float2(1.0) / float2(isize);\n"
     "    float2 px8 = float2(8.0) / float2(isize);\n"
     "    float det = 0.0;\n"
     "    det = max(det, abs(lc - dot(img.sample(s, uv + float2(px1.x, 0.0)).rgb, w3)));\n"
     "    det = max(det, abs(lc - dot(img.sample(s, uv - float2(px1.x, 0.0)).rgb, w3)));\n"
     "    det = max(det, abs(lc - dot(img.sample(s, uv + float2(0.0, px1.y)).rgb, w3)));\n"
     "    det = max(det, abs(lc - dot(img.sample(s, uv - float2(0.0, px1.y)).rgb, w3)));\n"
     "    float detN = det / (lc + 0.05);\n"
     "    float avg8 = (dot(img.sample(s, uv + float2(px8.x, 0.0)).rgb, w3) + dot(img.sample(s, uv - float2(px8.x, 0.0)).rgb, w3) + dot(img.sample(s, uv + float2(0.0, px8.y)).rgb, w3) + dot(img.sample(s, uv - float2(0.0, px8.y)).rgb, w3)) * 0.25;\n"
     "    float patch = abs(lc - avg8) / (lc + avg8 + 0.05);\n"
     "    float redSupp = 1.0 - smoothstep(0.2, 0.5, d.r) * 0.85;\n"
     "    float sDetail = clamp(1.0 - detN * 6.0, 0.0, 1.0) * smoothstep(0.02, 0.10, lc) * (1.0 - smoothstep(0.5, 0.9, lc)) * redSupp;\n"
     "    float sBlotch = clamp((patch - 0.08) * 6.0, 0.0, 1.0) * clamp(1.0 - detN * 8.0, 0.0, 1.0) * redSupp;\n"
     "    float sBlur = clamp((patch - 0.06) * 5.0, 0.0, 1.0) * clamp(1.0 - detN * 5.0, 0.0, 1.0) * redSupp;\n"
     "    float sEdge = clamp(detN * 4.0 - 0.35, 0.0, 1.0) * clamp(d.r * 1.5, 0.0, 1.0);\n"
     "    float sNoise = clamp(detN * 3.0 - 0.15, 0.0, 1.0) * (1.0 - d.b) * redSupp;\n"
     "    float sDark = clamp(1.0 - lc * 10.0, 0.0, 1.0) * clamp(detN * 5.0, 0.0, 1.0);\n"
     "    float best = d.r;\n"
     "    float3 col = float3(1.0, 0.1, 0.1);\n"
     "    if (d.g > best) { best = d.g; col = float3(0.1, 1.0, 0.25); }\n"
     "    if (d.b > best) { best = d.b; col = float3(0.2, 0.45, 1.0); }\n"
     "    if (sDetail > best) { best = sDetail; col = float3(1.0, 0.85, 0.1); }\n"
     "    if (sBlotch > best) { best = sBlotch; col = float3(1.0, 0.2, 1.0); }\n"
     "    if (sBlur > best) { best = sBlur; col = float3(1.0, 0.55, 0.1); }\n"
     "    if (sEdge > best) { best = sEdge; col = float3(1.0, 1.0, 1.0); }\n"
     "    if (sNoise > best) { best = sNoise; col = float3(0.55, 0.32, 0.1); }\n"
     "    if (sDark > best) { best = sDark; col = float3(0.15, 0.2, 0.75); }\n"
     "    // 6394: Cyan nicht angezeigt (unterdrueckte alle anderen Kategorien)\n"
     "    float a = (best < 0.25) ? 0.0 : clamp(best * 1.4, 0.0, 0.7);\n"
     "    dst.write(float4(mix(c, col, a), 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6381: Masken-Weichzeichner (3x3 Box, weiche Uebergaenge).\n"
     "kernel void px_mask_blur(texture2d<float, access::sample> src [[texture(0)]],\n"
     "                         texture2d<float, access::write> dst [[texture(1)]],\n"
     "                         constant uint2 &isize [[buffer(0)]],\n"
     "                         uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= isize.x || gid.y >= isize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(isize);\n"
     "    float2 px = float2(1.0) / float2(isize);\n"
     "    float acc = 0.0;\n"
     "    for (int oy = -1; oy <= 1; oy++) {\n"
     "        for (int ox = -1; ox <= 1; ox++) {\n"
     "            acc += src.sample(s, uv + float2(float(ox), float(oy)) * px).r;\n"
     "        }\n"
     "    }\n"
     "    dst.write(float4(acc / 9.0, 0.0, 0.0, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6380: Reactive Mask (Reprojektions-Differenz + Statisch-Detail).\n"
     "kernel void px_reactive_mask(texture2d<float, access::sample> cur [[texture(0)]],\n"
     "                             texture2d<float, access::sample> prev [[texture(1)]],\n"
     "                             texture2d<float, access::sample> mv [[texture(2)]],\n"
     "                             texture2d<float, access::sample> prevMask [[texture(3)]],\n"
     "                             texture2d<float, access::write> dst [[texture(4)]],\n"
     "                             texture2d<float, access::write> debugDst [[texture(5)]],\n"
     "                             constant uint2 &isize [[buffer(0)]],\n"
     "                             constant float &diffGain [[buffer(1)]],\n"
     "                             constant float &uiGain [[buffer(2)]],\n"
     "                             constant float &ema [[buffer(3)]], constant float &bandPx [[buffer(4)]], // 6446\n"
     "                             constant int &debugEnabled [[buffer(5)]], // 6531 Debug-Write nur bei debugColors\n"
     "                             uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= isize.x || gid.y >= isize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(isize);\n"
     "    float3 w3 = float3(0.2126, 0.7152, 0.0722);\n"
     "    float2 m = mv.sample(s, uv).rg;\n"
     "    float lc = dot(cur.sample(s, uv).rgb, w3);\n"
     "    float lp = dot(prev.sample(s, uv + m / float2(isize)).rgb, w3);\n"
     "    float relDiff = abs(lc - lp) / (lc + lp + 0.05);\n"
     "    float diffMask = clamp((relDiff - 0.18) * diffGain * 2.2, 0.0, 1.0); // 6387\n"
     "    float2 px = float2(1.0) / float2(isize);\n"
     "    float d1 = abs(lc - dot(cur.sample(s, uv + float2(px.x, 0.0)).rgb, w3));\n"
     "    float d2 = abs(lc - dot(cur.sample(s, uv - float2(px.x, 0.0)).rgb, w3));\n"
     "    float d3 = abs(lc - dot(cur.sample(s, uv + float2(0.0, px.y)).rgb, w3));\n"
     "    float d4 = abs(lc - dot(cur.sample(s, uv - float2(0.0, px.y)).rgb, w3));\n"
     "    float det = max(max(d1, d2), max(d3, d4)) / (lc + 0.05);\n"
     "    float uiMask = (length(m) < 1.5) ? clamp((det - 0.015) * 10.0, 0.0, 1.0) * uiGain : 0.0;\n"
     "    float pm = prevMask.sample(s, uv).r;\n"
     "    float mask = clamp(mix(pm, max(diffMask, uiMask), ema), 0.0, 0.9);\n"
"    if ((float)gid.x < bandPx || (float)gid.y < bandPx || (float)gid.x + bandPx >= (float)isize.x || (float)gid.y + bandPx >= (float)isize.y) mask = 0.9f; // 6446 // 6444 Randband 28px (erste MV-Zeile abgedeckt) // 6440 Randband 16px // 6434 Rand: keine Historie\n"
     "    dst.write(float4(mask, 0.0, 0.0, 1.0), gid);\n"
     "    if (debugEnabled != 0) {\n"
     "        float fastM = clamp((length(m) - 16.0) / 24.0, 0.0, 1.0); // 6397\n"
     "        float flick = clamp(abs(mask - pm) * 3.0, 0.0, 1.0);\n"
     "        debugDst.write(float4(diffMask, uiMask, fastM, flick), gid);\n"
     "    }\n"
     "}\n"
     "\n"
     "// 6378: Jitter-Kopie bilinear (echte Subpixel-Verschiebung).\n"
     "kernel void px_jitter_copy_lin(texture2d<float, access::sample> src [[texture(0)]],\n"
     "                           texture2d<float, access::write> dst [[texture(1)]],\n"
     "                           constant uint2 &isize [[buffer(0)]],\n"
     "                           constant float2 &jit [[buffer(1)]],\n"
     "                           uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= isize.x || gid.y >= isize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) - jit + 0.5) / float2(isize);\n"
     "    dst.write(float4(src.sample(s, uv).rgb, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6358: Jitter-Kopie (Farbtextur um Halton-Offset resampled).\n"
     "kernel void px_jitter_copy(texture2d<float, access::sample> src [[texture(0)]],\n"
     "                           texture2d<float, access::write> dst [[texture(1)]],\n"
     "                           constant uint2 &isize [[buffer(0)]],\n"
     "                           constant float2 &jit [[buffer(1)]],\n"
     "                           uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= isize.x || gid.y >= isize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge); // 6366: kein Bilinear-Blur\n"
     "    float2 uv = (float2(gid) - jit + 0.5) / float2(isize);\n"
     "    dst.write(float4(src.sample(s, uv).rgb, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6358: Parallaxen-Tiefe aus MV-Feld (nah = grosse Relativbewegung).\n"
     "kernel void px_depth_para(texture2d<float, access::sample> mv [[texture(0)]],\n"
     "                          texture2d<float, access::write> dst [[texture(1)]],\n"
     "                          constant uint2 &isize [[buffer(0)]],\n"
     "                          constant float2 &gmv [[buffer(1)]],\n"
     "                          uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= isize.x || gid.y >= isize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(isize);\n"
     "    float2 v = mv.sample(s, uv).rg;\n"
     "    float rel = length(v - gmv);\n"
     "    float d = mix(1.0, clamp(0.8 / (rel * 2.0 + 0.8), 0.0, 1.0), 0.5); // 6361: halb-konstant\n"
     "    dst.write(float4(d, 0.0, 0.0, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6421: Vision-Conv + DepthPara fusioniert (MV-Write + Tiefe aus demselben Sample; identisch).\n"
     "kernel void px_vision_conv_depth(texture2d<float, access::sample> flow [[texture(0)]],\n"
     "                                 texture2d<float, access::write> mvOut [[texture(1)]],\n"
     "                                 texture2d<float, access::write> depthOut [[texture(2)]],\n"
     "                                 constant uint2 &isize [[buffer(0)]],\n"
     "                                 constant float2 &mvscale [[buffer(1)]],\n"
     "                                 constant float2 &gmv [[buffer(2)]], constant float &bandW [[buffer(3)]], // 6446\n"
     "                                 uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= isize.x || gid.y >= isize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(isize);\n"
     "    float2 mv = flow.sample(s, uv).rg * mvscale; // 6499: anisotrope Skalierung (x W/343, y H/210) aus Kalibrierung\n"
"    float bd6440 = (float)min(min(gid.x, gid.y), min(isize.x - 1u - gid.x, isize.y - 1u - gid.y)); mv = mix(gmv, mv, smoothstep(0.0, bandW, bd6440)); // 6446 // 6440 MV-Band-Fade (Flow-Randzellen unzuverlaessig) // 6434 Rand-MV global\n"
     "    mvOut.write(float4(mv.x, mv.y, 0.0, 1.0), gid);\n"
     "    float rel = length(mv - gmv);\n"
     "    float d = mix(1.0, clamp(0.8 / (rel * 2.0 + 0.8), 0.0, 1.0), 0.5);\n"
     "    depthOut.write(float4(d, 0.0, 0.0, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6361: MV-Glattung (luma-gefuehrt, Grid->Grid2).\n"
     "kernel void px_mv_smooth(texture2d<float, access::sample> gridIn [[texture(0)]],\n"
     "                         texture2d<float, access::sample> cur [[texture(1)]],\n"
     "                         texture2d<float, access::write> gridOut [[texture(2)]],\n"
     "                         constant uint2 &gsize [[buffer(0)]],\n"
     "                         constant uint2 &isize [[buffer(1)]],\n"
     "                         uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= gsize.x || gid.y >= gsize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float3 w3 = float3(0.2126, 0.7152, 0.0722);\n"
     "    float2 guv = (float2(gid) + 0.5) / float2(gsize);\n"
     "    float lumC = dot(cur.sample(s, guv).rgb, w3);\n"
     "    float2 acc = gridIn.sample(s, guv).rg * 2.0;\n"
     "    float wsum = 2.0;\n"
     "    const int2 noff[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };\n"
     "    for (int i = 0; i < 4; i++) {\n"
     "        float2 nuv = guv + float2(noff[i]) / float2(gsize);\n"
     "        float lumN = dot(cur.sample(s, nuv).rgb, w3);\n"
     "        float dl = lumN - lumC;\n"
     "        float w = exp(-(dl * dl) / 0.002);\n"
     "        acc += gridIn.sample(s, nuv).rg * w;\n"
     "        wsum += w;\n"
     "    }\n"
     "    gridOut.write(float4(acc / wsum, 0.0, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6367: Lucas-Kanade-Verfeinerung der MVs (3x3-Fenster, 2 Iterationen).\n"
     "kernel void px_mv_refine(texture2d<float, access::sample> prev [[texture(0)]],\n"
     "                         texture2d<float, access::sample> cur [[texture(1)]],\n"
     "                         texture2d<float, access::read> mvIn [[texture(2)]],\n"
     "                         texture2d<float, access::write> mvOut [[texture(3)]],\n"
     "                         constant uint2 &isize [[buffer(0)]],\n"
     "                         constant float &mvsign [[buffer(1)]],\n"
     "                         uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= isize.x || gid.y >= isize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float3 w3 = float3(0.2126, 0.7152, 0.0722);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(isize);\n"
     "    float2 d = mvIn.read(gid).rg * mvsign;\n"
     "    for (int it = 0; it < 2; it++) { // 6388: 2 Iterationen\n"
     "        float A00 = 0.0, A01 = 0.0, A11 = 0.0, bx = 0.0, by = 0.0;\n"
     "        for (int oy = -1; oy <= 1; oy++) {\n"
     "            for (int ox = -1; ox <= 1; ox++) {\n"
     "                float2 off = float2((float)ox, (float)oy);\n"
     "                float2 uvw = uv + (off - d) / float2(isize);\n"
     "                float gx = (dot(prev.sample(s, uvw + float2(1.0 / float(isize.x), 0.0)).rgb, w3) - dot(prev.sample(s, uvw - float2(1.0 / float(isize.x), 0.0)).rgb, w3)) * 0.5;\n"
     "                float gy = (dot(prev.sample(s, uvw + float2(0.0, 1.0 / float(isize.y))).rgb, w3) - dot(prev.sample(s, uvw - float2(0.0, 1.0 / float(isize.y))).rgb, w3)) * 0.5;\n"
     "                float It = dot(prev.sample(s, uvw).rgb, w3) - dot(cur.sample(s, uv + off / float2(isize)).rgb, w3);\n"
     "                A00 += gx * gx; A01 += gx * gy; A11 += gy * gy; bx += gx * It; by += gy * It;\n"
     "            }\n"
     "        }\n"
     "        float det = A00 * A11 - A01 * A01;\n"
     "        if (det < 1e-7) break;\n"
     "        float2 delta = float2(-(A11 * bx - A01 * by) / det, -(-A01 * bx + A00 * by) / det);\n"
     "        d += clamp(delta, float2(-3.0), float2(3.0)); // 6388\n"
     "    }\n"
     "    mvOut.write(float4(d.x * mvsign, d.y * mvsign, 0.0, 1.0), gid);\n"
     "}\n"
     "\n"
     "kernel void px_copy_hdr16(texture2d<float, access::sample> src [[texture(0)]],\n"
     "                          texture2d<float, access::write> dst [[texture(1)]],\n"
     "                          constant uint2 &size [[buffer(0)]],\n"
     "                          uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5f) / float2(size);\n"
     "    dst.write(float4(src.sample(s, uv).rgb, 1.0f), gid);\n"
     "}\n"
     "\n"
          "// 6401: Detail-Transfer mit Warp-Offset fuer veraltete Piper-Details.\n"
     "kernel void px_detail_transfer_warp(texture2d<float, access::sample> hdr [[texture(0)]],\n"
     "                                    texture2d<float, access::sample> ai [[texture(1)]],\n"
     "                                    texture2d<float, access::write> dst [[texture(2)]],\n"
     "                                    constant uint2 &size [[buffer(0)]],\n"
     "                                    constant float &strength [[buffer(1)]],\n"
     "                                    constant float &floorAmt [[buffer(2)]],\n"
     "                                    constant float2 &warp [[buffer(3)]],\n"
     "                                    uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5f) / float2(size);\n"
     "    float2 pt = 1.0f / float2((float)ai.get_width(), (float)ai.get_height());\n"
     "    float3 h = hdr.sample(s, uv).rgb;\n"
     "    float3 w3 = float3(0.2126f, 0.7152f, 0.0722f);\n"
     "    float2 auv = clamp(uv + warp, abs(warp) * 0.5, 1.0 - abs(warp) * 0.5); // 6429 Kanten-Clamp gegen Warp-Streaks\n"
     "    float al = dot(ai.sample(s, auv).rgb, w3);\n"
     "    float blur = 0.0f;\n"
     "    blur += dot(ai.sample(s, auv + float2(-pt.x, 0.0f)).rgb, w3);\n"
     "    blur += dot(ai.sample(s, auv + float2( pt.x, 0.0f)).rgb, w3);\n"
     "    blur += dot(ai.sample(s, auv + float2(0.0f, -pt.y)).rgb, w3);\n"
     "    blur += dot(ai.sample(s, auv + float2(0.0f,  pt.y)).rgb, w3);\n"
     "    blur *= 0.25f;\n"
     "    float detail = (al - blur) * strength;\n"
     "    float mag = fabs(detail);\n"
     "    float kept = sign(detail) * fmax(mag - floorAmt, 0.0f);\n"
"    float bd6434 = min(min((float)gid.x, (float)gid.y), min((float)(size.x - 1u - gid.x), (float)(size.y - 1u - gid.y)));\n"
"    kept *= clamp(bd6434 / 32.0, 0.0, 1.0); // 6453 Fade 32px (eine Spatial-Kachel)\n"
     "    dst.write(float4(clamp(h + kept, 0.0f, 8.0f), 1.0f), gid);\n"
     "}\n"
     "\n"
     "// 6297: Luma-Detail-Transfer. HDR bleibt HDR; nur die AI-Hochfrequenz\n"
     "// (Kanten/Textur) wird addiert. Keine Helligkeits-/Farbverschiebung.\n"
     "kernel void px_detail_transfer(texture2d<float, access::sample> hdr [[texture(0)]],\n"
     "                               texture2d<float, access::sample> ai [[texture(1)]],\n"
     "                               texture2d<float, access::write> dst [[texture(2)]],\n"
     "                               constant uint2 &size [[buffer(0)]],\n"
     "                               constant float &strength [[buffer(1)]],\n"
     "                               constant float &floorAmt [[buffer(2)]],\n"
     "                               uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5f) / float2(size);\n"
     "    // 6312: Hochpass mit der AI-Textur-Aufloesung (1x- und 2x-Modus).\n"
     "    float2 pt = 1.0f / float2((float)ai.get_width(), (float)ai.get_height());\n"
     "    float3 h = hdr.sample(s, uv).rgb;\n"
     "    float3 w3 = float3(0.2126f, 0.7152f, 0.0722f);\n"
     "    float al = dot(ai.sample(s, uv).rgb, w3);\n"
     "    float blur = 0.0f;\n"
     "    blur += dot(ai.sample(s, uv + float2(-pt.x, 0.0f)).rgb, w3);\n"
     "    blur += dot(ai.sample(s, uv + float2( pt.x, 0.0f)).rgb, w3);\n"
     "    blur += dot(ai.sample(s, uv + float2(0.0f, -pt.y)).rgb, w3);\n"
     "    blur += dot(ai.sample(s, uv + float2(0.0f,  pt.y)).rgb, w3);\n"
     "    blur *= 0.25f;\n"
     "    float detail = (al - blur) * strength;\n"
     "    // 6315: Rauschschwelle. Detail unterhalb der Schwelle ist Modell-\n"
     "    // Rauschen (8-Bit); echtes Struktur-Detail bleibt erhalten.\n"
     "    float mag = fabs(detail);\n"
     "    float kept = sign(detail) * fmax(mag - floorAmt, 0.0f);\n"
"    float bd6434 = min(min((float)gid.x, (float)gid.y), min((float)(size.x - 1u - gid.x), (float)(size.y - 1u - gid.y)));\n"
"    kept *= clamp(bd6434 / 32.0, 0.0, 1.0); // 6453 Fade 32px (eine Spatial-Kachel)\n"
     "    dst.write(float4(clamp(h + kept, 0.0f, 8.0f), 1.0f), gid); // 6337: HDR-safe statt 1.0-Clamp\n"
     "}\n"
      "\n"
      "// A30: Same-Texture-Variante (hdr==ai==storeTex): nutzt das zentrale h-Sample fuer al statt eines zweiten identischen ai-Samples.\n"
      "kernel void px_detail_transfer_sameA30(texture2d<float, access::sample> hdr [[texture(0)]],\n"
      "                               texture2d<float, access::sample> ai [[texture(1)]],\n"
      "                               texture2d<float, access::write> dst [[texture(2)]],\n"
      "                               constant uint2 &size [[buffer(0)]],\n"
      "                               constant float &strength [[buffer(1)]],\n"
      "                               constant float &floorAmt [[buffer(2)]],\n"
      "                               uint2 gid [[thread_position_in_grid]]) {\n"
      "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
      "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
      "    float2 uv = (float2(gid) + 0.5f) / float2(size);\n"
      "    // 6312: Hochpass mit der AI-Textur-Aufloesung (1x- und 2x-Modus).\n"
      "    float2 pt = 1.0f / float2((float)ai.get_width(), (float)ai.get_height());\n"
      "    float3 h = hdr.sample(s, uv).rgb;\n"
      "    float3 w3 = float3(0.2126f, 0.7152f, 0.0722f);\n"
      "    float al = dot(h, w3); // A30: im aktiven Same-Texture-Aufruf identisch zu ai.sample(uv) (hdr==ai==storeTex) -> Center-Sample eingespart\n"
      "    float blur = 0.0f;\n"
      "    blur += dot(ai.sample(s, uv + float2(-pt.x, 0.0f)).rgb, w3);\n"
      "    blur += dot(ai.sample(s, uv + float2( pt.x, 0.0f)).rgb, w3);\n"
      "    blur += dot(ai.sample(s, uv + float2(0.0f, -pt.y)).rgb, w3);\n"
      "    blur += dot(ai.sample(s, uv + float2(0.0f,  pt.y)).rgb, w3);\n"
      "    blur *= 0.25f;\n"
      "    float detail = (al - blur) * strength;\n"
      "    // 6315: Rauschschwelle. Detail unterhalb der Schwelle ist Modell-\n"
      "    // Rauschen (8-Bit); echtes Struktur-Detail bleibt erhalten.\n"
      "    float mag = fabs(detail);\n"
      "    float kept = sign(detail) * fmax(mag - floorAmt, 0.0f);\n"
      "    float bd6434 = min(min((float)gid.x, (float)gid.y), min((float)(size.x - 1u - gid.x), (float)(size.y - 1u - gid.y)));\n"
      "    kept *= clamp(bd6434 / 32.0, 0.0, 1.0); // 6453 Fade 32px (eine Spatial-Kachel)\n"
      "    dst.write(float4(clamp(h + kept, 0.0f, 8.0f), 1.0f), gid); // 6337: HDR-safe statt 1.0-Clamp\n"
      "}\n"
      "\n"
     "\n"
     "inline void px_easu_set(thread float2 &dir, thread float &len, float2 pp,\n"
     "                        bool biS, bool biT, bool biU, bool biV,\n"
     "                        float lA, float lB, float lC, float lD, float lE) {\n"
     "    float w = 0.0;\n"
     "    if (biS) w = (1.0 - pp.x) * (1.0 - pp.y);\n"
     "    if (biT) w = pp.x * (1.0 - pp.y);\n"
     "    if (biU) w = (1.0 - pp.x) * pp.y;\n"
     "    if (biV) w = pp.x * pp.y;\n"
     "    float dc = lD - lC;\n"
     "    float cb = lC - lB;\n"
     "    float lenX = max(fabs(dc), fabs(cb));\n"
     "    lenX = (lenX > 0.0) ? 1.0 / lenX : 0.0;\n"
     "    float dirX = lD - lB;\n"
     "    dir.x += dirX * w;\n"
     "    lenX = saturate(fabs(dirX) * lenX);\n"
     "    lenX *= lenX;\n"
     "    len += lenX * w;\n"
     "    float ec = lE - lC;\n"
     "    float ca = lC - lA;\n"
     "    float lenY = max(fabs(ec), fabs(ca));\n"
     "    lenY = (lenY > 0.0) ? 1.0 / lenY : 0.0;\n"
     "    float dirY = lE - lA;\n"
     "    dir.y += dirY * w;\n"
     "    lenY = saturate(fabs(dirY) * lenY);\n"
     "    lenY *= lenY;\n"
     "    len += lenY * w;\n"
     "}\n"
     "\n"
     "inline void px_easu_tap(thread float3 &aC, thread float &aW,\n"
     "                        float2 off, float2 dir, float2 len, float lob, float clp, float3 c) {\n"
     "    float2 v;\n"
     "    v.x = off.x * dir.x + off.y * dir.y;\n"
     "    v.y = off.x * (-dir.y) + off.y * dir.x;\n"
     "    v *= len;\n"
     "    float d2 = v.x * v.x + v.y * v.y;\n"
     "    d2 = min(d2, clp);\n"
     "    float wB = (2.0 / 5.0) * d2 - 1.0;\n"
     "    float wA = lob * d2 - 1.0;\n"
     "    wB *= wB;\n"
     "    wA *= wA;\n"
     "    wB = (25.0 / 16.0) * wB - (25.0 / 16.0 - 1.0);\n"
     "    float w = wB * wA;\n"
     "    aC += c * w;\n"
     "    aW += w;\n"
     "}\n"
     "\n"
     "kernel void px_easu(texture2d<float, access::sample> src [[texture(0)]],\n"
     "                    texture2d<float, access::write> dst [[texture(1)]],\n"
     "                    constant float4 &c0 [[buffer(0)]],\n"
     "                    constant float4 &c1 [[buffer(1)]],\n"
     "                    constant float4 &c2 [[buffer(2)]],\n"
     "                    constant float4 &c3 [[buffer(3)]],\n"
     "                    constant uint2 &outSize [[buffer(4)]],\n"
     "                    uint2 ip [[thread_position_in_grid]]) {\n"
     "    if (ip.x >= outSize.x || ip.y >= outSize.y) return;\n"
     "    float2 pp = float2(ip) * c0.xy + c0.zw;\n"
     "    float2 fp = floor(pp);\n"
     "    pp -= fp;\n"
     "    float2 p0 = fp * c1.xy + c1.zw;\n"
     "    float2 p1 = p0 + c2.xy;\n"
     "    float2 p2 = p0 + c2.zw;\n"
     "    float2 p3 = p0 + c3.xy;\n"
     "    constexpr sampler gs(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float4 bczzR = src.gather(gs, p0, int2(0, 0), component::x);\n"
     "    float4 bczzG = src.gather(gs, p0, int2(0, 0), component::y);\n"
     "    float4 bczzB = src.gather(gs, p0, int2(0, 0), component::z);\n"
     "    float4 ijfeR = src.gather(gs, p1, int2(0, 0), component::x);\n"
     "    float4 ijfeG = src.gather(gs, p1, int2(0, 0), component::y);\n"
     "    float4 ijfeB = src.gather(gs, p1, int2(0, 0), component::z);\n"
     "    float4 klhgR = src.gather(gs, p2, int2(0, 0), component::x);\n"
     "    float4 klhgG = src.gather(gs, p2, int2(0, 0), component::y);\n"
     "    float4 klhgB = src.gather(gs, p2, int2(0, 0), component::z);\n"
     "    float4 zzonR = src.gather(gs, p3, int2(0, 0), component::x);\n"
     "    float4 zzonG = src.gather(gs, p3, int2(0, 0), component::y);\n"
     "    float4 zzonB = src.gather(gs, p3, int2(0, 0), component::z);\n"
     "    float4 bczzL = bczzB * 0.5 + (bczzR * 0.5 + bczzG);\n"
     "    float4 ijfeL = ijfeB * 0.5 + (ijfeR * 0.5 + ijfeG);\n"
     "    float4 klhgL = klhgB * 0.5 + (klhgR * 0.5 + klhgG);\n"
     "    float4 zzonL = zzonB * 0.5 + (zzonR * 0.5 + zzonG);\n"
     "    float bL = bczzL.x, cL = bczzL.y;\n"
     "    float iL = ijfeL.x, jL = ijfeL.y, fL = ijfeL.z, eL = ijfeL.w;\n"
     "    float kL = klhgL.x, lL = klhgL.y, hL = klhgL.z, gL = klhgL.w;\n"
     "    float oL = zzonL.z, nL = zzonL.w;\n"
     "    float2 dir = float2(0.0);\n"
     "    float len = 0.0;\n"
     "    px_easu_set(dir, len, pp, true,  false, false, false, bL, eL, fL, gL, jL);\n"
     "    px_easu_set(dir, len, pp, false, true,  false, false, cL, fL, gL, hL, kL);\n"
     "    px_easu_set(dir, len, pp, false, false, true,  false, fL, iL, jL, kL, nL);\n"
     "    px_easu_set(dir, len, pp, false, false, false, true,  gL, jL, kL, lL, oL);\n"
     "    float2 dir2 = dir * dir;\n"
     "    float dirR = dir2.x + dir2.y;\n"
     "    bool zro = dirR < (1.0 / 32768.0);\n"
     "    dirR = rsqrt(max(dirR, 1e-20));\n"
     "    dirR = zro ? 1.0 : dirR;\n"
     "    dir.x = zro ? 1.0 : dir.x;\n"
     "    dir *= dirR;\n"
     "    len *= 0.5;\n"
     "    len *= len;\n"
     "    float stretch = (dir.x * dir.x + dir.y * dir.y) / max(fabs(dir.x), fabs(dir.y));\n"
     "    float2 len2 = float2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);\n"
     "    float lob = 0.5 + ((0.25 - 0.04) - 0.5) * len;\n"
     "    float clp = 1.0 / lob;\n"
     "    float3 min4 = min(min(float3(ijfeR.z, ijfeG.z, ijfeB.z), float3(klhgR.w, klhgG.w, klhgB.w)), float3(ijfeR.y, ijfeG.y, ijfeB.y));\n"
     "    min4 = min(min4, float3(klhgR.x, klhgG.x, klhgB.x));\n"
     "    float3 max4 = max(max(float3(ijfeR.z, ijfeG.z, ijfeB.z), float3(klhgR.w, klhgG.w, klhgB.w)), float3(ijfeR.y, ijfeG.y, ijfeB.y));\n"
     "    max4 = max(max4, float3(klhgR.x, klhgG.x, klhgB.x));\n"
     "    float3 aC = float3(0.0);\n"
     "    float aW = 0.0;\n"
     "    px_easu_tap(aC, aW, float2( 0.0, -1.0) - pp, dir, len2, lob, clp, float3(bczzR.x, bczzG.x, bczzB.x));\n"
     "    px_easu_tap(aC, aW, float2( 1.0, -1.0) - pp, dir, len2, lob, clp, float3(bczzR.y, bczzG.y, bczzB.y));\n"
     "    px_easu_tap(aC, aW, float2(-1.0,  1.0) - pp, dir, len2, lob, clp, float3(ijfeR.x, ijfeG.x, ijfeB.x));\n"
     "    px_easu_tap(aC, aW, float2( 0.0,  1.0) - pp, dir, len2, lob, clp, float3(ijfeR.y, ijfeG.y, ijfeB.y));\n"
     "    px_easu_tap(aC, aW, float2( 0.0,  0.0) - pp, dir, len2, lob, clp, float3(ijfeR.z, ijfeG.z, ijfeB.z));\n"
     "    px_easu_tap(aC, aW, float2(-1.0,  0.0) - pp, dir, len2, lob, clp, float3(ijfeR.w, ijfeG.w, ijfeB.w));\n"
     "    px_easu_tap(aC, aW, float2( 1.0,  1.0) - pp, dir, len2, lob, clp, float3(klhgR.x, klhgG.x, klhgB.x));\n"
     "    px_easu_tap(aC, aW, float2( 2.0,  1.0) - pp, dir, len2, lob, clp, float3(klhgR.y, klhgG.y, klhgB.y));\n"
     "    px_easu_tap(aC, aW, float2( 2.0,  0.0) - pp, dir, len2, lob, clp, float3(klhgR.z, klhgG.z, klhgB.z));\n"
     "    px_easu_tap(aC, aW, float2( 1.0,  0.0) - pp, dir, len2, lob, clp, float3(klhgR.w, klhgG.w, klhgB.w));\n"
     "    px_easu_tap(aC, aW, float2( 1.0,  2.0) - pp, dir, len2, lob, clp, float3(zzonR.z, zzonG.z, zzonB.z));\n"
     "    px_easu_tap(aC, aW, float2( 0.0,  2.0) - pp, dir, len2, lob, clp, float3(zzonR.w, zzonG.w, zzonB.w));\n"
     "    float3 pix = min(max4, max(min4, aC * (1.0 / aW)));\n"
     "    dst.write(float4(saturate(pix), 1.0), ip);\n"
     "}\n"
     "\n"
      "// 6526: High-Pass-Detailmap der Detailquelle (R16F, 5 Texel read); ein bilineares Sample davon entspricht (al-blur) des alten Shaders.\n"
      "kernel void px_detailmap(texture2d<float, access::read> src [[texture(0)]],\n"
      "                         texture2d<float, access::write> dst [[texture(1)]],\n"
      "                         uint2 ip [[thread_position_in_grid]]) {\n"
      "    uint2 dsz = uint2(dst.get_width(), dst.get_height());\n"
      "    uint2 ssz = uint2(src.get_width(), src.get_height());\n"
      "    if (ip.x >= dsz.x || ip.y >= dsz.y || dsz.x != ssz.x || dsz.y != ssz.y) return;\n"
      "    uint2 mx = ssz - 1u;\n"
      "    uint2 l = uint2(ip.x > 0u ? ip.x - 1u : 0u, ip.y);\n"
      "    uint2 r = uint2(ip.x < mx.x ? ip.x + 1u : mx.x, ip.y);\n"
      "    uint2 u = uint2(ip.x, ip.y > 0u ? ip.y - 1u : 0u);\n"
      "    uint2 d = uint2(ip.x, ip.y < mx.y ? ip.y + 1u : mx.y);\n"
      "    float3 w3d = float3(0.2126f, 0.7152f, 0.0722f);\n"
      "    float lc = dot(src.read(ip).rgb, w3d);\n"
      "    float hp = lc - 0.25f * (dot(src.read(l).rgb, w3d) + dot(src.read(r).rgb, w3d) + dot(src.read(u).rgb, w3d) + dot(src.read(d).rgb, w3d));\n"
      "    dst.write(float4(hp, 0.0f, 0.0f, 0.0f), ip);\n"
      "}\n"
      "\n"
      "// A48: HDR-sichere RCAS-Kanalberechnung fuer px_rcas_detail / px_rcas_detail_read / px_rcas_a46.\n"
      "// Werte <=1: sc = max(max(mx4,e),1) = 1 -> Rechnung identisch zur bisherigen [0,1]-RCAS-Formel (hitMin/hitMax, lobe, rcpL, clamp 0..1 == saturate).\n"
      "// HDR >1: sc = lokales Maximum; alle fuenf Werte und mn4/mx4 werden mit 1/sc in [0,1] normiert; Lobe-Limits arbeiten dort;\n"
      "// Ergebnis resY auf [0,1] begrenzt und mit *sc zurueck skaliert -> Wertebereich [0, sc] linear erhalten, kein globales saturate, kein HDR-Clipping.\n"
      "inline float px_rcas_channel_a46(float e, float b, float d, float f, float h, float sharpEff) {\n"
      "    b = max(b, 0.0f); d = max(d, 0.0f); e = max(e, 0.0f); f = max(f, 0.0f); h = max(h, 0.0f);\n"
      "    float mn4 = min(min(b, d), min(f, h));\n"
      "    float mx4 = max(max(b, d), max(f, h));\n"
      "    float sc = max(max(mx4, e), 1.0f);\n"
      "    float isc = 1.0f / sc;\n"
      "    float bY = b * isc, dY = d * isc, eY = e * isc, fY = f * isc, hY = h * isc;\n"
      "    float mn4Y = mn4 * isc, mx4Y = mx4 * isc;\n"
      "    float hitMin = min(mn4Y, eY) / max(4.0f * mx4Y, 1e-6f);\n"
      "    float dMax = min(4.0f * mn4Y - 4.0f, -1e-6f);\n"
      "    float hitMax = (1.0f - max(mx4Y, eY)) / dMax;\n"
      "    float lobe = max(-hitMin, hitMax);\n"
      "    lobe = max(-0.1875f, min(lobe, 0.0f)) * sharpEff;\n"
      "    float rcpL = 1.0f / (4.0f * lobe + 1.0f);\n"
      "    float resY = (lobe * bY + lobe * dY + lobe * hY + lobe * fY + eY) * rcpL;\n"
      "    resY = clamp(resY, 0.0f, 1.0f);\n"
      "    return resY * sc;\n"
      "}\n"
      "// 6433 + 6526: Detail-Addition je RCAS-Tap (aus HP-Map) + unveraenderte RCAS-Loben (ein Panel-Pass statt drei).\n"
      "kernel void px_rcas_detail(texture2d<float, access::read> base [[texture(0)]],\n"
      "                          texture2d<float, access::sample> hpMap [[texture(1)]],\n"
      "                          texture2d<float, access::write> dst [[texture(2)]],\n"
      "                          texture2d<float, access::sample> gateMap [[texture(3)]],\n"
      "                          constant float &sharp [[buffer(0)]],\n"
      "                          constant uint2 &tsize [[buffer(1)]],\n"
      "                          constant float &strength [[buffer(2)]],\n"
      "                          constant float &floorAmt [[buffer(3)]],\n"
      "                          constant float2 &warp [[buffer(4)]],\n"
      "                          constant int &adaptDetail [[buffer(5)]],\n"
      "                          constant int &adaptRcas [[buffer(6)]],\n"
      "                          constant float &detFlatScale [[buffer(7)]],\n"
      "                          constant float &detEdgeScale [[buffer(8)]],\n"
      "                          constant float &rcasFlat [[buffer(9)]],\n"
      "                          constant float &rcasEdge [[buffer(10)]],\n"
      "                          constant float &gateLow [[buffer(11)]],\n"
      "                          constant float &gateHigh [[buffer(12)]],\n"
      "                          constant float &chromaMix [[buffer(13)]],\n"
      "                          constant int &spEnable [[buffer(14)]],\n"
      "                          constant float &spStrL [[buffer(15)]],\n"
      "                          constant float &spStrC [[buffer(16)]],\n"
      "                          constant float &spSigS [[buffer(17)]],\n"
      "                          constant float &spSigR [[buffer(18)]],\n"
      "                          constant int &nbrCorrEnable [[buffer(19)]],\n"
      "                          constant float &nbrBeta [[buffer(20)]],\n"
      "                          constant float &nbrSigmaR [[buffer(21)]],\n"
      "                          uint2 ip [[thread_position_in_grid]]) {\n"
      "    if (ip.x >= tsize.x || ip.y >= tsize.y) return;\n"
      "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
      "    float3 w3 = float3(0.2126f, 0.7152f, 0.0722f);\n"
      "    int2 p = int2(ip); int2 mx = int2(tsize) - 1;\n"
      "    const int2 offs[5] = { int2(0,-1), int2(-1,0), int2(0,0), int2(1,0), int2(0,1) };\n"
      "    float2 guv = (float2(ip) + 0.5) / float2(tsize);\n"
      "    float2 gpx = 1.0 / float2(tsize);\n"
      "    float4 gm = gateMap.sample(s, guv);\n"
      "    float gateL = smoothstep(gateLow, max(gateHigh, gateLow + 1e-6), gm.r);\n"
      "    float gateG = gateL;\n"
      "    if (chromaMix > 0.0) {\n"
      "        float c1 = gateMap.sample(s, clamp(guv + float2(gpx.x, 0.0), float2(0.0), float2(1.0))).g;\n"
      "        float c2 = gateMap.sample(s, clamp(guv - float2(gpx.x, 0.0), float2(0.0), float2(1.0))).g;\n"
      "        float c3 = gateMap.sample(s, clamp(guv + float2(0.0, gpx.y), float2(0.0), float2(1.0))).g;\n"
      "        float c4 = gateMap.sample(s, clamp(guv - float2(0.0, gpx.y), float2(0.0), float2(1.0))).g;\n"
      "        float cMax = max(gm.g, max(max(c1, c2), max(c3, c4)));\n"
      "        float chE = smoothstep(0.004, 0.020, cMax);\n"
      "        gateG = max(gateG, chromaMix * chE);\n"
      "    }\n"
      "    float sDet = (adaptDetail != 0) ? (detFlatScale + gateG * (detEdgeScale - detFlatScale)) : 1.0;\n"
      "    float3 eFilt = float3(0.0);\n"
      "    float3 base9[9];\n"
      "    int crossIdx[5] = { 1, 3, 4, 5, 7 };\n"
      "    if (spEnable != 0) {\n"
      "        float3 wgS = float3(0.2627, 0.6780, 0.0593);\n"
      "        float inv2s2 = 1.0 / (2.0 * max(spSigS, 0.25) * max(spSigS, 0.25));\n"
      "        float inv2r2 = 1.0 / (2.0 * max(spSigR, 1e-4) * max(spSigR, 1e-4));\n"
      "        int bi = 0;\n"
      "        for (int oy = -1; oy <= 1; oy++) {\n"
      "            for (int ox = -1; ox <= 1; ox++) {\n"
      "                int2 q = clamp(p + int2(ox, oy), int2(0), mx);\n"
      "                base9[bi] = base.read(uint2(q)).rgb;\n"
      "                bi++;\n"
      "            }\n"
      "        }\n"
      "        float3 c0 = base9[4]; float y0 = dot(c0, wgS);\n"
      "        float3 accS = float3(0.0); float wsumS = 0.0;\n"
      "        int wi = 0;\n"
      "        for (int oy = -1; oy <= 1; oy++) {\n"
      "            for (int ox = -1; ox <= 1; ox++) {\n"
      "                float3 cq = base9[wi]; wi++;\n"
      "                float yq = dot(cq, wgS); float dd = yq - y0;\n"
      "                float wgt = exp(-(float)(ox * ox + oy * oy) * inv2s2) * exp(-(dd * dd) * inv2r2);\n"
      "                accS += cq * wgt; wsumS += wgt;\n"
      "            }\n"
      "        }\n"
      "        float3 filtS = (wsumS > 1e-6) ? (accS / wsumS) : c0;\n"
      "        float yfS = dot(filtS, wgS);\n"
      "        float aLS = clamp(spStrL, 0.0, 1.0); float aCS = clamp(max(spStrL, spStrC), 0.0, 1.0);\n"
      "        float3 curCS = c0 - float3(y0); float3 filCS = filtS - float3(yfS);\n"
      "        eFilt = max(float3(y0 + (yfS - y0) * aLS) + curCS + (filCS - curCS) * aCS, float3(0.0));\n"
      "        if (nbrCorrEnable != 0) {\n"
      "            float invSrN = 1.0 / max(nbrSigmaR, 1e-4);\n"
      "            int nbrIdx[4] = { 1, 3, 5, 7 };\n"
      "            float3 deltaC = eFilt - c0;\n"
      "            for (int ni = 0; ni < 4; ni++) {\n"
      "                int biN = nbrIdx[ni];\n"
      "                float yn = dot(base9[biN], wgS);\n"
      "                float wn = clamp(exp(-fabs(yn - y0) * invSrN), 0.0, 1.0);\n"
      "                base9[biN] = max(base9[biN] + (nbrBeta * wn) * deltaC, float3(0.0));\n"
      "            }\n"
      "        }\n"
      "    }\n"
      "    float3 taps[5];\n"
      "    for (int ti = 0; ti < 5; ti++) {\n"
      "        int2 tp = clamp(p + offs[ti], int2(0), mx);\n"
      "        float3 h;\n"
      "        if (spEnable != 0) { h = (ti == 2) ? eFilt : base9[crossIdx[ti]]; } else { h = base.read(uint2(tp)).rgb; }\n"
      "        float2 tuv = (float2(tp) + 0.5f) / float2(tsize);\n"
      "        float2 auv = clamp(tuv + warp, abs(warp) * 0.5, 1.0 - abs(warp) * 0.5); // wie 6429\n"
      "        float hpRaw = hpMap.sample(s, auv).r;\n"
      "        float detail = hpRaw * strength;\n"
      "        float kept = sign(detail) * fmax(fabs(detail) - floorAmt, 0.0f);\n"
      "        kept *= sDet; // 6520 Struktur-Gate (Map): flach -> detFlatScale, Struktur -> detEdgeScale\n"
      "        float bd6434 = min(min((float)tp.x, (float)tp.y), min((float)(mx.x - tp.x), (float)(mx.y - tp.y)));\n"
      "        kept *= clamp(bd6434 / 32.0, 0.0, 1.0); // 6453 Fade 32px (eine Spatial-Kachel)\n"
      "        taps[ti] = clamp(h + kept, 0.0f, 8.0f);\n"
      "    }\n"
      "    float3 b = taps[0]; float3 d = taps[1]; float3 e = taps[2]; float3 f = taps[3]; float3 h = taps[4];\n"
      "    float bL = b.b * 0.5 + (b.r * 0.5 + b.g);\n"
      "    float dL = d.b * 0.5 + (d.r * 0.5 + d.g);\n"
      "    float eL = e.b * 0.5 + (e.r * 0.5 + e.g);\n"
      "    float fL = f.b * 0.5 + (f.r * 0.5 + f.g);\n"
      "    float hL = h.b * 0.5 + (h.r * 0.5 + h.g);\n"
      "    float mn4R = min(min(b.r, d.r), min(f.r, h.r));\n"
      "    float mn4G = min(min(b.g, d.g), min(f.g, h.g));\n"
      "    float mn4B = min(min(b.b, d.b), min(f.b, h.b));\n"
      "    float mx4R = max(max(b.r, d.r), max(f.r, h.r));\n"
      "    float mx4G = max(max(b.g, d.g), max(f.g, h.g));\n"
      "    float mx4B = max(max(b.b, d.b), max(f.b, h.b));\n"
      "    // A48: HDR-Sicherung bei unveraenderter GEMEINSAMER RGB-Lobe-Entscheidung. Pro Kanal Skala scC=max(max(mx4C,eC),1.0):\n"
      "    // Werte <=1 -> sc=1 -> hitMin/hitMax/lobeR/G/B/shared lobe/rcpL/Ergebnis exakt wie alte [0,1]-Formel; >1 -> lokales Maximum.\n"
      "    float scR = max(max(mx4R, e.r), 1.0f);\n"
      "    float scG = max(max(mx4G, e.g), 1.0f);\n"
      "    float scB = max(max(mx4B, e.b), 1.0f);\n"
      "    float mn4Yr = mn4R / scR, mx4Yr = mx4R / scR, eYr = e.r / scR;\n"
      "    float mn4Yg = mn4G / scG, mx4Yg = mx4G / scG, eYg = e.g / scG;\n"
      "    float mn4Yb = mn4B / scB, mx4Yb = mx4B / scB, eYb = e.b / scB;\n"
      "    float hitMinR = min(mn4Yr, eYr) / max(4.0f * mx4Yr, 1e-6f);\n"
      "    float hitMinG = min(mn4Yg, eYg) / max(4.0f * mx4Yg, 1e-6f);\n"
      "    float hitMinB = min(mn4Yb, eYb) / max(4.0f * mx4Yb, 1e-6f);\n"
      "    float dMaxR = min(4.0f * mn4Yr - 4.0f, -1e-6f);\n"
      "    float dMaxG = min(4.0f * mn4Yg - 4.0f, -1e-6f);\n"
      "    float dMaxB = min(4.0f * mn4Yb - 4.0f, -1e-6f);\n"
      "    float hitMaxR = (1.0f - max(mx4Yr, eYr)) / dMaxR;\n"
      "    float hitMaxG = (1.0f - max(mx4Yg, eYg)) / dMaxG;\n"
      "    float hitMaxB = (1.0f - max(mx4Yb, eYb)) / dMaxB;\n"
      "    float lobeR = max(-hitMinR, hitMaxR);\n"
      "    float lobeG = max(-hitMinG, hitMaxG);\n"
      "    float lobeB = max(-hitMinB, hitMaxB);\n"
      "    float sharpEff = (adaptRcas != 0) ? exp2(-(rcasFlat + gateG * (rcasEdge - rcasFlat))) : sharp;\n"
      "    float lobe = max(-0.1875f, min(max(max(lobeR, lobeG), lobeB), 0.0f)) * sharpEff; // EINE gemeinsame Lobe-Entscheidung (wie bisher)\n"
      "    float rcpL = 1.0f / (4.0f * lobe + 1.0f);\n"
      "    float3 bY = float3(b.r / scR, b.g / scG, b.b / scB);\n"
      "    float3 dY = float3(d.r / scR, d.g / scG, d.b / scB);\n"
      "    float3 eY = float3(e.r / scR, e.g / scG, e.b / scB);\n"
      "    float3 fY = float3(f.r / scR, f.g / scG, f.b / scB);\n"
      "    float3 hY = float3(h.r / scR, h.g / scG, h.b / scB);\n"
      "    float3 resY = (lobe * bY + lobe * dY + lobe * hY + lobe * fY + eY) * rcpL;\n"
      "    resY = clamp(resY, 0.0f, 1.0f); // Halo-/Overshoot-Schutz im lokalen normierten Bereich; entspricht linear [0, scC]\n"
      "    float3 res = resY * float3(scR, scG, scB);\n"
      "    dst.write(float4(max(res, float3(0.0f)), 1.0f), ip); // A48: HDR-erhaltend (kein globales saturate auf [0,1])\n"
      "}\n"
      "\n"
      "// A26: Fallback-Variante von px_rcas_detail fuer direkten hpMap-Texel-Read (R16F, tsize, warp={0,0}); Piper-Pfad nutzt weiter px_rcas_detail mit Bilinear-Sample.\n"
      "kernel void px_rcas_detail_read(texture2d<float, access::read> base [[texture(0)]],\n"
      "                          texture2d<float, access::read> hpMap [[texture(1)]],\n"
      "                          texture2d<float, access::write> dst [[texture(2)]],\n"
      "                          texture2d<float, access::sample> gateMap [[texture(3)]],\n"
      "                          constant float &sharp [[buffer(0)]],\n"
      "                          constant uint2 &tsize [[buffer(1)]],\n"
      "                          constant float &strength [[buffer(2)]],\n"
      "                          constant float &floorAmt [[buffer(3)]],\n"
      "                          constant float2 &warp [[buffer(4)]],\n"
      "                          constant int &adaptDetail [[buffer(5)]],\n"
      "                          constant int &adaptRcas [[buffer(6)]],\n"
      "                          constant float &detFlatScale [[buffer(7)]],\n"
      "                          constant float &detEdgeScale [[buffer(8)]],\n"
      "                          constant float &rcasFlat [[buffer(9)]],\n"
      "                          constant float &rcasEdge [[buffer(10)]],\n"
      "                          constant float &gateLow [[buffer(11)]],\n"
      "                          constant float &gateHigh [[buffer(12)]],\n"
      "                          constant float &chromaMix [[buffer(13)]],\n"
      "                          constant int &spEnable [[buffer(14)]],\n"
      "                          constant float &spStrL [[buffer(15)]],\n"
      "                          constant float &spStrC [[buffer(16)]],\n"
      "                          constant float &spSigS [[buffer(17)]],\n"
      "                          constant float &spSigR [[buffer(18)]],\n"
      "                          constant int &nbrCorrEnable [[buffer(19)]],\n"
      "                          constant float &nbrBeta [[buffer(20)]],\n"
      "                          constant float &nbrSigmaR [[buffer(21)]],\n"
      "                          uint2 ip [[thread_position_in_grid]]) {\n"
      "    if (ip.x >= tsize.x || ip.y >= tsize.y) return;\n"
      "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
      "    float3 w3 = float3(0.2126f, 0.7152f, 0.0722f);\n"
      "    int2 p = int2(ip); int2 mx = int2(tsize) - 1;\n"
      "    const int2 offs[5] = { int2(0,-1), int2(-1,0), int2(0,0), int2(1,0), int2(0,1) };\n"
      "    float2 guv = (float2(ip) + 0.5) / float2(tsize);\n"
      "    float2 gpx = 1.0 / float2(tsize);\n"
      "    float4 gm = gateMap.sample(s, guv);\n"
      "    float gateL = smoothstep(gateLow, max(gateHigh, gateLow + 1e-6), gm.r);\n"
      "    float gateG = gateL;\n"
      "    if (chromaMix > 0.0) {\n"
      "        float c1 = gateMap.sample(s, clamp(guv + float2(gpx.x, 0.0), float2(0.0), float2(1.0))).g;\n"
      "        float c2 = gateMap.sample(s, clamp(guv - float2(gpx.x, 0.0), float2(0.0), float2(1.0))).g;\n"
      "        float c3 = gateMap.sample(s, clamp(guv + float2(0.0, gpx.y), float2(0.0), float2(1.0))).g;\n"
      "        float c4 = gateMap.sample(s, clamp(guv - float2(0.0, gpx.y), float2(0.0), float2(1.0))).g;\n"
      "        float cMax = max(gm.g, max(max(c1, c2), max(c3, c4)));\n"
      "        float chE = smoothstep(0.004, 0.020, cMax);\n"
      "        gateG = max(gateG, chromaMix * chE);\n"
      "    }\n"
      "    float sDet = (adaptDetail != 0) ? (detFlatScale + gateG * (detEdgeScale - detFlatScale)) : 1.0;\n"
      "    float3 eFilt = float3(0.0);\n"
      "    float3 base9[9];\n"
      "    int crossIdx[5] = { 1, 3, 4, 5, 7 };\n"
      "    if (spEnable != 0) {\n"
      "        float3 wgS = float3(0.2627, 0.6780, 0.0593);\n"
      "        float inv2s2 = 1.0 / (2.0 * max(spSigS, 0.25) * max(spSigS, 0.25));\n"
      "        float inv2r2 = 1.0 / (2.0 * max(spSigR, 1e-4) * max(spSigR, 1e-4));\n"
      "        int bi = 0;\n"
      "        for (int oy = -1; oy <= 1; oy++) {\n"
      "            for (int ox = -1; ox <= 1; ox++) {\n"
      "                int2 q = clamp(p + int2(ox, oy), int2(0), mx);\n"
      "                base9[bi] = base.read(uint2(q)).rgb;\n"
      "                bi++;\n"
      "            }\n"
      "        }\n"
      "        float3 c0 = base9[4]; float y0 = dot(c0, wgS);\n"
      "        float3 accS = float3(0.0); float wsumS = 0.0;\n"
      "        int wi = 0;\n"
      "        for (int oy = -1; oy <= 1; oy++) {\n"
      "            for (int ox = -1; ox <= 1; ox++) {\n"
      "                float3 cq = base9[wi]; wi++;\n"
      "                float yq = dot(cq, wgS); float dd = yq - y0;\n"
      "                float wgt = exp(-(float)(ox * ox + oy * oy) * inv2s2) * exp(-(dd * dd) * inv2r2);\n"
      "                accS += cq * wgt; wsumS += wgt;\n"
      "            }\n"
      "        }\n"
      "        float3 filtS = (wsumS > 1e-6) ? (accS / wsumS) : c0;\n"
      "        float yfS = dot(filtS, wgS);\n"
      "        float aLS = clamp(spStrL, 0.0, 1.0); float aCS = clamp(max(spStrL, spStrC), 0.0, 1.0);\n"
      "        float3 curCS = c0 - float3(y0); float3 filCS = filtS - float3(yfS);\n"
      "        eFilt = max(float3(y0 + (yfS - y0) * aLS) + curCS + (filCS - curCS) * aCS, float3(0.0));\n"
      "        if (nbrCorrEnable != 0) {\n"
      "            float invSrN = 1.0 / max(nbrSigmaR, 1e-4);\n"
      "            int nbrIdx[4] = { 1, 3, 5, 7 };\n"
      "            float3 deltaC = eFilt - c0;\n"
      "            for (int ni = 0; ni < 4; ni++) {\n"
      "                int biN = nbrIdx[ni];\n"
      "                float yn = dot(base9[biN], wgS);\n"
      "                float wn = clamp(exp(-fabs(yn - y0) * invSrN), 0.0, 1.0);\n"
      "                base9[biN] = max(base9[biN] + (nbrBeta * wn) * deltaC, float3(0.0));\n"
      "            }\n"
      "        }\n"
      "    }\n"
      "    float3 taps[5];\n"
      "    for (int ti = 0; ti < 5; ti++) {\n"
      "        int2 tp = clamp(p + offs[ti], int2(0), mx);\n"
      "        float3 h;\n"
      "        if (spEnable != 0) { h = (ti == 2) ? eFilt : base9[crossIdx[ti]]; } else { h = base.read(uint2(tp)).rgb; }\n"
      "        // A26: hpMap ist im Fallback R16F mit tsize-Dimensionen und warp={0,0}; Bilinear-Sample am Texelzentrum == direkter Texel-Read.\n"
      "        float hpRaw = hpMap.read(uint2(tp)).r;\n"
      "        float detail = hpRaw * strength;\n"
      "        float kept = sign(detail) * fmax(fabs(detail) - floorAmt, 0.0f);\n"
      "        kept *= sDet; // 6520 Struktur-Gate (Map): flach -> detFlatScale, Struktur -> detEdgeScale\n"
      "        float bd6434 = min(min((float)tp.x, (float)tp.y), min((float)(mx.x - tp.x), (float)(mx.y - tp.y)));\n"
      "        kept *= clamp(bd6434 / 32.0, 0.0, 1.0); // 6453 Fade 32px (eine Spatial-Kachel)\n"
      "        taps[ti] = clamp(h + kept, 0.0f, 8.0f);\n"
      "    }\n"
      "    float3 b = taps[0]; float3 d = taps[1]; float3 e = taps[2]; float3 f = taps[3]; float3 h = taps[4];\n"
      "    float bL = b.b * 0.5 + (b.r * 0.5 + b.g);\n"
      "    float dL = d.b * 0.5 + (d.r * 0.5 + d.g);\n"
      "    float eL = e.b * 0.5 + (e.r * 0.5 + e.g);\n"
      "    float fL = f.b * 0.5 + (f.r * 0.5 + f.g);\n"
      "    float hL = h.b * 0.5 + (h.r * 0.5 + h.g);\n"
      "    float mn4R = min(min(b.r, d.r), min(f.r, h.r));\n"
      "    float mn4G = min(min(b.g, d.g), min(f.g, h.g));\n"
      "    float mn4B = min(min(b.b, d.b), min(f.b, h.b));\n"
      "    float mx4R = max(max(b.r, d.r), max(f.r, h.r));\n"
      "    float mx4G = max(max(b.g, d.g), max(f.g, h.g));\n"
      "    float mx4B = max(max(b.b, d.b), max(f.b, h.b));\n"
      "    // A48: HDR-Sicherung bei unveraenderter GEMEINSAMER RGB-Lobe-Entscheidung. Pro Kanal Skala scC=max(max(mx4C,eC),1.0):\n"
      "    // Werte <=1 -> sc=1 -> hitMin/hitMax/lobeR/G/B/shared lobe/rcpL/Ergebnis exakt wie alte [0,1]-Formel; >1 -> lokales Maximum.\n"
      "    float scR = max(max(mx4R, e.r), 1.0f);\n"
      "    float scG = max(max(mx4G, e.g), 1.0f);\n"
      "    float scB = max(max(mx4B, e.b), 1.0f);\n"
      "    float mn4Yr = mn4R / scR, mx4Yr = mx4R / scR, eYr = e.r / scR;\n"
      "    float mn4Yg = mn4G / scG, mx4Yg = mx4G / scG, eYg = e.g / scG;\n"
      "    float mn4Yb = mn4B / scB, mx4Yb = mx4B / scB, eYb = e.b / scB;\n"
      "    float hitMinR = min(mn4Yr, eYr) / max(4.0f * mx4Yr, 1e-6f);\n"
      "    float hitMinG = min(mn4Yg, eYg) / max(4.0f * mx4Yg, 1e-6f);\n"
      "    float hitMinB = min(mn4Yb, eYb) / max(4.0f * mx4Yb, 1e-6f);\n"
      "    float dMaxR = min(4.0f * mn4Yr - 4.0f, -1e-6f);\n"
      "    float dMaxG = min(4.0f * mn4Yg - 4.0f, -1e-6f);\n"
      "    float dMaxB = min(4.0f * mn4Yb - 4.0f, -1e-6f);\n"
      "    float hitMaxR = (1.0f - max(mx4Yr, eYr)) / dMaxR;\n"
      "    float hitMaxG = (1.0f - max(mx4Yg, eYg)) / dMaxG;\n"
      "    float hitMaxB = (1.0f - max(mx4Yb, eYb)) / dMaxB;\n"
      "    float lobeR = max(-hitMinR, hitMaxR);\n"
      "    float lobeG = max(-hitMinG, hitMaxG);\n"
      "    float lobeB = max(-hitMinB, hitMaxB);\n"
      "    float sharpEff = (adaptRcas != 0) ? exp2(-(rcasFlat + gateG * (rcasEdge - rcasFlat))) : sharp;\n"
      "    float lobe = max(-0.1875f, min(max(max(lobeR, lobeG), lobeB), 0.0f)) * sharpEff; // EINE gemeinsame Lobe-Entscheidung (wie bisher)\n"
      "    float rcpL = 1.0f / (4.0f * lobe + 1.0f);\n"
      "    float3 bY = float3(b.r / scR, b.g / scG, b.b / scB);\n"
      "    float3 dY = float3(d.r / scR, d.g / scG, d.b / scB);\n"
      "    float3 eY = float3(e.r / scR, e.g / scG, e.b / scB);\n"
      "    float3 fY = float3(f.r / scR, f.g / scG, f.b / scB);\n"
      "    float3 hY = float3(h.r / scR, h.g / scG, h.b / scB);\n"
      "    float3 resY = (lobe * bY + lobe * dY + lobe * hY + lobe * fY + eY) * rcpL;\n"
      "    resY = clamp(resY, 0.0f, 1.0f); // Halo-/Overshoot-Schutz im lokalen normierten Bereich; entspricht linear [0, scC]\n"
      "    float3 res = resY * float3(scR, scG, scB);\n"
      "    dst.write(float4(max(res, float3(0.0f)), 1.0f), ip); // A48: HDR-erhaltend (kein globales saturate auf [0,1])\n"
      "}\n"
      "\n"
     "kernel void px_rcas(texture2d<float, access::read> src [[texture(0)]],\n"
     "                    texture2d<float, access::write> dst [[texture(1)]],\n"
     "                    constant float &sharp [[buffer(0)]],\n"
     "                    constant uint2 &size [[buffer(1)]],\n"
     "                    uint2 ip [[thread_position_in_grid]]) {\n"
     "    if (ip.x >= size.x || ip.y >= size.y) return;\n"
     "    int2 p = int2(ip);\n"
     "    int2 mx = int2(size) - 1;\n"
     "    float3 b = src.read(uint2(clamp(p + int2(0, -1), int2(0), mx))).rgb;\n"
     "    float3 d = src.read(uint2(clamp(p + int2(-1, 0), int2(0), mx))).rgb;\n"
     "    float3 e = src.read(uint2(p)).rgb;\n"
     "    float3 f = src.read(uint2(clamp(p + int2(1, 0), int2(0), mx))).rgb;\n"
     "    float3 h = src.read(uint2(clamp(p + int2(0, 1), int2(0), mx))).rgb;\n"
     "    float bL = b.b * 0.5 + (b.r * 0.5 + b.g);\n"
     "    float dL = d.b * 0.5 + (d.r * 0.5 + d.g);\n"
     "    float eL = e.b * 0.5 + (e.r * 0.5 + e.g);\n"
     "    float fL = f.b * 0.5 + (f.r * 0.5 + f.g);\n"
     "    float hL = h.b * 0.5 + (h.r * 0.5 + h.g);\n"
     "    float mn4R = min(min(b.r, d.r), min(f.r, h.r));\n"
     "    float mn4G = min(min(b.g, d.g), min(f.g, h.g));\n"
     "    float mn4B = min(min(b.b, d.b), min(f.b, h.b));\n"
     "    float mx4R = max(max(b.r, d.r), max(f.r, h.r));\n"
     "    float mx4G = max(max(b.g, d.g), max(f.g, h.g));\n"
     "    float mx4B = max(max(b.b, d.b), max(f.b, h.b));\n"
     "    float hitMinR = min(mn4R, e.r) / max(4.0 * mx4R, 1e-6);\n"
     "    float hitMinG = min(mn4G, e.g) / max(4.0 * mx4G, 1e-6);\n"
     "    float hitMinB = min(mn4B, e.b) / max(4.0 * mx4B, 1e-6);\n"
     "    float dMaxR = min(4.0 * mn4R - 4.0, -1e-6);\n"
     "    float dMaxG = min(4.0 * mn4G - 4.0, -1e-6);\n"
     "    float dMaxB = min(4.0 * mn4B - 4.0, -1e-6);\n"
     "    float hitMaxR = (1.0 - max(mx4R, e.r)) / dMaxR;\n"
     "    float hitMaxG = (1.0 - max(mx4G, e.g)) / dMaxG;\n"
     "    float hitMaxB = (1.0 - max(mx4B, e.b)) / dMaxB;\n"
     "    float lobeR = max(-hitMinR, hitMaxR);\n"
     "    float lobeG = max(-hitMinG, hitMaxG);\n"
     "    float lobeB = max(-hitMinB, hitMaxB);\n"
     "    float lobe = max(-0.1875, min(max(max(lobeR, lobeG), lobeB), 0.0)) * sharp;\n"
     "    float rcpL = 1.0 / (4.0 * lobe + 1.0);\n"
     "    float3 res = (lobe * b + lobe * d + lobe * h + lobe * f + e) * rcpL;\n"
     "    dst.write(float4(saturate(res), 1.0), ip);\n"
     "}\n"
     "\n"
      "kernel void px_rcas_a46(texture2d<float, access::read> base [[texture(0)]],\n"
      "                         texture2d<float, access::write> dst [[texture(1)]],\n"
      "                         texture2d<float, access::sample> gateMap [[texture(2)]],\n"
      "                         constant float &sharp [[buffer(0)]],\n"
      "                         constant uint2 &tsize [[buffer(1)]],\n"
      "                         constant int &adaptRcas [[buffer(2)]],\n"
      "                         constant float &rcasFlat [[buffer(3)]],\n"
      "                         constant float &rcasEdge [[buffer(4)]],\n"
      "                         constant float &gateLow [[buffer(5)]],\n"
      "                         constant float &gateHigh [[buffer(6)]],\n"
      "                         constant float &chromaMix [[buffer(7)]],\n"
      "                         uint2 ip [[thread_position_in_grid]]) {\n"
      "    if (ip.x >= tsize.x || ip.y >= tsize.y) return;\n"
      "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
      "    int2 p = int2(ip); int2 mx = int2(tsize) - 1;\n"
      "    float2 guv = (float2(ip) + 0.5) / float2(tsize);\n"
      "    float2 gpx = 1.0 / float2(tsize);\n"
      "    float4 gm = gateMap.sample(s, guv);\n"
      "    float gateL = smoothstep(gateLow, max(gateHigh, gateLow + 1e-6), gm.r);\n"
      "    float gateG = gateL;\n"
      "    if (chromaMix > 0.0) {\n"
      "        float c1 = gateMap.sample(s, clamp(guv + float2(gpx.x, 0.0), float2(0.0), float2(1.0))).g;\n"
      "        float c2 = gateMap.sample(s, clamp(guv - float2(gpx.x, 0.0), float2(0.0), float2(1.0))).g;\n"
      "        float c3 = gateMap.sample(s, clamp(guv + float2(0.0, gpx.y), float2(0.0), float2(1.0))).g;\n"
      "        float c4 = gateMap.sample(s, clamp(guv - float2(0.0, gpx.y), float2(0.0), float2(1.0))).g;\n"
      "        float cMax = max(gm.g, max(max(c1, c2), max(c3, c4)));\n"
      "        float chE = smoothstep(0.004, 0.020, cMax);\n"
      "        gateG = max(gateG, chromaMix * chE);\n"
      "    }\n"
      "    float sharpEff = (adaptRcas != 0) ? exp2(-(rcasFlat + gateG * (rcasEdge - rcasFlat))) : sharp;\n"
      "    float3 cb = base.read(uint2(clamp(p + int2(0, -1), int2(0), mx))).rgb;\n"
      "    float3 cd = base.read(uint2(clamp(p + int2(-1, 0), int2(0), mx))).rgb;\n"
      "    float3 ce = base.read(uint2(p)).rgb;\n"
      "    float3 cf = base.read(uint2(clamp(p + int2(1, 0), int2(0), mx))).rgb;\n"
      "    float3 ch = base.read(uint2(clamp(p + int2(0, 1), int2(0), mx))).rgb;\n"
      "    float3 res;\n"
      "    res.r = px_rcas_channel_a46(ce.r, cb.r, cd.r, cf.r, ch.r, sharpEff);\n"
      "    res.g = px_rcas_channel_a46(ce.g, cb.g, cd.g, cf.g, ch.g, sharpEff);\n"
      "    res.b = px_rcas_channel_a46(ce.b, cb.b, cd.b, cf.b, ch.b, sharpEff);\n"
      "    dst.write(float4(max(res, float3(0.0f)), 1.0f), ip); // HDR-erhaltend: kein saturate auf [0,1]\n"
      "}\n"
     "inline float px_hash(uint2 p) {\n"
     "    return fract(sin(dot(float2(p), float2(12.9898, 78.233))) * 43758.5453);\n"
     "}\n"
     "\n"
     "kernel void px_store_bgra(texture2d<float, access::read> src [[texture(0)]],\n"
     "                          texture2d<float, access::write> dst [[texture(1)]],\n"
     "                          constant uint2 &size [[buffer(0)]],\n"
     "                          constant float &wbR [[buffer(1)]], // 6462\n"
     "                          constant float &wbB [[buffer(2)]], // 6462\n"
     "                          uint2 ip [[thread_position_in_grid]]) {\n"
     "    if (ip.x >= size.x || ip.y >= size.y) return;\n"
     "    int cx6449 = clamp((int)ip.x, 12, (int)size.x - 13); float xw6449 = 1.0; if (ip.x < 12u) xw6449 = (float)ip.x / 12.0; else if (ip.x > size.x - 13u) xw6449 = (float)(size.x - 1u - ip.x) / 12.0; float4 c = mix(src.read(uint2(cx6449, ip.y)), src.read(ip), xw6449); // 6449 X-Blend-Rampe // 6444 Y eigene Texel, X-Replikation bleibt // 6443 Y-Blend-Rampe // 6442 Y-Spiegelung // 6436 Rand-Replikation\n"
     // 6319: kein synthetisches Korn mehr im Store.
     "    { float3 _ys = c.rgb; float3 _wb = c.rgb * float3(wbR, 1.0, wbB); float3 _o = _wb * (dot(_ys, float3(0.2627, 0.6780, 0.0593)) / max(dot(_wb, float3(0.2627, 0.6780, 0.0593)), 1e-6)); dst.write(float4(saturate(_o), 1.0), ip); } // 6463 lum-neutral\n"
     "}\n"
     "\n"
     "kernel void px_store_p010(texture2d<float, access::read> src [[texture(0)]],\n"
     "                          texture2d<float, access::write> dstY [[texture(1)]],\n"
     "                          texture2d<float, access::write> dstC [[texture(2)]],\n"
     "                          constant uint2 &size [[buffer(0)]],\n"
     "                          constant float &wbR [[buffer(1)]], // 6462\n"
     "                          constant float &wbB [[buffer(2)]], // 6462\n"
     "                          uint2 ip [[thread_position_in_grid]]) {\n"
     "    if (ip.x >= size.x || ip.y >= size.y) return;\n"
     "    int cx6449 = clamp((int)ip.x, 12, (int)size.x - 13); float xw6449 = 1.0; if (ip.x < 12u) xw6449 = (float)ip.x / 12.0; else if (ip.x > size.x - 13u) xw6449 = (float)(size.x - 1u - ip.x) / 12.0; float3 rgb = mix(src.read(uint2(cx6449, ip.y)).rgb, src.read(ip).rgb, xw6449); // 6449 X-Blend-Rampe // 6444 Y eigene Texel // 6443 Y-Blend-Rampe // 6442 Y-Spiegelung // 6436 Rand-Replikation\n"
     "    { float3 _ys = rgb; float3 _wb = rgb * float3(wbR, 1.0, wbB); rgb = _wb * (dot(_ys, float3(0.2627, 0.6780, 0.0593)) / max(dot(_wb, float3(0.2627, 0.6780, 0.0593)), 1e-6)); } // 6463 lum-neutral (Nicht-Lin)\n"
     "    float y = 0.2627 * rgb.r + 0.6780 * rgb.g + 0.0593 * rgb.b;\n"
     // 6319: kein Dither-Rauschen mehr im 10-Bit-Store.
     "    float y10 = clamp(64.0 + 876.0 * y, 64.0, 940.0);\n"
     "    dstY.write(float4(y10 / 1023.0, 0.0, 0.0, 1.0), ip);\n"
     "    if ((ip.x & 1u) == 0u && (ip.y & 1u) == 0u) {\n"
     "        int2 mx = int2(size) - 1;\n"
     "        int2 p = int2(clamp((int)ip.x, 12, mx.x - 12), (int)ip.y); // 6444 Y eigene Texel (Chroma) // 6443 Chroma hart (subsampelt) // 6442 Y-Spiegelung (Chroma) // 6436 Rand-Replikation (Chroma)\n"
     "        float3 a = src.read(uint2(p)).rgb;\n"
     "        float3 c = src.read(uint2(clamp(p + int2(1, 0), int2(0), mx))).rgb;\n"
     "        float3 d = src.read(uint2(clamp(p + int2(0, 1), int2(0), mx))).rgb;\n"
     "        float3 e = src.read(uint2(clamp(p + int2(1, 1), int2(0), mx))).rgb;\n"
     "        float3 avg = (a + c + d + e) * 0.25;\n"
     "        float yy = 0.2627 * avg.r + 0.6780 * avg.g + 0.0593 * avg.b;\n"
     "        float cb = (avg.b - yy) / 1.8814;\n"
     "        float cr = (avg.r - yy) / 1.4746;\n"
     "        float c10b = clamp(512.0 + 896.0 * cb, 64.0, 960.0);\n"
     "        float c10r = clamp(512.0 + 896.0 * cr, 64.0, 960.0);\n"
     "        dstC.write(float4(c10b / 1023.0, c10r / 1023.0, 0.0, 1.0), uint2(ip.x / 2u, ip.y / 2u));\n"
     "    }\n"
     "}\n"
     "\n"
     "kernel void px_denoise(texture2d<float, access::sample> src [[texture(0)]],\n"
     "                       texture2d<float, access::write> dst [[texture(1)]],\n"
     "                       constant uint2 &size [[buffer(0)]],\n"
     "                       constant float &amt [[buffer(1)]],\n"
     "                       constant float &dlo [[buffer(2)]],\n"
     "                       constant float &dhi [[buffer(3)]],\n"
     "                       constant int &hdrMode [[buffer(4)]],\n"
     "                       uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(size);\n"
     "    float2 pt = 1.0 / float2(size);\n"
     "    float3 c = src.sample(s, uv).rgb;\n"
     "    float3 t = src.sample(s, uv + float2( 0.5,  0.5) * pt).rgb\n"
     "             + src.sample(s, uv + float2(-0.5,  0.5) * pt).rgb\n"
     "             + src.sample(s, uv + float2( 0.5, -0.5) * pt).rgb\n"
     "             + src.sample(s, uv + float2(-0.5, -0.5) * pt).rgb;\n"
     "    float3 filt = t * 0.25;\n"
     "    float l = dot(c, float3(0.2126, 0.7152, 0.0722));\n"
     "    float fl = dot(filt, float3(0.2126, 0.7152, 0.0722));\n"
     "    float flatness; // A51: HDR-Flatness in PQ-Domaene (perzeptuell), SDR unveraendert linear\n"
     "    if (hdrMode != 0) {\n"
     "        float nl = px_pq_oetf(l);\n"
     "        float nf = px_pq_oetf(fl);\n"
     "        flatness = 1.0 - smoothstep(1.0 / 876.0, 4.0 / 876.0, abs(nl - nf)); // A51: PQ-Codeabstand-Heuristik (an 10-Bit-P010-Limited 64..940 angelehnt, keine exakte Y'-Rekonstruktion)\n"
     "    } else {\n"
     "        flatness = 1.0 - smoothstep(dlo, dhi, abs(l - fl));\n"
     "    }\n"
     "    float outl = mix(l, fl, amt * flatness);\n"
     "    dst.write(float4(max(c + (outl - l), 0.0), 1.0), gid); // A49: HDR-sicher (kein oberes Clamp auf 1.0 = 1000 nits)\n"
     "}\n"
     "\n"
     "// 6276: bilateraler Reiniger gegen Moskito-Rauschen/Blockkanten.\n"
     "// Kanten bleiben stehen, weil nur Nachbarn mit aehnlicher Luma mischen.\n"
     "kernel void px_clean(texture2d<float, access::read> src [[texture(0)]],\n"
     "                      texture2d<float, access::write> dst [[texture(1)]],\n"
     "                      constant uint2 &size [[buffer(0)]],\n"
     "                      constant float &strength [[buffer(1)]],\n"
     "                      uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    int2 p = int2(gid);\n"
     "    int2 mx = int2(size) - 1;\n"
     "    float3 c = src.read(uint2(p)).rgb;\n"
     "    float lc = dot(c, float3(0.2126, 0.7152, 0.0722));\n"
     "    float3 sum = float3(0.0);\n"
     "    float wsum = 0.0;\n"
     "    for (int dy = -1; dy <= 1; dy++) {\n"
     "        for (int dx = -1; dx <= 1; dx++) {\n"
     "            int2 q = clamp(p + int2(dx, dy), int2(0), mx);\n"
     "            float3 s = src.read(uint2(q)).rgb;\n"
     "            float ls = dot(s, float3(0.2126, 0.7152, 0.0722));\n"
     "            float d = ls - lc;\n"
     "            float w = exp(-(d * d) / 0.0018f);\n"
     "            sum += s * w;\n"
     "            wsum += w;\n"
     "        }\n"
     "    }\n"
     "    float3 o = mix(c, sum / max(wsum, 1e-4f), strength);\n"
     "    dst.write(float4(o, 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6291: AMD Contrast Adaptive Sharpening (CAS) auf 1080p. Billig,\n"
     "// kantenadaptiv, keine globalen Halos.\n"
     "kernel void px_cas(texture2d<float, access::read> src [[texture(0)]],\n"
     "                   texture2d<float, access::write> dst [[texture(1)]],\n"
     "                   constant uint2 &size [[buffer(0)]],\n"
     "                   constant float &sharp [[buffer(1)]],\n"
     "                   constant int &lumaOnly [[buffer(2)]],\n"
     "                   uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    int2 p = int2(gid); int2 mx = int2(size) - 1;\n"
     "    float3 c = src.read(uint2(p)).rgb;\n"
     "    float3 n = src.read(uint2(clamp(p + int2(0, -1), int2(0), mx))).rgb;\n"
     "    float3 e = src.read(uint2(clamp(p + int2(1, 0), int2(0), mx))).rgb;\n"
     "    float3 s = src.read(uint2(clamp(p + int2(0, 1), int2(0), mx))).rgb;\n"
     "    float3 w = src.read(uint2(clamp(p + int2(-1, 0), int2(0), mx))).rgb;\n"
     "    float3 w3 = float3(0.2126f, 0.7152f, 0.0722f);\n"
     "    float3 outc;\n"
     "    if (lumaOnly != 0) {\n"
     "        // 6309: nur Luma schaerfen -> keine Farbsaeume an 4:2:0-Kanten.\n"
     "        float lc = dot(c, w3), ln = dot(n, w3), le = dot(e, w3);\n"
     "        float ls = dot(s, w3), lw = dot(w, w3);\n"
     "        float mn = min(min(min(ln, le), min(ls, lw)), lc);\n"
     "        float mxv = max(max(max(ln, le), max(ls, lw)), lc);\n"
     "        float amp = sqrt(saturate(min(mn, 1.0f - mxv) / max(mxv, 1e-4f)));\n"
     "        float gate = smoothstep(0.02f, 0.18f, lc) * (1.0f - smoothstep(0.72f, 0.98f, lc));\n"
     "        float wgt = -amp * (sharp * gate * 0.25f);\n"
     "        float lout = (lc + (ln + le + ls + lw) * wgt) / (1.0f + 4.0f * wgt);\n"
     "        outc = c + float3(lout - lc);\n"
     "    } else {\n"
     "        // Bewaehrter Pfad: pro Kanal (Stand 6291-6308).\n"
     "        float3 mn = min(min(min(n, e), min(s, w)), c);\n"
     "        float3 mxv = max(max(max(n, e), max(s, w)), c);\n"
     "        float3 amp = sqrt(saturate(min(mn, 1.0f - mxv) / max(mxv, 1e-4f)));\n"
     "        float lum = dot(c, w3);\n"
     "        float gate = smoothstep(0.02f, 0.18f, lum) * (1.0f - smoothstep(0.72f, 0.98f, lum));\n"
     "        float3 wgt = -amp * (sharp * gate * 0.25f);\n"
     "        outc = (c + (n + e + s + w) * wgt) / (1.0f + 4.0f * wgt);\n"
     "    }\n"
     "    dst.write(float4(clamp(outc, 0.0f, 1.0f), 1.0f), gid);\n"
     "}\n"
     "\n"
     "// 6314: Klarheit (Lokalkontrast, 5x5). Nur Luma, Amplitude begrenzt;\n"
     "// gibt dem Bild Tiefe, ohne Kanten zu uebersch?rfen oder Farbe zu kippen.\n"
     "kernel void px_clarity_metal(texture2d<float, access::read> src [[texture(0)]],\n"
     "                       texture2d<float, access::write> dst [[texture(1)]],\n"
     "                       constant uint2 &size [[buffer(0)]],\n"
     "                       constant float &amount [[buffer(1)]],\n"
     "                       uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    int2 p = int2(gid); int2 mx = int2(size) - 1;\n"
     "    float3 c = src.read(uint2(p)).rgb;\n"
     "    float3 w3 = float3(0.2126f, 0.7152f, 0.0722f);\n"
     "    float lc = dot(c, w3);\n"
     "    float sum = 0.0f;\n"
     "    for (int dy = -2; dy <= 2; dy++) {\n"
     "        for (int dx = -2; dx <= 2; dx++) {\n"
     "            float3 t = src.read(uint2(clamp(p + int2(dx, dy), int2(0), mx))).rgb;\n"
     "            sum += dot(t, w3);\n"
     "        }\n"
     "    }\n"
     "    float avg = sum * (1.0f / 25.0f);\n"
     "    // Schatten und Spitzlichter nicht anheben (Rauschen/Klipping).\n"
     "    float g = smoothstep(0.04f, 0.14f, lc) * (1.0f - smoothstep(0.82f, 0.97f, lc));\n"
     "    float delta = clamp((lc - avg) * amount * g, -0.12f, 0.12f);\n"
     "    dst.write(float4(clamp(c + float3(delta), 0.0f, 1.0f), 1.0f), gid);\n"
     "}\n"
     "\n"
"// 6290: kantenadaptives Sharpening. Flache Flaechen und Rauschen\n"
     "// bleiben unangetastet; nur echte Konturen werden nachgeschaerft.\n"
     "kernel void px_adaptive(texture2d<float, access::read> src [[texture(0)]],\n"
     "                        texture2d<float, access::write> dst [[texture(1)]],\n"
     "                        constant uint2 &size [[buffer(0)]],\n"
     "                        constant float &strength [[buffer(1)]],\n"
     "                        uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    int2 p = int2(gid); int2 mx = int2(size) - 1;\n"
     "    float3 c = src.read(uint2(p)).rgb;\n"
     "    float3 u = src.read(uint2(clamp(p + int2(0, -1), int2(0), mx))).rgb;\n"
     "    float3 d = src.read(uint2(clamp(p + int2(0, 1), int2(0), mx))).rgb;\n"
     "    float3 l = src.read(uint2(clamp(p + int2(-1, 0), int2(0), mx))).rgb;\n"
     "    float3 r = src.read(uint2(clamp(p + int2(1, 0), int2(0), mx))).rgb;\n"
     "    float3 w3 = float3(0.2126f, 0.7152f, 0.0722f);\n"
     "    float lc = dot(c, w3);\n"
     "    float grad = fabs(dot(l, w3) - dot(r, w3)) + fabs(dot(u, w3) - dot(d, w3));\n"
     "    float gate = smoothstep(0.020f, 0.120f, grad);\n"
     "    float3 blur = (c * 4.0f + u + d + l + r) / 8.0f;\n"
     "    float3 outc = c + (c - blur) * (strength * gate);\n"
     "    dst.write(float4(clamp(outc, 0.0f, 1.0f), 1.0f), gid);\n"
     "}\n"
     "\n"
     "// 6289: leichter Deblocker an 8x8-Codec-Kanten. Nur wenn der Sprung\n"
     "// klein ist (Blockkante), echte Motivkanten bleiben unangetastet.\n"
     "kernel void px_deblock(texture2d<float, access::read> src [[texture(0)]],\n"
     "                       texture2d<float, access::write> dst [[texture(1)]],\n"
     "                       constant uint2 &size [[buffer(0)]],\n"
     "                       constant float &strength [[buffer(1)]],\n"
     "                       uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    float3 c = src.read(gid).rgb;\n"
     "    float lc = dot(c, float3(0.2126, 0.7152, 0.0722));\n"
     "    float3 sum = c;\n"
     "    float n = 1.0;\n"
     "    int2 p = int2(gid);\n"
     "    int2 mx = int2(size) - 1;\n"
     "    if ((p.x % 8) == 0) {\n"
     "        float3 s = src.read(uint2(clamp(p + int2(-1, 0), int2(0), mx))).rgb;\n"
     "        if (fabs(dot(s, float3(0.2126, 0.7152, 0.0722)) - lc) < 0.06f) { sum += s; n += 1.0; }\n"
     "    }\n"
     "    if ((p.x % 8) == 7) {\n"
     "        float3 s = src.read(uint2(clamp(p + int2(1, 0), int2(0), mx))).rgb;\n"
     "        if (fabs(dot(s, float3(0.2126, 0.7152, 0.0722)) - lc) < 0.06f) { sum += s; n += 1.0; }\n"
     "    }\n"
     "    if ((p.y % 8) == 0) {\n"
     "        float3 s = src.read(uint2(clamp(p + int2(0, -1), int2(0), mx))).rgb;\n"
     "        if (fabs(dot(s, float3(0.2126, 0.7152, 0.0722)) - lc) < 0.06f) { sum += s; n += 1.0; }\n"
     "    }\n"
     "    if ((p.y % 8) == 7) {\n"
     "        float3 s = src.read(uint2(clamp(p + int2(0, 1), int2(0), mx))).rgb;\n"
     "        if (fabs(dot(s, float3(0.2126, 0.7152, 0.0722)) - lc) < 0.06f) { sum += s; n += 1.0; }\n"
     "    }\n"
     "    dst.write(float4(mix(c, sum / n, strength), 1.0), gid);\n"
     "}\n"
     "\n"
     "// 6281: bewegungsadaptives temporales Denoise. Bei ruhigen Pixeln wird\n"
     "// mit dem vorherigen Frame gemittelt (Rauschen sinkt), bei Bewegung nicht.\n"
     "kernel void px_tdenoise(texture2d<float, access::read> cur [[texture(0)]],\n"
     "                        texture2d<float, access::read> hist [[texture(1)]],\n"
     "                        texture2d<float, access::write> dst [[texture(2)]],\n"
     "                        constant uint2 &size [[buffer(0)]],\n"
     "                        constant float &strength [[buffer(1)]],\n"
     "                        constant int &valid [[buffer(2)]],\n"
     "                        uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    float3 c = cur.read(gid).rgb;\n"
     "    if (valid == 0) { dst.write(float4(c, 1.0), gid); return; }\n"
     "    float3 h = hist.read(gid).rgb;\n"
     "    float lc = dot(c, float3(0.2126, 0.7152, 0.0722));\n"
     "    float lh = dot(h, float3(0.2126, 0.7152, 0.0722));\n"
     "    float d = lc - lh;\n"
     "    float w = strength * exp(-(d * d) / 0.0015f);\n"
     "    float3 o = mix(c, h, w);\n"
     "    dst.write(float4(o, 1.0), gid);\n"
     "}\n"
     "\n"
     "// IQ-014 Exp1: motion-compensated temporal denoise (pref-gated, default off).\n"
     "// Flow kernel: 480x272 grid, block search +-4 grid px, 3x3 SA D taps.\n"
     "// flowOut.xy = histPos-curPos in flow-grid px, z = confidence from best SAD.\n"
     "kernel void px_tdflow(texture2d<float, access::sample> cur [[texture(0)]],\n"
     "                      texture2d<float, access::sample> hist [[texture(1)]],\n"
     "                      texture2d<float, access::write> flowOut [[texture(2)]],\n"
     "                      constant uint2 &srcSize [[buffer(0)]],\n"
     "                      constant uint2 &flowSize [[buffer(1)]],\n"
     "                      uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= flowSize.x || gid.y >= flowSize.y) return;\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 scale = float2(srcSize) / float2(flowSize);\n"
     "    float2 base = (float2(gid) + 0.5) * scale;\n"
     "    float2 uvC = base / float2(srcSize);\n"
     "    float lc0 = dot(cur.sample(s, uvC).rgb, float3(0.2627, 0.6780, 0.0593));\n"
     "    float best = 1e9; int2 bd = int2(0);\n"
     "    for (int dy = -4; dy <= 4; dy++) {\n"
     "        for (int dx = -4; dx <= 4; dx++) {\n"
     "            float2 off = float2(dx, dy) * scale;\n"
     "            float sad = 0.0;\n"
     "            for (int ty = -1; ty <= 1; ty++) {\n"
     "                for (int tx = -1; tx <= 1; tx++) {\n"
     "                    float2 uvH = (base + off + float2(tx, ty) * scale) / float2(srcSize);\n"
     "                    float2 uvC2 = (base + float2(tx, ty) * scale) / float2(srcSize);\n"
     "                    float lh = dot(hist.sample(s, uvH).rgb, float3(0.2627, 0.6780, 0.0593));\n"
     "                    float lc = dot(cur.sample(s, uvC2).rgb, float3(0.2627, 0.6780, 0.0593));\n"
     "                    sad += abs(lh - lc);\n"
     "                }\n"
     "            }\n"
     "            sad /= 9.0;\n"
     "            if (sad < best) { best = sad; bd = int2(dx, dy); }\n"
     "        }\n"
     "    }\n"
     "    float conf = clamp(1.0 - best / 0.04, 0.0, 1.0);\n"
     "    flowOut.write(float4(float(bd.x), float(bd.y), conf, 1.0), gid);\n"
     "}\n"
     "\n"
     "// IQ-014 Exp1: warped history blend. Warped hist sampled at gid + flow*scale;\n"
     "// photo gate on linear luma diff, confidence from flow kernel, weight capped 0.25.\n"
     "kernel void px_tdenoise_mc(texture2d<float, access::sample> cur [[texture(0)]],\n"
     "                           texture2d<float, access::sample> hist [[texture(1)]],\n"
     "                           texture2d<float, access::sample> flowTex [[texture(2)]],\n"
     "                           texture2d<float, access::write> dst [[texture(3)]],\n"
     "                           constant uint2 &size [[buffer(0)]],\n"
     "                           constant float &strength [[buffer(1)]],\n"
     "                           constant int &valid [[buffer(2)]],\n"
     "                           constant float2 &flowScale [[buffer(3)]],\n"
     "                           uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    float3 c = cur.read(gid).rgb;\n"
     "    if (valid == 0) { dst.write(float4(c, 1.0), gid); return; }\n"
     "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
     "    float2 uv = (float2(gid) + 0.5) / float2(size);\n"
     "    float4 fl = flowTex.sample(s, uv);\n"
     "    float2 histPos = float2(gid) + fl.xy * flowScale;\n"
     "    float2 uvH = (histPos + 0.5) / float2(size);\n"
     "    float3 h = hist.sample(s, uvH).rgb;\n"
     "    float lc = dot(c, float3(0.2126, 0.7152, 0.0722));\n"
     "    float lh = dot(h, float3(0.2126, 0.7152, 0.0722));\n"
     "    float d = abs(lc - lh);\n"
     "    float gw = 1.0 - smoothstep(0.015, 0.03, d);\n"
     "    float w = min(strength, 0.25) * gw * fl.z;\n"
     "    dst.write(float4(mix(c, h, w), 1.0), gid);\n"
     "}\n"
     "\n"
     "kernel void px_refine(texture2d<float, access::read> src [[texture(0)]],\n"
     "                      texture2d<float, access::write> dst [[texture(1)]],\n"
     "                      constant uint2 &size [[buffer(0)]],\n"
     "                      constant float &amount [[buffer(1)]],\n"
     "                      uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    int2 p = int2(gid); int2 mxp = int2(size) - 1;\n"
     "    float3 c = src.read(uint2(p)).rgb;\n"
     "    float3 u = src.read(uint2(clamp(p + int2(0, -1), int2(0), mxp))).rgb;\n"
     "    float3 d = src.read(uint2(clamp(p + int2(0, 1), int2(0), mxp))).rgb;\n"
     "    float3 l = src.read(uint2(clamp(p + int2(-1, 0), int2(0), mxp))).rgb;\n"
     "    float3 r = src.read(uint2(clamp(p + int2(1, 0), int2(0), mxp))).rgb;\n"
     "    float3 w3 = float3(0.2126f, 0.7152f, 0.0722f);\n"
     "    float lc = dot(c, w3);\n"
     "    float lu = dot(u, w3), ld = dot(d, w3), ll = dot(l, w3), lr = dot(r, w3);\n"
     "    float mn = min(min(min(lc, lu), min(ld, ll)), lr);\n"
     "    float mx = max(max(max(lc, lu), max(ld, ll)), lr);\n"
     "    float range = mx - mn;\n"
     "    float hp = lc - 0.25f * (lu + ld + ll + lr);\n"
     "    float gate = smoothstep(0.0015f, 0.020f, range);\n"
     "    float lim = 0.35f * range + 0.0008f;\n"
     "    float delta = clamp(hp * (amount * gate), -lim, lim);\n"
     "    float lg = smoothstep(0.06f, 0.20f, lc) * (1.0f - smoothstep(0.80f, 0.96f, lc));\n"
     "    float3 outc = c + float3(delta * lg);\n"
     "    dst.write(float4(clamp(outc, 0.0f, 1.0f), 1.0f), gid);\n"
     "}\n"
     "\n"
     "kernel void px_edgeaa(texture2d<float, access::read> src [[texture(0)]],\n"
     "                      texture2d<float, access::write> dst [[texture(1)]],\n"
     "                      constant uint2 &size [[buffer(0)]],\n"
     "                      constant float &strength [[buffer(1)]],\n"
     "                      uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    int2 p = int2(gid);\n"
     "    int2 mx = int2(size) - 1;\n"
     "    float3 c = src.read(uint2(p)).rgb;\n"
     "    float lL = dot(src.read(uint2(clamp(p + int2(-1, 0), int2(0), mx))).rgb, float3(0.2126, 0.7152, 0.0722));\n"
     "    float lR = dot(src.read(uint2(clamp(p + int2( 1, 0), int2(0), mx))).rgb, float3(0.2126, 0.7152, 0.0722));\n"
     "    float lU = dot(src.read(uint2(clamp(p + int2(0, -1), int2(0), mx))).rgb, float3(0.2126, 0.7152, 0.0722));\n"
     "    float lD = dot(src.read(uint2(clamp(p + int2(0,  1), int2(0), mx))).rgb, float3(0.2126, 0.7152, 0.0722));\n"
     "    float gx = fabs(lR - lL);\n"
     "    float gy = fabs(lD - lU);\n"
     "    float edge = max(gx, gy);\n"
     "    if (edge < 0.020 || edge > 0.22) { dst.write(float4(c, 1.0), gid); return; }\n"
     "    float3 avg;\n"
     "    if (gx > gy) {\n"
     "        avg = (src.read(uint2(clamp(p + int2(0, -1), int2(0), mx))).rgb + c +\n"
     "               src.read(uint2(clamp(p + int2(0, 1), int2(0), mx))).rgb) / 3.0;\n"
     "    } else {\n"
     "        avg = (src.read(uint2(clamp(p + int2(-1, 0), int2(0), mx))).rgb + c +\n"
     "               src.read(uint2(clamp(p + int2(1, 0), int2(0), mx))).rgb) / 3.0;\n"
     "    }\n"
     "    float w = strength * smoothstep(0.020, 0.06, edge) * (1.0 - smoothstep(0.14, 0.22, edge));\n"
     "    dst.write(float4(mix(c, avg, w), 1.0), gid);\n"
     "}\n"
     "\n"
     "float3 px_ea_mix6527(float3 c, float3 l, float3 r, float3 u, float3 d, float lc, float ll, float lr, float lu, float ld, float strength) {\n"
     "    float gx = fabs(lr - ll);\n"
     "    float gy = fabs(ld - lu);\n"
     "    float edge = max(gx, gy);\n"
     "    if (edge < 0.020f || edge > 0.22f) return c;\n"
     "    float3 avg;\n"
     "    if (gx > gy) {\n"
     "        avg = (u + c + d) / 3.0f;\n"
     "    } else {\n"
     "        avg = (l + c + r) / 3.0f;\n"
     "    }\n"
     "    float w = strength * smoothstep(0.020f, 0.06f, edge) * (1.0f - smoothstep(0.14f, 0.22f, edge));\n"
     "    return mix(c, avg, w);\n"
     "}\n"
     "float3 px_ea_at6527(texture2d<float, access::read> src, int2 q, int2 mx, float strength) {\n"
     "    float3 w3 = float3(0.2126f, 0.7152f, 0.0722f);\n"
     "    float3 c = src.read(uint2(q)).rgb;\n"
     "    float3 l = src.read(uint2(clamp(q + int2(-1, 0), int2(0), mx))).rgb;\n"
     "    float3 r = src.read(uint2(clamp(q + int2( 1, 0), int2(0), mx))).rgb;\n"
     "    float3 u = src.read(uint2(clamp(q + int2(0, -1), int2(0), mx))).rgb;\n"
     "    float3 d = src.read(uint2(clamp(q + int2(0,  1), int2(0), mx))).rgb;\n"
     "    return px_ea_mix6527(c, l, r, u, d, dot(c, w3), dot(l, w3), dot(r, w3), dot(u, w3), dot(d, w3), strength);\n"
     "}\n"
     "// 6527: px_edgeaa + px_refine fusioniert (ein Pass, Half-Rundung der 5 EdgeAA-Ergebnisse wie alte _texAA-Zwischenstufe).\n"
     "kernel void px_edgeaa_refine(texture2d<float, access::read> src [[texture(0)]],\n"
     "                             texture2d<float, access::write> dst [[texture(1)]],\n"
     "                             constant uint2 &size [[buffer(0)]],\n"
     "                             constant float &aaStrength [[buffer(1)]],\n"
     "                             constant float &refineAmount [[buffer(2)]],\n"
     "                             uint2 gid [[thread_position_in_grid]]) {\n"
     "    if (gid.x >= size.x || gid.y >= size.y) return;\n"
     "    int2 mx = int2(size) - 1;\n"
     "    int2 p = int2(gid);\n"
     "    float3 w3 = float3(0.2126f, 0.7152f, 0.0722f);\n"
     "    float3 eC, eU, eD, eL, eR;\n"
     "    if (p.x >= 2 && p.y >= 2 && p.x <= mx.x - 2 && p.y <= mx.y - 2) {\n"
     "        const int2 off13[13] = { int2(0,0), int2(-1,0), int2(1,0), int2(0,-1), int2(0,1), int2(-1,-1), int2(1,-1), int2(-1,1), int2(1,1), int2(0,-2), int2(0,2), int2(-2,0), int2(2,0) };\n"
     "        float3 sc[13]; float sl[13];\n"
     "        for (int i = 0; i < 13; i++) { float3 v = src.read(uint2(p + off13[i])).rgb; sc[i] = v; sl[i] = dot(v, w3); }\n"
     "        eC = px_ea_mix6527(sc[0], sc[1], sc[2], sc[3], sc[4], sl[0], sl[1], sl[2], sl[3], sl[4], aaStrength);\n"
     "        eU = px_ea_mix6527(sc[3], sc[5], sc[6], sc[9], sc[0], sl[3], sl[5], sl[6], sl[9], sl[0], aaStrength);\n"
     "        eD = px_ea_mix6527(sc[4], sc[7], sc[8], sc[0], sc[10], sl[4], sl[7], sl[8], sl[0], sl[10], aaStrength);\n"
     "        eL = px_ea_mix6527(sc[1], sc[11], sc[0], sc[5], sc[7], sl[1], sl[11], sl[0], sl[5], sl[7], aaStrength);\n"
     "        eR = px_ea_mix6527(sc[2], sc[0], sc[12], sc[6], sc[8], sl[2], sl[0], sl[12], sl[6], sl[8], aaStrength);\n"
     "    } else {\n"
     "        int2 qC = clamp(p, int2(0), mx);\n"
     "        int2 qU = clamp(p + int2(0, -1), int2(0), mx);\n"
     "        int2 qD = clamp(p + int2(0, 1), int2(0), mx);\n"
     "        int2 qL = clamp(p + int2(-1, 0), int2(0), mx);\n"
     "        int2 qR = clamp(p + int2(1, 0), int2(0), mx);\n"
     "        eC = px_ea_at6527(src, qC, mx, aaStrength);\n"
     "        eU = px_ea_at6527(src, qU, mx, aaStrength);\n"
     "        eD = px_ea_at6527(src, qD, mx, aaStrength);\n"
     "        eL = px_ea_at6527(src, qL, mx, aaStrength);\n"
     "        eR = px_ea_at6527(src, qR, mx, aaStrength);\n"
     "    }\n"
     "    eC = float3(half3(eC)); eU = float3(half3(eU)); eD = float3(half3(eD)); eL = float3(half3(eL)); eR = float3(half3(eR));\n"
     "    float lc = dot(eC, w3);\n"
     "    float lu = dot(eU, w3), ld = dot(eD, w3), ll = dot(eL, w3), lr = dot(eR, w3);\n"
     "    float mn = min(min(min(lc, lu), min(ld, ll)), lr);\n"
     "    float mxL = max(max(max(lc, lu), max(ld, ll)), lr);\n"
     "    float range = mxL - mn;\n"
     "    float hp = lc - 0.25f * (lu + ld + ll + lr);\n"
     "    float gate = smoothstep(0.0015f, 0.020f, range);\n"
     "    float lim = 0.35f * range + 0.0008f;\n"
     "    float delta = clamp(hp * (refineAmount * gate), -lim, lim);\n"
     "    float lg = smoothstep(0.06f, 0.20f, lc) * (1.0f - smoothstep(0.80f, 0.96f, lc));\n"
     "    float3 outc = eC + float3(delta * lg);\n"
     "    dst.write(float4(clamp(outc, 0.0f, 1.0f), 1.0f), gid);\n"
     "}\n";
}

// 6283: SMAA 1x als separate Metal-Library. Ein Compile-Fehler kann den
// Hauptpfad nicht mehr zerstoeren; bei Fehler bleibt _smaaReady = NO.
static NSString *PXSMAAShaderSource(void) {
    return
    @"#include <metal_stdlib>\n"
    @"using namespace metal;\n"
    @"constant float3 kLuma = float3(0.2126f, 0.7152f, 0.0722f);\n"
    @"\n"
    @"kernel void px_smaa_edges(texture2d<float, access::sample> color [[texture(0)]],\n"
    @"                          texture2d<float, access::write> edges [[texture(1)]],\n"
    @"                          constant uint2 &size [[buffer(0)]],\n"
    @"                          constant float &threshold [[buffer(1)]],\n"
    @"                          uint2 gid [[thread_position_in_grid]]) {\n"
    @"    if (gid.x >= size.x || gid.y >= size.y) return;\n"
    @"    constexpr sampler smp(coord::normalized, filter::linear, address::clamp_to_edge);\n"
    @"    float2 uv = (float2(gid) + 0.5f) / float2(size);\n"
    @"    float2 pt = 1.0f / float2(size);\n"
    @"    float L = dot(color.sample(smp, uv).rgb, kLuma);\n"
    @"    float Ll = dot(color.sample(smp, uv + float2(-pt.x, 0.0f)).rgb, kLuma);\n"
    @"    float Lt = dot(color.sample(smp, uv + float2(0.0f, -pt.y)).rgb, kLuma);\n"
    @"    float Lr = dot(color.sample(smp, uv + float2(pt.x, 0.0f)).rgb, kLuma);\n"
    @"    float Lb = dot(color.sample(smp, uv + float2(0.0f, pt.y)).rgb, kLuma);\n"
    @"    float Lll = dot(color.sample(smp, uv + float2(-2.0f * pt.x, 0.0f)).rgb, kLuma);\n"
    @"    float Ltt = dot(color.sample(smp, uv + float2(0.0f, -2.0f * pt.y)).rgb, kLuma);\n"
    @"    float4 delta;\n"
    @"    delta.x = fabs(L - Ll);\n"
    @"    delta.y = fabs(L - Lt);\n"
    @"    delta.z = fabs(L - Lr);\n"
    @"    delta.w = fabs(L - Lb);\n"
    @"    float2 edges2 = step(float2(threshold), float2(delta.x, delta.y));\n"
    @"    if (edges2.x + edges2.y < 0.5f) { edges.write(float4(0.0f), gid); return; }\n"
    @"    float maxDelta = max(max(delta.x, delta.y), max(delta.z, delta.w));\n"
    @"    float finalDelta = max(maxDelta, max(fabs(Ll - Lll), fabs(Lt - Ltt)));\n"
    @"    edges2 *= step(finalDelta, 2.0f * float2(delta.x, delta.y));\n"
    @"    edges.write(float4(edges2, 0.0f, 1.0f), gid);\n"
    @"}\n"
    @"\n"
    @"static float smaa_search_len(texture2d<float, access::sample> search, sampler smp, float2 e, float offset) {\n"
    @"    float2 scale = float2(66.0f, 33.0f) * float2(0.5f, -1.0f);\n"
    @"    float2 bias = float2(66.0f, 33.0f) * float2(offset, 1.0f);\n"
    @"    scale += float2(-1.0f, 1.0f);\n"
    @"    bias += float2(0.5f, -0.5f);\n"
    @"    scale *= 1.0f / float2(64.0f, 16.0f);\n"
    @"    bias *= 1.0f / float2(64.0f, 16.0f);\n"
    @"    return search.sample(smp, scale * e + bias).r;\n"
    @"}\n"
    @"\n"
    @"static float smaa_x_left(texture2d<float, access::sample> edges, texture2d<float, access::sample> search, sampler smp, float2 tc, float end, float4 m, int maxSteps) {\n"
    @"    float2 e = float2(0.0f, 1.0f);\n"
    @"    int guard = 0;\n"
    @"    while (tc.x > end && e.g > 0.8281f && e.r < 0.5f && guard < maxSteps) { e = edges.sample(smp, tc).rg; tc = float2(-2.0f * m.x, 0.0f) + tc; guard++; }\n"
    @"    float off = 3.25f - (255.0f / 127.0f) * smaa_search_len(search, smp, e, 0.0f);\n"
    @"    return m.x * off + tc.x;\n"
    @"}\n"
    @"static float smaa_x_right(texture2d<float, access::sample> edges, texture2d<float, access::sample> search, sampler smp, float2 tc, float end, float4 m, int maxSteps) {\n"
    @"    float2 e = float2(0.0f, 1.0f);\n"
    @"    int guard = 0;\n"
    @"    while (tc.x < end && e.g > 0.8281f && e.r < 0.5f && guard < maxSteps) { e = edges.sample(smp, tc).rg; tc = float2(2.0f * m.x, 0.0f) + tc; guard++; }\n"
    @"    float off = 3.25f - (255.0f / 127.0f) * smaa_search_len(search, smp, e, 0.5f);\n"
    @"    return -m.x * off + tc.x;\n"
    @"}\n"
    @"static float smaa_y_up(texture2d<float, access::sample> edges, texture2d<float, access::sample> search, sampler smp, float2 tc, float end, float4 m, int maxSteps) {\n"
    @"    float2 e = float2(1.0f, 0.0f);\n"
    @"    int guard = 0;\n"
    @"    while (tc.y > end && e.r > 0.8281f && e.g < 0.5f && guard < maxSteps) { e = edges.sample(smp, tc).rg; tc = float2(0.0f, -2.0f * m.y) + tc; guard++; }\n"
    @"    float off = 3.25f - (255.0f / 127.0f) * smaa_search_len(search, smp, e.gr, 0.0f);\n"
    @"    return m.y * off + tc.y;\n"
    @"}\n"
    @"static float smaa_y_down(texture2d<float, access::sample> edges, texture2d<float, access::sample> search, sampler smp, float2 tc, float end, float4 m, int maxSteps) {\n"
    @"    float2 e = float2(1.0f, 0.0f);\n"
    @"    int guard = 0;\n"
    @"    while (tc.y < end && e.r > 0.8281f && e.g < 0.5f && guard < maxSteps) { e = edges.sample(smp, tc).rg; tc = float2(0.0f, 2.0f * m.y) + tc; guard++; }\n"
    @"    float off = 3.25f - (255.0f / 127.0f) * smaa_search_len(search, smp, e.gr, 0.5f);\n"
    @"    return -m.y * off + tc.y;\n"
    @"}\n"
    @"static float2 smaa_area(texture2d<float, access::sample> area, sampler smp, float2 dist, float e1, float e2) {\n"
    @"    float2 tc = 16.0f * round(4.0f * float2(e1, e2)) + dist;\n"
    @"    tc = float2(1.0f / 256.0f, 1.0f / 1024.0f) * (tc + 0.5f);\n"
    @"    return area.sample(smp, tc).rg;\n"
    @"}\n"
    @"\n"
    @"kernel void px_smaa_weights(texture2d<float, access::sample> edges [[texture(0)]],\n"
    @"                            texture2d<float, access::sample> area [[texture(1)]],\n"
    @"                            texture2d<float, access::sample> search [[texture(2)]],\n"
    @"                            texture2d<float, access::write> outW [[texture(3)]],\n"
    @"                            constant float4 &m [[buffer(0)]],\n"
    @"                            constant int &maxSteps [[buffer(1)]],\n"
    @"                            uint2 gid [[thread_position_in_grid]]) {\n"
    @"    if (gid.x >= uint(m.z) || gid.y >= uint(m.w)) return;\n"
    @"    constexpr sampler smp(coord::normalized, filter::linear, address::clamp_to_edge);\n"
    @"    float2 uv = (float2(gid) + 0.5f) / float2(m.z, m.w);\n"
    @"    float4 off0 = float4(uv.x - 0.25f * m.x, uv.y - 0.125f * m.y, uv.x + 1.25f * m.x, uv.y - 0.125f * m.y);\n"
    @"    float4 off1 = float4(uv.x - 0.125f * m.x, uv.y - 0.25f * m.y, uv.x - 0.125f * m.x, uv.y + 1.25f * m.y);\n"
    @"    float4 off2 = float4(off0.x - 16.0f * m.x, off0.z + 16.0f * m.x, off1.y - 16.0f * m.y, off1.w + 16.0f * m.y);\n"
    @"    float4 weights = float4(0.0f);\n"
    @"    float2 e = edges.sample(smp, uv).rg;\n"
    @"    if (e.g > 0.0f) {\n"
    @"        float xl = smaa_x_left(edges, search, smp, off0.xy, off2.x, m, maxSteps);\n"
    @"        float xr = smaa_x_right(edges, search, smp, off0.zw, off2.y, m, maxSteps);\n"
    @"        float2 d = abs(round(float2(m.z, m.w) * float2(xl, xr) - uv * float2(m.z, m.w)));\n"
    @"        float e1 = edges.sample(smp, float2(xl, off1.y)).r;\n"
    @"        float e2 = edges.sample(smp, float2(xr, off1.y), level(0), int2(1, 0)).r;\n"
    @"        weights.rg = smaa_area(area, smp, sqrt(d), e1, e2);\n"
    @"    }\n"
    @"    if (e.r > 0.0f) {\n"
    @"        float yu = smaa_y_up(edges, search, smp, off1.xy, off2.z, m, maxSteps);\n"
    @"        float yd = smaa_y_down(edges, search, smp, off1.zw, off2.w, m, maxSteps);\n"
    @"        float2 d = abs(round(float2(m.z, m.w) * float2(yu, yd) - uv * float2(m.z, m.w)));\n"
    @"        float e1 = edges.sample(smp, float2(off0.x, yu)).g;\n"
    @"        float e2 = edges.sample(smp, float2(off0.x, yd), level(0), int2(0, 1)).g;\n"
    @"        weights.ba = smaa_area(area, smp, sqrt(d), e1, e2);\n"
    @"    }\n"
    @"    outW.write(weights, gid);\n"
    @"}\n"
    @"\n"
    @"kernel void px_smaa_final(texture2d<float, access::sample> color [[texture(0)]],\n"
    @"                          texture2d<float, access::sample> weights [[texture(1)]],\n"
    @"                          texture2d<float, access::write> dst [[texture(2)]],\n"
    @"                          constant float4 &m [[buffer(0)]],\n"
    @"                          uint2 gid [[thread_position_in_grid]]) {\n"
    @"    if (gid.x >= uint(m.z) || gid.y >= uint(m.w)) return;\n"
    @"    constexpr sampler smp(coord::normalized, filter::linear, address::clamp_to_edge);\n"
    @"    float2 uv = (float2(gid) + 0.5f) / float2(m.z, m.w);\n"
    @"    float4 a;\n"
    @"    a.x = weights.sample(smp, uv + float2(m.x, 0.0f)).a;\n"
    @"    a.y = weights.sample(smp, uv + float2(0.0f, -m.y)).g;\n"
    @"    float2 cc = weights.sample(smp, uv).xz;\n"
    @"    a.w = cc.x; a.z = cc.y;\n"
    @"    if (dot(a, float4(1.0f)) < 1e-5f) { dst.write(color.sample(smp, uv), gid); return; }\n"
    @"    float4 bo = float4(0.0f, a.y, 0.0f, a.w);\n"
    @"    float2 bw = float2(a.y, a.w);\n"
    @"    if (max(a.x, a.z) > max(a.y, a.w)) { bo = float4(a.x, 0.0f, a.z, 0.0f); bw = float2(a.x, a.z); }\n"
    @"    bw /= dot(bw, float2(1.0f));\n"
    @"    float4 bc = bo * float4(m.x, m.y, -m.x, -m.y) + uv.xyxy;\n"
    @"    float3 outc = bw.x * color.sample(smp, bc.xy).rgb + bw.y * color.sample(smp, bc.zw).rgb;\n"
    @"    dst.write(float4(outc, 1.0f), gid);\n"
    @"}\n";
}

static id<MTLTexture> PXLoadSmaaTexture(id<MTLDevice> dev, NSString *name) {
    UIImage *img = [UIImage imageNamed:name];
    if (!img || !img.CGImage) return nil;
    size_t w = CGImageGetWidth(img.CGImage);
    size_t h = CGImageGetHeight(img.CGImage);
    if (!w || !h) return nil;
    uint8_t *data = calloc(w * h * 4, 1);
    if (!data) return nil;
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(data, w, h, 8, w * 4, cs,
        kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(cs);
    if (!ctx) { free(data); return nil; }
    CGContextTranslateCTM(ctx, 0, (CGFloat)h);
    CGContextScaleCTM(ctx, 1, -1);
    CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), img.CGImage);
    CGContextRelease(ctx);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:w height:h mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    if (tex) [tex replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:data bytesPerRow:w * 4];
    free(data);
    return tex;
}

@interface PXFSRRenderer : NSObject
+ (instancetype)shared;
- (CVPixelBufferRef)render:(CVPixelBufferRef)src
                     width:(int)outW
                    height:(int)outH
                 sharpness:(float)sharp
             CF_RETURNS_RETAINED;
@end
@interface PXFSRRenderer (A64Internal)
- (int)a64PrepareFrame:(id<MTLCommandBuffer>)cb yTex:(id<MTLTexture>)yTex cTex:(id<MTLTexture>)cTex spatial:(id<MTLTexture>)spatial entryMt:(double)entryMt slotOut:(int *)slotOut;
- (void)a64StartWarmup;
- (void)a64RunWarmup;
- (BOOL)a64FinishSlot:(int)slot out:(CVPixelBufferRef)out completion:(void (^)(CVPixelBufferRef))completion arrival:(CFAbsoluteTime)arrival;
@end

static int g_linActive6455 = 0; // 6455 Live-Beweis Lin-Pfad
@implementation PXFSRRenderer {
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    id<MTLCommandQueue> _aiQueue;
    id<MTLTexture> _texAiUpA;
    id<MTLTexture> _texAiUpB;
    _Atomic int _aiBusy;
    _Atomic int _aiHave;
    _Atomic int _aiReadIdx;
    _Atomic int _aiWriteIdx;
    BOOL _aiFailed;
    int _aiFrame;
    id<MTLComputePipelineState> _yuvPipe;
    id<MTLComputePipelineState> _bgraPipe;
    id<MTLComputePipelineState> _p010Pipe;
    id<MTLComputePipelineState> _rcasPipe;
    id<MTLComputePipelineState> _rcasA46Pipe; // A47 Reset: adaptive HDR-sichere RCAS-A46-Stufe (einzige Schaerfungsstufe)
    id<MTLComputePipelineState> _pqInvPipe;
    id<MTLComputePipelineState> _tonemapPipe;
    id<MTLComputePipelineState> _copyHdrPipe;
    id<MTLComputePipelineState> _detailPipe;
    id<MTLComputePipelineState> _detailSamePipeA30; // A30: Same-Texture-Variante px_detail_transfer_sameA30
    id<MTLComputePipelineState> _rcasDetailPipe; // 6433
    id<MTLComputePipelineState> _rcasDetailReadPipe; // A26: Fallback-HP-Read-Variante (px_rcas_detail_read)
    id<MTLComputePipelineState> _detailMapPipe6526; // 6526 HP-Detailmap
    CVPixelBufferRef _frozen;
    void *_nisHandle;
    int _nisCfgInW, _nisCfgInH, _nisCfgOutW, _nisCfgOutH;
    float _nisCfgSharp;
    int _nisCfgHdr;
    id<MTLTexture> _texNisIn;
    id<MTLTexture> _texNisOut;
    int _nisInW, _nisInH, _nisOutW, _nisOutH;
    id<MTLComputePipelineState> _easuPipe;
    id<MTLComputePipelineState> _dnPipe;
    id<MTLComputePipelineState> _cleanPipe;
    id<MTLComputePipelineState> _casPipe;
    id<MTLComputePipelineState> _refinePipe;
    id<MTLComputePipelineState> _clarityPipe;
    id<MTLTexture> _texClarity;
    int _clarW, _clarH;
    id<MTLTexture> _texRefine;
    int _refineW, _refineH;
    id<MTLComputePipelineState> _adaptPipe;
    id<MTLComputePipelineState> _deblockPipe;
    id<MTLComputePipelineState> _tdenPipe;
    id<MTLComputePipelineState> _aaPipe;
    id<MTLComputePipelineState> _edgeAARefinePipe6527; // 6527 EdgeAA+Refine fusioniert
    id<MTLCounterSampleBuffer> _pcSB6534[4]; int _pcSBIdx6534; // 6534 rotierende Counter-Sample-Buffer (64 Samples)
    id<MTLComputePipelineState> _paeStatsPipe6517; // 6517 PAE Analyse
    id<MTLComputePipelineState> _texDiagPipe6518, _texDenSpatPipe6518, _texDenTempPipe6518; // 6518 TIE
    id<MTLTexture> _texDenSpatial6518, _texDenTemporalA6518, _texDenTemporalB6518; BOOL _texDenTemporalValid6518; CFAbsoluteTime _texDenTemporalLastT6518; // 6518 TIE
    id<MTLComputePipelineState> _gateMapPipe6520, _gateStatsPipe6520; id<MTLTexture> _texGateMap6520; // 6520 Auto-Gate
    id<MTLComputePipelineState> _storeNeutralPipe6523; // 6523 neutraler Store-Fast-Path
    id<MTLComputePipelineState> _storeNeutralLumaPipeA28, _storeNeutralChromaPipeA28; // A28: Split Luma/Chroma (nur Diagnose)
    id<MTLTexture> _texPiperHP6526, _texFallbackHP6526; // 6526 HP-Detailmaps (R16F)
    uint64_t _piperHPGen6526; BOOL _piperHPValid6526; // 6526 Piper-Generation/Gueltigkeit der HP-Map
    id<MTLFXSpatialScaler> _scaler;
    // A64.20: V2-Init CoreML-Restpfad (Runtime-Flag px.a64Mode; Default aus)
    id<MTLComputePipelineState> _a64PrePipe, _a64PostPipe;
    dispatch_queue_t _a64Queue;
    _Atomic int _a64Busy;
    int _a64NextSlot;
    NSURL *_a64ModelURL;
    MLModel *_a64Model;
    MLPredictionOptions *_a64PredOpts;
    MLMultiArray *_a64InMA0, *_a64InMA1;
    MLDictionaryFeatureProvider *_a64Providers0, *_a64Providers1;
    id<MTLBuffer> _a64InBuf0, _a64InBuf1;
    id<MTLBuffer> _a64NonFiniteBuf;
    id<MTLTexture> _a64WarmY, _a64WarmC, _a64WarmBase, _a64ScratchYA, _a64ScratchYB, _a64YCopy;
    CVMetalTextureCacheRef _a64TexCache;
    // IQ-014 HEVC-Restoration v1 (CoreML Luma, Flag px.hevcRestore, Default AUS)
    id<MTLComputePipelineState> _hcrPrePipe, _hcrPostPipe;
    NSURL *_hcrModelURL;
    MLModel *_hcrModel; BOOL _hcrLoadTried;
    MLPredictionOptions *_hcrOpts;
    MLMultiArray *_hcrInMA;
    MLDictionaryFeatureProvider *_hcrInProv;
    id<MTLBuffer> _hcrInBuf;
    id<MTLTexture> _hcrYOut;
    _Atomic int _hcrBusy;
    CVMetalTextureCacheRef _texCache;
    id<MTLTexture> _texYUV, _texYUV2; BOOL _yuvFlip; // 6421 Pingpong
    id<MTLTexture> _texEasu;
    id<MTLTexture> _texRcas;
    id<MTLTexture> _texFinal;
    id<MTLTexture> _texPqOut;
    int _pqW, _pqH;
    id<MTLTexture> _texAiSdr;
    id<MTLTexture> _texAiUp;
    int _aiSdrW, _aiSdrH, _aiUpW, _aiUpH;
    id<MTLTexture> _texDn;
    id<MTLTexture> _texDn2;
    id<MTLTexture> _texClean;
    id<MTLTexture> _texCas;
    id<MTLTexture> _texAdapt;
    int _adaptW, _adaptH;
    id<MTLTexture> _texDeblock;
    id<MTLTexture> _texHistA;
    id<MTLTexture> _texHistB;
    id<MTLComputePipelineState> _tdFlowPipe; // IQ-014 Exp1 motion-compensated denoise
    id<MTLComputePipelineState> _tdMcPipe;
    id<MTLTexture> _texTdFlow;
    id<MTLTexture> _texTdPrevRaw; // IQ-014: previous RAW (pre-filter) frame for flow estimation
    BOOL _tdPrevRawValid;
    CFAbsoluteTime _tdLastFrameT;
    int _histW, _histH;
    BOOL _histValid;
    // 6324: Temporal Anti-Shimmer (Opt-in) - History-Pingpong auf store-Groesse
    id<MTLTexture> _texTmpHist[2];
    int _tmpHistW, _tmpHistH, _tmpHistIdx;
    MTLPixelFormat _tmpHistFmt;
    BOOL _tmpReady;
    id<MTLComputePipelineState> _tmpPipe;
    id<MTLComputePipelineState> _flowPipe; // 6328 (ungenutzt, Vision verworfen)
    id<MTLComputePipelineState> _gmPipe; // 6329
    id<MTLComputePipelineState> _tilePipe; // 6335
    id<MTLComputePipelineState> _interpPipe; // 6338
    id<MTLComputePipelineState> _darkPipe, _atmPipe, _dehazePipe; // 6345
    id<MTLComputePipelineState> _lcPipe; // 6353
    id<MTLComputePipelineState> _directPipe; // 6356
    id<MTLFXTemporalScaler> _tScaler; id<MTLTexture> _texMV, _texDepthDummy; float _prevTileShifts[40][2]; int _tFrame; BOOL _tResetPending; id<MTLComputePipelineState> _mvPipe; // 6357
    id<MTLTexture> _texMVGrid, _texMVGrid2, _texJit, _texDepthFull, _texPrevIn; id<MTLTexture> _texMVGridPrev, _texMVGrid3; id<MTLTexture> _texReactiveMask; id<MTLTexture> _texReactiveMask2; id<MTLTexture> _texReactiveMaskPrev; id<MTLTexture> _texDebugMask; id<MTLTexture> _texDbgOut; MTLPixelFormat _reactiveFmt; BOOL _prevInValid; float _prevGmX, _prevGmY, _prevGmErr; id<MTLComputePipelineState> _mvEstPipe, _mvExpandPipe, _jitCopyPipe, _depthParaPipe, _mvSmoothPipe; // 6358/6361
    BOOL _reactivePrevSwapPending; // A22: MaskPrevBlit-Pingpong Pending (Default NO)
    BOOL _a23ModeValid, _a23LastLegacy; // A23 Diagnose: Moduswechsel-Erkennung fuer MaskPrevBlit-Legacy/Pingpong (Default Pingpong)
    id<MTLTexture> _texMVRef; id<MTLComputePipelineState> _mvRefinePipe; // 6367
    id<MTLTexture> _texTempOut; BOOL _tOut1080; // 6370
    id<MTLTexture> _texSpatOut; // 6397
    CVPixelBufferRef _piperInBuf; float _piperAccX; float _piperAccY; // 6401
    double _piperLastSubmitT; // 6406
    id<MTLComputePipelineState> _mvExpDepthPipe; // 6371
    id<MTLComputePipelineState> _mvBlendPipe; // 6376
    id<MTLComputePipelineState> _mvStatsPipe6496; id<MTLBuffer> _mvStatsBuf6496; // 6496 MV-Diagnose
    id<MTLComputePipelineState> _jitCopyLinPipe; // 6378
    id<MTLComputePipelineState> _mvMaskPipe; // 6380
    id<MTLComputePipelineState> _maskBlurPipe; // 6381
    id<MTLComputePipelineState> _dbgOverlayPipe; // 6385
    id<MTLComputePipelineState> _detailWarpPipe; // 6401
    id<MTLComputePipelineState> _visionConvPipe; id _visionBridge; // 6396fix; A57: kein dauerhafter _visionFlowBuf mehr (Snapshot + Completion-Handler)
    id<MTLComputePipelineState> _fillOnePipe; // 6420
    BOOL _visionConverted; uint64_t _visionConvGen; uint64_t _visionFailedGenA57; int32_t _visionConvFrameNo; float _visionConvGmX, _visionConvGmY; BOOL _visionWasOnA57; // A57.1: Generation/Frame/GM der zuletzt erfolgreich konvertierten Vision-MV/-Depth; Failed-Gen; Session-Uebergang
    BOOL _tInitDone, _tFailed; int _tResetCd; // 6360
    id<MTLTexture> _texDetail; int _detW, _detH; MTLPixelFormat _detFmt; // 6337
    id<MTLTexture> _texLC; int _lcW, _lcH; MTLPixelFormat _lcFmt; // 6353
    id<MTLTexture> _texDark, _texDehaze; int _darkW, _darkH; id<MTLBuffer> _atmBuf; float _atmEst[4]; long long _dehazeTick; // 6345
    float _autoFactor; long long _autoTick; // 6354
    id<MTLTexture> _texDarkSm[2]; int _darkSmIdx; // 6349
    id<MTLTexture> _texPrevFinal, _texInterpMid; BOOL _prevFinalOK; CVPixelBufferRef _outMidPool[3]; int _midRot; int _midW, _midH; BOOL _midTen; // 6338, 6342: Rotation
    CVPixelBufferRef _prevSrcPB; // 6328: Vorframe fuer Vision-Flow
    CVMetalTextureCacheRef _flowTexCache; // 6328
    CIContext *_flowCtx; // 6328: Skalierung der Flow-Eingaben
    CVMetalTextureRef _flowTexHold; // 6328: haelt Flow-Textur bis zum naechsten Frame
    CVPixelBufferRef _flowPbA, _flowPbB; // 6330: gepoolte Skalierungs-Puffer
    int _flowPbW, _flowPbH; // 6330
    double _flowMsEma; // 6328
    id<MTLComputePipelineState> _yuvLinPipe; // 6326
    id<MTLComputePipelineState> _p010LinPipe; // 6326
    BOOL _useLinYuv; // 6326: linearer Farbpfad aktiv (Format+Scaler+Pipes ok)
    // 6241: Entkoernung auf der fertigen Zielgroesse (nach der Skalierung)
    id<MTLTexture> _texDnOut;
    id<MTLTexture> _texDnOut2;
    id<MTLTexture> _texAA;
    int _aaW, _aaH;
    id<MTLTexture> _texDualSepA17; // A17 d2: zweites Ausgabeziel Same-Frame-Dual-Run (nur Diagnose, nie Produktionsausgabe)
    int _dualAW17, _dualAH17;
    int _dnOutW, _dnOutH;
    id<MTLTexture> _texMagView;
    int _magViewW;
    int _magViewH;
    // 6251: Nachschaerfung auf der Anzeige-Zielgroesse (nach dem Downscale).
    id<MTLTexture> _texPost;
    int _postW;
    int _postH;
    // 6261: Platzhalter-Ressourcen fuer den temporalen Pfad (Phase 2a).
    id<MTLTexture> _mvTex;
    id<MTLTexture> _depthTex;
    int _tempW;
    int _tempH;
    MTLPixelFormat _intermediateFormat;
    BOOL _srcTenBit;
    int _texW, _texH, _outW, _outH;
    CVPixelBufferPoolRef _pool;
    int _poolW, _poolH;
    OSType _poolFmt;
    BOOL _ready;
    BOOL _loggedError;
    BOOL _smaaReady;
    id<MTLComputePipelineState> _smaaEdgePipe;
    id<MTLComputePipelineState> _smaaWeightPipe;
    id<MTLComputePipelineState> _smaaFinalPipe;
    id<MTLTexture> _texSmaaEdges;
    id<MTLTexture> _texSmaaWeights;
    id<MTLTexture> _texSmaaOut;
    id<MTLTexture> _texSmaaArea;
    id<MTLTexture> _texSmaaSearch;
    int _smaaW, _smaaH;
    id<MTLTexture> _texSmaaPreEdges;
    id<MTLTexture> _texSmaaPreWeights;
    id<MTLTexture> _texSmaaPreOut;
    int _smaaPreW, _smaaPreH;
#ifdef PX_HAVE_MAGICSR
    void *_magicHandle;
    int _magicSrcW, _magicSrcH, _magicOutW, _magicOutH;
    int _magicMode;
    unsigned _magicSharpen;
    unsigned _magicMSAA;
    BOOL _magicTemporal;
    unsigned _magicTemporalFrames;
#endif
}

+ (instancetype)shared {
    static PXFSRRenderer *shared;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ shared = [[PXFSRRenderer alloc] init]; });
    return shared;
}

- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    _device = MTLCreateSystemDefaultDevice();
    if (!_device) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[FSR] No Metal device");
        return self;
    }
    _queue = [_device newCommandQueue];
    _aiQueue = [_device newCommandQueue];
    atomic_init(&_aiBusy, 0);
    atomic_init(&_aiHave, 0);
    atomic_init(&_aiReadIdx, 0);
    atomic_init(&_aiWriteIdx, 0);
    NSError *err = nil;
    id<MTLLibrary> lib = [_device newLibraryWithSource:PXFSRShaderSource() options:nil error:&err];
    { NSString *serr = lib ? @"ok" : ([NSString stringWithFormat:@"FAIL: %@", err.localizedDescription ?: @"?"]); NSString *sd = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject]; if (sd.length) [serr writeToFile:[sd stringByAppendingPathComponent:@"shader_err.txt"] atomically:YES encoding:NSUTF8StringEncoding error:nil]; } // 6514
    if (!lib) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[FSR] Shader compile failed: %{public}@", err.localizedDescription);
        return self;
    }
    _yuvPipe = [self pipeline:lib name:@"px_yuv_to_rgba"];
    _bgraPipe = [self pipeline:lib name:@"px_store_bgra"];
    _p010Pipe = [self pipeline:lib name:@"px_store_p010"];
    _rcasPipe = [self pipeline:lib name:@"px_rcas"]; // 6433 Basis
    _rcasA46Pipe = [self pipeline:lib name:@"px_rcas_a46"]; // A47 Reset: adaptive HDR-sichere RCAS-Stufe
    _rcasDetailPipe = [self pipeline:lib name:@"px_rcas_detail"]; // 6433 Detail+RCAS fusioniert
    _rcasDetailReadPipe = [self pipeline:lib name:@"px_rcas_detail_read"]; // A26: Fallback-HP-Read-Variante
    _detailMapPipe6526 = [self pipeline:lib name:@"px_detailmap"]; // 6526 HP-Detailmap
    _copyHdrPipe = [self pipeline:lib name:@"px_copy_hdr16"];
    _tmpPipe = [self pipeline:lib name:@"px_temporal_accum"]; // 6324 (nur mit px.temporalAA genutzt)
    _flowPipe = [self pipeline:lib name:@"px_temporal_accum_flow"]; // 6328
    _gmPipe = [self pipeline:lib name:@"px_temporal_accum_gm"]; // 6329
    _tilePipe = [self pipeline:lib name:@"px_temporal_accum_tile"]; // 6335
    _interpPipe = [self pipeline:lib name:@"px_interp_tile"]; // 6338
    _darkPipe = [self pipeline:lib name:@"px_dark_channel"]; // 6345
    _atmPipe = [self pipeline:lib name:@"px_atm_est"]; // 6345
    _dehazePipe = [self pipeline:lib name:@"px_dehaze"]; // 6345
    _lcPipe = [self pipeline:lib name:@"px_localcontrast"]; // 6353
    _directPipe = [self pipeline:lib name:@"px_direct_rgb10"]; // 6356
    _mvPipe = [self pipeline:lib name:@"px_mv_tile"]; // 6357
    _mvEstPipe = [self pipeline:lib name:@"px_mv_est"]; // 6358
    _mvExpandPipe = [self pipeline:lib name:@"px_mv_expand"]; // 6358
    _jitCopyPipe = [self pipeline:lib name:@"px_jitter_copy"]; // 6358
    _jitCopyLinPipe = [self pipeline:lib name:@"px_jitter_copy_lin"]; // 6378
    _mvMaskPipe = [self pipeline:lib name:@"px_reactive_mask"]; // 6380
    _maskBlurPipe = [self pipeline:lib name:@"px_mask_blur"]; // 6381
    _dbgOverlayPipe = [self pipeline:lib name:@"px_debug_overlay"]; // 6385
    _visionConvPipe = [self pipeline:lib name:@"px_vision_conv_depth"]; // 6421 fusioniert (vorher px_vision_convert + px_depth_para)
    _fillOnePipe = [self pipeline:lib name:@"px_fill_one"]; // 6420
    _depthParaPipe = [self pipeline:lib name:@"px_depth_para"]; // 6358
    _mvSmoothPipe = [self pipeline:lib name:@"px_mv_smooth"]; // 6361
    _mvRefinePipe = [self pipeline:lib name:@"px_mv_refine"]; // 6367
    _mvExpDepthPipe = [self pipeline:lib name:@"px_mv_expand_depth"]; // 6371
    _mvBlendPipe = [self pipeline:lib name:@"px_mv_blend"]; // 6376
    _mvStatsPipe6496 = [self pipeline:lib name:@"px_mv_stats6496"]; // 6496
    _mvStatsBuf6496 = [_device newBufferWithLength:64*36*16 options:MTLResourceStorageModeShared]; // 6496
    _paeStatsPipe6517 = [self pipeline:lib name:@"px_pae_analyze6517"]; // 6517
    for (int paeI = 0; paeI < 2; paeI++) g_paeStatsBuf6517[paeI] = [_device newBufferWithLength:(NSUInteger)PX_PAE_CELLS6517 * 16 options:MTLResourceStorageModeShared]; // 6517
    _texDiagPipe6518 = [self pipeline:lib name:@"px_texdiag6518"]; // 6518
    _texDenSpatPipe6518 = [self pipeline:lib name:@"px_tex_denoise_spatial6518"]; // 6518
    _texDenTempPipe6518 = [self pipeline:lib name:@"px_tex_denoise_temporal6518"]; // 6518
    for (int texI = 0; texI < 2; texI++) g_texDiagBuf6518[texI] = [_device newBufferWithLength:(NSUInteger)PX_TEX_CELLS6518 * 12 * 4 options:MTLResourceStorageModeShared]; // 6518
    _gateMapPipe6520 = [self pipeline:lib name:@"px_gate_map6520"]; // 6520
    _storeNeutralPipe6523 = [self pipeline:lib name:@"px_store_p010_neutral"]; // 6523
    _storeNeutralLumaPipeA28 = [self pipeline:lib name:@"px_store_p010_neutral_luma"]; // A28
    _storeNeutralChromaPipeA28 = [self pipeline:lib name:@"px_store_p010_neutral_chroma"]; // A28
    _gateStatsPipe6520 = [self pipeline:lib name:@"px_gate_stats6520"]; // 6520
    for (int ggI = 0; ggI < 2; ggI++) { g_gateStatsBuf6520[ggI] = [_device newBufferWithLength:(NSUInteger)PX_GATE_CELLS6520 * 4 options:MTLResourceStorageModeShared]; g_nbrStatsBuf6522[ggI] = [_device newBufferWithLength:(NSUInteger)PX_GATE_CELLS6520 * 16 options:MTLResourceStorageModeShared]; } // 6520/6522
    _yuvLinPipe = [self pipeline:lib name:@"px_yuv_to_rgba_lin"]; // 6326
    _p010LinPipe = [self pipeline:lib name:@"px_store_p010_lin"]; // 6326
    g_pcCounterOK6534 = 0;
    {
        id<MTLCounterSet> pcTsSet6534 = nil;
        for (id<MTLCounterSet> cs in _device.counterSets) { if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) { pcTsSet6534 = cs; break; } }
        if (pcTsSet6534) {
            for (int pi = 0; pi < 4; pi++) {
                MTLCounterSampleBufferDescriptor *pd = [[MTLCounterSampleBufferDescriptor alloc] init];
                pd.counterSet = pcTsSet6534;
                pd.sampleCount = 64;
                pd.storageMode = MTLStorageModeShared;
                NSError *pe = nil;
                _pcSB6534[pi] = [_device newCounterSampleBufferWithDescriptor:pd error:&pe];
            }
            if (_pcSB6534[0] && _pcSB6534[1] && _pcSB6534[2] && _pcSB6534[3]) g_pcCounterOK6534 = 1;
        }
    }
    _detailPipe = [self pipeline:lib name:@"px_detail_transfer"];
    _detailSamePipeA30 = [self pipeline:lib name:@"px_detail_transfer_sameA30"]; // A30
    _detailWarpPipe = [self pipeline:lib name:@"px_detail_transfer_warp"]; // 6401
    _easuPipe = [self pipeline:lib name:@"px_easu"];
    _dnPipe = [self pipeline:lib name:@"px_denoise"];
    _cleanPipe = [self pipeline:lib name:@"px_clean"];
    _casPipe = [self pipeline:lib name:@"px_cas"];
    _refinePipe = [self pipeline:lib name:@"px_refine"];
    _clarityPipe = [self pipeline:lib name:@"px_clarity_metal"];
    _adaptPipe = [self pipeline:lib name:@"px_adaptive"];
    _deblockPipe = [self pipeline:lib name:@"px_deblock"];
    _tdenPipe = [self pipeline:lib name:@"px_tdenoise"];
    _tdFlowPipe = [self pipeline:lib name:@"px_tdflow"]; // IQ-014 Exp1 (nil-safe fallback to px_tdenoise)
    _tdMcPipe = [self pipeline:lib name:@"px_tdenoise_mc"];
    _aaPipe = [self pipeline:lib name:@"px_edgeaa"];
    _edgeAARefinePipe6527 = [self pipeline:lib name:@"px_edgeaa_refine"]; // 6527 EdgeAA+Refine fusioniert
    if (!_yuvPipe || !_bgraPipe || !_p010Pipe || !_rcasPipe || !_dnPipe) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Upscale] Pipeline creation failed");
        return self;
    }
    // SMAA in eigener Library: Fehler hier deaktivieren nur SMAA.
    _smaaReady = NO;
    NSError *smaaErr = nil;
    id<MTLLibrary> smaaLib = [_device newLibraryWithSource:PXSMAAShaderSource() options:nil error:&smaaErr];
    if (smaaLib) {
        _smaaEdgePipe = [self pipeline:smaaLib name:@"px_smaa_edges"];
        _smaaWeightPipe = [self pipeline:smaaLib name:@"px_smaa_weights"];
        _smaaFinalPipe = [self pipeline:smaaLib name:@"px_smaa_final"];
        _texSmaaArea = PXLoadSmaaTexture(_device, @"smaa-area");
        _texSmaaSearch = PXLoadSmaaTexture(_device, @"smaa-search");
        _smaaReady = (_smaaEdgePipe && _smaaWeightPipe && _smaaFinalPipe &&
                      _texSmaaArea && _texSmaaSearch);
        os_log(g_vdec_log, "[Upscale] SMAA ready=%d area=%dx%d search=%dx%d",
               _smaaReady, (int)_texSmaaArea.width, (int)_texSmaaArea.height,
               (int)_texSmaaSearch.width, (int)_texSmaaSearch.height);
    } else {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Upscale] SMAA compile failed: %{public}@",
                         smaaErr.localizedDescription);
    }
    CVReturn cvr = CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, _device, NULL, &_texCache);
    if (cvr != kCVReturnSuccess) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[FSR] Texture cache failed %d", (int)cvr);
        return self;
    }
    // A64.20: V2-Init CoreML-Restpfad vorbereiten (Modell wird erst bei px.a64Mode=1 geladen)
    atomic_init(&_a64Busy, 0); _a64NextSlot = 0;
    {
        NSError *a64Err = nil;
        id<MTLLibrary> a64Lib = [_device newLibraryWithSource:PXA64ShaderSource() options:nil error:&a64Err];
        if (a64Lib) {
            _a64PrePipe = [self pipeline:a64Lib name:@"px_a64_pre"];
            _a64PostPipe = [self pipeline:a64Lib name:@"px_a64_post"];
        } else {
            os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[A64] Shader compile failed: %{public}@", a64Err.localizedDescription ?: @"?");
        }
        _a64ModelURL = [NSBundle.mainBundle URLForResource:@"A64ResidualV2" withExtension:@"mlmodelc"];
        _a64Queue = dispatch_queue_create("px.a64.coreml", DISPATCH_QUEUE_SERIAL);
        _a64PredOpts = [MLPredictionOptions new];
        for (int s64 = 0; s64 < 2; s64++) {
            NSError *me = nil;
            MLMultiArray *ma = [[MLMultiArray alloc] initWithShape:@[@1, @5, @540, @960] dataType:MLMultiArrayDataTypeFloat16 error:&me];
            if (!ma) { os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[A64] MLMultiArray failed: %{public}@", me.localizedDescription ?: @"?"); continue; }
            MLDictionaryFeatureProvider *pr = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"input": ma} error:&me];
            id<MTLBuffer> ib = [_device newBufferWithBytesNoCopy:ma.dataPointer length:(NSUInteger)(5 * 540 * 960 * 2) options:MTLResourceStorageModeShared deallocator:nil];
            if (pr && ib) {
                if (s64 == 0) { _a64InMA0 = ma; _a64Providers0 = pr; _a64InBuf0 = ib; }
                else { _a64InMA1 = ma; _a64Providers1 = pr; _a64InBuf1 = ib; }
            }
        }
        MTLTextureDescriptor *ty64 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Unorm width:1920 height:1080 mipmapped:NO];
        ty64.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; ty64.storageMode = MTLStorageModePrivate;
        _a64WarmY = [_device newTextureWithDescriptor:ty64];
        MTLTextureDescriptor *tc64 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Unorm width:960 height:540 mipmapped:NO];
        tc64.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; tc64.storageMode = MTLStorageModePrivate;
        _a64WarmC = [_device newTextureWithDescriptor:tc64];
        MTLTextureDescriptor *tb64 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGR10A2Unorm width:2732 height:1537 mipmapped:NO];
        tb64.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; tb64.storageMode = MTLStorageModePrivate;
        _a64WarmBase = [_device newTextureWithDescriptor:tb64];
        MTLTextureDescriptor *ts64 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Unorm width:2732 height:1537 mipmapped:NO];
        ts64.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; ts64.storageMode = MTLStorageModePrivate;
        _a64ScratchYA = [_device newTextureWithDescriptor:ts64];
        _a64ScratchYB = [_device newTextureWithDescriptor:ts64];
        _a64YCopy = [_device newTextureWithDescriptor:ts64];
        _a64NonFiniteBuf = [_device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, _device, NULL, &_a64TexCache);
        os_log(g_vdec_log, "[A64] init pre=%d post=%d model=%{public}@ queue=%d in0=%d in1=%d",
               _a64PrePipe != nil, _a64PostPipe != nil, _a64ModelURL.lastPathComponent ?: @"missing", _a64Queue != nil, _a64InBuf0 != nil, _a64InBuf1 != nil);
    }
    // IQ-014 HEVC-Restoration v1 vorbereiten (Modell wird erst bei px.hevcRestore=1 geladen)
    {
        atomic_init(&_hcrBusy, 0);
        NSError *hcrErr = nil;
        id<MTLLibrary> hcrLib = [_device newLibraryWithSource:PXHcrShaderSource() options:nil error:&hcrErr];
        if (hcrLib) {
            _hcrPrePipe = [self pipeline:hcrLib name:@"px_hcr_pre"];
            _hcrPostPipe = [self pipeline:hcrLib name:@"px_hcr_post"];
        } else {
            os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[HCR] Shader compile failed: %{public}@", hcrErr.localizedDescription ?: @"?");
        }
        _hcrModelURL = [NSBundle.mainBundle URLForResource:@"HevcRestoreV1" withExtension:@"mlmodelc"];
        _hcrOpts = [MLPredictionOptions new];
        NSError *hme = nil;
        _hcrInMA = [[MLMultiArray alloc] initWithShape:@[@1, @1, @1080, @1920] dataType:MLMultiArrayDataTypeFloat16 error:&hme];
        if (_hcrInMA) {
            _hcrInProv = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"input": _hcrInMA} error:&hme];
            _hcrInBuf = [_device newBufferWithBytesNoCopy:_hcrInMA.dataPointer length:(NSUInteger)(1080 * 1920 * 2) options:MTLResourceStorageModeShared deallocator:nil];
        }
        MTLTextureDescriptor *hy = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Unorm width:1920 height:1080 mipmapped:NO];
        hy.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; hy.storageMode = MTLStorageModePrivate;
        _hcrYOut = [_device newTextureWithDescriptor:hy];
        os_log(g_vdec_log, "[HCR] init pre=%d post=%d model=%{public}@ inBuf=%d out=%d",
               _hcrPrePipe != nil, _hcrPostPipe != nil, _hcrModelURL.lastPathComponent ?: @"missing", _hcrInBuf != nil, _hcrYOut != nil);
    }
    _ready = YES;
    os_log(g_vdec_log, "[Upscale] MetalFX spatial scaler ready on %{public}@", _device.name);
    return self;
}

- (id<MTLComputePipelineState>)pipeline:(id<MTLLibrary>)lib name:(NSString *)name {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    NSError *err = nil;
    id<MTLComputePipelineState> p = [_device newComputePipelineStateWithFunction:fn error:&err];
    if (!p) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[FSR] %{public}@ pipeline: %{public}@", name, err.localizedDescription);
    }
    return p;
}

- (void)dealloc {
    if (_texCache) CVMetalTextureCacheFlush(_texCache, 0);
    if (_pool) CVPixelBufferPoolRelease(_pool);
#ifdef PX_HAVE_MAGICSR
    if (_magicHandle) {
        mc_nscaler_disable(_magicHandle);
        _magicHandle = NULL;
    }
#endif
}

- (void)resetTextures {
    _texYUV = nil;
    _texDn = nil;
    _texDn2 = nil;
    _texClean = nil;
    _texCas = nil;
    _texDeblock = nil;
    _texHistA = nil;
    _texHistB = nil;
    _histValid = NO;
    _texTmpHist[0] = nil; _texTmpHist[1] = nil; _tmpHistW = 0; _tmpHistH = 0; _tmpHistIdx = 0; _tmpReady = NO; // 6324
    if (_prevSrcPB) { CFRelease(_prevSrcPB); _prevSrcPB = NULL; } if (_flowTexCache) { CFRelease(_flowTexCache); _flowTexCache = NULL; } if (_flowTexHold) { CFRelease(_flowTexHold); _flowTexHold = NULL; } // 6328
    if (_flowPbA) { CFRelease(_flowPbA); _flowPbA = NULL; } if (_flowPbB) { CFRelease(_flowPbB); _flowPbB = NULL; } _flowPbW = 0; _flowPbH = 0; // 6330
    _useLinYuv = NO; // 6326
    _texRcas = nil;
    _texFinal = nil;
    _texPqOut = nil;
    if (_frozen) { CVPixelBufferRelease(_frozen); _frozen = NULL; }
    _texClarity = nil;
    _texSmaaPreEdges = nil;
    _texSmaaPreWeights = nil;
    _texSmaaPreOut = nil;
    _texRefine = nil;
    _texNisIn = nil;
    _texNisOut = nil;
    if (_nisHandle) { px_nis_destroy(_nisHandle); _nisHandle = NULL; }
    _texAiSdr = nil;
    _texAiUp = nil;
    _texAiUpA = nil;
    _texAiUpB = nil;
    atomic_store(&_aiHave, 0);
    atomic_store(&_aiBusy, 0);
    _texMagView = nil;
    _magViewW = _magViewH = 0;
    _texPost = nil;
    _postW = _postH = 0;
    _texAA = nil;
    _aaW = _aaH = 0;
    _texDualSepA17 = nil;
    _dualAW17 = _dualAH17 = 0;
    _mvTex = nil;
    _depthTex = nil;
    _tempW = _tempH = 0;
    _scaler = nil;
    _texW = _texH = _outW = _outH = 0;
#ifdef PX_HAVE_MAGICSR
    if (_magicHandle) {
        mc_nscaler_disable(_magicHandle);
        _magicHandle = NULL;
    }
    _magicSrcW = _magicSrcH = _magicOutW = _magicOutH = 0;
    _magicMode = 0;
    _magicSharpen = 0;
    _magicMSAA = 0;
    _magicTemporal = NO;
    _magicTemporalFrames = 0;
#endif
}

#ifdef PX_HAVE_MAGICSR
// MagicSR (MagicCode) spatial AI upscaling: the PXPlay custom-shader slot
// cannot express a neural model, so this is the optional experimental
// Metal upscaler. The caller owns the RGBA8 textures; the model file is
// loaded from the app bundle.
- (BOOL)ensureMagicSR:(int)sw srcH:(int)sh outW:(int)ow outH:(int)oh mode:(int)mode temporal:(BOOL)temporal {
    NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
    unsigned sharpen = (unsigned)MAX(0, MIN(5, (int)[ud integerForKey:@"px.magicSharpenLevel"]));
    unsigned msaa = [ud integerForKey:@"px.magicMSAA"] != 0 ? 1u : 0u;
    if (_magicHandle && _magicSrcW == sw && _magicSrcH == sh &&
        _magicOutW == ow && _magicOutH == oh && _magicMode == mode &&
        _magicSharpen == sharpen && _magicMSAA == msaa && _magicTemporal == temporal) {
        return YES;
    }
    if (_magicHandle) {
        mc_nscaler_disable(_magicHandle);
        _magicHandle = NULL;
    }
    NSString *model = [[NSBundle mainBundle] pathForResource:@"magic_sr_gpu_params" ofType:@"bin"];
    if (!model) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Upscale] MagicSR model missing from bundle");
        return NO;
    }
    ctrl_param_t ctrl;
    memset(&ctrl, 0, sizeof(ctrl));
    ctrl.input_type = INPUT_TEXTURE_RGB8Unorm;
    strncpy(ctrl.model_path, model.fileSystemRepresentation, sizeof(ctrl.model_path) - 1);
    ctrl.scaler_factor = (float)ow / (float)sw;
    if (temporal) {
        // Forschungsoption: temporaler MagicSR-Pfad. Braucht Motion Vectors +
        // Depth; der erste Prototyp uebergibt Null-Ressourcen und faellt bei
        // Ablehnung automatisch auf den spatialen Pfad zurueck.
        ctrl.alg_mode = (mode == 4) ? SR_BALANCED_MODE_FOR_GRAPHIC : SR_SPEED_MODE_FOR_GRAPHIC;
    } else {
        ctrl.alg_mode = (mode == 4) ? SR_BALANCED_MODE_FOR_IMAGE : SR_SPEED_MODE_FOR_IMAGE;
    }
    ctrl.backend = MAGIC_BACKEND_METAL;
    ctrl.log_level = MAGIC_LOG_ERROR;
    // 6252: vendor-eigene Qualitaetsstufen. spatial_sharpen_level 0..5 ist
    // eine RCAS/LUT-Stufe INNERHALB des Modells (besser als eine Schaerfung
    // nach dem Upscale). enable_msaa schaltet EASU2x + Lanczos3HV davor,
    // also echtes Supersampling fuer Anti-Aliasing.
    ctrl.spatial_sharpen_level = sharpen;
    ctrl.enable_msaa = msaa;
    ctrl.gpu_context.device = (__bridge void *)_device;
    ctrl.width = (unsigned)sw;
    ctrl.height = (unsigned)sh;
    int rc = mc_nscaler_control(&_magicHandle, MC_NSCALER_CMD_SET_PARAM, &ctrl, NULL);
    if ((rc != 0 || !_magicHandle) && (sharpen != 0 || msaa != 0)) {
        // 6253: Kein schwarzes Bild, falls das Modell eine Stufe nicht kennt.
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                         "[Upscale] MagicSR reject sharpen=%u msaa=%u (rc=%d) - Fallback ohne",
                         sharpen, msaa, rc);
        if (_magicHandle) { mc_nscaler_disable(_magicHandle); _magicHandle = NULL; }
        sharpen = 0; msaa = 0;
        ctrl.spatial_sharpen_level = 0;
        ctrl.enable_msaa = 0;
        rc = mc_nscaler_control(&_magicHandle, MC_NSCALER_CMD_SET_PARAM, &ctrl, NULL);
    }
    if (rc != 0 || !_magicHandle) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                         "[Upscale] MagicSR init failed rc=%d (%s)", rc, mc_nscaler_version());
        _magicHandle = NULL;
        return NO;
    }
    _magicSrcW = sw; _magicSrcH = sh;
    _magicOutW = ow; _magicOutH = oh;
    _magicMode = mode;
    _magicSharpen = sharpen;
    _magicMSAA = msaa;
    _magicTemporal = temporal;
    os_log(g_vdec_log, "[Upscale] MagicSR ready %dx%d -> %dx%d (%s, sharpen %u, msaa %u)",
           sw, sh, ow, oh, (mode == 4) ? "balanced" : "speed", sharpen, msaa);
    return YES;
}
#endif

- (void)ensureTexturesSrcW:(int)sw srcH:(int)sh outW:(int)ow outH:(int)oh tenBit:(BOOL)tenBit {
    int superRes = (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.superRes"];
    NSNumber *hdrAutoNum = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.hdrAuto"];
    BOOL hdrAuto = hdrAutoNum ? [hdrAutoNum boolValue] : YES;
    // Tone-Mapping entfernt: MagicSR laeuft nur auf echten 8-Bit-SDR-Quellen.
    BOOL magic = (superRes == 3 || superRes == 4) && !tenBit;
    if (magic) tenBit = NO; // MagicSR image path is RGBA8/LDR
    // 6321: optionales Float-Zwischenformat (px.floatMid, Standard AUS). Die
    // Sonden-Abfrage laeuft einmalig und merkt sich das Ergebnis in Defaults.
    NSUserDefaults *udF = [NSUserDefaults standardUserDefaults];
    if (tenBit && !magic && [udF boolForKey:@"px.floatMid"]
        && [udF objectForKey:@"px.floatMidOK"] == nil && @available(iOS 16.0, *)) {
        MTLFXSpatialScalerDescriptor *probe = [[MTLFXSpatialScalerDescriptor alloc] init];
        probe.inputWidth = sw; probe.inputHeight = sh;
        probe.outputWidth = ow; probe.outputHeight = oh;
        probe.colorTextureFormat = MTLPixelFormatRGBA16Float;
        probe.outputTextureFormat = MTLPixelFormatRGBA16Float;
        probe.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeLinear;
        id<MTLFXSpatialScaler> probeScaler = [probe newSpatialScalerWithDevice:_device];
        [udF setBool:(probeScaler != nil) forKey:@"px.floatMidOK"];
    }
    BOOL wantFloat = tenBit && !magic && [udF boolForKey:@"px.floatMid"]
                     && [udF boolForKey:@"px.floatMidOK"];
    // 6326: HDR-Linear-Sonde (Scaler muss RGBA16F im HDR-Modus erstellen koennen)
    BOOL hdrLinWanted = tenBit && !magic && [udF boolForKey:@"px.hdrLinear"];
    static BOOL probedLin6455 = NO;
    if (hdrLinWanted && !probedLin6455 && @available(iOS 16.0, *)) { probedLin6455 = YES; // 6455 Selbstheilung: auch bei gespeichertem NO einmal pro Start proben
        MTLFXSpatialScalerDescriptor *probeL = [[MTLFXSpatialScalerDescriptor alloc] init];
        probeL.inputWidth = sw; probeL.inputHeight = sh;
        probeL.outputWidth = ow; probeL.outputHeight = oh;
        probeL.colorTextureFormat = MTLPixelFormatRGBA16Float;
        probeL.outputTextureFormat = MTLPixelFormatRGBA16Float;
        probeL.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeHDR;
        id<MTLFXSpatialScaler> probeLin = [probeL newSpatialScalerWithDevice:_device];
        [udF setBool:(probeLin != nil) forKey:@"px.hdrLinearOK"];
    }
    BOOL wantLin = hdrLinWanted && [udF boolForKey:@"px.hdrLinearOK"] && _yuvLinPipe && _p010LinPipe;
    BOOL fmtFallback = [udF boolForKey:@"px.mfxFmtFallback"];
    MTLPixelFormat want = magic ? MTLPixelFormatRGBA8Unorm
                                : ((wantFloat || wantLin) ? MTLPixelFormatRGBA16Float
                                             : (fmtFallback ? MTLPixelFormatBGRA8Unorm
                                                            : (tenBit ? MTLPixelFormatBGR10A2Unorm : MTLPixelFormatBGRA8Unorm)));
    if (_srcTenBit != tenBit || _intermediateFormat != want) {
        _srcTenBit = tenBit;
        [self resetTextures];
        // PXPlay uses 10-bit through the MetalFX path; BGR10A2 keeps the HDR
        // precision instead of quantising PQ to 8 bit. MagicSR needs RGBA8.
        _intermediateFormat = want;
    }
    if (_intermediateFormat == 0) {
        _intermediateFormat = want;
    }
    _useLinYuv = wantLin && (_intermediateFormat == MTLPixelFormatRGBA16Float); // 6326
    g_linActive6455 = _useLinYuv ? 1 : 0; // 6455
    if (!_texYUV || _texW != sw || _texH != sh) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                                                      width:sw height:sh mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        d.storageMode = MTLStorageModePrivate;
        _texYUV = [_device newTextureWithDescriptor:d];
        _texYUV2 = [_device newTextureWithDescriptor:d]; // 6421 Pingpong
        MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                                                      width:sw height:sh mipmapped:NO];
        dd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        dd.storageMode = MTLStorageModePrivate;
        _texDn = [_device newTextureWithDescriptor:dd];
        _texDn2 = [_device newTextureWithDescriptor:dd];
        _texClean = [_device newTextureWithDescriptor:dd];
        _texCas = [_device newTextureWithDescriptor:dd];
        _texDeblock = [_device newTextureWithDescriptor:dd];
        _texHistA = [_device newTextureWithDescriptor:dd];
        _texHistB = [_device newTextureWithDescriptor:dd];
        _texTdPrevRaw = [_device newTextureWithDescriptor:dd]; // IQ-014 Exp1
        _tdPrevRawValid = NO;
        _histW = sw; _histH = sh; _histValid = NO;
        _texW = sw; _texH = sh;
        _scaler = nil;
    }
    if (!_texRcas || _outW != ow || _outH != oh || (!magic && !_scaler) || !_texFinal) {
        MTLTextureDescriptor *d2 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                                                       width:ow height:oh mipmapped:NO];
        d2.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
        d2.storageMode = MTLStorageModePrivate;
        _texRcas = [_device newTextureWithDescriptor:d2];
        MTLTextureDescriptor *d3 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                                                       width:ow height:oh mipmapped:NO];
        d3.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        d3.storageMode = MTLStorageModePrivate;
        _texFinal = [_device newTextureWithDescriptor:d3];
        _outW = ow; _outH = oh;
        _tInitDone = NO; // A42: DRS-Resize -> alle Temporal-/SpatOut-Texturen im selben Frame mit neuer Groesse neu erzeugen (saubere History, _tResetPending wird dort gesetzt)
        if (!magic && @available(iOS 16.0, *)) {
            MTLFXSpatialScalerDescriptor *desc = [[MTLFXSpatialScalerDescriptor alloc] init];
            desc.inputWidth = sw;
            desc.inputHeight = sh;
            desc.outputWidth = ow;
            desc.outputHeight = oh;
            desc.colorTextureFormat = _intermediateFormat;
            desc.outputTextureFormat = _intermediateFormat;
            // 6170: perceptual re-gammas the values, which bends PQ/10-bit HDR.
            // Linear leaves the code values untouched; SDR 8-bit keeps perceptual.
            BOOL hdrFmt = (_intermediateFormat == MTLPixelFormatRGBA16Float ||
                           _intermediateFormat == MTLPixelFormatBGR10A2Unorm);
            BOOL linFmt6351 = wantLin && (_intermediateFormat == MTLPixelFormatRGBA16Float); // 6351
            desc.colorProcessingMode = linFmt6351 ? MTLFXSpatialScalerColorProcessingModeLinear
                                             : (hdrFmt ? MTLFXSpatialScalerColorProcessingModeHDR
                                             : MTLFXSpatialScalerColorProcessingModePerceptual); // 6351: Linear-Pfad als Linear deklarieren
            _scaler = [desc newSpatialScalerWithDevice:_device];
            if (!_scaler && hdrFmt) { // 6325: HDR-Modus abgelehnt -> Linear als Fallback
                desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeLinear;
                _scaler = [desc newSpatialScalerWithDevice:_device];
            }
            if (!_scaler && _intermediateFormat == MTLPixelFormatRGBA16Float) {
                // 6321: Float wurde sondiert, scheitert aber mit dieser Groesse -> BGR10A2.
                os_log(g_vdec_log, "[Upscale] RGBA16F MetalFX unsupported, falling back to BGR10A2");
                [[NSUserDefaults standardUserDefaults] setBool:NO forKey:@"px.floatMidOK"];
                [[NSUserDefaults standardUserDefaults] setBool:NO forKey:@"px.hdrLinearOK"]; // 6326
                [self resetTextures];
                [self ensureTexturesSrcW:sw srcH:sh outW:ow outH:oh tenBit:tenBit];
            } else if (!_scaler && _intermediateFormat == MTLPixelFormatBGR10A2Unorm) {
                // Some iPadOS builds reject 10-bit MetalFX; fall back to 8-bit
                // instead of losing the upscaler entirely.
                os_log(g_vdec_log, "[Upscale] BGR10A2 MetalFX unsupported, falling back to BGRA8");
                // 6321: Fallback merken, sonst dreht sich die Rekursion im Kreis.
                [[NSUserDefaults standardUserDefaults] setBool:YES forKey:@"px.mfxFmtFallback"];
                _intermediateFormat = MTLPixelFormatBGRA8Unorm;
                [self resetTextures];
                [self ensureTexturesSrcW:sw srcH:sh outW:ow outH:oh tenBit:tenBit];
            }
        }
    }
}

static CVPixelBufferRef g_pMidPB = NULL; static BOOL g_pMidReady = NO; // 6338
static CMTime g_pPrevPts = {0, 1, 0, 0}; static BOOL g_pPrevPtsValid = NO; // 6338
static long long g_pInterpFrames = 0; // 6338fix
static BOOL g_directPresented = NO; // 6356
static __weak CAMetalLayer *g_pLayerRef; // 6359fix
- (CVPixelBufferRef)newOutputBuffer:(int)w h:(int)h tenBit:(BOOL)tenBit CF_RETURNS_RETAINED {
    OSType fmt = tenBit ? kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange : kCVPixelFormatType_32BGRA;
    if (_pool && (_poolW != w || _poolH != h || _poolFmt != fmt)) {
        CVPixelBufferPoolRelease(_pool);
        _pool = NULL;
    }
    if (!_pool) {
        NSDictionary *attrs = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(fmt),
            (id)kCVPixelBufferWidthKey: @(w),
            (id)kCVPixelBufferHeightKey: @(h),
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
            (id)kCVPixelBufferMetalCompatibilityKey: @YES,
            (id)kCVPixelBufferPoolMinimumBufferCountKey: @3
        };
        CVReturn cvr = CVPixelBufferPoolCreate(kCFAllocatorDefault, NULL, (__bridge CFDictionaryRef)attrs, &_pool);
        if (cvr != kCVReturnSuccess) return NULL;
        _poolW = w; _poolH = h; _poolFmt = fmt;
    }
    CVPixelBufferRef pb = NULL;
    if (CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, _pool, &pb) != kCVReturnSuccess) return NULL;
    return pb;
}

// 6311: SMAA vor der Skalierung. Die 1080p-Kanten werden geglaettet, bevor
// MetalFX sie 2x vergroessert - danach gibt es keine 2-px-Treppen mehr.
- (id<MTLTexture>)smaaPrePass:(id<MTLTexture>)src cb:(id<MTLCommandBuffer>)cb w:(int)w h:(int)h {
    if (!_texSmaaPreEdges || _smaaPreW != w || _smaaPreH != h) {
        _texSmaaPreEdges = nil; _texSmaaPreWeights = nil; _texSmaaPreOut = nil;
        MTLTextureDescriptor *ed = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRG8Unorm width:w height:h mipmapped:NO];
        ed.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        ed.storageMode = MTLStorageModePrivate;
        _texSmaaPreEdges = [_device newTextureWithDescriptor:ed];
        MTLTextureDescriptor *wd = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
        wd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        wd.storageMode = MTLStorageModePrivate;
        _texSmaaPreWeights = [_device newTextureWithDescriptor:wd];
        MTLTextureDescriptor *od = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:_intermediateFormat width:w height:h mipmapped:NO];
        od.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        od.storageMode = MTLStorageModePrivate;
        _texSmaaPreOut = [_device newTextureWithDescriptor:od];
        _smaaPreW = w; _smaaPreH = h;
    }
    if (!_texSmaaPreEdges || !_texSmaaPreWeights || !_texSmaaPreOut) return src;

    uint32_t sz[2] = { (uint32_t)w, (uint32_t)h };
    int q = (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.smaaQuality"];
    if (q < 0) q = 0;
    if (q > 3) q = 3;
    float threshold = (q == 0) ? 0.10f : ((q == 1) ? 0.075f : 0.05f);
    int maxSteps = (q == 0) ? 4 : ((q == 1) ? 8 : ((q == 2) ? 16 : 32));
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setTexture:src atIndex:0];
    [enc setTexture:_texSmaaPreEdges atIndex:1];
    [enc setBytes:&sz length:sizeof(sz) atIndex:0];
    [enc setBytes:&threshold length:sizeof(threshold) atIndex:1];
    [self dispatch:enc pipe:_smaaEdgePipe w:w h:h];
    [enc endEncoding];

    float m[4] __attribute__((aligned(16))) = { 1.0f / (float)w, 1.0f / (float)h,
                   (float)w, (float)h };
    enc = [cb computeCommandEncoder];
    [enc setTexture:_texSmaaPreEdges atIndex:0];
    [enc setTexture:_texSmaaArea atIndex:1];
    [enc setTexture:_texSmaaSearch atIndex:2];
    [enc setTexture:_texSmaaPreWeights atIndex:3];
    [enc setBytes:&m length:sizeof(m) atIndex:0];
    [enc setBytes:&maxSteps length:sizeof(maxSteps) atIndex:1];
    [self dispatch:enc pipe:_smaaWeightPipe w:w h:h];
    [enc endEncoding];

    enc = [cb computeCommandEncoder];
    [enc setTexture:src atIndex:0];
    [enc setTexture:_texSmaaPreWeights atIndex:1];
    [enc setTexture:_texSmaaPreOut atIndex:2];
    [enc setBytes:&m length:sizeof(m) atIndex:0];
    [self dispatch:enc pipe:_smaaFinalPipe w:w h:h];
    [enc endEncoding];
    return _texSmaaPreOut;
}

- (void)dispatch:(id<MTLComputeCommandEncoder>)enc pipe:(id<MTLComputePipelineState>)pipe w:(int)w h:(int)h {
    [enc setComputePipelineState:pipe];
    NSUInteger tw = pipe.threadExecutionWidth;
    NSUInteger th = MAX(1, MIN(pipe.maxTotalThreadsPerThreadgroup / tw, 8));
    [enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
}


extern void PXVisionSubmit(CVPixelBufferRef src, int32_t acc, int32_t frameNo); // 6396fix8 + 6451
extern void PXPiperSubmit(CVPixelBufferRef src); // 6398
extern CVPixelBufferRef PXPiperLatest(void);
extern uint64_t PXPiperDivisor(void);
extern uint64_t PXPiperGen(void); // 6526 monotone Piper-Generation
extern int32_t PXPiperOK(void);
extern double PXPiperMs(void);
extern int32_t PXPiperInW(void);
extern int32_t PXPiperInH(void);
extern int32_t PXPiperBusy(void); // 6482 Single-Flight-Abfrage
extern int32_t PXVisionOK(void);
extern uint32_t PXVisionFmt(void);
extern void *PXVisionSnapshotRetain(uint64_t *divisor, uint64_t *generation, int32_t *frameNo, int32_t *valid, int32_t currentFrameNo, int32_t maxAgeFrames); // A57.1: atomarer Snapshot (PixelBuffer +1 retained) inkl. Max-Age
extern void PXVisionInvalidateSession(void); // A57.1: Session-/Epoch-Invalidierung bei Vision-Aus
static _Atomic uint64_t g_visionConvFailedGenA57 = 0; // A57.1: CB-Fehler einer Konvertierungs-Generation (Handler-Thread) -> Render-Queue invalidiert
static const int32_t kPXMaxVisionAgeFramesA57 = 12; // A57.1: max. Alter eines Vision-Ergebnisses in Render-Frames (~400 ms bei ~30 unique/s)
extern void PXA62ProbeRun(CVPixelBufferRef prevPB, CVPixelBufferRef curPB, int32_t outW, int32_t outH); // A62: diagnostischer VTFrameProcessor-Probe (Optical Flow + Low-Latency SR), kein Renderpfad-Einfluss
static CVPixelBufferRef g_a62PrevSrc = NULL; // A62: voriges Quellframe (retained) fuer den Paar-Probe-Lauf
static int g_a62StateA62 = 0; // A62: 0=idle/armbar, 1=Probe laeuft

static int64_t g_lastFlowSubmitFrame_6445 = -1000; // 6445 (vor submitVisionFlow deklariert)
static double g_lastStage1Ms6458 = 0; // 6458 Mirror fuer Submit-Gate
- (void)submitVisionFlow:(CVPixelBufferRef)src { // 6396fix8: C-Bridge
    if (!src) return;
    static uint64_t submitN = 0; // 6399
    int every = (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.tempVisionEvery"]; // 6399
    if (every < 1) every = 1;
    if (every > 1 && (++submitN % (uint64_t)every) != 0) return; // 6399 Drossel gegen Mikroruckler
    int acc = (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.tempVisionAcc"];
    g_lastFlowSubmitFrame_6445 = (int64_t)_tFrame; // 6445
    PXVisionSubmit(src, acc, (int32_t)_tFrame); // 6451 frame-genauer Divisor
}

static double g_rendCpuMs, g_rendStage1Ms, g_rendStage2Ms; // 6413 aus 6412: GPU-Stufenzeiten (vor Renderpfad, CI-Fix)
static double g_rendRing6478[240]; static int g_rendRingIdx6478 = 0, g_rendRingN6478 = 0; static uint64_t g_rendOver33W6478 = 0, g_rendOver40W6478 = 0, g_rendOver50W6478 = 0;
static int PXCmpD6478(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x < y) ? -1 : ((x > y) ? 1 : 0); } // 6478
// 6482 Adaptive Piper-Deferral + Attribution
static BOOL g_piperPressure6482 = NO; static CFAbsoluteTime g_piperCalmSince6482 = 0; static double g_lastP95Render6482 = 0;
static uint64_t g_pPiperStarted6482 = 0, g_pPiperDeferred6482 = 0, g_pSecLastPiperStarted6482 = 0, g_pSecLastPiperDeferred6482 = 0;
static double g_piperDoneEst6482 = 0; static BOOL g_hasPendingUnique6482 = NO;
static int g_contHWM6482 = 0; static uint64_t g_pContOverflow6482 = 0, g_pSecLastContOverflow6482 = 0;
static double g_s1Ring6482[240], g_s2Ring6482[240]; static int g_s1Idx6482 = 0, g_s1N6482 = 0, g_s2Idx6482 = 0, g_s2N6482 = 0;
// 6483 Event-Ring + kurzes Druckfenster + Burst-Zaehler
static int g_calmWins6483 = 0; static double g_p95_1s6483 = 0;
static int g_presWins6502 = 0; // 6502: aufeinanderfolgende belastete 1s-Fenster (Druck-Eintritt erst ab 2)
static double g_winRend6483[128]; static int g_winRendN6483 = 0;
static int g_over33RunW6483 = 0, g_over33RunMaxW6483 = 0;
static double g_lastRenderTotal6483 = 0, g_lastS1_6483 = 0, g_lastS2_6483 = 0;
static uint64_t g_lastRenderFrameID6483 = 0; // A42: Completion-Generation zu g_lastRenderTotal6483
static os_unfair_lock g_renderSnapshotLockA42 = OS_UNFAIR_LOCK_INIT; // A42: Wert+ID nur gemeinsam unter Lock lesen/schreiben
static void PXPublishRenderSnapshotA42(double v6483) { os_unfair_lock_lock(&g_renderSnapshotLockA42); g_lastRenderTotal6483 = v6483; g_lastRenderFrameID6483++; os_unfair_lock_unlock(&g_renderSnapshotLockA42); }
static void PXReadRenderSnapshotA42(double *v6483, uint64_t *id6483) { os_unfair_lock_lock(&g_renderSnapshotLockA42); *v6483 = g_lastRenderTotal6483; *id6483 = g_lastRenderFrameID6483; os_unfair_lock_unlock(&g_renderSnapshotLockA42); }
typedef struct { uint64_t uid; double ptsMs; double tEvt; float renderMs, s1, s2, flowMs; int flags; int cont; int pend; int pip; } PXEv6483;
static PXEv6483 g_evRing6483[256]; static int g_evIdx6483 = 0, g_evCount6483 = 0;
static BOOL g_piperSlowResume6484 = NO; // 6484 erster Piper-Submit nach Druckende erst nach >=1500 ms
typedef struct { uint64_t seq; double ptsMs; double tArr; float mean8, frac; int maxCell8, cluster, tileCluster, hires; int cls; double rawPtsMs, gridPtsMs, phaseErrMs; long long slot; long long rawSlot; int monoFix; double flowMag; } PXIn6484;
typedef struct { double ptsMs; long long slot; int tag; uint64_t srcUid; long long srcSlot; double t; } PXOut6486;
static PXOut6486 g_outRing6486[256]; static int g_outIdx6486 = 0, g_outCount6486 = 0; static int g_gridActive6485 = 0;
static long long g_lastRawSlot6485 = -1; static int g_lastMonotonicFixed6485 = 0; static long long g_uidSlotMap6486[64]; // 6486 Slot-Map UID->Unique-Slot
static uint64_t g_pShed6487 = 0, g_pSecLastShed6487 = 0; static int g_shedLast6487 = 0; // 6487 Stage-2-Shedding unter Druck
static int g_shedFrame6487 = 0; // 6487 Frame-Flag fuer RCAS-Pass ausserhalb des inneren Blocks
// A45 Diagnose: vier Einzelvarianten (EdgeAA-Bypass, Refine-Bypass, Detail-Flat-Gate-Bypass, Temporal AutoExposure). Default alle 0 = Originalpfad.
// Bei mehr als einer aktiven Variante: Konflikt -> Originalpfad, keine Variante wird ausgefuehrt.
static uint64_t g_a45ConflictFramesA45 = 0; static int g_a45ModeLastA45 = 0; static int g_a45ConflictLogStateA45 = 0; // Modus je Frame: 0=Original,1=v1,2=v2,3=v3,4=v4,-1=Konflikt
static int g_a45TALastBuiltA45 = 0; // A45 v4: AutoExposure-Flag des zuletzt gebauten Temporal-Scalers
// 6490 Temporale Stabilitaet: 32x18-Luma-Gitter Input (unique) vs Output (unique) ueber Zeit
static uint8_t g_prevInGrid6490[32*18], g_prevOutGrid6490[32*18]; static BOOL g_prevInValid6490 = NO, g_prevOutValid6490 = NO;
static double g_tInMeanSum6490 = 0, g_tOutMeanSum6490 = 0, g_tInFracSum6490 = 0, g_tOutFracSum6490 = 0; static uint64_t g_tInNw6490 = 0, g_tOutNw6490 = 0; static int g_tInP95Max6490 = 0, g_tOutP95Max6490 = 0;
static void PXSampleGrid6490(CVPixelBufferRef buf, uint8_t *outGrid) {
    memset(outGrid, 0, 32*18);
    if (!buf) return;
    if (CVPixelBufferLockBaseAddress(buf, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;
    if (CVPixelBufferGetPlaneCount(buf) >= 2) {
        const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(buf, 0);
        size_t stride = CVPixelBufferGetBytesPerRowOfPlane(buf, 0);
        int pw = (int)CVPixelBufferGetWidthOfPlane(buf, 0), ph = (int)CVPixelBufferGetHeightOfPlane(buf, 0);
        OSType fmt = CVPixelBufferGetPixelFormatType(buf);
        BOOL is10 = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);
        if (base && pw > 0 && ph > 0) { for (int gy = 0; gy < 18; gy++) for (int gx = 0; gx < 32; gx++) { int px = (int)((gx + 0.5) * (double)pw / 32.0); if (px >= pw) px = pw - 1; int py = (int)((gy + 0.5) * (double)ph / 18.0); if (py >= ph) py = ph - 1; int v; if (is10) { const uint16_t *r16 = (const uint16_t *)(base + (size_t)py * stride); v = (int)((r16[px] >> 6) >> 2); } else { v = (int)base[(size_t)py * stride + px]; } outGrid[gy * 32 + gx] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v)); } }
    }
    CVPixelBufferUnlockBaseAddress(buf, kCVPixelBufferLock_ReadOnly);
}
static void PXDiffGrid6490(const uint8_t *cur, const uint8_t *prev, double *meanOut, int *p95Out, double *fracOut) {
    int hist[256]; memset(hist, 0, sizeof(hist)); long sum = 0; int chg = 0;
    for (int i = 0; i < 32 * 18; i++) { int d = (int)cur[i] - (int)prev[i]; if (d < 0) d = -d; sum += d; hist[d]++; if (d > 6) chg++; }
    *meanOut = (double)sum / (double)(32 * 18);
    int want = (int)(32 * 18 * 0.95), acc = 0, p95 = 0; for (int b = 0; b < 256; b++) { acc += hist[b]; if (acc >= want) { p95 = b; break; } }
    *p95Out = p95; *fracOut = (double)chg / (double)(32 * 18);
}
static void PXUpdateInTemporal6490(CVPixelBufferRef inBuf) {
    uint8_t g[32*18]; PXSampleGrid6490(inBuf, g);
    if (g_prevInValid6490) { double m = 0, f = 0; int p = 0; PXDiffGrid6490(g, g_prevInGrid6490, &m, &p, &f); g_tInMeanSum6490 += m; g_tInFracSum6490 += f; g_tInNw6490++; if (p > g_tInP95Max6490) g_tInP95Max6490 = p; }
    memcpy(g_prevInGrid6490, g, sizeof(g)); g_prevInValid6490 = YES;
}
static void PXUpdateOutTemporal6490(CVPixelBufferRef outBuf) {
    uint8_t g[32*18]; PXSampleGrid6490(outBuf, g);
    if (g_prevOutValid6490) { double m = 0, f = 0; int p = 0; PXDiffGrid6490(g, g_prevOutGrid6490, &m, &p, &f); g_tOutMeanSum6490 += m; g_tOutFracSum6490 += f; g_tOutNw6490++; if (p > g_tOutP95Max6490) g_tOutP95Max6490 = p; }
    memcpy(g_prevOutGrid6490, g, sizeof(g)); g_prevOutValid6490 = YES;
}
// 6496 MV-Diagnose: Vision-Flow-Rohwerte und finale Motion-Textur (was MetalFX erhaelt)
static double g_flMeanAbsX6496 = 0, g_flMeanAbsY6496 = 0, g_flMaxX6496 = 0, g_flMaxY6496 = 0, g_flCtrX6496 = 0, g_flCtrY6496 = 0, g_flAtMaxX6496 = 0, g_flAtMaxY6496 = 0; static int g_flAtMaxGX6496 = 0, g_flAtMaxGY6496 = 0, g_flN6496 = 0; static uint64_t g_flDiv6496 = 1;
static double g_mvMeanAbsX6496 = 0, g_mvMeanAbsY6496 = 0, g_mvMaxAbsX6496 = 0, g_mvMaxAbsY6496 = 0, g_mvCtrX6496 = 0, g_mvCtrY6496 = 0, g_mvMeanLen6496 = 0, g_mvMaxLen6496 = 0; static int g_mvDense6496 = 0, g_mvN6496 = 0, g_mvTexW6496 = 0, g_mvTexH6496 = 0;
static int g_tpMoveStep6496 = 0, g_tpMoveMode6496 = 0;
static char g_flGrid6497[4096] = ""; static double g_flBigFrac6497 = 0; // 6497 Flow-Feld 12x7-Dump + Anteil Zellen |fx|+|fy|>1
static void PXMeasureVisionFlow6496(CVPixelBufferRef pb, uint64_t div) {
    if (!pb) return;
    if (CVPixelBufferGetPixelFormatType(pb) != kCVPixelFormatType_128RGBAFloat) return;
    if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;
    int gw = (int)CVPixelBufferGetWidth(pb), gh = (int)CVPixelBufferGetHeight(pb);
    size_t stride = CVPixelBufferGetBytesPerRow(pb);
    const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(pb);
    if (base && gw >= 8 && gh >= 8) {
        double sx = 0, sy = 0, mxx = 0, mxy = 0, ctrx = 0, ctry = 0, atx = 0, aty = 0; float best = -1; int bgx = 0, bgy = 0; int n = 0, big6497 = 0; // 6497
        for (int y = 0; y < gh; y++) { const float *row = (const float *)(base + (size_t)y * stride); for (int x = 0; x < gw; x++) { float fx = row[x * 4], fy = row[x * 4 + 1]; sx += fabsf(fx); sy += fabsf(fy); if (fabsf(fx) > mxx) mxx = fabsf(fx); if (fabsf(fy) > mxy) mxy = fabsf(fy); if (fabsf(fx) + fabsf(fy) > 1.0f) big6497++; float l2 = fx * fx + fy * fy; if (l2 > best) { best = l2; bgx = x; bgy = y; atx = fx; aty = fy; } if (x == gw / 2 && y == gh / 2) { ctrx = fx; ctry = fy; } n++; } }
        if (n > 0) { g_flMeanAbsX6496 = sx / n; g_flMeanAbsY6496 = sy / n; g_flMaxX6496 = mxx; g_flMaxY6496 = mxy; g_flCtrX6496 = ctrx; g_flCtrY6496 = ctry; g_flAtMaxX6496 = atx; g_flAtMaxY6496 = aty; g_flAtMaxGX6496 = bgx; g_flAtMaxGY6496 = bgy; g_flDiv6496 = div; g_flN6496++; g_flBigFrac6497 = (double)big6497 / (double)n; char gbuf6497[4096]; int gp6497 = 0; for (int gy = 0; gy < 7; gy++) { int sy = (int)(((double)gy + 0.5) * (double)gh / 7.0); if (sy >= gh) sy = gh - 1; const float *grow = (const float *)(base + (size_t)sy * stride); for (int gx = 0; gx < 12; gx++) { int sxp = (int)(((double)gx + 0.5) * (double)gw / 12.0); if (sxp >= gw) sxp = gw - 1; float fx = grow[sxp * 4], fy = grow[sxp * 4 + 1]; gp6497 += snprintf(gbuf6497 + gp6497, sizeof(gbuf6497) - (size_t)gp6497, "%s%.2f/%.2f", (gy == 0 && gx == 0) ? "" : ",", fx, fy); } } @synchronized ([NSNull null]) { strncpy(g_flGrid6497, gbuf6497, sizeof(g_flGrid6497) - 1); g_flGrid6497[sizeof(g_flGrid6497) - 1] = 0; } }
    }
    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
}
static void PXMeasureMVStats6496(id<MTLBuffer> buf, int dense, int tw, int th) {
    if (!buf) return;
    const float *p = (const float *)[buf contents];
    if (!p) return;
    double sx = 0, sy = 0, mx = 0, my = 0, sl = 0, ml = 0, cx = 0, cy = 0; int n = 0;
    for (int y = 0; y < 36; y++) for (int x = 0; x < 64; x++) { const float *q = p + (size_t)(y * 64 + x) * 4; double ax = fabsf(q[0]), ay = fabsf(q[1]), l = q[2]; sx += ax; sy += ay; sl += l; if (ax > mx) mx = ax; if (ay > my) my = ay; if (l > ml) ml = l; if (x == 32 && y == 18) { cx = q[0]; cy = q[1]; } n++; }
    if (n > 0) { g_mvMeanAbsX6496 = sx / n; g_mvMeanAbsY6496 = sy / n; g_mvMaxAbsX6496 = mx; g_mvMaxAbsY6496 = my; g_mvMeanLen6496 = sl / n; g_mvMaxLen6496 = ml; g_mvCtrX6496 = cx; g_mvCtrY6496 = cy; g_mvDense6496 = dense; g_mvTexW6496 = tw; g_mvTexH6496 = th; g_mvN6496++; }
}
// 6492 Quell-Luminanz-Histogramm in absoluten Nits (decodierter Input vor MetalFX)
static uint32_t g_srcHist6492[1024]; static uint64_t g_srcHistN6492 = 0; static float g_pqNits6492[1024]; static BOOL g_pqNitsReady6492 = NO;
static float PXCode10ToNits6492(int c10) {
    if (!g_pqNitsReady6492) { for (int i = 0; i < 1024; i++) { double n = (double)i / 1023.0; double ep = pow(n, 1.0 / 78.84375); double num = fmax(ep - 0.8359375, 0.0); double den = 18.8515625 - 18.6875 * ep; double r = (den > 1e-9) ? (num / den) : 0.0; double nits = 10000.0 * pow(r, 1.0 / 0.1593017578125); g_pqNits6492[i] = (float)nits; } g_pqNitsReady6492 = YES; }
    return g_pqNits6492[c10 < 0 ? 0 : (c10 > 1023 ? 1023 : c10)];
}
static void PXAccumulateSrcHist6492(CVPixelBufferRef buf) {
    if (!buf) return;
    if (CVPixelBufferLockBaseAddress(buf, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;
    if (CVPixelBufferGetPlaneCount(buf) >= 2) {
        const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(buf, 0);
        size_t stride = CVPixelBufferGetBytesPerRowOfPlane(buf, 0);
        int pw = (int)CVPixelBufferGetWidthOfPlane(buf, 0), ph = (int)CVPixelBufferGetHeightOfPlane(buf, 0);
        OSType fmt = CVPixelBufferGetPixelFormatType(buf);
        BOOL is10 = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);
        if (base && pw >= 48 && ph >= 27) { for (int gy = 0; gy < 27; gy++) for (int gx = 0; gx < 48; gx++) { int px = (int)((gx + 0.5) * (double)pw / 48.0); if (px >= pw) px = pw - 1; int py = (int)((gy + 0.5) * (double)ph / 27.0); if (py >= ph) py = ph - 1; int c10; if (is10) { const uint16_t *r16 = (const uint16_t *)(base + (size_t)py * stride); c10 = (int)(r16[px] >> 6); } else { c10 = ((int)base[(size_t)py * stride + px]) << 2; } if (c10 < 0) c10 = 0; if (c10 > 1023) c10 = 1023; g_srcHist6492[c10]++; g_srcHistN6492++; } }
    }
    CVPixelBufferUnlockBaseAddress(buf, kCVPixelBufferLock_ReadOnly);
}
// 6485 Phase-Locked 60-Hz-PTS-Gitter (Host-Uhr, Timebase/Lead unveraendert)
static double g_gridEpoch6485 = -1.0; static long long g_gridLastSlot6485 = -1; static uint64_t g_pSlotSkip6485 = 0, g_pSecLastSlotSkip6485 = 0, g_pMonotonicFix6485 = 0, g_pSecLastMonotonicFix6485 = 0; static double g_lastPhaseErrMs6485 = 0, g_lastRawPtsMs6485 = 0, g_lastGridPtsMs6485 = 0; static long long g_lastSlot6485 = -1;
static PXIn6484 g_inRing6484[256]; static int g_inIdx6484 = 0, g_inCount6484 = 0;
static uint64_t g_spike1_6441, g_spike1Reset_6441, g_spike2_6441, g_spike2Pip_6441; // 6441 Spitzen-Ursachen
static uint64_t g_spikeSub0_6445, g_spikeSub1_6445, g_spikeSub2_6445, g_spikeSubFar_6445; // 6445 Sub-Buckets
static float g_gmX6410, g_gmY6410, g_gmErr6410; // 6418: letzte GM-Schaetzung fuer perf.json
static float g_tLogMvScaleX = 0.0f, g_tLogMvScaleY = 0.0f, g_tLogJitX = 0.0f, g_tLogJitY = 0.0f; static int32_t g_tLogJitMvKnown = 0, g_tLogJitMVs = -1, g_tLogDepthMode = -1, g_tLogDepthFmt = 0, g_tLogScalerMode = 0; // A63.0 Temporal-Diagnose
static double g_pSecRenderMs; // 6413 aus 6412fix: vorgezogen (wird im Renderpfad beschrieben)
static int g_rsCurA42 = 100, g_rsBadA42 = 0, g_rsGoodA42 = 0, g_rsFrameA42 = 0; static uint64_t g_rsSeenFrameIDA42 = 0; // A42 DRS-Automatik-Zustand (+ zuletzt gezaehlte Completion-Generation)
static BOOL PXAutoDRSOnA46(void) { NSNumber *n = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.renderScaleAutoA42"]; return n ? ([n integerValue] != 0) : YES; } // A47 (aus A46): Auto-DRS Default AN; explizit px.renderScaleAutoA42=0 = aus
static int g_gateMapFreshA46 = 0; // A47: 1 nur wenn GateMap-Pass im aktuellen Frame erfolgreich kodiert wurde (vor jedem Frame zurueckgesetzt)
static int g_rcasA47Mode = 0; // A47: genutzte Schaerfungsstufe je Frame (1=px_rcas_a46 adaptiv/HDR-sicher, 0=px_rcas-Fallback)
static int g_a47TOutBuilt = -1; // A47: _tOut1080-Wert, fuer den der aktuelle Temporal-Scaler gebaut wurde

- (void)estimateGlobalMotion6410:(CVPixelBufferRef)cur outW:(int)outW outH:(int)outH { // 6418: Methode aus 6410
    float gmPx = _prevGmX, gmPy = _prevGmY; // 6419 EMA-Altwerte
    _prevGmX = 0.0f; _prevGmY = 0.0f; _prevGmErr = 0.0f;
    CVPixelBufferRef prev = _prevSrcPB;
    if (!cur || !prev || prev == cur) return;
    if (CVPixelBufferGetPlaneCount(cur) < 1 || CVPixelBufferGetPlaneCount(prev) < 1) return;
    OSType fmtC = CVPixelBufferGetPixelFormatType(cur);
    BOOL is10 = (fmtC == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || fmtC == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);
    BOOL is8 = (fmtC == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || fmtC == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);
    if (!is10 && !is8) return;
    int w = (int)CVPixelBufferGetWidthOfPlane(cur, 0), h = (int)CVPixelBufferGetHeightOfPlane(cur, 0);
    int pw = (int)CVPixelBufferGetWidthOfPlane(prev, 0), ph = (int)CVPixelBufferGetHeightOfPlane(prev, 0);
    if (w < 128 || h < 96 || pw != w || ph != h || outW <= 0 || outH <= 0) return;
    if (CVPixelBufferLockBaseAddress(cur, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;
    if (CVPixelBufferLockBaseAddress(prev, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) { CVPixelBufferUnlockBaseAddress(cur, kCVPixelBufferLock_ReadOnly); return; }
    const uint8_t *baseC = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(cur, 0);
    const uint8_t *baseP = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(prev, 0);
    size_t stC = CVPixelBufferGetBytesPerRowOfPlane(cur, 0), stP = CVPixelBufferGetBytesPerRowOfPlane(prev, 0);
    if (!baseC || !baseP || !stC || !stP) { CVPixelBufferUnlockBaseAddress(prev, kCVPixelBufferLock_ReadOnly); CVPixelBufferUnlockBaseAddress(cur, kCVPixelBufferLock_ReadOnly); return; }
    int tw = w / 4; if (tw > 240) tw = 240;
    int th = h / 4; if (th > 135) th = 135;
    int tx0 = (w - tw) / 2, ty0 = (h - th) / 2;
    int stepX = tw / 20; if (stepX < 4) stepX = 4;
    int stepY = th / 12; if (stepY < 4) stepY = 4;
    long nsamp = 0;
    for (int y = 0; y < th; y += stepY) for (int x = 0; x < tw; x += stepX) nsamp++;
    if (nsamp <= 0) { CVPixelBufferUnlockBaseAddress(prev, kCVPixelBufferLock_ReadOnly); CVPixelBufferUnlockBaseAddress(cur, kCVPixelBufferLock_ReadOnly); return; }
    __block long long bestErr = (1LL << 60); __block int bestDx = 0, bestDy = 0;
    void (^evalSh)(int, int) = ^(int dx, int dy) {
        int cx0 = tx0 + dx, cy0 = ty0 + dy;
        if (cx0 < 0 || cy0 < 0 || cx0 + tw > w || cy0 + th > h) return;
        long long err = 0;
        for (int y = 0; y < th; y += stepY) {
            const uint8_t *rp = baseP + (size_t)(ty0 + y) * stP;
            const uint8_t *rc = baseC + (size_t)(cy0 + y) * stC;
            const uint16_t *rp16 = (const uint16_t *)rp;
            const uint16_t *rc16 = (const uint16_t *)rc;
            for (int x = 0; x < tw; x += stepX) {
                int vp = is10 ? (int)((rp16[tx0 + x] >> 8) & 0xFF) : (int)rp[tx0 + x];
                int vc = is10 ? (int)((rc16[cx0 + x] >> 8) & 0xFF) : (int)rc[cx0 + x];
                int d = vp - vc; err += (d < 0) ? -d : d;
                if (err >= bestErr) break;
            }
            if (err >= bestErr) break;
        }
        if (err < bestErr) { bestErr = err; bestDx = dx; bestDy = dy; }
    };
    for (int dy = -24; dy <= 24; dy += 3) for (int dx = -24; dx <= 24; dx += 3) evalSh(dx, dy);
    for (int dy = bestDy - 2; dy <= bestDy + 2; dy++) for (int dx = bestDx - 2; dx <= bestDx + 2; dx++) evalSh(dx, dy);
    float meanErr = (float)bestErr / (float)nsamp;
    _prevGmErr = meanErr;
    if (meanErr < 24.0f) { _prevGmX = 0.5f * gmPx + 0.5f * (float)bestDx * ((float)w / (float)outW); _prevGmY = 0.5f * gmPy + 0.5f * (float)bestDy * ((float)h / (float)outH); } else { _prevGmX = 0.5f * gmPx; _prevGmY = 0.5f * gmPy; } // 6419 geglaettet (Warp/Gate/Depth stabil; Err roh fuer Reset)
    g_gmX6410 = _prevGmX; g_gmY6410 = _prevGmY; g_gmErr6410 = _prevGmErr; // 6418 Telemetrie
    CVPixelBufferUnlockBaseAddress(prev, kCVPixelBufferLock_ReadOnly);
    CVPixelBufferUnlockBaseAddress(cur, kCVPixelBufferLock_ReadOnly);
}


// ============================================================================
// A64.20: V2-Init CoreML-Residualpfad (Methoden)
// ============================================================================
// IQ-014 HEVC-Restoration v1: synchroner CoreML-Luma-Restore eines Unique-Frames (1920x1080 10-bit).
// Rueckgabe: R16Unorm-Textur mit restauriertem Y (oder nil = Bypass, Pipeline laeuft unveraendert weiter).
- (id<MTLTexture>)hcrRestoreY:(id<MTLTexture>)yTex {
    if (!_hcrPrePipe || !_hcrPostPipe || !_hcrInBuf || !_hcrInProv || !_hcrYOut || !_hcrModelURL) { atomic_fetch_add(&g_hcrBypass, 1); return nil; }
    if (atomic_exchange_explicit(&_hcrBusy, 1, memory_order_acq_rel) != 0) { atomic_fetch_add(&g_hcrBypass, 1); return nil; }
    id<MTLTexture> result = nil;
    CFAbsoluteTime tAll = CACurrentMediaTime();
    if (!_hcrLoadTried) {
        _hcrLoadTried = YES;
        NSError *err = nil;
        MLModelConfiguration *cfg = [MLModelConfiguration new];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        CFAbsoluteTime tl = CFAbsoluteTimeGetCurrent();
        _hcrModel = [MLModel modelWithContentsOfURL:_hcrModelURL configuration:cfg error:&err];
        g_hcrLoadMs = (CFAbsoluteTimeGetCurrent() - tl) * 1000.0;
        g_hcrState = _hcrModel ? 1 : 2;
        os_log(g_vdec_log, "[HCR] model load %.1f ms ok=%d err=%{public}@", g_hcrLoadMs, _hcrModel != nil, err.localizedDescription ?: @"-");
    }
    if (_hcrModel) {
        id<MTLCommandBuffer> cb0 = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> e0 = cb0 ? [cb0 computeCommandEncoder] : nil;
        if (cb0 && e0) {
            [e0 setComputePipelineState:_hcrPrePipe];
            [e0 setTexture:yTex atIndex:0];
            [e0 setBuffer:_hcrInBuf offset:0 atIndex:0];
            [e0 dispatchThreads:MTLSizeMake(1920, 1080, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [e0 endEncoding];
            [cb0 commit]; [cb0 waitUntilCompleted];
            if (cb0.error) {
                atomic_fetch_add(&g_hcrErr, 1);
                os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[HCR] pre blit error: %{public}@", cb0.error.localizedDescription ?: @"?");
            } else {
                CFAbsoluteTime ti0 = CACurrentMediaTime();
                NSError *perr = nil;
                id<MLFeatureProvider> res = [_hcrModel predictionFromFeatures:_hcrInProv options:_hcrOpts error:&perr];
                double inferMs = (CACurrentMediaTime() - ti0) * 1000.0;
                {
                    int us = (int)(inferMs * 1000.0);
                    int prev = atomic_load(&g_hcrInferUsEma);
                    atomic_store(&g_hcrInferUsLast, us);
                    atomic_store(&g_hcrInferUsEma, (prev == 0) ? us : (prev + (us - prev) / 8));
                }
                MLMultiArray *ma = res ? [[res featureValueForName:@"output"] multiArrayValue] : nil;
                BOOL okOut = (ma != nil && ma.dataType == MLMultiArrayDataTypeFloat16 && ma.count == 1 * 1080 * 1920);
                id<MTLBuffer> rb = okOut ? [_device newBufferWithBytesNoCopy:ma.dataPointer length:(NSUInteger)(1080 * 1920 * 2) options:MTLResourceStorageModeShared deallocator:nil] : nil;
                if (okOut && rb) {
                    id<MTLCommandBuffer> cb1 = [_queue commandBuffer];
                    id<MTLComputeCommandEncoder> e1 = cb1 ? [cb1 computeCommandEncoder] : nil;
                    if (cb1 && e1) {
                        [e1 setComputePipelineState:_hcrPostPipe];
                        [e1 setBuffer:rb offset:0 atIndex:0];
                        [e1 setTexture:_hcrYOut atIndex:0];
                        [e1 dispatchThreads:MTLSizeMake(1920, 1080, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [e1 endEncoding];
                        [cb1 commit]; [cb1 waitUntilCompleted];
                        if (!cb1.error) result = _hcrYOut;
                        else { atomic_fetch_add(&g_hcrErr, 1); os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[HCR] post blit error: %{public}@", cb1.error.localizedDescription ?: @"?"); }
                    } else atomic_fetch_add(&g_hcrErr, 1);
                } else {
                    atomic_fetch_add(&g_hcrErr, 1);
                    if (g_hcrErr <= 3) os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[HCR] invalid prediction: %{public}@", perr.localizedDescription ?: @"shape/dtype");
                }
            }
        } else atomic_fetch_add(&g_hcrErr, 1);
    }
    if (result) atomic_fetch_add(&g_hcrApplied, 1);
    {
        double totalMs = (CACurrentMediaTime() - tAll) * 1000.0;
        int us = (int)(totalMs * 1000.0);
        int prev = atomic_load(&g_hcrTotalUsEma);
        atomic_store(&g_hcrTotalUsEma, (prev == 0) ? us : (prev + (us - prev) / 8));
    }
    atomic_store_explicit(&_hcrBusy, 0, memory_order_release);
    return result;
}

- (int)a64PrepareFrame:(id<MTLCommandBuffer>)cb yTex:(id<MTLTexture>)yTex cTex:(id<MTLTexture>)cTex spatial:(id<MTLTexture>)spatial entryMt:(double)entryMt slotOut:(int *)slotOut {
    BOOL want = [[NSUserDefaults standardUserDefaults] boolForKey:@"px.a64Mode"];
    os_unfair_lock_lock(&g_a64Lock); g_a64EnableLast = want ? 1 : 0; int st = g_a64State; os_unfair_lock_unlock(&g_a64Lock);
    if (!want) return 0;
    if (!_a64PrePipe || !_a64PostPipe || !_a64Queue || !_a64ModelURL || !_a64WarmY || !_a64WarmC || !_a64WarmBase || !_a64InBuf0 || !_a64Providers0) return 0;
    if (st == PXA64StateIdle) {
        os_unfair_lock_lock(&g_a64Lock);
        if (g_a64State != PXA64StateIdle || g_a64BusyNow != 0) { os_unfair_lock_unlock(&g_a64Lock); return 0; }
        g_a64State = PXA64StateWarming; g_a64LoadMs = -1.0; g_a64WarmMs = -1.0; g_a64WarmN = 0; g_a64BusyNow = 0;
        for (int i = 0; i < 4; i++) g_a64WarmPassMs[i] = -1.0;
        os_unfair_lock_unlock(&g_a64Lock);
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (!bl) { PXA64ResetState(); return 0; }
        [bl copyFromTexture:yTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(1920, 1080, 1) toTexture:_a64WarmY destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl copyFromTexture:cTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(960, 540, 1) toTexture:_a64WarmC destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl copyFromTexture:spatial sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(2732, 1537, 1) toTexture:_a64WarmBase destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl endEncoding];
        return 2; // Warmup-Snapshot in cb encodiert; Start nach cb-Completion
    }
    if (st != PXA64StateReady) return 0;
    if (atomic_load_explicit(&_a64Busy, memory_order_acquire) != 0) { PXA64NoteBusyBypass(); return 0; }
    int slot = _a64NextSlot & 1;
    id<MTLBuffer> inBuf = slot == 0 ? _a64InBuf0 : _a64InBuf1;
    if (!inBuf || (slot == 0 ? _a64Providers0 : _a64Providers1) == nil) { PXA64NoteBusyBypass(); return 0; }
    int expected = 0;
    if (!atomic_compare_exchange_strong_explicit(&_a64Busy, &expected, 1, memory_order_acq_rel, memory_order_acquire)) { PXA64NoteBusyBypass(); return 0; }
    _a64NextSlot = slot ^ 1;
    PXA64TailBegin((uint64_t)(entryMt * 1000000000.0));
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) { atomic_store_explicit(&_a64Busy, 0, memory_order_release); PXA64NoteBusyBypass(); return 0; }
    os_unfair_lock_lock(&g_a64Lock); g_a64BusyNow = 1; os_unfair_lock_unlock(&g_a64Lock);
    [e setComputePipelineState:_a64PrePipe];
    [e setTexture:yTex atIndex:0]; [e setTexture:cTex atIndex:1]; [e setTexture:spatial atIndex:2];
    [e setBuffer:inBuf offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(960, 540, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    if (slotOut) *slotOut = slot;
    return 1;
}

- (void)a64StartWarmup {
    dispatch_async(_a64Queue, ^{ [self a64RunWarmup]; });
}

- (void)a64RunWarmup {
    NSError *err = nil;
    MLModelConfiguration *cfg = [MLModelConfiguration new];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    CFAbsoluteTime tAll0 = CFAbsoluteTimeGetCurrent();
    CFAbsoluteTime tL0 = CFAbsoluteTimeGetCurrent();
    MLModel *model = [MLModel modelWithContentsOfURL:_a64ModelURL configuration:cfg error:&err];
    double loadMs = (CFAbsoluteTimeGetCurrent() - tL0) * 1000.0;
    if (!model) {
        os_unfair_lock_lock(&g_a64Lock); g_a64LoadMs = loadMs; g_a64State = PXA64StateFailed; g_a64BusyNow = 0; os_unfair_lock_unlock(&g_a64Lock);
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[A64] model load failed: %{public}@", err.localizedDescription ?: @"?");
        return;
    }
    _a64Model = model;
    _a64PredOpts = _a64PredOpts ?: [MLPredictionOptions new];
    int okPasses = 0;
    for (int pass = 0; pass < 3; pass++) {
        CFAbsoluteTime tp0 = CFAbsoluteTimeGetCurrent();
        id<MTLCommandBuffer> cb1 = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> e = cb1 ? [cb1 computeCommandEncoder] : nil;
        if (!cb1 || !e) break;
        [e setComputePipelineState:_a64PrePipe];
        [e setTexture:_a64WarmY atIndex:0]; [e setTexture:_a64WarmC atIndex:1]; [e setTexture:_a64WarmBase atIndex:2];
        [e setBuffer:_a64InBuf0 offset:0 atIndex:0];
        [e dispatchThreads:MTLSizeMake(960, 540, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        [cb1 commit]; [cb1 waitUntilCompleted];
        NSError *perr = nil;
        id<MLFeatureProvider> out = [_a64Model predictionFromFeatures:_a64Providers0 options:_a64PredOpts error:&perr];
        MLMultiArray *ma = out ? [[out featureValueForName:@"output"] multiArrayValue] : nil;
        BOOL maOk = (ma != nil && ma.dataType == MLMultiArrayDataTypeFloat16 && ma.count == 4 * 540 * 960);
        if (maOk) {
            id<MTLBuffer> rb = [_device newBufferWithBytesNoCopy:ma.dataPointer length:(NSUInteger)(4 * 540 * 960 * 2) options:MTLResourceStorageModeShared deallocator:nil];
            if (rb) {
                id<MTLCommandBuffer> cb2 = [_queue commandBuffer];
                id<MTLComputeCommandEncoder> pe = cb2 ? [cb2 computeCommandEncoder] : nil;
                if (cb2 && pe) {
                    [pe setComputePipelineState:_a64PostPipe];
                    [pe setTexture:_a64ScratchYA atIndex:0]; [pe setTexture:_a64ScratchYB atIndex:1];
                    [pe setBuffer:rb offset:0 atIndex:0];
                    float rs = 0.12f; uint32_t sz[2] = {2732u, 1537u};
                    [pe setBytes:&rs length:sizeof(rs) atIndex:1];
                    [pe setBytes:sz length:sizeof(sz) atIndex:2];
                    [pe setBuffer:_a64NonFiniteBuf offset:0 atIndex:3];
                    [pe dispatchThreads:MTLSizeMake(2732, 1537, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [pe endEncoding];
                    [cb2 commit]; [cb2 waitUntilCompleted];
                    okPasses++;
                }
            }
        }
        double pms = (CFAbsoluteTimeGetCurrent() - tp0) * 1000.0;
        os_unfair_lock_lock(&g_a64Lock); if (pass < 4) g_a64WarmPassMs[pass] = pms; os_unfair_lock_unlock(&g_a64Lock);
        os_log(g_vdec_log, "[A64] warmup pass %d/3 %.2f ms out=%d err=%{public}@", pass + 1, pms, maOk, perr.localizedDescription ?: @"-");
    }
    double warmMs = (CFAbsoluteTimeGetCurrent() - tAll0) * 1000.0;
    os_unfair_lock_lock(&g_a64Lock);
    g_a64LoadMs = loadMs; g_a64WarmMs = warmMs; g_a64WarmN = okPasses; g_a64State = (okPasses == 3) ? PXA64StateReady : PXA64StateFailed; g_a64BusyNow = 0;
    os_unfair_lock_unlock(&g_a64Lock);
    os_log(g_vdec_log, "[A64] model loaded %.1f ms, warmup %d/3 passes %.1f ms -> state=%d", loadMs, okPasses, warmMs, okPasses == 3 ? 2 : 3);
}

- (BOOL)a64FinishSlot:(int)slot out:(CVPixelBufferRef)out completion:(void (^)(CVPixelBufferRef))completion arrival:(CFAbsoluteTime)arrival {
    if (slot < 0 || slot > 1 || !out || !_a64Queue || !_a64Model) { PXA64NoteErrBypass(0.0); atomic_store_explicit(&_a64Busy, 0, memory_order_release); return NO; }
    MLDictionaryFeatureProvider *prov = slot == 0 ? _a64Providers0 : _a64Providers1;
    if (!prov) { PXA64NoteErrBypass(0.0); atomic_store_explicit(&_a64Busy, 0, memory_order_release); return NO; }
    CVPixelBufferRetain(out);
    void (^comp)(CVPixelBufferRef) = completion;
    double arr = arrival;
    PXA64TailSetT3();
    dispatch_async(_a64Queue, ^{
        PXA64TailSetT3b();
        CFAbsoluteTime ti0 = CACurrentMediaTime();
        NSError *perr = nil;
        id<MLFeatureProvider> res = [self->_a64Model predictionFromFeatures:prov options:self->_a64PredOpts error:&perr];
        double inferMs = (CACurrentMediaTime() - ti0) * 1000.0;
        PXA64TailSetT4();
        MLMultiArray *ma = res ? [[res featureValueForName:@"output"] multiArrayValue] : nil;
        BOOL okOut = (ma != nil && ma.dataType == MLMultiArrayDataTypeFloat16 && ma.count == 4 * 540 * 960);
        id<MTLBuffer> rb = okOut ? [self->_device newBufferWithBytesNoCopy:ma.dataPointer length:(NSUInteger)(4 * 540 * 960 * 2) options:MTLResourceStorageModeShared deallocator:nil] : nil;
        if (!okOut || !rb) {
            PXA64NoteErrBypass(inferMs);
            atomic_store_explicit(&self->_a64Busy, 0, memory_order_release);
            os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[A64] invalid prediction output: %{public}@", perr.localizedDescription ?: @"shape/dtype");
            if (comp) comp(out);
            CVPixelBufferRelease(out);
            return;
        }
        CVMetalTextureRef yReadRef = NULL, yWriteRef = NULL;
        if (!self->_a64TexCache) {
            PXA64NoteErrBypass(inferMs);
            atomic_store_explicit(&self->_a64Busy, 0, memory_order_release);
            if (comp) comp(out);
            CVPixelBufferRelease(out);
            return;
        }
        CVReturn rA = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, self->_a64TexCache, out, NULL, MTLPixelFormatR16Unorm, 2732, 1537, 0, &yReadRef);
        CVReturn rB = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, self->_a64TexCache, out, NULL, MTLPixelFormatR16Unorm, 2732, 1537, 0, &yWriteRef);
        id<MTLTexture> yReadTex = (rA == kCVReturnSuccess && yReadRef) ? CVMetalTextureGetTexture(yReadRef) : nil;
        id<MTLTexture> yWriteTex = (rB == kCVReturnSuccess && yWriteRef) ? CVMetalTextureGetTexture(yWriteRef) : nil;
        if (!yReadTex || !yWriteTex || !self->_a64YCopy) {
            if (yReadRef) CFRelease(yReadRef);
            if (yWriteRef) CFRelease(yWriteRef);
            PXA64NoteErrBypass(inferMs);
            atomic_store_explicit(&self->_a64Busy, 0, memory_order_release);
            if (comp) comp(out);
            CVPixelBufferRelease(out);
            return;
        }
        uint32_t zero = 0;
        if (self->_a64NonFiniteBuf) memcpy(self->_a64NonFiniteBuf.contents, &zero, sizeof(zero));
        id<MTLCommandBuffer> cb = [self->_queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = cb ? [cb blitCommandEncoder] : nil;
        if (!cb || !bl) {
            CFRelease(yReadRef); CFRelease(yWriteRef);
            PXA64NoteErrBypass(inferMs);
            atomic_store_explicit(&self->_a64Busy, 0, memory_order_release);
            if (comp) comp(out);
            CVPixelBufferRelease(out);
            return;
        }
        [bl copyFromTexture:yReadTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(2732, 1537, 1) toTexture:self->_a64YCopy destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl endEncoding];
        id<MTLComputeCommandEncoder> pe = [cb computeCommandEncoder];
        if (!pe) {
            CFRelease(yReadRef); CFRelease(yWriteRef);
            PXA64NoteErrBypass(inferMs);
            atomic_store_explicit(&self->_a64Busy, 0, memory_order_release);
            if (comp) comp(out);
            CVPixelBufferRelease(out);
            return;
        }
        [pe setComputePipelineState:self->_a64PostPipe];
        [pe setTexture:self->_a64YCopy atIndex:0];
        [pe setTexture:yWriteTex atIndex:1];
        [pe setBuffer:rb offset:0 atIndex:0];
        float rs = 0.12f; uint32_t sz[2] = {2732u, 1537u};
        [pe setBytes:&rs length:sizeof(rs) atIndex:1];
        [pe setBytes:sz length:sizeof(sz) atIndex:2];
        [pe setBuffer:self->_a64NonFiniteBuf offset:0 atIndex:3];
        [pe dispatchThreads:MTLSizeMake(2732, 1537, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [pe endEncoding];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> doneCb) {
            PXA64TailSetT6(doneCb.GPUStartTime, doneCb.GPUEndTime);
            uint32_t nf = 0;
            if (self->_a64NonFiniteBuf) memcpy(&nf, self->_a64NonFiniteBuf.contents, sizeof(nf));
            if (doneCb.error) {
                PXA64NoteErrBypass(inferMs);
            } else {
                double totalMs = (CACurrentMediaTime() - arr) * 1000.0;
                PXA64NoteApplied(totalMs, inferMs, nf);
            }
            (void)ma;
            PXA64TailSetT7();
            PXA64TailRec a64Rec;
            PXA64TailFinalize(&a64Rec, nf, doneCb.error != nil);
            if (yReadRef) CFRelease(yReadRef);
            if (yWriteRef) CFRelease(yWriteRef);
            atomic_store_explicit(&self->_a64Busy, 0, memory_order_release);
            if (comp) comp(out);
            CVPixelBufferRelease(out);
            PXA64TailAppend(&a64Rec);
        }];
        PXA64TailSetT5();
        [cb commit];
    });
    return YES;
}

- (CVPixelBufferRef)render:(CVPixelBufferRef)src width:(int)outW height:(int)outH sharpness:(float)sharp completion:(void (^)(CVPixelBufferRef))completion { // 6428 async
    if (!_ready || !src || outW <= 0 || outH <= 0) { if (completion) completion(nil); return nil; } // 6428
    // 6308: Mess-Freeze. Bei px.freeze=1 wird immer derselbe Quellframe
    // verarbeitet, damit A/B-Vergleiche wirklich dasselbe Bild vergleichen.
    BOOL fz = [[NSUserDefaults standardUserDefaults] boolForKey:@"px.freeze"];
    if (fz) {
        if (!_frozen) _frozen = CVPixelBufferRetain(src);
        src = _frozen;
    } else if (_frozen) {
        CVPixelBufferRelease(_frozen);
        _frozen = NULL;
    }
    if (CVPixelBufferGetPlaneCount(src) < 2) { if (completion) completion(nil); return nil; } // 6428
    @autoreleasepool { // 6369: Pool pro Frame (Leck-Hypothese)
    @synchronized (self) {
        CFAbsoluteTime rendT0 = CFAbsoluteTimeGetCurrent(); id<MTLCommandBuffer> rendCb1 = nil; // 6413 aus 6412: Encode-Zeit + Stufen-Split
        int a64Req = 0; int a64Slot = -1; // A64.20: V2-Init Request fuer diesen Frame (0=aus/klassisch, 1=V2, 2=Warmup-Snapshot)
        double a64EntryMt = CACurrentMediaTime(); // A64.20a: monotone Frame-Ankunft (T0) fuer Tail-Attribution
        BOOL ptOn6525 = [[NSUserDefaults standardUserDefaults] boolForKey:@"px.perfPassSplit"]; double ptT1_6525 = 0.0; // 6534: alter CB-Split nur ueber px.perfPassSplit (Default aus)
        if (ptOn6525 && !g_ptLastWasOn6525) { for (int pi6525 = 0; pi6525 < 8; pi6525++) g_ptPhaseMs6525[pi6525] = 0.0; g_ptPhaseMask6525 = 0; g_ptUpdates6525 = 0; g_ptCpu1Ms6525 = 0.0; g_ptCpu2Ms6525 = 0.0; }
        g_ptLastWasOn6525 = ptOn6525 ? 1 : 0; g_ptEnabledLast6525 = ptOn6525 ? 1 : 0;
        g_texHPMode6526 = 0; // 6526 HP-Detailmap-Modus je Frame
        g_gateMapFreshA46 = 0; g_rcasA47Mode = 0; // A47: GateMap-Frische + RCAS-Modus je Frame zuruecksetzen
        // A45 Diagnose: Einzelvarianten-Schalter (Default alle 0 = Original). >1 aktiv -> Konflikt, Originalpfad.
        int a45EdgeByp = 0, a45RefByp = 0, a45DetFlatByp = 0, a45TempAutoExp = 0;
        { NSUserDefaults *udA45 = [NSUserDefaults standardUserDefaults];
          int e45 = ([udA45 integerForKey:@"px.a45EdgeAABypass"] != 0) ? 1 : 0;
          int r45 = ([udA45 integerForKey:@"px.a45RefineBypass"] != 0) ? 1 : 0;
          int d45 = ([udA45 integerForKey:@"px.a45DetailFlatGateBypass"] != 0) ? 1 : 0;
          int t45 = ([udA45 integerForKey:@"px.a45TempAutoExp"] != 0) ? 1 : 0;
          int c45 = e45 + r45 + d45 + t45;
          if (c45 > 1) { g_a45ConflictFramesA45++; g_a45ModeLastA45 = -1; if (!g_a45ConflictLogStateA45) { g_a45ConflictLogStateA45 = 1; os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[A45] Konflikt: %{public}d Varianten aktiv -> Originalpfad", c45); } }
          else { if (g_a45ConflictLogStateA45) { g_a45ConflictLogStateA45 = 0; os_log(g_vdec_log, "[A45] Konflikt beendet -> Original/Variante"); }
                 a45EdgeByp = e45; a45RefByp = r45; a45DetFlatByp = d45; a45TempAutoExp = t45;
                 g_a45ModeLastA45 = e45 ? 1 : (r45 ? 2 : (d45 ? 3 : (t45 ? 4 : 0))); }
        }
        BOOL pcOn6534 = [[NSUserDefaults standardUserDefaults] boolForKey:@"px.perfPassTiming"];
        id<MTLCounterSampleBuffer> pcSB1_6534 = nil, pcSB2_6534 = nil;
        if (pcOn6534 && g_pcCounterOK6534 && _pcSB6534[0]) { int ps6534 = _pcSBIdx6534 & 3; pcSB1_6534 = _pcSB6534[ps6534]; pcSB2_6534 = _pcSB6534[(ps6534 + 1) & 3]; _pcSBIdx6534 += 2; }
        g_pcEnabledLast6534 = pcOn6534 ? 1 : 0;
        if (pcOn6534 && !g_pcLastWasOn6534) { g_pcFramesValid6534 = 0; g_pcFramesDrop6534 = 0; g_pcValidLast6534 = 0; g_pcCb1Ema6534 = 0.0; g_pcCb2Ema6534 = 0.0; for (int pi = 0; pi < PCP6534_COUNT; pi++) { g_pcMsIdx6534[pi] = 0; g_pcMsN6534[pi] = 0; g_pcCount6534[pi] = 0; g_pcDrop6534[pi] = 0; g_pcEma6534[pi] = 0.0; g_pcLast6534[pi] = 0.0; } }
        g_pcLastWasOn6534 = pcOn6534 ? 1 : 0;
        uint64_t pcMask6534 = 0;
        BOOL a17SepAAran = NO, a17DumpFusion = NO, a17DumpSep = NO; // A17 Diagnose-Dump-Marken (kein Einfluss auf Produktionspfad)
        int a23ModeFrame = 0; // A23 Diagnose: 0=A22-Pingpong (Default), 1=Legacy-MaskPrevBlit im aktuellen Frame (nur fuer final16.json)
        __block id<MTLBuffer> dualFusedBufA17 = nil, dualSepBufA17 = nil; // A17 d2 Same-Frame-Dual-Run: Readback-Buffer (starke Refs bis Completion-Handler)
        float dualAAStrA17 = 0.0f, dualRefAmtA17 = 0.0f; // A17 d2: gesnapshottete Uniforms fuer dual_meta.json
        int sw = (int)CVPixelBufferGetWidth(src);
        int sh = (int)CVPixelBufferGetHeight(src);
        if (sw <= 0 || sh <= 0) { if (completion) completion(nil); return nil; } // 6428
        int superRes = (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.superRes"];
        OSType fmt = CVPixelBufferGetPixelFormatType(src);
        BOOL tenBit = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
                       fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);
        int dnHdrA51 = (tenBit && _useLinYuv && _p010LinPipe) ? 1 : 0; // A51: HDR-Flag fuer px_denoise (PQ-Flatness; SDR unveraendert)
        BOOL a61MinA61 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.a61Minimal"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.a61Minimal"] : NO; // A61: isolierter Minimal-Rekonstruktionspfad (Prototyp)
        // A62: rein diagnostischer Feature-Probe (VTFrameProcessor Optical Flow + Low-Latency SR); veraendert den Renderpfad nicht.
        if (g_a62StateA62 == 0) {
            BOOL a62ProbeOn = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.a62Probe"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.a62Probe"] : NO;
            if (a62ProbeOn) {
                if (g_a62PrevSrc) {
                    CVPixelBufferRef prevA62 = g_a62PrevSrc; g_a62PrevSrc = NULL;
                    g_a62StateA62 = 1;
                    PXA62ProbeRun(prevA62, src, (int32_t)outW, (int32_t)outH);
                    CVPixelBufferRelease(prevA62);
                } else {
                    g_a62PrevSrc = (CVPixelBufferRef)CVPixelBufferRetain(src);
                }
            } else if (g_a62PrevSrc) {
                CVPixelBufferRelease(g_a62PrevSrc); g_a62PrevSrc = NULL;
            }
        }
        // 6275: MagicSR kann nur 8-Bit-LDR. Bei HDR-Quellen (PQ/BT.2020) wuerde
        // es die 10-Bit-PQ-Werte quantisieren und die Farben verschieben.
        // Automatisch auf den 10-Bit-MetalFX-Pfad wechseln; abschaltbar.
        NSNumber *hdrAutoNum = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.hdrAuto"];
        BOOL hdrAuto = hdrAutoNum ? [hdrAutoNum boolValue] : YES;
        BOOL magic = (superRes == 3 || superRes == 4) && !tenBit;
        static BOOL loggedSourceFormat = NO;
        if (!loggedSourceFormat) {
            loggedSourceFormat = YES;
            CFTypeRef prim = CVBufferGetAttachment(src, kCVImageBufferColorPrimariesKey, NULL);
            CFTypeRef tf = CVBufferGetAttachment(src, kCVImageBufferTransferFunctionKey, NULL);
            CFTypeRef mx = CVBufferGetAttachment(src, kCVImageBufferYCbCrMatrixKey, NULL);
            os_log(g_vdec_log, "[Upscale] src %{public}dx%{public}d fmt=%c%c%c%c tenBit=%d prim=%{public}@ tf=%{public}@ mx=%{public}@",
                   sw, sh,
                   (char)((fmt >> 24) & 0xff), (char)((fmt >> 16) & 0xff),
                   (char)((fmt >> 8) & 0xff), (char)(fmt & 0xff),
                   tenBit,
                   prim ? (__bridge NSString *)prim : @"-",
                   tf ? (__bridge NSString *)tf : @"-",
                   mx ? (__bridge NSString *)mx : @"-");
        }

        (void)sharp;
        [self ensureTexturesSrcW:sw srcH:sh outW:outW outH:outH tenBit:tenBit];
        if (!_texYUV || !_texYUV2 || !_texRcas || !_texFinal || (!magic && !_scaler)) { if (completion) completion(nil); return nil; } // 6428 // 6421 +_texYUV2

        MTLPixelFormat yFmt = tenBit ? MTLPixelFormatR16Unorm : MTLPixelFormatR8Unorm;
        MTLPixelFormat cFmt = tenBit ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm;
        CVMetalTextureRef yRef = NULL, cRef = NULL;
        CVReturn r1 = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, _texCache, src, NULL,
                                                                yFmt, sw, sh, 0, &yRef);
        CVReturn r2 = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, _texCache, src, NULL,
                                                                cFmt, (sw + 1) / 2, (sh + 1) / 2, 1, &cRef);
        if (r1 != kCVReturnSuccess || r2 != kCVReturnSuccess || !yRef || !cRef) {
            if (yRef) CFRelease(yRef);
            if (cRef) CFRelease(cRef);
            { if (completion) completion(nil); return nil; } // 6428
        }
        id<MTLTexture> yTex = CVMetalTextureGetTexture(yRef);
        id<MTLTexture> cTex = CVMetalTextureGetTexture(cRef);
        if (!yTex || !cTex) {
            CFRelease(yRef); CFRelease(cRef);
            { if (completion) completion(nil); return nil; } // 6428
        }

        // 6230: eigene Hochwert-Verkleinerung auf die Bildschirmgroesse.
        BOOL lanczosOn = YES;
        NSNumber *lzNum = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.magicLanczos"];
        if (lzNum) lanczosOn = [lzNum boolValue];
        // 10-Bit-Downscale ueber MPS erwies sich als fehlerhaft (Farb-/Pegel-
        // sprung); HDR bleibt bei voller MetalFX-Ausgabe, das Display skaliert.
        if (tenBit && hdrAuto) lanczosOn = NO;
        int storeW = outW, storeH = outH;
        if (lanczosOn) {
            CGSize bs = UIScreen.mainScreen.bounds.size;
            CGFloat sc = UIScreen.mainScreen.scale;
            int scrW = (int)lround(bs.width * sc);
            int scrH = (int)lround(bs.height * sc);
            int vw = scrW;
            int vh = (int)lround((double)scrW * (double)sh / (double)sw);
            if (vh > scrH) { vh = scrH; vw = (int)lround((double)vh * (double)sw / (double)sh); }
            if (vw >= 320 && vh >= 180 && (vw != outW || vh != outH)) {
                storeW = vw;
                storeH = vh;
            }
        }
        CVPixelBufferRef out = [self newOutputBuffer:storeW h:storeH tenBit:tenBit];
        if (!out) {
            CFRelease(yRef); CFRelease(cRef);
            { if (completion) completion(nil); return nil; } // 6428
        }
        CVMetalTextureRef oyRef = NULL, ocRef = NULL;
        if (tenBit) {
            CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, _texCache, out, NULL,
                                                      MTLPixelFormatR16Unorm, storeW, storeH, 0, &oyRef);
            CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, _texCache, out, NULL,
                                                      MTLPixelFormatRG16Unorm, (storeW + 1) / 2, (storeH + 1) / 2, 1, &ocRef);
        } else {
            CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, _texCache, out, NULL,
                                                      MTLPixelFormatBGRA8Unorm, storeW, storeH, 0, &oyRef);
        }
        id<MTLTexture> oyTex = oyRef ? CVMetalTextureGetTexture(oyRef) : nil;
        id<MTLTexture> ocTex = ocRef ? CVMetalTextureGetTexture(ocRef) : nil;
        if (!oyTex || (tenBit && !ocTex)) {
            if (oyRef) CFRelease(oyRef);
            if (ocRef) CFRelease(ocRef);
            CFRelease(yRef); CFRelease(cRef);
            CVPixelBufferRelease(out);
            { if (completion) completion(nil); return nil; } // 6428
        }

        // IQ-014 HEVC-Restoration v1: optionaler Luma-Restore (nur Unique-Frames, nur 1920x1080 10-bit, Default AUS)
        id<MTLTexture> yTexUse = yTex;
        { NSNumber *hcrNum = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.hevcRestore"];
          if (hcrNum && [hcrNum boolValue] && tenBit && sw == 1920 && sh == 1080) {
              id<MTLTexture> yRestored = [self hcrRestoreY:yTex];
              if (yRestored) yTexUse = yRestored;
          } }
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = PXNewCE6534(cb, pcSB1_6534, 0, 1, PCP6534_YUV, &pcMask6534);

        // 1. YCbCr -> RGB
        [enc setTexture:yTexUse atIndex:0];
        [enc setTexture:cTex atIndex:1];
        id<MTLTexture> yuvDst = _yuvFlip ? _texYUV2 : _texYUV; _yuvFlip = !_yuvFlip; // 6421 Pingpong: abwechselndes Ziel
        [enc setTexture:yuvDst atIndex:2];
        uint32_t srcSize[2] = { (uint32_t)sw, (uint32_t)sh };
        int ten = tenBit ? 1 : 0;
        int use2020 = tenBit ? 1 : 0;
        // 6573: px.chromaPhaseFix=1 (Default): HDR-Linear-Pfad nutzt Left-sited Bilinear (chromaMode=2);
        // px.chromaPhaseFix=0: alter Pfad (px.chromaBilateral -> 5-Tap-Bilateral) als Rueckfall.
        BOOL chromaPhaseFix = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.chromaPhaseFix"]
                            ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.chromaPhaseFix"] : YES;
        int chromaModeOld = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.chromaBilateral"]
                       ? ([[NSUserDefaults standardUserDefaults] boolForKey:@"px.chromaBilateral"] ? 1 : 0) : 1;
        int chromaMode = (chromaPhaseFix && _useLinYuv && _yuvLinPipe) ? 2 : chromaModeOld;
        [enc setBytes:&srcSize length:sizeof(srcSize) atIndex:0];
        [enc setBytes:&ten length:sizeof(ten) atIndex:1];
        [enc setBytes:&use2020 length:sizeof(use2020) atIndex:2];
        [enc setBytes:&chromaMode length:sizeof(chromaMode) atIndex:3];
        float jitEarly[2] = { 0.0f, 0.0f }; // 6453 Ein-Jitter im YUV-Sampling (Offset == Scaler-Offset)
        { NSUserDefaults *udJY = [NSUserDefaults standardUserDefaults];
          BOOL jitOnY = [udJY objectForKey:@"px.tempJitter"] ? [udJY boolForKey:@"px.tempJitter"] : NO;
          BOOL tsOnY = [udJY objectForKey:@"px.tempScaler"] ? [udJY boolForKey:@"px.tempScaler"] : NO; // 6453 nur mit aktivem Temporal-Scaler
          if (jitOnY && tsOnY) {
              float jsY = [udJY objectForKey:@"px.tempJitterScale"] ? [udJY floatForKey:@"px.tempJitterScale"] : 1.0f;
              float jsgY = [udJY objectForKey:@"px.jitSign"] ? [udJY floatForKey:@"px.jitSign"] : 1.0f;
              int jpY = [udJY objectForKey:@"px.tempJitterPeriod"] ? [udJY integerForKey:@"px.tempJitterPeriod"] : 0;
              int ftY = (int)_tFrame + 1; // _tFrame wird spaeter in diesem Frame inkrementiert -> gleiche Halton-Indizes wie am Scaler
              float rX = 0.0f; { float f = 0.5f; int idx = (jpY > 0) ? ((ftY % jpY) + 1) : (ftY + 1); while (idx > 0) { rX += f * (float)(idx % 2); idx /= 2; f *= 0.5f; } }
              float rY = 0.0f; { float f = 1.0f / 3.0f; int idx = (jpY > 0) ? ((ftY % jpY) + 1) : (ftY + 1); while (idx > 0) { rY += f * (float)(idx % 3); idx /= 3; f /= 3.0f; } }
              jitEarly[0] = (rX - 0.5f) * jsgY * jsY;
              jitEarly[1] = (rY - 0.5f) * jsgY * jsY;
          } }
        [enc setBytes:&jitEarly length:sizeof(jitEarly) atIndex:((_useLinYuv && _yuvLinPipe) ? 5 : 4)]; // 6453
        if (_useLinYuv && _yuvLinPipe) {
            float gl = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.hdrLinGain"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.hdrLinGain"] : 1.0f; [enc setBytes:&gl length:sizeof(gl) atIndex:4]; // 6327 + 6464 Default 1.0 (absolute Nits)
            // 6575: opt-in Visual-Quality-Test (Defaults 0 = identisch zu 6573): yTex als read-Binding (3), Flags an buffer(6/7)
            int visualDetail = ([[NSUserDefaults standardUserDefaults] objectForKey:@"px.visualDetail"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.visualDetail"] : NO) ? 1 : 0;
            int visualCool = ([[NSUserDefaults standardUserDefaults] objectForKey:@"px.visualHighlightCool"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.visualHighlightCool"] : NO) ? 1 : 0;
            [enc setTexture:yTexUse atIndex:3];
            [enc setBytes:&visualDetail length:sizeof(visualDetail) atIndex:6];
            [enc setBytes:&visualCool length:sizeof(visualCool) atIndex:7];
        }
        [self dispatch:enc pipe:(_useLinYuv && _yuvLinPipe) ? _yuvLinPipe : _yuvPipe w:sw h:sh]; // 6326

        [enc endEncoding];

        // 6233: optionale Entkoernung (ruhige Flaechen) vor der KI
        id<MTLTexture> srcTex = yuvDst; // 6421
        float dnAmt = 1.0f;
        NSNumber *dnNum = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.magicDenoise"];
        if (dnNum) dnAmt = [dnNum floatValue];
        // 6241: Schwellen live einstellbar (Wertebereich 0..1, s. Messung)
        float dnLo = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.magicDnLo"]
                   ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.magicDnLo"] : 0.002f;
        float dnHi = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.magicDnHi"]
                   ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.magicDnHi"] : 0.010f;
        if (dnAmt < 0.0f) dnAmt = 0.0f;
        if (dnAmt > 2.0f) dnAmt = 2.0f;
        if (dnAmt > 0.005f && _dnPipe && _texDn) {
            uint32_t dnSize[2] = { (uint32_t)sw, (uint32_t)sh };
            float a1 = dnAmt > 1.0f ? 1.0f : dnAmt;
            enc = [cb computeCommandEncoder];
            [enc setTexture:yuvDst atIndex:0]; // 6421
            [enc setTexture:_texDn atIndex:1];
            [enc setBytes:&dnSize length:sizeof(dnSize) atIndex:0];
            [enc setBytes:&a1 length:sizeof(a1) atIndex:1];
            [enc setBytes:&dnLo length:sizeof(dnLo) atIndex:2];
            [enc setBytes:&dnHi length:sizeof(dnHi) atIndex:3];
            [enc setBytes:&dnHdrA51 length:sizeof(dnHdrA51) atIndex:4];
            [self dispatch:enc pipe:_dnPipe w:sw h:sh];
            [enc endEncoding];
            srcTex = _texDn;
            if (dnAmt > 1.0f && _texDn2) {
                float a2 = dnAmt - 1.0f;
                if (a2 > 1.0f) a2 = 1.0f;
                enc = [cb computeCommandEncoder];
                [enc setTexture:_texDn atIndex:0];
                [enc setTexture:_texDn2 atIndex:1];
                [enc setBytes:&dnSize length:sizeof(dnSize) atIndex:0];
                [enc setBytes:&a2 length:sizeof(a2) atIndex:1];
                [enc setBytes:&dnLo length:sizeof(dnLo) atIndex:2];
                [enc setBytes:&dnHi length:sizeof(dnHi) atIndex:3];
                [enc setBytes:&dnHdrA51 length:sizeof(dnHdrA51) atIndex:4];
                [self dispatch:enc pipe:_dnPipe w:sw h:sh];
                [enc endEncoding];
                srcTex = _texDn2;
            }
        }

        // 6276: bilateraler Reiniger (Moskito-Rauschen, Blockkanten). Optional,
        // live ueber px.cleanStrength; laeuft vor jedem Upscaler.
        float cleanAmt = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.cleanStrength"]
                       ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.cleanStrength"] : 0.0f;
        if (cleanAmt < 0.0f) cleanAmt = 0.0f;
        if (cleanAmt > 1.0f) cleanAmt = 1.0f;
        if (cleanAmt > 0.005f && _cleanPipe && _texClean) {
            uint32_t cleanSize[2] = { (uint32_t)sw, (uint32_t)sh };
            enc = [cb computeCommandEncoder];
            [enc setTexture:srcTex atIndex:0];
            [enc setTexture:_texClean atIndex:1];
            [enc setBytes:&cleanSize length:sizeof(cleanSize) atIndex:0];
            [enc setBytes:&cleanAmt length:sizeof(cleanAmt) atIndex:1];
            [self dispatch:enc pipe:_cleanPipe w:sw h:sh];
            [enc endEncoding];
            srcTex = _texClean;
        }

        // 6291: AMD CAS auf 1080p (kantenadaptiv, billig).
        float casAmt = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.casStrength"]
                     ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.casStrength"] : 0.0f;
        if (casAmt < 0.0f) casAmt = 0.0f;
        if (casAmt > 1.0f) casAmt = 1.0f;
        if (casAmt > 0.005f && _casPipe && _texCas) {
            uint32_t casSize[2] = { (uint32_t)sw, (uint32_t)sh };
            enc = [cb computeCommandEncoder];
            [enc setTexture:srcTex atIndex:0];
            [enc setTexture:_texCas atIndex:1];
            [enc setBytes:&casSize length:sizeof(casSize) atIndex:0];
            [enc setBytes:&casAmt length:sizeof(casAmt) atIndex:1];
            int casLuma = [[NSUserDefaults standardUserDefaults] boolForKey:@"px.casLuma"] ? 1 : 0;
            [enc setBytes:&casLuma length:sizeof(casLuma) atIndex:2];
            [self dispatch:enc pipe:_casPipe w:sw h:sh];
            [enc endEncoding];
            srcTex = _texCas;
        }

        // 6314: Klarheit auf Quellaufloesung (billig, wirkt nach der Skalierung).
        float clAmt = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.clar"]
                    ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.clar"] : 0.0f;
        if (clAmt < 0.0f) clAmt = 0.0f;
        if (clAmt > 1.0f) clAmt = 1.0f;
        if (clAmt > 0.005f && _clarityPipe) {
            if (!_texClarity || _clarW != sw || _clarH != sh) {
                _texClarity = nil;
                MTLTextureDescriptor *td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                 width:sw height:sh mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                td.storageMode = MTLStorageModePrivate;
                _texClarity = [_device newTextureWithDescriptor:td];
                _clarW = sw; _clarH = sh;
            }
            if (_texClarity) {
                uint32_t csz[2] = { (uint32_t)sw, (uint32_t)sh };
                enc = [cb computeCommandEncoder];
                [enc setTexture:srcTex atIndex:0];
                [enc setTexture:_texClarity atIndex:1];
                [enc setBytes:&csz length:sizeof(csz) atIndex:0];
                [enc setBytes:&clAmt length:sizeof(clAmt) atIndex:1];
                [self dispatch:enc pipe:_clarityPipe w:sw h:sh];
                [enc endEncoding];
                srcTex = _texClarity;
            }
        }

        // 6289: Deblocker (nur Codec-Blockkanten, keine Motivkanten).
        float dbAmt = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.deblock"]
                    ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.deblock"] : 0.0f;
        if (dbAmt < 0.0f) dbAmt = 0.0f;
        if (dbAmt > 1.0f) dbAmt = 1.0f;
        if (dbAmt > 0.005f && _deblockPipe && _texDeblock) {
            uint32_t dbSize[2] = { (uint32_t)sw, (uint32_t)sh };
            enc = [cb computeCommandEncoder];
            [enc setTexture:srcTex atIndex:0];
            [enc setTexture:_texDeblock atIndex:1];
            [enc setBytes:&dbSize length:sizeof(dbSize) atIndex:0];
            [enc setBytes:&dbAmt length:sizeof(dbAmt) atIndex:1];
            [self dispatch:enc pipe:_deblockPipe w:sw h:sh];
            [enc endEncoding];
            srcTex = _texDeblock;
        }

        // 6281: temporales Denoise. Nur bei ruhigen Pixeln mischen; bei
        // Bewegung bleibt das aktuelle Bild stehen (keine Geister).
        float tdnAmt = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.temporalDenoise"]
                     ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.temporalDenoise"] : 0.0f;
        if (tdnAmt < 0.0f) tdnAmt = 0.0f;
        if (tdnAmt > 0.8f) tdnAmt = 0.8f;
        if (tdnAmt > 0.005f && _texHistA && _texHistB) {
            uint32_t tdnSize[2] = { (uint32_t)sw, (uint32_t)sh };
            CFAbsoluteTime tdT0 = CFAbsoluteTimeGetCurrent();
            BOOL tdGapReset = (_tdLastFrameT > 0 && (tdT0 - _tdLastFrameT) > 0.5);
            _tdLastFrameT = tdT0;
            int valid = (_histValid && !tdGapReset) ? 1 : 0;
            id<MTLTexture> tdOrig = srcTex;
            id<MTLTexture> outTex = _texHistB;
            BOOL ranPipe = NO;
            // IQ-014 Exp1: motion-compensated path. Flow is estimated between raw inputs
            // (current srcTex vs _texTdPrevRaw = previous raw input), blend warps the
            // previous filtered output (_texHistA). Weight capped 0.25 in kernel.
            // Falls back to the legacy same-pixel kernel when flow is unavailable/invalid.
            // Duplicate-content frames are idempotent under this blend (warped hist == cur),
            // so no separate dup handling is needed for the IIR denoise.
            if (valid && _tdPrevRawValid && _texTdPrevRaw && _tdFlowPipe && _tdMcPipe) {
                if (!_texTdFlow) {
                    MTLTextureDescriptor *tfd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:480 height:272 mipmapped:NO];
                    tfd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    tfd.storageMode = MTLStorageModePrivate;
                    _texTdFlow = [_device newTextureWithDescriptor:tfd];
                }
                if (_texTdFlow) {
                    uint32_t tdFlowSize[2] = { 480, 272 };
                    float tdFlowScale[2] = { (float)sw / 480.0f, (float)sh / 272.0f };
                    enc = [cb computeCommandEncoder];
                    [enc setTexture:srcTex atIndex:0];
                    [enc setTexture:_texTdPrevRaw atIndex:1];
                    [enc setTexture:_texTdFlow atIndex:2];
                    [enc setBytes:&tdnSize length:sizeof(tdnSize) atIndex:0];
                    [enc setBytes:&tdFlowSize length:sizeof(tdFlowSize) atIndex:1];
                    [self dispatch:enc pipe:_tdFlowPipe w:480 h:272];
                    [enc endEncoding];
                    enc = [cb computeCommandEncoder];
                    [enc setTexture:srcTex atIndex:0];
                    [enc setTexture:_texHistA atIndex:1];
                    [enc setTexture:_texTdFlow atIndex:2];
                    [enc setTexture:outTex atIndex:3];
                    [enc setBytes:&tdnSize length:sizeof(tdnSize) atIndex:0];
                    [enc setBytes:&tdnAmt length:sizeof(tdnAmt) atIndex:1];
                    [enc setBytes:&valid length:sizeof(valid) atIndex:2];
                    [enc setBytes:&tdFlowScale length:sizeof(tdFlowScale) atIndex:3];
                    [self dispatch:enc pipe:_tdMcPipe w:sw h:sh];
                    [enc endEncoding];
                    ranPipe = YES;
                }
            }
            if (!ranPipe && _tdenPipe) {
                enc = [cb computeCommandEncoder];
                [enc setTexture:srcTex atIndex:0];
                [enc setTexture:_texHistA atIndex:1];
                [enc setTexture:outTex atIndex:2];
                [enc setBytes:&tdnSize length:sizeof(tdnSize) atIndex:0];
                [enc setBytes:&tdnAmt length:sizeof(tdnAmt) atIndex:1];
                [enc setBytes:&valid length:sizeof(valid) atIndex:2];
                [self dispatch:enc pipe:_tdenPipe w:sw h:sh];
                [enc endEncoding];
                ranPipe = YES;
            }
            if (ranPipe) {
                srcTex = outTex;
                id<MTLTexture> tmp = _texHistA;
                _texHistA = _texHistB;
                _texHistB = tmp;
                _histValid = YES;
            }
            // IQ-014: remember the raw input for next frame's flow (also on fallback path).
            if (_texTdPrevRaw && tdOrig) {
                id<MTLBlitCommandEncoder> tbl = [cb blitCommandEncoder];
                [tbl copyFromTexture:tdOrig toTexture:_texTdPrevRaw];
                [tbl endEncoding];
                _tdPrevRawValid = YES;
            }
            double tdEncMs = (CFAbsoluteTimeGetCurrent() - tdT0) * 1000.0;
            g_tdEncodeMsEma = (g_tdEncodeMsEma <= 0) ? tdEncMs : (g_tdEncodeMsEma * 0.9 + tdEncMs * 0.1);
        }

        // 6311: SMAA auf Quellaufloesung, vor MetalFX.
        BOOL smaaCfg = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.smaa"]
                     ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.smaa"] : NO;
        BOOL smaaPreOn = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.smaaPre"]
                       ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.smaaPre"] : YES;
        if (smaaPreOn && smaaCfg && _smaaReady) {
            srcTex = [self smaaPrePass:srcTex cb:cb w:sw h:sh];
        }
        BOOL smaaPreDone = smaaPreOn;

        id<MTLTexture> preSharpTex = _texRcas;
        BOOL fused6433 = NO; // 6433 Detail+RCAS fusioniert (Funktions-Scope bis RCAS-Abschnitt)
        if (magic) {
#ifdef PX_HAVE_MAGICSR
            // 2a. MagicSR AI upscale. The YUV pass is committed first (the
            // same serial queue keeps ordering); the model then records into
            // a fresh command buffer, followed by RCAS + store.
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                if (!_loggedError) {
                    _loggedError = YES;
                    os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                                     "[Upscale] MagicSR pre-pass error: %{public}@", cb.error.localizedDescription);
                }
                if (oyRef) CFRelease(oyRef);
                if (ocRef) CFRelease(ocRef);
                CFRelease(yRef); CFRelease(cRef);
                CVPixelBufferRelease(out);
                { if (completion) completion(nil); return nil; } // 6428
            }
            id<MTLCommandBuffer> cb2 = [_queue commandBuffer];
            NSUserDefaults *magicDefaults = [NSUserDefaults standardUserDefaults];
            BOOL useTemporal = [magicDefaults boolForKey:@"px.magicTemporal"];
            BOOL magicReady = [self ensureMagicSR:sw srcH:sh outW:outW outH:outH mode:superRes temporal:useTemporal];
            if (!magicReady && useTemporal) {
                os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                                 "[Upscale] Temporal MagicSR init failed - Fallback spatial");
                [magicDefaults setInteger:0 forKey:@"px.magicTemporal"];
                useTemporal = NO;
                magicReady = [self ensureMagicSR:sw srcH:sh outW:outW outH:outH mode:superRes temporal:NO];
            }
            if (!magicReady) {
                if (oyRef) CFRelease(oyRef);
                if (ocRef) CFRelease(ocRef);
                CFRelease(yRef); CFRelease(cRef);
                CVPixelBufferRelease(out);
                { if (completion) completion(nil); return nil; } // 6428
            }
            mc_nscaler_input_frame_t inFrame;
            mc_nscaler_output_frame_t outFrame;
            temporal_frame_t tf;
            memset(&inFrame, 0, sizeof(inFrame));
            memset(&outFrame, 0, sizeof(outFrame));
            memset(&tf, 0, sizeof(tf));
            if (useTemporal) {
                // Forschungsoption: erster Prototyp ohne echte Motion Vectors /
                // Depth. Wenn die Library das ablehnt, wird unten automatisch
                // auf den spatialen Pfad zurueckgeschaltet.
                if (!_mvTex || _tempW != sw || _tempH != sh) {
                    MTLTextureDescriptor *md = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                     width:sw height:sh mipmapped:NO];
                    md.usage = MTLTextureUsageShaderRead;
                    md.storageMode = MTLStorageModeShared;
                    _mvTex = [_device newTextureWithDescriptor:md];
                    MTLTextureDescriptor *dd = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                     width:sw height:sh mipmapped:NO];
                    dd.usage = MTLTextureUsageShaderRead;
                    dd.storageMode = MTLStorageModeShared;
                    _depthTex = [_device newTextureWithDescriptor:dd];
                    _tempW = sw; _tempH = sh;
                    if (_mvTex) {
                        NSMutableData *z = [NSMutableData dataWithLength:(NSUInteger)sw * sh * 4];
                        [_mvTex replaceRegion:MTLRegionMake2D(0, 0, sw, sh) mipmapLevel:0
                                  withBytes:z.bytes bytesPerRow:(NSUInteger)sw * 4];
                    }
                    if (_depthTex) {
                        NSUInteger row = (NSUInteger)sw * 4;
                        NSMutableData *one = [NSMutableData dataWithLength:row * (NSUInteger)sh];
                        float *p = (float *)one.mutableBytes;
                        for (NSUInteger i = 0; i < (NSUInteger)sw * sh; i++) p[i] = 1.0f;
                        [_depthTex replaceRegion:MTLRegionMake2D(0, 0, sw, sh) mipmapLevel:0
                                       withBytes:one.bytes bytesPerRow:row];
                    }
                }
                tf.struct_size = (uint32_t)sizeof(tf);
                tf.frame_time_delta_ms = 16.667f;
                tf.motion_vector_scale_x = 1.0f;
                tf.motion_vector_scale_y = 1.0f;
                tf.reset_history = (_magicTemporalFrames == 0) ? 1 : 0;
                _magicTemporalFrames++;
                if (_mvTex) {
                    tf.motion.handle.pointer = (__bridge void *)_mvTex;
                    tf.motion.format = (uint32_t)MTLPixelFormatRG16Float;
                }
                if (_depthTex) {
                    tf.depth.handle.pointer = (__bridge void *)_depthTex;
                    tf.depth.format = (uint32_t)MTLPixelFormatR32Float;
                }
                inFrame.frame = &tf;
            }
            inFrame.handle.pointer = (__bridge void *)srcTex;
            inFrame.format = (uint32_t)MTLPixelFormatRGBA8Unorm;
            inFrame.width = (unsigned)sw;
            inFrame.height = (unsigned)sh;
            inFrame.command_buffer = (__bridge void *)cb2;
            outFrame.handle.pointer = (__bridge void *)_texRcas;
            outFrame.format = (uint32_t)MTLPixelFormatRGBA8Unorm;
            outFrame.width = (unsigned)outW;
            outFrame.height = (unsigned)outH;
            mc_nscaler_input_frame_t *in2[2] = { &inFrame, NULL };
            int rc = mc_nscaler_enable(&_magicHandle, in2, &outFrame);
            if (rc != 0 && useTemporal) {
                os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                                 "[Upscale] Temporal MagicSR rejected rc=%d - Fallback spatial", rc);
                g_pTemporalRc = rc;
                if (_magicHandle) { mc_nscaler_disable(_magicHandle); _magicHandle = NULL; }
                if ([self ensureMagicSR:sw srcH:sh outW:outW outH:outH mode:superRes temporal:NO]) {
                    inFrame.frame = NULL;
                    rc = mc_nscaler_enable(&_magicHandle, in2, &outFrame);
                    if (rc == 0) {
                        [magicDefaults setInteger:0 forKey:@"px.magicTemporal"];
                        useTemporal = NO;
                    }
                }
            }
            g_pTemporalActive = (rc == 0 && useTemporal) ? 1 : 0;
            if (rc == 0) g_pTemporalRc = 0;
            if (rc != 0) {
                static BOOL loggedMagicError = NO;
                if (!loggedMagicError) {
                    loggedMagicError = YES;
                    os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                                     "[Upscale] MagicSR enable failed rc=%d", rc);
                }
                if (oyRef) CFRelease(oyRef);
                if (ocRef) CFRelease(ocRef);
                CFRelease(yRef); CFRelease(cRef);
                CVPixelBufferRelease(out);
                { if (completion) completion(nil); return nil; } // 6428
            }
            cb = cb2;
#else
            if (oyRef) CFRelease(oyRef);
            if (ocRef) CFRelease(ocRef);
            CFRelease(yRef); CFRelease(cRef);
            CVPixelBufferRelease(out);
            { if (completion) completion(nil); return nil; } // 6428
#endif
        } else {
            // 6282: FSR1 EASU als kantenadaptiver 10-Bit-Upscaler (HDR).
            // Ersetzt MetalFX, wenn px.easu=1; bei Problemen einfach auf 0.
            BOOL easuOn = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.easu"]
                        ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.easu"] : NO; // A47: alter EASU-Only-Pfad (ohne Temporal, linear) Default AUS; EASU nicht Teil der Reset-Pipeline
            if (easuOn && _easuPipe && tenBit) {
                float c0[4] = { (float)sw / (float)outW, (float)sh / (float)outH,
                                0.5f * (float)sw / (float)outW - 0.5f,
                                0.5f * (float)sh / (float)outH - 0.5f };
                float c1[4] = { 1.0f / (float)sw, 1.0f / (float)sh,
                                1.0f / (float)sw, -1.0f / (float)sh };
                float c2[4] = { -1.0f / (float)sw, 2.0f / (float)sh,
                                 1.0f / (float)sw, 2.0f / (float)sh };
                float c3[4] = { 0.0f, 4.0f / (float)sh, 0.0f, 0.0f };
                uint32_t ez[2] = { (uint32_t)outW, (uint32_t)outH };
                enc = [cb computeCommandEncoder];
                [enc setTexture:srcTex atIndex:0];
                [enc setTexture:_texRcas atIndex:1];
                [enc setBytes:c0 length:sizeof(c0) atIndex:0];
                [enc setBytes:c1 length:sizeof(c1) atIndex:1];
                [enc setBytes:c2 length:sizeof(c2) atIndex:2];
                [enc setBytes:c3 length:sizeof(c3) atIndex:3];
                [enc setBytes:&ez length:sizeof(ez) atIndex:4];
                [self dispatch:enc pipe:_easuPipe w:outW h:outH];
                [enc endEncoding];
            } else {
                // 2b. NIS (Metal) als edge-adaptiver HDR-Upscaler, sonst MetalFX.
                BOOL nisOn = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.nis"]
                           ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.nis"] : NO;
                BOOL nisReady = NO;
                if (nisOn && _copyHdrPipe) {
                    if (!_texNisIn || _nisInW != sw || _nisInH != sh) {
                        _texNisIn = nil;
                        MTLTextureDescriptor *td = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                         width:sw height:sh mipmapped:NO];
                        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                        td.storageMode = MTLStorageModePrivate;
                        _texNisIn = [_device newTextureWithDescriptor:td];
                        _nisInW = sw; _nisInH = sh;
                    }
                    if (!_texNisOut || _nisOutW != outW || _nisOutH != outH) {
                        _texNisOut = nil;
                        MTLTextureDescriptor *td = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                         width:outW height:outH mipmapped:NO];
                        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                        td.storageMode = MTLStorageModePrivate;
                        _texNisOut = [_device newTextureWithDescriptor:td];
                        _nisOutW = outW; _nisOutH = outH;
                    }
                    float nsharp = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.nisSharp"]
                                 ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.nisSharp"] : 1.0f;
                    // 6306: NIS-HDR-Modus folgt der Quelle (PQ nur bei 10-Bit-HDR).
                    int nishdr = tenBit ? 2 : 0;
                    if (_nisHandle && (_nisCfgInW != sw || _nisCfgInH != sh ||
                                       _nisCfgOutW != outW || _nisCfgOutH != outH ||
                                       _nisCfgSharp != nsharp || _nisCfgHdr != nishdr)) {
                        px_nis_destroy(_nisHandle);
                        _nisHandle = NULL;
                    }
                    if (!_nisHandle) {
                        _nisHandle = px_nis_create((__bridge void *)_device, sw, sh, outW, outH, nsharp, nishdr);
                        if (_nisHandle) {
                            _nisCfgInW = sw; _nisCfgInH = sh;
                            _nisCfgOutW = outW; _nisCfgOutH = outH;
                            _nisCfgSharp = nsharp;
                            _nisCfgHdr = nishdr;
                        }
                    }
                    if (_nisHandle && _texNisIn && _texNisOut) {
                        uint32_t nsz[2] = { (uint32_t)sw, (uint32_t)sh };
                        enc = [cb computeCommandEncoder];
                        [enc setTexture:srcTex atIndex:0];
                        [enc setTexture:_texNisIn atIndex:1];
                        [enc setBytes:&nsz length:sizeof(nsz) atIndex:0];
                        [self dispatch:enc pipe:_copyHdrPipe w:sw h:sh];
                        [enc endEncoding];
                        px_nis_encode(_nisHandle, (__bridge void *)cb,
                                      (__bridge void *)_texNisIn, (__bridge void *)_texNisOut);
                        preSharpTex = _texNisOut;
                        nisReady = YES;
                    }
                }
                if (!nisReady) {
                    if (ptOn6525) { PXPT6525Commit6525(cb, 0); cb = [_queue commandBuffer]; } // 6525 Split CB1 Pre -> CB2 Post/MV
                    BOOL spatialModeScaler = NO; // A63.0: MetalFX Spatial-Kontrollpfad
                    BOOL useTemp = NO; // 6357
                    {
                        NSUserDefaults *udTS = [NSUserDefaults standardUserDefaults];
                        BOOL tsOn = [udTS objectForKey:@"px.tempScaler"] ? [udTS boolForKey:@"px.tempScaler"] : NO;
                        if (!tsOn && (_tScaler || _tFailed)) { _tScaler = nil; _texMV = nil; _texMVGrid = nil; _texJit = nil; _texDepthFull = nil; _texDepthDummy = nil; _texMVGrid2 = nil; _texMVRef = nil; _texTempOut = nil; _texSpatOut = nil; _texMVGridPrev = nil; _texMVGrid3 = nil; _texReactiveMask = nil; _texReactiveMask2 = nil; _texReactiveMaskPrev = nil; _reactivePrevSwapPending = NO; _texDebugMask = nil; _texPrevIn = nil; _prevInValid = NO; _tInitDone = NO; _tFailed = NO; _tFrame = 0; _tResetCd = 0; } // 6360: Release bei Aus
                        if (tsOn && (_tFrame % 20) == 0 && os_proc_available_memory() < (size_t)1800 * 1024 * 1024) { _tScaler = nil; _texMV = nil; _texMVGrid = nil; _texJit = nil; _texDepthFull = nil; _texDepthDummy = nil; _texMVGrid2 = nil; _texMVRef = nil; _texTempOut = nil; _texSpatOut = nil; _texMVGridPrev = nil; _texMVGrid3 = nil; _texReactiveMask = nil; _texReactiveMask2 = nil; _texReactiveMaskPrev = nil; _reactivePrevSwapPending = NO; _texDebugMask = nil; _texPrevIn = nil; _prevInValid = NO; _tInitDone = NO; _tFailed = NO; _tFrame = 0; _tResetCd = 0; _tFailed = YES; [udTS setBool:NO forKey:@"px.tempScaler"]; tsOn = NO; } // 6360: Watchdog
                        if (_tResetCd > 0) _tResetCd--; // 6360
                        int tRecreate = [udTS integerForKey:@"px.tempRecreate"]; // 6369, 0=aus
                        if (tRecreate > 0 && _tScaler && _tFrame > 0 && (_tFrame % tRecreate) == 0) _tScaler = nil; // 6369
                        // A45 v4: AutoExposure-Variante -> Scaler bei Moduswechsel neu erzeugen, History sauber zuruecksetzen (reset via _tResetPending)
                        if (_tScaler && g_a45TALastBuiltA45 != a45TempAutoExp) { _tScaler = nil; _reactivePrevSwapPending = NO; _tResetPending = YES; }
                        // A47 Reset: Temporal-Ausgabe direkt auf Zielgroesse (Panel/DRS) als Default (px.tempOut1080 fehlt -> 0).
                        // px.tempOut1080=1 schaltet auf 1080p-Zwischenstufe zurueck. Bei Moduswechsel Scaler neu erzeugen + History-Reset,
                        // damit Descriptor-Ausgabegroesse, outputTexture und _tOut1080 konsistent bleiben.
                        {
                            BOOL wantOut1080A47 = [udTS objectForKey:@"px.tempOut1080"] ? [udTS boolForKey:@"px.tempOut1080"] : YES; // A48: Default 1 (Temporal 1080p + MetalFX Spatial -> Panel/DRS); A47-Default 0 zurueckgenommen
                            if (a61MinA61) wantOut1080A47 = NO; // A61: MetalFX Temporal direkt von 1080p auf outW x outH (Display/DRS); Spatial-Pass entfaellt
                            _tOut1080 = wantOut1080A47;
                            if (_tScaler && g_a47TOutBuilt != (wantOut1080A47 ? 1 : 0)) { _tScaler = nil; _reactivePrevSwapPending = NO; _tResetPending = YES; }
                        }
                        if (tsOn && ![udTS boolForKey:@"px.flowAA"]) [self estimateGlobalMotion6410:src outW:outW outH:outH]; // 6418 aus 6410: _prevGmX/Y/Err auch ohne flowAA
                        static int g_scalerModeLast = -1; // A63.0: Moduswechsel-Erkennung
                        // A63.0: px.scalerMode 0 = MetalFX Temporal (A61), 1 = MetalFX Spatial-Kontrollpfad (gleicher Frame, gleiche Ein-/Zielaufloesung, HDR-Pfad unveraendert)
                        int scalerModeCur = [udTS objectForKey:@"px.scalerMode"] ? (int)[udTS integerForKey:@"px.scalerMode"] : 1; // A63.1: Spatial (1) ist neuer Default; explizit gespeicherte 0 bleibt Temporal-Fallback
                        spatialModeScaler = (scalerModeCur == 1);
                        if (g_scalerModeLast != scalerModeCur) {
                            g_scalerModeLast = scalerModeCur; _tResetPending = YES; _reactivePrevSwapPending = NO;
                            if (spatialModeScaler) { PXVisionInvalidateSession(); _visionWasOnA57 = NO; _visionConverted = NO; _visionConvGen = 0; _visionConvFrameNo = 0; _visionFailedGenA57 = 0; g_tLogScalerMode = 1; }
                            os_log(g_vdec_log, "[A63.0] scalerMode=%d (%s)", scalerModeCur, spatialModeScaler ? "Spatial" : "Temporal");
                        }
                        if (tsOn && ![udTS boolForKey:@"px.flowAA"]) [self estimateGlobalMotion6410:src outW:outW outH:outH]; // 6418 aus 6410: _prevGmX/Y/Err auch ohne flowAA
                        if (tsOn && !spatialModeScaler && !_tFailed && _mvPipe && srcTex && _texRcas) {
                            if (!_tScaler && @available(iOS 16.0, *)) {
                                MTLFXTemporalScalerDescriptor *tdesc = [[MTLFXTemporalScalerDescriptor alloc] init];
                                { SEL jsel = NSSelectorFromString(@"isJitteredMotionVectorsEnabled"); if ([tdesc respondsToSelector:jsel]) { g_tLogJitMvKnown = 1; id jv = [tdesc valueForKey:@"isJitteredMotionVectorsEnabled"]; g_tLogJitMVs = [jv boolValue] ? 1 : 0; } else { g_tLogJitMvKnown = 0; g_tLogJitMVs = -1; } } // A63.0 Descriptor-Eigenschaft protokollieren falls vorhanden
                                tdesc.inputWidth = sw; tdesc.inputHeight = sh;
                                // A47: _tOut1080 wurde oben gesetzt (Default 0 = Temporal direkt outW x outH); Descriptor-Ausgabe passend dazu
                                tdesc.outputWidth = _tOut1080 ? sw : outW; tdesc.outputHeight = _tOut1080 ? sh : outH; // 6370
                                tdesc.colorTextureFormat = _intermediateFormat;
                                tdesc.depthTextureFormat = MTLPixelFormatR32Float; // 6358: Parallaxen-Tiefe als R32
                                tdesc.motionTextureFormat = MTLPixelFormatRG16Float;
                                tdesc.outputTextureFormat = _intermediateFormat;
                                tdesc.autoExposureEnabled = a45TempAutoExp ? YES : ([udTS objectForKey:@"px.tempAutoExp"] ? [udTS boolForKey:@"px.tempAutoExp"] : YES); // 6369 (6358 Basis) + A45 v4
                                BOOL reactiveDescOn = [udTS objectForKey:@"px.tempReactive"] ? [udTS boolForKey:@"px.tempReactive"] : NO; // 6380
                                if (a61MinA61) reactiveDescOn = NO; // A61: Minimalpfad ohne Reactive-Maske
                                tdesc.reactiveMaskTextureEnabled = reactiveDescOn;
                                if (reactiveDescOn) { MTLPixelFormat rfmt = tdesc.reactiveMaskTextureFormat; if (rfmt == MTLPixelFormatInvalid) rfmt = MTLPixelFormatR8Unorm; _reactiveFmt = rfmt; tdesc.reactiveMaskTextureFormat = rfmt; [udTS setInteger:(NSInteger)rfmt forKey:@"px.reactiveFmt"]; } // 6380
                                if ([MTLFXTemporalScalerDescriptor supportsDevice:_device]) _tScaler = [tdesc newTemporalScalerWithDevice:_device];
                                [udTS setBool:(_tScaler != nil) forKey:@"px.tempScalerOK"];
                                if (_tScaler) g_a45TALastBuiltA45 = a45TempAutoExp; // A45 v4: gebautes AutoExposure-Flag merken
                                if (_tScaler) g_a47TOutBuilt = _tOut1080 ? 1 : 0; // A47: gebaute Temporal-Ausgabegroesse merken
                                if (_tScaler) { [udTS setInteger:sw forKey:@"px.a61TInW"]; [udTS setInteger:sh forKey:@"px.a61TInH"]; [udTS setInteger:(_tOut1080 ? sw : outW) forKey:@"px.a61TOutW"]; [udTS setInteger:(_tOut1080 ? sh : outH) forKey:@"px.a61TOutH"]; } // A61: Laufzeit-Gate Input-/Output-Dimensionen des Temporal-Scalers
                                if (!_tScaler) _tFailed = YES; // 6360
                                _tResetPending = YES;
                            }
                            if (_tScaler) {
                                // A23 Diagnose: Laufzeit-Umschalter MaskPrevLegacyBlit (0=A22-Pingpong Default, 1=originaler Blit).
                                // Bei Moduswechsel oder Einmal-Reset px.a23DiagReset=1 werden Pending und relevante Masken-/Temporal-Historie
                                // ueber _tResetPending zurueckgesetzt (Reactive-EMA=1 in diesem Frame + MetalFX scaler.reset=YES);
                                // anschliessend wird das Flag in 5625 wie ueblich geloescht.
                                BOOL a23Legacy = ([[NSUserDefaults standardUserDefaults] integerForKey:@"px.maskPrevLegacyBlit"] != 0);
                                if ([[NSUserDefaults standardUserDefaults] integerForKey:@"px.a23DiagReset"] != 0) {
                                    [[NSUserDefaults standardUserDefaults] setInteger:0 forKey:@"px.a23DiagReset"]; // Einmal-Reset konsumieren
                                    _reactivePrevSwapPending = NO;
                                    _tResetPending = YES;
                                    _a23LastLegacy = a23Legacy; _a23ModeValid = YES;
                                } else if (!_a23ModeValid) {
                                    _a23LastLegacy = a23Legacy; _a23ModeValid = YES;
                                } else if (_a23LastLegacy != a23Legacy) {
                                    _reactivePrevSwapPending = NO;
                                    _tResetPending = YES;
                                    _a23LastLegacy = a23Legacy;
                                }
                                a23ModeFrame = a23Legacy ? 1 : 0;
                                int gridW = ([udTS integerForKey:@"px.tempGrid"] >= 120) ? 128 : (([udTS integerForKey:@"px.tempGrid"] >= 88) ? 96 : 48); int gridH = (gridW == 128) ? 72 : ((gridW == 96) ? 54 : 27); // 6389
                                if (!_tInitDone || !_texMV || _texMV.width != (NSUInteger)sw || _texMV.height != (NSUInteger)sh || _texMVGrid.width != (NSUInteger)gridW || _texMVGrid.height != (NSUInteger)gridH) { // 6360/6388
                                    _texMV = nil;
                                    MTLTextureDescriptor *mvd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float width:sw height:sh mipmapped:NO];
                                    mvd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                                    mvd.storageMode = MTLStorageModePrivate;
                                    _texMV = [_device newTextureWithDescriptor:mvd];
                                    MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:sw height:sh mipmapped:NO];
                                    dd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                                    dd.storageMode = MTLStorageModePrivate;
                                    _texDepthDummy = [_device newTextureWithDescriptor:dd];
                                    if (_fillOnePipe && _texDepthDummy) { id<MTLComputeCommandEncoder> fenc = [cb computeCommandEncoder]; [fenc setTexture:_texDepthDummy atIndex:0]; uint32_t dsz[2] = { (uint32_t)sw, (uint32_t)sh }; [fenc setBytes:&dsz length:sizeof(dsz) atIndex:0]; [self dispatch:fenc pipe:_fillOnePipe w:sw h:sh]; [fenc endEncoding]; } // 6420 Dummy=1.0 (far) einmalig fuellen
                                    _texDepthFull = [_device newTextureWithDescriptor:dd];
                                    MTLTextureDescriptor *gd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float width:gridW height:gridH mipmapped:NO]; // 6388
                                    gd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                                    gd.storageMode = MTLStorageModePrivate;
                                    _texMVGrid = [_device newTextureWithDescriptor:gd];
                                    _texMVGrid2 = [_device newTextureWithDescriptor:gd]; // 6361
                                    _texMVGridPrev = [_device newTextureWithDescriptor:gd]; // 6376
                                    _texMVGrid3 = [_device newTextureWithDescriptor:gd]; // 6376
                                    MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(_reactiveFmt != MTLPixelFormatInvalid ? _reactiveFmt : MTLPixelFormatR8Unorm) width:sw height:sh mipmapped:NO]; // 6380
                                    md.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                                    md.storageMode = MTLStorageModePrivate;
                                    _texReactiveMask = [_device newTextureWithDescriptor:md]; // 6380
                                    _texReactiveMask2 = [_device newTextureWithDescriptor:md]; // 6381
                                    _texReactiveMaskPrev = [_device newTextureWithDescriptor:md]; // 6383
                                    MTLTextureDescriptor *dbgd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:sw height:sh mipmapped:NO]; // 6390
                                    dbgd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                                    dbgd.storageMode = MTLStorageModePrivate;
                                    _texDebugMask = [_device newTextureWithDescriptor:dbgd]; // 6385
                                    MTLTextureDescriptor *rd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float width:sw height:sh mipmapped:NO];
                                    rd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                                    rd.storageMode = MTLStorageModePrivate;
                                    _texMVRef = [_device newTextureWithDescriptor:rd]; // 6367
                                    MTLTextureDescriptor *jd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:_intermediateFormat width:sw height:sh mipmapped:NO];
                                    jd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                                    jd.storageMode = MTLStorageModePrivate;
                                    _texJit = [_device newTextureWithDescriptor:jd];
                                    _texPrevIn = [_device newTextureWithDescriptor:jd];
                                    _texTempOut = [_device newTextureWithDescriptor:jd]; // 6370
                                    { MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:_intermediateFormat width:outW height:outH mipmapped:NO]; sd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; sd.storageMode = MTLStorageModePrivate; _texSpatOut = [_device newTextureWithDescriptor:sd]; } // 6397
                                    _prevInValid = NO;
                                    _reactivePrevSwapPending = NO; // A22: neue Texturen -> kein offener Pingpong-Tausch
                                    _visionConverted = NO; _visionConvGen = 0; _visionConvFrameNo = 0; _visionFailedGenA57 = 0; // A57.1: neue Texturen -> Konvertierung erzwingen, alten Fehlerzustand vergessen
                                    _tInitDone = YES; // 6360
                                    if (!_texMV || !_texMVGrid || !_texMVGrid2 || !_texJit || !_texDepthFull || !_texPrevIn || !_texMVRef || !_texTempOut || !_texMVGridPrev || !_texMVGrid3) _tFailed = YES; // 6360/6376
                                    _tResetPending = YES;
                                }
                                if (_texMV && _texMVGrid && _texMVGrid2 && _texMVRef && _texJit && _texDepthFull && _texPrevIn && _texTempOut && _texMVGridPrev && _texMVGrid3) { // 6361/6376
                                    _tFrame++;
                                    float jx = 0.0f, jy = 0.0f;
                                    int _jitPeriod = [udTS objectForKey:@"px.tempJitterPeriod"] ? [udTS integerForKey:@"px.tempJitterPeriod"] : 0; // 6379
                                    { float f = 0.5f; int idx = ((_jitPeriod > 0) ? ((_tFrame % _jitPeriod) + 1) : (_tFrame + 1)); float r = 0.0f; while (idx > 0) { r += f * (float)(idx % 2); idx /= 2; f *= 0.5f; } jx = r - 0.5f; }
                                    { float f = 1.0f / 3.0f; int idx = ((_jitPeriod > 0) ? ((_tFrame % _jitPeriod) + 1) : (_tFrame + 1)); float r = 0.0f; while (idx > 0) { r += f * (float)(idx % 3); idx /= 3; f /= 3.0f; } jy = r - 0.5f; }
                                    uint32_t isz[2] = { (uint32_t)sw, (uint32_t)sh };
                                    uint32_t gsz[2] = { (uint32_t)gridW, (uint32_t)gridH }; // 6388
                                    float jitV[2] = { jx, jy }; // 6359fix
                                    float gmvV[2] = { _prevGmX, _prevGmY }; // 6359fix
                                    if (!_prevInValid) {
                                        id<MTLBlitCommandEncoder> blit0 = [cb blitCommandEncoder];
                                        [blit0 copyFromTexture:srcTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(sw, sh, 1) toTexture:_texPrevIn destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                                        [blit0 endEncoding];
                                        _prevInValid = YES; _tResetPending = YES;
                                    }
                                    BOOL visionOn = [udTS objectForKey:@"px.tempVisionFlow"] ? [udTS boolForKey:@"px.tempVisionFlow"] : NO; // 6396
                                    if (visionOn) [self submitVisionFlow:src]; // 6396
                                    if (!visionOn) {
                                        _visionConverted = NO; _visionConvGen = 0; _visionConvFrameNo = 0; _visionFailedGenA57 = 0; // A57.1: Rendererzustand verwerfen
                                        if (_visionWasOnA57) { PXVisionInvalidateSession(); _visionWasOnA57 = NO; } // A57.1: Bridge-Session nur beim Uebergang an->aus invalidieren (verwirft auch laufende Alt-Requests)
                                    } else {
                                        _visionWasOnA57 = YES;
                                    }
                                    BOOL denseOn = NO; BOOL jitOn = NO; float jitSignF = 1.0f; float mvSignF2 = -1.0f; BOOL reactiveOn = NO; // 6369fix: Deklarationen ausserhalb kernelsOn
                                    BOOL kernelsOn = [udTS objectForKey:@"px.tempKernels"] ? [udTS boolForKey:@"px.tempKernels"] : YES; // 6369
                                    int tMask = [udTS objectForKey:@"px.tempKernelMask"] ? [udTS integerForKey:@"px.tempKernelMask"] : 31; // 6373
                                    if (kernelsOn) {
                                    BOOL visionMV = NO; // 6396
                                    if (visionOn) { // A57.1: EIN atomarer Snapshot statt getrennter Latest/Divisor/Gen-Abfragen
                                        // A57.1: CB-Fehler einer Generation (vom Completion-Handler atomar gemeldet) -> diese Generation nicht wiederverwenden
                                        uint64_t failedGenA57 = atomic_load(&g_visionConvFailedGenA57);
                                        if (failedGenA57 != 0 && _visionConvGen != 0 && failedGenA57 == _visionConvGen) {
                                            _visionConverted = NO; _visionFailedGenA57 = failedGenA57;
                                        }
                                        uint64_t vDiv = 1, vGen = 0; int32_t vFrameNo = 0, vValid = 0;
                                        CVPixelBufferRef vPB = (CVPixelBufferRef)PXVisionSnapshotRetain(&vDiv, &vGen, &vFrameNo, &vValid, (int32_t)_tFrame, kPXMaxVisionAgeFramesA57); // +1 retained; Max-Age per frameNo
                                        if (vPB && vValid != 0 && vGen != 0) {
                                            BOOL haveConvertedA57 = (_visionConverted && _visionConvGen == vGen && _texMV && _texDepthFull);
                                            BOOL needConvA57 = !haveConvertedA57 && (vGen != _visionFailedGenA57); // A57.1: nie eine als fehlerhaft markierte Generation erneut konvertieren
                                            if (needConvA57) {
                                                OSType vf = (OSType)PXVisionFmt();
                                                if (vf) [[NSUserDefaults standardUserDefaults] setInteger:(NSInteger)vf forKey:@"px.visionFmt"];
                                                [[NSUserDefaults standardUserDefaults] setBool:(PXVisionOK() != 0) forKey:@"px.visionOK"];
                                                PXMeasureVisionFlow6496(vPB, vDiv); // A57.1: nur bei neuer Generation; letzter gueltiger Telemetriewert bleibt auf Reuse-Frames stehen
                                                if (_visionConvPipe) {
                                                    CVMetalTextureRef flowRef = NULL;
                                                    size_t bppF = CVPixelBufferGetWidth(vPB) ? (CVPixelBufferGetBytesPerRow(vPB) / CVPixelBufferGetWidth(vPB)) : 0; // 6396fix2
                                                    MTLPixelFormat mf = (bppF == 8) ? MTLPixelFormatRG32Float : (bppF == 16) ? MTLPixelFormatRGBA32Float : MTLPixelFormatInvalid;
                                                    if (mf != MTLPixelFormatInvalid && CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, _texCache, vPB, NULL, mf, CVPixelBufferGetWidth(vPB), CVPixelBufferGetHeight(vPB), 0, &flowRef) == kCVReturnSuccess) {
                                                        id<MTLTexture> flowTex = flowRef ? CVMetalTextureGetTexture(flowRef) : nil;
                                                        if (flowTex) {
                                                            float vSign = [udTS objectForKey:@"px.tempVisionSign"] ? [udTS floatForKey:@"px.tempVisionSign"] : 1.0f; // 6499: +1 = Vision-Vektor ist bereits cur->prev (Screen)
                                                            float vScale = [udTS objectForKey:@"px.tempVisionScale"] ? [udTS floatForKey:@"px.tempVisionScale"] : 1.0f; // 6396
                                                            float vDivF6499 = (float)(vDiv > 0 ? vDiv : 1); // 6499
                                                            float mvS[2] = { vSign * vScale * ((float)sw / 343.0f) / vDivF6499, vSign * vScale * ((float)sh / 210.0f) / vDivF6499 }; // 6499 Kalibrierung 1920x1080: 16px -> 2.906(X)/3.158(Y)
                                                            float gmvNeg2[2] = { -_prevGmX, -_prevGmY }; // 6421 fused depthPara-gmv (MetalFX-Konvention)
                                                            enc = PXNewCE6534(cb, pcSB1_6534, 2, 3, PCP6534_VISION, &pcMask6534); // 6421 fusioniert Conv+Depth
                                                            if (enc) {
                                                                [enc setTexture:flowTex atIndex:0];
                                                                [enc setTexture:_texMV atIndex:1];
                                                                [enc setTexture:_texDepthFull atIndex:2];
                                                                [enc setBytes:&isz length:sizeof(isz) atIndex:0];
                                                                [enc setBytes:&mvS length:sizeof(mvS) atIndex:1];
                                                                [enc setBytes:&gmvNeg2 length:sizeof(gmvNeg2) atIndex:2];
                                                                float bandW6446 = [udTS objectForKey:@"px.edgeMvBand"] ? [udTS floatForKey:@"px.edgeMvBand"] : 32.0f; if (bandW6446 < 1.0f) bandW6446 = 1.0f; [enc setBytes:&bandW6446 length:sizeof(bandW6446) atIndex:3]; // 6446 px.edgeMvBand
                                                                [self dispatch:enc pipe:_visionConvPipe w:sw h:sh];
                                                                [enc endEncoding];
                                                                visionMV = YES;
                                                                // A57.1: GM-Stand der Konvertierung dokumentiert; gmv wirkt auf das 32px-Rand-Fade der MV UND BILDWEIT auf die Depth-Heuristik d=mix(1,0.8/(2|mv-gmv|+0.8),0.5). Reuse behaelt beides bis zur naechsten Generation (keine GM-Schwelle).
                                                                _visionConverted = YES; _visionConvGen = vGen; _visionConvFrameNo = vFrameNo; _visionConvGmX = _prevGmX; _visionConvGmY = _prevGmY; _visionFailedGenA57 = 0;
                                                                // A57.1: PixelBuffer + CVMetalTextureRef bis zum GPU-Abschluss der Konvertierung halten (keine Freigabe nur wegen endEncoding)
                                                                CVPixelBufferRef holdPB = vPB; CVMetalTextureRef holdRef = flowRef; uint64_t holdGen = vGen;
                                                                [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull cbufA57) {
                                                                    if (cbufA57.status == MTLCommandBufferStatusError) {
                                                                        // A57.1: Fehler atomar an die Render-Queue melden (kein Datenrennen mit Renderer-State); hoechste fehlgeschlagene Generation gewinnt
                                                                        uint64_t prev = atomic_load(&g_visionConvFailedGenA57);
                                                                        while (holdGen > prev && !atomic_compare_exchange_weak(&g_visionConvFailedGenA57, &prev, holdGen)) { }
                                                                    }
                                                                    if (holdRef) CFRelease(holdRef);
                                                                    if (holdPB) CVPixelBufferRelease(holdPB);
                                                                }];
                                                                vPB = NULL; flowRef = NULL; // Ownership an den Completion-Handler uebergeben
                                                            }
                                                        }
                                                    }
                                                    if (flowRef) { CFRelease(flowRef); flowRef = NULL; }
                                                }
                                                // Fehlerpfad: _visionConvGen/_visionConverted unveraendert -> naechstes Frame erneut; visionMV bleibt NO -> Fallback
                                            } else if (haveConvertedA57) {
                                                // A57.1: Generation unveraendert -> _texMV/_texDepthFull gemeinsam wiederverwenden.
                                                // GM-Hinweis: gmv (_prevGmX/Y) beeinflusst (a) das Rand-Fade der MV (32px) und (b) BILDWEIT die Depth-Heuristik d=mix(1,0.8/(2|mv-gmv|+0.8),0.5);
                                                // beides bleibt bis zur naechsten erfolgreichen Konvertierung auf dem dokumentierten GM-Stand _visionConvGmX/Y (Generation _visionConvGen).
                                                visionMV = YES;
                                            }
                                            // sonst: vGen == _visionFailedGenA57 (GPU-Fehler oder fehlgeschlagene Generation) -> visionMV bleibt NO -> Fallback
                                        }
                                        if (vPB) { CVPixelBufferRelease(vPB); vPB = NULL; } // Reuse- oder Fehlerframe: +1-Ref sofort freigeben
                                    }
                                    if (!visionMV) {
                                    if (tMask & 1) { // 6373 est
                                    enc = [cb computeCommandEncoder];
                                    [enc setTexture:_texPrevIn atIndex:0];
                                    [enc setTexture:srcTex atIndex:1];
                                    [enc setTexture:_texMVGrid atIndex:2];
                                    [enc setTexture:_texMVGridPrev atIndex:3]; // 6377
                                    float usePrevF = (_tResetPending || _prevGmErr > 15.0f) ? 0.0f : 1.0f; // 6377
                                    [enc setBytes:&isz length:sizeof(isz) atIndex:0];
                                    [enc setBytes:&gsz length:sizeof(gsz) atIndex:1];
                                    [enc setBytes:&usePrevF length:sizeof(usePrevF) atIndex:2];
                                    float dzF = [udTS objectForKey:@"px.tempMVDead"] ? [udTS floatForKey:@"px.tempMVDead"] : 1.0f; // 6379
                                    [enc setBytes:&dzF length:sizeof(dzF) atIndex:3];
                                    float emF = [udTS objectForKey:@"px.tempMVErrMax"] ? [udTS floatForKey:@"px.tempMVErrMax"] : 1.2f; // 6384
                                    [enc setBytes:&emF length:sizeof(emF) atIndex:4];
                                    [self dispatch:enc pipe:_mvEstPipe w:gridW h:gridH]; // 6388
                                    [enc endEncoding];
                                    } // 6373 est zu
                                    if (tMask & 2) { // 6373 smooth
                                    enc = [cb computeCommandEncoder];
                                    [enc setTexture:_texMVGrid atIndex:0];
                                    [enc setTexture:srcTex atIndex:1];
                                    [enc setTexture:_texMVGrid2 atIndex:2];
                                    [enc setBytes:&gsz length:sizeof(gsz) atIndex:0];
                                    [enc setBytes:&isz length:sizeof(isz) atIndex:1];
                                    [self dispatch:enc pipe:_mvSmoothPipe w:gridW h:gridH]; // 6388
                                    [enc endEncoding];
                                    } // 6373 smooth zu
                                    { float aF = _tResetPending ? 1.0f : ([udTS objectForKey:@"px.tempMVAlpha"] ? [udTS floatForKey:@"px.tempMVAlpha"] : 0.45f); // 6376
                                      if (aF < 0.05f) aF = 0.05f;
                                      if (aF > 1.0f) aF = 1.0f;
                                      enc = [cb computeCommandEncoder];
                                      [enc setTexture:_texMVGrid2 atIndex:0];
                                      [enc setTexture:_texMVGridPrev atIndex:1];
                                      [enc setTexture:_texMVGrid3 atIndex:2];
                                      [enc setBytes:&gsz length:sizeof(gsz) atIndex:0];
                                      [enc setBytes:&aF length:sizeof(aF) atIndex:1];
                                      [self dispatch:enc pipe:_mvBlendPipe w:gridW h:gridH]; // 6388
                                      [enc endEncoding]; }
                                    if (tMask & 4) { // 6373 fused
                                    enc = [cb computeCommandEncoder];
                                    [enc setTexture:_texMVGrid3 atIndex:0]; // 6376 (6361: Grid2)
                                    { float mvSignF = [udTS objectForKey:@"px.mvSign"] ? [udTS floatForKey:@"px.mvSign"] : -1.0f; // 6364
                                      float gmvF[2] = { _prevGmX, _prevGmY }; // 6371
                                      [enc setTexture:_texMV atIndex:1];
                                      [enc setTexture:_texDepthFull atIndex:2]; // 6371
                                      [enc setBytes:&isz length:sizeof(isz) atIndex:0];
                                      [enc setBytes:&gmvF length:sizeof(gmvF) atIndex:1]; // 6371
                                      [enc setBytes:&mvSignF length:sizeof(mvSignF) atIndex:2];
                                      float dmF = [udTS objectForKey:@"px.tempDepthMix"] ? [udTS floatForKey:@"px.tempDepthMix"] : 0.5f; // 6379
                                      [enc setBytes:&dmF length:sizeof(dmF) atIndex:3];
                                      [self dispatch:enc pipe:_mvExpDepthPipe w:sw h:sh]; [enc endEncoding]; } // 6371
                                    } // 6373 fused zu
                                    { id<MTLBlitCommandEncoder> blitG = [cb blitCommandEncoder]; // 6376 Prev fortfuehren
                                      [blitG copyFromTexture:_texMVGrid3 sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(gridW, gridH, 1) toTexture:_texMVGridPrev destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                                      [blitG endEncoding]; }
                                    denseOn = [udTS objectForKey:@"px.denseFlow"] ? [udTS boolForKey:@"px.denseFlow"] : YES; // 6367/6369fix
                                    mvSignF2 = [udTS objectForKey:@"px.mvSign"] ? [udTS floatForKey:@"px.mvSign"] : -1.0f; // 6367/6369fix
                                    if (denseOn && (tMask & 8)) { // 6373 refine
                                        enc = [cb computeCommandEncoder];
                                        [enc setTexture:_texPrevIn atIndex:0];
                                        [enc setTexture:srcTex atIndex:1];
                                        [enc setTexture:_texMV atIndex:2];
                                        [enc setTexture:_texMVRef atIndex:3];
                                        [enc setBytes:&isz length:sizeof(isz) atIndex:0];
                                        [enc setBytes:&mvSignF2 length:sizeof(mvSignF2) atIndex:1];
                                        [self dispatch:enc pipe:_mvRefinePipe w:sw h:sh];
                                        [enc endEncoding];
                                    }
                                    } // 6396 visionMV-else ende
                                    jitOn = [udTS objectForKey:@"px.tempJitter"] ? [udTS boolForKey:@"px.tempJitter"] : NO; // 6363/6369fix
                                    jitSignF = [udTS objectForKey:@"px.jitSign"] ? [udTS floatForKey:@"px.jitSign"] : 1.0f; // 6366/6369fix
                                    // 6453: Jitter steckt im YUV-Sampling (ein Pfad); Copy-Pass entfaellt
                                    reactiveOn = [udTS objectForKey:@"px.tempReactive"] ? [udTS boolForKey:@"px.tempReactive"] : NO; // 6380
                                    if (a61MinA61) reactiveOn = NO; // A61: keine Reactive-Paesse im Minimalpfad
                                    BOOL dbgOn0 = [udTS objectForKey:@"px.debugColors"] ? [udTS boolForKey:@"px.debugColors"] : NO; // 6385
                                    if ((reactiveOn || dbgOn0) && _texReactiveMask && _texDebugMask && _mvMaskPipe) { // 6380/6385
                                        if (a23Legacy) {
                                            // A23 Mode A (Original 6543): kein Pingpong; Prev wird nach dem Blur per PXNewBlt6534 kopiert.
                                            _reactivePrevSwapPending = NO;
                                        } else if (_reactivePrevSwapPending && _texReactiveMask2 && _texReactiveMaskPrev) {
                                            // A22/A23 Mode B (Default): Pointer-Tausch am Anfang des naechsten reactive-Blocks,
                                            // damit _texReactiveMask2 im laufenden Frame fuer MetalFX(5617) und TIE(5778) die AKTUELLE
                                            // Blur-Maske bleibt. Fehlt eine Textur, bleibt Pending erhalten (Reset via Cleanup/Init).
                                            id<MTLTexture> prevSwapA22 = _texReactiveMask2;
                                            _texReactiveMask2 = _texReactiveMaskPrev;
                                            _texReactiveMaskPrev = prevSwapA22;
                                            _reactivePrevSwapPending = NO;
                                        }
                                        float amtF = [udTS objectForKey:@"px.tempReactiveAmt"] ? [udTS floatForKey:@"px.tempReactiveAmt"] : 2.5f;
                                        float uiF = [udTS objectForKey:@"px.tempReactiveUI"] ? [udTS floatForKey:@"px.tempReactiveUI"] : 0.8f;
                                        enc = PXNewCE6534(cb, pcSB1_6534, 4, 5, PCP6534_RMASK, &pcMask6534);
                                        [enc setTexture:srcTex atIndex:0]; // 6453 srcTex ist YUV-jittered
                                        [enc setTexture:_texPrevIn atIndex:1];
                                        [enc setTexture:(denseOn ? _texMVRef : _texMV) atIndex:2];
                                        [enc setTexture:_texReactiveMaskPrev atIndex:3]; // 6383
                                        [enc setTexture:_texReactiveMask atIndex:4];
                                        [enc setTexture:_texDebugMask atIndex:5]; // 6385
                                        [enc setBytes:&isz length:sizeof(isz) atIndex:0];
                                        [enc setBytes:&amtF length:sizeof(amtF) atIndex:1];
                                        [enc setBytes:&uiF length:sizeof(uiF) atIndex:2];
                                        float emaF = _tResetPending ? 1.0f : ([udTS objectForKey:@"px.tempMaskEMA"] ? [udTS floatForKey:@"px.tempMaskEMA"] : 0.5f); // 6383
                                        [enc setBytes:&emaF length:sizeof(emaF) atIndex:3];
                                         float bandPx6446 = [udTS objectForKey:@"px.edgeMaskBand"] ? [udTS floatForKey:@"px.edgeMaskBand"] : 28.0f; if (bandPx6446 < 0.0f) bandPx6446 = 0.0f; [enc setBytes:&bandPx6446 length:sizeof(bandPx6446) atIndex:4]; // 6446 px.edgeMaskBand
                                        int dbgF6531 = dbgOn0 ? 1 : 0;
                                        [enc setBytes:&dbgF6531 length:sizeof(dbgF6531) atIndex:5]; // 6531 DebugMask-Write nur bei debugColors
                                        [self dispatch:enc pipe:_mvMaskPipe w:sw h:sh];
                                        [enc endEncoding];
                                        if (_texReactiveMask2 && _maskBlurPipe) { // 6381 Blur
                                            enc = PXNewCE6534(cb, pcSB1_6534, 6, 7, PCP6534_MBLUR, &pcMask6534);
                                            [enc setTexture:_texReactiveMask atIndex:0];
                                            [enc setTexture:_texReactiveMask2 atIndex:1];
                                            [enc setBytes:&isz length:sizeof(isz) atIndex:0];
                                            [self dispatch:enc pipe:_maskBlurPipe w:sw h:sh];
                                            [enc endEncoding];
                                            if (!a23Legacy) {
                                                // A22/A23 Mode B: Pingpong-Pending setzen; Prev wird am Anfang des naechsten reactive-Blocks getauscht.
                                                if (_texReactiveMaskPrev) _reactivePrevSwapPending = YES;
                                            }
                                        }
                                        if (a23Legacy) {
                                            // A23 Mode A (Original 6543): Prev nach dem Blur per Blit aus Mask2 fortschreiben (exakt urspruengliche Semantik/Reihenfolge).
                                            if (_texReactiveMask2 && _texReactiveMaskPrev) {
                                                id<MTLBlitCommandEncoder> blitM = PXNewBlt6534(cb, pcSB1_6534, 8, 9, PCP6534_MPREV, &pcMask6534); // A23 Legacy-MaskPrevBlit
                                                [blitM copyFromTexture:_texReactiveMask2 sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(sw, sh, 1) toTexture:_texReactiveMaskPrev destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                                                [blitM endEncoding];
                                            }
                                        }
                                    }
                                    // 6371: Depth aus fused Expand (kein eigener Depth-Encoder mehr)
                                    } // 6369 kernelsOn-Ende
                                    _tScaler.colorTexture = srcTex; // 6453 (YUV-Jitter; Offset am Scaler unveraendert) // 6361
                                    int tDepthMode = [udTS objectForKey:@"px.tempDepthMode"] ? [udTS integerForKey:@"px.tempDepthMode"] : 0; // 6369
                                    _tScaler.depthTexture = (tDepthMode == 1) ? _texDepthDummy : _texDepthFull; // 6369
                                    _tScaler.motionTexture = denseOn ? _texMVRef : _texMV; // 6367
                                    _tScaler.outputTexture = _tOut1080 ? _texTempOut : _texRcas; // 6370
                                    _tScaler.reactiveMaskTexture = reactiveOn ? (_texReactiveMask2 ? _texReactiveMask2 : _texReactiveMask) : nil; // 6381
                                    float jitScaleF = [udTS objectForKey:@"px.tempJitterScale"] ? [udTS floatForKey:@"px.tempJitterScale"] : 1.0f; // 6379
                                    _tScaler.jitterOffsetX = jitOn ? jx * jitSignF * jitScaleF : 0.0f; // 6379
                                    _tScaler.jitterOffsetY = jitOn ? jy * jitSignF * jitScaleF : 0.0f; // 6379
                                    _tScaler.motionVectorScaleX = 1.0f; // A61: MV bleiben in 1080p-Eingabekoordinaten (colorTexture sw x sh, MV-Textur sw x sh); KEINE Skalierung mit outW/sw
                                    _tScaler.motionVectorScaleY = 1.0f; // A61: Apple-Semantik = vorherige Position in colorTexture; outputWidth aendert die MV-Einheit nicht
                                    int tResetMode = [udTS objectForKey:@"px.tempResetMode"] ? [udTS integerForKey:@"px.tempResetMode"] : 0; // 6369
                                    _tScaler.reset = (tResetMode == 2) ? YES : (_tResetPending || (tResetMode == 0 && (_prevGmErr > 15.0f) && (_tResetCd <= 0))); // 6369
                                    _tResetPending = NO;
                                    if (_tScaler.reset) _tResetCd = 120; // 6360
                                    if (ptOn6525) { PXPT6525Commit6525(cb, 1); cb = [_queue commandBuffer]; } // 6525 Split CB2 Post/MV -> CB3 Temporal
                                    g_tLogMvScaleX = _tScaler.motionVectorScaleX; g_tLogMvScaleY = _tScaler.motionVectorScaleY; // A63.0 Temporal-Diagnose
                                    g_tLogJitX = _tScaler.jitterOffsetX; g_tLogJitY = _tScaler.jitterOffsetY;
                                    g_tLogDepthMode = tDepthMode; g_tLogDepthFmt = (int32_t)_texDepthFull.pixelFormat;
                                    g_tLogScalerMode = 0;
                                    [_tScaler encodeToCommandBuffer:cb];
                                    if (_mvStatsPipe6496 && _mvStatsBuf6496 && [[NSUserDefaults standardUserDefaults] boolForKey:@"px.perfRings"]) { id<MTLTexture> mvSt6496 = denseOn ? _texMVRef : _texMV; if (mvSt6496) { id<MTLComputeCommandEncoder> menc6496 = [cb computeCommandEncoder]; [menc6496 setTexture:mvSt6496 atIndex:0]; [menc6496 setBuffer:_mvStatsBuf6496 offset:0 atIndex:0]; uint32_t ssz6496[2] = { 64, 36 }; [menc6496 setBytes:&ssz6496 length:sizeof(ssz6496) atIndex:1]; [self dispatch:menc6496 pipe:_mvStatsPipe6496 w:64 h:36]; [menc6496 endEncoding]; id<MTLBuffer> bufC6496 = _mvStatsBuf6496; int dFlag6496 = denseOn ? 1 : 0; int tw6496 = sw, th6496 = sh; [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull cbuf6496) { (void)cbuf6496; PXMeasureMVStats6496(bufC6496, dFlag6496, tw6496, th6496); }]; } } // 6496 MV-Diagnose
                                    _texPrevIn = srcTex; // 6421 Pingpong statt Blit-Kopie (Vorframe-Textur direkt, gleiche Pixel)
                                    useTemp = YES;
                                    if (ptOn6525) { ptT1_6525 = CFAbsoluteTimeGetCurrent(); PXPT6525Commit6525(cb, 2); rendCb1 = cb; cb = [_queue commandBuffer]; } else { rendCb1 = cb; [cb commit]; cb = [_queue commandBuffer]; } // 6413 aus 6412: Stufen-Split Temporal|Spatial (6525 diag)
                                                                    }
                            }
                        }
                    }
                    BOOL shed6487 = NO; // 6487 unter Druck optionale Stage-2-Paesse ueberspringen (Kernrekonstruktion bleibt)
                    { NSUserDefaults *udS6487 = [NSUserDefaults standardUserDefaults]; int shedOn6487 = [udS6487 objectForKey:@"px.stage2Shed"] ? (int)[udS6487 integerForKey:@"px.stage2Shed"] : 0; if (shedOn6487 != 0) { shed6487 = g_piperPressure6482; } if (shed6487) g_pShed6487++; g_shedLast6487 = shed6487 ? 1 : 0; g_shedFrame6487 = shed6487 ? 1 : 0; } // 6502: Druck kommt nur aus Perf-Tick-Hysterese
                    if (!useTemp || _tOut1080) { // 6370: 1080p-Zwischenstufe -> Spatial aufs Panel
                        _scaler.colorTexture = (useTemp && _tOut1080) ? _texTempOut : srcTex; // 6370
                        _scaler.outputTexture = _texRcas;
                        if (spatialModeScaler) g_tLogScalerMode = 1; // A63.0 Spatial-Kontrollpfad aktiv
                        [_scaler encodeToCommandBuffer:cb];
                        // A64.20: V2-Init Pre-Kernel in denselben CB (Runtime-Flag px.a64Mode; nur 10-Bit-HDR/BGR10A2/Spatial/2732x1537)
                        if (tenBit && spatialModeScaler && !useTemp && _intermediateFormat == MTLPixelFormatBGR10A2Unorm && _texRcas && outW == 2732 && outH == 1537 && storeW == 2732 && storeH == 1537) {
                            int a64SlotTmp = -1;
                            a64Req = [self a64PrepareFrame:cb yTex:yTex cTex:cTex spatial:_texRcas entryMt:a64EntryMt slotOut:&a64SlotTmp];
                            a64Slot = a64SlotTmp;
                        }
                    }
                    if (ptOn6525) { PXPT6525Commit6525(cb, 3); cb = [_queue commandBuffer]; } // 6525 Split CB4 Spatial -> CB5 Filter/Gate
                    // 6433: fused6433 ist Funktions-lokal deklariert (bei preSharpTex)
                    { NSUserDefaults *udC = [NSUserDefaults standardUserDefaults]; // 6400
                      float spatAmt = [udC objectForKey:@"px.tempSpatAmt"] ? [udC floatForKey:@"px.tempSpatAmt"] : 0.6f;
                      BOOL piperOnA46 = ([[NSUserDefaults standardUserDefaults] integerForKey:@"px.piperOnA46"] != 0); // A48: Piper-INFERENZ (Feed/Submit/Piper-HP) Default AUS; entkoppelt von Self-HP-Detail
                      float pipAmt = [udC objectForKey:@"px.tempPiperAmt"] ? [udC floatForKey:@"px.tempPiperAmt"] : 0.6f; // A48: Self-HP-Detailstaerke Default 0.6 (auch bei Piper aus -> px_detailmap aus _texRcas + fused px_rcas_detail_read)
                      id<MTLTexture> aiTex = nil; float useAmt = 0.0f;
                      if (useTemp && piperOnA46 && pipAmt > 0.001f && !shed6487) { // A48: Piper-Feed/Submit/Pickup nur bei piperOnA46=1 (6402/6487)
                          int pw = PXPiperInW(); int ph = PXPiperInH();
                          if (pw > 0 && ph > 0) {
                              if (!_piperInBuf || CVPixelBufferGetWidth(_piperInBuf) != (size_t)pw || CVPixelBufferGetHeight(_piperInBuf) != (size_t)ph) {
                                  if (_piperInBuf) CVPixelBufferRelease(_piperInBuf);
                                  NSDictionary *piperAttrs = @{(__bridge NSString *)kCVPixelBufferMetalCompatibilityKey: @YES};
                                  CVPixelBufferCreate(kCFAllocatorDefault, pw, ph, kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)piperAttrs, &_piperInBuf);
                              }
                              if (_piperInBuf) {
                                  CVMetalTextureRef inRef = NULL;
                                  if (CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, _texCache, _piperInBuf, NULL, MTLPixelFormatBGRA8Unorm, pw, ph, 0, &inRef) == kCVReturnSuccess) {
                                      id<MTLTexture> inTex = CVMetalTextureGetTexture(inRef);
                                      uint32_t psz[2] = { (uint32_t)pw, (uint32_t)ph };
                                      float pipGate = [udC objectForKey:@"px.tempPiperGate"] ? [udC floatForKey:@"px.tempPiperGate"] : 2.0f; // 6406
                                      float pipMinMs = [udC objectForKey:@"px.tempPiperMinMs"] ? [udC floatForKey:@"px.tempPiperMinMs"] : 1500.0f; // 6406
                                      CFAbsoluteTime nowT = CFAbsoluteTimeGetCurrent(); // 6406
                                      // 6502: Druckzustand kommt nur aus der Perf-Tick-Hysterese (2 belastete 1s-Fenster); kein Sofort-Latch durch Pending oder Einzelspike
                                      BOOL pres6482 = g_piperPressure6482;
                                      double pipMinEff6482 = pres6482 ? 1e12 : (g_piperSlowResume6484 ? fmax((double)pipMinMs, 1500.0) : (double)pipMinMs); // 6484 Druck: keine neuen Piper-Jobs
                                      BOOL gateOk6482 = (fabsf(_prevGmX) + fabsf(_prevGmY) < pipGate);
                                      double sinceMs6482 = (nowT - _piperLastSubmitT) * 1000.0;
                                      BOOL wantNormal6482 = gateOk6482 && (sinceMs6482 >= (double)pipMinMs);
                                      BOOL wantGo6482 = gateOk6482 && (sinceMs6482 >= pipMinEff6482);
                                      BOOL pipBusy6482 = (PXPiperBusy() != 0);
                                      BOOL freeze6483 = ([udC objectForKey:@"px.piperFreeze"] ? (int)[udC integerForKey:@"px.piperFreeze"] : 0) != 0; // 6483 A/B
                                      BOOL pipGo = wantGo6482 && !pipBusy6482 && !freeze6483;
                                      if (gateOk6482 && !pipGo) g_pPiperDeferred6482++; // 6482/6484 single-flight / Druck / Freeze verzoegert
                                      if (pipGo) {
                                          enc = PXNewCE6534(cb, pcSB2_6534, 0, 1, PCP6534_PIPERFEED, &pcMask6534);
                                          [enc setTexture:srcTex atIndex:0];
                                          [enc setTexture:inTex atIndex:1];
                                          [enc setBytes:&psz length:sizeof(psz) atIndex:0];
                                          [self dispatch:enc pipe:_copyHdrPipe w:pw h:ph];
                                          [enc endEncoding];
                                          PXPiperSubmit(_piperInBuf); _piperAccX = 0.0f; _piperAccY = 0.0f; _piperLastSubmitT = nowT; g_pPiperStarted6482++; g_piperDoneEst6482 = nowT + (PXPiperMs() > 1.0 ? PXPiperMs() : 240.0) / 1000.0; // 6406/6482
                                          g_piperSlowResume6484 = NO; // 6484
                                      }
                                      CFRelease(inRef);
                                  }
                              }
                          }
                          _piperAccX += _prevGmX; _piperAccY += _prevGmY; // 6401
                          CVPixelBufferRef pb = PXPiperLatest();
                          [[NSUserDefaults standardUserDefaults] setBool:(PXPiperOK() != 0) forKey:@"px.piperOK"];
                          if (pb && PXPiperDivisor() <= 14 && fabsf(_piperAccX) < 48.0f && fabsf(_piperAccY) < 48.0f) { // 6401
                              size_t bppP = CVPixelBufferGetWidth(pb) ? (CVPixelBufferGetBytesPerRow(pb) / CVPixelBufferGetWidth(pb)) : 0;
                              MTLPixelFormat pf = (bppP == 4) ? MTLPixelFormatBGRA8Unorm : (bppP == 8) ? MTLPixelFormatRG32Float : (bppP == 16) ? MTLPixelFormatRGBA32Float : MTLPixelFormatInvalid;
                              CVMetalTextureRef outRef = NULL;
                              if (pf != MTLPixelFormatInvalid && CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, _texCache, pb, NULL, pf, CVPixelBufferGetWidth(pb), CVPixelBufferGetHeight(pb), 0, &outRef) == kCVReturnSuccess) {
                                  aiTex = CVMetalTextureGetTexture(outRef);
                                  useAmt = pipAmt;
                                  CFRelease(outRef);
                              }
                          }
                      }
                      BOOL spatFb6488 = [udC objectForKey:@"px.spatFallback"] ? ([udC integerForKey:@"px.spatFallback"] != 0) : NO; // 6488 Extra-Scaler-Fallback standardmaessig aus
                      if (!aiTex && useTemp && spatAmt > 0.001f && !shed6487 && spatFb6488 && _texSpatOut && _scaler && _detailPipe) { // 6400 Spatial-Detail (opt-in)
                          _scaler.colorTexture = srcTex;
                          _scaler.outputTexture = _texSpatOut;
                          [_scaler encodeToCommandBuffer:cb];
                          aiTex = _texSpatOut;
                          useAmt = spatAmt;
                      }
                      // 6518 TIE: schlafende Denoiser (Default aus) vor Detail/RCAS; Basis = Spatial-Output
                      id<MTLTexture> stage2Base6518 = _texRcas;
                      int spFuse6518 = 0; float spFuseL6518 = 0.0f, spFuseC6518 = 0.0f, spFuseSigS6518 = 1.0f, spFuseSigR6518 = 0.012f; // 6521 fusionierter Spatial-Filter
                      { NSUserDefaults *udD18 = [NSUserDefaults standardUserDefaults];
                        BOOL linPath18 = tenBit && _useLinYuv && _p010LinPipe && _texRcas && (_texRcas.pixelFormat == MTLPixelFormatRGBA16Float);
                        BOOL spOn18 = linPath18 && ([udD18 objectForKey:@"px.texSpatialEnabled"] ? ([udD18 integerForKey:@"px.texSpatialEnabled"] != 0) : NO);
                        float spStr18 = [udD18 objectForKey:@"px.texSpatialStrength"] ? [udD18 floatForKey:@"px.texSpatialStrength"] : 0.0f;
                        float chStr18 = [udD18 objectForKey:@"px.texChromaStrength"] ? [udD18 floatForKey:@"px.texChromaStrength"] : 0.0f;
                        BOOL tpOn18 = linPath18 && ([udD18 objectForKey:@"px.texTemporalEnabled"] ? ([udD18 integerForKey:@"px.texTemporalEnabled"] != 0) : NO);
                        BOOL spFusedCfg18 = [udD18 objectForKey:@"px.texSpatialFused"] ? ([udD18 integerForKey:@"px.texSpatialFused"] != 0) : YES; // 6521
                        if (spOn18 && spFusedCfg18 && (spStr18 > 0.001f || chStr18 > 0.001f)) { // 6521: Filter im fused Detail/RCAS-Pass, kein Extra-Pass
                            spFuse6518 = 1; spFuseL6518 = spStr18; spFuseC6518 = chStr18;
                            spFuseSigS6518 = [udD18 objectForKey:@"px.texSpatialSigmaS"] ? [udD18 floatForKey:@"px.texSpatialSigmaS"] : 1.0f;
                            spFuseSigR6518 = [udD18 objectForKey:@"px.texSpatialSigmaR"] ? [udD18 floatForKey:@"px.texSpatialSigmaR"] : 0.012f;
                        } else if (spOn18 && (spStr18 > 0.001f || chStr18 > 0.001f) && _texDenSpatPipe6518 && _texRcas) {
                            if (!_texDenSpatial6518 || _texDenSpatial6518.width != (NSUInteger)outW || _texDenSpatial6518.height != (NSUInteger)outH || _texDenSpatial6518.pixelFormat != _texRcas.pixelFormat) {
                                _texDenSpatial6518 = nil;
                                MTLTextureDescriptor *dd18 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:_texRcas.pixelFormat width:outW height:outH mipmapped:NO];
                                dd18.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; dd18.storageMode = MTLStorageModePrivate;
                                _texDenSpatial6518 = [_device newTextureWithDescriptor:dd18];
                            }
                            if (_texDenSpatial6518) {
                                float sigS18 = [udD18 objectForKey:@"px.texSpatialSigmaS"] ? [udD18 floatForKey:@"px.texSpatialSigmaS"] : 1.0f;
                                float sigR18 = [udD18 objectForKey:@"px.texSpatialSigmaR"] ? [udD18 floatForKey:@"px.texSpatialSigmaR"] : 0.012f;
                                int rad18 = [udD18 objectForKey:@"px.texSpatialRadius"] ? (int)[udD18 integerForKey:@"px.texSpatialRadius"] : 1;
                                uint32_t dsz18[2] = { (uint32_t)outW, (uint32_t)outH };
                                enc = PXNewCE6534(cb, pcSB2_6534, 2, 3, PCP6534_SPATIALDEN, &pcMask6534);
                                [enc setTexture:_texRcas atIndex:0];
                                [enc setTexture:_texDenSpatial6518 atIndex:1];
                                [enc setBytes:&dsz18 length:sizeof(dsz18) atIndex:0];
                                [enc setBytes:&sigS18 length:sizeof(sigS18) atIndex:1];
                                [enc setBytes:&sigR18 length:sizeof(sigR18) atIndex:2];
                                [enc setBytes:&spStr18 length:sizeof(spStr18) atIndex:3];
                                [enc setBytes:&chStr18 length:sizeof(chStr18) atIndex:4];
                                [enc setBytes:&rad18 length:sizeof(rad18) atIndex:5];
                                [self dispatch:enc pipe:_texDenSpatPipe6518 w:outW h:outH];
                                [enc endEncoding];
                                stage2Base6518 = _texDenSpatial6518;
                            }
                        }
                        id<MTLTexture> mv18 = _texMVRef ? _texMVRef : _texMV;
                        if (tpOn18 && _texDenTempPipe6518 && mv18) {
                            if (!_texDenTemporalA6518 || !_texDenTemporalB6518 || _texDenTemporalA6518.width != (NSUInteger)outW || _texDenTemporalA6518.height != (NSUInteger)outH || _texDenTemporalA6518.pixelFormat != _texRcas.pixelFormat) {
                                _texDenTemporalA6518 = nil; _texDenTemporalB6518 = nil;
                                for (int ti18 = 0; ti18 < 2; ti18++) {
                                    MTLTextureDescriptor *dd18 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:_texRcas.pixelFormat width:outW height:outH mipmapped:NO];
                                    dd18.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; dd18.storageMode = MTLStorageModePrivate;
                                    id<MTLTexture> tt18 = [_device newTextureWithDescriptor:dd18];
                                    if (ti18 == 0) _texDenTemporalA6518 = tt18; else _texDenTemporalB6518 = tt18;
                                }
                                _texDenTemporalValid6518 = NO;
                            }
                            if (_texDenTemporalA6518 && _texDenTemporalB6518) {
                                float maxA18 = [udD18 objectForKey:@"px.texTemporalMaxAlpha"] ? [udD18 floatForKey:@"px.texTemporalMaxAlpha"] : 0.12f;
                                float tau18 = [udD18 objectForKey:@"px.texTemporalResidualLimit"] ? [udD18 floatForKey:@"px.texTemporalResidualLimit"] : 0.012f;
                                float eLow18 = [udD18 objectForKey:@"px.texEdgeLow"] ? [udD18 floatForKey:@"px.texEdgeLow"] : 0.004f;
                                float eHigh18 = [udD18 objectForKey:@"px.texEdgeHigh"] ? [udD18 floatForKey:@"px.texEdgeHigh"] : 0.015f;
                                int edgeProt18 = [udD18 objectForKey:@"px.texEdgeProtection"] ? (int)[udD18 integerForKey:@"px.texEdgeProtection"] : 1;
                                int reactProt18 = ([udD18 objectForKey:@"px.texReactiveProtection"] ? (int)[udD18 integerForKey:@"px.texReactiveProtection"] : 1);
                                if (!_texReactiveMask2) reactProt18 = 0;
                                int cutReset18 = [udD18 objectForKey:@"px.texSceneCutReset"] ? (int)[udD18 integerForKey:@"px.texSceneCutReset"] : 1;
                                CFAbsoluteTime now18 = CFAbsoluteTimeGetCurrent();
                                int reset18 = (!_texDenTemporalValid6518 || (now18 - _texDenTemporalLastT6518) > 0.5 || (cutReset18 && g_paeCut6517)) ? 1 : 0;
                                uint32_t tsz18[2] = { (uint32_t)outW, (uint32_t)outH };
                                uint32_t msz18[2] = { (uint32_t)mv18.width, (uint32_t)mv18.height };
                                id<MTLTexture> mask18 = _texReactiveMask2 ? _texReactiveMask2 : stage2Base6518;
                                enc = [cb computeCommandEncoder];
                                [enc setTexture:stage2Base6518 atIndex:0];
                                [enc setTexture:_texDenTemporalA6518 atIndex:1];
                                [enc setTexture:mv18 atIndex:2];
                                [enc setTexture:mask18 atIndex:3];
                                [enc setTexture:_texDenTemporalB6518 atIndex:4];
                                [enc setBytes:&tsz18 length:sizeof(tsz18) atIndex:0];
                                [enc setBytes:&msz18 length:sizeof(msz18) atIndex:1];
                                [enc setBytes:&maxA18 length:sizeof(maxA18) atIndex:2];
                                [enc setBytes:&tau18 length:sizeof(tau18) atIndex:3];
                                [enc setBytes:&eLow18 length:sizeof(eLow18) atIndex:4];
                                [enc setBytes:&eHigh18 length:sizeof(eHigh18) atIndex:5];
                                [enc setBytes:&edgeProt18 length:sizeof(edgeProt18) atIndex:6];
                                [enc setBytes:&reactProt18 length:sizeof(reactProt18) atIndex:7];
                                [enc setBytes:&reset18 length:sizeof(reset18) atIndex:8];
                                [self dispatch:enc pipe:_texDenTempPipe6518 w:outW h:outH];
                                [enc endEncoding];
                                stage2Base6518 = _texDenTemporalB6518;
                                id<MTLTexture> tSwap18 = _texDenTemporalA6518; _texDenTemporalA6518 = _texDenTemporalB6518; _texDenTemporalB6518 = tSwap18;
                                _texDenTemporalValid6518 = YES; _texDenTemporalLastT6518 = now18;
                            }
                        } else if (!tpOn18) { _texDenTemporalValid6518 = NO; }
                      }
                      if (stage2Base6518 != _texRcas) preSharpTex = stage2Base6518;
                      // 6520 Auto-Struktur-Gate: Gate-Map 640x360 + 160x90-Stichprobe -> TL/TH (Perzentile, EMA, max. Aenderung)
                      float gateLowUse6520 = 0.006f, gateHighUse6520 = 0.030f, chromaMix6520 = 0.0f;
                      { NSUserDefaults *udG20 = [NSUserDefaults standardUserDefaults];
                        BOOL linG20 = tenBit && _useLinYuv && _p010LinPipe && stage2Base6518 && (stage2Base6518.pixelFormat == MTLPixelFormatRGBA16Float);
                        BOOL autoG20 = [udG20 objectForKey:@"px.texAutoGate"] ? ([udG20 integerForKey:@"px.texAutoGate"] != 0) : YES;
                        float mLow20 = [udG20 objectForKey:@"px.texGateGradientLow"] ? [udG20 floatForKey:@"px.texGateGradientLow"] : 0.0008f;
                        float mHigh20 = [udG20 objectForKey:@"px.texGateGradientHigh"] ? [udG20 floatForKey:@"px.texGateGradientHigh"] : 0.0045f;
                        int cp20 = [udG20 objectForKey:@"px.texGateChromaProtection"] ? (int)[udG20 integerForKey:@"px.texGateChromaProtection"] : 1;
                        chromaMix6520 = cp20 ? 0.85f : 0.0f;
                        gateLowUse6520 = mLow20; gateHighUse6520 = mHigh20;
                        if (linG20 && _gateMapPipe6520) {
                            if (!_texGateMap6520) {
                                MTLTextureDescriptor *gd20 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float width:320 height:180 mipmapped:NO];
                                gd20.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; gd20.storageMode = MTLStorageModePrivate;
                                _texGateMap6520 = [_device newTextureWithDescriptor:gd20];
                            }
                            int gSlot20 = -1;
                            if (autoG20) {
                                int updRate20 = [udG20 objectForKey:@"px.texGateUpdateRate"] ? (int)[udG20 integerForKey:@"px.texGateUpdateRate"] : 8;
                                if (updRate20 < 1) updRate20 = 1;
                                BOOL gStart20 = ((g_gateFrameTick6520 % (unsigned)updRate20) == 0u);
                                g_gateFrameTick6520++;
                                gSlot20 = PXGateStatsPrepare6520(YES, gStart20 && (_gateStatsPipe6520 != nil) && (_texGateMap6520 != nil));
                            }
                            if (_texGateMap6520) {
                                uint32_t gb20[2] = { (uint32_t)outW, (uint32_t)outH };
                            if (_gateMapPipe6520 && stage2Base6518) { // A47: innerhalb if (_texGateMap6520): zusaetzlich Pipe + Ein-/Ausgabetexturen; Frische-Flag nur nach kodiertem Dispatch
                                id<MTLComputeCommandEncoder> gEnc20A46 = PXNewCE6534(cb, pcSB2_6534, 4, 5, PCP6534_GATEMAP, &pcMask6534);
                                if (gEnc20A46) {
                                    [gEnc20A46 setTexture:stage2Base6518 atIndex:0];
                                    [gEnc20A46 setTexture:_texGateMap6520 atIndex:1];
                                    [gEnc20A46 setBytes:&gb20 length:sizeof(gb20) atIndex:0];
                                    [self dispatch:gEnc20A46 pipe:_gateMapPipe6520 w:320 h:180];
                                    [gEnc20A46 endEncoding];
                                    g_gateMapFreshA46 = 1;
                                }
                            }
                                if (gSlot20 >= 0 && g_gateStatsBuf6520[gSlot20] && g_nbrStatsBuf6522[gSlot20] && _gateStatsPipe6520) {
                                    float nStrL6522 = spFuse6518 ? spFuseL6518 : 0.0f;
                                    float nStrC6522 = spFuse6518 ? spFuseC6518 : 0.0f;
                                    float nSigS6522 = spFuseSigS6518; float nSigR6522 = spFuseSigR6518;
                                    float nBeta6522 = [udG20 objectForKey:@"px.texFusedNeighborBeta"] ? [udG20 floatForKey:@"px.texFusedNeighborBeta"] : 0.35f;
                                    float nNbrSigR6522 = [udG20 objectForKey:@"px.texFusedNeighborSigmaR"] ? [udG20 floatForKey:@"px.texFusedNeighborSigmaR"] : 0.012f;
                                    int nCorrOn6522 = [udG20 objectForKey:@"px.texFusedNeighborCorrection"] ? (int)[udG20 integerForKey:@"px.texFusedNeighborCorrection"] : 1;
                                    if (nCorrOn6522 == 0) nBeta6522 = 0.0f;
                                    int nNbrDiagOn6522 = [udG20 objectForKey:@"px.texNbrDiag"] ? ([udG20 integerForKey:@"px.texNbrDiag"] != 0) : NO;
                                    g_nbrDiagOn6522 = nNbrDiagOn6522 ? 1 : 0;
                                    int nNbrOn6523 = nNbrDiagOn6522 ? 1 : 0;
                                    uint32_t nbSz6522[2] = { (uint32_t)outW, (uint32_t)outH };
                                    enc = PXNewCE6534(cb, pcSB2_6534, 6, 7, PCP6534_GATESTATS, &pcMask6534);
                                    [enc setTexture:_texGateMap6520 atIndex:0];
                                    [enc setTexture:stage2Base6518 atIndex:1];
                                    [enc setBuffer:g_gateStatsBuf6520[gSlot20] offset:0 atIndex:0];
                                    [enc setBuffer:g_nbrStatsBuf6522[gSlot20] offset:0 atIndex:1];
                                    [enc setBytes:&nbSz6522 length:sizeof(nbSz6522) atIndex:2];
                                    [enc setBytes:&nStrL6522 length:sizeof(nStrL6522) atIndex:3];
                                    [enc setBytes:&nStrC6522 length:sizeof(nStrC6522) atIndex:4];
                                    [enc setBytes:&nSigS6522 length:sizeof(nSigS6522) atIndex:5];
                                    [enc setBytes:&nSigR6522 length:sizeof(nSigR6522) atIndex:6];
                                    [enc setBytes:&nBeta6522 length:sizeof(nBeta6522) atIndex:7];
                                    [enc setBytes:&nNbrSigR6522 length:sizeof(nNbrSigR6522) atIndex:8];
                                    [enc setBytes:&nNbrOn6523 length:sizeof(nNbrOn6523) atIndex:9];
                                    [self dispatch:enc pipe:_gateStatsPipe6520 w:160 h:90];
                                    [enc endEncoding];
                                    int gSlotH20 = gSlot20;
                                    [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull gcb20) { (void)gcb20; PXGateStatsDone6520(gSlotH20); }];
                                }
                            }
                            if (autoG20) { gateLowUse6520 = (float)g_gateTL6520; gateHighUse6520 = (float)g_gateTH6520; }
                        } else if (autoG20) { gateLowUse6520 = (float)g_gateTL6520; gateHighUse6520 = (float)g_gateTH6520; }
                        if (gateHighUse6520 < gateLowUse6520 + 0.002f) gateHighUse6520 = gateLowUse6520 + 0.002f;
                        g_gateLowUse6520 = gateLowUse6520; g_gateHighUse6520 = gateHighUse6520; g_gateChromaMix6520 = chromaMix6520;
                      }
                      if (ptOn6525) { PXPT6525Commit6525(cb, 4); cb = [_queue commandBuffer]; } // 6525 Split CB5 Filter/Gate -> CB6 Detail/RCAS
                      float rcasPrefF6433 = 0.2f; { NSNumber *rcasNumF = [udC objectForKey:@"px.fsr1Sharpness"]; if (rcasNumF) rcasPrefF6433 = [rcasNumF floatValue]; if (rcasPrefF6433 < -0.6f) rcasPrefF6433 = -0.6f; if (rcasPrefF6433 > 1.0f) rcasPrefF6433 = 1.0f; } if (shed6487) rcasPrefF6433 = 1.0f; if (a61MinA61) rcasPrefF6433 = 1.0f; // A61: Minimalpfad ohne Detailmap/Detail/RCAS-Fusion // 6433/6487
                      // 6526 Unified Detail/RCAS: Detailquelle = Piper (frisch) oder Fallback _texRcas (Spatial-Output), HP-Map R16F; Detail/RCAS laeuft immer.
                      BOOL piperFresh6526 = (aiTex && useAmt > 0.001f);
                      BOOL fallbackReady6526 = (!piperFresh6526 && pipAmt > 0.001f);
                      id<MTLTexture> hpMap6526 = nil; BOOL hpFromPiper6526 = NO; BOOL hpBuilt6526 = NO;
                      if ((piperFresh6526 || fallbackReady6526) && _detailMapPipe6526 && _rcasDetailPipe && _texRcas && _texFinal && rcasPrefF6433 < 0.999f && ![[NSUserDefaults standardUserDefaults] boolForKey:@"px.debugColors"]) {
                          if (piperFresh6526) {
                              uint64_t pg6526 = PXPiperGen();
                              if (!_texPiperHP6526 || _texPiperHP6526.width != aiTex.width || _texPiperHP6526.height != aiTex.height) { _texPiperHP6526 = PXMakeHP6526(_device, aiTex.width, aiTex.height); _piperHPValid6526 = NO; }
                              if (_texPiperHP6526 && (!_piperHPValid6526 || pg6526 != _piperHPGen6526)) {
                                  enc = PXNewCE6534(cb, pcSB2_6534, 24, 25, PCP6534_DETAILMAP, &pcMask6534); [enc setTexture:aiTex atIndex:0]; [enc setTexture:_texPiperHP6526 atIndex:1]; [self dispatch:enc pipe:_detailMapPipe6526 w:(int)aiTex.width h:(int)aiTex.height]; [enc endEncoding]; // A33: eigener pcTiming-Slot DetailMap // 6526 HP-Map aus Piper (nur neue Generation)
                                  _piperHPGen6526 = pg6526; _piperHPValid6526 = YES; hpBuilt6526 = YES; g_texHPBuilds6526++; g_texHPMode6526 = 2;
                              }
                              if (_texPiperHP6526) { hpMap6526 = _texPiperHP6526; hpFromPiper6526 = YES; if (!hpBuilt6526) g_texHPMode6526 = 1; }
                          }
                          if (!hpMap6526 && fallbackReady6526) {
                              if (!_texFallbackHP6526 || _texFallbackHP6526.width != (NSUInteger)outW || _texFallbackHP6526.height != (NSUInteger)outH) { _texFallbackHP6526 = PXMakeHP6526(_device, (NSUInteger)outW, (NSUInteger)outH); }
                              if (_texFallbackHP6526) {
                                  enc = PXNewCE6534(cb, pcSB2_6534, 24, 25, PCP6534_DETAILMAP, &pcMask6534); [enc setTexture:_texRcas atIndex:0]; [enc setTexture:_texFallbackHP6526 atIndex:1]; [self dispatch:enc pipe:_detailMapPipe6526 w:outW h:outH]; [enc endEncoding]; // A33: eigener pcTiming-Slot DetailMap // 6526 HP-Map Fallback aus _texRcas (Spatial-Output vor Bilateral)
                                  hpMap6526 = _texFallbackHP6526; hpBuilt6526 = YES; g_texHPBuilds6526++; g_texHPFallback6526++; g_texHPMode6526 = 3;
                              }
                          }
                      }
                      if (hpMap6526 && _rcasDetailPipe && _texRcas && _texFinal && rcasPrefF6433 < 0.999f && ![[NSUserDefaults standardUserDefaults] boolForKey:@"px.debugColors"]) { // 6526 ein Pass: Detail (HP-Map) + RCAS
                          float useAmtEff6526 = hpFromPiper6526 ? useAmt : pipAmt;
                          float sharpF6433 = exp2f(-rcasPrefF6433);
                          float detFloorF6433 = [udC objectForKey:@"px.detailFloor"] ? [udC floatForKey:@"px.detailFloor"] : 0.002f;
                          float wvF6433[2] = { 0.0f, 0.0f };
                          if (hpFromPiper6526 && aiTex != _texSpatOut && _detailWarpPipe) { float wMulF = [udC objectForKey:@"px.tempPiperWarp"] ? [udC floatForKey:@"px.tempPiperWarp"] : -1.0f; wvF6433[0] = _piperAccX * wMulF / (float)outW; wvF6433[1] = _piperAccY * wMulF / (float)outH; } // 6401 Piper-Warp wie bisher (Fallback: 0)
                          uint32_t oszF6433[2] = { (uint32_t)outW, (uint32_t)outH };
                          int adDet6519 = [udC objectForKey:@"px.texAdaptiveDetail"] ? (int)[udC integerForKey:@"px.texAdaptiveDetail"] : 1;
                          int adRcas6519 = [udC objectForKey:@"px.texAdaptiveRCAS"] ? (int)[udC integerForKey:@"px.texAdaptiveRCAS"] : 1;
                          float detFlat6519 = [udC objectForKey:@"px.texDetailFlatScale"] ? [udC floatForKey:@"px.texDetailFlatScale"] : 0.30f;
                          if (a45DetFlatByp) detFlat6519 = 1.0f; // A45 v3: sDet = 1.0 + gateG*(detEdge-1.0) (gleicher Kernel/Unterstuetzung; GateMap/Chroma/RCAS unveraendert)
                          float detEdge6519 = [udC objectForKey:@"px.texDetailEdgeScale"] ? [udC floatForKey:@"px.texDetailEdgeScale"] : 1.10f;
                          float rcasFlat6519 = [udC objectForKey:@"px.texRCASFlat"] ? [udC floatForKey:@"px.texRCASFlat"] : 0.80f;
                          float rcasEdge6519 = [udC objectForKey:@"px.texRCASEdge"] ? [udC floatForKey:@"px.texRCASEdge"] : 0.10f;
                          float gateLow6519 = gateLowUse6520;
                          float gateHigh6519 = gateHighUse6520;
                          float chromaMix6519 = chromaMix6520;
                          int spEnF6518 = spFuse6518;
                          float spLF6518 = spFuseL6518;
                          float spCF6518 = spFuseC6518;
                          float spSsF6518 = spFuseSigS6518;
                          float spSrF6518 = spFuseSigR6518;
                          BOOL rcasReadA26 = [udC objectForKey:@"px.rcasReadA26"] ? ([udC integerForKey:@"px.rcasReadA26"] != 0) : YES; // A26 Diagnose: Default Read; 0 = Original-Sample
                          BOOL hpReadA26 = (hpFromPiper6526 == NO && rcasReadA26 && _rcasDetailReadPipe != nil); // A26: nur Fallback (warp={0,0}, HP-Map==tsize); Piper immer Original
                          id<MTLComputePipelineState> rcasPipeA26 = hpReadA26 ? _rcasDetailReadPipe : _rcasDetailPipe;
                          int nbrCorr6522 = [udC objectForKey:@"px.texFusedNeighborCorrection"] ? (int)[udC integerForKey:@"px.texFusedNeighborCorrection"] : 1;
                          float nbrBeta6522 = [udC objectForKey:@"px.texFusedNeighborBeta"] ? [udC floatForKey:@"px.texFusedNeighborBeta"] : 0.35f;
                          float nbrSigR6522 = [udC objectForKey:@"px.texFusedNeighborSigmaR"] ? [udC floatForKey:@"px.texFusedNeighborSigmaR"] : 0.012f;
                          enc = PXNewCE6534(cb, pcSB2_6534, 8, 9, PCP6534_RCAS, &pcMask6534);
                          [enc setTexture:stage2Base6518 atIndex:0];
                          [enc setTexture:hpMap6526 atIndex:1];
                          [enc setTexture:_texFinal atIndex:2];
                          [enc setTexture:(_texGateMap6520 ? _texGateMap6520 : stage2Base6518) atIndex:3];
                          [enc setBytes:&sharpF6433 length:sizeof(sharpF6433) atIndex:0];
                          [enc setBytes:&oszF6433 length:sizeof(oszF6433) atIndex:1];
                          [enc setBytes:&useAmtEff6526 length:sizeof(useAmtEff6526) atIndex:2];
                          [enc setBytes:&detFloorF6433 length:sizeof(detFloorF6433) atIndex:3];
                          [enc setBytes:&wvF6433 length:sizeof(wvF6433) atIndex:4];
                          [enc setBytes:&adDet6519 length:sizeof(adDet6519) atIndex:5];
                          [enc setBytes:&adRcas6519 length:sizeof(adRcas6519) atIndex:6];
                          [enc setBytes:&detFlat6519 length:sizeof(detFlat6519) atIndex:7];
                          [enc setBytes:&detEdge6519 length:sizeof(detEdge6519) atIndex:8];
                          [enc setBytes:&rcasFlat6519 length:sizeof(rcasFlat6519) atIndex:9];
                          [enc setBytes:&rcasEdge6519 length:sizeof(rcasEdge6519) atIndex:10];
                          [enc setBytes:&gateLow6519 length:sizeof(gateLow6519) atIndex:11];
                          [enc setBytes:&gateHigh6519 length:sizeof(gateHigh6519) atIndex:12];
                          [enc setBytes:&chromaMix6519 length:sizeof(chromaMix6519) atIndex:13];
                          [enc setBytes:&spEnF6518 length:sizeof(spEnF6518) atIndex:14];
                          [enc setBytes:&spLF6518 length:sizeof(spLF6518) atIndex:15];
                          [enc setBytes:&spCF6518 length:sizeof(spCF6518) atIndex:16];
                          [enc setBytes:&spSsF6518 length:sizeof(spSsF6518) atIndex:17];
                          [enc setBytes:&spSrF6518 length:sizeof(spSrF6518) atIndex:18];
                          [enc setBytes:&nbrCorr6522 length:sizeof(nbrCorr6522) atIndex:19];
                          [enc setBytes:&nbrBeta6522 length:sizeof(nbrBeta6522) atIndex:20];
                          [enc setBytes:&nbrSigR6522 length:sizeof(nbrSigR6522) atIndex:21];
                          [self dispatch:enc pipe:rcasPipeA26 w:outW h:outH]; // 6433 / A26
                          [enc endEncoding];
                          fused6433 = YES;
                      } else if (aiTex && useAmt > 0.001f && _detailPipe && _texRcas) { // 6433 Fallback: bisheriger Pfad (Detail+Blit, dann RCAS unten)
                          if (!_texDetail || _detW != outW || _detH != outH || _detFmt != _texRcas.pixelFormat) { _texDetail = nil; MTLTextureDescriptor *td2 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:_texRcas.pixelFormat width:outW height:outH mipmapped:NO]; td2.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; td2.storageMode = MTLStorageModePrivate; _texDetail = [_device newTextureWithDescriptor:td2]; _detW = outW; _detH = outH; _detFmt = _texRcas.pixelFormat; }
                          if (_texDetail) {
                              float detFloor2 = [udC objectForKey:@"px.detailFloor"] ? [udC floatForKey:@"px.detailFloor"] : 0.002f;
                              uint32_t csz[2] = { (uint32_t)outW, (uint32_t)outH };
                              enc = [cb computeCommandEncoder];
                              [enc setTexture:stage2Base6518 atIndex:0];
                              [enc setTexture:aiTex atIndex:1];
                              [enc setTexture:_texDetail atIndex:2];
                              [enc setBytes:&csz length:sizeof(csz) atIndex:0];
                              [enc setBytes:&useAmt length:sizeof(useAmt) atIndex:1];
                              [enc setBytes:&detFloor2 length:sizeof(detFloor2) atIndex:2];
                              if (aiTex == _texSpatOut || !_detailWarpPipe) { [self dispatch:enc pipe:_detailPipe w:outW h:outH]; } // 6401 Spatial ohne Warp
                              else { float wMul = [udC objectForKey:@"px.tempPiperWarp"] ? [udC floatForKey:@"px.tempPiperWarp"] : -1.0f; float wv[2] = { _piperAccX * wMul / (float)outW, _piperAccY * wMul / (float)outH }; [enc setBytes:&wv length:sizeof(wv) atIndex:3]; [self dispatch:enc pipe:_detailWarpPipe w:outW h:outH]; } // 6401
                              [enc endEncoding];
                              id<MTLBlitCommandEncoder> blitS = [cb blitCommandEncoder];
                              [blitS copyFromTexture:_texDetail sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(outW, outH, 1) toTexture:_texRcas destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                              [blitS endEncoding];
                          }
                      } }
                }
            }
        }

        // 3. FSR1 RCAS sharpening (PXPlay default fsrSharpening 0.2 -> exp2(-0.2))
        uint32_t outSize[2] = { (uint32_t)outW, (uint32_t)outH };
        { BOOL dbgOn = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.debugColors"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.debugColors"] : NO; // 6385
          if (dbgOn && _texDebugMask && _dbgOverlayPipe && _texRcas) {
              if (!_texDbgOut || _texDbgOut.width != (NSUInteger)outW || _texDbgOut.height != (NSUInteger)outH || _texDbgOut.pixelFormat != _texRcas.pixelFormat) { _texDbgOut = nil; MTLTextureDescriptor *od = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:_texRcas.pixelFormat width:outW height:outH mipmapped:NO]; od.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; od.storageMode = MTLStorageModePrivate; _texDbgOut = [_device newTextureWithDescriptor:od]; }
              if (_texDbgOut) { enc = [cb computeCommandEncoder]; [enc setTexture:_texRcas atIndex:0]; [enc setTexture:_texDebugMask atIndex:1]; [enc setTexture:_texDbgOut atIndex:2]; [enc setBytes:&outSize length:sizeof(outSize) atIndex:0]; [self dispatch:enc pipe:_dbgOverlayPipe w:outW h:outH]; [enc endEncoding]; id<MTLBlitCommandEncoder> blitD = [cb blitCommandEncoder]; [blitD copyFromTexture:_texDbgOut sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(outW, outH, 1) toTexture:_texRcas destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)]; [blitD endEncoding]; }
          } } // 6385
        // 6227: Staerke aus px.fsr1Sharpness (0..1, kleiner = schaerfer).
        // 6319: 1.0 = RCAS komplett aus (reiner MetalFX-Pfad, keine Schaerfung).
        float rcasPref = 0.2f;
        NSNumber *rcasNum = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.fsr1Sharpness"];
        if (rcasNum) rcasPref = [rcasNum floatValue];
        // 6236: Bereich nach oben geoeffnet (negativ = staerker als RCAS-Maximum)
        if (rcasPref < -0.6f) rcasPref = -0.6f;
        if (rcasPref > 1.0f) rcasPref = 1.0f;
        if (g_shedFrame6487 != 0) rcasPref = 1.0f; // 6487 RCAS unter Druck aus
        if (a61MinA61) rcasPref = 1.0f; // A61: Minimalpfad ohne separate RCAS-Stufe (Store direkt aus Temporary-/Temporal-Output)
        id<MTLTexture> storeTex = preSharpTex;
        if (fused6433) storeTex = _texFinal; // 6433
        if (rcasPref < 0.999f && !fused6433) { // 6433
            float rcasSharp = exp2f(-rcasPref);
            // A47 Reset: einzige Schaerfungsstufe = RCAS-A46 (adaptiv ueber GateMap, HDR-sicher). Nur wenn der GateMap-Pass in DIESEM Frame
            // erfolgreich kodiert wurde (g_gateMapFreshA46), _texFinal gueltig ist (RGBA16F, outW x outH) und der Encoder angelegt+kodiert wurde;
            // sonst sicherer Fallback = bisheriger px_rcas-Dispatch (kein A46-Erfolg ohne frischen GateMap/Encoder).
            BOOL rcasA46 = (_rcasA46Pipe != nil && _texGateMap6520 != nil && g_gateMapFreshA46 != 0 && preSharpTex == _texRcas && _texRcas &&
                            tenBit && _useLinYuv && _p010LinPipe && _intermediateFormat == MTLPixelFormatRGBA16Float &&
                            _texRcas.pixelFormat == MTLPixelFormatRGBA16Float &&
                            _texFinal && _texFinal.width == (NSUInteger)outW && _texFinal.height == (NSUInteger)outH && _texFinal.pixelFormat == MTLPixelFormatRGBA16Float);
            BOOL rcasA46Encoded = NO;
            if (rcasA46) {
                NSUserDefaults *udR46 = [NSUserDefaults standardUserDefaults];
                float rcasFlatA46 = [udR46 objectForKey:@"px.texRCASFlat"] ? [udR46 floatForKey:@"px.texRCASFlat"] : 0.80f;
                float rcasEdgeA46 = [udR46 objectForKey:@"px.texRCASEdge"] ? [udR46 floatForKey:@"px.texRCASEdge"] : 0.10f;
                int adaptRcasA46 = [udR46 objectForKey:@"px.texAdaptiveRCAS"] ? ([udR46 integerForKey:@"px.texAdaptiveRCAS"] != 0 ? 1 : 0) : 1;
                float gLowA46 = g_gateLowUse6520, gHighA46 = g_gateHighUse6520, chMixA46 = g_gateChromaMix6520;
                id<MTLComputeCommandEncoder> encA46 = [cb computeCommandEncoder];
                if (encA46) {
                    [encA46 setTexture:preSharpTex atIndex:0];
                    [encA46 setTexture:_texFinal atIndex:1];
                    [encA46 setTexture:_texGateMap6520 atIndex:2];
                    [encA46 setBytes:&rcasSharp length:sizeof(rcasSharp) atIndex:0];
                    [encA46 setBytes:&outSize length:sizeof(outSize) atIndex:1];
                    [encA46 setBytes:&adaptRcasA46 length:sizeof(adaptRcasA46) atIndex:2];
                    [encA46 setBytes:&rcasFlatA46 length:sizeof(rcasFlatA46) atIndex:3];
                    [encA46 setBytes:&rcasEdgeA46 length:sizeof(rcasEdgeA46) atIndex:4];
                    [encA46 setBytes:&gLowA46 length:sizeof(gLowA46) atIndex:5];
                    [encA46 setBytes:&gHighA46 length:sizeof(gHighA46) atIndex:6];
                    [encA46 setBytes:&chMixA46 length:sizeof(chMixA46) atIndex:7];
                    [self dispatch:encA46 pipe:_rcasA46Pipe w:outW h:outH];
                    [encA46 endEncoding];
                    rcasA46Encoded = YES;
                }
            }
            g_rcasA47Mode = rcasA46Encoded ? 1 : 0;
            if (!rcasA46Encoded) {
                // A47: Auch der px_rcas-Fallback prueft Pipe, Quell-/Zieltexturen (Existenz, RGBA16F, outW x outH) und Encoder.
                // Fehlt etwas, wird NICHTS auf nil-Encoder gesendet und storeTex bleibt preSharpTex (bereits gueltig rekonstruiertes Temporal-Bild ohne Schaerfung).
                BOOL fbOK47 = (_rcasPipe != nil && preSharpTex != nil && _texFinal &&
                               _texFinal.width == (NSUInteger)outW && _texFinal.height == (NSUInteger)outH && _texFinal.pixelFormat == MTLPixelFormatRGBA16Float &&
                               tenBit && _intermediateFormat == MTLPixelFormatRGBA16Float);
                id<MTLComputeCommandEncoder> encR47 = fbOK47 ? [cb computeCommandEncoder] : nil;
                if (encR47) {
                    [encR47 setTexture:preSharpTex atIndex:0];
                    [encR47 setTexture:_texFinal atIndex:1];
                    [encR47 setBytes:&rcasSharp length:sizeof(rcasSharp) atIndex:0];
                    [encR47 setBytes:&outSize length:sizeof(outSize) atIndex:1];
                    [self dispatch:encR47 pipe:_rcasPipe w:outW h:outH];
                    [encR47 endEncoding];
                    rcasA46Encoded = YES; // Fallback erfolgreich kodiert -> _texFinal ist gueltig
                }
            }
            if (rcasA46Encoded) storeTex = _texFinal;
        }

        // 6329: Global-Motion-Schätzung (Opt-in px.flowAA, ersetzt den Vision-Flow aus
        // 6328 - dessen Initialisierer im SDK nicht verfuegbar sind). Blocksuche auf
        // skalierten BGRA-Puffern (Skala px.flowScale, Default 0.5): Vorlage aus der
        // Bildmitte des Vorframes wird im aktuellen Frame gesucht (grob->fein).
        // Ergebnis = globaler Shift in Ausgabepixeln fuer den Warp-Kernel.
        BOOL gmOk = NO;
        int gmShiftX = 0, gmShiftY = 0;
        BOOL tileOk = NO; // 6335
        float tileShifts[40][2]; // 6335: 8x5 in Ausgabepixeln
        float gmErrAvg = 999.0f; // 6341
        {
            NSUserDefaults *udF2 = [NSUserDefaults standardUserDefaults];
            BOOL flowOnPre = [udF2 objectForKey:@"px.flowAA"] ? [udF2 boolForKey:@"px.flowAA"] : NO;
            BOOL tileFlowOn = [udF2 objectForKey:@"px.tileFlow"] ? [udF2 boolForKey:@"px.tileFlow"] : NO; // 6335
            if (flowOnPre && _gmPipe && _prevSrcPB && src) {
                float fscale = [udF2 objectForKey:@"px.flowScale"] ? [udF2 floatForKey:@"px.flowScale"] : 0.35f; // 6330
                if (fscale < 0.1f) fscale = 0.1f;
                if (fscale > 1.0f) fscale = 1.0f;
                CFAbsoluteTime ft0 = CFAbsoluteTimeGetCurrent();
                CIImage *ciA = [CIImage imageWithCVPixelBuffer:_prevSrcPB];
                CIImage *ciB = [CIImage imageWithCVPixelBuffer:src];
                CVPixelBufferRef pbA = NULL, pbB = NULL;
                if (ciA && ciB) {
                    int fw2 = (int)lround(CVPixelBufferGetWidth(src) * fscale);
                    int fh2 = (int)lround(CVPixelBufferGetHeight(src) * fscale);
                    if (fw2 >= 64 && fh2 >= 48) {
                        if (!_flowCtx) _flowCtx = [CIContext contextWithMTLDevice:_device options:nil];
                        CGAffineTransform tr = CGAffineTransformMakeScale(fscale, fscale);
                        CIImage *sA = [ciA imageByApplyingTransform:tr];
                        CIImage *sB = [ciB imageByApplyingTransform:tr];
                        if (!_flowPbA || _flowPbW != fw2 || _flowPbH != fh2) { // 6330: Pool statt Create pro Frame
                            if (_flowPbA) { CFRelease(_flowPbA); _flowPbA = NULL; }
                            if (_flowPbB) { CFRelease(_flowPbB); _flowPbB = NULL; }
                            if (CVPixelBufferCreate(kCFAllocatorDefault, fw2, fh2, kCVPixelFormatType_32BGRA, NULL, &_flowPbA) == kCVReturnSuccess &&
                                CVPixelBufferCreate(kCFAllocatorDefault, fw2, fh2, kCVPixelFormatType_32BGRA, NULL, &_flowPbB) == kCVReturnSuccess) {
                                _flowPbW = fw2; _flowPbH = fh2;
                            } else {
                                if (_flowPbA) { CFRelease(_flowPbA); _flowPbA = NULL; }
                                if (_flowPbB) { CFRelease(_flowPbB); _flowPbB = NULL; }
                            }
                        }
                        pbA = _flowPbA; pbB = _flowPbB;
                        if (pbA && pbB) {
                            [_flowCtx render:sA toCVPixelBuffer:pbA];
                            [_flowCtx render:sB toCVPixelBuffer:pbB];
                            CVPixelBufferLockBaseAddress(pbA, kCVPixelBufferLock_ReadOnly);
                            CVPixelBufferLockBaseAddress(pbB, kCVPixelBufferLock_ReadOnly);
                            const uint8_t *pa = (const uint8_t *)CVPixelBufferGetBaseAddress(pbA);
                            const uint8_t *pb = (const uint8_t *)CVPixelBufferGetBaseAddress(pbB);
                            size_t stA = CVPixelBufferGetBytesPerRow(pbA), stB = CVPixelBufferGetBytesPerRow(pbB);
                            int tw = fw2 / 2 < 240 ? fw2 / 2 : 240;
                            int th = fh2 / 2 < 135 ? fh2 / 2 : 135;
                            int tx0 = (fw2 - tw) / 2, ty0 = (fh2 - th) / 2;
                            int bestDx = 0, bestDy = 0; long bestErr = ((long)1 << 60);
                            for (int pass = 0; pass < 2; pass++) {
                                int range = pass == 0 ? 24 : 3; // 6330
                                int step = pass == 0 ? 4 : 1;
                                int cdx = bestDx, cdy = bestDy;
                                for (int dy = -range; dy <= range; dy += step) {
                                    for (int dx = -range; dx <= range; dx += step) {
                                        int cx = cdx + dx, cy = cdy + dy;
                                        if (tx0 + cx < 0 || ty0 + cy < 0 || tx0 + cx + tw > fw2 || ty0 + cy + th > fh2) continue;
                                        long err = 0;
                                        for (int y = 0; y < th; y += 4) { // 6330
                                            const uint8_t *ra = pa + (size_t)(ty0 + y) * stA + (size_t)tx0 * 4;
                                            const uint8_t *rb = pb + (size_t)(ty0 + cy + y) * stB + (size_t)(tx0 + cx) * 4;
                                            for (int x = 0; x < tw; x += 4) { // 6330
                                                int la = (ra[x * 4 + 2] * 77 + ra[x * 4 + 1] * 150 + ra[x * 4] * 29) >> 8;
                                                int lb = (rb[x * 4 + 2] * 77 + rb[x * 4 + 1] * 150 + rb[x * 4] * 29) >> 8;
                                                err += llabs((long)la - (long)lb);
                                                if (err >= bestErr) break;
                                            }
                                            if (err >= bestErr) break;
                                        }
                                        if (err < bestErr) { bestErr = err; bestDx = cx; bestDy = cy; }
                                    }
                                }
                            }
                            { // 6335: Kachel-Suche, Seed = globaler Shift (bestDx/bestDy, Puffer noch gelockt)
                                long nsampG = (long)((tw + 3) / 4) * ((th + 3) / 4);
                                if (tileFlowOn && nsampG > 0 && bestErr / nsampG < 24) {
                                    float scX = CVPixelBufferGetWidth(src) / (float)fw2;
                                    float scY = CVPixelBufferGetHeight(src) / (float)fh2;
                                    const int GX = 8, GY = 5;
                                    int okCount = 0;
                                    for (int gy = 0; gy < GY; gy++) {
                                        for (int gx = 0; gx < GX; gx++) {
                                            int tx0 = gx * fw2 / GX, ty0 = gy * fh2 / GY;
                                            int pw = (gx == GX - 1) ? fw2 - tx0 : fw2 / GX;
                                            int ph = (gy == GY - 1) ? fh2 - ty0 : fh2 / GY;
                                            int bdx = bestDx, bdy = bestDy; long berr = ((long)1 << 60);
                                            for (int pass = 0; pass < 2; pass++) {
                                                int range = pass == 0 ? 12 : 3;
                                                int step = pass == 0 ? 4 : 1;
                                                int cdx = bdx, cdy = bdy;
                                                for (int dy = -range; dy <= range; dy += step) {
                                                    for (int dx = -range; dx <= range; dx += step) {
                                                        int cx = cdx + dx, cy = cdy + dy;
                                                        if (tx0 + cx < 0 || ty0 + cy < 0 || tx0 + cx + pw > fw2 || ty0 + cy + ph > fh2) continue;
                                                        long err = 0;
                                                        for (int y = 0; y < ph; y += 4) {
                                                            const uint8_t *ra = pa + (size_t)(ty0 + y) * stA + (size_t)tx0 * 4;
                                                            const uint8_t *rb = pb + (size_t)(ty0 + cy + y) * stB + (size_t)(tx0 + cx) * 4;
                                                            for (int x = 0; x < pw; x += 4) {
                                                                int la = (ra[x * 4 + 2] * 77 + ra[x * 4 + 1] * 150 + ra[x * 4] * 29) >> 8;
                                                                int lb = (rb[x * 4 + 2] * 77 + rb[x * 4 + 1] * 150 + rb[x * 4] * 29) >> 8;
                                                                err += llabs((long)la - (long)lb);
                                                                if (err >= berr) break;
                                                            }
                                                            if (err >= berr) break;
                                                        }
                                                        if (err < berr) { berr = err; bdx = cx; bdy = cy; }
                                                    }
                                                }
                                            }
                                            long nsT = (long)((pw + 3) / 4) * ((ph + 3) / 4);
                                            if (nsT > 0 && berr / nsT < 28) {
                                                tileShifts[gy * GX + gx][0] = bdx * scX;
                                                tileShifts[gy * GX + gx][1] = bdy * scY;
                                                okCount++;
                                            } else {
                                                tileShifts[gy * GX + gx][0] = bestDx * scX;
                                                tileShifts[gy * GX + gx][1] = bestDy * scY;
                                            }
                                        }
                                    }
                                    tileOk = okCount >= 30; // 6335: sonst globaler Pfad
                                }
                            }
                            CVPixelBufferUnlockBaseAddress(pbA, kCVPixelBufferLock_ReadOnly);
                            CVPixelBufferUnlockBaseAddress(pbB, kCVPixelBufferLock_ReadOnly);
                            long nsamp = (long)((tw + 3) / 4) * ((th + 3) / 4); // 6330
                            if (nsamp > 0) gmErrAvg = bestErr / (float)nsamp; _prevGmErr = gmErrAvg; // 6358 // 6341
                            if (nsamp > 0 && bestErr / nsamp < 24) {
                                gmOk = YES;
                                gmShiftX = (int)lround(bestDx * (CVPixelBufferGetWidth(src) / (float)fw2));
                                gmShiftY = (int)lround(bestDy * (CVPixelBufferGetHeight(src) / (float)fh2)); _prevGmX = gmShiftX * ((float)sw / (float)outW); _prevGmY = gmShiftY * ((float)sh / (float)outH); // 6358
                            }
                        }
                    }
                }
                // 6330: Pool-Puffer bleiben erhalten (kein Release pro Frame)
                double fms = (CFAbsoluteTimeGetCurrent() - ft0) * 1000.0;
                _flowMsEma = _flowMsEma * 0.9 + fms * 0.1;
                [udF2 setDouble:_flowMsEma forKey:@"px.flowMsAvg"];
            }
        }

        // 6324: Temporal Anti-Shimmer (Opt-in, Standard aus). Bewegungsadaptiver
        // History-Blend auf dem Skalierungs-Ergebnis: statische/ruhige Pixel
        // akkumulieren die Vorgeschichte (Krabbeln/Rauschen leiser), bewegte Pixel
        // (grosse Differenz zur History) nehmen das aktuelle Bild 1:1. Kein MV noetig;
        // Szenenschnitte fallen durch die Differenz-Ablehnung automatisch auf alpha=1.
        {
            NSUserDefaults *udT = [NSUserDefaults standardUserDefaults];
            BOOL tmpOn = gmOk || ([udT objectForKey:@"px.temporalAA"] ? [udT boolForKey:@"px.temporalAA"] : NO); // 6329
            if (tmpOn && (_tmpPipe || _flowPipe) && storeTex) {
                float tmpStr = [udT objectForKey:@"px.temporalAAStrength"] ? [udT floatForKey:@"px.temporalAAStrength"] : 0.5f;
                if (tmpStr < 0.0f) tmpStr = 0.0f;
                if (tmpStr > 1.0f) tmpStr = 1.0f;
                int tw = (int)storeTex.width, th = (int)storeTex.height;
                MTLPixelFormat tfmt = storeTex.pixelFormat;
                if (!_texTmpHist[0] || _tmpHistW != tw || _tmpHistH != th || _tmpHistFmt != tfmt) {
                    _texTmpHist[0] = nil; _texTmpHist[1] = nil;
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:tfmt width:tw height:th mipmapped:NO];
                    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    td.storageMode = MTLStorageModePrivate;
                    _texTmpHist[0] = [_device newTextureWithDescriptor:td];
                    _texTmpHist[1] = [_device newTextureWithDescriptor:td];
                    _tmpHistW = tw; _tmpHistH = th; _tmpHistFmt = tfmt; _tmpHistIdx = 0; _tmpReady = NO;
                }
                if (_texTmpHist[0] && _texTmpHist[1] && tmpStr > 0.001f) {
                    id<MTLTexture> histPrev = _texTmpHist[_tmpHistIdx];
                    id<MTLTexture> histCur = _texTmpHist[_tmpHistIdx ^ 1];
                    uint32_t tsz[2] = { (uint32_t)tw, (uint32_t)th };
                    float effStr = _tmpReady ? tmpStr : 0.0f;
                    { // 6341: Fast-Motion-Fallback
                        int mm = abs(gmShiftX) + abs(gmShiftY);
                        float motF = 1.0f;
                        if (mm > 24) motF = fmaxf(0.0f, fminf(1.0f, 1.0f - (mm - 24) / 70.0f));
                        if (gmErrAvg > 15.0f) motF = 0.0f;
                        effStr *= motF;
                    }
                    enc = [cb computeCommandEncoder];
                    [enc setTexture:storeTex atIndex:0];
                    [enc setTexture:histPrev atIndex:1];
                    if (tileOk && _tilePipe) { // 6335: Kachel-Warp
                        [enc setTexture:histCur atIndex:2];
                        [enc setBytes:&effStr length:sizeof(effStr) atIndex:0];
                        [enc setBytes:&tsz length:sizeof(tsz) atIndex:1];
                        [enc setBytes:&tileShifts length:sizeof(tileShifts) atIndex:2];
                        [self dispatch:enc pipe:_tilePipe w:tw h:th];
                    } else if (gmOk && _gmPipe) { // 6329: Global-Motion-warpte History
                        int32_t gsh[2] = { gmShiftX, gmShiftY };
                        [enc setTexture:histCur atIndex:2];
                        [enc setBytes:&effStr length:sizeof(effStr) atIndex:0];
                        [enc setBytes:&tsz length:sizeof(tsz) atIndex:1];
                        [enc setBytes:&gsh length:sizeof(gsh) atIndex:2];
                        [self dispatch:enc pipe:_gmPipe w:tw h:th];
                    } else {
                        [enc setTexture:histCur atIndex:2];
                        [enc setBytes:&effStr length:sizeof(effStr) atIndex:0];
                        [enc setBytes:&tsz length:sizeof(tsz) atIndex:1];
                        [self dispatch:enc pipe:_tmpPipe w:tw h:th];
                    }
                    [enc endEncoding];
                    _tmpHistIdx ^= 1;
                    _tmpReady = YES;
                    storeTex = histCur;
                }
            }
        }

        // 6328: Vorframe fuer den naechsten Flow-Lauf merken
        if (_prevSrcPB) { CFRelease(_prevSrcPB); _prevSrcPB = NULL; }
        if (tileOk || gmOk) memcpy(_prevTileShifts, tileShifts, sizeof(_prevTileShifts)); else memset(_prevTileShifts, 0, sizeof(_prevTileShifts)); // 6357
        if (src) _prevSrcPB = (CVPixelBufferRef)CFRetain(src);

        // 6230: wenn die Zielgroesse kleiner ist, selbst mit Lanczos verkleinern
        if (storeW != outW || storeH != outH) {
            if (!_texMagView || _magViewW != storeW || _magViewH != storeH) {
                _texMagView = nil;
                MTLTextureDescriptor *td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                 width:storeW height:storeH mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                _texMagView = [_device newTextureWithDescriptor:td];
                _magViewW = storeW;
                _magViewH = storeH;
            }
            if (_texMagView) {
                MPSImageLanczosScale *ls = [[MPSImageLanczosScale alloc] initWithDevice:_device];
                [ls encodeToCommandBuffer:cb sourceTexture:storeTex destinationTexture:_texMagView];
                storeTex = _texMagView;
            }
        }

        // 6251: zweite, schwache RCAS-Stufe GENAU auf der Anzeige-Zielgroesse.
        // Die erste RCAS laeuft bei 3840x2160; der Downscale danach nimmt einen
        // Teil der Schaerfung wieder weg. Diese Stufe stellt sie auf 2732x1537
        // wieder her, mit demselben Halo-Clamp. Nur wenn wirklich verkleinert
        // wurde (sonst waere es eine ungewollte Doppel-Schaerfung).
        float postPref = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.magicPostSharp"]
                       ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.magicPostSharp"] : 0.0f;
        if (postPref < -0.6f) postPref = -0.6f;
        if (postPref > 1.0f) postPref = 1.0f;
        if (fabsf(postPref) > 0.005f && (storeW != outW || storeH != outH)) {
            if (!_texPost || _postW != storeW || _postH != storeH) {
                _texPost = nil;
                MTLTextureDescriptor *td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                 width:storeW height:storeH mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                td.storageMode = MTLStorageModePrivate;
                _texPost = [_device newTextureWithDescriptor:td];
                _postW = storeW;
                _postH = storeH;
            }
            if (_texPost) {
                uint32_t postSize[2] = { (uint32_t)storeW, (uint32_t)storeH };
                float postSharp = exp2f(-postPref);
                enc = [cb computeCommandEncoder];
                [enc setTexture:storeTex atIndex:0];
                [enc setTexture:_texPost atIndex:1];
                [enc setBytes:&postSharp length:sizeof(postSharp) atIndex:0];
                [enc setBytes:&postSize length:sizeof(postSize) atIndex:1];
                [self dispatch:enc pipe:_rcasPipe w:storeW h:storeH];
                [enc endEncoding];
                storeTex = _texPost;
            }
        }

        // A45 Diagnose: Zwischenstufen-Dumps fuer EdgeAA/Refine-Varianten. Nur auf expliziten Einmal-Trigger (g_pWantShot/shotflag,
        // setzt px.freeze=1 und RGBA16F voraus); kein Dauerlauf, keine Allokation im Normalframe.
        // a45_pre = storeTex unmittelbar VOR EdgeAA/Refine; a45_post = tatsaechliches storeTex NACH EdgeAA/Refine (je Variante).
        __block id<MTLBuffer> a45PreBuf = nil; __block id<MTLBuffer> a45PostBuf = nil;
        size_t a45DumpPitch = 0; int a45StageMode = g_a45ModeLastA45;
        if (g_pWantShot && fz && _intermediateFormat == MTLPixelFormatRGBA16Float && storeTex && storeW > 0 && storeH > 0) {
            a45DumpPitch = ((size_t)storeW * 8 + 255) & ~(size_t)255; // A45: 256-B-Alignment fuer Texture->Buffer-Blit; JSON fuehrt den echten Pitch
            a45PreBuf = [_device newBufferWithLength:a45DumpPitch * (size_t)storeH options:MTLResourceStorageModeShared];
            if (a45PreBuf) {
                id<MTLBlitCommandEncoder> blitA45pre = [cb blitCommandEncoder];
                if (blitA45pre) {
                    [blitA45pre copyFromTexture:storeTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake((NSUInteger)storeW, (NSUInteger)storeH, 1) toBuffer:a45PreBuf destinationOffset:0 destinationBytesPerRow:a45DumpPitch destinationBytesPerImage:a45DumpPitch * (size_t)storeH];
                    [blitA45pre endEncoding];
                } else { a45PreBuf = nil; } // A45: fehlender Blit-Encoder -> kein Dump
            }
        }

        // 6264: kantenbasiertes Anti-Aliasing (SMAA-artig, konservativ).
        // Nur mittlere Kanten werden entlang der Kante geglaettet; Flächen und
        // starke Konturen bleiben unangetastet. Danach laeuft die Entkoernung.
        BOOL smaaOn = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.smaa"]
                    ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.smaa"] : NO;
        smaaOn = smaaOn && _smaaReady;
        BOOL aaOn = NO; // A47 Reset: EdgeAA+Refine aus der Produktionskette entfernt (Temporal uebernimmt AA; keine zweite Schaerfungsstufe)
        if (smaaOn) aaOn = NO; // nicht doppelt glaetten
        if (a45EdgeByp) aaOn = NO; // A45 v1: EdgeAA-Mischung aus, Refine bleibt eigenstaendig auf storeTex (px_refine)
        float aaStr = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.aaStrength"]
                    ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.aaStrength"] : 0.55f;
        if (aaStr < 0.0f) aaStr = 0.0f;
        if (aaStr > 1.0f) aaStr = 1.0f;
        // 6279: auch im 10-Bit-HDR-Pfad anwenden. Der Pass schreibt float4 in
        // dieselbe Zielformat-Familie; sauber fuer RGBA8 und BGR10A2.
        BOOL aaFmtOK = (_intermediateFormat == MTLPixelFormatRGBA8Unorm ||
                        _intermediateFormat == MTLPixelFormatBGR10A2Unorm ||
                         _intermediateFormat == MTLPixelFormatRGBA16Float);
        // 6527: EdgeAA+Refine nur fusionieren, wenn beide aktiv und keine Zwischenpasses (SMAA/adaptiveSharp) laufen.
        float rfAmtFuse6527 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.refine"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.refine"] : 0.0f;
        if (rfAmtFuse6527 < 0.0f) rfAmtFuse6527 = 0.0f; if (rfAmtFuse6527 > 1.0f) rfAmtFuse6527 = 1.0f;
        if (a45RefByp) rfAmtFuse6527 = 0.0f; // A45 v2: Refine aus, EdgeAA bleibt (eigener px_edgeaa-Pass)
        float adFuse6527 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.adaptiveSharp"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.adaptiveSharp"] : 0.0f;
        if (adFuse6527 < 0.0f) adFuse6527 = 0.0f; if (adFuse6527 > 1.0f) adFuse6527 = 1.0f;
        BOOL edgeAASepA17 = ([[NSUserDefaults standardUserDefaults] integerForKey:@"px.edgeAASeparate"] != 0); // A17 Diagnose: 0=Fusion (Default), 1=separater Pfad
        BOOL fusedEdgeRefine6527 = (aaOn && _aaPipe && aaFmtOK && rfAmtFuse6527 > 0.005f && _refinePipe && _edgeAARefinePipe6527 && !smaaOn && adFuse6527 <= 0.005f && !edgeAASepA17);
        if (aaOn && _aaPipe && aaFmtOK && !fusedEdgeRefine6527) {
            if (!_texAA || _aaW != storeW || _aaH != storeH) {
                _texAA = nil;
                MTLTextureDescriptor *td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                 width:storeW height:storeH mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                td.storageMode = MTLStorageModePrivate;
                _texAA = [_device newTextureWithDescriptor:td];
                _aaW = storeW;
                _aaH = storeH;
            }
            if (_texAA) {
                uint32_t aaSize[2] = { (uint32_t)storeW, (uint32_t)storeH };
                enc = PXNewCE6534(cb, pcSB2_6534, 10, 11, PCP6534_EDGEAA_SEP, &pcMask6534); // A17: separater EdgeAA-Pass, Timing symmetrisch (Slots 10/11 exklusiv zur Fusion)
                [enc setTexture:storeTex atIndex:0];
                [enc setTexture:_texAA atIndex:1];
                [enc setBytes:&aaSize length:sizeof(aaSize) atIndex:0];
                [enc setBytes:&aaStr length:sizeof(aaStr) atIndex:1];
                [self dispatch:enc pipe:_aaPipe w:storeW h:storeH];
                [enc endEncoding];
                storeTex = _texAA;
                a17SepAAran = YES;
            }
        }

        // 6283: SMAA 1x (Edges -> Weights -> Neighborhood Blend).
        // 6311: entfaellt, wenn bereits auf Quellaufloesung geglaettet wurde.
        BOOL smaaPostOn = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.smaaPost"]
                        ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.smaaPost"] : YES;
        if (smaaOn && (!smaaPreDone || smaaPostOn)) {
            if (!_texSmaaEdges || _smaaW != storeW || _smaaH != storeH) {
                _texSmaaEdges = nil;
                _texSmaaWeights = nil;
                _texSmaaOut = nil;
                MTLTextureDescriptor *ed = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRG8Unorm
                                                 width:storeW height:storeH mipmapped:NO];
                ed.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                ed.storageMode = MTLStorageModePrivate;
                _texSmaaEdges = [_device newTextureWithDescriptor:ed];
                MTLTextureDescriptor *wd = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                 width:storeW height:storeH mipmapped:NO];
                wd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                wd.storageMode = MTLStorageModePrivate;
                _texSmaaWeights = [_device newTextureWithDescriptor:wd];
                MTLTextureDescriptor *od = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                 width:storeW height:storeH mipmapped:NO];
                od.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                od.storageMode = MTLStorageModePrivate;
                _texSmaaOut = [_device newTextureWithDescriptor:od];
                _smaaW = storeW; _smaaH = storeH;
            }
            if (_texSmaaEdges && _texSmaaWeights && _texSmaaOut) {
                uint32_t sz[2] = { (uint32_t)storeW, (uint32_t)storeH };
                int q = (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.smaaQuality"];
                if (q < 0) q = 0;
                if (q > 3) q = 3;
                float threshold = (q == 0) ? 0.10f : ((q == 1) ? 0.075f : 0.05f);
                int maxSteps = (q == 0) ? 4 : ((q == 1) ? 8 : ((q == 2) ? 16 : 32));
                enc = [cb computeCommandEncoder];
                [enc setTexture:storeTex atIndex:0];
                [enc setTexture:_texSmaaEdges atIndex:1];
                [enc setBytes:&sz length:sizeof(sz) atIndex:0];
                [enc setBytes:&threshold length:sizeof(threshold) atIndex:1];
                [self dispatch:enc pipe:_smaaEdgePipe w:storeW h:storeH];
                [enc endEncoding];

                float m[4] __attribute__((aligned(16))) = { 1.0f / (float)storeW, 1.0f / (float)storeH,
                               (float)storeW, (float)storeH };
                enc = [cb computeCommandEncoder];
                [enc setTexture:_texSmaaEdges atIndex:0];
                [enc setTexture:_texSmaaArea atIndex:1];
                [enc setTexture:_texSmaaSearch atIndex:2];
                [enc setTexture:_texSmaaWeights atIndex:3];
                [enc setBytes:&m length:sizeof(m) atIndex:0];
                [enc setBytes:&maxSteps length:sizeof(maxSteps) atIndex:1];
                [self dispatch:enc pipe:_smaaWeightPipe w:storeW h:storeH];
                [enc endEncoding];

                enc = [cb computeCommandEncoder];
                [enc setTexture:storeTex atIndex:0];
                [enc setTexture:_texSmaaWeights atIndex:1];
                [enc setTexture:_texSmaaOut atIndex:2];
                [enc setBytes:&m length:sizeof(m) atIndex:0];
                [self dispatch:enc pipe:_smaaFinalPipe w:storeW h:storeH];
                [enc endEncoding];
                storeTex = _texSmaaOut;
            }
        }

        // 6290: kantenadaptives Sharpening auf der finalen Groesse.
        float adAmt = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.adaptiveSharp"]
                    ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.adaptiveSharp"] : 0.0f;
        if (adAmt < 0.0f) adAmt = 0.0f;
        if (adAmt > 1.0f) adAmt = 1.0f;
        if (adAmt > 0.005f && _adaptPipe) {
            if (!_texAdapt || _adaptW != storeW || _adaptH != storeH) {
                _texAdapt = nil;
                MTLTextureDescriptor *td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                 width:storeW height:storeH mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                td.storageMode = MTLStorageModePrivate;
                _texAdapt = [_device newTextureWithDescriptor:td];
                _adaptW = storeW; _adaptH = storeH;
            }
            if (_texAdapt) {
                uint32_t asz[2] = { (uint32_t)storeW, (uint32_t)storeH };
                enc = [cb computeCommandEncoder];
                [enc setTexture:storeTex atIndex:0];
                [enc setTexture:_texAdapt atIndex:1];
                [enc setBytes:&asz length:sizeof(asz) atIndex:0];
                [enc setBytes:&adAmt length:sizeof(adAmt) atIndex:1];
                [self dispatch:enc pipe:_adaptPipe w:storeW h:storeH];
                [enc endEncoding];
                storeTex = _texAdapt;
            }
        }

        // 6307: Luma-Refine auf Ausgabegroesse (hallo-begrenzt).
        float rfAmt = 0.0f; // A47 Reset: Refine aus Produktionskette entfernt (keine zweite Schaerfungsstufe); zuvor: px.refine ? floatForKey : 0.0f
        if (rfAmt < 0.0f) rfAmt = 0.0f;
        if (rfAmt > 1.0f) rfAmt = 1.0f;
        if (a45RefByp) rfAmt = 0.0f; // A45 v2: Refine aus (auch separater Pfad)
        if (fusedEdgeRefine6527) { // 6527: px_edgeaa_refine ein Pass storeTex -> _texRefine (Half-Rundung intern)
            if (!_texRefine || _refineW != storeW || _refineH != storeH) {
                _texRefine = nil;
                MTLTextureDescriptor *td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                 width:storeW height:storeH mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                td.storageMode = MTLStorageModePrivate;
                _texRefine = [_device newTextureWithDescriptor:td];
                _refineW = storeW; _refineH = storeH;
            }
            if (_texRefine) {
                uint32_t rsz[2] = { (uint32_t)storeW, (uint32_t)storeH };
                float aaStrF6527 = aaStr;
                float rfAmtF6527 = rfAmtFuse6527;
                enc = PXNewCE6534(cb, pcSB2_6534, 10, 11, PCP6534_EDGEAA, &pcMask6534);
                [enc setTexture:storeTex atIndex:0];
                [enc setTexture:_texRefine atIndex:1];
                [enc setBytes:&rsz length:sizeof(rsz) atIndex:0];
                [enc setBytes:&aaStrF6527 length:sizeof(aaStrF6527) atIndex:1];
                [enc setBytes:&rfAmtF6527 length:sizeof(rfAmtF6527) atIndex:2];
                [self dispatch:enc pipe:_edgeAARefinePipe6527 w:storeW h:storeH];
                [enc endEncoding];
                // A17 d2: Same-Frame-Dual-Run (nur Diagnose; Einmal-Trigger px.edgeAADual=1, wird hier auf 0 zurueckgesetzt).
                // Normaler Ausgabepfad bleibt die Fusion storeTex -> _texRefine. Zusaetzlich laufen separater EdgeAA+Refine
                // auf exakt derselben storeTex-Instanz und denselben gesnapshotteten Uniforms (aaStrF6527, rfAmtF6527, rsz)
                // in getrennte Ziele storeTex -> _texAA -> _texDualSepA17; danach Readback beider Ergebnisse in Shared-Buffer.
                // Nur RGBA16F, edgeAASeparate==0, _aaPipe/_refinePipe vorhanden, perfPassTiming==0 (pcOn6534==NO).
                // Bei jeglichem Fehlschlag (Pipe/Textur/Buffer nil) wird der Dual-Teil uebersprungen; die Fusion bleibt unbeeinflusst.
                BOOL dualWantA17 = ([[NSUserDefaults standardUserDefaults] integerForKey:@"px.edgeAADual"] != 0);
                if (dualWantA17 && !pcOn6534 && !edgeAASepA17 && _intermediateFormat == MTLPixelFormatRGBA16Float && _aaPipe && _refinePipe) {
                    [[NSUserDefaults standardUserDefaults] setInteger:0 forKey:@"px.edgeAADual"]; // Einmal-Trigger konsumieren (kein Dauer-Dual-Run)
                    if (!_texAA || _aaW != storeW || _aaH != storeH) {
                        _texAA = nil;
                        MTLTextureDescriptor *tdA17 = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                         width:storeW height:storeH mipmapped:NO];
                        tdA17.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                        tdA17.storageMode = MTLStorageModePrivate;
                        _texAA = [_device newTextureWithDescriptor:tdA17];
                        _aaW = storeW; _aaH = storeH;
                    }
                    if (!_texDualSepA17 || _dualAW17 != storeW || _dualAH17 != storeH) {
                        _texDualSepA17 = nil;
                        MTLTextureDescriptor *tdD17 = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                         width:storeW height:storeH mipmapped:NO];
                        tdD17.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                        tdD17.storageMode = MTLStorageModePrivate;
                        _texDualSepA17 = [_device newTextureWithDescriptor:tdD17];
                        _dualAW17 = storeW; _dualAH17 = storeH;
                    }
                    size_t dualPitch17 = (size_t)storeW * 8; // RGBA16F = 8 B/Px, unveraendert roh
                    NSUInteger dualLen17 = dualPitch17 * (size_t)storeH;
                    id<MTLBuffer> dFused17 = nil;
                    id<MTLBuffer> dSep17 = nil;
                    if (_texAA && _texDualSepA17) {
                        dFused17 = [_device newBufferWithLength:dualLen17 options:MTLResourceStorageModeShared];
                        dSep17 = [_device newBufferWithLength:dualLen17 options:MTLResourceStorageModeShared];
                    }
                    if (dFused17 && dSep17) {
                        id<MTLComputeCommandEncoder> encD17a = [cb computeCommandEncoder];
                        [encD17a setTexture:storeTex atIndex:0];
                        [encD17a setTexture:_texAA atIndex:1];
                        [encD17a setBytes:&rsz length:sizeof(rsz) atIndex:0];
                        [encD17a setBytes:&aaStrF6527 length:sizeof(aaStrF6527) atIndex:1];
                        [self dispatch:encD17a pipe:_aaPipe w:storeW h:storeH];
                        [encD17a endEncoding];
                        id<MTLComputeCommandEncoder> encD17b = [cb computeCommandEncoder];
                        [encD17b setTexture:_texAA atIndex:0];
                        [encD17b setTexture:_texDualSepA17 atIndex:1];
                        [encD17b setBytes:&rsz length:sizeof(rsz) atIndex:0];
                        [encD17b setBytes:&rfAmtF6527 length:sizeof(rfAmtF6527) atIndex:1]; // identischer Refine-Wert wie Fusion (nicht rfAmt neu lesen)
                        [self dispatch:encD17b pipe:_refinePipe w:storeW h:storeH];
                        [encD17b endEncoding];
                        id<MTLBlitCommandEncoder> blitD17a = [cb blitCommandEncoder];
                        [blitD17a copyFromTexture:_texRefine sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                                        sourceSize:MTLSizeMake((NSUInteger)storeW, (NSUInteger)storeH, 1)
                                          toBuffer:dFused17 destinationOffset:0
                           destinationBytesPerRow:dualPitch17
                         destinationBytesPerImage:dualPitch17 * (size_t)storeH];
                        [blitD17a endEncoding];
                        id<MTLBlitCommandEncoder> blitD17b = [cb blitCommandEncoder];
                        [blitD17b copyFromTexture:_texDualSepA17 sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                                        sourceSize:MTLSizeMake((NSUInteger)storeW, (NSUInteger)storeH, 1)
                                          toBuffer:dSep17 destinationOffset:0
                           destinationBytesPerRow:dualPitch17
                         destinationBytesPerImage:dualPitch17 * (size_t)storeH];
                        [blitD17b endEncoding];
                        dualFusedBufA17 = dFused17;
                        dualSepBufA17 = dSep17;
                        dualAAStrA17 = aaStrF6527;
                        dualRefAmtA17 = rfAmtF6527;
                    }
                }
                storeTex = _texRefine;
                a17DumpFusion = YES;
            }
        } else if (rfAmt > 0.005f && _refinePipe) {
            if (!_texRefine || _refineW != storeW || _refineH != storeH) {
                _texRefine = nil;
                MTLTextureDescriptor *td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                 width:storeW height:storeH mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                td.storageMode = MTLStorageModePrivate;
                _texRefine = [_device newTextureWithDescriptor:td];
                _refineW = storeW; _refineH = storeH;
            }
            if (_texRefine) {
                uint32_t rsz[2] = { (uint32_t)storeW, (uint32_t)storeH };
                enc = PXNewCE6534(cb, pcSB2_6534, 22, 23, PCP6534_REFINE_SEP, &pcMask6534); // A17: separater Refine-Pass, Timing symmetrisch (Slots 22/23)
                [enc setTexture:storeTex atIndex:0];
                [enc setTexture:_texRefine atIndex:1];
                [enc setBytes:&rsz length:sizeof(rsz) atIndex:0];
                [enc setBytes:&rfAmt length:sizeof(rfAmt) atIndex:1];
                [self dispatch:enc pipe:_refinePipe w:storeW h:storeH];
                [enc endEncoding];
                if (a17SepAAran && storeTex == _texAA) a17DumpSep = YES; // A17: separater Pfad EdgeAA->Refine lief in diesem Frame
                storeTex = _texRefine;
            }
        }

        // A45 Diagnose: Post-Stage-Dump = tatsaechliches storeTex nach EdgeAA/Refine bzw. nach der jeweiligen A45-Variante
        // (v1: _texRefine aus px_refine auf Originalquelle; v2: _texAA aus px_edgeaa ohne Refine; Original/v3/v4: Fusion _texRefine).
        if (a45PreBuf && fz && storeTex && storeW > 0 && storeH > 0) {
            a45PostBuf = [_device newBufferWithLength:a45DumpPitch * (size_t)storeH options:MTLResourceStorageModeShared];
            if (a45PostBuf) {
                id<MTLBlitCommandEncoder> blitA45post = [cb blitCommandEncoder];
                if (blitA45post) {
                    [blitA45post copyFromTexture:storeTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake((NSUInteger)storeW, (NSUInteger)storeH, 1) toBuffer:a45PostBuf destinationOffset:0 destinationBytesPerRow:a45DumpPitch destinationBytesPerImage:a45DumpPitch * (size_t)storeH];
                    [blitA45post endEncoding];
                } else { a45PostBuf = nil; } // A45: fehlender Blit-Encoder -> kein Dump
            }
        }

        // 6241: Entkoernung NACH der Skalierung. Messung vom 12.12.: die Stufe
        // vor der KI (6233) veraendert das fertige Bild nicht messbar (dn 0 vs 2
        // = +1,4 %, also im Rauschen) - das Modell erzeugt die Koernung neu.
        // Hier wirkt sie dort, wo sie sichtbar ist (2732x1537), ohne Texturverlust
        // an Kanten (Flaechenmaske).
        float dnOut = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.magicDenoiseOut"]
                    ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.magicDenoiseOut"] : 0.0f;
        if (dnOut < 0.0f) dnOut = 0.0f;
        if (dnOut > 2.0f) dnOut = 2.0f;
        // A58: HDR-Linearpfad ueberspringt den kompletten DenoiseOut-Pass (2732x1537 RGBA16F + 2 PQ-OETF/Pixel).
        // A51 hatte bei geaenderter Flatness keinen sichtbaren Nutzen gezeigt; SDR und Pre-AI-Denoise bleiben unveraendert.
        if (tenBit && _useLinYuv && _p010LinPipe) dnOut = 0.0f;
        // 6294: dnOut auch im 10-Bit-HDR-Pfad. Der Denoiser arbeitet auf
        // float4 und die Zieltextur uebernimmt das Zwischenformat.
        BOOL dnFmtOK = (_intermediateFormat == MTLPixelFormatRGBA8Unorm ||
                        _intermediateFormat == MTLPixelFormatBGR10A2Unorm ||
                         _intermediateFormat == MTLPixelFormatRGBA16Float);
        if (dnOut > 0.005f && _dnPipe && dnFmtOK) {
            if (!_texDnOut || _dnOutW != storeW || _dnOutH != storeH) {
                MTLTextureDescriptor *td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:_intermediateFormat
                                                 width:storeW height:storeH mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                td.storageMode = MTLStorageModePrivate;
                _texDnOut = [_device newTextureWithDescriptor:td];
                _texDnOut2 = [_device newTextureWithDescriptor:td];
                _dnOutW = storeW;
                _dnOutH = storeH;
            }
            if (_texDnOut) {
                uint32_t dnOutSize[2] = { (uint32_t)storeW, (uint32_t)storeH };
                float o1 = dnOut > 1.0f ? 1.0f : dnOut;
                enc = PXNewCE6534(cb, pcSB2_6534, 12, 13, PCP6534_DENOISEOUT, &pcMask6534);
                [enc setTexture:storeTex atIndex:0];
                [enc setTexture:_texDnOut atIndex:1];
                [enc setBytes:&dnOutSize length:sizeof(dnOutSize) atIndex:0];
                [enc setBytes:&o1 length:sizeof(o1) atIndex:1];
                [enc setBytes:&dnLo length:sizeof(dnLo) atIndex:2];
                [enc setBytes:&dnHi length:sizeof(dnHi) atIndex:3];
                [enc setBytes:&dnHdrA51 length:sizeof(dnHdrA51) atIndex:4];
                [self dispatch:enc pipe:_dnPipe w:storeW h:storeH];
                [enc endEncoding];
                storeTex = _texDnOut;
                if (dnOut > 1.0f && _texDnOut2) {
                    float o2 = dnOut - 1.0f;
                    if (o2 > 1.0f) o2 = 1.0f;
                    enc = [cb computeCommandEncoder];
                    [enc setTexture:_texDnOut atIndex:0];
                    [enc setTexture:_texDnOut2 atIndex:1];
                    [enc setBytes:&dnOutSize length:sizeof(dnOutSize) atIndex:0];
                    [enc setBytes:&o2 length:sizeof(o2) atIndex:1];
                    [enc setBytes:&dnLo length:sizeof(dnLo) atIndex:2];
                    [enc setBytes:&dnHi length:sizeof(dnHi) atIndex:3];
                    [enc setBytes:&dnHdrA51 length:sizeof(dnHdrA51) atIndex:4];
                    [self dispatch:enc pipe:_dnPipe w:storeW h:storeH];
                    [enc endEncoding];
                    storeTex = _texDnOut2;
                }
            }
        }

        // 6337: Detail-Transfer (Opt-in px.detailAmt, Default 0). Hochfrequenz der
        // eigenen Textur mit Rauschschwelle wird addiert (kein Sync, kein Clamp-Verlust).
        {
            NSUserDefaults *udD = [NSUserDefaults standardUserDefaults];
            float detAmt = 0.0f; // A47 Reset: DetailTransfer aus Produktionskette entfernt (nur eine Schaerfungsstufe: RCAS-A46); zuvor: px.detailAmt ? floatForKey : 0.0f
            if (detAmt > 0.001f && _detailPipe && storeTex) {
                float detFloor = [udD objectForKey:@"px.detailFloor"] ? [udD floatForKey:@"px.detailFloor"] : 0.008f;
                if (!_texDetail || _detW != storeW || _detH != storeH || _detFmt != storeTex.pixelFormat) {
                    _texDetail = nil;
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:storeTex.pixelFormat width:storeW height:storeH mipmapped:NO];
                    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    td.storageMode = MTLStorageModePrivate;
                    _texDetail = [_device newTextureWithDescriptor:td];
                    _detW = storeW; _detH = storeH; _detFmt = storeTex.pixelFormat;
                }
                if (_texDetail) {
                    uint32_t detSize[2] = { (uint32_t)storeW, (uint32_t)storeH };
                    enc = PXNewCE6534(cb, pcSB2_6534, 14, 15, PCP6534_DETAILXFER, &pcMask6534);
                    [enc setTexture:storeTex atIndex:0];
                    [enc setTexture:storeTex atIndex:1];
                    [enc setTexture:_texDetail atIndex:2];
                    [enc setBytes:&detSize length:sizeof(detSize) atIndex:0];
                    [enc setBytes:&detAmt length:sizeof(detAmt) atIndex:1];
                    [enc setBytes:&detFloor length:sizeof(detFloor) atIndex:2];
                    BOOL detailSameA30 = ([[NSUserDefaults standardUserDefaults] integerForKey:@"px.detailReuseCenterA30"] != 0) && _detailSamePipeA30 != nil; // A30: hier sind hdr und ai beide storeTex
                    [self dispatch:enc pipe:(detailSameA30 ? _detailSamePipeA30 : _detailPipe) w:storeW h:storeH];
                    [enc endEncoding];
                    storeTex = _texDetail;
                }
            }
        }

        // 6353: Lokaler Kontrast (Opt-in px.localContrast, Default 0)
        {
            NSUserDefaults *udLC = [NSUserDefaults standardUserDefaults];
            float lcAmt = [udLC objectForKey:@"px.localContrast"] ? [udLC floatForKey:@"px.localContrast"] : 0.0f;
            if (lcAmt > 0.001f && _lcPipe && storeTex) {
                if (!_texLC || _lcW != storeW || _lcH != storeH || _lcFmt != storeTex.pixelFormat) {
                    _texLC = nil;
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:storeTex.pixelFormat width:storeW height:storeH mipmapped:NO];
                    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    td.storageMode = MTLStorageModePrivate;
                    _texLC = [_device newTextureWithDescriptor:td];
                    _lcW = storeW; _lcH = storeH; _lcFmt = storeTex.pixelFormat;
                }
                if (_texLC) {
                    uint32_t lcSize[2] = { (uint32_t)storeW, (uint32_t)storeH };
                    enc = [cb computeCommandEncoder];
                    [enc setTexture:storeTex atIndex:0];
                    [enc setTexture:_texLC atIndex:1];
                    [enc setBytes:&lcSize length:sizeof(lcSize) atIndex:0];
                    [enc setBytes:&lcAmt length:sizeof(lcAmt) atIndex:1];
                    [self dispatch:enc pipe:_lcPipe w:storeW h:storeH];
                    [enc endEncoding];
                    storeTex = _texLC;
                }
            }
        }

        // 6354: Auto-Belichtung (Opt-in px.autoGain, Default aus). Ziel: Top-Helligkeit
        // konstant -> Sonne dunkelt ab, Schatten/Wolken bleiben, ohne Pumpen (EMA).
        {
            NSUserDefaults *udAG = [NSUserDefaults standardUserDefaults];
            BOOL autoOn = [udAG objectForKey:@"px.autoGain"] ? [udAG boolForKey:@"px.autoGain"] : NO;
            if (!autoOn) {
                _autoFactor = 1.0f;
                [udAG setDouble:1.0 forKey:@"px.autoFactorLive"]; // 6354fix
            } else {
                if (_autoFactor < 0.01f) _autoFactor = 1.0f;
                if (!_atmBuf) {
                    _atmBuf = [_device newBufferWithLength:64 * 36 * sizeof(float) * 4 options:MTLResourceStorageModeShared];
                }
                _autoTick++;
                if ((_autoTick % 20) == 0 && _atmBuf) {
                    const float *ab2 = (const float *)[_atmBuf contents];
                    if (ab2) {
                        float mxL = 0.0f;
                        for (int i = 0; i < 64 * 36; i++) {
                            float lum = ab2[i * 4] * 0.2126f + ab2[i * 4 + 1] * 0.7152f + ab2[i * 4 + 2] * 0.0722f;
                            mxL = fmaxf(mxL, lum);
                        }
                        if (mxL > 0.001f) {
                            float sumT = 0.0f; int cntT = 0;
                            for (int i = 0; i < 64 * 36; i++) {
                                float lum = ab2[i * 4] * 0.2126f + ab2[i * 4 + 1] * 0.7152f + ab2[i * 4 + 2] * 0.0722f;
                                if (lum > 0.85f * mxL) { sumT += lum; cntT++; }
                            }
                            float topMean = cntT ? (sumT / cntT) : mxL;
                            float meanEff = fmaxf(topMean * _autoFactor, 1e-5f);
                            float ratio = 0.025f / meanEff; // 6356: Ziel an gemessener Skala (TopMean ~0.022 sonnig)
                            if (ratio < 0.92f || ratio > 1.08f) {
                                float targetF = sqrtf(ratio) * _autoFactor;
                                if (targetF < 0.65f) targetF = 0.65f;
                                if (targetF > 1.35f) targetF = 1.35f; // 6355
                                _autoFactor = _autoFactor * 0.85f + targetF * 0.15f;
                                [udAG setDouble:(double)_autoFactor forKey:@"px.autoFactorLive"]; // 6354fix
                            }
                        }
                    }
                    if (_atmPipe && storeTex) {
                        uint32_t sszA[2] = { (uint32_t)storeW, (uint32_t)storeH };
                        enc = [cb computeCommandEncoder];
                        [enc setTexture:storeTex atIndex:0];
                        [enc setBuffer:_atmBuf offset:0 atIndex:0];
                        [enc setBytes:&sszA length:sizeof(sszA) atIndex:1];
                        [self dispatch:enc pipe:_atmPipe w:64 h:36];
                        [enc endEncoding];
                    }
                }
            }
        }

        // 6345: Dehaze (Opt-in px.dehaze, Default 0). Dunkelkanal -> Transmission ->
        // Rekonstruktion (Hazedefy-artig, Echtzeit). Himmel-Schutz im Kernel.
        {
            NSUserDefaults *udZ = [NSUserDefaults standardUserDefaults];
            float dehAmt = [udZ objectForKey:@"px.dehaze"] ? [udZ floatForKey:@"px.dehaze"] : 0.0f;
            if (dehAmt > 0.001f && _darkPipe && _dehazePipe && storeTex) {
                int dw = MAX(16, storeW / 4), dh = MAX(16, storeH / 4);
                if (!_texDark || _darkW != dw || _darkH != dh) {
                    _texDark = nil; _texDehaze = nil;
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:dw height:dh mipmapped:NO];
                    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    td.storageMode = MTLStorageModePrivate;
                    _texDark = [_device newTextureWithDescriptor:td];
                    MTLTextureDescriptor *td2 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:storeTex.pixelFormat width:storeW height:storeH mipmapped:NO];
                    td2.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    td2.storageMode = MTLStorageModePrivate;
                    _texDehaze = [_device newTextureWithDescriptor:td2];
                    _texDarkSm[0] = nil; _texDarkSm[1] = nil; _darkSmIdx = 0; // 6349
                    _texDarkSm[0] = [_device newTextureWithDescriptor:td];
                    _texDarkSm[1] = [_device newTextureWithDescriptor:td];
                    _darkW = dw; _darkH = dh;
                }
                if (!_atmBuf) {
                    _atmBuf = [_device newBufferWithLength:64 * 36 * sizeof(float) * 4 options:MTLResourceStorageModeShared];
                    _atmEst[0] = 0.14f; _atmEst[1] = 0.15f; _atmEst[2] = 0.16f; _atmEst[3] = 0.0f;
                }
                _dehazeTick++;
                if ((_dehazeTick % 20) == 0 && _atmBuf) { // alle 20 Frames: A aus Vorframe-Buffer lesen
                    const float *ab = (const float *)[_atmBuf contents];
                    if (ab) {
                        float mxv[3] = {0, 0, 0};
                        for (int i = 0; i < 64 * 36; i++) for (int c = 0; c < 3; c++) mxv[c] = fmaxf(mxv[c], ab[i * 4 + c]);
                        float sum[3] = {0, 0, 0}; int cnt = 0;
                        for (int i = 0; i < 64 * 36; i++) {
                            float lum = ab[i * 4] * 0.2126f + ab[i * 4 + 1] * 0.7152f + ab[i * 4 + 2] * 0.0722f;
                            float mxAll = fmaxf(mxv[0], fmaxf(mxv[1], mxv[2]));
                            if (lum > 0.9f * mxAll) { for (int c = 0; c < 3; c++) sum[c] += ab[i * 4 + c]; cnt++; }
                        }
                        if (cnt > 0) for (int c = 0; c < 3; c++) _atmEst[c] = _atmEst[c] * 0.92f + (sum[c] / cnt) * 0.08f; // 6349: EMA statt Sprung
                    }
                }
                if (_texDark && _texDehaze && _texDarkSm[0] && _texDarkSm[1]) { // 6349
                    uint32_t dsz[2] = { (uint32_t)dw, (uint32_t)dh };
                    uint32_t ssz[2] = { (uint32_t)storeW, (uint32_t)storeH };
                    float atmV[4] = { _atmEst[0], _atmEst[1], _atmEst[2], 0.0f }; // 6345fix
                    enc = [cb computeCommandEncoder];
                    [enc setTexture:storeTex atIndex:0];
                    [enc setTexture:_texDark atIndex:1];
                    [enc setBytes:&dsz length:sizeof(dsz) atIndex:0];
                    [self dispatch:enc pipe:_darkPipe w:dw h:dh];
                    [enc endEncoding];
                    if ((_dehazeTick % 20) == 0 && _atmPipe && _atmBuf) {
                        enc = [cb computeCommandEncoder];
                        [enc setTexture:storeTex atIndex:0];
                        [enc setBuffer:_atmBuf offset:0 atIndex:0];
                        [enc setBytes:&ssz length:sizeof(ssz) atIndex:1];
                        [self dispatch:enc pipe:_atmPipe w:64 h:36];
                        [enc endEncoding];
                    }
                    enc = [cb computeCommandEncoder];
                    [enc setTexture:storeTex atIndex:0];
                    [enc setTexture:_texDark atIndex:1];
                    [enc setTexture:_texDehaze atIndex:2];
                    [enc setTexture:_texDarkSm[_darkSmIdx] atIndex:3]; // 6349 prev
                    [enc setTexture:_texDarkSm[_darkSmIdx ^ 1] atIndex:4]; // 6349 out
                    [enc setBytes:&ssz length:sizeof(ssz) atIndex:0];
                    [enc setBytes:&dehAmt length:sizeof(dehAmt) atIndex:1];
                    [enc setBytes:&atmV length:sizeof(atmV) atIndex:2];
                    [self dispatch:enc pipe:_dehazePipe w:storeW h:storeH];
                    [enc endEncoding];
                    _darkSmIdx ^= 1; // 6349 Ping-Pong
                    storeTex = _texDehaze;
                }
            }
        }

        // 6338: Frame-Interpolation (Opt-in px.frameInterp, Default aus). Erzeugt das
        // Halbzeit-Bild aus PrevFinal+Ist (Kachel-Vektoren) und speichert es in den
        // Mid-Puffer; der Callback enqueued es mit Halbzeit-PTS vor dem echten Frame.
        BOOL interpOnHost = NO;
        {
            NSUserDefaults *udI = [NSUserDefaults standardUserDefaults];
            interpOnHost = [udI objectForKey:@"px.frameInterp"] ? [udI boolForKey:@"px.frameInterp"] : NO;
            if (interpOnHost && tileOk && _interpPipe && _prevFinalOK && storeTex && gmErrAvg < 10.0f && (abs(gmShiftX) + abs(gmShiftY)) < 80) { // 6342: nur sicher+moderatem Tempo
                if (!_texInterpMid || _midW != storeW || _midH != storeH) {
                    _texInterpMid = nil;
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:storeTex.pixelFormat width:storeW height:storeH mipmapped:NO];
                    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    td.storageMode = MTLStorageModePrivate;
                    _texInterpMid = [_device newTextureWithDescriptor:td];
                }
                if (!_outMidPool[0] || _midW != storeW || _midH != storeH || _midTen != tenBit) {
                    for (int mi = 0; mi < 3; mi++) { if (_outMidPool[mi]) { CVPixelBufferRelease(_outMidPool[mi]); _outMidPool[mi] = NULL; } } // 6342
                    _outMidPool[0] = [self newOutputBuffer:storeW h:storeH tenBit:tenBit];
                    _outMidPool[1] = [self newOutputBuffer:storeW h:storeH tenBit:tenBit];
                    _outMidPool[2] = [self newOutputBuffer:storeW h:storeH tenBit:tenBit];
                    _midW = storeW; _midH = storeH; _midTen = tenBit;
                    _prevFinalOK = NO; // Groessewechsel: PrevFinal ungueltig
                }
                _midRot = (_midRot + 1) % 3; // 6342: naechster freier Slot
                if (_texInterpMid && _prevFinalOK && _outMidPool[_midRot]) {
                    CVMetalTextureRef myRef = NULL, mcRef = NULL;
                    id<MTLTexture> myTex = nil, mcTex = nil;
                    if (tenBit) {
                        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, _texCache, _outMidPool[_midRot], NULL, MTLPixelFormatR16Unorm, storeW, storeH, 0, &myRef); // 6342
                        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, _texCache, _outMidPool[_midRot], NULL, MTLPixelFormatRG16Unorm, (storeW + 1) / 2, (storeH + 1) / 2, 1, &mcRef); // 6342
                    } else {
                        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, _texCache, _outMidPool[_midRot], NULL, MTLPixelFormatBGRA8Unorm, storeW, storeH, 0, &myRef); // 6342
                    }
                    myTex = myRef ? CVMetalTextureGetTexture(myRef) : nil;
                    mcTex = mcRef ? CVMetalTextureGetTexture(mcRef) : nil;
                    if (myTex && (!tenBit || mcTex)) {
                        uint32_t isz[2] = { (uint32_t)storeW, (uint32_t)storeH };
                        enc = [cb computeCommandEncoder];
                        [enc setTexture:_texPrevFinal atIndex:0];
                        [enc setTexture:storeTex atIndex:1];
                        [enc setTexture:_texInterpMid atIndex:2];
                        [enc setBytes:&isz length:sizeof(isz) atIndex:0];
                        [enc setBytes:&tileShifts length:sizeof(tileShifts) atIndex:1];
                        [self dispatch:enc pipe:_interpPipe w:storeW h:storeH];
                        [enc endEncoding];
                        enc = [cb computeCommandEncoder];
                        [enc setTexture:_texInterpMid atIndex:0];
                        [enc setTexture:myTex atIndex:1];
                        if (tenBit) {
                            [enc setTexture:mcTex atIndex:2];
                            [enc setBytes:&isz length:sizeof(isz) atIndex:0];
                            if (_useLinYuv && _p010LinPipe) { float shL = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.shadowLift"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.shadowLift"] : 0.0f; [enc setBytes:&shL length:sizeof(shL) atIndex:1]; float pwA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.paperWhite"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.paperWhite"] : 0.0f; [enc setBytes:&pwA length:sizeof(pwA) atIndex:2]; float satA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.saturation"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.saturation"] : 1.0f; [enc setBytes:&satA length:sizeof(satA) atIndex:3]; float tmA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.tonemap"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tonemap"] : 0.0f; [enc setBytes:&tmA length:sizeof(tmA) atIndex:4]; float afA = (_autoFactor > 0.01f) ? _autoFactor : 1.0f; [enc setBytes:&afA length:sizeof(afA) atIndex:5]; float wbRv = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbR"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbR"] : 0.93f; [enc setBytes:&wbRv length:sizeof(wbRv) atIndex:6]; float wbBv = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbB"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbB"] : 1.09f; [enc setBytes:&wbBv length:sizeof(wbBv) atIndex:7]; float lcA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookContrast"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookContrast"] : 1.0f; [enc setBytes:&lcA length:sizeof(lcA) atIndex:8]; float lpA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookPivot"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookPivot"] : 203.0f; [enc setBytes:&lpA length:sizeof(lpA) atIndex:9]; float lclA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookClarity"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookClarity"] : 0.0f; [enc setBytes:&lclA length:sizeof(lclA) atIndex:10]; float ltoeA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookToe"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookToe"] : 0.0f; [enc setBytes:&ltoeA length:sizeof(ltoeA) atIndex:11]; float lmapA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookMapStrength"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookMapStrength"] : 0.0f; [enc setBytes:&lmapA length:sizeof(lmapA) atIndex:12]; float llcA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookLocalContrast"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookLocalContrast"] : 0.0f; [enc setBytes:&llcA length:sizeof(llcA) atIndex:13]; float lrefA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookRefStrength"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookRefStrength"] : 0.0f; [enc setBytes:&lrefA length:sizeof(lrefA) atIndex:14]; float ltoneA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookRefTone"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookRefTone"] : 0.0f; [enc setBytes:&ltoneA length:sizeof(ltoneA) atIndex:15]; float ntOnA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.noiseTone"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.noiseTone"] : 0.0f; float ntCodesA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.noiseToneCodes"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.noiseToneCodes"] : 4.0f; float paeOnA = g_paeOn6517; float paeRowA0[4] = { g_paeMat6517[0], g_paeMat6517[1], g_paeMat6517[2], 0.0f }; float paeRowA1[4] = { g_paeMat6517[3], g_paeMat6517[4], g_paeMat6517[5], 0.0f }; float paeRowA2[4] = { g_paeMat6517[6], g_paeMat6517[7], g_paeMat6517[8], 0.0f }; [enc setBytes:&paeOnA length:sizeof(paeOnA) atIndex:16]; [enc setBytes:paeRowA0 length:sizeof(paeRowA0) atIndex:17]; [enc setBytes:paeRowA1 length:sizeof(paeRowA1) atIndex:18]; [enc setBytes:paeRowA2 length:sizeof(paeRowA2) atIndex:19]; [enc setBytes:&ntOnA length:sizeof(ntOnA) atIndex:20]; [enc setBytes:&ntCodesA length:sizeof(ntCodesA) atIndex:21]; } // 6517 // 6354+6462/6489/6492/6494/6504/6513/6516
                            if (!(_useLinYuv && _p010LinPipe)) { float wbRv2 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbR"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbR"] : 0.93f; [enc setBytes:&wbRv2 length:sizeof(wbRv2) atIndex:1]; float wbBv2 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbB"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbB"] : 1.09f; [enc setBytes:&wbBv2 length:sizeof(wbBv2) atIndex:2]; } // 6462 Nicht-Lin-WB
                            [self dispatch:enc pipe:(_useLinYuv && _p010LinPipe) ? PXSelectStorePipe6523(_p010LinPipe, _storeNeutralPipe6523) : _p010Pipe w:storeW h:storeH];
                        } else {
                            [enc setBytes:&isz length:sizeof(isz) atIndex:0];
                            { float wbRv3 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbR"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbR"] : 0.93f; [enc setBytes:&wbRv3 length:sizeof(wbRv3) atIndex:1]; float wbBv3 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbB"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbB"] : 1.09f; [enc setBytes:&wbBv3 length:sizeof(wbBv3) atIndex:2]; } // 6462 BGRA-WB
                            [self dispatch:enc pipe:_bgraPipe w:storeW h:storeH];
                        }
                        [enc endEncoding];
                        g_pMidPB = _outMidPool[_midRot]; g_pMidReady = YES; g_pInterpFrames++; // 6342
                    }
                    if (myRef) CFRelease(myRef);
                    if (mcRef) CFRelease(mcRef);
                }
            }
        }

        // 6356: RGB-Direkt-Praesentation (Opt-in px.directRGB, Default aus). Wie PXPlay:
        // Finaltextur direkt aufs Drawable (BGR10A2/PQ), kein P010-Roundtrip.
        g_directPresented = NO;
        {
            NSUserDefaults *udDR = [NSUserDefaults standardUserDefaults];
            BOOL directOn = [udDR objectForKey:@"px.directRGB"] ? [udDR boolForKey:@"px.directRGB"] : NO;
            if (directOn && _directPipe && g_pLayerRef && storeTex) {
                id<CAMetalDrawable> drawable = nil;
                @try { drawable = [g_pLayerRef nextDrawable]; } @catch (NSException *ex) { drawable = nil; }
                if (drawable && drawable.texture.pixelFormat == MTLPixelFormatBGR10A2Unorm) {
                    id<MTLTexture> dt = drawable.texture;
                    float scDR = (float)dt.width / (float)storeW;
                    float vwDR = storeW * scDR, vhDR = storeH * scDR;
                    float vxDR = (dt.width - vwDR) * 0.5f, vyDR = (dt.height - vhDR) * 0.5f;
                    uint32_t dszDR[2] = { (uint32_t)dt.width, (uint32_t)dt.height };
                    uint32_t vszDR[2] = { (uint32_t)storeW, (uint32_t)storeH };
                    float rectDR[4] = { vxDR, vyDR, vwDR, vhDR };
                    float shLDR = [udDR objectForKey:@"px.shadowLift"] ? [udDR floatForKey:@"px.shadowLift"] : 0.0f;
                    float pwHDR = [udDR objectForKey:@"px.paperWhite"] ? [udDR floatForKey:@"px.paperWhite"] : 0.0f;
                    float satDR = [udDR objectForKey:@"px.saturation"] ? [udDR floatForKey:@"px.saturation"] : 1.0f;
                    float tmDR = [udDR objectForKey:@"px.tonemap"] ? [udDR floatForKey:@"px.tonemap"] : 0.0f;
                    float afDR = (_autoFactor > 0.01f) ? _autoFactor : 1.0f;
                    enc = [cb computeCommandEncoder];
                    [enc setTexture:storeTex atIndex:0];
                    [enc setTexture:dt atIndex:1];
                    [enc setBytes:&dszDR length:sizeof(dszDR) atIndex:0];
                    [enc setBytes:&vszDR length:sizeof(vszDR) atIndex:1];
                    [enc setBytes:&rectDR length:sizeof(rectDR) atIndex:2];
                    [enc setBytes:&shLDR length:sizeof(shLDR) atIndex:3];
                    [enc setBytes:&pwHDR length:sizeof(pwHDR) atIndex:4];
                    [enc setBytes:&satDR length:sizeof(satDR) atIndex:5];
                    [enc setBytes:&tmDR length:sizeof(tmDR) atIndex:6];
                    [enc setBytes:&afDR length:sizeof(afDR) atIndex:7];
                    [self dispatch:enc pipe:_directPipe w:dt.width h:dt.height];
                    [enc endEncoding];
                    [cb presentDrawable:drawable];
                    g_directPresented = YES;
                }
            }
        }

        if (ptOn6525) { PXPT6525Commit6525(cb, 5); cb = [_queue commandBuffer]; } // 6525 Split CB6 Detail/RCAS+Extras -> CB7 PAE/TIE-Diag
        // 6517 PAE: Szene analysieren (160x90) + geglaettete Farbanpassungsmatrix vorbereiten
        int paeSlot6517 = -1;
        { NSUserDefaults *udPae6517 = [NSUserDefaults standardUserDefaults];
          BOOL paeEn6517 = NO; // A47 Reset: PAE aus (Analyse- und Farbmatrix-Pass aus der Produktionskette entfernt)
          BOOL paePath6517 = paeEn6517 && tenBit && _useLinYuv && _p010LinPipe && storeTex && _paeStatsPipe6517;
          paeSlot6517 = PXPAEPrepare6517(paePath6517);
          if (paeSlot6517 >= 0 && g_paeStatsBuf6517[paeSlot6517]) {
              uint32_t paeSz6517[2] = { (uint32_t)storeW, (uint32_t)storeH };
              enc = PXNewCE6534(cb, pcSB2_6534, 16, 17, PCP6534_PAE, &pcMask6534);
              [enc setTexture:storeTex atIndex:0];
              [enc setBuffer:g_paeStatsBuf6517[paeSlot6517] offset:0 atIndex:0];
              [enc setBytes:&paeSz6517 length:sizeof(paeSz6517) atIndex:1];
              [self dispatch:enc pipe:_paeStatsPipe6517 w:PX_PAE_GW6517 h:PX_PAE_GH6517];
              [enc endEncoding];
              int paeSlotH6517 = paeSlot6517;
              [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull paeCb6517) { (void)paeCb6517; PXPAEDone6517(paeSlotH6517); }];
          }
        }
        // 6518 TIE: Textur-Diagnose (160x90): HF je Stufe (Temporal/Spatial/Detail/RCAS), Chroma, Gradienten, MV
        int texDiagSlot6518 = -1;
        { NSUserDefaults *udTD18 = [NSUserDefaults standardUserDefaults];
          BOOL texDiagEn18 = NO; // A47 Reset: TIE-Diagnose aus der Produktionskette entfernt
          BOOL texDiagPath18 = texDiagEn18 && tenBit && _useLinYuv && _p010LinPipe && storeTex && _texRcas && _texDiagPipe6518;
          int texDiagRate18 = [udTD18 objectForKey:@"px.texDiagRate"] ? (int)[udTD18 integerForKey:@"px.texDiagRate"] : 8;
          if (texDiagRate18 < 1) texDiagRate18 = 1;
          BOOL texDiagStart18 = NO;
          if (texDiagPath18) { if ((g_texDiagRateCnt6518 % (unsigned)texDiagRate18) == 0u) texDiagStart18 = YES; g_texDiagRateCnt6518++; }
          texDiagSlot6518 = PXTEXDiagPrepare6518(texDiagPath18, texDiagStart18);
          if (texDiagSlot6518 >= 0 && g_texDiagBuf6518[texDiagSlot6518]) {
              int tmpOk18 = (_texTempOut ? 1 : 0);
              id<MTLTexture> tTmp18 = _texTempOut ? _texTempOut : storeTex;
              id<MTLTexture> tMv18 = _texMVRef ? _texMVRef : _texMV;
              int mvOk18 = (tMv18 ? 1 : 0);
              uint32_t dsz18d[2] = { (uint32_t)storeW, (uint32_t)storeH };
              uint32_t tsz18d[2] = { tmpOk18 ? (uint32_t)_texTempOut.width : 0u, tmpOk18 ? (uint32_t)_texTempOut.height : 0u };
              uint32_t msz18d[2] = { tMv18 ? (uint32_t)tMv18.width : 0u, tMv18 ? (uint32_t)tMv18.height : 0u };
              g_texSlotTmpValid6518[texDiagSlot6518] = tmpOk18;
              enc = PXNewCE6534(cb, pcSB2_6534, 18, 19, PCP6534_TIEDIAG, &pcMask6534);
              [enc setTexture:storeTex atIndex:0];
              [enc setTexture:_texRcas atIndex:1];
              [enc setTexture:tTmp18 atIndex:2];
              [enc setTexture:(tMv18 ? tMv18 : storeTex) atIndex:3];
              [enc setBuffer:g_texDiagBuf6518[texDiagSlot6518] offset:0 atIndex:0];
              [enc setBytes:&dsz18d length:sizeof(dsz18d) atIndex:1];
              [enc setBytes:&tsz18d length:sizeof(tsz18d) atIndex:2];
              [enc setBytes:&msz18d length:sizeof(msz18d) atIndex:3];
              [enc setBytes:&mvOk18 length:sizeof(mvOk18) atIndex:4];
              [self dispatch:enc pipe:_texDiagPipe6518 w:PX_TEX_GW6518 h:PX_TEX_GH6518];
              [enc endEncoding];
              int slotH18d = texDiagSlot6518;
              [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull tcb18d) { (void)tcb18d; PXTEXDiagDone6518(slotH18d); }];
          }
        }
        if (ptOn6525) { PXPT6525Commit6525(cb, 6); cb = [_queue commandBuffer]; } // 6525 Split CB7 PAE/TIE-Diag -> CB8 Store
        // A23: einmaliger Diagnose-Dump der FINALEN RGBA16F-Ausgabe (storeTex, Eingang des Store-Encoders; 8 B/Px, 4x half).
        // Nur bei expliziter shotflag-Anforderung (g_pWantShot) UND eingefrorenem Quellframe (px.freeze=1);
        // im normalen Rendering-Pfad keine Allokation/Blit/Dateioperation.
        __block id<MTLBuffer> final16BufA23 = nil;
        size_t final16PitchA23 = 0;
        if (g_pWantShot && fz && _intermediateFormat == MTLPixelFormatRGBA16Float && storeTex) {
            final16PitchA23 = (size_t)storeW * 8;
            final16BufA23 = [_device newBufferWithLength:final16PitchA23 * (size_t)storeH options:MTLResourceStorageModeShared];
            if (final16BufA23) {
                id<MTLBlitCommandEncoder> blitF23 = [cb blitCommandEncoder];
                [blitF23 copyFromTexture:storeTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake((NSUInteger)storeW, (NSUInteger)storeH, 1) toBuffer:final16BufA23 destinationOffset:0 destinationBytesPerRow:final16PitchA23 destinationBytesPerImage:final16PitchA23 * (size_t)storeH];
                [blitF23 endEncoding];
            }
        }
        // 4. Store
        uint32_t storeSize[2] = { (uint32_t)storeW, (uint32_t)storeH };
        enc = PXNewCE6534(cb, pcSB2_6534, 20, 21, PCP6534_STORE, &pcMask6534);
        if (tenBit) {
            [enc setTexture:storeTex atIndex:0];
            [enc setTexture:oyTex atIndex:1];
            [enc setTexture:ocTex atIndex:2];
            [enc setBytes:&storeSize length:sizeof(storeSize) atIndex:0];
            if (_useLinYuv && _p010LinPipe) { float shL = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.shadowLift"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.shadowLift"] : 0.0f; [enc setBytes:&shL length:sizeof(shL) atIndex:1]; float pwA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.paperWhite"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.paperWhite"] : 0.0f; [enc setBytes:&pwA length:sizeof(pwA) atIndex:2]; float satA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.saturation"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.saturation"] : 1.0f; [enc setBytes:&satA length:sizeof(satA) atIndex:3]; float tmA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.tonemap"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tonemap"] : 0.0f; [enc setBytes:&tmA length:sizeof(tmA) atIndex:4]; float afA = (_autoFactor > 0.01f) ? _autoFactor : 1.0f; [enc setBytes:&afA length:sizeof(afA) atIndex:5]; float wbRv = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbR"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbR"] : 0.93f; [enc setBytes:&wbRv length:sizeof(wbRv) atIndex:6]; float wbBv = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbB"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbB"] : 1.09f; [enc setBytes:&wbBv length:sizeof(wbBv) atIndex:7]; float lcA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookContrast"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookContrast"] : 1.0f; [enc setBytes:&lcA length:sizeof(lcA) atIndex:8]; float lpA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookPivot"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookPivot"] : 203.0f; [enc setBytes:&lpA length:sizeof(lpA) atIndex:9]; float lclA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookClarity"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookClarity"] : 0.0f; [enc setBytes:&lclA length:sizeof(lclA) atIndex:10]; float ltoeA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookToe"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookToe"] : 0.0f; [enc setBytes:&ltoeA length:sizeof(ltoeA) atIndex:11]; float lmapA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookMapStrength"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookMapStrength"] : 0.0f; [enc setBytes:&lmapA length:sizeof(lmapA) atIndex:12]; float llcA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookLocalContrast"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookLocalContrast"] : 0.0f; [enc setBytes:&llcA length:sizeof(llcA) atIndex:13]; float lrefA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookRefStrength"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookRefStrength"] : 0.0f; [enc setBytes:&lrefA length:sizeof(lrefA) atIndex:14]; float ltoneA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookRefTone"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookRefTone"] : 0.0f; [enc setBytes:&ltoneA length:sizeof(ltoneA) atIndex:15]; float ntOnA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.noiseTone"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.noiseTone"] : 0.0f; float ntCodesA = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.noiseToneCodes"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.noiseToneCodes"] : 4.0f; float paeOnA = g_paeOn6517; float paeRowA0[4] = { g_paeMat6517[0], g_paeMat6517[1], g_paeMat6517[2], 0.0f }; float paeRowA1[4] = { g_paeMat6517[3], g_paeMat6517[4], g_paeMat6517[5], 0.0f }; float paeRowA2[4] = { g_paeMat6517[6], g_paeMat6517[7], g_paeMat6517[8], 0.0f }; [enc setBytes:&paeOnA length:sizeof(paeOnA) atIndex:16]; [enc setBytes:paeRowA0 length:sizeof(paeRowA0) atIndex:17]; [enc setBytes:paeRowA1 length:sizeof(paeRowA1) atIndex:18]; [enc setBytes:paeRowA2 length:sizeof(paeRowA2) atIndex:19]; [enc setBytes:&ntOnA length:sizeof(ntOnA) atIndex:20]; [enc setBytes:&ntCodesA length:sizeof(ntCodesA) atIndex:21]; } // 6517 // 6354+6462/6489/6492/6494/6504/6513/6516
            if (!(_useLinYuv && _p010LinPipe)) { float wbRv2 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbR"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbR"] : 0.93f; [enc setBytes:&wbRv2 length:sizeof(wbRv2) atIndex:1]; float wbBv2 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbB"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbB"] : 1.09f; [enc setBytes:&wbBv2 length:sizeof(wbBv2) atIndex:2]; } // 6462 Nicht-Lin-WB
            if (_useLinYuv && _p010LinPipe) {
            id<MTLComputePipelineState> baseSelA28 = PXSelectStorePipe6523(_p010LinPipe, _storeNeutralPipe6523);
            BOOL splitA28 = ([[NSUserDefaults standardUserDefaults] integerForKey:@"px.storeSplitA28"] != 0) && baseSelA28 == _storeNeutralPipe6523 && _storeNeutralLumaPipeA28 != nil && _storeNeutralChromaPipeA28 != nil;
            if (splitA28) {
                [self dispatch:enc pipe:_storeNeutralLumaPipeA28 w:storeW h:storeH]; // A28 Luma
                [self dispatch:enc pipe:_storeNeutralChromaPipeA28 w:(storeW + 1) / 2 h:(storeH + 1) / 2]; // A28 Chroma
            } else {
                [self dispatch:enc pipe:baseSelA28 w:storeW h:storeH]; // 6326
            }
        } else {
            [self dispatch:enc pipe:_p010Pipe w:storeW h:storeH]; // 6326
        }
        } else {
            [enc setTexture:storeTex atIndex:0];
            [enc setTexture:oyTex atIndex:1];
            [enc setBytes:&storeSize length:sizeof(storeSize) atIndex:0];
            { float wbRv3 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbR"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbR"] : 0.93f; [enc setBytes:&wbRv3 length:sizeof(wbRv3) atIndex:1]; float wbBv3 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbB"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbB"] : 1.09f; [enc setBytes:&wbBv3 length:sizeof(wbBv3) atIndex:2]; } // 6462 BGRA-WB
                            [self dispatch:enc pipe:_bgraPipe w:storeW h:storeH];
        }
        [enc endEncoding];

        if (interpOnHost && storeTex) { // 6338: Ist-Frame als naechstes PrevFinal sichern
            if (!_texPrevFinal || _texPrevFinal.width != (NSUInteger)storeW || _texPrevFinal.height != (NSUInteger)storeH || _texPrevFinal.pixelFormat != storeTex.pixelFormat) {
                _texPrevFinal = nil;
                MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:storeTex.pixelFormat width:storeW height:storeH mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                td.storageMode = MTLStorageModePrivate;
                _texPrevFinal = [_device newTextureWithDescriptor:td];
            }
            if (_texPrevFinal) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromTexture:storeTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(storeW, storeH, 1) toTexture:_texPrevFinal destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                [blit endEncoding];
                _prevFinalOK = YES;
            }
        }

        // 6234: optionaler Bilddump direkt aus der fertigen Textur
        __block id<MTLBuffer> shotBuf = nil; // 6428 (Handler schreibt)
        __block BOOL dumpP010 = NO; // 6453 finales Signal dumpen
        size_t shotPitch = 0;
        // A17: einmaliger Diagnose-Dump der EdgeAA+Refine-Ausgabe (_texRefine, RGBA16F roh, 8 B/Px, 4x half)
        // Nur bei expliziter shotflag-Anforderung (g_pWantShot) UND eingefrorenem Quellframe (px.freeze=1);
        // im normalen Rendering-Pfad keine Allokation/Blit/Dateioperation.
        __block id<MTLBuffer> aaDumpBufA17 = nil;
        size_t aaDumpPitchA17 = 0;
        int aaDumpModeA17 = a17DumpSep ? 1 : (a17DumpFusion ? 0 : -1);
        if (g_pWantShot && fz && aaDumpModeA17 >= 0 && _intermediateFormat == MTLPixelFormatRGBA16Float && _texRefine) {
            aaDumpPitchA17 = (size_t)storeW * 8;
            aaDumpBufA17 = [_device newBufferWithLength:aaDumpPitchA17 * (size_t)storeH options:MTLResourceStorageModeShared];
            if (aaDumpBufA17) {
                id<MTLBlitCommandEncoder> blitA17 = [cb blitCommandEncoder];
                [blitA17 copyFromTexture:_texRefine
                            sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                             sourceSize:MTLSizeMake((NSUInteger)storeW, (NSUInteger)storeH, 1)
                               toBuffer:aaDumpBufA17 destinationOffset:0
                      destinationBytesPerRow:aaDumpPitchA17
                    destinationBytesPerImage:aaDumpPitchA17 * (size_t)storeH];
                [blitA17 endEncoding];
            }
        }
        if (g_pWantShot && _intermediateFormat != MTLPixelFormatRGBA16Float) {
            g_pWantShot = NO;
            shotPitch = (size_t)storeW * 4;
            shotBuf = [_device newBufferWithLength:shotPitch * (size_t)storeH
                                           options:MTLResourceStorageModeShared];
            if (shotBuf) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromTexture:storeTex
                          sourceSlice:0
                          sourceLevel:0
                         sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(storeW, storeH, 1)
                             toBuffer:shotBuf
                    destinationOffset:0
               destinationBytesPerRow:shotPitch
             destinationBytesPerImage:shotPitch * (size_t)storeH];
                [blit endEncoding];
            }
        }
        else if (g_pWantShot && _intermediateFormat == MTLPixelFormatRGBA16Float) { g_pWantShot = NO; dumpP010 = YES; } // 6453

        if (ptOn6525) {
            double cpu1_6525 = (ptT1_6525 > 0.0) ? (ptT1_6525 - rendT0) * 1000.0 : 0.0;
            double cpu2_6525 = (ptT1_6525 > 0.0) ? (CFAbsoluteTimeGetCurrent() - ptT1_6525) * 1000.0 : 0.0;
            g_ptCpu1Ms6525 = (g_ptCpu1Ms6525 <= 0.0) ? cpu1_6525 : (g_ptCpu1Ms6525 + (cpu1_6525 - g_ptCpu1Ms6525) * 0.10);
            g_ptCpu2Ms6525 = (g_ptCpu2Ms6525 <= 0.0) ? cpu2_6525 : (g_ptCpu2Ms6525 + (cpu2_6525 - g_ptCpu2Ms6525) * 0.10);
        } // 6525 CPU Encode
        { double cpuMs = (CFAbsoluteTimeGetCurrent() - rendT0) * 1000.0; if (cpuMs > 0 && cpuMs < 1000) g_rendCpuMs = cpuMs; } // 6413 aus 6412
        [cb addCompletedHandler:^(id<MTLCommandBuffer> doneCb) { // 6428 async statt waitUntilCompleted (serielle Queue = Reihenfolge sicher)
            if (a64Req == 1 && !doneCb.error) PXA64TailSetT2(doneCb.GPUStartTime, doneCb.GPUEndTime);
            { double g1 = rendCb1 ? (rendCb1.GPUEndTime - rendCb1.GPUStartTime) * 1000.0 : 0; double g2 = (doneCb.GPUEndTime - doneCb.GPUStartTime) * 1000.0; if (g1 > 0 && g1 < 1000) { g_rendStage1Ms = g1; g_lastStage1Ms6458 = g1; } if (g2 > 0 && g2 < 1000) g_rendStage2Ms = g2; if (g1 > 0 && g1 < 1000) { g_s1Ring6482[g_s1Idx6482] = g1; g_s1Idx6482 = (g_s1Idx6482 + 1) % 240; if (g_s1N6482 < 240) g_s1N6482++; } if (g2 > 0 && g2 < 1000) { g_s2Ring6482[g_s2Idx6482] = g2; g_s2Idx6482 = (g_s2Idx6482 + 1) % 240; if (g_s2N6482 < 240) g_s2N6482++; } double gTot = rendCb1 ? g1 + g2 : g2; if (gTot > 0 && gTot < 1000) { g_pSecRenderMs = gTot; g_rendRing6478[g_rendRingIdx6478] = gTot; g_rendRingIdx6478 = (g_rendRingIdx6478 + 1) % 240; if (g_rendRingN6478 < 240) g_rendRingN6478++; if (gTot > 33.3) g_rendOver33W6478++; if (gTot > 40.0) g_rendOver40W6478++; if (gTot > 50.0) g_rendOver50W6478++; } PXPublishRenderSnapshotA42(gTot); g_lastS1_6483 = g1; g_lastS2_6483 = g2; if (gTot > 0 && gTot < 1000 && g_winRendN6483 < 128) { g_winRend6483[g_winRendN6483++] = gTot; if (gTot > 33.3) { g_over33RunW6483++; if (g_over33RunW6483 > g_over33RunMaxW6483) g_over33RunMaxW6483 = g_over33RunW6483; } else g_over33RunW6483 = 0; } if (g1 > 25.0) { g_spike1_6441++; if (_tScaler && _tScaler.reset) g_spike1Reset_6441++; int64_t dFr6445 = (int64_t)_tFrame - g_lastFlowSubmitFrame_6445; if (dFr6445 == 0) g_spikeSub0_6445++; else if (dFr6445 == 1) g_spikeSub1_6445++; else if (dFr6445 == 2) g_spikeSub2_6445++; else g_spikeSubFar_6445++; } if (g2 > 35.0) { g_spike2_6441++; if (CFAbsoluteTimeGetCurrent() - _piperLastSubmitT < 0.05) g_spike2Pip_6441++; } } // 6413 aus 6412 + 6441 Spitzen
            if (shotBuf) {
                NSString *docs = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
                if (docs.length) {
                    NSData *raw = [NSData dataWithBytes:shotBuf.contents length:shotPitch * (size_t)storeH];
                    [raw writeToFile:[docs stringByAppendingPathComponent:@"shot.raw"] atomically:YES];
                    int fmtFlag = (_intermediateFormat == MTLPixelFormatRGBA8Unorm) ? 1 : 0;
                    NSDictionary *meta = @{ @"w": @(storeW), @"h": @(storeH),
                                             @"pitch": @(shotPitch), @"fmt": @(fmtFlag) };
                    NSData *mj = [NSJSONSerialization dataWithJSONObject:meta options:0 error:nil];
                    [mj writeToFile:[docs stringByAppendingPathComponent:@"shot.json"] atomically:YES];
                }
                shotBuf = nil;
            }
            if (aaDumpBufA17) {
                NSString *docsA17 = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
                if (docsA17.length) {
                    NSData *rawA17 = [NSData dataWithBytes:aaDumpBufA17.contents length:aaDumpPitchA17 * (size_t)storeH];
                    [rawA17 writeToFile:[docsA17 stringByAppendingPathComponent:@"aa_refine.raw"] atomically:YES];
                    NSDictionary *metaA17 = @{ @"w": @(storeW), @"h": @(storeH), @"pitch": @(aaDumpPitchA17), @"bytesPerPixel": @(8),
                                               @"format": @"RGBA16F", @"layout": @"RGBA_half_native_le", @"modeId": @(aaDumpModeA17),
                                               @"path": (aaDumpModeA17 == 1 ? @"separate_edgeaa_refine" : @"fused_edgeaa_refine"), @"frozen": @(YES) };
                    NSData *mjA17 = [NSJSONSerialization dataWithJSONObject:metaA17 options:0 error:nil];
                    [mjA17 writeToFile:[docsA17 stringByAppendingPathComponent:@"aa_refine.json"] atomically:YES];
                }
                aaDumpBufA17 = nil;
            }
            // A45 Diagnose: Pre- und Post-Stage nur GEMEINSAM in einen Temp-Ordner schreiben; erst wenn alle vier Dateien
            // vollstaendig sind, wird der Ordner per Rename auf Documents/a45_dump/ umbenannt (kein halber Satz sichtbar;
            // ein vorheriger gueltiger Dump bleibt bei Schreibfehlern erhalten und wird nur bei Erfolg ersetzt).
            if (a45PreBuf && a45PostBuf && !doneCb.error) {
                NSString *docsP45 = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
                if (docsP45.length) {
                    NSString *finDir45 = [docsP45 stringByAppendingPathComponent:@"a45_dump"];
                    NSString *tmpDir45 = [docsP45 stringByAppendingPathComponent:@"a45_dump.tmp"];
                    NSString *oldDir45 = [docsP45 stringByAppendingPathComponent:@"a45_dump.old"];
                    NSFileManager *fm45 = [NSFileManager defaultManager];
                    if ([fm45 fileExistsAtPath:tmpDir45]) [fm45 removeItemAtPath:tmpDir45 error:nil];
                    if ([fm45 fileExistsAtPath:oldDir45]) [fm45 removeItemAtPath:oldDir45 error:nil];
                    BOOL okD45 = [fm45 createDirectoryAtPath:tmpDir45 withIntermediateDirectories:NO attributes:nil error:nil];
                    NSData *rawP45 = [NSData dataWithBytes:a45PreBuf.contents length:a45DumpPitch * (size_t)storeH];
                    NSDictionary *mjP45 = @{ @"w": @(storeW), @"h": @(storeH), @"pitch": @(a45DumpPitch), @"bytesPerPixel": @(8),
                                             @"format": @"RGBA16F", @"layout": @"RGBA_half_native_le", @"stage": @"pre_edgeaa_refine",
                                             @"a45Mode": @(a45StageMode), @"frozen": @(YES) };
                    NSData *mjP45d = [NSJSONSerialization dataWithJSONObject:mjP45 options:0 error:nil];
                    NSString *pathQ45 = (a45StageMode == 1) ? @"refine_only_px_refine" : ((a45StageMode == 2) ? @"edgeaa_only_px_edgeaa" : ((a45StageMode < 0) ? @"conflict_original" : @"fused_edgeaa_refine"));
                    NSData *rawQ45 = [NSData dataWithBytes:a45PostBuf.contents length:a45DumpPitch * (size_t)storeH];
                    NSDictionary *mjQ45 = @{ @"w": @(storeW), @"h": @(storeH), @"pitch": @(a45DumpPitch), @"bytesPerPixel": @(8),
                                             @"format": @"RGBA16F", @"layout": @"RGBA_half_native_le", @"stage": @"post_edgeaa_refine",
                                             @"path": pathQ45, @"a45Mode": @(a45StageMode), @"frozen": @(YES) };
                    NSData *mjQ45d = [NSJSONSerialization dataWithJSONObject:mjQ45 options:0 error:nil];
                    if (okD45) okD45 = (rawP45 && mjP45d && rawQ45 && mjQ45d
                                        && [rawP45 writeToFile:[tmpDir45 stringByAppendingPathComponent:@"a45_pre.raw"] atomically:YES]
                                        && [mjP45d writeToFile:[tmpDir45 stringByAppendingPathComponent:@"a45_pre.json"] atomically:YES]
                                        && [rawQ45 writeToFile:[tmpDir45 stringByAppendingPathComponent:@"a45_post.raw"] atomically:YES]
                                        && [mjQ45d writeToFile:[tmpDir45 stringByAppendingPathComponent:@"a45_post.json"] atomically:YES]);
                    if (okD45) {
                        if ([fm45 fileExistsAtPath:finDir45]) [fm45 moveItemAtPath:finDir45 toPath:oldDir45 error:nil];
                        okD45 = [fm45 moveItemAtPath:tmpDir45 toPath:finDir45 error:nil];
                        if (okD45) { if ([fm45 fileExistsAtPath:oldDir45]) [fm45 removeItemAtPath:oldDir45 error:nil]; }
                        else if ([fm45 fileExistsAtPath:oldDir45]) { [fm45 moveItemAtPath:oldDir45 toPath:finDir45 error:nil]; } // alten gueltigen Dump wiederherstellen
                    }
                    if (!okD45) {
                        if ([fm45 fileExistsAtPath:tmpDir45]) [fm45 removeItemAtPath:tmpDir45 error:nil];
                        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[A45] Dump-Schreibfehler -> Temp-Ordner verworfen, kein neuer Dump");
                    }
                }
            }
            a45PreBuf = nil; a45PostBuf = nil;
            if (final16BufA23 && !doneCb.error) {
                NSString *docsF23 = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
                if (docsF23.length) {
                    NSData *rawF23 = [NSData dataWithBytes:final16BufA23.contents length:final16PitchA23 * (size_t)storeH];
                    [rawF23 writeToFile:[docsF23 stringByAppendingPathComponent:@"final16.raw"] atomically:YES];
                    NSDictionary *metaF23 = @{ @"w": @(storeW), @"h": @(storeH), @"pitch": @(final16PitchA23), @"bytesPerPixel": @(8),
                                               @"format": @"RGBA16F", @"layout": @"RGBA_half_native_le", @"stage": @"final_pre_store",
                                               @"frozen": @(YES), @"legacyBlit": @(a23ModeFrame) };
                    NSData *mjF23 = [NSJSONSerialization dataWithJSONObject:metaF23 options:0 error:nil];
                    [mjF23 writeToFile:[docsF23 stringByAppendingPathComponent:@"final16.json"] atomically:YES];
                }
            }
            final16BufA23 = nil;
            if (dualFusedBufA17 && dualSepBufA17 && !doneCb.error) {
                NSString *docsD17 = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
                if (docsD17.length) {
                    size_t dualPitchD17 = (size_t)storeW * 8;
                    NSData *rawFD17 = [NSData dataWithBytes:dualFusedBufA17.contents length:dualPitchD17 * (size_t)storeH];
                    [rawFD17 writeToFile:[docsD17 stringByAppendingPathComponent:@"dual_fused.raw"] atomically:YES];
                    NSData *rawSD17 = [NSData dataWithBytes:dualSepBufA17.contents length:dualPitchD17 * (size_t)storeH];
                    [rawSD17 writeToFile:[docsD17 stringByAppendingPathComponent:@"dual_sep.raw"] atomically:YES];
                    NSDictionary *metaD17 = @{ @"w": @(storeW), @"h": @(storeH), @"pitch": @(dualPitchD17), @"bytesPerPixel": @(8),
                                               @"format": @"RGBA16F", @"layout": @"RGBA_half_native_le",
                                               @"mode": @"same_frame_dual_run", @"fused": @"fused_edgeaa_refine",
                                               @"separate": @"separate_edgeaa_refine", @"edgeAASeparate": @(0),
                                               @"aaStrength": @(dualAAStrA17), @"refineAmount": @(dualRefAmtA17),
                                               @"perfPassTiming": @(0) };
                    NSData *mjD17 = [NSJSONSerialization dataWithJSONObject:metaD17 options:0 error:nil];
                    [mjD17 writeToFile:[docsD17 stringByAppendingPathComponent:@"dual_meta.json"] atomically:YES];
                }
            }
            dualFusedBufA17 = nil;
            dualSepBufA17 = nil;
            if (doneCb.error) {
                if (a64Req == 1) { PXA64NoteErrBypass(0.0); atomic_store_explicit(&_a64Busy, 0, memory_order_release); }
                if (a64Req == 2) { PXA64ResetState(); }
                if (!_loggedError) {
                    _loggedError = YES;
                    os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[FSR] GPU error: %{public}@", doneCb.error.localizedDescription);
                }
                if (oyRef) CFRelease(oyRef);
                if (ocRef) CFRelease(ocRef);
                CFRelease(yRef); CFRelease(cRef);
                CVPixelBufferRelease(out);
                if (completion) completion(nil);
                return;
            }
            PXMagicDiag(out, storeW, storeH, superRes);
            if (tenBit) {
                CVBufferSetAttachment(out, kCVImageBufferColorPrimariesKey,
                                      kCVImageBufferColorPrimaries_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
                CVBufferSetAttachment(out, kCVImageBufferTransferFunctionKey,
                                      kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, kCVAttachmentMode_ShouldPropagate);
                CVBufferSetAttachment(out, kCVImageBufferYCbCrMatrixKey,
                                      kCVImageBufferYCbCrMatrix_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
            } else {
                CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                if (srgb) {
                    CVBufferSetAttachment(out, kCVImageBufferCGColorSpaceKey, srgb,
                                          kCVAttachmentMode_ShouldPropagate);
                    CGColorSpaceRelease(srgb);
                }
            }
            if (oyRef) CFRelease(oyRef);
            if (ocRef) CFRelease(ocRef);
            CFRelease(yRef); CFRelease(cRef);
            if (dumpP010) { // 6453 finales Ausgabe-Signal (P010/BGRA) fuer Gelblicht-Messung dumpen
                int pcD = CVPixelBufferGetPlaneCount(out);
                if (CVPixelBufferLockBaseAddress(out, 0) == kCVReturnSuccess) {
                    NSString *docsD = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
                    if (docsD.length) {
                        int fmtD = (pcD >= 2) ? 2 : 3; // 2=P010, 3=BGRA8
                        size_t yPitchD = (pcD >= 2) ? CVPixelBufferGetBytesPerRowOfPlane(out, 0) : CVPixelBufferGetBytesPerRow(out);
                        size_t cPitchD = (pcD >= 2) ? CVPixelBufferGetBytesPerRowOfPlane(out, 1) : 0;
                        int wD = (int)CVPixelBufferGetWidth(out), hD = (int)CVPixelBufferGetHeight(out);
                        const void *ybD = (pcD >= 2) ? CVPixelBufferGetBaseAddressOfPlane(out, 0) : CVPixelBufferGetBaseAddress(out);
                        NSData *ydD = [NSData dataWithBytes:ybD length:yPitchD * (size_t)hD];
                        [ydD writeToFile:[docsD stringByAppendingPathComponent:@"shotY.raw"] atomically:YES];
                        if (pcD >= 2) { int chD = (int)CVPixelBufferGetHeightOfPlane(out, 1); NSData *cdD = [NSData dataWithBytes:CVPixelBufferGetBaseAddressOfPlane(out, 1) length:cPitchD * (size_t)chD]; [cdD writeToFile:[docsD stringByAppendingPathComponent:@"shotC.raw"] atomically:YES]; }
                        NSDictionary *metaD = @{ @"w": @(wD), @"h": @(hD), @"pitch": @(yPitchD), @"cpitch": @(cPitchD), @"fmt": @(fmtD) };
                        NSData *mjD = [NSJSONSerialization dataWithJSONObject:metaD options:0 error:nil];
                        [mjD writeToFile:[docsD stringByAppendingPathComponent:@"shotmeta.json"] atomically:YES];
                    }
                    CVPixelBufferUnlockBaseAddress(out, 0);
                }
                dumpP010 = NO;
            }
            // A64.20: V2-Init Rest (nur wenn in diesem Frame angefordert; sonst unveraendert)
            if (a64Req == 1 && !doneCb.error) {
                if (![self a64FinishSlot:a64Slot out:out completion:completion arrival:a64EntryMt]) { if (completion) completion(out); }
            } else if (a64Req == 2 && !doneCb.error) {
                [self a64StartWarmup];
                if (completion) completion(out);
            } else {
                if (completion) completion(out);
            }
        }];
        if (pcSB2_6534 && pcSB1_6534) {
            id<MTLCounterSampleBuffer> sb1_6534 = pcSB1_6534, sb2_6534 = pcSB2_6534;
            id<MTLCommandBuffer> cb1_6534 = rendCb1;
            uint64_t emask6534 = pcMask6534;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> pcDone6534) {
                NSData *pd1 = [sb1_6534 resolveCounterRange:NSMakeRange(0, 32)];
                NSData *pd2 = [sb2_6534 resolveCounterRange:NSMakeRange(0, 32)];
                double cb1ms = (cb1_6534 && cb1_6534.GPUStartTime > 0.0 && cb1_6534.GPUEndTime > cb1_6534.GPUStartTime) ? (cb1_6534.GPUEndTime - cb1_6534.GPUStartTime) * 1000.0 : 0.0;
                double cb2ms = (pcDone6534.GPUStartTime > 0.0 && pcDone6534.GPUEndTime > pcDone6534.GPUStartTime) ? (pcDone6534.GPUEndTime - pcDone6534.GPUStartTime) * 1000.0 : 0.0;
                double vals[PCP6534_COUNT]; BOOL have[PCP6534_COUNT];
                for (int i = 0; i < PCP6534_COUNT; i++) { vals[i] = 0.0; have[i] = NO; }
                BOOL ok = (pd1 && pd1.length >= 32 * sizeof(uint64_t) && pd2 && pd2.length >= 32 * sizeof(uint64_t) && cb1ms > 0.0 && cb2ms > 0.0);
                if (ok) {
                    uint64_t t1[32], t2[32];
                    memcpy(t1, pd1.bytes, sizeof(t1)); memcpy(t2, pd2.bytes, sizeof(t2));
                    for (int i = 0; i < PCP6534_COUNT; i++) {
                        if (i == PCP6534_TEMPORAL || i == PCP6534_SPATIAL) continue;
                        if (!(emask6534 & (1ULL << i))) continue;
                        int sb = kPCBuf6534[i]; int si = kPCS6534[i], ei = kPCE6534[i];
                        uint64_t *ts = (sb == 0) ? t1 : t2;
                        uint64_t a = ts[si], b = ts[ei];
                        if (a > 0 && b >= a) { double ms = (double)(b - a) / 1e6; if (ms >= 0.0 && ms < 1000.0) { vals[i] = ms; have[i] = YES; } else ok = NO; }
                        else ok = NO;
                    }
                    if (ok) { // 6536/A7: Stage1-Bracket Start=erster, Ende=letzter tatsaechlich ausge fuehrter direkter CB1-Pass (statt fest MaskPrev/MaskBlur)
                        int s1 = -1, e1 = -1;
                        for (int i = 0; i < PCP6534_COUNT; i++) {
                            if (i == PCP6534_TEMPORAL || i == PCP6534_SPATIAL) continue;
                            if (kPCBuf6534[i] != 0 || !(emask6534 & (1ULL << i))) continue;
                            int si = kPCS6534[i], ei = kPCE6534[i];
                            if (s1 < 0 || si < s1) s1 = si;
                            if (ei > e1) e1 = ei;
                        }
                        if (s1 >= 0 && e1 > 0 && t1[s1] > 0 && t1[e1] >= t1[s1]) {
                            double incl = cb1ms - (double)(t1[e1] - t1[s1]) / 1e6;
                            if (incl > -0.25 && incl < 1000.0) { vals[PCP6534_TEMPORAL] = (incl > 0.0 ? incl : 0.0); have[PCP6534_TEMPORAL] = YES; } else ok = NO;
                        } else ok = NO;
                    }
                    if (ok) { // 6536/A7: Stage2-Bracket-Intervall (keine reine MetalFX-Zeit): Start=erster ausgefuehrter direkter Stage2-Pass, Ende=Store-Ende
                        int s2 = -1, e2 = -1;
                        for (int i = 0; i < PCP6534_COUNT; i++) {
                            if (i == PCP6534_TEMPORAL || i == PCP6534_SPATIAL) continue;
                            if (kPCBuf6534[i] != 1 || !(emask6534 & (1ULL << i))) continue;
                            int si = kPCS6534[i];
                            if (s2 < 0 || si < s2) s2 = si; // Start=min Startindex der aktiven CB2-Passe (durch Slotordnung = fruehester Pass)
                        }
                        // A17: Ende zwingend Store-Ende (nicht max Slot-Endindex), da optionale neue Passe (RefineSep 22/23) hoehere Slots haben, aber zeitlich vor Store laufen
                        if (emask6534 & (1ULL << PCP6534_STORE)) e2 = kPCE6534[PCP6534_STORE];
                        if (s2 >= 0 && e2 > 0 && t2[s2] > 0 && t2[e2] >= t2[s2]) {
                            double incl = cb2ms - (double)(t2[e2] - t2[s2]) / 1e6;
                            if (incl > -0.25 && incl < 1000.0) { vals[PCP6534_SPATIAL] = (incl > 0.0 ? incl : 0.0); have[PCP6534_SPATIAL] = YES; } else ok = NO;
                        } else ok = NO;
                    }
                    if (ok && (!have[PCP6534_YUV] || !have[PCP6534_RCAS] || !have[PCP6534_STORE])) ok = NO; // 6536/A7: nur Kern-Pflicht; optionale Passe werden ueber Maske/Timestamps geprueft
                }
                @synchronized ([NSNull null]) {
                    if (ok) {
                        for (int i = 0; i < PCP6534_COUNT; i++) if (have[i]) PC6534Add(i, vals[i]);
                        g_pcFramesValid6534++;
                        g_pcValidLast6534 = 1;
                        g_pcCb1Ema6534 = (g_pcFramesValid6534 <= 1) ? cb1ms : (g_pcCb1Ema6534 + (cb1ms - g_pcCb1Ema6534) * 0.10);
                        g_pcCb2Ema6534 = (g_pcFramesValid6534 <= 1) ? cb2ms : (g_pcCb2Ema6534 + (cb2ms - g_pcCb2Ema6534) * 0.10);
                    } else {
                        g_pcFramesDrop6534++; g_pcValidLast6534 = 0;
                        for (int i = 0; i < PCP6534_COUNT; i++) if ((emask6534 & (1ULL << i)) && !have[i]) g_pcDrop6534[i]++;
                    }
                }
            }];
        }
        if (ptOn6525) PXPT6525Attach6525(cb, 7); // 6525 CB8 Store
        if (a64Req == 1) PXA64TailSetT1();
        [cb commit];
        return nil; // 6428: Ergebnis kommt per Completion, wenn die GPU fertig ist
    }
    } // 6369 Pool-Ende
}

@end

#pragma mark - libplacebo renderer (PXPlay's renderer code)

#ifdef PX_HAVE_LIBPLACEBO
@interface PXPlaceboRenderer : NSObject
+ (instancetype)shared;
- (CVPixelBufferRef)render:(CVPixelBufferRef)src width:(int)ow height:(int)oh CF_RETURNS_RETAINED;
@end

@implementation PXPlaceboRenderer {
    pl_log _log;
    pl_vulkan _vk;
    pl_gpu _gpu;
    pl_renderer _rr;
    pl_tex _texY;
    pl_tex _texC;
    pl_tex _texOut;
    pl_fmt _fmtY;
    pl_fmt _fmtC;
    pl_fmt _fmtOut;
    int _sw, _sh, _ow, _oh;
    BOOL _tenBit;
    CVPixelBufferPoolRef _pool;
    BOOL _ready;
    BOOL _failed;
}

+ (instancetype)shared {
    static PXPlaceboRenderer *shared;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ shared = [[PXPlaceboRenderer alloc] init]; });
    return shared;
}

- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    struct pl_log_params lp = {0};
    lp.log_level = PL_LOG_WARN;
    _log = pl_log_create(PL_API_VER, &lp);
    if (!_log) return self;
#ifdef PX_HAVE_MOLTENVK
    struct pl_vulkan_params vp = pl_vulkan_default_params;
    vp.get_proc_addr = vkGetInstanceProcAddr;
    vp.allow_software = false;
    _vk = pl_vulkan_create(_log, &vp);
    if (!_vk) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Placebo] pl_vulkan_create failed");
        return self;
    }
    _gpu = _vk->gpu;
    _rr = pl_renderer_create(_log, _gpu);
    if (!_rr) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Placebo] pl_renderer_create failed");
        return self;
    }
    _ready = YES;
    os_log(g_vdec_log, "[Placebo] renderer ready gpu=%{public}p", _gpu);
#endif
    return self;
}

- (void)ensureTexturesSW:(int)sw sh:(int)sh ow:(int)ow oh:(int)oh tenBit:(BOOL)tenBit {
    if (_texY && _sw == sw && _sh == sh && _ow == ow && _oh == oh && _tenBit == tenBit)
        return;
    if (_texY) { pl_tex_destroy(_gpu, &_texY); _texY = NULL; }
    if (_texC) { pl_tex_destroy(_gpu, &_texC); _texC = NULL; }
    if (_texOut) { pl_tex_destroy(_gpu, &_texOut); _texOut = NULL; }

    int depth = tenBit ? 16 : 8;
    _fmtY = pl_find_fmt(_gpu, PL_FMT_UNORM, 1, depth, depth,
                        PL_FMT_CAP_SAMPLEABLE);
    _fmtC = pl_find_fmt(_gpu, PL_FMT_UNORM, 2, depth, depth,
                        PL_FMT_CAP_SAMPLEABLE);
    _fmtOut = pl_find_fmt(_gpu, PL_FMT_UNORM, 4, 8, 8,
                          PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_HOST_READABLE);
    if (!_fmtY || !_fmtC || !_fmtOut) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                         "[Placebo] no format y=%{public}p c=%{public}p out=%{public}p",
                         _fmtY, _fmtC, _fmtOut);
        return;
    }

    _texY = pl_tex_create(_gpu, pl_tex_params(.w = sw, .h = sh, .format = _fmtY,
                                              .sampleable = true, .host_writable = true));
    _texC = pl_tex_create(_gpu, pl_tex_params(.w = (sw + 1) / 2, .h = (sh + 1) / 2, .format = _fmtC,
                                              .sampleable = true, .host_writable = true));
    _texOut = pl_tex_create(_gpu, pl_tex_params(.w = ow, .h = oh, .format = _fmtOut,
                                                .renderable = true, .host_readable = true));
    if (!_texY || !_texC || !_texOut) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Placebo] texture creation failed");
        return;
    }
    _sw = sw; _sh = sh; _ow = ow; _oh = oh; _tenBit = tenBit;
    os_log(g_vdec_log, "[Placebo] textures %{public}dx%{public}d -> %{public}dx%{public}d tenBit=%d",
           sw, sh, ow, oh, tenBit);
}

- (CVPixelBufferRef)newOutput:(int)w h:(int)h {
    OSType fmt = kCVPixelFormatType_32BGRA;
    if (_pool && (_ow != w || _oh != h)) { CVPixelBufferPoolRelease(_pool); _pool = NULL; }
    if (!_pool) {
        NSDictionary *attrs = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(fmt),
            (id)kCVPixelBufferWidthKey: @(w),
            (id)kCVPixelBufferHeightKey: @(h),
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
            (id)kCVPixelBufferMetalCompatibilityKey: @YES,
            (id)kCVPixelBufferPoolMinimumBufferCountKey: @2
        };
        if (CVPixelBufferPoolCreate(kCFAllocatorDefault, NULL, (__bridge CFDictionaryRef)attrs, &_pool) != kCVReturnSuccess)
            return NULL;
    }
    CVPixelBufferRef pb = NULL;
    if (CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, _pool, &pb) != kCVReturnSuccess)
        return NULL;
    return pb;
}

- (CVPixelBufferRef)render:(CVPixelBufferRef)src width:(int)ow height:(int)oh {
    if (!_ready || _failed || !src) return NULL;
    @synchronized (self) {
        int sw = (int)CVPixelBufferGetWidth(src);
        int sh = (int)CVPixelBufferGetHeight(src);
        if (sw <= 0 || sh <= 0) return NULL;
        OSType fmt = CVPixelBufferGetPixelFormatType(src);
        BOOL tenBit = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
                       fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);
        [self ensureTexturesSW:sw sh:sh ow:ow oh:oh tenBit:tenBit];
        if (!_texY || !_texC || !_texOut) return NULL;

        if (CVPixelBufferLockBaseAddress(src, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
            return NULL;
        }
        void *yPtr = CVPixelBufferGetBaseAddressOfPlane(src, 0);
        size_t yPitch = CVPixelBufferGetBytesPerRowOfPlane(src, 0);
        void *cPtr = CVPixelBufferGetBaseAddressOfPlane(src, 1);
        size_t cPitch = CVPixelBufferGetBytesPerRowOfPlane(src, 1);
        BOOL upY = pl_tex_upload(_gpu, pl_tex_transfer_params(.tex = _texY, .ptr = yPtr, .row_pitch = yPitch));
        BOOL upC = pl_tex_upload(_gpu, pl_tex_transfer_params(.tex = _texC, .ptr = cPtr, .row_pitch = cPitch));
        CVPixelBufferUnlockBaseAddress(src, kCVPixelBufferLock_ReadOnly);
        if (!upY || !upC) {
            os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Placebo] upload failed y=%d c=%d", upY, upC);
            return NULL;
        }

        struct pl_frame srcFrame = {0};
        srcFrame.num_planes = 2;
        srcFrame.planes[0] = (struct pl_plane){
            .texture = _texY, .components = 1, .component_mapping = {0, -1, -1, -1}
        };
        srcFrame.planes[1] = (struct pl_plane){
            .texture = _texC, .components = 2, .component_mapping = {1, 2, -1, -1}
        };
        if (tenBit) {
            // PS5 HDR is BT.2020 non-constant-luminance (NCL), not CL.
            srcFrame.repr.sys = PL_COLOR_SYSTEM_BT_2020_NC;
            srcFrame.repr.levels = PL_COLOR_LEVELS_LIMITED;
            srcFrame.repr.alpha = PL_ALPHA_NONE;
            srcFrame.color = pl_color_space_hdr10;
        } else {
            srcFrame.repr.sys = PL_COLOR_SYSTEM_BT_709;
            srcFrame.repr.levels = PL_COLOR_LEVELS_LIMITED;
            srcFrame.repr.alpha = PL_ALPHA_NONE;
            srcFrame.color = pl_color_space_bt709;
        }
        srcFrame.crop = (pl_rect2df){ .x0 = 0, .y0 = 0, .x1 = sw, .y1 = sh };

        struct pl_frame dstFrame = {0};
        dstFrame.num_planes = 1;
        dstFrame.planes[0] = (struct pl_plane){
            .texture = _texOut, .components = 4, .component_mapping = {0, 1, 2, 3}
        };
        dstFrame.repr = pl_color_repr_rgb;
        dstFrame.color = pl_color_space_srgb;
        dstFrame.crop = (pl_rect2df){ .x0 = 0, .y0 = 0, .x1 = ow, .y1 = oh };

        if (!pl_render_image(_rr, &srcFrame, &dstFrame, &pl_render_high_quality_params)) {
            if (!_failed) {
                _failed = YES;
                os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Placebo] pl_render_image failed");
            }
            return NULL;
        }

        CVPixelBufferRef out = [self newOutput:ow h:oh];
        if (!out) return NULL;
        if (CVPixelBufferLockBaseAddress(out, 0) != kCVReturnSuccess) {
            CVPixelBufferRelease(out);
            return NULL;
        }
        void *oPtr = CVPixelBufferGetBaseAddress(out);
        size_t oPitch = CVPixelBufferGetBytesPerRow(out);
        BOOL dl = pl_tex_download(_gpu, pl_tex_transfer_params(.tex = _texOut, .ptr = oPtr, .row_pitch = oPitch));
        CVPixelBufferUnlockBaseAddress(out, 0);
        if (!dl) {
            os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Placebo] download failed");
            CVPixelBufferRelease(out);
            return NULL;
        }
        // 6224: Der Puffer enthaelt sRGB (voller Wertebereich). Ohne diese
        // Angabe interpretiert der AVSampleBufferDisplayLayer ihn als
        // Video-Bereich - daher das angehobene Schwarz und die blassen Farben.
        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (srgb) {
            CVBufferSetAttachment(out, kCVImageBufferCGColorSpaceKey, srgb,
                                  kCVAttachmentMode_ShouldPropagate);
            CGColorSpaceRelease(srgb);
        }
        PXMagicDiag(out, ow, oh, 0);
        static BOOL logged = NO;
        if (!logged) {
            logged = YES;
            os_log(g_vdec_log, "[Placebo] rendering %{public}dx%{public}d -> %{public}dx%{public}d (libplacebo high quality)",
                   sw, sh, ow, oh);
        }
        return out;
    }
}

@end
#endif



#ifdef PX_HAVE_LIBPLACEBO
#ifdef PX_HAVE_MOLTENVK
static pl_log g_pLog;
static pl_vulkan g_pVk;
static pl_renderer g_pRr;
static pl_swapchain g_pSc;
static VkInstance g_pInst;
static VkSurfaceKHR g_pSurf;
static pl_tex g_pTY;
static pl_tex g_pTC;
static int g_pSW, g_pSH;
static BOOL g_pTenBit;
static BOOL g_pReady;
// 6359fix: Deklaration nach oben verlegt (vor PXCreateFSRBuffer/directRGB)
// 6117: VK_EXT_metal_objects lets MetalFX read libplacebo's offscreen texture
// directly instead of round-tripping through the CPU.
static PFN_vkExportMetalObjectsEXT g_pExportMetal;
static BOOL g_pVkMetalObjects;
static BOOL g_pLogged;
static const struct pl_hook *g_pRcasHook;
static const struct pl_hook *g_pFsrHook;
static const struct pl_hook *g_pCustomHook;
static pl_cache g_pCache;
static struct pl_render_params g_pRenderParams;
static struct pl_color_map_params g_pHdrMapParams;
static NSInteger g_pLastFsrMode = -1;
// 6177: which EWA kernel is active (0 = lanczossharp, 1 = lanczos4sharpest).
static NSInteger g_pLastEwaSharp = -1;
static float g_pLastFsrSharp = -1.0f;
static NSInteger g_pLastPreset = -1;
static BOOL g_pLastDeband = NO;
static BOOL g_pLastAA = YES;

// 6094: one built-in "Photoreal" post-process (CAS-style detail + subtle
// 6106: back to a single hook at MAIN (measured 9 ms) after the full-res
// PREOUTPUT pass cost ~8 ms and caused frame drops. CAS + grade + .cube LUT
// + grain all run here, at source resolution, before scaling.
// 6221: Entkoernung in ruhigen Flaechen mit 4 bilinearen Abtastpunkten.
// Die vier Punkte bei +-0,5 px bilden ueber die Bilinear-Filterung der GPU
// einen 3x3-Tent (1-2-1 / 2-4-2 / 1-2-1) - gleiche Wirkung wie 25 Punkte mit
// exp(), aber ohne exp und mit einem Viertel der Abtastungen.
// Gemessen: Korn -28,7 % (hf2) bzw. -50,1 % (hf3), Textur -2,3 %, Kanten -0,1 %.
// Nur die Helligkeit wird gefiltert: Farben und Saettigung bleiben unberuehrt.
// Standard aus.
static const char *px_denoise_shader =
    "//!DESC px flat denoise\n"
    "//!HOOK MAIN\n"
    "//!BIND HOOKED\n"
    "#define DN_AMT {{AMT}}\n"
    "#define DN_LO  {{LO}}\n"
    "#define DN_HI  {{HI}}\n"
    "vec4 hook() {\n"
    "    vec3 c = HOOKED_tex(HOOKED_pos).rgb;\n"
    "    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));\n"
    "    vec3 t = HOOKED_tex(HOOKED_pos + vec2( 0.5,  0.5) * HOOKED_pt).rgb;\n"
    "    t += HOOKED_tex(HOOKED_pos + vec2(-0.5,  0.5) * HOOKED_pt).rgb;\n"
    "    t += HOOKED_tex(HOOKED_pos + vec2( 0.5, -0.5) * HOOKED_pt).rgb;\n"
    "    t += HOOKED_tex(HOOKED_pos + vec2(-0.5, -0.5) * HOOKED_pt).rgb;\n"
    "    float fl = dot(t * 0.25, vec3(0.2126, 0.7152, 0.0722));\n"
    "    float flatness = 1.0 - smoothstep(DN_LO, DN_HI, abs(l - fl));\n"
    "    float outl = mix(l, fl, DN_AMT * flatness);\n"
    "    return vec4(clamp(c + (outl - l), 0.0, 1.0), 1.0);\n"
    "}\n";

static struct pl_hook *g_pDenoiseHook;
static float g_pLastDnAmt = -1.0f;

// 6217/6218: Clamp-Schaerfung. Luma-Unsharp, Ergebnis auf lokales Min/Max begrenzt
// (Prinzip von bacondithers adaptive-sharpen und NVIDIA Image Scaling).
// 6218: Abtastung ueber HOOKED_tex(HOOKED_pos + offset) statt HOOKED_texOff -
// die Offset-Variante hat in dieser libplacebo-Fassung keine Wirkung gezeigt
// (Hook wurde gebaut, Bild blieb unveraendert). Alle Konstanten lokal, weil der
// Photoreal-Shader (der nachweislich wirkt) ebenfalls ohne Globals arbeitet.
static const char *px_clamp_shader =
    "//!DESC px clamp sharpen\n"
    "//!HOOK MAIN\n"
    "//!BIND HOOKED\n"
    "#define CA_AMT {{AMT}}\n"
    "#define CA_R   {{R}}\n"
    "vec4 hook() {\n"
    "    vec3 c = HOOKED_tex(HOOKED_pos).rgb;\n"
    "    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));\n"
    "    float sum = 0.0;\n"
    "    float mn = 1.0;\n"
    "    float mx = 0.0;\n"
    "    for (int y = -1; y <= 1; ++y) {\n"
    "        for (int x = -1; x <= 1; ++x) {\n"
    "            vec2 o = vec2(float(x), float(y)) * CA_R * HOOKED_pt;\n"
    "            float s = dot(HOOKED_tex(HOOKED_pos + o).rgb, vec3(0.2126, 0.7152, 0.0722));\n"
    "            sum += s;\n"
    "            mn = min(mn, s);\n"
    "            mx = max(mx, s);\n"
    "        }\n"
    "    }\n"
    "    float mean = sum / 9.0;\n"
    "    float sharp = l + CA_AMT * (l - mean);\n"
    "    float outl = clamp(sharp, mn, mx);\n"
    "    return vec4(clamp(c + (outl - l), 0.0, 1.0), 1.0);\n"
    "}\n";

static struct pl_hook *g_pClampHook;
static int   g_pLastClampMode = -1;
static float g_pLastClampAmt = -1.0f;

static const char *px_photoreal_shader =
    "//!HOOK MAIN\n"
    "//!BIND HOOKED\n"
    "//!DESC PlayNation Photoreal (CAS + grade + LUT + grain)\n"
    "#define PR_CAS 0.30\n"
    "#define PR_DETAIL 0.0\n"
    "#define PR_GRAIN 0.015\n"
    "vec4 hook() {\n"
    "    vec4 c = HOOKED_tex(HOOKED_pos);\n"
    "    vec4 n = HOOKED_texOff(vec2(0.0, -1.0));\n"
    "    vec4 s = HOOKED_texOff(vec2(0.0, 1.0));\n"
    "    vec4 w = HOOKED_texOff(vec2(-1.0, 0.0));\n"
    "    vec4 e = HOOKED_texOff(vec2(1.0, 0.0));\n"
    "    vec4 blur = (n + s + w + e) * 0.25;\n"
    "    vec4 n3 = HOOKED_texOff(vec2(0.0, -3.0));\n"
    "    vec4 s3 = HOOKED_texOff(vec2(0.0, 3.0));\n"
    "    vec4 w3 = HOOKED_texOff(vec2(-3.0, 0.0));\n"
    "    vec4 e3 = HOOKED_texOff(vec2(3.0, 0.0));\n"
    "    vec4 blur3 = (n3 + s3 + w3 + e3) * 0.25;\n"
    "    vec3 col = c.rgb + (c.rgb - blur.rgb) * PR_CAS\n"
    "             + (c.rgb - blur3.rgb) * PR_DETAIL * 0.5;\n"
    "    float g = fract(sin(dot(HOOKED_pos * 1000.0, vec2(12.9898, 78.233))) * 43758.5453);\n"
    "    col += (g - 0.5) * PR_GRAIN;\n"
    "    return vec4(clamp(col, 0.0, 1.0), c.a);\n"
    "}\n";
static BOOL g_pLastPhotoreal = YES;
static float g_pLastPrCAS = -1.0f, g_pLastPrGrain = -1.0f;
static float g_pLastPrDetail = -99.0f, g_pLastPrDeband = -99.0f;
static struct pl_deband_params g_pDebandParams;
static BOOL g_pLastMetalFX = NO;
static BOOL g_pWantShot = NO;
static BOOL g_pLastShotReq = NO;

// 6181: burst capture. A single still cannot show what happens during motion
// (sparkles, the camera walking away, alternating frames), so the app can write
// a numbered run of frames: px.rec = how many, px.recEvery = every Nth presented
// frame. Pull them over Wi-Fi and they can be measured frame to frame.
static int g_pRecLeft;
static int g_pRecEvery = 3;
static int g_pRecTick;
static char g_pShotName[64] = "final.jpg";

static BOOL PXRecordTick(void) {
    if (g_pRecLeft <= 0) return NO;
    g_pRecTick++;
    int every = g_pRecEvery > 1 ? g_pRecEvery : 1;
    if ((g_pRecTick % every) != 0) return NO;
    g_pRecLeft--;
    snprintf(g_pShotName, sizeof(g_pShotName), "rec_%04d.jpg", g_pRecTick / every);
    return YES;
}
static float g_pLastHdrPeak = -1.0f;
static NSUInteger g_pLastCustomHash;
static int g_pParamTick;
static const struct pl_hook *g_pHooks[4];
static int g_pNumHooks;
// 6142: HDR display-light gain hook (1.0 = off, no hook at all).
// 6179: edge-cored fine sharpening for the EWA path (OUTPUT hook).
static const struct pl_hook *g_pFineHook;

// 6216: eigener EWA-Filter (Kopie von ewa_lanczossharp mit eigenen Koeffizienten)
static struct pl_filter_config g_pCustomFilter;
static bool g_pCustomFilterBuilt = false;
static float g_pLastFilterBlur = -1.0f;
static float g_pLastFilterRadius = -1.0f;
static float g_pLastFilterAntiring = -1.0f;
static float g_pLastFilterClamp = -1.0f;
static int   g_pLastFilterCustom = -1;
static float g_pLastFine = -1.0f;
static float g_pLastCasSeen = -1.0f;
// 6211: track the two opt-in stages so a toggle rebuilds the params once.
static int g_pLastDebandStage = -1;
static BOOL g_pFsrEnabled;
static BOOL g_pHdr10Supported;
// 6179: forward declaration - used by PXUpdateRenderParams before its definition.
static BOOL PXMetalFXWanted(void);

// HDR calibration values from the PXVideoSettings UI. The 6077 build read
// px.hdrPeak only for change detection and hardcoded a 1000-nit PQ target;
// px.hdrGamePeak was ignored completely. With GTA's calculator values
// (game peak 3200) libplacebo therefore believed the source was 1000 nits
// and clipped everything above it - the grell/oversaturated highlights.
static float PXHdrPrefFloat(NSString *key, float fallback, float minValue, float maxValue) {
    NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
    if (![ud objectForKey:key]) return fallback;
    float value = [ud floatForKey:key];
    if (!isfinite(value)) return fallback;
    if (value < minValue) value = minValue;
    if (value > maxValue) value = maxValue;
    return value;
}

static float PXHdrDisplayPeak(void) {
    // iPad13,8 Mini-LED reference is 1600 nits, but 6054's photoreal look
    // used 1000. Default to 1000 and let the Display-Peak stepper raise it.
    return PXHdrPrefFloat(@"px.hdrPeak", 1000.0f, 100.0f, 4000.0f);
}

static float PXHdrGamePeak(void) {
    // GTA HDR calculator "Max Brightness" (3200 on iPad13,8).
    return PXHdrPrefFloat(@"px.hdrGamePeak", 1000.0f, 100.0f, 10000.0f);
}

static void PXApplyHdrSwapchainHint(float peak) {
    if (!g_pSc) return;
    struct pl_color_space hint = pl_color_space_hdr10;
    hint.hdr.prim = *pl_raw_primaries_get(PL_COLOR_PRIM_BT_2020);
    hint.hdr.min_luma = PL_COLOR_HDR_BLACK;
    hint.hdr.max_luma = peak;
    hint.hdr.max_cll = peak;
    hint.hdr.max_fall = peak;
    pl_swapchain_colorspace_hint(g_pSc, &hint);
    os_log(g_vdec_log, "[Placebo] PQ colorspace hint applied (target %.0f nits)", peak);
}

// AMD FidelityFX FSR1 RCAS (same math as PXPlay's plConfigureFsr1 sharpening),
// expressed as a libplacebo/mpv user shader. sharp = exp2(-0.2) = 0.87055.

// 6214: Klarheits-Stufe. Lokaler Kontrast auf Luminanz, amplituden-bandpassiert:
// kleine Unterschiede (Rauschen) werden unterdrueckt, mittlere verstaerkt,
// sehr grosse (harte Kanten) gedrosselt - daher kein Halo an Kanten.
static const char *px_clarity_shader =
    "//!DESC px clarity\n"
    "//!HOOK MAIN\n"
    "//!BIND HOOKED\n"
    "//!COMPONENTS 4\n"
    "#define CL_AMT  {{AMT}}\n"
    "#define CL_T0   {{T0}}\n"
    "#define CL_T1   {{T1}}\n"
    "#define CL_E0   {{E0}}\n"
    "#define CL_E1   {{E1}}\n"
    "#define CL_STEP {{STEP}}\n"
    "#define CL_NORM {{NORM}}\n"
    "vec3 cl_luma = vec3(0.2126, 0.7152, 0.0722);\n"
    "vec4 hook() {\n"
    "    vec3 c = HOOKED_tex(HOOKED_pos).rgb;\n"
    "    float l = dot(c, cl_luma);\n"
    "    float sum = 0.0;\n"
    "{{SAMPLES}}"
    "    float mean = sum * CL_NORM;\n"
    "    float diff = l - mean;\n"
    "    float ad = abs(diff);\n"
    "    float band = smoothstep(CL_T0, CL_T1, ad) * (1.0 - smoothstep(CL_E0, CL_E1, ad));\n"
    "    float g = CL_AMT * band;\n"
    "    return vec4(clamp(c + g * diff, 0.0, 1.0), 1.0);\n"
    "}\n";

static const struct pl_hook *g_pClarityHook;
static float g_pLastClarity = -1.0f;
static float g_pLastClarityT = -1.0f;
static float g_pLastClarityE = -1.0f;
static int   g_pLastClarityR = -1;
static int   g_pLastClarityGrid = -1;

static const char *px_fine_shader =
    "//!HOOK OUTPUT\n"
    "//!BIND HOOKED\n"
    "//!DESC PlayNation fine sharpen\n"
    "#define PF_AMT 0.0\n"
    "#define PF_THR 0.0\n"
    "vec4 hook() {\n"
    "    vec4 c = HOOKED_texOff(vec2(0.0));\n"
    "    vec3 n = HOOKED_texOff(vec2(0.0, -1.0)).rgb;\n"
    "    vec3 s = HOOKED_texOff(vec2(0.0, 1.0)).rgb;\n"
    "    vec3 w = HOOKED_texOff(vec2(-1.0, 0.0)).rgb;\n"
    "    vec3 e = HOOKED_texOff(vec2(1.0, 0.0)).rgb;\n"
    "    vec3 blur = (n + s + w + e) * 0.25;\n"
    "    vec3 hp = c.rgb - blur;\n"
    // Coring: only lift what is clearly an edge. Encoder noise in flat areas
    // sits far below PF_THR, so it is never amplified - that is the difference
    // between this and CAS, which produced the grain.
    "    float m = max(max(abs(hp.r), abs(hp.g)), abs(hp.b));\n"
    "    float g = smoothstep(PF_THR, PF_THR * 3.0, m);\n"
    "    return vec4(clamp(c.rgb + hp * (PF_AMT * g), 0.0, 1.0), c.a);\n"
    "}\n";

static const char *px_rcas_shader =
    "//!HOOK MAIN\n"
    "//!BIND HOOKED\n"
    "//!DESC PlayNation FSR1 RCAS\n"
    "vec4 hook() {\n"
    "    vec4 b = HOOKED_texOff(vec2(0.0, -1.0));\n"
    "    vec4 d = HOOKED_texOff(vec2(-1.0, 0.0));\n"
    "    vec4 e = HOOKED_texOff(vec2(0.0, 0.0));\n"
    "    vec4 f = HOOKED_texOff(vec2(1.0, 0.0));\n"
    "    vec4 h = HOOKED_texOff(vec2(0.0, 1.0));\n"
    "    float bL = b.b * 0.5 + (b.r * 0.5 + b.g);\n"
    "    float dL = d.b * 0.5 + (d.r * 0.5 + d.g);\n"
    "    float eL = e.b * 0.5 + (e.r * 0.5 + e.g);\n"
    "    float fL = f.b * 0.5 + (f.r * 0.5 + f.g);\n"
    "    float hL = h.b * 0.5 + (h.r * 0.5 + h.g);\n"
    "    float mn4R = min(min(b.r, d.r), min(f.r, h.r));\n"
    "    float mn4G = min(min(b.g, d.g), min(f.g, h.g));\n"
    "    float mn4B = min(min(b.b, d.b), min(f.b, h.b));\n"
    "    float mx4R = max(max(b.r, d.r), max(f.r, h.r));\n"
    "    float mx4G = max(max(b.g, d.g), max(f.g, h.g));\n"
    "    float mx4B = max(max(b.b, d.b), max(f.b, h.b));\n"
    "    float hitMinR = min(mn4R, e.r) / max(4.0 * mx4R, 1e-6);\n"
    "    float hitMinG = min(mn4G, e.g) / max(4.0 * mx4G, 1e-6);\n"
    "    float hitMinB = min(mn4B, e.b) / max(4.0 * mx4B, 1e-6);\n"
    "    float dMaxR = min(4.0 * mn4R - 4.0, -1e-6);\n"
    "    float dMaxG = min(4.0 * mn4G - 4.0, -1e-6);\n"
    "    float dMaxB = min(4.0 * mn4B - 4.0, -1e-6);\n"
    "    float hitMaxR = (1.0 - max(mx4R, e.r)) / dMaxR;\n"
    "    float hitMaxG = (1.0 - max(mx4G, e.g)) / dMaxG;\n"
    "    float hitMaxB = (1.0 - max(mx4B, e.b)) / dMaxB;\n"
    "    float lobeR = max(-hitMinR, hitMaxR);\n"
    "    float lobeG = max(-hitMinG, hitMaxG);\n"
    "    float lobeB = max(-hitMinB, hitMaxB);\n"
    "    float lobe = max(-0.1875, min(max(max(lobeR, lobeG), lobeB), 0.0)) * 0.87055;\n"
    "    float rcpL = 1.0 / (4.0 * lobe + 1.0);\n"
    "    vec3 res = (lobe * b.rgb + lobe * d.rgb + lobe * h.rgb + lobe * f.rgb + e.rgb) * rcpL;\n"
    "    return vec4(clamp(res, 0.0, 1.0), e.a);\n"
    "}\n";

// 6116: MetalFX spatial upscaler state (defined next to the presenter below).
static void PXMetalFXRelease(void);

// Destroys the renderer/surface/swapchain and the GPU objects that depend on
// them. Needed when the stream view (and therefore the CAMetalLayer) changes:
// reusing the old swapchain presents to a dead layer and stays black.
#ifdef PX_HAVE_LIBPLACEBO
// 6137: motion-compensated frame generation. The implementation is
// Vendor/placebo/include/libplacebo/placebo_framegen.cpp, already part of the
// Xcode target; it exports a C bridge at the bottom of that file.
extern void *PXFG_Create(void *gpu);
extern void  PXFG_Destroy(void *ctx);
extern bool  PXFG_Ensure(void *ctx, int w, int h);
extern void *PXFG_WriteTarget(void *ctx);
extern void  PXFG_Commit(void *ctx);
extern void *PXFG_Latest(void *ctx);
extern void *PXFG_PresentRenderer(void *ctx);
extern bool  PXFG_CanInterpolate(void *ctx);
extern void *PXFG_Interpolate(void *ctx, float phase);
extern void  PXFG_Reset(void *ctx);
extern void  PXFG_SetSnapFallback(int on);
static void *g_pFg = NULL;
static BOOL g_pFgLogged = NO;
// 6175: contrast-adaptive sharpening applied on the UPSCALED image in the final
// MetalFX blit (0 = off). Live via remote.json "cas".
static float g_pCasAmount = 0.25f;
static int g_pFgW = 0, g_pFgH = 0;
static uint64_t g_pFgInterp = 0;
static uint64_t g_pFgWin = 0;   // interpolated presents since the last perf window
// 6140: cost of the interpolated present, kept apart from the real-frame
// number so the tail of the 120 Hz budget can be attributed.
static double g_pFgSumMs = 0.0, g_pFgMaxMs = 0.0;
static uint64_t g_pFgTimed = 0;

// 6138: frame generation is on when the module came up and the (experimental)
// Frame Generation switch is set. Off by default; any failure leaves the normal
// 60 fps presentation untouched.
static BOOL PXFgActive(void) {
    if (!g_pFg) return NO;
    // 6204: the optical flow is the most expensive thing we do (5-10 ms per
    // synthesized frame). Under thermal pressure it is dropped first, otherwise
    // the device heats itself into a spiral.
    if ([NSProcessInfo processInfo].thermalState >= NSProcessInfoThermalStateSerious) return NO;
    return [[NSUserDefaults standardUserDefaults] integerForKey:@"px.frameGeneration"] > 0;
}
#endif

static void PXPlaceboTeardown(void) {
#ifdef PX_HAVE_LIBPLACEBO
    PXMetalFXRelease();
    // 6137: the frame generator owns pl_tex handles; it must be gone before the
    // pl_vulkan that allocated them.
    if (g_pFg) { PXFG_Destroy(g_pFg); g_pFg = NULL; }
    if (g_pVk && g_pVk->gpu) pl_gpu_finish(g_pVk->gpu);
    if (g_pFsrHook) { pl_mpv_user_shader_destroy(&g_pFsrHook); g_pFsrHook = NULL; }
    if (g_pCustomHook) { pl_mpv_user_shader_destroy(&g_pCustomHook); g_pCustomHook = NULL; }
    if (g_pFineHook) { pl_mpv_user_shader_destroy(&g_pFineHook); g_pFineHook = NULL; }
    g_pLastFine = -1.0f;
    g_pNumHooks = 0;
    g_pFsrEnabled = NO;
    if (g_pTY && g_pVk && g_pVk->gpu) pl_tex_destroy(g_pVk->gpu, &g_pTY);
    if (g_pTC && g_pVk && g_pVk->gpu) pl_tex_destroy(g_pVk->gpu, &g_pTC);
    if (g_pRr) pl_renderer_destroy(&g_pRr);
    if (g_pSc) pl_swapchain_destroy(&g_pSc);
    if (g_pSurf && g_pInst) vkDestroySurfaceKHR(g_pInst, g_pSurf, NULL);
    if (g_pVk) pl_vulkan_destroy(&g_pVk);
    if (g_pCache) pl_cache_destroy(&g_pCache);
    if (g_pInst) vkDestroyInstance(g_pInst, NULL);
    g_pSurf = VK_NULL_HANDLE;
    g_pInst = VK_NULL_HANDLE;
    g_pSW = g_pSH = 0;
    g_pTenBit = NO;
    g_pReady = NO;
    g_pHdr10Supported = NO;
    g_pLastFsrMode = -1;
    g_pLastPreset = -1;
    g_pLastHdrPeak = -1.0f;
    g_pLastCustomHash = 0;
    g_pLastDeband = NO;
    g_pLastAA = YES;
    g_pLastPhotoreal = YES;
    g_pLastPrCAS = -1.0f;
    g_pLastPrGrain = -1.0f;
#endif
}

// 6146: tag the CAMetalLayer for what the renderer actually writes, and record
// what it really carries afterwards. Must run AFTER vkCreateSwapchainKHR:
// MoltenVK reconfigures the layer (pixel format and colours from the surface
// format) when the swapchain is created, which silently undid the PQ tagging -
// a PQ-encoded frame was then displayed as sRGB (pale grey sky, white sun) and
// nothing in the prefs showed it, because we only logged our own write.
static void PXApplyLayerColorSpace(BOOL hdrOn) {
    if (!g_pLayerRef) return;
    if (hdrOn) {
        g_pLayerRef.pixelFormat = MTLPixelFormatBGR10A2Unorm;
        g_pLayerRef.wantsExtendedDynamicRangeContent = YES;
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ);
        if (cs) { g_pLayerRef.colorspace = cs; CGColorSpaceRelease(cs); }
    } else {
        g_pLayerRef.pixelFormat = MTLPixelFormatBGRA8Unorm;
        g_pLayerRef.wantsExtendedDynamicRangeContent = NO;
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (cs) { g_pLayerRef.colorspace = cs; CGColorSpaceRelease(cs); }
    }
    NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
    [ud setInteger:(g_pLayerRef.wantsExtendedDynamicRangeContent ? 1 : 0) forKey:@"px.layerEDR"];
    [ud setInteger:(NSInteger)g_pLayerRef.pixelFormat forKey:@"px.layerFmtFinal"];
    CGColorSpaceRef cur = g_pLayerRef.colorspace;
    CFStringRef nm = cur ? CGColorSpaceCopyName(cur) : NULL;
    [ud setObject:(nm ? (__bridge NSString *)nm : @"nil") forKey:@"px.layerCSFinal"];
    if (nm) CFRelease(nm);
    os_log(g_vdec_log, "[Placebo] layer tagged: hdr=%d fmt=%d edr=%d cs=%{public}@",
           hdrOn ? 1 : 0, (int)g_pLayerRef.pixelFormat,
           (int)g_pLayerRef.wantsExtendedDynamicRangeContent,
           nm ? (__bridge NSString *)nm : @"nil");
}

bool PXPlaceboProbeLayer(void *layerPtr) {
    if (!g_vdec_log)
        g_vdec_log = os_log_create("com.pylux.stream", "VideoDecoder");
    os_log(g_vdec_log, "[Placebo] setup enter layer=%{public}p", layerPtr);
    if (!layerPtr) return false;
    CAMetalLayer *layer = (__bridge CAMetalLayer *)layerPtr;
    if (g_pReady && g_pLayerRef == layer) return true;
    // New layer (stream reconnect) or first setup: rebuild the surface and
    // swapchain bound to this layer.
    PXPlaceboTeardown();
    g_pLayerRef = layer;

    if (!g_pLog) {
        struct pl_log_params lp = {0};
        lp.log_level = PL_LOG_WARN;
        g_pLog = pl_log_create(PL_API_VER, &lp);
    }
    if (!g_pLog) return false;

    const char *exts[] = { "VK_KHR_surface", "VK_EXT_metal_surface" };
    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "PlayNation";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = exts;
    VkResult vr = vkCreateInstance(&ici, NULL, &g_pInst);
    if (vr != VK_SUCCESS) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Placebo] vkCreateInstance=%d", (int)vr);
        return false;
    }

    PFN_vkCreateMetalSurfaceEXT createMetalSurface =
        (PFN_vkCreateMetalSurfaceEXT)vkGetInstanceProcAddr(g_pInst, "vkCreateMetalSurfaceEXT");
    if (!createMetalSurface) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Placebo] vkCreateMetalSurfaceEXT missing");
        return false;
    }
    VkMetalSurfaceCreateInfoEXT sci = {0};
    sci.sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT;
    sci.pLayer = (const CAMetalLayer *)layer;
    vr = createMetalSurface(g_pInst, &sci, NULL, &g_pSurf);
    if (vr != VK_SUCCESS) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Placebo] vkCreateMetalSurfaceEXT=%d", (int)vr);
        return false;
    }

    struct pl_vulkan_params vp = pl_vulkan_default_params;
    vp.instance = g_pInst;
    vp.get_proc_addr = vkGetInstanceProcAddr;
    vp.surface = g_pSurf;
    vp.allow_software = false;
    // 6117: MetalFX consumes libplacebo's offscreen texture through the native
    // Metal handle. Optional: without it we fall back to the CPU download path.
    static const char *pxMetalObjectExts[] = { "VK_EXT_metal_objects" };
    vp.opt_extensions = pxMetalObjectExts;
    vp.num_opt_extensions = 1;
    g_pVk = pl_vulkan_create(g_pLog, &vp);
    if (!g_pVk) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Placebo] pl_vulkan_create(surface) failed");
        return false;
    }
    {
        BOOL hasMO = NO;
        for (int i = 0; i < g_pVk->num_extensions; i++) {
            const char *e = g_pVk->extensions ? g_pVk->extensions[i] : NULL;
            if (e && strcmp(e, "VK_EXT_metal_objects") == 0) { hasMO = YES; break; }
        }
        g_pExportMetal = hasMO
            ? (PFN_vkExportMetalObjectsEXT)vkGetDeviceProcAddr(g_pVk->device, "vkExportMetalObjectsEXT")
            : NULL;
        g_pVkMetalObjects = (g_pExportMetal != NULL);
        os_log(g_vdec_log, "[MetalFX] VK_EXT_metal_objects enabled=%d proc=%d",
               (int)hasMO, (int)g_pVkMetalObjects);
    }
    // PXPlay shader cache (plCacheCreate/LoadFile/SaveFile): the large FSR
    // shader must not be recompiled on every launch, which otherwise leaves
    // the first frames black until the shader is ready.
    {
        struct pl_cache_params cp = pl_cache_default_params;
        cp.log = g_pLog;
        g_pCache = pl_cache_create(&cp);
        if (g_pCache) {
            NSString *cacheDir = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject;
            if (cacheDir) {
                NSString *cachePath = [cacheDir stringByAppendingPathComponent:@"playnation_shadercache.bin"];
                FILE *f = fopen(cachePath.fileSystemRepresentation, "rb");
                if (f) {
                    pl_cache_load_file(g_pCache, f);
                    fclose(f);
                }
            }
            pl_gpu_set_cache(g_pVk->gpu, g_pCache);
        }
    }
    // PXPlay HDR path probe: which surface formats/colorspaces does MoltenVK
    // expose for this CAMetalLayer? HDR10 needs A2B10G10R10 + ST2084 PQ.
    {
        PFN_vkGetPhysicalDeviceSurfaceFormatsKHR getFmts =
            (PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)vkGetInstanceProcAddr(
                g_pInst, "vkGetPhysicalDeviceSurfaceFormatsKHR");
        uint32_t fcount = 0;
        int hdr10 = 0, scrgb = 0;
        if (getFmts && getFmts(g_pVk->phys_device, g_pSurf, &fcount, NULL) == VK_SUCCESS && fcount > 0) {
            VkSurfaceFormatKHR *fmts = (VkSurfaceFormatKHR *)calloc(fcount, sizeof(*fmts));
            if (fmts) {
                if (getFmts(g_pVk->phys_device, g_pSurf, &fcount, fmts) == VK_SUCCESS) {
                    for (uint32_t i = 0; i < fcount; i++) {
                        VkFormat f = fmts[i].format;
                        VkColorSpaceKHR cs = fmts[i].colorSpace;
                        if (f == VK_FORMAT_A2B10G10R10_UNORM_PACK32 &&
                            cs == VK_COLOR_SPACE_HDR10_ST2084_EXT) hdr10 = 1;
                        if (cs == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT) scrgb = 1;
                        os_log(g_vdec_log, "[Placebo] surface fmt=%{public}d cs=%{public}d",
                               (int)f, (int)cs);
                    }
                }
                free(fmts);
            }
        }
        os_log(g_vdec_log, "[Placebo] HDR probe: count=%{public}u hdr10=%{public}d scrgb=%{public}d",
               fcount, hdr10, scrgb);
        g_pHdr10Supported = hdr10 ? YES : NO;
        NSUserDefaults *probeDefaults2 = [NSUserDefaults standardUserDefaults];
        [probeDefaults2 setInteger:hdr10 forKey:@"px.hdr10Supported"];
        [probeDefaults2 setInteger:scrgb forKey:@"px.scrgbSupported"];
        [probeDefaults2 setInteger:(int)fcount forKey:@"px.surfaceFormatCount"];
        [probeDefaults2 synchronize];
    }
    // 6092: the HDR stream stays HDR10 (measured: px.streamCodec=2). The
    // px.hdr10 toggle now chooses only the OUTPUT: SDR sRGB (tone-mapped,
    // comfortable, the PXPlay-on-SDR look) or HDR PQ (passthrough).
    NSUserDefaults *hdrDefaults = [NSUserDefaults standardUserDefaults];
    BOOL hdrOn = [hdrDefaults boolForKey:@"px.hdr10"];
    PXApplyLayerColorSpace(hdrOn);
    g_pRr = pl_renderer_create(g_pLog, g_pVk->gpu);
    // 6137: create the frame generator once the GPU is up. No presentation
    // change yet - px.fgReady only reports whether the module can run here.
    if (g_pVk) {
        if (g_pFg) { PXFG_Destroy(g_pFg); g_pFg = NULL; }
        g_pFg = PXFG_Create(g_pVk->gpu);
        [[NSUserDefaults standardUserDefaults] setInteger:(g_pFg ? 1 : 0) forKey:@"px.fgReady"];
        os_log(g_vdec_log, "[FrameGen] create -> %{public}s", g_pFg ? "ok" : "unsupported");
    }
    g_pSc = pl_vulkan_create_swapchain(g_pVk, pl_vulkan_swapchain_params(
        .surface = g_pSurf,
        // 6205: back to FIFO. With IMMEDIATE the GPU never waits for vsync, so
        // it runs flat out - measured 12-21 ms per frame (was 1-2 ms) and the
        // device ends up thermally throttled. The wait simply moved from
        // swap_buffers() into start_frame(), which is inside our render timer.
        // Frame generation is gone anyway, so nothing needs an unpaced present.
        .present_mode = VK_PRESENT_MODE_FIFO_KHR,
        // 6213: Tiefe ist jetzt ein Pref. Gemessen: Renderzeit 1,5 ms Median /
        // 6,7 ms Maximum gegen 16,7 ms Budget - ein drittes Bild im Umlauf
        // kostet nur Present-Latenz (~17 ms), nie Rechenzeit. 3 bleibt als
        // Rueckfall waehlbar (px.swapDepth = 3).
        .swapchain_depth = ([[NSUserDefaults standardUserDefaults] objectForKey:@"px.swapDepth"]
                            ? (int)MAX(2, MIN(4, [[NSUserDefaults standardUserDefaults] integerForKey:@"px.swapDepth"]))
                            : 2),
        .color_bits = hdrOn ? 10 : 8,
        .alpha_bits = hdrOn ? 2 : 0));
    if (g_pSc) {
        if (hdrOn) {
            PXApplyHdrSwapchainHint(1000.0f);
        } else {
            struct pl_color_space sdr = pl_color_space_srgb;
            pl_swapchain_colorspace_hint(g_pSc, &sdr);
        }
    }
    // 6146: vkCreateSwapchainKHR reconfigures the CAMetalLayer (format and
    // colours come from the surface format), which silently undid the PQ
    // tagging set above. Re-apply it now that the swapchain exists, and record
    // what the layer really carries so this cannot regress unnoticed.
    PXApplyLayerColorSpace(hdrOn);
    g_pReady = (g_pRr != NULL && g_pSc != NULL);
    os_log(g_vdec_log, "[Placebo] direct present surface=%{public}p swapchain=%{public}p renderer=%{public}p ready=%d",
           g_pSurf, g_pSc, g_pRr, g_pReady);
    NSUserDefaults *probeDefaults = [NSUserDefaults standardUserDefaults];
    [probeDefaults setInteger:(g_pReady ? 1 : 0) forKey:@"px.placeboProbeOK"];
    [probeDefaults setInteger:(int)vr forKey:@"px.placeboProbeVR"];
    [probeDefaults synchronize];
    return g_pReady;
}

bool PXPlaceboIsReady(void) {
    return g_pReady;
}

void PXPlaceboSaveShaderCache(void) {
    if (!g_pCache) return;
    NSString *cacheDir = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject;
    if (!cacheDir) return;
    NSString *cachePath = [cacheDir stringByAppendingPathComponent:@"playnation_shadercache.bin"];
    FILE *f = fopen(cachePath.fileSystemRepresentation, "wb");
    if (!f) return;
    pl_cache_save_file(g_pCache, f);
    fclose(f);
    os_log(g_vdec_log, "[Placebo] shader cache saved");
}

// Live FSR sharpness (PXPlay FSR1): rebuild the combined shader only when the
// setting changes, so the slider applies without restarting the app.
//
// 6101: optional user 3D LUT. Documents/look.cube (Adobe .cube, 3D) is parsed
// on the fly and embedded into the Photoreal mpv user shader as a linearly
// filtered 3D texture via the `//!TEXTURE` directive. That means any public
// film/colour LUT can be dropped in over Wi-Fi (pymobiledevice3 apps push)
// and becomes part of the final SDR output, without rebuilding the app.


// 6211: two independent, opt-in image stages. Each has its own function, its
// own toggle and its own parameters, so one can be enabled without touching the
// other. Both default to OFF, which keeps the accepted 6209 picture identical.
static struct pl_deband_params g_pDebandStage;

static void PXConfigureDebandStage(void) {
    NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
    if ([ud integerForKey:@"px.debandStage"] == 0) {
        g_pRenderParams.deband_params = NULL;
        return;
    }
    float strength = [ud objectForKey:@"px.debandStrength"] ? [ud floatForKey:@"px.debandStrength"] : 3.0f;
    if (strength < 0.5f) strength = 0.5f;
    if (strength > 12.0f) strength = 12.0f;
    g_pDebandStage = pl_deband_default_params;
    g_pDebandStage.iterations = 2;
    g_pDebandStage.threshold = strength;
    g_pDebandStage.radius = 16.0f;
    // HDR: any grain shifts absolute luminance, so it stays at zero here.
    g_pDebandStage.grain = 0.0f;
    g_pRenderParams.deband_params = &g_pDebandStage;
}

static void PXUpdateRenderParams(void) {
    if (!g_pVk || !g_pVk->gpu) return;
    if (g_pLastFsrMode >= 0 && (g_pParamTick++ % 15) != 0) return;

    NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
    NSInteger mode = [ud objectForKey:@"px.fsr1"] ? [ud integerForKey:@"px.fsr1"] : 0;
    NSInteger ewaSharp = [ud objectForKey:@"px.ewaSharp"] ? [ud integerForKey:@"px.ewaSharp"] : 0;
    float sharp = [ud objectForKey:@"px.fsr1Sharpness"] ? [ud floatForKey:@"px.fsr1Sharpness"] : 0.2f;
    if (sharp < 0.0f) sharp = 0.0f;
    if (sharp > 1.0f) sharp = 1.0f;
    BOOL customOn = [ud objectForKey:@"px.customShader"] ? [ud boolForKey:@"px.customShader"] : NO;
    NSString *customText = [ud stringForKey:@"px.customShaderText"];
    NSUInteger customHash = (customOn && customText.length > 0) ? customText.hash : 0;
    BOOL debandOn = [ud objectForKey:@"px.deband"] ? [ud boolForKey:@"px.deband"] : YES;
    float debandStrength = [ud objectForKey:@"px.debandStrength"] ? [ud floatForKey:@"px.debandStrength"] : 3.0f;
    if (debandStrength < 0.5f) debandStrength = 0.5f;
    if (debandStrength > 12.0f) debandStrength = 12.0f;
    BOOL aaOn = [ud objectForKey:@"px.antiAliasing"] ? [ud boolForKey:@"px.antiAliasing"] : YES;
    BOOL photorealOn = [ud objectForKey:@"px.photoreal"] ? [ud boolForKey:@"px.photoreal"] : YES;
    float prCAS = [ud objectForKey:@"px.prCAS"] ? [ud floatForKey:@"px.prCAS"] : 0.30f;
    float prGrain = [ud objectForKey:@"px.prGrain"] ? [ud floatForKey:@"px.prGrain"] : 0.015f;
    float prDetail = [ud objectForKey:@"px.prDetail"] ? [ud floatForKey:@"px.prDetail"] : 0.25f;
    float prDeband = [ud objectForKey:@"px.prDeband"] ? [ud floatForKey:@"px.prDeband"] : 1.0f;
    // 6133: when px.metalFX was never written, keep the last applied state.
    // Before this, any remote.json without a "metalFX" key reset it to NO and
    // the stream silently fell back to the EWA upscaler.
    BOOL metalFX = [ud objectForKey:@"px.metalFX"] ? [ud boolForKey:@"px.metalFX"] : [ud boolForKey:@"px.metalFXWanted"];
    // 6131: LUT loading disabled - the LUT only fed the graded shader, which
    // is commented out below. Delete this comment marker to restore.
    // 6097: live remote control. Documents/remote.json can be pushed over Wi-Fi
    // (pymobiledevice3 apps push) and overrides the sliders without touching
    // the iPad. Missing keys keep the on-device values.
    NSString *remoteDocs = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
    if (remoteDocs.length) {
        NSString *remoteFile = [remoteDocs stringByAppendingPathComponent:@"remote.json"];
        NSData *remoteData = [NSData dataWithContentsOfFile:remoteFile];
        if (remoteData) {
            NSDictionary *rj = [NSJSONSerialization JSONObjectWithData:remoteData options:0 error:nil];
            if ([rj isKindOfClass:[NSDictionary class]]) {
                if (rj[@"photoreal"] != nil) photorealOn = [rj[@"photoreal"] boolValue];
                if (rj[@"prCAS"] != nil) prCAS = [rj[@"prCAS"] floatValue];
                if (rj[@"prGrain"] != nil) prGrain = [rj[@"prGrain"] floatValue];
                if (rj[@"prDetail"] != nil) prDetail = [rj[@"prDetail"] floatValue];
                if (rj[@"prDeband"] != nil) prDeband = [rj[@"prDeband"] floatValue];
                if (rj[@"metalFX"] != nil) metalFX = [rj[@"metalFX"] boolValue];
    // 6151: HDR peak targets live, so the display mapping can be tuned without
    // leaving the game (px.hdrPeak = target, px.hdrGamePeak = source).
    if (rj[@"hdrPeak"] != nil) [ud setFloat:[rj[@"hdrPeak"] floatValue] forKey:@"px.hdrPeak"];
    if (rj[@"hdrGamePeak"] != nil) [ud setFloat:[rj[@"hdrGamePeak"] floatValue] forKey:@"px.hdrGamePeak"];
    // 6147: frame generation live (0/1), for A/B without leaving the game.
    if (rj[@"frameGeneration"] != nil) [ud setInteger:[rj[@"frameGeneration"] integerValue] forKey:@"px.frameGeneration"];
    // 6145: source primaries for the HDR path (0 = BT.2020 container, 1 = BT.709).
    if (rj[@"srcPrim"] != nil) [ud setInteger:[rj[@"srcPrim"] integerValue] forKey:@"px.srcPrim"];
    // 6142: HDR display-light gain for the next update (1.0 = off).
    if (rj[@"hdrLight"] != nil) [ud setFloat:[rj[@"hdrLight"] floatValue] forKey:@"px.hdrLight"];
    // 6134: HDR output toggle for the NEXT connection. The swapchain format,
    // the layer colours and the EDR flag are fixed when the session opens, so
    // this cannot switch a running stream.
    if (rj[@"hdr10"] != nil) [ud setBool:[rj[@"hdr10"] boolValue] forKey:@"px.hdr10"];
    // 6133: set the bitrate for the NEXT connection. The video profile is
    // negotiated once at session start, so this cannot change a running stream.
    if (rj[@"bitrate"] != nil) {
        int v = [rj[@"bitrate"] intValue];
        if (v >= 2000 && v <= 1000000) [ud setInteger:v forKey:@"px.bitrateValue"]; // 6322
    }
    // 6212: the mode as well. effectiveBitrate() only honours px.bitrateValue
    // when px.bitrateMode == 2 (manual); with the mode unset the app silently
    // fell back to the auto value (15 Mbit at 1080p H.265), so a bitrate
    // request never arrived at the console. 0 = auto, 1 = start value,
    // 2 = manual - same meaning as the settings picker.
    if (rj[@"bitrateMode"] != nil) {
        int m = [rj[@"bitrateMode"] intValue];
        if (m < 0) m = 0;
        if (m > 2) m = 2;
        [ud setInteger:m forKey:@"px.bitrateMode"];
    }
    // 6124: diagnostic split-screen (left = libplacebo/lanczos, right = MetalFX).
    if (rj[@"mfxSplit"] != nil) {
        [ud setInteger:[rj[@"mfxSplit"] integerValue] forKey:@"px.mfxSplit"];
    }
    // 6127: 16-bit intermediate (live).
    if (rj[@"mfx16"] != nil) [ud setInteger:[rj[@"mfx16"] integerValue] forKey:@"px.mfx16"];
    // 6175: post-upscale CAS amount (0 = off) and frame-gen fallback mode,
    // both live so they can be compared without leaving the game.
    if (rj[@"cas"] != nil) [ud setFloat:[rj[@"cas"] floatValue] forKey:@"px.cas"];
    if (rj[@"fgFallback"] != nil) [ud setInteger:[rj[@"fgFallback"] integerValue]
                                          forKey:@"px.fgFallback"];
    // 6176: 0 = MetalFX Spatial + frame generation, 1 = libplacebo EWA Lanczos
    // (quality, 60 Hz). Live.
    if (rj[@"upscaler"] != nil) [ud setInteger:[rj[@"upscaler"] integerValue]
                                        forKey:@"px.upscaler"];
    // 6226: Fernschalter fuer den Ausgabepfad (Menue-Wahl bleibt nicht haengen).
    if (rj[@"superRes"] != nil) {
        NSInteger sr = [rj[@"superRes"] integerValue];
        if (sr < 0) sr = 0;
        if (sr > 4) sr = 4;
        [ud setInteger:sr forKey:@"px.superRes"];
    }
    if (rj[@"placebo"] != nil) {
        NSInteger pl = [rj[@"placebo"] integerValue];
        [ud setInteger:(pl > 0 ? 1 : 0) forKey:@"px.placebo"];
    }
    if (rj[@"magicDenoise"] != nil) {
        float dv = [rj[@"magicDenoise"] floatValue];
        if (dv < 0.0f) dv = 0.0f;
        if (dv > 1.0f) dv = 1.0f;
        [ud setFloat:dv forKey:@"px.magicDenoise"];
    }
    if (rj[@"magicLanczos"] != nil) {
        [ud setBool:[rj[@"magicLanczos"] boolValue] forKey:@"px.magicLanczos"];
    }
    if (rj[@"fsr1Sharpness"] != nil) {
        float sv = [rj[@"fsr1Sharpness"] floatValue];
        if (sv < -0.6f) sv = -0.6f;
        if (sv > 1.0f) sv = 1.0f;
        [ud setFloat:sv forKey:@"px.fsr1Sharpness"];
    }
    // 6204: 60/120 Hz live. Without frame generation 120 Hz buys nothing and
    // only doubles the display-link work and the panel power.
    if (rj[@"displayHz"] != nil) [ud setInteger:[rj[@"displayHz"] integerValue]
                                         forKey:@"px.displayHz"];
    // 6213: Present-Tiefe und Input-Frequenz. Beide werden beim Verbinden
    // gelesen (Swapchain bzw. Poll-Timer), also nicht live umschaltbar.
    if (rj[@"swapDepth"] != nil) {
        int v = [rj[@"swapDepth"] intValue];
        if (v < 2) v = 2;
        if (v > 4) v = 4;
        [ud setInteger:v forKey:@"px.swapDepth"];
    }
    // 6214: Klarheits-Stufe, live einstellbar (Staerke in Prozent, Schwelle,
    // Kantengrenze, Radius in Quellpixeln).
    // 6216: eigener EWA-Kernel
    // 6219: Entkoernung in ruhigen Flaechen
    if (rj[@"denoiseFlat"] != nil) {
        float v = [rj[@"denoiseFlat"] floatValue];
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        [ud setFloat:v forKey:@"px.denoiseFlat"];
    }
    if (rj[@"denoiseLo"] != nil) [ud setFloat:[rj[@"denoiseLo"] floatValue] forKey:@"px.denoiseLo"];
    if (rj[@"denoiseHi"] != nil) [ud setFloat:[rj[@"denoiseHi"] floatValue] forKey:@"px.denoiseHi"];
    // 6217: Clamp-Schaerfung
    if (rj[@"clampMode"] != nil) [ud setBool:[rj[@"clampMode"] boolValue] forKey:@"px.clampMode"];
    if (rj[@"clampAmount"] != nil) {
        float v = [rj[@"clampAmount"] floatValue];
        if (v < 0.0f) v = 0.0f;
        if (v > 2.0f) v = 2.0f;
        [ud setFloat:v forKey:@"px.clampAmount"];
    }
    if (rj[@"filterCustom"] != nil) [ud setBool:[rj[@"filterCustom"] boolValue] forKey:@"px.filterCustom"];
    if (rj[@"filterBlur"] != nil) [ud setFloat:[rj[@"filterBlur"] floatValue] forKey:@"px.filterBlur"];
    if (rj[@"filterRadius"] != nil) [ud setFloat:[rj[@"filterRadius"] floatValue] forKey:@"px.filterRadius"];
    if (rj[@"filterAntiring"] != nil) [ud setFloat:[rj[@"filterAntiring"] floatValue] forKey:@"px.filterAntiring"];
    if (rj[@"filterClamp"] != nil) [ud setFloat:[rj[@"filterClamp"] floatValue] forKey:@"px.filterClamp"];
    if (rj[@"clarity"] != nil) {
        float v = [rj[@"clarity"] floatValue] / 100.0f;
        if (v < 0.0f) v = 0.0f;
        if (v > 1.5f) v = 1.5f;
        [ud setFloat:v forKey:@"px.clarity"];
    }
    if (rj[@"clarityT"] != nil) {
        float v = [rj[@"clarityT"] floatValue];
        if (v < 0.0005f) v = 0.0005f;
        [ud setFloat:v forKey:@"px.clarityT"];
    }
    if (rj[@"clarityE"] != nil) {
        float v = [rj[@"clarityE"] floatValue];
        if (v < 0.02f) v = 0.02f;
        [ud setFloat:v forKey:@"px.clarityE"];
    }
    if (rj[@"clarityGrid"] != nil) {
        int v = [rj[@"clarityGrid"] intValue];
        if (v != 5) v = 3;
        [ud setInteger:v forKey:@"px.clarityGrid"];
    }
    if (rj[@"clarityR"] != nil) {
        int v = [rj[@"clarityR"] intValue];
        if (v < 3) v = 3;
        if (v > 31) v = 31;
        [ud setInteger:v forKey:@"px.clarityR"];
    }
    if (rj[@"inputHz"] != nil) {
        int v = [rj[@"inputHz"] intValue];
        if (v < 60) v = 60;
        if (v > 240) v = 240;
        [ud setInteger:v forKey:@"px.inputHz"];
    }
    // 6211: the two opt-in image stages, independent of each other.
    if (rj[@"deband"] != nil) [ud setInteger:[rj[@"deband"] integerValue]
                                      forKey:@"px.debandStage"];
    if (rj[@"debandStrength"] != nil) [ud setFloat:[rj[@"debandStrength"] floatValue]
                                            forKey:@"px.debandStrength"];
    // 6187: prCAS/prDetail are also written to defaults so they can be set
    // remotely without the key having to stay in remote.json.
    if (rj[@"prCAS"] != nil) {
        prCAS = [rj[@"prCAS"] floatValue];
        [ud setFloat:prCAS forKey:@"px.prCAS"];
    }
    if (rj[@"prDetail"] != nil) {
        prDetail = [rj[@"prDetail"] floatValue];
        [ud setFloat:prDetail forKey:@"px.prDetail"];
    }
    // 6190: the FSR1 and custom hooks are the last two that can run at all;
    // they are worth ~1 ms at 1080p, which decides whether 120 Hz fits.
    if (rj[@"fsr1"] != nil) {
        mode = [rj[@"fsr1"] integerValue];
        [ud setInteger:mode forKey:@"px.fsr1"];
    }
    if (rj[@"customShader"] != nil) {
        BOOL on = [rj[@"customShader"] boolValue];
        [ud setBool:on forKey:@"px.customShader"];
        customOn = on;
    }
    if (rj[@"photoreal"] != nil) {
        [ud setBool:photorealOn forKey:@"px.photoreal"];
    }
    // 6177: 0 = EWA lanczossharp, 1 = EWA lanczos4sharpest (sharper, ~5-7 ms).
    if (rj[@"ewaSharp"] != nil) [ud setInteger:[rj[@"ewaSharp"] integerValue]
                                        forKey:@"px.ewaSharp"];
    // 6178: throw the stored stick centre away and learn it again.
    if (rj[@"stickRecal"] != nil) [ud setInteger:[rj[@"stickRecal"] integerValue]
                                          forKey:@"px.stickRecal"];
                if (rj[@"shot"] != nil) {
                    BOOL s = [rj[@"shot"] boolValue];
                    if (s && !g_pLastShotReq) g_pWantShot = YES;
                    g_pLastShotReq = s;
                }
                // 6181: burst capture for motion analysis.
                if (rj[@"rec"] != nil) {
                    g_pRecLeft = [rj[@"rec"] intValue];
                    g_pRecTick = 0;
                    if (rj[@"recEvery"] != nil) {
                        g_pRecEvery = [rj[@"recEvery"] intValue];
                        if (g_pRecEvery < 1) g_pRecEvery = 1;
                    }
                    os_log(g_vdec_log, "[Record] %d frames, every %d",
                           g_pRecLeft, g_pRecEvery);
                }
            }
        }
    }
    float hdrPeak = [ud objectForKey:@"px.hdrPeak"] ? [ud floatForKey:@"px.hdrPeak"] : 1000.0f;
    if (hdrPeak < 100.0f) hdrPeak = 1000.0f;
    // 6175: both are cheap, live, and read on every update (not only when the
    // renderer rebuilds a hook), so they can be A/B'd from remote.json without
    // touching the game.
    g_pCasAmount = [ud objectForKey:@"px.cas"] ? [ud floatForKey:@"px.cas"] : 0.25f;
    if (g_pCasAmount < 0.0f) g_pCasAmount = 0.0f;
    if (g_pCasAmount > 1.0f) g_pCasAmount = 1.0f;
    PXFG_SetSnapFallback([ud objectForKey:@"px.fgFallback"]
                         ? (int)[ud integerForKey:@"px.fgFallback"] : 1);
    NSInteger preset = [ud objectForKey:@"px.renderingPreset"] ? [ud integerForKey:@"px.renderingPreset"] : 1;

    BOOL changed = (mode != g_pLastFsrMode) ||
                   (ewaSharp != g_pLastEwaSharp) ||
                   (fabsf(([ud objectForKey:@"px.denoiseFlat"] ? [ud floatForKey:@"px.denoiseFlat"] : 0.0f) - g_pLastDnAmt) > 0.005f) ||
                   (([ud objectForKey:@"px.clampMode"] ? (int)[ud boolForKey:@"px.clampMode"] : 0) != g_pLastClampMode) ||
                   (fabsf(([ud objectForKey:@"px.clampAmount"] ? [ud floatForKey:@"px.clampAmount"] : 0.6f) - g_pLastClampAmt) > 0.005f) ||
                   (([ud objectForKey:@"px.filterCustom"] ? (int)[ud boolForKey:@"px.filterCustom"] : 0) != g_pLastFilterCustom) ||
                   (fabsf(([ud objectForKey:@"px.filterBlur"] ? [ud floatForKey:@"px.filterBlur"] : 0.88f) - g_pLastFilterBlur) > 0.005f) ||
                   (fabsf(([ud objectForKey:@"px.filterRadius"] ? [ud floatForKey:@"px.filterRadius"] : 3.2f) - g_pLastFilterRadius) > 0.005f) ||
                   (fabsf(([ud objectForKey:@"px.filterAntiring"] ? [ud floatForKey:@"px.filterAntiring"] : 0.0f) - g_pLastFilterAntiring) > 0.005f) ||
                   (fabsf(g_pCasAmount - g_pLastCasSeen) > 0.01f) ||
                   ((int)[ud integerForKey:@"px.debandStage"] != g_pLastDebandStage) ||
                   // 6214: Klarheits-Stufe muss das Parameter-Update ausloesen
                   (fabsf(([ud objectForKey:@"px.clarity"] ? [ud floatForKey:@"px.clarity"] : 0.0f) - g_pLastClarity) > 0.005f) ||
                   (fabsf(([ud objectForKey:@"px.clarityT"] ? [ud floatForKey:@"px.clarityT"] : 0.010f) - g_pLastClarityT) > 0.0005f) ||
                   (fabsf(([ud objectForKey:@"px.clarityE"] ? [ud floatForKey:@"px.clarityE"] : 0.18f) - g_pLastClarityE) > 0.005f) ||
                   (([ud objectForKey:@"px.clarityR"] ? (int)[ud integerForKey:@"px.clarityR"] : 9) != g_pLastClarityR) ||
                   (([ud objectForKey:@"px.clarityGrid"] ? (int)[ud integerForKey:@"px.clarityGrid"] : 3) != g_pLastClarityGrid) ||
                   (sharp > g_pLastFsrSharp + 0.0001f) ||
                   (sharp < g_pLastFsrSharp - 0.0001f) ||
                   (debandOn != g_pLastDeband) ||
                   (aaOn != g_pLastAA) ||
                   (photorealOn != g_pLastPhotoreal) ||
                   (prCAS != g_pLastPrCAS) ||
                   (prGrain != g_pLastPrGrain) ||
                   (prDetail != g_pLastPrDetail) ||
                   (prDeband != g_pLastPrDeband) ||
                   (metalFX != g_pLastMetalFX) ||
                   (preset != g_pLastPreset) ||
                   (fabsf(hdrPeak - g_pLastHdrPeak) > 0.5f) ||
                   (customHash != g_pLastCustomHash);
    if (!changed) return;

    if (g_pFsrHook) {
        pl_gpu_finish(g_pVk->gpu);
        pl_mpv_user_shader_destroy(&g_pFsrHook);
        g_pFsrHook = NULL;
    }
    if (g_pCustomHook) {
        pl_gpu_finish(g_pVk->gpu);
        pl_mpv_user_shader_destroy(&g_pCustomHook);
        g_pCustomHook = NULL;
    }
    g_pNumHooks = 0;
    // 6131: ------------------------------------------------------------------
    // DISABLED: every hook that changed the picture.
    //   photoreal shader = CAS + saturation + contrast + gamma + lift + teal
    //                     + detail + grain + .cube LUT
    //   FSR1            = sharpening upscaler
    //   custom shader   = user hook (CAS / sharpen / grain / imported hook)
    // libplacebo now renders the stream untouched; MetalFX only upscales.
    // 6166: photoreal grade re-enabled: CAS + saturation + contrast + gamma
    // + temp + lift + teal + detail + grain + optional .cube LUT.
    if (photorealOn) {
        // 6219: Entkoernung vor der Schaerfung (eigener Hook, zuerst in der Kette)
        float dnAmt = [ud objectForKey:@"px.denoiseFlat"] ? [ud floatForKey:@"px.denoiseFlat"] : 0.0f;
        float dnLo = [ud objectForKey:@"px.denoiseLo"] ? [ud floatForKey:@"px.denoiseLo"] : 0.002f;
        float dnHi = [ud objectForKey:@"px.denoiseHi"] ? [ud floatForKey:@"px.denoiseHi"] : 0.010f;
        if (dnAmt < 0.0f) dnAmt = 0.0f;
        if (dnAmt > 1.0f) dnAmt = 1.0f;
        if (g_pDenoiseHook) {
            pl_gpu_finish(g_pVk->gpu);
            pl_mpv_user_shader_destroy(&g_pDenoiseHook);
            g_pDenoiseHook = NULL;
        }
        if (dnAmt > 0.005f) {
            NSString *ds = [NSString stringWithUTF8String:px_denoise_shader];
            ds = [ds stringByReplacingOccurrencesOfString:@"{{AMT}}"
                    withString:[NSString stringWithFormat:@"%g", dnAmt]];
            ds = [ds stringByReplacingOccurrencesOfString:@"{{LO}}"
                    withString:[NSString stringWithFormat:@"%g", dnLo]];
            ds = [ds stringByReplacingOccurrencesOfString:@"{{HI}}"
                    withString:[NSString stringWithFormat:@"%g", dnHi]];
            g_pDenoiseHook = (struct pl_hook *)pl_mpv_user_shader_parse(g_pVk->gpu, ds.UTF8String,
                                                                       strlen(ds.UTF8String));
            os_log(g_vdec_log, "[Placebo] flat denoise amt=%.2f -> %{public}s",
                   dnAmt, g_pDenoiseHook ? "ok" : "parse failed");
            if (g_pDenoiseHook && g_pNumHooks < 3) g_pHooks[g_pNumHooks++] = g_pDenoiseHook;
        }
        g_pLastDnAmt = dnAmt;

        // 6217: Clamp-Schaerfung statt CAS/Photoreal, wenn px.clampMode = 1.
        BOOL clampOn = [ud objectForKey:@"px.clampMode"] ? [ud boolForKey:@"px.clampMode"] : NO;
        float clampAmt = [ud objectForKey:@"px.clampAmount"] ? [ud floatForKey:@"px.clampAmount"] : 0.6f;
        if (clampAmt < 0.0f) clampAmt = 0.0f;
        if (clampAmt > 2.0f) clampAmt = 2.0f;
        if (g_pClampHook) {
            pl_gpu_finish(g_pVk->gpu);
            pl_mpv_user_shader_destroy(&g_pClampHook);
            g_pClampHook = NULL;
        }
        if (clampOn && clampAmt > 0.005f) {
            NSString *cs = [NSString stringWithUTF8String:px_clamp_shader];
            cs = [cs stringByReplacingOccurrencesOfString:@"{{AMT}}"
                    withString:[NSString stringWithFormat:@"%g", clampAmt]];
            cs = [cs stringByReplacingOccurrencesOfString:@"{{R}}"
                    withString:@"2.0"];
            g_pClampHook = (struct pl_hook *)pl_mpv_user_shader_parse(g_pVk->gpu, cs.UTF8String,
                                                                      strlen(cs.UTF8String));
            os_log(g_vdec_log, "[Placebo] clamp sharpen amt=%.2f -> %{public}s",
                   clampAmt, g_pClampHook ? "ok" : "parse failed");
            if (g_pClampHook) g_pHooks[g_pNumHooks++] = g_pClampHook;
            g_pFsrEnabled = YES;
        } else {
        // 6106: one hook at MAIN (CAS + grade + LUT). The PREOUTPUT variant was
        // ~8 ms more expensive at full resolution and caused drops.
        NSString *prShader = [NSString stringWithUTF8String:px_photoreal_shader];
        prShader = [prShader stringByReplacingOccurrencesOfString:@"#define PR_CAS 0.30"
                     withString:[NSString stringWithFormat:@"#define PR_CAS %g", prCAS]];
        prShader = [prShader stringByReplacingOccurrencesOfString:@"#define PR_DETAIL 0.0"
                     withString:[NSString stringWithFormat:@"#define PR_DETAIL %g", prDetail]];
        prShader = [prShader stringByReplacingOccurrencesOfString:@"#define PR_GRAIN 0.015"
                     withString:[NSString stringWithFormat:@"#define PR_GRAIN %g", prGrain]];
        if (!g_pFsrHook) {
            g_pFsrHook = pl_mpv_user_shader_parse(g_pVk->gpu, prShader.UTF8String,
                                                  strlen(prShader.UTF8String));
        }
        if (g_pFsrHook) g_pHooks[g_pNumHooks++] = g_pFsrHook;
        g_pFsrEnabled = YES;
        }
    } else {
        g_pFsrEnabled = (mode != 0);
        if (g_pFsrEnabled) {
            NSString *fsrShader = [NSString stringWithUTF8String:px_fsr_shader];
            fsrShader = [fsrShader stringByReplacingOccurrencesOfString:@"#define FSR1_SHARPNESS 0.2"
                                                             withString:[NSString stringWithFormat:@"#define FSR1_SHARPNESS %g", sharp]];
            g_pFsrHook = pl_mpv_user_shader_parse(g_pVk->gpu, fsrShader.UTF8String,
                                                  strlen(fsrShader.UTF8String));
            if (!g_pFsrHook) {
                g_pFsrHook = pl_mpv_user_shader_parse(g_pVk->gpu, px_fsr_shader,
                                                      strlen(px_fsr_shader));
            }
            if (g_pFsrHook) {
                g_pHooks[g_pNumHooks++] = g_pFsrHook;
            }
        }
        // PXPlay custom shader (plSetCustomShaderText): an optional second hook
        // after FSR1, e.g. CAS / adaptive sharpen / film grain / an imported .hook.
        if (customOn && customText.length > 0) {
            g_pCustomHook = pl_mpv_user_shader_parse(g_pVk->gpu, customText.UTF8String,
                                                     strlen(customText.UTF8String));
            if (g_pCustomHook) {
                if (g_pNumHooks < 3) g_pHooks[g_pNumHooks++] = g_pCustomHook;
                os_log(g_vdec_log, "[Placebo] PXPlay custom shader loaded (%lu chars)",
                       (unsigned long)customText.length);
            } else {
                os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                                 "[Placebo] PXPlay custom shader parse failed");
            }
        }
    }

    // 6179: fine sharpening on the OUTPUT (after scaling, in display space) for
    // the EWA path. The MetalFX path sharpens in its blit instead, so without
    // this the sharpness slider did nothing while EWA was active. Amount comes
    // from the same px.cas, so one slider drives both paths. Coring keeps it
    // off the flat areas where the encoder noise lives.
    BOOL ewaPath = !PXMetalFXWanted();
    float fineAmt = ewaPath ? g_pCasAmount : 0.0f;
    if (fabsf(fineAmt - g_pLastFine) > 0.01f) {
        if (g_pFineHook) {
            pl_gpu_finish(g_pVk->gpu);
            pl_mpv_user_shader_destroy(&g_pFineHook);
            g_pFineHook = NULL;
        }
        g_pLastFine = fineAmt;
        if (fineAmt > 0.005f) {
            NSString *fine = [NSString stringWithUTF8String:px_fine_shader];
            fine = [fine stringByReplacingOccurrencesOfString:@"#define PF_AMT 0.0"
                    withString:[NSString stringWithFormat:@"#define PF_AMT %g",
                                fineAmt * 0.9f]];
            fine = [fine stringByReplacingOccurrencesOfString:@"#define PF_THR 0.0"
                    withString:[NSString stringWithFormat:@"#define PF_THR %g", 0.006f]];
            g_pFineHook = pl_mpv_user_shader_parse(g_pVk->gpu, fine.UTF8String,
                                                   strlen(fine.UTF8String));
            os_log(g_vdec_log, "[Placebo] fine sharpen amt=%.2f -> %{public}s",
                   fineAmt, g_pFineHook ? "ok" : "parse failed");
        }
    }
    // 6214: Klarheits-Stufe. Wird nur gebaut, wenn px.clarity > 0 ist; jede
    // Aenderung an Staerke/Schwelle/Kante/Radius baut sie neu auf.
    float clarityAmt = [ud objectForKey:@"px.clarity"] ? [ud floatForKey:@"px.clarity"] : 0.0f;
    if (clarityAmt < 0.0f) clarityAmt = 0.0f;
    if (clarityAmt > 1.5f) clarityAmt = 1.5f;
    float clarityT = [ud objectForKey:@"px.clarityT"] ? [ud floatForKey:@"px.clarityT"] : 0.010f;
    float clarityE = [ud objectForKey:@"px.clarityE"] ? [ud floatForKey:@"px.clarityE"] : 0.18f;
    int   clarityR = [ud objectForKey:@"px.clarityR"] ? (int)[ud integerForKey:@"px.clarityR"] : 9;
    int   clarityGrid = [ud objectForKey:@"px.clarityGrid"] ? (int)[ud integerForKey:@"px.clarityGrid"] : 3;
    if (clarityT < 0.0005f) clarityT = 0.0005f;
    if (clarityE < 0.02f) clarityE = 0.02f;
    if (clarityR < 3) clarityR = 3;
    if (clarityR > 31) clarityR = 31;

    BOOL clarityChanged = (fabsf(clarityAmt - g_pLastClarity) > 0.005f) ||
                          (fabsf(clarityT - g_pLastClarityT) > 0.0005f) ||
                          (fabsf(clarityE - g_pLastClarityE) > 0.005f) ||
                          (clarityR != g_pLastClarityR) ||
                          (clarityGrid != g_pLastClarityGrid);
    if (clarityChanged) {
        if (g_pClarityHook) {
            pl_gpu_finish(g_pVk->gpu);
            pl_mpv_user_shader_destroy(&g_pClarityHook);
            g_pClarityHook = NULL;
        }
        g_pLastClarity = clarityAmt;
        g_pLastClarityT = clarityT;
        g_pLastClarityE = clarityE;
        g_pLastClarityR = clarityR;
        g_pLastClarityGrid = clarityGrid;
        if (clarityAmt > 0.005f) {
            // 6215: Abtastgitter zur Laufzeit erzeugen - 3 (9 Punkte) oder 5 (25).
            int grid = [ud objectForKey:@"px.clarityGrid"] ? (int)[ud integerForKey:@"px.clarityGrid"] : 3;
            if (grid != 5) grid = 3;
            int half = (grid - 1) / 2;
            int taps = grid * grid;
            float stepDiv = (grid == 5) ? 2.0f : 1.0f;
            NSMutableString *samples = [NSMutableString string];
            [samples appendFormat:@"    for (int y = -%d; y <= %d; ++y) {\n", half, half];
            [samples appendString:@"        for (int x = -" ];
            [samples appendFormat:@"%d; x <= %d; ++x) {\n", half, half];
            [samples appendString:@"            vec2 off = vec2(float(x), float(y)) * CL_STEP * HOOKED_pt;\n"];
            [samples appendString:@"            sum += dot(HOOKED_texOff(off).rgb, cl_luma);\n"];
            [samples appendString:@"        }\n    }\n"];

            NSString *cl = [NSString stringWithUTF8String:px_clarity_shader];
            cl = [cl stringByReplacingOccurrencesOfString:@"{{SAMPLES}}" withString:samples];
            cl = [cl stringByReplacingOccurrencesOfString:@"{{NORM}}"
                    withString:[NSString stringWithFormat:@"%g", 1.0f / (float)taps]];
            cl = [cl stringByReplacingOccurrencesOfString:@"{{AMT}}"
                    withString:[NSString stringWithFormat:@"%g", clarityAmt]];
            cl = [cl stringByReplacingOccurrencesOfString:@"{{T0}}"
                    withString:[NSString stringWithFormat:@"%g", clarityT]];
            cl = [cl stringByReplacingOccurrencesOfString:@"{{T1}}"
                    withString:[NSString stringWithFormat:@"%g", clarityT * 2.0f]];
            cl = [cl stringByReplacingOccurrencesOfString:@"{{E0}}"
                    withString:[NSString stringWithFormat:@"%g", clarityE]];
            cl = [cl stringByReplacingOccurrencesOfString:@"{{E1}}"
                    withString:[NSString stringWithFormat:@"%g", clarityE * 1.6f]];
            cl = [cl stringByReplacingOccurrencesOfString:@"{{STEP}}"
                    withString:[NSString stringWithFormat:@"%g", (float)clarityR / stepDiv]];
            g_pClarityHook = pl_mpv_user_shader_parse(g_pVk->gpu, cl.UTF8String,
                                                      strlen(cl.UTF8String));
            os_log(g_vdec_log, "[Placebo] clarity amt=%.2f t=%.4f e=%.3f r=%d -> %{public}s",
                   clarityAmt, clarityT, clarityE, clarityR,
                   g_pClarityHook ? "ok" : "parse failed");
        }
    }
    if (g_pClarityHook && g_pNumHooks < 4) g_pHooks[g_pNumHooks++] = g_pClarityHook;

    if (g_pFineHook && g_pNumHooks < 3) g_pHooks[g_pNumHooks++] = g_pFineHook;

    // 6054 renderer exactly: libplacebo's high-quality defaults unchanged,
    // plus only the FSR / custom user-shader hooks. No custom color map, no
    // contrast recovery, no live peak detect, no deband. The only live HDR
    // control is the PQ output target: the 6054 path was fixed at 1000 nits,
    // which is also the default here, but the Display-Peak stepper can now
    // lower/raise it without restarting the stream.
    g_pRenderParams = pl_render_high_quality_params;
    // Kein Tone-Mapping, kein Gamut-Mapping: out-of-range wird nur geklippt.
    // pl_tone_map_clip ist laut libplacebo "performs no tone-mapping".
    g_pHdrMapParams = pl_color_map_default_params;
    g_pHdrMapParams.tone_mapping_function = &pl_tone_map_clip;
    g_pHdrMapParams.gamut_mapping = &pl_gamut_map_clip;
    g_pHdrMapParams.contrast_recovery = 0.0f;
    g_pHdrMapParams.mastering_clip = 0.0f;
    g_pHdrMapParams.film_strength = 0.0f;
    g_pRenderParams.color_map_params = &g_pHdrMapParams;
    // 6177/6191: EWA filter, live. Measured on the device: ewa_lanczossharp
    // costs ~16 ms at 2732x1536, which rules out 120 Hz. The cheaper kernels
    // below are the candidates for quality at 120 fps; px.ewaSharp picks one:
    //   0 = lanczossharp (default), 1 = lanczos4sharpest, 2 = robidouxsharp,
    //   3 = robidoux, 4 = bilinear (cheapest, only for measurement)
    // 6216: optionaler eigener Kernel. Wird nur gebaut, wenn px.filterCustom = 1;
    // dann ersetzt er die Auswahl darunter.
    BOOL filterCustom = [ud objectForKey:@"px.filterCustom"] ? [ud boolForKey:@"px.filterCustom"] : NO;
    float filterBlur = [ud objectForKey:@"px.filterBlur"] ? [ud floatForKey:@"px.filterBlur"] : 0.88f;
    float filterRadius = [ud objectForKey:@"px.filterRadius"] ? [ud floatForKey:@"px.filterRadius"] : 3.2f;
    float filterAntiring = [ud objectForKey:@"px.filterAntiring"] ? [ud floatForKey:@"px.filterAntiring"] : 0.0f;
    float filterClamp = [ud objectForKey:@"px.filterClamp"] ? [ud floatForKey:@"px.filterClamp"] : 0.0f;
    if (filterBlur < 0.5f) filterBlur = 0.5f;
    if (filterBlur > 1.5f) filterBlur = 1.5f;
    if (filterRadius < 2.0f) filterRadius = 2.0f;
    if (filterRadius > 4.0f) filterRadius = 4.0f;
    if (filterAntiring < 0.0f) filterAntiring = 0.0f;
    if (filterAntiring > 1.0f) filterAntiring = 1.0f;
    if (filterClamp < 0.0f) filterClamp = 0.0f;
    if (filterClamp > 1.0f) filterClamp = 1.0f;

    BOOL filterChanged = ((int)filterCustom != g_pLastFilterCustom) ||
                         (fabsf(filterBlur - g_pLastFilterBlur) > 0.005f) ||
                         (fabsf(filterRadius - g_pLastFilterRadius) > 0.005f) ||
                         (fabsf(filterAntiring - g_pLastFilterAntiring) > 0.005f) ||
                         (fabsf(filterClamp - g_pLastFilterClamp) > 0.005f);
    if (filterChanged) {
        g_pCustomFilterBuilt = false;
        if (filterCustom) {
            g_pCustomFilter = pl_filter_ewa_lanczossharp;
            g_pCustomFilter.name = "px-custom";
            g_pCustomFilter.description = "EWA Lanczos (eigene Koeffizienten)";
            g_pCustomFilter.radius = filterRadius;
            g_pCustomFilter.blur = filterBlur;
            g_pCustomFilter.antiring = filterAntiring;
            g_pCustomFilter.clamp = filterClamp;
            g_pCustomFilter.polar = true;
            g_pCustomFilterBuilt = true;
            os_log(g_vdec_log, "[Placebo] custom filter blur=%.2f radius=%.2f antiring=%.2f",
                   filterBlur, filterRadius, filterAntiring);
        }
        g_pLastFilterCustom = (int)filterCustom;
        g_pLastFilterBlur = filterBlur;
        g_pLastFilterRadius = filterRadius;
        g_pLastFilterAntiring = filterAntiring;
        g_pLastFilterClamp = filterClamp;
    }

    switch ([ud integerForKey:@"px.ewaSharp"]) {
    case 1:  g_pRenderParams.upscaler = &pl_filter_ewa_lanczos4sharpest; break;
    case 2:  g_pRenderParams.upscaler = &pl_filter_ewa_robidouxsharp; break;
    case 3:  g_pRenderParams.upscaler = &pl_filter_ewa_robidoux; break;
    case 4:  g_pRenderParams.upscaler = &pl_filter_bilinear; break;
    default: g_pRenderParams.upscaler = &pl_filter_ewa_lanczossharp; break;
    }
    if (g_pCustomFilterBuilt) g_pRenderParams.upscaler = &g_pCustomFilter;
    // 6131: deband disabled - it is our own processing on top of the stream.
    // To restore: delete the /* and */ lines below.
    /*
    // 6111 (C): edge-aware deband. Removes the banding that shows up in hazy
    // skies, fog and water gradients after SDR tone mapping. Cheap.
    g_pDebandParams = pl_deband_default_params;
    if (prDeband < 0.0f) prDeband = 0.0f;
    if (prDeband > 1.0f) prDeband = 1.0f;
    g_pDebandParams.threshold *= prDeband;
    g_pDebandParams.grain *= prDeband;
    g_pRenderParams.deband_params = (prDeband > 0.01f) ? &g_pDebandParams : NULL;
    */
    g_pRenderParams.deband_params = NULL;
    // 6174: px.hdr10 entscheidet jetzt beide Wege, nicht nur den HDR-Fall.
    //  - AN  (HDR10/PQ): reines PQ-Passthrough an einen 10-bit-EDR-Layer. Kein
    //    Colour-Map, kein Peak-Detect, kein Dither, kein Deband.
    //  - AUS (SDR): der Stream wird als BT.709/H.265 angefordert (StreamSession)
    //    und die GPU macht nur die Matrix nach sRGB. Kommt trotzdem ein PQ-Frame
    //    an (Codec-Aushandlung fehlgeschlagen, oder px.hdr10 mitten in der
    //    Session umgeschaltet), tone-mappt der Spline-Mapper HDR->SDR statt das
    //    PQ-Bild unverändert als sRGB zu zeigen (das war milchig/ausgewaschen).
    // Dither bleibt fuer 8-bit SDR an (gegen Banding), fuer 10-bit HDR aus.
    BOOL hdrOut = [[NSUserDefaults standardUserDefaults] boolForKey:@"px.hdr10"];
    // Kein Tone-Mapping in irgendeinem Fall: Clip-Parameter gelten immer.
    g_pRenderParams.color_map_params = &g_pHdrMapParams;
    g_pRenderParams.peak_detect_params = NULL;
    // SDR behaelt das Dither aus pl_render_high_quality_params (8-bit-Ausgabe);
    // fuer 10-bit HDR ist es aus.
    if (hdrOut) g_pRenderParams.dither_params = NULL;
    g_pRenderParams.deband_params = NULL;
    g_pRenderParams.sigmoid_params = NULL;
    // 6211: the two opt-in stages. Separate calls, separate prefs - if either is
    // off (default) the pointer stays NULL exactly as before.
    PXConfigureDebandStage();
    if (g_pNumHooks) {
        g_pRenderParams.hooks = g_pHooks;
        g_pRenderParams.num_hooks = g_pNumHooks;
    } else {
        g_pRenderParams.hooks = NULL;
        g_pRenderParams.num_hooks = 0;
    }
    g_pLastFsrMode = mode;
    g_pLastEwaSharp = ewaSharp;
    g_pLastClampMode = [ud objectForKey:@"px.clampMode"] ? (int)[ud boolForKey:@"px.clampMode"] : 0;
    g_pLastClampAmt = [ud objectForKey:@"px.clampAmount"] ? [ud floatForKey:@"px.clampAmount"] : 0.6f;
    g_pLastDebandStage = (int)[ud integerForKey:@"px.debandStage"];
    g_pLastCasSeen = g_pCasAmount;
    g_pLastFsrSharp = sharp;
    g_pLastPreset = preset;
    g_pLastDeband = debandOn;
    g_pLastAA = aaOn;
    g_pLastPhotoreal = photorealOn;
    g_pLastPrCAS = prCAS;
    g_pLastPrGrain = prGrain;
    g_pLastPrDetail = prDetail;
    g_pLastPrDeband = prDeband;
    g_pLastMetalFX = metalFX;
    g_pLastHdrPeak = hdrPeak;
    g_pLastCustomHash = customHash;
    [ud setInteger:(g_pFsrHook ? 1 : 0) forKey:@"px.fsrHook"];
    [ud setInteger:(g_pCustomHook ? 1 : 0) forKey:@"px.customShaderHook"];
    [ud setInteger:g_pNumHooks forKey:@"px.fsrHooks"];
    [ud setBool:metalFX forKey:@"px.metalFXWanted"];
    // px.metalFXActive is owned by the presenter: it flips to 1 only once a
    // frame actually went through MetalFX; turning MetalFX off resets it.
    if (!metalFX) [ud setInteger:0 forKey:@"px.metalFXActive"];
    os_log(g_vdec_log, "[Placebo] live update: fsr=%ld sharp=%.2f custom=%d hooks=%d",
           (long)mode, sharp, (g_pCustomHook ? 1 : 0), g_pNumHooks);
}

// PXPlay FramePacingHandler model: a one-frame render queue pulled by the
// display link at the display refresh, instead of presenting every decoded
// frame immediately (which jitters with network decode timing).
// 6080: small jitter buffer instead of a single "latest frame" slot. The
// remote-play decoder delivers frames in pairs (2 per ~33 ms); with one slot
// the pacer dropped one of every pair (6079 measured 120 presented / 116
// replaced / 116 noFrame per window). Presenting the oldest of up to three
// slots on consecutive ticks keeps every frame and absorbs network jitter,
// without touching the renderer or the image.
#define PX_PACE_CAP 6
// 6136: the queue depth is no longer fixed at 3. px.bufferedFrames ("Gepufferte
// Videobilder") was a dead UI setting - it is now the real depth:
//   0 = Wenige (3, the old fixed value), 1 = Mittel (4), 2 = Viele (6).
// Ticks drain at the display rate (120/s) while frames arrive at 60/s, so the
// depth only grows when the renderer stalls; a deeper queue keeps those frames
// instead of dropping them, and costs no latency in steady state.
static int PXPaceCap(void) {
    NSInteger v = [[NSUserDefaults standardUserDefaults] integerForKey:@"px.bufferedFrames"];
    static const int caps[3] = {3, 4, 6};
    if (v < 0) v = 0;
    if (v > 2) v = 2;
    return caps[v];
}
static CVPixelBufferRef g_pPaceQueue[PX_PACE_CAP];
static int g_pPaceHead = 0;
static int g_pPaceCount = 0;
static dispatch_semaphore_t g_pPaceSem;

// 6079 frame-pacing diagnostics. Read-only counters; they do not change the
// renderer or the image. They separate stream/decode drops from renderer/gpu
// misses so the cause can be fixed without downgrading quality.
// 6207: which presentation path actually runs, and whether the
// display layer's queue is the thing that grows.
static uint64_t g_pAvEnq, g_pAvDrop, g_pSecAvEnq, g_pSecAvDrop, g_pSecLastAvEnq, g_pSecLastAvDrop;
static uint64_t g_pDupSkip, g_pSecLastDupSkip; // 6407
static CVPixelBufferRef g_pLastOutPB; // 6407
static uint8_t g_dupPrev[48*27]; static BOOL g_dupPrevValid; static int g_dupPrevW, g_dupPrevH; // 6407
static float g_dupLastMean, g_dupLastFrac; // 6408 Diagnose
static float g_dupShiftMean; // 6434 Diagnose GM-versetzt
static __weak AVSampleBufferDisplayLayer *g_pAvLayer; // 6409 Pacer-Ziel
static CMTimebaseRef g_pTb6465 = NULL; static __weak AVSampleBufferDisplayLayer *g_pTbLayer6465 = nil; // 6465 Zeitbasis (Host-Clock), ein Sample je Unique-Frame
static float g_tbLeadApplied6501 = -1.0f; static double g_dbgLeadMs6501 = 100.0, g_dbgTbRel6501 = 0.0; // 6501 Zeitbasis-Vorlauf
static double g_dbgPts6465 = 0, g_dbgTb6465 = 0, g_dbgDiff6465 = 0, g_dbgRate6465 = 0, g_dbgEff6465 = 0; static int g_dbgStat6465 = -1; static uint64_t g_dbgNotReadyR6465 = 0; static uint64_t g_dbgFut6471 = 0; static uint64_t g_dbgLate6465 = 0, g_dbgNotReady6465 = 0; // 6465 Debug
static CMTime g_lastEnqPts6466; static BOOL g_lastEnqPts6466Valid = NO; static uint64_t g_dbgDupPts6466 = 0; // 6466 idempotenter Enqueue + Zaehler
static uint64_t g_dbgFmtFail6467 = 0, g_dbgSbufFail6467 = 0, g_dbgTbFail6467 = 0, g_dbgAncFail6467 = 0; // 6467 Exit-Zaehler
// 6473 HDR-Diagnose: Quell-Metadaten (FormatDescription-Extensions + Pixelbuffer-Attachments) + EDR-Telemetrie
static NSString *g_srcMeta6473 = @"";
static double g_edrPot6473 = -1, g_edrCur6473 = -1, g_bright6473 = -1;
static uint64_t g_pDec6473 = 0, g_pSecLastDec6473 = 0, g_pSecLastFsDrop6473 = 0;
// 6474 Diagnose: pristine f0-f2, Output-Metadaten, Dup-/Non-Dup-Verteilung, Unique-Mailbox-Buchhaltung, Fenster-Screen
static NSMutableString *g_srcMetaInit6473 = nil;
static NSString *g_outMeta6474 = @"";
static uint64_t g_dCnt6474 = 0, g_uCnt6474 = 0, g_strictCnt6474 = 0;
static double g_dSumMean6474 = 0, g_dSumFrac6474 = 0, g_dSumShift6474 = 0, g_dMaxMean6474 = 0, g_dMaxFrac6474 = 0;
static double g_uSumMean6474 = 0, g_uSumFrac6474 = 0, g_uSumShift6474 = 0, g_uMinMean6474 = 1e9, g_uMinFrac6474 = 1e9;
static float g_dupShiftPx6474 = 0;
static uint64_t g_pUniqOffer6474 = 0, g_pUniqProc6474 = 0, g_pUniqRepl6474 = 0, g_pDupOffer6474 = 0, g_pDupRepl6474 = 0;
static uint64_t g_pSecLastUniqOffer6474 = 0, g_pSecLastUniqProc6474 = 0, g_pSecLastUniqRepl6474 = 0, g_pSecLastDupOffer6474 = 0, g_pSecLastDupRepl6474 = 0, g_pSecLastStrict6474 = 0;
static double g_scrPot6474 = -1, g_scrCur6474 = -1; static int g_refMode6474 = -1, g_layerReady6474 = -1, g_layerTb6474 = -1; static NSString *g_layerGrav6474 = @"";
// 6474 HEVC SPS VUI (Bitstream-Wahrheit)
static int g_vui6474OK = 0, g_vuiSigType6474 = -1, g_vuiRange6474 = -1, g_vuiColDesc6474 = -1, g_vuiPrim6474 = -1, g_vuiXfer6474 = -1, g_vuiMat6474 = -1;
static int g_spsW6474 = 0, g_spsH6474 = 0, g_spsBit6474 = 0, g_spsId6474 = -1, g_spsChg6474 = 0, g_codec2656474 = 0;
static NSString *g_spsHex6474 = @"", *g_spsPrevHex6474 = @"";
// A64.7c: Strom-Diagnose (nur Metadaten, pref px.streamDiag Default AUS, kein Bild-/Bitstream-Export)
static uint64_t g_sdFrames = 0, g_sdBytes = 0, g_sdKey = 0, g_sdLost = 0, g_sdOutFrames = 0, g_sdPtsNonMono = 0;
static double g_sdFirst = 0, g_sdLast = 0, g_sdFirstPts = 0, g_sdLastPts = 0, g_sdMinPts = 0, g_sdMaxPts = 0;
static uint64_t g_sdGopLast = 0, g_sdGopN = 0, g_sdGopSum = 0, g_sdGopMin = 0, g_sdGopMax = 0;
#define PXSD_WIN 512
static uint64_t g_sdWinBytes[PXSD_WIN]; static uint32_t g_sdWinN = 0;
static inline BOOL PXStreamDiagOn(void) { return [[NSUserDefaults standardUserDefaults] boolForKey:@"px.streamDiag"]; }
static void PXStreamDiagPacket(size_t bytes, BOOL key, int32_t lost) {
    if (!PXStreamDiagOn()) return;
    double now = CACurrentMediaTime();
    if (g_sdFrames == 0) { g_sdFirst = now; g_sdGopLast = 0; }
    if (lost > 0) g_sdLost += (uint64_t)lost;
    g_sdFrames++; g_sdBytes += (uint64_t)bytes; g_sdLast = now;
    uint32_t sec = (uint32_t)(now - g_sdFirst);
    if (g_sdWinN == 0 || (uint32_t)((g_sdWinBytes[g_sdWinN-1] >> 56) & 0xFFu) != sec) { // obere 8 Bit = Sekundenindex (Bytes/Frame < 2^56)
        if (g_sdWinN < PXSD_WIN) { g_sdWinBytes[g_sdWinN] = ((uint64_t)(sec & 0xFFu) << 56); g_sdWinN++; }
    }
    if (g_sdWinN > 0 && (uint32_t)((g_sdWinBytes[g_sdWinN-1] >> 56) & 0xFFu) == sec) g_sdWinBytes[g_sdWinN-1] += (uint64_t)bytes;
    if (key) { g_sdKey++; if (g_sdGopLast > 0) { uint64_t g = g_sdFrames - g_sdGopLast; if (g_sdGopN == 0 || g < g_sdGopMin) g_sdGopMin = g; if (g > g_sdGopMax) g_sdGopMax = g; g_sdGopSum += g; g_sdGopN++; } g_sdGopLast = g_sdFrames; }
}
static void PXStreamDiagOutPts(CMTime pts) {
    if (!PXStreamDiagOn()) return;
    double p = CMTIME_IS_NUMERIC(pts) ? CMTimeGetSeconds(pts) : 0.0;
    if (!isfinite(p) || p <= 0.0) return;
    if (g_sdOutFrames == 0) { g_sdFirstPts = g_sdMinPts = g_sdMaxPts = p; }
    else { if (p < g_sdLastPts) g_sdPtsNonMono++; if (p < g_sdMinPts) g_sdMinPts = p; if (p > g_sdMaxPts) g_sdMaxPts = p; }
    g_sdLastPts = p; g_sdOutFrames++;
}
static double PXSDByteWindow(uint64_t v) { return (double)(v & 0x00FFFFFFFFFFFFFFULL) * 8.0 / 1e6; }
static NSDictionary *PXStreamDiagSnapshot(void) {
    if (!PXStreamDiagOn() || g_sdFrames == 0) return @{@"enabled": @(PXStreamDiagOn()), @"frames": @(0)};
    double dur = g_sdLast - g_sdFirst; if (dur < 0.001) dur = 0.001;
    double avg = (double)g_sdBytes * 8.0 / dur / 1e6;
    double p95 = 0.0;
    if (g_sdWinN > 0) {
        double vals[PXSD_WIN];
        for (uint32_t i = 0; i < g_sdWinN; i++) vals[i] = PXSDByteWindow(g_sdWinBytes[i]);
        for (uint32_t i = 1; i < g_sdWinN; i++) { double x = vals[i]; int j = (int)i - 1; while (j >= 0 && vals[j] > x) { vals[j+1] = vals[j]; j--; } vals[j+1] = x; }
        uint32_t k = (uint32_t)(0.95 * (double)(g_sdWinN - 1) + 0.5); if (k >= g_sdWinN) k = g_sdWinN - 1; p95 = vals[k];
    }
    double ptsSpan = (g_sdOutFrames > 1) ? (g_sdMaxPts - g_sdMinPts) : 0.0;
    return @{@"enabled": @YES, @"frames": @(g_sdFrames), @"bytes": @(g_sdBytes), @"durationSec": @(dur),
             @"avgBitrateMbps": @(avg), @"p95_1sBitrateMbps": @(p95), @"p95Windows": @(g_sdWinN),
             @"keyframes": @(g_sdKey), @"gopAvg": @(g_sdGopN ? (double)g_sdGopSum / (double)g_sdGopN : 0.0),
             @"gopMin": @(g_sdGopN ? g_sdGopMin : 0), @"gopMax": @(g_sdGopN ? g_sdGopMax : 0),
             @"framesLostSum": @(g_sdLost), @"outFrames": @(g_sdOutFrames), @"ptsSpanSec": @(ptsSpan),
             @"ptsNonMonotonic": @(g_sdPtsNonMono), @"ptsSource": @"host-clock (Chiaki-Callback liefert keine Stream-PTS/DTS)",
             @"bytesSemantics": @"Access-Unit-Groesse in feedSample (Annex-B inkl. Parameter-NALs), keine Container-/Netzwerkpakete",
             @"bitrateWindowSemantics": @"1-s-Fenster nach monotoner Host-Ankunftszeit; keine Medien-PTS-Dauer"};
}
// 6475 Duplikat-Reuse-Zustand (vor PXPerfTickSample deklariert)
typedef struct { uint64_t uid; int n; CMTime pts[8]; } PXDupRec6475;
static CVPixelBufferRef g_mboxPB = NULL; static CMTime g_mboxPts; static uint64_t g_mboxNum; static AVSampleBufferDisplayLayer *g_mboxLayer; static uint64_t g_mboxUid6475 = 0; static BOOL g_fsrBusy6431 = NO;
static PXDupRec6475 g_recInflight6475; static PXDupRec6475 g_recPending6475;
static uint64_t g_lastOutUid6475 = 0, g_nextUid6475 = 0, g_ownerUid6475 = 0; static BOOL g_ownerValid6475 = NO;
static BOOL g_prevWasDup6495 = NO; // 6495 Cadence-Pair: vorheriger Frame war Dup
static uint64_t g_pDupReuse6475 = 0, g_pDupQueued6475 = 0, g_pDupDropped6475 = 0, g_pDupOverflow6475 = 0, g_pDupUnmatched6475 = 0;
static uint64_t g_pSecLastDupReuse6475 = 0, g_pSecLastDupQueued6475 = 0, g_pSecLastDupDropped6475 = 0, g_pSecLastDupOverflow6475 = 0, g_pSecLastDupUnmatched6475 = 0;
static uint64_t g_pDupReuseImm6475 = 0, g_pSecLastDupReuseImm6475 = 0; static int g_dupListMax6475w = 0; // 6476
// 6478 Klassifikation v2 + Dropout-Diagnose
static uint16_t g_prev10_6478[48*27]; static uint16_t g_prevHi10_6478[96*54]; static BOOL g_prev10Valid6478 = NO; static int g_prev10W6478 = 0, g_prev10H6478 = 0;
static double g_lastMean8_6478 = 0, g_lastFrac8_6478 = 0, g_lastP95Cell8_6478 = 0;
static int g_lastMaxCell8_6478 = 0, g_lastChangedCells6478 = 0, g_lastCluster6478 = 0, g_lastTileCluster6478 = 0, g_lastHiresMax8_6478 = 0, g_lastHiresCnt6478 = 0, g_lastShiftPxInt6478 = 0;
static uint64_t g_cmpCnt6478 = 0, g_globalOKCnt6478 = 0, g_localRejCnt6478 = 0, g_confCnt6478 = 0, g_uniqByGlobalCnt6478 = 0;
static double g_sumMean8_6478 = 0, g_sumP95_6478 = 0, g_maxMean8_6478 = 0, g_maxP95_6478 = 0, g_maxCell8_6478 = 0, g_sumCluster6478 = 0, g_maxCluster6478 = 0, g_maxTileCluster6478 = 0, g_maxHires6478 = 0, g_maxHiresCnt6478 = 0;
static double g_confMaxMean8_6478 = 0, g_confMaxCluster6478 = 0, g_confMaxTile6478 = 0, g_confMaxHires6478 = 0; static int g_confMaxCell6478 = 0;
static double g_uniqMinCluster6478 = 1e9, g_uniqMinMean8_6478 = 1e9; static int g_uniqMinHires6478 = 1000000;
static uint64_t g_pContUniq6479 = 0, g_pContDup6479 = 0, g_pAuditDeferred6479 = 0, g_pSecLastContUniq6479 = 0, g_pSecLastContDup6479 = 0, g_pSecLastAuditDeferred6479 = 0; static int g_contRunMax6479 = 0; // 6479 Continuity + Audit-Schutz
static CMTime g_contPts6479[16]; static uint8_t g_contKind6479[16]; static int g_contN6479 = 0; // 6479b geordnete Continuity-PTS (werden beim Completion des Inflight-Vorgaengers gedraint)
static NSString *g_pipeY6480 = @""; static NSString *PXSamplePatternGrid6480(CVPixelBufferRef buf, int mode); // 6480 Pipeline-Muster-Diagnose
static char g_pipeColor6503[4096] = ""; static char g_srcColor6503[4096] = ""; static NSString *PXSampleColorPatches6503(CVPixelBufferRef buf); // 6503 Farbdiagnose
static int g_tpUidOff6506[64], g_tpUidMode6506[64], g_tpUidStep6506[64], g_tpUidValid6506[64]; // 6506 Testmuster-UID -> Offset/Modus/Step
static float g_gh6506[6][320]; static int g_ghIdx6506 = 0, g_ghCount6506 = 0; // 6506 Ghost-Energie Ringe (G1..G4, curNits, bgNits)
static void PXGhostSample6506(CVPixelBufferRef out, int mode, int offPx, int stepPx);
static NSString *PXGhostStats6506(void);
static int g_tpUidPhase6507[64]; // 6507: Phase 0..89 fuer On/Off-Patch (0..44 an, 45..89 aus)
static float g_ghOff6507[10][160]; static int g_ghOffIdx6507[10]; static int g_ghOffCnt6507[10]; static float g_ghOnRef6507 = 275.0f; // 6507: 0..8 = Frames nach Aus, 9 = ON-Referenz
static void PXGhostOffSample6507(CVPixelBufferRef out, int phase);
static NSString *PXGhostOffStats6507(void);
static float g_hud6508[8][160]; static int g_hudIdx6508[8]; static int g_hudCnt6508[8]; static float g_hudOnRef6508 = 275.0f, g_hudBarOn6508 = 250.0f; // 6508: 0..3 Patch-Rest, 4..7 Balken-Rest (Frames 0..3 nach Aus)
static CVPixelBufferRef PXMakeColorCheckerPattern6511(int w, int h); // 6511
static void PXSampleColor36_6511(CVPixelBufferRef buf);
static void PXGhostHudSample6508(CVPixelBufferRef out, int phase);
static NSString *PXGhostHudStats6508(void);
static char g_colorNames6503[1024] = "g2,g5,g10,g18,g50,g100,g203,g400,g600,g1000,g150,R300,G300,B300,C300,M300,Y300,W300,Warm300-240-180,Warm2-300-210-150,g75,g120,g250,g800";
static int g_colorDiagErr6503 = 0; // 6512: Fehlerzaehler Farbdiagnose (0 = ok)
static int g_dupRun6478 = 0; static double g_lastNonDupT6478 = 0; static uint64_t g_pAuditForced6478 = 0, g_pSecLastAuditForced6478 = 0;
static uint64_t g_gapH6478[7]; static double g_gapMaxW6478 = 0;
static uint64_t g_pSecLastLate6478 = 0, g_pSecLastNotReady6478 = 0, g_pSecLastDupPts6478 = 0;

static uint64_t g_outMetaCnt6475 = 0; static NSString *g_outMetaFirst6475 = @"";

static NSString *PXValDesc6473(CFTypeRef v); // 6474 Vorwaertsdeklaration (Definition im 6473-Block darunter)
static void PXCaptureOutMeta6476(CMVideoFormatDescriptionRef fd, CVImageBufferRef buf, CMSampleBufferRef sbuf) {
    if (!fd) return;
    @autoreleasepool {
        NSMutableString *out = [NSMutableString string];
        CFTypeRef bp = NULL, bt = NULL, bm = NULL;
        if (buf) {
            OSType fmt = CVPixelBufferGetPixelFormatType(buf);
            [out appendFormat:@"pix=%c%c%c%c %dx%d plan=%d", (char)((fmt >> 24) & 0xff), (char)((fmt >> 16) & 0xff), (char)((fmt >> 8) & 0xff), (char)(fmt & 0xff), (int)CVPixelBufferGetWidth(buf), (int)CVPixelBufferGetHeight(buf), (int)CVPixelBufferGetPlaneCount(buf)];
            bp = CVBufferGetAttachment(buf, kCVImageBufferColorPrimariesKey, NULL);
            bt = CVBufferGetAttachment(buf, kCVImageBufferTransferFunctionKey, NULL);
            bm = CVBufferGetAttachment(buf, kCVImageBufferYCbCrMatrixKey, NULL);
            NSDictionary *at = (__bridge_transfer NSDictionary *)CVBufferCopyAttachments(buf, kCVAttachmentMode_ShouldPropagate);
            NSMutableArray *ak = [NSMutableArray array];
            if (at) { for (id k in at.allKeys) [ak addObject:[NSString stringWithFormat:@"%@=%@", k, PXValDesc6473((__bridge CFTypeRef)at[k])]]; }
            NSString *aks = ak.count ? [ak componentsJoinedByString:@" "] : @"none";
            if (aks.length > 420) aks = [[aks substringToIndex:420] stringByAppendingString:@"..."];
            [out appendFormat:@" | bufAtts: %@", aks];
        }
        NSDictionary *ext = (__bridge NSDictionary *)CMFormatDescriptionGetExtensions(fd);
        NSMutableArray *ek = [NSMutableArray array];
        if (ext) { for (id k in ext.allKeys) [ek addObject:[NSString stringWithFormat:@"%@=%@", k, PXValDesc6473((__bridge CFTypeRef)ext[k])]]; }
        NSString *eks = ek.count ? [ek componentsJoinedByString:@" "] : @"none";
        if (eks.length > 420) eks = [[eks substringToIndex:420] stringByAppendingString:@"..."];
        [out appendFormat:@" | fdExtAll: %@", eks];
        CFTypeRef fp = NULL, ft = NULL, fm = NULL;
        if (ext) {
            id vp = ext[(__bridge NSString *)kCMFormatDescriptionExtension_ColorPrimaries]; if (!vp) vp = ext[@"ColorPrimaries"]; if (!vp) vp = ext[@"CVImageBufferColorPrimaries"];
            id vt = ext[(__bridge NSString *)kCMFormatDescriptionExtension_TransferFunction]; if (!vt) vt = ext[@"TransferFunction"]; if (!vt) vt = ext[@"CVImageBufferTransferFunction"];
            id vm = ext[(__bridge NSString *)kCMFormatDescriptionExtension_YCbCrMatrix]; if (!vm) vm = ext[@"YCbCrMatrix"]; if (!vm) vm = ext[@"CVImageBufferYCbCrMatrix"];
            fp = (__bridge CFTypeRef)vp; ft = (__bridge CFTypeRef)vt; fm = (__bridge CFTypeRef)vm;
        }
        NSMutableArray *cmp = [NSMutableArray array];
        [cmp addObject:(bp && fp) ? (CFEqual(bp, fp) ? @"P=MATCH" : @"P=MISMATCH") : ((!bp && !fp) ? @"P=NONE" : (bp ? @"P=MISSING_FD" : @"P=MISSING_BUF"))];
        [cmp addObject:(bt && ft) ? (CFEqual(bt, ft) ? @"TF=MATCH" : @"TF=MISMATCH") : ((!bt && !ft) ? @"TF=NONE" : (bt ? @"TF=MISSING_FD" : @"TF=MISSING_BUF"))];
        [cmp addObject:(bm && fm) ? (CFEqual(bm, fm) ? @"MX=MATCH" : @"MX=MISMATCH") : ((!bm && !fm) ? @"MX=NONE" : (bm ? @"MX=MISSING_FD" : @"MX=MISSING_BUF"))];
        if (sbuf) {
            CMVideoFormatDescriptionRef sfd = CMSampleBufferGetFormatDescription(sbuf);
            NSDictionary *sext = sfd ? (__bridge NSDictionary *)CMFormatDescriptionGetExtensions(sfd) : nil;
            CFTypeRef sp = NULL, st = NULL, sm = NULL;
            if (sext) {
                id vp = sext[(__bridge NSString *)kCMFormatDescriptionExtension_ColorPrimaries]; if (!vp) vp = sext[@"ColorPrimaries"]; if (!vp) vp = sext[@"CVImageBufferColorPrimaries"];
                id vt = sext[(__bridge NSString *)kCMFormatDescriptionExtension_TransferFunction]; if (!vt) vt = sext[@"TransferFunction"]; if (!vt) vt = sext[@"CVImageBufferTransferFunction"];
                id vm = sext[(__bridge NSString *)kCMFormatDescriptionExtension_YCbCrMatrix]; if (!vm) vm = sext[@"YCbCrMatrix"]; if (!vm) vm = sext[@"CVImageBufferYCbCrMatrix"];
                sp = (__bridge CFTypeRef)vp; st = (__bridge CFTypeRef)vt; sm = (__bridge CFTypeRef)vm;
                NSMutableArray *sk = [NSMutableArray array];
                for (id k in sext.allKeys) [sk addObject:[NSString stringWithFormat:@"%@=%@", k, PXValDesc6473((__bridge CFTypeRef)sext[k])]];
                NSString *sks = [sk componentsJoinedByString:@" "];
                if (sks.length > 260) sks = [[sks substringToIndex:260] stringByAppendingString:@"..."];
                [out appendFormat:@" | sbFdExt: %@", sks];
            }
            [cmp addObject:(sp && fp && CFEqual(sp, fp) && st && ft && CFEqual(st, ft) && sm && fm && CFEqual(sm, fm)) ? @"SBFD=MATCH" : @"SBFD=DIFF"];
        }
        [out appendFormat:@" | cmp: %@", [cmp componentsJoinedByString:@" "]];
        if (out.length > 1900) out = (NSMutableString *)[[out substringToIndex:1900] stringByAppendingString:@"..."];
        @synchronized ([NSNull null]) { g_outMeta6474 = [out copy]; } // 6539/A12 Telemetrie-Lock
    }
}
static NSString *PXValDesc6473(CFTypeRef v) {
    if (!v) return @"-";
    CFTypeID tid = CFGetTypeID(v);
    if (tid == CFStringGetTypeID()) return (__bridge NSString *)v;
    if (tid == CFBooleanGetTypeID()) return CFBooleanGetValue((CFBooleanRef)v) ? @"true" : @"false";
    if (tid == CFNumberGetTypeID()) return [NSString stringWithFormat:@"%@", (__bridge NSNumber *)v];
    if (tid == CFDataGetTypeID()) { NSData *d = (__bridge NSData *)v; NSMutableString *h = [NSMutableString stringWithFormat:@"data(%lu):", (unsigned long)d.length]; const uint8_t *b = d.bytes; NSUInteger n = MIN(d.length, (NSUInteger)64); for (NSUInteger i = 0; i < n; i++) [h appendFormat:@"%02x", b[i]]; return h; }
    if (tid == CFDictionaryGetTypeID()) return [NSString stringWithFormat:@"dict(%lu)", (unsigned long)CFDictionaryGetCount((CFDictionaryRef)v)];
    if (tid == CFArrayGetTypeID()) return [NSString stringWithFormat:@"arr(%lu)", (unsigned long)CFArrayGetCount((CFArrayRef)v)];
    return [NSString stringWithFormat:@"type(%lu)", (unsigned long)tid];
}
static void PXCaptureSrcMeta6473(CVPixelBufferRef buf, CMVideoFormatDescriptionRef fd) {
    if (!buf) return;
    @autoreleasepool {
        OSType fmt = CVPixelBufferGetPixelFormatType(buf);
        NSMutableString *out = [NSMutableString stringWithFormat:@"pix=%c%c%c%c", (char)((fmt >> 24) & 0xff), (char)((fmt >> 16) & 0xff), (char)((fmt >> 8) & 0xff), (char)(fmt & 0xff)];
        NSArray *extKeys = @[@"ColorPrimaries", @"TransferFunction", @"YCbCrMatrix", @"FullRangeVideo", @"MasteringDisplayColorVolume", @"ContentLightLevelInfo", @"AmbientViewingEnvironment"];
        if (fd) {
            NSDictionary *ext = (__bridge NSDictionary *)CMFormatDescriptionGetExtensions(fd);
            NSMutableArray *parts = [NSMutableArray array];
            if (ext) {
                for (NSString *k in extKeys) { id v = ext[k]; if (v) [parts addObject:[NSString stringWithFormat:@"%@=%@", k, PXValDesc6473((__bridge CFTypeRef)v)]]; }
                for (id k in ext.allKeys) { if (![k isKindOfClass:[NSString class]] || [extKeys containsObject:k]) continue; NSString *kl = [(NSString *)k lowercaseString]; if ([kl containsString:@"ambient"] || [kl containsString:@"master"] || [kl containsString:@"light"] || [kl containsString:@"colour"] || [kl containsString:@"color"]) [parts addObject:[NSString stringWithFormat:@"%@=%@", k, PXValDesc6473((__bridge CFTypeRef)ext[k])]]; }
            }
            [out appendFormat:@" | fd: %@", parts.count ? [parts componentsJoinedByString:@" "] : @"none"];
        } else { [out appendString:@" | fd: nil"]; }
        for (int mode = 0; mode < 2; mode++) {
            NSDictionary *at = (__bridge_transfer NSDictionary *)CVBufferCopyAttachments(buf, mode == 0 ? kCVAttachmentMode_ShouldPropagate : kCVAttachmentMode_ShouldNotPropagate);
            NSMutableArray *parts = [NSMutableArray array];
            if (at) {
                for (id k in at.allKeys) { NSString *ks = [k isKindOfClass:[NSString class]] ? (NSString *)k : [k description]; [parts addObject:[NSString stringWithFormat:@"%@=%@", ks, PXValDesc6473((__bridge CFTypeRef)at[k])]]; }
            }
            NSString *joined = parts.count ? [parts componentsJoinedByString:@" "] : @"none";
            if (joined.length > 500) joined = [[joined substringToIndex:500] stringByAppendingString:@"..."];
            [out appendFormat:@" | buf%@: %@", mode == 0 ? @"Prop" : @"NoProp", joined];
        }
        if (out.length > 1600) out = (NSMutableString *)[[out substringToIndex:1600] stringByAppendingString:@"..."];
        @synchronized ([NSNull null]) { g_srcMeta6473 = [out copy]; } // 6539/A12 Telemetrie-Lock
    }
}

static CVPixelBufferRef g_pPaceQPB[5]; static CMTime g_pPaceQPts[5]; static uint64_t g_pPaceQNum[5]; static int g_pPaceQCount; // 6413 Dejitter-FIFO (6459 Tiefe 5)
static void PX_PacePush(CVPixelBufferRef pb, CMTime pts, uint64_t num) { // 6413
    @synchronized ([NSNull null]) {
        if (g_pPaceQCount >= 5) { CFRelease(g_pPaceQPB[0]); for (int i = 1; i < 5; i++) { g_pPaceQPB[i-1] = g_pPaceQPB[i]; g_pPaceQPts[i-1] = g_pPaceQPts[i]; g_pPaceQNum[i-1] = g_pPaceQNum[i]; } g_pPaceQCount = 4; } // 6459
        int ti = g_pPaceQCount++;
        g_pPaceQPB[ti] = (CVPixelBufferRef)CFRetain(pb); g_pPaceQPts[ti] = pts; g_pPaceQNum[ti] = num;
    }
}
static double g_enqGapEmaMs, g_enqGapMaxMs; static CFAbsoluteTime g_lastEnqT; // 6409 Diagnose
static uint64_t g_gapB0, g_gapB1, g_gapB2, g_gapB3, g_fsDrop; // 6422 Zeit-Histogramm + Semaphore-Drops (kumulativ)
static void PXEnqueueFrame(AVSampleBufferDisplayLayer *layer, CVImageBufferRef displayBuffer, CMTime pts, uint64_t frameNum); // 6409 fwd
static void PXEnqueueFrameEx(AVSampleBufferDisplayLayer *layer, CVImageBufferRef displayBuffer, CMTime pts, uint64_t frameNum, int tag6486, uint64_t srcUid6486, long long srcSlot6486); // 6486 fwd
static uint64_t g_pPerfTicks, g_pPerfBusy, g_pPerfNoFrame, g_pPerfReplaced, g_pPerfLateTicks;
// 6197: forward declaration - sampled from PXPlaceboTick below.
static void PXPerfTickSample(void);
static uint64_t g_pPerfLastTicks, g_pPerfLastBusy, g_pPerfLastNoFrame, g_pPerfLastReplaced, g_pPerfLastLate;
static double g_pPerfLastTickTime;
static double g_pPerfSumRenderMs, g_pPerfMaxRenderMs, g_pPerfSumTotalMs, g_pPerfMaxTotalMs;
static uint64_t g_pPerfWindowFrames;

void PXPlaceboSubmitFrame(CVPixelBufferRef src) {
    if (!src) return;
    CVPixelBufferRef dropped = NULL;
    int cap = PXPaceCap();
    @synchronized ([NSNull null]) {
        if (g_pPaceCount >= cap) {
            // Queue full: drop the oldest frame to bound latency.
            dropped = g_pPaceQueue[g_pPaceHead];
            g_pPaceQueue[g_pPaceHead] = NULL;
            g_pPaceHead = (g_pPaceHead + 1) % PX_PACE_CAP;
            g_pPaceCount--;
            g_pPerfReplaced++;
        }
        int tail = (g_pPaceHead + g_pPaceCount) % PX_PACE_CAP;
        g_pPaceQueue[tail] = (CVPixelBufferRef)CFRetain(src);
        g_pPaceCount++;
    }
    if (dropped) CVPixelBufferRelease(dropped);
}

static BOOL PXMetalFGPresentInterp(void);
static BOOL PXMetalFXWanted(void);
// 6183: frame generation for the EWA path (interpolated frame presented through
// the libplacebo scaler instead of MetalFX).
static BOOL PXEwaPresentInterp(void);
static BOOL PXEwaPresentTexture(pl_tex tex, int w, int h);

extern void PXScreenRecStart(void); extern void PXScreenRecStop(void); // 6426
void PXPlaceboTick(void) {
    // 6317: Live-Kanal zuerst, damit er in JEDEM Modus greift - auch ohne
    // libplacebo-Kontext (z. B. keine Skalierung) und ohne FSR-Durchlauf.
    PXApplyLiveParams();
    PXPerfTickSample();
    { // 6423/6425 ReplayKit-Aufnahme via Swift-Helper (async API)
        static BOOL recOn6425 = NO;
        BOOL wantRec = [[NSUserDefaults standardUserDefaults] boolForKey:@"px.screenRec"];
        if (wantRec && !recOn6425) {
            recOn6425 = YES;
            PXScreenRecStart(); // 6426 C-Bridge direkt (kein Klassen-Lookup)
        } else if (!wantRec && recOn6425) {
            recOn6425 = NO;
            PXScreenRecStop();
        }
    }
    { // 6409 Praesentations-Pacer + 6413 Dejitter-FIFO: aeltestes fertiges Frame taktet gleichmaessig (~60 Hz), Jitter wird gepuffert
        NSUserDefaults *udP = [NSUserDefaults standardUserDefaults];
        BOOL pacerOn = [udP objectForKey:@"px.pacer"] ? [udP boolForKey:@"px.pacer"] : YES;
        if (pacerOn && g_pAvLayer && !g_pTb6465) { // 6465 FIFO nur Fallback
            static CFAbsoluteTime lastRel6456 = 0; // 6456 letzte Freigabe (Puffer-Haltezeit)
            static CFAbsoluteTime nextPaceT6437 = 0; // 6437 festes 60-Hz-Freigabe-Raster (statt 14ms/40ms-Schwellen des 6409-Pacers)
            CFAbsoluteTime nowP = CFAbsoluteTimeGetCurrent();
            if (nowP >= nextPaceT6437) {
                CVPixelBufferRef holdP = NULL; CMTime ptsP = kCMTimeInvalid; uint64_t fnP = 0;
                @synchronized ([NSNull null]) {
                    if (g_pPaceQCount >= 3 || (g_pPaceQCount >= 1 && (lastRel6456 == 0 || nowP - lastRel6456 >= 0.050))) { // 6459 Puffer: erst ab Tiefe 3 freigeben, Reste max 50ms halten
                        holdP = g_pPaceQPB[0]; ptsP = g_pPaceQPts[0]; fnP = g_pPaceQNum[0];
                        for (int i = 1; i < g_pPaceQCount; i++) { g_pPaceQPB[i-1] = g_pPaceQPB[i]; g_pPaceQPts[i-1] = g_pPaceQPts[i]; g_pPaceQNum[i-1] = g_pPaceQNum[i]; }
                        g_pPaceQCount--;
                    }
                }
                if (holdP) { lastRel6456 = nowP; PXEnqueueFrame(g_pAvLayer, (CVImageBufferRef)holdP, ptsP, fnP); CFRelease(holdP); nextPaceT6437 += 1.0 / 60.0; if (nextPaceT6437 < nowP) nextPaceT6437 = nowP; } // 6437 Raster, keine Schuld-Bursts + 6457 Raster-PTS statt VT-PTS
                else if (g_pPaceQCount == 0) nextPaceT6437 = nowP; // 6437/6456 nur leer fortschreiben; gehaltenes Frame beim naechsten Tick erneut pruefen
            }
        }
    }
    if (!g_pReady) return;
    // 6079 diagnostics: a tick >1.5 frame intervals after the previous one
    // means the display link itself was late (main-thread/system stall), not
    // that a decoded frame was missing.
    CFAbsoluteTime tickNow = CFAbsoluteTimeGetCurrent();
    g_pPerfTicks++;
    if (g_pPerfLastTickTime > 0.0) {
        NSInteger hz = [[NSUserDefaults standardUserDefaults] integerForKey:@"px.displayHz"];
        double budget = 1.0 / (double)(hz == 120 ? 120 : 60);
        if ((tickNow - g_pPerfLastTickTime) > budget * 1.5) g_pPerfLateTicks++;
    }
    g_pPerfLastTickTime = tickNow;
    // MagicSR (superRes 3/4) renders through AVSampleBufferDisplayLayer; the
    // libplacebo CAMetalLayer must not cover it.
    if (g_pLayerRef) {
        NSInteger sr = [[NSUserDefaults standardUserDefaults] integerForKey:@"px.superRes"];
        BOOL placeboOn = [[NSUserDefaults standardUserDefaults] integerForKey:@"px.placebo"] > 0;
        g_pLayerRef.hidden = (sr >= 3) || !placeboOn;
        if (sr >= 3) return;
    }
    PXFSRInitQueue();
    if (!g_pPaceSem) g_pPaceSem = dispatch_semaphore_create(1);
    if (dispatch_semaphore_wait(g_pPaceSem, DISPATCH_TIME_NOW) != 0) {
        g_pPerfBusy++;
        return;
    }
    CVPixelBufferRef frame = NULL;
    @synchronized ([NSNull null]) {
        if (g_pPaceCount > 0) {
            frame = g_pPaceQueue[g_pPaceHead];
            g_pPaceQueue[g_pPaceHead] = NULL;
            g_pPaceHead = (g_pPaceHead + 1) % PX_PACE_CAP;
            g_pPaceCount--;
        }
    }
    if (!frame) {
        g_pPerfNoFrame++;
        // 6138: no decoded frame on this tick - let the frame generator fill the
        // gap, so the panel receives 120 distinct frames per second instead of
        // holding every real frame for two refreshes.
        // 6178: only while MetalFX is the presenter. On the EWA path the
        // generator presented its own frames into the same drawable, so the
        // picture alternated between two different images (the "two frames
        // flickering" report). Those two paths cannot coexist.
        if (PXFgActive() && PXMetalFXWanted()) {
            dispatch_async(gPXFSRQueue, ^{
                PXMetalFGPresentInterp();
                dispatch_semaphore_signal(g_pPaceSem);
            });
            return;
        }
        // 6183: EWA path. The synthesized frame is rendered through the same
        // libplacebo scaler as the real ones, so 120 Hz keeps the clean EWA
        // image instead of switching to MetalFX for half the frames.
        if (PXFgActive() && !PXMetalFXWanted()) {
            dispatch_async(gPXFSRQueue, ^{
                PXEwaPresentInterp();
                dispatch_semaphore_signal(g_pPaceSem);
            });
            return;
        }
        dispatch_semaphore_signal(g_pPaceSem);
        return;
    }
    dispatch_async(gPXFSRQueue, ^{
        PXPlaceboPresentFrame(frame);
        CVPixelBufferRelease(frame);
        dispatch_semaphore_signal(g_pPaceSem);
    });
}

// 6100: final-frame capture. Renders the exact SDR+shader output (same source,
    // same g_pRenderParams) into an offscreen RGBA8 texture, downloads it and
    // writes Documents/final.jpg every ~3 s. This is the real picture, not the
    // raw decoded frame that live.jpg shows.
#ifdef PX_HAVE_LIBPLACEBO
static pl_tex g_pFinalTex;
static int g_pFinalW = 0, g_pFinalH = 0;
static CFAbsoluteTime g_pFinalLast = 0;

static void PXCaptureFinalFrame(struct pl_frame *sf, struct pl_frame *tf, int w, int h) {
    if (!g_pVk || !g_pRr || w < 2 || h < 2) return;
    BOOL rec = PXRecordTick();
    if (!g_pWantShot && !rec) return;
    g_pWantShot = NO;   // one-shot, so there is no periodic capture hitch
    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    g_pFinalLast = now;
    if (!g_pFinalTex || g_pFinalW != w || g_pFinalH != h) {
        if (g_pFinalTex) pl_tex_destroy(g_pVk->gpu, &g_pFinalTex);
        pl_fmt fmt = pl_find_fmt(g_pVk->gpu, PL_FMT_UNORM, 4, 8, 8,
                                 PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_HOST_READABLE);
        if (!fmt) return;
        g_pFinalTex = pl_tex_create(g_pVk->gpu, pl_tex_params(.w = w, .h = h, .format = fmt,
                                                             .renderable = true,
                                                             .host_readable = true));
        g_pFinalW = w; g_pFinalH = h;
    }
    if (!g_pFinalTex) return;
    struct pl_frame tfShot = *tf;
    tfShot.planes[0] = (struct pl_plane){ .texture = g_pFinalTex, .components = 4,
        .component_mapping = {0, 1, 2, 3}, .flipped = false };
    if (!pl_render_image(g_pRr, sf, &tfShot, &g_pRenderParams)) return;
    size_t pitch = (size_t)w * 4;
    void *data = malloc((size_t)h * pitch);
    if (!data) return;
    if (pl_tex_download(g_pVk->gpu, pl_tex_transfer_params(.tex = g_pFinalTex, .ptr = data,
                                                          .row_pitch = pitch))) {
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGDataProviderRef prov = CGDataProviderCreateWithData(NULL, data, (size_t)h * pitch, NULL);
        if (cs && prov) {
            CGImageRef cg = CGImageCreate(w, h, 8, 32, pitch, cs,
                kCGBitmapByteOrderDefault | kCGImageAlphaNoneSkipLast,
                prov, NULL, false, kCGRenderingIntentDefault);
            if (cg) {
                NSString *docs = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
                if (docs.length) {
                    NSString *leaf = rec ? [NSString stringWithUTF8String:g_pShotName] : @"final.jpg";
                    NSString *path = [docs stringByAppendingPathComponent:leaf];
                    NSURL *url = [NSURL fileURLWithPath:path];
                    CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url,
                        CFSTR("public.jpeg"), 1, NULL);
                    if (dest) {
                        CGImageDestinationAddImage(dest, cg, NULL);
                        CGImageDestinationFinalize(dest);
                        CFRelease(dest);
                    }
                }
                CGImageRelease(cg);
            }
        }
        if (prov) CGDataProviderRelease(prov);
        if (cs) CGColorSpaceRelease(cs);
    }
    free(data);
}
#endif

// 6079 pacing diagnostics shared by both present paths (read-only counters;
// they never change the rendered image).
// 6197: live frame-rate instrument. NSUserDefaults writes are cached by
// cfprefsd and were 18 hours stale on disk, so every measurement above was
// reading a fossil. Documents is flushed immediately, so this writes a small
// JSON once per second: display ticks, presented frames, interpolated frames
// and the render cost. This is the number that decides whether 120 Hz is real.
static uint64_t g_pSecTicks, g_pSecPresents, g_pSecInterp;
static uint64_t g_pSecLastBusy, g_pSecLastNoFrame;
static CFAbsoluteTime g_pSecStart;
// g_pSecRenderMs: Deklaration steht oben vor dem Renderpfad (6413fix)


// 6206: app memory footprint. The user's observation - fast right after a
// restart, slow a few minutes later - is exactly what a leak looks like, so this
// makes it visible next to the frame timings.
static double PXFootprintMB(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS)
        return -1.0;
    return (double)info.phys_footprint / (1024.0 * 1024.0);
}

// 6509 Batterie-/Lade-/Thermal-Telemetrie (nur Beobachtung, keine Drosselung)
static NSMutableArray *g_pwrTransitions6509 = nil;
static void PXInitPowerTelemetry6509(void) {
    static dispatch_once_t once6509; dispatch_once(&once6509, ^{
        g_pwrTransitions6509 = [NSMutableArray array];
        dispatch_async(dispatch_get_main_queue(), ^{
            [UIDevice currentDevice].batteryMonitoringEnabled = YES;
            NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
            [nc addObserverForName:UIDeviceBatteryStateDidChangeNotification object:nil queue:[NSOperationQueue mainQueue] usingBlock:^(NSNotification *n) { @synchronized ([NSNull null]) { if (g_pwrTransitions6509.count > 15) [g_pwrTransitions6509 removeObjectAtIndex:0]; [g_pwrTransitions6509 addObject:[NSString stringWithFormat:@"%.3f:B%d", [[NSDate date] timeIntervalSince1970], (int)[UIDevice currentDevice].batteryState]]; } }];
            [nc addObserverForName:UIDeviceBatteryLevelDidChangeNotification object:nil queue:[NSOperationQueue mainQueue] usingBlock:^(NSNotification *n) { @synchronized ([NSNull null]) { if (g_pwrTransitions6509.count > 15) [g_pwrTransitions6509 removeObjectAtIndex:0]; [g_pwrTransitions6509 addObject:[NSString stringWithFormat:@"%.3f:L%.2f", [[NSDate date] timeIntervalSince1970], (double)[UIDevice currentDevice].batteryLevel]]; } }];
            [nc addObserverForName:NSProcessInfoThermalStateDidChangeNotification object:nil queue:[NSOperationQueue mainQueue] usingBlock:^(NSNotification *n) { @synchronized ([NSNull null]) { if (g_pwrTransitions6509.count > 15) [g_pwrTransitions6509 removeObjectAtIndex:0]; [g_pwrTransitions6509 addObject:[NSString stringWithFormat:@"%.3f:T%d", [[NSDate date] timeIntervalSince1970], (int)[NSProcessInfo processInfo].thermalState]]; } }];
        });
    });
}
static void PXPerfTickSample(void) {
    PXInitPowerTelemetry6509(); // 6509
    g_pSecTicks++;
    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    if (g_pSecStart <= 0) { g_pSecStart = now; return; }
    double dt = now - g_pSecStart;
    if (dt < 1.0) return;
    double rP50_6478 = 0, rP95_6478 = 0, rP99_6478 = 0, rMax_6478 = 0; // 6478 Render-Perzentile (Ring)
    { int n6478 = g_rendRingN6478; if (n6478 > 0) { double tmp6478[240]; memcpy(tmp6478, g_rendRing6478, sizeof(double) * (size_t)n6478); qsort(tmp6478, (size_t)n6478, sizeof(double), PXCmpD6478); rP50_6478 = tmp6478[(int)(0.50 * (n6478 - 1))]; rP95_6478 = tmp6478[(int)(0.95 * (n6478 - 1))]; rP99_6478 = tmp6478[(int)(0.99 * (n6478 - 1))]; rMax_6478 = tmp6478[n6478 - 1]; } }
    g_lastP95Render6482 = rP95_6478; // 6482 Druck-Entscheidung
    double p951s6483 = 0; { int nw6483 = g_winRendN6483; if (nw6483 > 0) { double tw6483[128]; memcpy(tw6483, g_winRend6483, sizeof(double) * (size_t)nw6483); qsort(tw6483, (size_t)nw6483, sizeof(double), PXCmpD6478); p951s6483 = tw6483[(int)(0.95 * (nw6483 - 1))]; } } g_p95_1s6483 = p951s6483; // 6483 1s-Fenster-p95
    // 6502 Piper-Druckpolitik: Eintritt erst nach 2 aufeinanderfolgenden belasteten 1s-Fenstern (p95>33, deckt auch 50ms-Spike-Cluster); Austritt nach 2 ruhigen Fenstern (p95<33, 0 ueber40) - kein Latch durch Einzelspike/Pending
    { BOOL susWin6502 = (p951s6483 > 33.0); BOOL calmWin6502 = (p951s6483 > 0.0 && p951s6483 < 33.0 && g_rendOver40W6478 == 0); if (susWin6502) { g_calmWins6483 = 0; g_presWins6502++; if (g_presWins6502 >= 2) { g_piperPressure6482 = YES; g_presWins6502 = 2; } } else if (calmWin6502) { g_presWins6502 = 0; g_calmWins6483++; if (g_calmWins6483 >= 2 && g_piperPressure6482) { g_piperPressure6482 = NO; g_calmWins6483 = 0; g_piperSlowResume6484 = YES; } } } // 6502
    BOOL ringsOn6488 = [[NSUserDefaults standardUserDefaults] boolForKey:@"px.perfRings"]; // 6488 Ring-Exporte nur opt-in
    NSMutableArray *inOut6484 = nil;
    if (ringsOn6488) { inOut6484 = [NSMutableArray arrayWithCapacity:192];
    @synchronized ([NSNull null]) {
        int totI6484 = g_inCount6484; int cntI6484 = totI6484 < 192 ? totI6484 : 192;
        for (int kI6484 = 0; kI6484 < cntI6484; kI6484++) { int ixI6484 = (g_inIdx6484 - cntI6484 + kI6484 + 256 * 16) % 256; PXIn6484 eI6484 = g_inRing6484[ixI6484]; [inOut6484 addObject:@{@"seq": @(eI6484.seq), @"ptsMs": @(eI6484.ptsMs), @"t": @(eI6484.tArr), @"cls": @(eI6484.cls), @"mean8": @(eI6484.mean8), @"frac": @(eI6484.frac), @"maxCell8": @(eI6484.maxCell8), @"cluster": @(eI6484.cluster), @"tile": @(eI6484.tileCluster), @"hires": @(eI6484.hires), @"rawMs": @(eI6484.rawPtsMs), @"gridMs": @(eI6484.gridPtsMs), @"phaseErrMs": @(eI6484.phaseErrMs), @"slot": @(eI6484.slot), @"rawSlot": @(eI6484.rawSlot), @"monoFix": @(eI6484.monoFix), @"flowMag": @(eI6484.flowMag)}]; }
    } }
    NSMutableArray *outOut6486 = nil;
    if (ringsOn6488) { outOut6486 = [NSMutableArray arrayWithCapacity:192];
    @synchronized ([NSNull null]) {
        int totO6486 = g_outCount6486; int cntO6486 = totO6486 < 192 ? totO6486 : 192;
        for (int kO6486 = 0; kO6486 < cntO6486; kO6486++) { int ixO6486 = (g_outIdx6486 - cntO6486 + kO6486 + 256 * 16) % 256; PXOut6486 eO6486 = g_outRing6486[ixO6486]; [outOut6486 addObject:@{@"ptsMs": @(eO6486.ptsMs), @"slot": @(eO6486.slot), @"tag": @(eO6486.tag), @"srcUid": @(eO6486.srcUid), @"srcSlot": @(eO6486.srcSlot), @"t": @(eO6486.t)}]; }
    } }
    NSMutableArray *evOut6483 = nil;
    if (ringsOn6488) { evOut6483 = [NSMutableArray arrayWithCapacity:192];
    @synchronized ([NSNull null]) {
        int tot6483 = g_evCount6483; int cnt6483 = tot6483 < 192 ? tot6483 : 192;
        for (int k6483 = 0; k6483 < cnt6483; k6483++) { int ix6483 = (g_evIdx6483 - cnt6483 + k6483 + 256 * 16) % 256; PXEv6483 e6483 = g_evRing6483[ix6483]; [evOut6483 addObject:@{@"uid": @(e6483.uid), @"ptsMs": @(e6483.ptsMs), @"t": @(e6483.tEvt), @"rMs": @(e6483.renderMs), @"s1": @(e6483.s1), @"s2": @(e6483.s2), @"flow": @(e6483.flowMs), @"fl": @(e6483.flags), @"cont": @(e6483.cont), @"pend": @(e6483.pend), @"pip": @(e6483.pip)}]; }
    } }
    double hP1_6492 = 0, hP10_6492 = 0, hP50_6492 = 0, hP90_6492 = 0, hP95_6492 = 0, hP99_6492 = 0, hP999_6492 = 0, hPct203_6492 = 0, hPct400_6492 = 0, hPct600_6492 = 0; // 6492 Quell-Histogramm
    if (g_srcHistN6492 > 0) { const double tg[7] = {0.01, 0.10, 0.50, 0.90, 0.95, 0.99, 0.999}; double vv[7] = {0,0,0,0,0,0,0}; int ti = 0; uint64_t cum = 0, c203 = 0, c400 = 0, c600 = 0; for (int c = 0; c < 1024; c++) { uint64_t cnt = g_srcHist6492[c]; if (!cnt) continue; cum += cnt; double nits = (double)PXCode10ToNits6492(c); if (nits >= 203.0) c203 += cnt; if (nits >= 400.0) c400 += cnt; if (nits >= 600.0) c600 += cnt; while (ti < 7 && (double)cum >= tg[ti] * (double)g_srcHistN6492) { vv[ti] = nits; ti++; } } hP1_6492 = vv[0]; hP10_6492 = vv[1]; hP50_6492 = vv[2]; hP90_6492 = vv[3]; hP95_6492 = vv[4]; hP99_6492 = vv[5]; hP999_6492 = vv[6]; hPct203_6492 = 100.0 * (double)c203 / (double)g_srcHistN6492; hPct400_6492 = 100.0 * (double)c400 / (double)g_srcHistN6492; hPct600_6492 = 100.0 * (double)c600 / (double)g_srcHistN6492; }
    double s1P95_6482 = 0, s2P95_6482 = 0; // 6482 Stage-P95 aus Ringen
    { int n1 = g_s1N6482; if (n1 > 0) { double t1[240]; memcpy(t1, g_s1Ring6482, sizeof(double) * (size_t)n1); qsort(t1, (size_t)n1, sizeof(double), PXCmpD6478); s1P95_6482 = t1[(int)(0.95 * (n1 - 1))]; } int n2 = g_s2N6482; if (n2 > 0) { double t2[240]; memcpy(t2, g_s2Ring6482, sizeof(double) * (size_t)n2); qsort(t2, (size_t)n2, sizeof(double), PXCmpD6478); s2P95_6482 = t2[(int)(0.95 * (n2 - 1))]; } }
    NSDictionary *pcSnap6534 = PCSnapshot6534(); // 6534 Pass-Timing-Snapshot (EMA/P50/P95/Mean)
    // 6539/A12: alle in der Telemetrie verwendeten ObjC-Strings unter dem Telemetrie-Lock als starke lokale Kopien sichern;
    // Hintergrund-Writer (Enqueue-/Decoder-Thread) koennen die Globals danach nicht mehr waehrend des Dict-Baus freigeben.
    NSString *srcMetaS6473 = @"", *pipeYS6480 = @"", *spsHexS6474 = @"", *srcMeta0S6474 = @"", *outMetaS6474 = @"", *layerGravS6474 = @"", *outMetaFirstS6475 = @"";
    @synchronized ([NSNull null]) {
        srcMetaS6473 = [g_srcMeta6473 copy] ?: @"";
        pipeYS6480 = [g_pipeY6480 copy] ?: @"";
        spsHexS6474 = [g_spsHex6474 copy] ?: @"";
        srcMeta0S6474 = g_srcMetaInit6473 ? [g_srcMetaInit6473 copy] : @"";
        outMetaS6474 = [g_outMeta6474 copy] ?: @"";
        layerGravS6474 = [g_layerGrav6474 copy] ?: @"";
        outMetaFirstS6475 = [g_outMetaFirst6475 copy] ?: @"";
    }
    NSDictionary *d = @{
        @"tickHz":   @(g_pSecTicks / dt),
        @"presHz":   @(g_pSecPresents / dt),
        @"interpHz": @(g_pSecInterp / dt),
        @"renderMs": @(g_pSecRenderMs),
        @"cpuMs":    @(g_rendCpuMs), @"stage1Ms": @(g_rendStage1Ms), @"stage2Ms": @(g_rendStage2Ms), @"spike1": @(g_spike1_6441), @"spike1Reset": @(g_spike1Reset_6441), @"spike2": @(g_spike2_6441), @"spike2Pip": @(g_spike2Pip_6441), @"spikeSub0": @(g_spikeSub0_6445), @"spikeSub1": @(g_spikeSub1_6445), @"spikeSub2": @(g_spikeSub2_6445), @"spikeSubFar": @(g_spikeSubFar_6445), // 6413 aus 6412 + 6441/6445
        @"gmX":      @(g_gmX6410), @"gmY": @(g_gmY6410), @"gmErr": @(g_gmErr6410), // 6418
        @"linkDurMs": @([[NSUserDefaults standardUserDefaults] doubleForKey:@"px.linkDurMs"]),
        @"upscaler": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.upscaler"]),
        @"fg":       @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.frameGeneration"]),
        @"busy":     @((double)(g_pPerfBusy - g_pSecLastBusy) / dt),
        // 6204: iOS thermal pressure (0 nominal, 1 fair, 2 serious, 3 critical)
        // and the low-power switch. When these climb the GPU is being throttled.
        @"thermal":  @([[NSProcessInfo processInfo] thermalState]),
        @"lowPower": @([[NSProcessInfo processInfo] isLowPowerModeEnabled]),
        @"batteryState": @((int)[[UIDevice currentDevice] batteryState]), @"batteryLevel": @((double)[[UIDevice currentDevice] batteryLevel]), // 6509 0 unknown 1 unplugged 2 charging 3 full
        @"thermalTransitions": (^{ NSString *_r = @""; @synchronized ([NSNull null]) { if (g_pwrTransitions6509.count > 0) _r = [g_pwrTransitions6509 componentsJoinedByString:@","]; } return _r; }()), // 6509
        @"inputRingOn": @([[NSUserDefaults standardUserDefaults] boolForKey:@"px.inputRing"]), // 6509
        @"memMB":    @(PXFootprintMB()),
        @"avEnq":    @((double)(g_pAvEnq - g_pSecLastAvEnq) / dt),
        @"dupSkip":  @((double)(g_pDupSkip - g_pSecLastDupSkip) / dt), // 6407
        @"dupMode": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.dupMode"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.dupMode"] : 0), @"dupMaxMean8": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.dupMaxMean8"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.dupMaxMean8"] : 0.05), @"prevWasDup": @(g_prevWasDup6495 ? 1 : 0), // 6495
        @"dupMean":  @(g_dupLastMean), // 6408
        @"dupFrac":  @(g_dupLastFrac), // 6408
        @"dupShiftMean": @(g_dupShiftMean), // 6434
        @"enqGapMs": @(g_enqGapEmaMs), // 6409
        @"enqGapMaxMs": @(g_enqGapMaxMs), // 6409
        @"gapB0": @(g_gapB0), @"gapB1": @(g_gapB1), @"gapB2": @(g_gapB2), @"gapB3": @(g_gapB3), @"fsDrop": @(g_fsDrop), // 6422
        @"recState": ([[NSUserDefaults standardUserDefaults] stringForKey:@"px.recState"] ?: @""), // 6425
        @"avDrop":   @((double)(g_pAvDrop - g_pSecLastAvDrop) / dt),
        @"paceDepth": @(g_pPaceCount),
        // 6212: delivered and requested bitrate in the same file as the rest of
        // the live metrics - the preferences plist is cached and can be hours
        // stale, which made bitrate checks unreliable.
        @"br":       @([[NSUserDefaults standardUserDefaults] doubleForKey:@"px.statBitrate"]),
        @"targetBr": @([[NSUserDefaults standardUserDefaults] doubleForKey:@"px.statTargetBrRaw"]),
        @"upBr":     @([[NSUserDefaults standardUserDefaults] doubleForKey:@"px.statUpstreamBrRaw"]),
        @"declRttMs": @([[NSUserDefaults standardUserDefaults] doubleForKey:@"px.statDeclRttMs"]),
        @"declMtu":   @([[NSUserDefaults standardUserDefaults] doubleForKey:@"px.statDeclMtu"]),
        @"declBw":    @([[NSUserDefaults standardUserDefaults] doubleForKey:@"px.statDeclBw"]),
        @"fecPct":    @([[NSUserDefaults standardUserDefaults] doubleForKey:@"px.statFecPct"]),
        @"adaptResize": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.adaptiveResize"] == nil || [[NSUserDefaults standardUserDefaults] boolForKey:@"px.adaptiveResize"]),
        @"tmpAA": @([[NSUserDefaults standardUserDefaults] boolForKey:@"px.temporalAA"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.temporalAAStrength"] : 0.0), // 6324
        @"hdrLin": @([[NSUserDefaults standardUserDefaults] boolForKey:@"px.hdrLinear"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.hdrLinGain"] : 0.0), // 6327: Gain-Wert
        @"dbgPts": @(g_dbgPts6465), @"dbgTb": @(g_dbgTb6465), @"dbgDiff": @(g_dbgDiff6465), @"dbgLate": @(g_dbgLate6465), @"dbgNotReady": @(g_dbgNotReady6465), @"dbgDupPts": @(g_dbgDupPts6466), @"dbgRate": @(g_dbgRate6465), @"dbgEff": @(g_dbgEff6465), @"dbgStat": @(g_dbgStat6465), @"dbgNotReadyR": @(g_dbgNotReadyR6465), @"dbgFut": @(g_dbgFut6471), // 6465/6466/6470/6471 Debug
        @"dbgLeadMs": @(g_dbgLeadMs6501), @"dbgTbRelMs": @(g_dbgTbRel6501 * 1000.0), // 6501 Zeitbasis-Vorlauf
        @"dbgFmt": @(g_dbgFmtFail6467), @"dbgSbuf": @(g_dbgSbufFail6467), @"dbgTbFail": @(g_dbgTbFail6467), @"dbgAnc": @(g_dbgAncFail6467), // 6467 Exit-Zaehler
        @"linActive": @(g_linActive6455), // 6455
        @"shadowLift": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.shadowLift"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.shadowLift"] : 0.0), // 6331
        @"paperWhite": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.paperWhite"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.paperWhite"] : 0.0), // 6333
        @"detailAmt": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.detailAmt"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.detailAmt"] : 0.0), // 6337
        @"saturation": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.saturation"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.saturation"] : 1.0), // 6344
        @"wbR": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbR"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbR"] : 0.93), @"wbB": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.wbB"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.wbB"] : 1.09), // 6462
        @"tonemap": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tonemap"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tonemap"] : 0.0), // 6346
        @"temporalDenoise": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.temporalDenoise"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.temporalDenoise"] : 0.0), // IQ-014 Exp1 MC denoise amount
        @"tdEncodeMs": @(g_tdEncodeMsEma), // IQ-014 Exp1 flow+blend encode-time EMA (GPU cost via total rP95 delta)
        @"dehaze": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.dehaze"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.dehaze"] : 0.0), // 6345
        @"localContrast": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.localContrast"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.localContrast"] : 0.0), // 6353
        @"autoFactor": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.autoFactorLive"] ? [[NSUserDefaults standardUserDefaults] doubleForKey:@"px.autoFactorLive"] : 1.0), // 6354fix
        @"directRGB": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.directRGB"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.directRGB"] : NO), // 6356
        @"tempScalerOK": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempScalerOK"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.tempScalerOK"] : NO), // 6357
        @"tempJitter": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempJitter"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.tempJitter"] : NO), // 6363
        @"mvSign": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.mvSign"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.mvSign"] : -1.0), // 6364
        @"jitSign": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.jitSign"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.jitSign"] : 1.0), // 6366
        @"denseFlow": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.denseFlow"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.denseFlow"] : YES), // 6367
        @"tempAutoExp": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempAutoExp"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.tempAutoExp"] : YES), // 6369
        @"tempKernels": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempKernels"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.tempKernels"] : YES), // 6369
        @"tempDepthMode": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.tempDepthMode"]), // 6369
        @"tempResetMode": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.tempResetMode"]), // 6369
        @"tempRecreate": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.tempRecreate"]), // 6369
        @"tempOut1080": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempOut1080"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.tempOut1080"] : YES), // 6370 (A48 Default 1: Temporal 1080p + Spatial)
        @"renderScalePct": @(PXAutoDRSOnA46() ? g_rsCurA42 : (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.renderScalePctA41"]), @"renderScaleAuto": @(PXAutoDRSOnA46()), // A47 (A46): Auto-DRS Default AN (explizit 0 = aus)
        @"tempKernelMask": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempKernelMask"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.tempKernelMask"] : 31), // 6373/6374
        @"tempMVAlpha": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempMVAlpha"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tempMVAlpha"] : 0.45), // 6376
        @"tempJitterLin": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempJitterLin"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.tempJitterLin"] : YES), // 6378
        @"tempMVDead": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempMVDead"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tempMVDead"] : 1.0), // 6379
        @"tempJitterScale": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempJitterScale"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tempJitterScale"] : 1.0), // 6379
        @"tempJitterPeriod": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.tempJitterPeriod"]), // 6379
        @"tempDepthMix": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempDepthMix"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tempDepthMix"] : 0.5), // 6379
        @"tempReactive": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempReactive"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.tempReactive"] : NO), // 6380
        @"tempReactiveAmt": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempReactiveAmt"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tempReactiveAmt"] : 2.5), // 6380
        @"tempReactiveUI": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempReactiveUI"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tempReactiveUI"] : 0.8), // 6380
        @"tempMaskEMA": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempMaskEMA"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tempMaskEMA"] : 0.5), // 6383
        @"tempMVErrMax": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempMVErrMax"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tempMVErrMax"] : 1.2), // 6384
        @"tempSpatAmt": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempSpatAmt"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tempSpatAmt"] : 0.6), // 6397
        @"piperOK": @([[NSUserDefaults standardUserDefaults] boolForKey:@"px.piperOK"]), // 6398
        @"piperMs": @(PXPiperMs()), // 6398
        @"piperMsIn": @([[NSUserDefaults standardUserDefaults] doubleForKey:@"px.piperMsIn"]), // 6403
        @"piperMsPred": @([[NSUserDefaults standardUserDefaults] doubleForKey:@"px.piperMsPred"]), // 6403
        @"piperMsOut": @([[NSUserDefaults standardUserDefaults] doubleForKey:@"px.piperMsOut"]), // 6403
        @"piperErr": ([[NSUserDefaults standardUserDefaults] stringForKey:@"px.piperErr"] ?: @""), // 6398fix
        @"piperSpec": ([[NSUserDefaults standardUserDefaults] stringForKey:@"px.piperSpec"] ?: @""), // 6398fix4
        @"visionOn": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.tempVisionFlow"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.tempVisionFlow"] : NO), // 6396
        @"flMeanAbsX": @(g_flMeanAbsX6496), @"flMeanAbsY": @(g_flMeanAbsY6496), @"flMaxX": @(g_flMaxX6496), @"flMaxY": @(g_flMaxY6496), @"flCtrX": @(g_flCtrX6496), @"flCtrY": @(g_flCtrY6496), @"flAtMaxX": @(g_flAtMaxX6496), @"flAtMaxY": @(g_flAtMaxY6496), @"flAtMaxGX": @(g_flAtMaxGX6496), @"flAtMaxGY": @(g_flAtMaxGY6496), @"flDiv": @(g_flDiv6496), @"flN": @(g_flN6496), // 6496 Vision-Flow-Rohwerte (normiert? Pixel?)
        @"mvMeanAbsX": @(g_mvMeanAbsX6496), @"mvMeanAbsY": @(g_mvMeanAbsY6496), @"mvMaxAbsX": @(g_mvMaxAbsX6496), @"mvMaxAbsY": @(g_mvMaxAbsY6496), @"mvCtrX": @(g_mvCtrX6496), @"mvCtrY": @(g_mvCtrY6496), @"mvMeanLen": @(g_mvMeanLen6496), @"mvMaxLen": @(g_mvMaxLen6496), @"mvDense": @(g_mvDense6496), @"mvTexW": @(g_mvTexW6496), @"mvTexH": @(g_mvTexH6496), @"mvN": @(g_mvN6496), @"tpMoveStep": @(g_tpMoveStep6496), @"tpMoveMode": @(g_tpMoveMode6496), @"tpStep": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.tpStep"]), @"flBigFrac": @(g_flBigFrac6497), @"flGrid": ([NSString stringWithUTF8String:g_flGrid6497] ?: @""), // 6496/6497 finale MV-Textur + Flow-Feld
        @"visionOK": @([[NSUserDefaults standardUserDefaults] boolForKey:@"px.visionOK"]), // 6396
        @"visionFmt": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.visionFmt"]), // 6396
        @"tempGrid": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.tempGrid"]), // 6388
        @"debugColors": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.debugColors"] ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.debugColors"] : NO), // 6385
        @"reactiveFmt": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.reactiveFmt"]), // 6380
        @"tileInterp": @(g_pInterpFrames), // 6338: Mid-Frames gesamt
        @"flowMs": @([[NSUserDefaults standardUserDefaults] doubleForKey:@"px.flowMsAvg"]), // 6328
        @"reqBr":    @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.bitrateValue"]),
        @"brMode":   @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.bitrateMode"]),
        // 6213: effektive Present-Tiefe, damit die Latenz-Aenderung messbar ist
        @"filterCustom": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.filterCustom"]
                             ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.filterCustom"] : NO),
        @"denoiseFlat": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.denoiseFlat"]
                            ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.denoiseFlat"] : 0.0),
        @"denoiseHook": @(g_pDenoiseHook ? 1 : 0),
        @"clampMode": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.clampMode"]
                         ? [[NSUserDefaults standardUserDefaults] boolForKey:@"px.clampMode"] : NO),
        @"clampAmount": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.clampAmount"]
                           ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.clampAmount"] : 0.6),
        @"clampHook": @(g_pClampHook ? 1 : 0),
        @"filterBlur": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.filterBlur"]
                          ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.filterBlur"] : 0.88),
        @"clarity": @([[NSUserDefaults standardUserDefaults] floatForKey:@"px.clarity"]),
        @"clarityHook": @(g_pClarityHook ? 1 : 0),
        @"clarityGrid": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.clarityGrid"]
                          ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.clarityGrid"] : 3),
        @"swapDepth": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.swapDepth"]
                        ? MAX(2, MIN(4, [[NSUserDefaults standardUserDefaults] integerForKey:@"px.swapDepth"]))
                        : 2),
        @"noFrame":  @((double)(g_pPerfNoFrame - g_pSecLastNoFrame) / dt),
        @"t":        @([[NSDate date] timeIntervalSince1970]),
        @"srcMeta": srcMetaS6473, // 6473 HDR-Quellmetadaten (6539/A12 lokaler Snapshot)
        @"edrPot": @(g_edrPot6473), @"edrCur": @(g_edrCur6473), @"bright": @(g_bright6473), // 6473 UIScreen EDR
        @"decFps": @((double)(g_pDec6473 - g_pSecLastDec6473) / dt), @"mailboxReplace": @((double)(g_fsDrop - g_pSecLastFsDrop6473) / dt), // 6473 Transport + Mailbox-Ersetzungen
        @"uniqOffer": @((double)(g_pUniqOffer6474 - g_pSecLastUniqOffer6474) / dt), @"uniqProc": @((double)(g_pUniqProc6474 - g_pSecLastUniqProc6474) / dt), @"uniqRepl": @((double)(g_pUniqRepl6474 - g_pSecLastUniqRepl6474) / dt), @"dupOffer": @((double)(g_pDupOffer6474 - g_pSecLastDupOffer6474) / dt), @"dupRepl": @((double)(g_pDupRepl6474 - g_pSecLastDupRepl6474) / dt), @"strictFps": @((double)g_confCnt6478 / dt), // 6478 bestaetigte Duplikate/s (global+lokal)
        @"tpMode": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.hdrTestPattern"]), // 6477 Testmuster-Modus
        @"pipeY": pipeYS6480, // 6480 Pipeline-Ausgabe-Luma10 an Musterzentren (6539/A12 lokaler Snapshot)
        @"pipeColor": ([NSString stringWithUTF8String:g_pipeColor6503] ?: @""), @"srcColor": ([NSString stringWithUTF8String:g_srcColor6503] ?: @""), @"colorNames": ([NSString stringWithUTF8String:g_colorNames6503] ?: @""), // 6503/6511 Farbdiagnose
        @"colorDiagErr": @(g_colorDiagErr6503), // 6512
        @"ghostStats": PXGhostStats6506(), // 6506 Ghost-Energie G1..G4 (p50/p95/max in %), curNits, bgNits, n
        @"ghostOff": PXGhostOffStats6507(), // 6507 On/Off-Patch: Rest % in Frames 0..8 nach Ausblenden (median/max), OnNits, BgNits
        @"ghostHud": PXGhostHudStats6508(), // 6508 statisches HUD (Patch+Balken) ueber scrollendem Hintergrund: Rest % Frames 0..3 nach Aus, onRef/barOn
        @"dupMean8": @(g_cmpCnt6478 ? g_sumMean8_6478 / (double)g_cmpCnt6478 : 0.0), @"dupP95": @(g_cmpCnt6478 ? g_sumP95_6478 / (double)g_cmpCnt6478 : 0.0), @"dupMaxCell8": @(g_maxCell8_6478), @"dupClusterAvg": @(g_cmpCnt6478 ? g_sumCluster6478 / (double)g_cmpCnt6478 : 0.0), @"dupClusterMax": @(g_maxCluster6478), @"dupTileMax": @(g_maxTileCluster6478), @"dupHiresMax": @(g_maxHires6478), @"dupHiresCnt": @(g_maxHiresCnt6478), // 6478 Klassifikation v2
        @"dupGlobalOK": @((double)g_globalOKCnt6478 / dt), @"dupLocalRej": @((double)g_localRejCnt6478 / dt), @"dupConf": @((double)g_confCnt6478 / dt), @"dupUniqGlobal": @((double)g_uniqByGlobalCnt6478 / dt), @"auditForced": @((double)(g_pAuditForced6478 - g_pSecLastAuditForced6478) / dt), // 6478 Raten
        @"confMaxMean8": @(g_confMaxMean8_6478), @"confMaxCluster": @(g_confMaxCluster6478), @"confMaxTile": @(g_confMaxTile6478), @"confMaxHires": @(g_confMaxHires6478), @"confMaxCell8": @(g_confMaxCell6478), @"uniqMinCluster": @(g_uniqByGlobalCnt6478 ? g_uniqMinCluster6478 : 0.0), @"uniqMinHires": @(g_uniqByGlobalCnt6478 ? g_uniqMinHires6478 : 0), @"uniqMinMean8": @(g_uniqByGlobalCnt6478 ? g_uniqMinMean8_6478 : 0.0), // 6478 Trennscharfe
        @"gapH0": @((double)g_gapH6478[0]), @"gapH1": @((double)g_gapH6478[1]), @"gapH2": @((double)g_gapH6478[2]), @"gapH3": @((double)g_gapH6478[3]), @"gapH4": @((double)g_gapH6478[4]), @"gapH5": @((double)g_gapH6478[5]), @"gapH6": @((double)g_gapH6478[6]), @"gapMaxW": @(g_gapMaxW6478), // 6478 Output-PTS-Luecken (Histogramm je Fenster)
        @"lateFps": @((double)(g_dbgLate6465 - g_pSecLastLate6478) / dt), @"notReadyFps": @((double)(g_dbgNotReady6465 - g_pSecLastNotReady6478) / dt), @"dupPtsRejFps": @((double)(g_dbgDupPts6466 - g_pSecLastDupPts6478) / dt), // 6478 Drops
        @"rN": @(g_rendRingN6478), @"rP50": @(rP50_6478), @"rP95": @(rP95_6478), @"rP99": @(rP99_6478), @"rMax": @(rMax_6478), @"rOver33": @((double)g_rendOver33W6478), @"rOver40": @((double)g_rendOver40W6478), @"rOver50": @((double)g_rendOver50W6478), // 6478 Render-Perzentile
        @"piperStarted": @((double)(g_pPiperStarted6482 - g_pSecLastPiperStarted6482) / dt), @"piperDeferred": @((double)(g_pPiperDeferred6482 - g_pSecLastPiperDeferred6482) / dt), @"piperInFlight": @(PXPiperBusy()), @"piperPressure": @(g_piperPressure6482 ? 1 : 0), @"piperResultAgeMs": @(g_piperDoneEst6482 > 0 ? fmax(0.0, ([[NSDate date] timeIntervalSinceReferenceDate] - g_piperDoneEst6482) * 1000.0) : -1.0), @"pendingUnique": @(g_hasPendingUnique6482 ? 1 : 0), // 6482 Piper-Attribution
        @"stage1P95": @(s1P95_6482), @"stage2P95": @(s2P95_6482), @"contHWM": @(g_contHWM6482), @"contOverflow": @((double)(g_pContOverflow6482 - g_pSecLastContOverflow6482) / dt), @"ptsMonotonicReject": @((double)(g_dbgDupPts6466 - g_pSecLastDupPts6478) / dt), // 6482 Queue/Rejects
        @"p95_1s": @(p951s6483), @"calmWins": @(g_calmWins6483), @"rOver33RunMax": @(g_over33RunMaxW6483), @"evN": @(g_evCount6483), @"winN": @(g_winRendN6483), // 6483 1s-Fenster + Burst
        @"inN": @(g_inCount6484), @"piperSlowResume": @(g_piperSlowResume6484 ? 1 : 0), // 6484
        @"a64": PXA64PerfSnapshot(), // A64.20: V2-Init CoreML-Prototyp (Default aus)
        @"hcr": PXHcrPerfSnapshot(), // IQ-014: HEVC-Restoration v1 (CoreML Luma, Default aus)
        @"ptsGrid": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.ptsGrid"]), @"slotSkip": @((double)(g_pSlotSkip6485 - g_pSecLastSlotSkip6485) / dt), @"monotonicFix": @((double)(g_pMonotonicFix6485 - g_pSecLastMonotonicFix6485) / dt), @"phaseErrMs": @(g_lastPhaseErrMs6485), @"gridSlot": @(g_lastSlot6485), // 6485 PTS-Gitter
        @"outN": @(g_outCount6486), @"rawSlot": @(g_lastRawSlot6485), @"monoFixLast": @(g_lastMonotonicFixed6485), // 6486
        @"shed6487": @(g_shedLast6487), @"shedFps": @((double)(g_pShed6487 - g_pSecLastShed6487) / dt), @"stage2Shed": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.stage2Shed"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.stage2Shed"] : 0), // 6487/6488 Default aus
        @"lookContrast": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookContrast"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookContrast"] : 1.0), @"lookPivot": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookPivot"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookPivot"] : 203.0), // 6489
        @"tInMean": @(g_tInNw6490 ? g_tInMeanSum6490 / (double)g_tInNw6490 : 0.0), @"tOutMean": @(g_tOutNw6490 ? g_tOutMeanSum6490 / (double)g_tOutNw6490 : 0.0), @"tInFrac": @(g_tInNw6490 ? g_tInFracSum6490 / (double)g_tInNw6490 : 0.0), @"tOutFrac": @(g_tOutNw6490 ? g_tOutFracSum6490 / (double)g_tOutNw6490 : 0.0), @"tInP95Max": @(g_tInP95Max6490), @"tOutP95Max": @(g_tOutP95Max6490), @"tNIn": @(g_tInNw6490), @"tNOut": @(g_tOutNw6490), @"tRatio": @(g_tInNw6490 && g_tOutNw6490 && g_tInMeanSum6490 > 1e-9 ? (g_tOutMeanSum6490 / (double)g_tOutNw6490) / (g_tInMeanSum6490 / (double)g_tInNw6490) : 0.0), // 6490 temporale Stabilitaet Input vs Output
        @"srcP1": @(hP1_6492), @"srcP10": @(hP10_6492), @"srcP50": @(hP50_6492), @"srcP90": @(hP90_6492), @"srcP95": @(hP95_6492), @"srcP99": @(hP99_6492), @"srcP999": @(hP999_6492), @"srcPct203": @(hPct203_6492), @"srcPct400": @(hPct400_6492), @"srcPct600": @(hPct600_6492), @"srcHistN": @(g_srcHistN6492), // 6492 Quell-Nits (decodierter Input)
        @"lookClarity": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookClarity"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookClarity"] : 0.0), @"lookToe": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookToe"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookToe"] : 0.0), // 6492
        @"lookMapStrength": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookMapStrength"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookMapStrength"] : 0.0), // 6494 (default OFF: IQ-014 round56)
        @"noiseTone": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.noiseTone"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.noiseTone"] : 0.0),
        @"noiseToneCodes": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.noiseToneCodes"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.noiseToneCodes"] : 4.0),
        @"lookLocalContrast": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookLocalContrast"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookLocalContrast"] : 0.0), // 6504
        @"lookRefStrength": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookRefStrength"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookRefStrength"] : 0.0), // 6513
        @"lookRefTone": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.lookRefTone"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.lookRefTone"] : 0.0), // 6516
        @"paeOn": @(g_paeOn6517), @"paeN": @(g_paeN6517), @"paeConf": @(g_paeConf6517), @"paeStrength": @(g_paeStrength6517), @"paeTarget": @(g_paeTargetStr6517), @"paeValid": @(g_paeValid6517), @"paeWsX": @(g_paeWsX6517), @"paeWsY": @(g_paeWsY6517), @"paeMeasX": @(g_paeMeasX6517), @"paeMeasY": @(g_paeMeasY6517), @"paeDxy": @(g_paeDxyFull6517), @"paeSpread": @(g_paeSpread6517), @"paeGainR": @(g_paeGainR6517), @"paeGainB": @(g_paeGainB6517), @"paeP10": @(g_paeP10_6517), @"paeP50": @(g_paeP50_6517), @"paeP90": @(g_paeP90_6517), @"paeP99": @(g_paeP99_6517), @"paeChroma": @(g_paeChroma6517), @"paeVeg": @(g_paeVeg6517), @"paeSky": @(g_paeSky6517), @"paeSkin": @(g_paeSkin6517), @"paeNeutralFrac": @(g_paeNeutralFrac6517), @"paeCut": @(g_paeCut6517), @"paeUpdates": @(g_paeUpdates6517), // 6517 PAE
        @"ptEnabled": @(g_ptEnabledLast6525), @"ptValid": @(PXPT6525ValidCount()), @"ptPhaseMask": @(g_ptPhaseMask6525), @"ptUpdates": @((double)g_ptUpdates6525), @"ptPreMs": @(g_ptPhaseMs6525[0]), @"ptPostMs": @(g_ptPhaseMs6525[1]), @"ptTemporalMs": @(g_ptPhaseMs6525[2]), @"ptSpatialMs": @(g_ptPhaseMs6525[3]), @"ptFilterMs": @(g_ptPhaseMs6525[4]), @"ptDetailMs": @(g_ptPhaseMs6525[5]), @"ptAnalysisMs": @(g_ptPhaseMs6525[6]), @"ptStoreMs": @(g_ptPhaseMs6525[7]), @"ptTotalGpuMs": @(PXPT6525Total()), @"ptS1CpuMs": @(g_ptCpu1Ms6525), @"ptS2CpuMs": @(g_ptCpu2Ms6525), // 6525 Diagnose-Split-Timing
        @"texHPMode": @(g_texHPMode6526), @"texHPBuildN": @((double)g_texHPBuilds6526), @"texHPFallbackN": @(g_texHPFallback6526), // 6526 Unified Detail/RCAS HP-Map
        @"a45Mode": @(g_a45ModeLastA45), @"a45ConflictFrames": @((double)g_a45ConflictFramesA45), @"a45EdgeAABypass": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.a45EdgeAABypass"]), @"a45RefineBypass": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.a45RefineBypass"]), @"a45DetailFlatGateBypass": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.a45DetailFlatGateBypass"]), @"a45TempAutoExp": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.a45TempAutoExp"]), // A45 Diagnose
        @"rcasMode": @(g_rcasA47Mode), @"gateFresh": @(g_gateMapFreshA46), @"piperOn": @([[NSUserDefaults standardUserDefaults] integerForKey:@"px.piperOnA46"]), // A47 Reset: Scharfstufe (1=RCAS-A46 adaptiv, 0=Fallback px_rcas), GateMap-Frische, Piper-Schalter
        @"scalerMode": @(g_tLogScalerMode), @"tLogMode": @(g_tLogScalerMode), @"tMvX": @(g_tLogMvScaleX), @"tMvY": @(g_tLogMvScaleY), @"tJitX": @(g_tLogJitX), @"tJitY": @(g_tLogJitY), @"tJitMvKnown": @(g_tLogJitMvKnown), @"tJitMvs": @(g_tLogJitMVs), @"tDepthMode": @(g_tLogDepthMode), @"tDepthFmt": @(g_tLogDepthFmt), // A63.0 Temporal-Diagnose
        @"pcEnabled": @(g_pcEnabledLast6534), @"pcCounterOK": @(g_pcCounterOK6534), @"pcValid": @(g_pcValidLast6534), @"pcUpdates": pcSnap6534[@"framesValid"], @"pcDropped": pcSnap6534[@"framesDropped"], @"pcCb1Ms": pcSnap6534[@"cb1Ms"], @"pcCb2Ms": pcSnap6534[@"cb2Ms"], @"pcTemporalInclMs": pcSnap6534[@"temporalInclEmaMs"], @"pcSpatialInclMs": pcSnap6534[@"spatialInclEmaMs"], @"pcStage1PassSumMs": pcSnap6534[@"stage1PassSumMs"], @"pcStage2PassSumMs": pcSnap6534[@"stage2PassSumMs"], @"pcStage1ResidualMs": pcSnap6534[@"stage1ResidualMs"], @"pcStage2ResidualMs": pcSnap6534[@"stage2ResidualMs"], @"pcYuvMs": pcSnap6534[@"yuvEmaMs"], @"pcStoreMs": pcSnap6534[@"storeEmaMs"], @"pcSumMs": @([pcSnap6534[@"yuvEmaMs"] doubleValue] + [pcSnap6534[@"storeEmaMs"] doubleValue]), @"pcPasses": pcSnap6534[@"passes"], // 6534 Pass-Timing-Inventur
        @"storeNeutral": @(g_storeNeutralSel6523), @"storeNeutralFast": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.storeNeutralFast"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.storeNeutralFast"] : 1), @"texNbrDiag": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texNbrDiag"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.texNbrDiag"] : 0), // 6523
        @"texGateTL": @(g_gateLowUse6520), @"texGateTH": @(g_gateHighUse6520), @"texGateAuto": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texAutoGate"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.texAutoGate"] : 1), @"texGateTLema": @(g_gateTL6520), @"texGateTHema": @(g_gateTH6520), @"texG50": @(g_gateG50_6520), @"texG85": @(g_gateG85_6520), @"texGateMean": @(g_gateMean6520), @"texGateP25": @(g_gateP25_6520), @"texGateP50": @(g_gateP50_6520), @"texGateP75": @(g_gateP75_6520), @"texGateOpen": @(g_gateOpenFrac6520), @"texGateUpdates": @(g_gateUpdates6520), @"texGateRate": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texGateUpdateRate"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.texGateUpdateRate"] : 8), // 6520
        @"texNbrWeightMean": @(g_texNbrWeightMean6522), @"texNbrCorrMean": @(g_texNbrCorrMean6522), @"texNbrDeltaRMS": @(g_texNbrDeltaRMS6522), @"texFusedNeighborCorrection": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texFusedNeighborCorrection"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.texFusedNeighborCorrection"] : 1), @"texFusedNeighborBeta": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texFusedNeighborBeta"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.texFusedNeighborBeta"] : 0.35), @"texFusedNeighborSigmaR": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texFusedNeighborSigmaR"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.texFusedNeighborSigmaR"] : 0.012), // 6522
        @"texEdgeFrac": @(g_texEdgeFrac6519), @"texGradMean": @(g_texGradMean6519), @"texDiagRateSet": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texDiagRate"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.texDiagRate"] : 8), @"texAdaptiveDetail": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texAdaptiveDetail"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.texAdaptiveDetail"] : 1), @"texAdaptiveRCAS": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texAdaptiveRCAS"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.texAdaptiveRCAS"] : 1), @"texDetailFlatScale": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texDetailFlatScale"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.texDetailFlatScale"] : 0.30), @"texDetailEdgeScale": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texDetailEdgeScale"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.texDetailEdgeScale"] : 1.00), @"texRCASFlat": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texRCASFlat"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.texRCASFlat"] : 0.05), @"texRCASEdge": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texRCASEdge"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.texRCASEdge"] : 0.20), @"texGateLow": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texGateGradientLow"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.texGateGradientLow"] : 0.006), @"texGateHigh": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texGateGradientHigh"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.texGateGradientHigh"] : 0.030), // 6519
        @"texHF_A": @(g_texHF_A6518), @"texHF_B": @(g_texHF_B6518), @"texHF_D": @(g_texHF_D6518), @"texHF_P": @(g_texHF_P6518), @"texFlatSigma": @(g_texFlatSigma6518), @"texChromaRes": @(g_texChromaRes6518), @"texTemporalRes": @(g_texTemporalRes6518), @"texEdgePreserve": @(g_texEdgePreserve6518), @"texMotion": @(g_texMotion6518), @"texFlatFrac": @(g_texFlatFrac6518), @"texDiagN": @(g_texDiagN6518), @"texDiagUpdates": @(g_texDiagUpdates6518), @"texDiagTmp": @(g_texDiagTmp6518), @"texSpatialEnabled": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texSpatialEnabled"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.texSpatialEnabled"] : 0), @"texSpatialFused": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texSpatialFused"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.texSpatialFused"] : 1), // 6521 @"texSpatialStrength": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texSpatialStrength"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.texSpatialStrength"] : 0.0), @"texChromaStrength": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texChromaStrength"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.texChromaStrength"] : 0.0), @"texTemporalEnabled": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texTemporalEnabled"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.texTemporalEnabled"] : 0), @"texTemporalMaxAlpha": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.texTemporalMaxAlpha"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.texTemporalMaxAlpha"] : 0.12), // 6518 TIE
        @"spatFallback": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.spatFallback"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.spatFallback"] : 0), @"liveSnapshot": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.liveSnapshot"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.liveSnapshot"] : 0), @"perfRings": @([[NSUserDefaults standardUserDefaults] objectForKey:@"px.perfRings"] ? [[NSUserDefaults standardUserDefaults] integerForKey:@"px.perfRings"] : 0), // 6488
        @"vuiOK": @(g_vui6474OK), @"vuiSig": @(g_vuiSigType6474), @"vuiFull": @(g_vuiRange6474), @"vuiColDesc": @(g_vuiColDesc6474), @"vuiPrim": @(g_vuiPrim6474), @"vuiXfer": @(g_vuiXfer6474), @"vuiMat": @(g_vuiMat6474), @"spsW": @(g_spsW6474), @"spsH": @(g_spsH6474), @"spsBit": @(g_spsBit6474), @"spsId": @(g_spsId6474), @"spsChg": @(g_spsChg6474), @"spsHex": spsHexS6474, @"codec265": @(g_codec2656474), // 6474 Bitstream-Wahrheit (6539/A12 lokaler Snapshot)
        @"srcMeta0": srcMeta0S6474, @"outMeta": outMetaS6474, // 6474 pristine f0-f2 + Output-FD (6539/A12 lokale Snapshots)
        @"scrPot": @(g_scrPot6474), @"scrCur": @(g_scrCur6474), @"refMode": @(g_refMode6474), @"layerReady": @(g_layerReady6474), @"layerTb": @(g_layerTb6474), @"layerGrav": layerGravS6474, // 6474 Fenster-Screen + Layer
        @"dupReuse": @((double)(g_pDupReuse6475 - g_pSecLastDupReuse6475) / dt), @"dupReuseImm": @((double)(g_pDupReuseImm6475 - g_pSecLastDupReuseImm6475) / dt), @"dupListMax": @(g_dupListMax6475w), @"dupQueued": @((double)(g_pDupQueued6475 - g_pSecLastDupQueued6475) / dt), @"dupDropped": @((double)(g_pDupDropped6475 - g_pSecLastDupDropped6475) / dt), @"dupOverflow": @((double)(g_pDupOverflow6475 - g_pSecLastDupOverflow6475) / dt), @"dupUnmatched": @((double)(g_pDupUnmatched6475 - g_pSecLastDupUnmatched6475) / dt), // 6475 Reuse-Buchhaltung
        @"contUniq": @((double)(g_pContUniq6479 - g_pSecLastContUniq6479) / dt), @"contDup": @((double)(g_pContDup6479 - g_pSecLastContDup6479) / dt), @"contRunMax": @(g_contRunMax6479), @"auditDeferred": @((double)(g_pAuditDeferred6479 - g_pSecLastAuditDeferred6479) / dt), // 6479 Continuity + Audit-Schutz
        @"outMetaFirst": outMetaFirstS6475, // 6475 erster Enqueue-Metadatensatz (6539/A12 lokaler Snapshot)
        @"streamDiag": PXStreamDiagSnapshot(), // A64.7c nur Metadaten (pref px.streamDiag Default aus)
    };
    // IQ-014 Exp1: videoRx-Snapshot nur im 1s-Perf-Pfad pollen (kein Hotpath).
    // Fenster Buckets 10..69 = erste 60s nach 10s Warm-up; windowValid erst
    // wenn Fenster vollstaendig und Slots noch nicht ueberschrieben.
    {
        ChiakiVideoRxSnapshot rxSnap;
        if (chiaki_session_bridge_get_video_rx_snapshot(&rxSnap)) {
            NSMutableDictionary *md = [d mutableCopy];
            NSMutableArray *br = [NSMutableArray arrayWithCapacity:60];
            for (int64_t bi = 10; bi <= 69; bi++) {
                size_t slot = (size_t)(bi % CHIAKI_VIDEO_RX_BUCKET_COUNT);
                uint64_t bytes = (rxSnap.bucket_index[slot] == bi) ? rxSnap.bucket_bytes[slot] : 0;
                [br addObject:@(bytes * 8)];
            }
            // Bucket 69 ist bei currentIndex==69 noch offen -> erst ab 70 komplett.
            // Fenster 10..69 bleibt bis currentIndex 265 im 256er-Ring erhalten;
            // danach Slot-Inhalte einer neueren Runde nicht als Null fehldeuten.
            BOOL winValid = rxSnap.current_bucket_index >= 70 && rxSnap.current_bucket_index <= 265;
            for (int64_t bi = 10; winValid && bi <= 69; bi++) {
                size_t slot = (size_t)(bi % CHIAKI_VIDEO_RX_BUCKET_COUNT);
                if (rxSnap.bucket_index[slot] > bi) winValid = NO; // neuere Runde im Slot -> Fenster ueberschrieben
            }
            md[@"videoRx"] = @{
                @"epoch": @(rxSnap.session_epoch),
                @"monotonicUs": @(rxSnap.monotonic_us),
                @"auCount": @(rxSnap.au_count),
                @"auBytesCallbackAccepted": @(rxSnap.au_bytes_callback_accepted),
                @"auFlushSuccess": @(rxSnap.au_flush_success),
                @"auCallbackAccepted": @(rxSnap.au_callback_accepted),
                @"fecRecoveredAu": @(rxSnap.fec_recovered_au),
                @"fecRecoveredSourceUnits": @(rxSnap.fec_recovered_source_units),
                @"fecFailedAu": @(rxSnap.fec_failed_au),
                @"flushFailedAu": @(rxSnap.flush_failed_au),
                @"refRepairAu": @(rxSnap.ref_repair_au),
                @"lostAuCum": @(rxSnap.lost_au_cum),
                @"idrCount": @(rxSnap.idr_count),
                @"craCount": @(rxSnap.cra_count),
                @"idrAuBytesSum": @(rxSnap.idr_au_bytes_sum),
                @"idrAuBytesMax": @(rxSnap.idr_au_bytes_max),
                @"profileHeaderBytes": @(rxSnap.profile_header_bytes),
                @"unitsTotal": @(rxSnap.units_total), // IQ-014 bwLoss test: console FEC parity sums
                @"unitsFec": @(rxSnap.units_fec),
                @"profileSwitchCount": @(rxSnap.profile_switch_count),
                @"profileIndexStart": @(rxSnap.profile_index_start),
                @"profileIndexEnd": @(rxSnap.profile_index_end),
                @"firstAuMonoUs": @(rxSnap.first_au_mono_us),
                @"lastAuMonoUs": @(rxSnap.last_au_mono_us),
                @"currentIndex": @(rxSnap.current_bucket_index),
                @"windowStartIndex": @(10),
                @"windowEndIndex": @(69),
                @"windowValid": @(winValid),
                @"bucketWindowValid": @(rxSnap.bucket_window_valid),
                @"oneSecondBitrateBps": br,
            };
            d = md;
        }
    }
    g_pSecLastBusy = g_pPerfBusy;
    g_pSecLastNoFrame = g_pPerfNoFrame;
    g_pSecLastAvEnq = g_pAvEnq;
    g_pSecLastDupSkip = g_pDupSkip; // 6407
    g_pSecLastDec6473 = g_pDec6473; g_pSecLastFsDrop6473 = g_fsDrop; // 6473
    g_pSecLastUniqOffer6474 = g_pUniqOffer6474; g_pSecLastUniqProc6474 = g_pUniqProc6474; g_pSecLastUniqRepl6474 = g_pUniqRepl6474; g_pSecLastDupOffer6474 = g_pDupOffer6474; g_pSecLastDupRepl6474 = g_pDupRepl6474; g_pSecLastStrict6474 = g_strictCnt6474; // 6474
    g_dCnt6474 = 0; g_uCnt6474 = 0; g_strictCnt6474 = 0; g_dSumMean6474 = 0; g_dSumFrac6474 = 0; g_dSumShift6474 = 0; g_dMaxMean6474 = 0; g_dMaxFrac6474 = 0; g_uSumMean6474 = 0; g_uSumFrac6474 = 0; g_uSumShift6474 = 0; g_uMinMean6474 = 1e9; g_uMinFrac6474 = 1e9; // 6474 Fenster-Reset
    g_pSecLastDupReuse6475 = g_pDupReuse6475; g_pSecLastDupQueued6475 = g_pDupQueued6475; g_pSecLastDupDropped6475 = g_pDupDropped6475; g_pSecLastDupOverflow6475 = g_pDupOverflow6475; g_pSecLastDupUnmatched6475 = g_pDupUnmatched6475; // 6475
    g_pSecLastDupReuseImm6475 = g_pDupReuseImm6475; g_dupListMax6475w = 0; // 6476
    g_pSecLastAuditForced6478 = g_pAuditForced6478; g_pSecLastLate6478 = g_dbgLate6465; g_pSecLastNotReady6478 = g_dbgNotReady6465; g_pSecLastDupPts6478 = g_dbgDupPts6466; // 6478 Deltas
    g_pSecLastContUniq6479 = g_pContUniq6479; g_pSecLastContDup6479 = g_pContDup6479; g_pSecLastAuditDeferred6479 = g_pAuditDeferred6479; g_contRunMax6479 = 0; // 6479 Fenster
    g_pSecLastPiperStarted6482 = g_pPiperStarted6482; g_pSecLastPiperDeferred6482 = g_pPiperDeferred6482; g_pSecLastContOverflow6482 = g_pContOverflow6482; g_contHWM6482 = 0; // 6482 Fenster
    g_winRendN6483 = 0; g_over33RunW6483 = 0; g_over33RunMaxW6483 = 0; // 6483 Fenster
    g_pSecLastSlotSkip6485 = g_pSlotSkip6485; g_pSecLastMonotonicFix6485 = g_pMonotonicFix6485; // 6485 Fenster
    g_pSecLastShed6487 = g_pShed6487; // 6487 Fenster
    g_tInMeanSum6490 = 0; g_tOutMeanSum6490 = 0; g_tInFracSum6490 = 0; g_tOutFracSum6490 = 0; g_tInNw6490 = 0; g_tOutNw6490 = 0; g_tInP95Max6490 = 0; g_tOutP95Max6490 = 0; // 6490 Fenster
    memset(g_srcHist6492, 0, sizeof(g_srcHist6492)); g_srcHistN6492 = 0; // 6492 Histogramm-Fenster
    g_cmpCnt6478 = 0; g_globalOKCnt6478 = 0; g_localRejCnt6478 = 0; g_confCnt6478 = 0; g_uniqByGlobalCnt6478 = 0; g_sumMean8_6478 = 0; g_sumP95_6478 = 0; g_maxMean8_6478 = 0; g_maxP95_6478 = 0; g_maxCell8_6478 = 0; g_sumCluster6478 = 0; g_maxCluster6478 = 0; g_maxTileCluster6478 = 0; g_maxHires6478 = 0; g_maxHiresCnt6478 = 0; g_confMaxMean8_6478 = 0; g_confMaxCluster6478 = 0; g_confMaxTile6478 = 0; g_confMaxHires6478 = 0; g_confMaxCell6478 = 0; g_uniqMinCluster6478 = 1e9; g_uniqMinMean8_6478 = 1e9; g_uniqMinHires6478 = 1000000;
    for (int gi6478 = 0; gi6478 < 7; gi6478++) g_gapH6478[gi6478] = 0; g_gapMaxW6478 = 0; g_rendOver33W6478 = 0; g_rendOver40W6478 = 0; g_rendOver50W6478 = 0; // 6478 Fenster-Reset
    g_enqGapMaxMs = 0; // 6409
    g_pSecLastAvDrop = g_pAvDrop;
    // 6202: write off the display-link thread. A synchronous disk write once per
    // second on the main run loop can stall input handling for tens of ms.
    dispatch_async(dispatch_get_main_queue(), ^{ // 6473/6474 EDR-Headroom, Fenster-Screen, Layer-Status auf Main-Thread
        UIScreen *scr6473 = UIScreen.mainScreen;
        @try {
            for (UIScene *scn in UIApplication.sharedApplication.connectedScenes) {
                if (![scn isKindOfClass:[UIWindowScene class]]) continue;
                UIWindowScene *ws = (UIWindowScene *)scn;
                UIWindow *kw = ws.keyWindow ?: ws.windows.firstObject;
                if (kw.screen) { scr6473 = kw.screen; break; }
            }
        } @catch (NSException *e6474) {}
        if (scr6473) {
            g_edrPot6473 = scr6473.potentialEDRHeadroom; g_edrCur6473 = scr6473.currentEDRHeadroom; g_bright6473 = scr6473.brightness;
            g_scrPot6474 = g_edrPot6473; g_scrCur6474 = g_edrCur6473;
            if ([scr6473 respondsToSelector:NSSelectorFromString(@"referenceDisplayModeStatus")]) { @try { g_refMode6474 = [[scr6473 valueForKey:@"referenceDisplayModeStatus"] intValue]; } @catch (NSException *e6474b) {} }
        }
        AVSampleBufferDisplayLayer *lay6474 = g_pAvLayer;
        if (lay6474) { g_layerReady6474 = lay6474.isReadyForDisplay ? 1 : 0; NSString *gravS6474 = [lay6474.videoGravity copy] ?: @""; @synchronized ([NSNull null]) { g_layerGrav6474 = gravS6474; } g_layerTb6474 = (lay6474.controlTimebase != NULL) ? 1 : 0; }
    });
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        NSString *docs = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
        if (!docs.length) return;
        NSData *json = [NSJSONSerialization dataWithJSONObject:d options:0 error:nil];
        if (json) [json writeToFile:[docs stringByAppendingPathComponent:@"perf.json"] atomically:YES];
        if (evOut6483) { NSData *evj6483 = [NSJSONSerialization dataWithJSONObject:evOut6483 options:0 error:nil]; if (evj6483) [evj6483 writeToFile:[docs stringByAppendingPathComponent:@"events.json"] atomically:YES]; }
        if (inOut6484) { NSData *inj6484 = [NSJSONSerialization dataWithJSONObject:inOut6484 options:0 error:nil]; if (inj6484) [inj6484 writeToFile:[docs stringByAppendingPathComponent:@"inputs.json"] atomically:YES]; }
        if (outOut6486) { NSData *outj6486 = [NSJSONSerialization dataWithJSONObject:outOut6486 options:0 error:nil]; if (outj6486) [outj6486 writeToFile:[docs stringByAppendingPathComponent:@"outputs.json"] atomically:YES]; }
    });
    g_pSecTicks = 0; g_pSecPresents = 0; g_pSecInterp = 0; g_pSecRenderMs = 0;
    g_pSecStart = now;
}

static void PXPerfAccount(CFAbsoluteTime t0, CFAbsoluteTime tSubmitted, CFAbsoluteTime tDone) {    double renderMs = (tSubmitted - t0) * 1000.0;
    double totalMs = (tDone - t0) * 1000.0;
    g_pPerfSumRenderMs += renderMs;
    g_pPerfSumTotalMs += totalMs;
    if (renderMs > g_pPerfMaxRenderMs) g_pPerfMaxRenderMs = renderMs;
    if (totalMs > g_pPerfMaxTotalMs) g_pPerfMaxTotalMs = totalMs;
    g_pPerfWindowFrames++;
    g_pSecPresents++;
    g_pSecRenderMs = renderMs;
    if (g_pPerfWindowFrames >= 120) {
        double avgRender = g_pPerfSumRenderMs / (double)g_pPerfWindowFrames;
        double avgTotal = g_pPerfSumTotalMs / (double)g_pPerfWindowFrames;
        uint64_t dTicks = g_pPerfTicks - g_pPerfLastTicks;
        uint64_t dBusy = g_pPerfBusy - g_pPerfLastBusy;
        uint64_t dNoFr = g_pPerfNoFrame - g_pPerfLastNoFrame;
        uint64_t dRepl = g_pPerfReplaced - g_pPerfLastReplaced;
        uint64_t dLate = g_pPerfLateTicks - g_pPerfLastLate;
        os_log(g_vdec_log,
               "[Perf] %llu frames: ticks=%llu busy=%llu noFrame=%llu replaced=%llu late=%llu",
               (unsigned long long)g_pPerfWindowFrames,
               (unsigned long long)dTicks, (unsigned long long)dBusy,
               (unsigned long long)dNoFr, (unsigned long long)dRepl,
               (unsigned long long)dLate);
        os_log(g_vdec_log, "[Perf] render=%.1f/%.1fms total=%.1f/%.1fms",
               avgRender, g_pPerfMaxRenderMs, avgTotal, g_pPerfMaxTotalMs);
        NSUserDefaults *perfDefaults = [NSUserDefaults standardUserDefaults];
        [perfDefaults setInteger:(NSInteger)dTicks forKey:@"px.perfTicks"];
        [perfDefaults setInteger:(NSInteger)g_pPerfWindowFrames forKey:@"px.perfPresented"];
        [perfDefaults setInteger:(NSInteger)dBusy forKey:@"px.perfBusy"];
        [perfDefaults setInteger:(NSInteger)dNoFr forKey:@"px.perfNoFrame"];
        [perfDefaults setInteger:(NSInteger)dRepl forKey:@"px.perfReplaced"];
        [perfDefaults setInteger:(NSInteger)dLate forKey:@"px.perfLate"];
        [perfDefaults setFloat:(float)avgRender forKey:@"px.perfAvgMs"];
        [perfDefaults setFloat:(float)g_pPerfMaxRenderMs forKey:@"px.perfMaxMs"];
        [perfDefaults setFloat:(float)avgTotal forKey:@"px.perfAvgTotalMs"];
        [perfDefaults setFloat:(float)g_pPerfMaxTotalMs forKey:@"px.perfMaxTotalMs"];
        // 6139: interpolated presents per 120 real presents. ~120 means every
        // display tick got a frame (120 fps out of a 60 fps stream); ~0 means
        // frame generation is not producing anything.
        [perfDefaults setInteger:(NSInteger)g_pFgWin forKey:@"px.fgWin"];
        g_pFgWin = 0;
        if (g_pFgTimed > 0) {
            [perfDefaults setFloat:(float)(g_pFgSumMs / (double)g_pFgTimed) forKey:@"px.fgAvgMs"];
            [perfDefaults setFloat:(float)g_pFgMaxMs forKey:@"px.fgMaxMs"];
        }
        g_pFgSumMs = 0.0; g_pFgMaxMs = 0.0; g_pFgTimed = 0;
        g_pPerfLastTicks = g_pPerfTicks;
        g_pPerfLastBusy = g_pPerfBusy;
        g_pPerfLastNoFrame = g_pPerfNoFrame;
        g_pPerfLastReplaced = g_pPerfReplaced;
        g_pPerfLastLate = g_pPerfLateTicks;
        g_pPerfSumRenderMs = 0;
        g_pPerfMaxRenderMs = 0;
        g_pPerfSumTotalMs = 0;
        g_pPerfMaxTotalMs = 0;
        g_pPerfWindowFrames = 0;
    }
}

// ---------------------------------------------------------------------------
// 6116: MetalFX Spatial as the *final* upscaler of the libplacebo path.
//
// libplacebo keeps doing everything it did before (PQ->SDR tone mapping, HQ
// colour map, deband, Photoreal shader with the live grade/LUT/grain), but
// renders into an SDR BGRA8 offscreen texture that is source-sized with the
// video letterboxed into the drawable aspect (1920x1440 for 1080p into 4:3,
// i.e. 1:1 horizontally). MetalFX Spatial then scales that texture to the
// CAMetalLayer drawable and the drawable is presented directly.
//
// MetalFX therefore replaces ONLY the EWA upscaler at the very end. No
// colour/contrast/saturation/gamma/lift/LUT/grain/deband value is touched and
// no extra sharpening is added. If anything fails (no drawable, no device,
// format missing, scaler init), this returns NO and the caller runs the exact
// 6115 swapchain path instead, so a missing MetalFX never black-screens.
static pl_tex g_pMfxTex;
static int g_pMfxTexW, g_pMfxTexH;
// 6127: -1 = undecided, 0 = 8-bit BGRA8, 1 = 16-bit RGBA16Float intermediate.
// Decided once per stream: 16-bit is only attempted when the zero-copy export
// path is available, and every failure falls back to 8-bit instead of
// disabling MetalFX.
static int g_pMfx16Mode = -1;
// 6117: when VK_EXT_metal_objects is available, libplacebo's BGRA8 offscreen
// texture is exported as an id<MTLTexture> and MetalFX samples it directly
// (zero CPU copies). Otherwise the 6116 download/upload path is used.
static id<MTLTexture> g_pMfxDirectTex;
static BOOL g_pMfxDirect;
static id<MTLDevice> g_pMfxDev;
static id<MTLCommandQueue> g_pMfxQueue;
static id<MTLFXSpatialScaler> g_pMfxScaler;
static id<MTLTexture> g_pMfxIn[2];
static int g_pMfxInW, g_pMfxInH, g_pMfxInIdx;
static id<MTLTexture> g_pMfxOut;
static int g_pMfxOutW, g_pMfxOutH;
static id<MTLTexture> g_pMfxShot;
static int g_pMfxShotW, g_pMfxShotH;
static BOOL g_pMfxShot16;
// 6124 diagnostic: split-screen reference. The same frame is rendered a second
// time with the plain libplacebo scaler into a full-resolution offscreen, so a
// single captured frame shows lanczos (left) next to MetalFX (right) with
// identical grading, lighting and content. Off by default; costs a second
// upscale and is only meant for judging the upscaler.
static pl_tex g_pMfxFull;
static id<MTLTexture> g_pMfxFullTex;
static int g_pMfxFullW, g_pMfxFullH;
// 6124: lossless readback of the lanczos reference (final_ref.png), captured
// from the very same frame as the MetalFX image (final.png).
static id<MTLTexture> g_pRefShot;
static int g_pRefShotW, g_pRefShotH;
static void *g_pMfxStage;
static size_t g_pMfxStageSize;
static dispatch_semaphore_t g_pMfxSem;
static BOOL g_pMfxFailed;
static int g_pMfxConsecFails;
// 6122: soft-miss backoff. A stalled stream (game paused, network hiccup)
// makes -nextDrawable return nil; that must never disable MetalFX for the
// rest of the session, so soft misses only skip frames and retry.
static int g_pMfxSkipTicks;
static int g_pMfxSoftFails;
static uint64_t g_pMfxFrames;
static BOOL g_pMfxLoggedOK;
static BOOL g_pMfxLoggedNoDrawable;
// 6120: last failure point, persisted to px.mfxFail so a remote tester can
// see exactly where the MetalFX path bailed out without needing syslog.
static int g_pMfxFailCode;
static int g_pMfxMode;

static void PXMfxFail(int code, const char *what) {
    if (g_pMfxFailCode == code) return;
    g_pMfxFailCode = code;
    [[NSUserDefaults standardUserDefaults] setInteger:code forKey:@"px.mfxFail"];
    os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                     "[MetalFX] fail code %d (%{public}s)", code, what);
}

static void PXMfxModeSet(int mode) {
    if (g_pMfxMode == mode) return;
    g_pMfxMode = mode;
    [[NSUserDefaults standardUserDefaults] setInteger:mode forKey:@"px.mfxMode"];
    [[NSUserDefaults standardUserDefaults] setInteger:0 forKey:@"px.mfxFail"];
    g_pMfxFailCode = 0;
    os_log(g_vdec_log, "[MetalFX] mode=%{public}d (1=direct export, 2=CPU download)", mode);
}

// 6123: the drawable is not always BGRA8. MoltenVK follows the CAMetalLayer,
// and the layer ends up 10-bit (bgr10a2) whenever the libplacebo swapchain
// was (re)built with a 10-bit target - which happens after a live update
// (measured: only then does a plain blit fail, because blits require identical
// pixel formats). Drawing the MetalFX result with a fullscreen quad converts
// any 8-bit source into whatever the drawable is, so MetalFX never depends on
// the swapchain colour depth.
// 6129: pipelines are cached per colour-attachment format. The drawable, the
// 16-bit capture target and the RGBA8 scene targets all use different formats;
// a single-slot cache would rebuild (and recompile the Metal library) on every
// switch, so there are four slots.
static id<MTLRenderPipelineState> g_pMfxPipes[4];
static MTLPixelFormat g_pMfxPipeFmts[4];
static int g_pMfxPipeNext;

static const char *kMfxBlitMSL =
    // 6175: the fragment stage now does contrast-adaptive sharpening on the
    // UPSCALED image, at output resolution. Sharpening before the upscale (the
    // 6166 photoreal shader) can only sharpen what the 1080p stream carries;
    // here the detail MetalFX created is what gets local contrast, which is
    // where perceived sharpness comes from. The amplitude is clamped by the
    // local min/max window, so flat areas and the PQ highlight roll-off stay
    // untouched and nothing rings or clips.
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct VOut { float4 pos [[position]]; float2 uv; };\n"
    "vertex VOut mfxvs(uint vid [[vertex_id]]) {\n"
    "    float2 p[3] = { float2(-1.0,-1.0), float2(3.0,-1.0), float2(-1.0,3.0) };\n"
    "    float2 t[3] = { float2(0.0,1.0), float2(2.0,1.0), float2(0.0,-1.0) };\n"
    "    VOut o; o.pos = float4(p[vid], 0.0, 1.0); o.uv = t[vid]; return o;\n"
    "}\n"
    "fragment float4 mfxfs(VOut in [[stage_in]], texture2d<float> tex [[texture(0)]],\n"
    "                       constant float &sharp [[buffer(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);\n"
    "    float3 c = tex.sample(s, in.uv).rgb;\n"
    "    if (sharp < 0.001) return float4(c, 1.0);\n"
    "    float2 d = 1.0 / float2((float)tex.get_width(), (float)tex.get_height());\n"
    "    float3 n  = tex.sample(s, in.uv + float2(0.0, -d.y)).rgb;\n"
    "    float3 so = tex.sample(s, in.uv + float2(0.0,  d.y)).rgb;\n"
    "    float3 w  = tex.sample(s, in.uv + float2(-d.x, 0.0)).rgb;\n"
    "    float3 e  = tex.sample(s, in.uv + float2( d.x, 0.0)).rgb;\n"
    "    float3 mn = min(min(min(n, so), min(w, e)), c);\n"
    "    float3 mx = max(max(max(n, so), max(w, e)), c);\n"
    "    float3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, 1e-5), 0.0, 1.0));\n"
    "    float peak = -3.0 * sharp + 8.0;\n"
    "    float3 wgt = -amp / max(peak * min(mn, 1.0 - mx), 1e-4);\n"
    "    float3 sum = (n + so + w + e) * wgt + c;\n"
    "    float3 res = sum / (4.0 * wgt + 1.0);\n"
    "    return float4(clamp(res, 0.0, 1.0), 1.0);\n"
    "}\n";

static id<MTLRenderPipelineState> PXMfxPipelineFor(MTLPixelFormat fmt) {
    if (!g_pMfxDev || fmt == MTLPixelFormatInvalid) return nil;
    for (int i = 0; i < 4; i++) {
        if (g_pMfxPipes[i] && g_pMfxPipeFmts[i] == fmt) return g_pMfxPipes[i];
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [g_pMfxDev newLibraryWithSource:[NSString stringWithUTF8String:kMfxBlitMSL]
                                                 options:nil error:&err];
    if (!lib) { PXMfxFail(38, "metal lib compile"); return nil; }
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"mfxvs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"mfxfs"];
    pd.colorAttachments[0].pixelFormat = fmt;
    id<MTLRenderPipelineState> ps = [g_pMfxDev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!ps) { PXMfxFail(39, "metal pipeline"); return nil; }
    int slot = g_pMfxPipeNext++ & 3;
    g_pMfxPipes[slot] = ps;
    g_pMfxPipeFmts[slot] = fmt;
    os_log(g_vdec_log, "[MetalFX] pipeline for fmt %{public}d", (int)fmt);
    return ps;
}

static void PXMfxQuadPassSharp(id<MTLCommandBuffer> cb, id<MTLTexture> dst,
                               id<MTLTexture> src, id<MTLRenderPipelineState> ps,
                               float sharp);

static void PXMfxQuadPass(id<MTLCommandBuffer> cb, id<MTLTexture> dst,
                          id<MTLTexture> src, id<MTLRenderPipelineState> ps) {
    PXMfxQuadPassSharp(cb, dst, src, ps, 0.0f);
}

static void PXMfxQuadPassSharp(id<MTLCommandBuffer> cb, id<MTLTexture> dst,
                               id<MTLTexture> src, id<MTLRenderPipelineState> ps,
                               float sharp) {
    if (!cb || !dst || !src || !ps) return;
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
    if (!e) return;
    [e setRenderPipelineState:ps];
    [e setViewport:(MTLViewport){ 0.0, 0.0, (double)dst.width, (double)dst.height, 0.0, 1.0 }];
    [e setFragmentTexture:src atIndex:0];
    [e setFragmentBytes:&sharp length:sizeof(sharp) atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
}
// Colour space/repr of the swapchain target, recorded on every swapchain
// frame. The MetalFX intermediate must use exactly the same one, otherwise
// the grade would shift (the MoltenVK SDR surface reports BT.709/BT.1886
// RGB full-range, not sRGB). Measured defaults are used until the first
// swapchain frame has been seen.
static BOOL g_pOutKnown;
static BOOL g_pOutLoggedMfx;
static struct pl_color_space g_pOutColor;
// 6183: colour space of the frames fed to the generator on the EWA path.
static struct pl_color_space g_pSrcColor;
static struct pl_color_repr g_pOutRepr;

static BOOL PXMetalFXWanted(void) {
    NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
    // 6176: quality mode. MetalFX Spatial has no temporal component and
    // sharpens inside the scaler, which turns a low-bitrate stream into
    // sparkle on grass and foliage. px.upscaler == 1 switches to libplacebo's
    // EWA Lanczos at the output resolution: a real resampling kernel, no
    // internal sharpening, so the grain stays in the encoder where it belongs.
    // Live: this is read on every frame.
    if ([ud integerForKey:@"px.upscaler"] == 1) return NO;
    return [ud boolForKey:@"px.metalFXWanted"];
}

static void PXMetalFXRelease(void) {
    g_pMfxScaler = nil;
    g_pMfxIn[0] = nil; g_pMfxIn[1] = nil;
    g_pMfxOut = nil;
    g_pMfxShot = nil;
    g_pRefShot = nil;
    g_pMfx16Mode = -1;
    for (int i = 0; i < 4; i++) {
        g_pMfxPipes[i] = nil;
        g_pMfxPipeFmts[i] = MTLPixelFormatInvalid;
    }
    g_pMfxPipeNext = 0;
    g_pMfxQueue = nil;
    g_pMfxDev = nil;
    g_pMfxSem = nil;
    g_pMfxInW = g_pMfxInH = 0;
    g_pMfxOutW = g_pMfxOutH = 0;
    g_pMfxShotW = g_pMfxShotH = 0;
    g_pRefShotW = g_pRefShotH = 0;
    g_pMfxInIdx = 0;
    g_pMfxFailed = NO;
    g_pMfxConsecFails = 0;
    g_pMfxSkipTicks = 0;
    g_pMfxSoftFails = 0;
    g_pMfxFrames = 0;
    g_pMfxLoggedOK = NO;
    g_pMfxLoggedNoDrawable = NO;
    g_pMfxFailCode = 0;
    g_pMfxMode = 0;
    g_pOutKnown = NO;
    g_pOutLoggedMfx = NO;
    if (g_pMfxStage) { free(g_pMfxStage); g_pMfxStage = NULL; g_pMfxStageSize = 0; }
    g_pMfxDirectTex = nil;
    g_pMfxDirect = NO;
    if (g_pMfxTex && g_pVk && g_pVk->gpu) pl_tex_destroy(g_pVk->gpu, &g_pMfxTex);
    g_pMfxTexW = g_pMfxTexH = 0;
    g_pMfxFullTex = nil;
    if (g_pMfxFull && g_pVk && g_pVk->gpu) pl_tex_destroy(g_pVk->gpu, &g_pMfxFull);
    g_pMfxFullW = g_pMfxFullH = 0;
}

// 6117: create the offscreen BGRA8 target and export its native MTLTexture.
// Returns NO when VK_EXT_metal_objects is unavailable so the caller can keep
// the 6116 CPU path.
// 6124: export any libplacebo texture as an id<MTLTexture> through
// VK_EXT_metal_objects (same zero-copy handle MetalFX samples directly).
static id<MTLTexture> PXMfxExportMTL(pl_tex tex) {
    if (!g_pVkMetalObjects || !g_pExportMetal || !g_pVk || !g_pVk->gpu || !tex) return nil;
    VkFormat vkFmt = VK_FORMAT_UNDEFINED;
    VkImage img = pl_vulkan_unwrap(g_pVk->gpu, tex, &vkFmt, NULL);
    if (!img) return nil;
    VkExportMetalObjectsInfoEXT info = {0};
    info.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT;
    VkExportMetalTextureInfoEXT ti = {0};
    ti.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_TEXTURE_INFO_EXT;
    ti.image = img;
    ti.plane = VK_IMAGE_ASPECT_COLOR_BIT;
    info.pNext = &ti;
    g_pExportMetal(g_pVk->device, &info);
    return ti.mtlTexture;
}

// 0 = off, 1 = upscaler A/B (reference has the same grade),
// 2 = look A/B (reference is the raw tone-mapped source, no grade/CAS/LUT).
static int PXMetalFXSplitMode(void) {
    return (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.mfxSplit"];
}

// 6127: 16-bit MetalFX intermediate. MetalFX Spatial accepts RGBA16Float on
// both sides, which keeps 16 bits through the upscale instead of rounding the
// graded frame to 8 bit first. Decided once per stream; any failure falls back
// to BGRA8 rather than disabling MetalFX.
static BOOL PXMfxWants16(void) {
    // 6132: HDR (PQ) always needs the 16-bit intermediate - an 8-bit PQ frame
    // bands in the shadows and gradients.
    if ([[NSUserDefaults standardUserDefaults] boolForKey:@"px.hdr10"]) return YES;
    // 6131: 16-bit intermediate disabled for SDR. It costs a second full-size
    // texture and the extra bandwidth, and only the grade needed the precision.
    // To restore: delete the "return NO;" line and uncomment the line below.
    // return [[NSUserDefaults standardUserDefaults] integerForKey:@"px.mfx16"] != 0;
    return NO;
}

static const char *PXMfxPlFmtName(void) {
    return (g_pMfx16Mode == 1) ? "rgba16f" : "bgra8";
}

static MTLPixelFormat PXMfxMTLFmt(void) {
    return (g_pMfx16Mode == 1) ? MTLPixelFormatRGBA16Float : MTLPixelFormatBGRA8Unorm;
}

// Full-resolution libplacebo reference target for the split-screen diagnostic.
static BOOL PXMetalFXEnsureFull(int w, int h) {
    if (g_pMfxFull && g_pMfxFullTex && g_pMfxFullW == w && g_pMfxFullH == h) return YES;
    if (g_pMfxFull) {
        pl_gpu_finish(g_pVk->gpu);
        pl_tex_destroy(g_pVk->gpu, &g_pMfxFull);
        g_pMfxFullTex = nil;
    }
    pl_fmt fmt = pl_find_named_fmt(g_pVk->gpu, "bgra8");
    if (!fmt || !(fmt->caps & PL_FMT_CAP_RENDERABLE)) return NO;
    g_pMfxFull = pl_tex_create(g_pVk->gpu, pl_tex_params(
        .w = w, .h = h, .format = fmt, .renderable = true, .sampleable = true));
    if (!g_pMfxFull) return NO;
    g_pMfxFullTex = PXMfxExportMTL(g_pMfxFull);
    if (!g_pMfxFullTex) { pl_tex_destroy(g_pVk->gpu, &g_pMfxFull); return NO; }
    g_pMfxFullW = w; g_pMfxFullH = h;
    os_log(g_vdec_log, "[MetalFX] split reference %dx%d ready", w, h);
    return YES;
}

static BOOL PXMetalFXCreateDirect(int w, int h) {
    if (g_pMfxDirect) return YES;
    if (!g_pVkMetalObjects || !g_pExportMetal || !g_pVk || !g_pVk->gpu) return NO;
    pl_fmt fmt = pl_find_named_fmt(g_pVk->gpu, PXMfxPlFmtName());
    if (!fmt || !(fmt->caps & PL_FMT_CAP_RENDERABLE) || !(fmt->caps & PL_FMT_CAP_SAMPLEABLE)) return NO;
    if (!g_pMfxTex) {
        g_pMfxTex = pl_tex_create(g_pVk->gpu, pl_tex_params(
            .w = w, .h = h, .format = fmt,
            .renderable = true, .sampleable = true));
        if (!g_pMfxTex) return NO;
    }
    id<MTLTexture> tex = PXMfxExportMTL(g_pMfxTex);
    if (!tex) return NO;
    // Exported handle must match the MetalFX descriptor.
    if (tex.pixelFormat != PXMfxMTLFmt()) return NO;
    // MTLTexture_id is already `__unsafe_unretained id<MTLTexture>` in ObjC;
    // assigning to the __strong static retains the handle.
    g_pMfxDirectTex = tex;
    g_pMfxDirect = YES;
    os_log(g_vdec_log, "[MetalFX] direct Vulkan->Metal texture %dx%d", w, h);
    return YES;
}

// 6127: probe whether MetalFX accepts a given intermediate format before any
// texture is built, so a 16-bit attempt can never leave a half-built pipeline.
static BOOL PXMfxScalerSupported(int inW, int inH, int outW, int outH, MTLPixelFormat fmt) {
    if (@available(iOS 16.0, *)) {
        MTLFXSpatialScalerDescriptor *sd = [[MTLFXSpatialScalerDescriptor alloc] init];
        sd.inputWidth = inW;
        sd.inputHeight = inH;
        sd.outputWidth = outW;
        sd.outputHeight = outH;
        sd.colorTextureFormat = fmt;
        sd.outputTextureFormat = fmt;
        BOOL hdrFmt = (fmt == MTLPixelFormatRGBA16Float || fmt == MTLPixelFormatBGR10A2Unorm);
        sd.colorProcessingMode = hdrFmt ? MTLFXSpatialScalerColorProcessingModeLinear
                                        : MTLFXSpatialScalerColorProcessingModePerceptual;
        id<MTLFXSpatialScaler> s = [sd newSpatialScalerWithDevice:g_pMfxDev];
        return s != nil;
    }
    return NO;
}

static BOOL PXMetalFXEnsure(int inW, int inH, int outW, int outH) {
    if (g_pMfxFailed) return NO;
    if (!g_pVk || !g_pVk->gpu || !g_pLayerRef) { PXMfxFail(30, "no vulkan/layer"); return NO; }
    if (inW < 32 || inH < 32 || outW < inW || outH < inH) { PXMfxFail(37, "size out of range"); return NO; }
    if (!g_pMfxDev) {
        // Use MoltenVK's own MTLDevice so exported VkImages are shareable with
        // MetalFX without any copy. Fall back to the system device.
        if (g_pVkMetalObjects && g_pExportMetal && g_pVk) {
            VkExportMetalObjectsInfoEXT info = {0};
            info.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT;
            VkExportMetalDeviceInfoEXT devInfo = {0};
            devInfo.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_DEVICE_INFO_EXT;
            info.pNext = &devInfo;
            g_pExportMetal(g_pVk->device, &info);
            if (devInfo.mtlDevice) g_pMfxDev = devInfo.mtlDevice;
        }
        if (!g_pMfxDev) g_pMfxDev = MTLCreateSystemDefaultDevice();
    }
    if (!g_pMfxDev) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[MetalFX] no Metal device, using libplacebo path");
        PXMfxFail(31, "no metal device");
        g_pMfxFailed = YES;
        return NO;
    }
    // CAMetalLayer.nextDrawable needs the device; MoltenVK normally sets it,
    // but the portal is the only place that guarantees it.
    if (g_pLayerRef.device != g_pMfxDev) g_pLayerRef.device = g_pMfxDev;
    if (!g_pMfxQueue) g_pMfxQueue = [g_pMfxDev newCommandQueue];
    if (!g_pMfxQueue) { PXMfxFail(32, "no command queue"); g_pMfxFailed = YES; return NO; }

    // 6127: decide the intermediate depth once per stream. 16-bit keeps the
    // graded frame at RGBA16Float through the upscale; it is only attempted on
    // the zero-copy export path and only if MetalFX reports support.
    if (g_pMfx16Mode < 0) {
        g_pMfx16Mode = 0;
        if (PXMfxWants16() && g_pVkMetalObjects && g_pExportMetal) {
            if (PXMfxScalerSupported(inW, inH, outW, outH, MTLPixelFormatRGBA16Float)) {
                g_pMfx16Mode = 1;
            } else {
                os_log_with_type(g_vdec_log, OS_LOG_TYPE_DEFAULT,
                                 "[MetalFX] RGBA16Float unsupported, staying 8-bit");
            }
        }
        os_log(g_vdec_log, "[MetalFX] intermediate %{public}s",
               g_pMfx16Mode == 1 ? "RGBA16Float (16-bit)" : "BGRA8 (8-bit)");
        [[NSUserDefaults standardUserDefaults] setInteger:g_pMfx16Mode forKey:@"px.mfxFmt"];
    }

    if (!g_pMfxTex || g_pMfxTexW != inW || g_pMfxTexH != inH) {
        if (g_pMfxTex) { pl_gpu_finish(g_pVk->gpu); pl_tex_destroy(g_pVk->gpu, &g_pMfxTex); }
        g_pMfxDirectTex = nil;
        g_pMfxDirect = NO;
        if (!PXMetalFXCreateDirect(inW, inH)) {
            // 6127: a failed 16-bit attempt is not fatal; rebuild as 8-bit.
            if (g_pMfx16Mode == 1) {
                os_log_with_type(g_vdec_log, OS_LOG_TYPE_DEFAULT,
                                 "[MetalFX] 16-bit export failed, falling back to 8-bit");
                g_pMfx16Mode = 0;
                g_pMfxDirectTex = nil;
                g_pMfxDirect = NO;
                if (g_pMfxTex) { pl_gpu_finish(g_pVk->gpu); pl_tex_destroy(g_pVk->gpu, &g_pMfxTex); }
                PXMetalFXCreateDirect(inW, inH);
            }
        }
        if (!g_pMfxDirect) {
            // 6116 CPU fallback: render to a host-readable texture and upload
            // it into a shared Metal texture. Slower, but keeps MetalFX alive
            // on MoltenVK builds without VK_EXT_metal_objects. The CPU path
            // always uses BGRA8, so the intermediate depth is reset here.
            g_pMfx16Mode = 0;
            if (g_pMfxTex) pl_tex_destroy(g_pVk->gpu, &g_pMfxTex);
            pl_fmt fmt = pl_find_named_fmt(g_pVk->gpu, "bgra8");
            if (!fmt || !(fmt->caps & PL_FMT_CAP_RENDERABLE) ||
                !(fmt->caps & PL_FMT_CAP_HOST_READABLE)) {
                os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                                 "[MetalFX] bgra8 renderable/host-readable missing, using libplacebo path");
                PXMfxFail(33, "bgra8 fmt missing");
                g_pMfxFailed = YES;
                return NO;
            }
            g_pMfxTex = pl_tex_create(g_pVk->gpu, pl_tex_params(
                .w = inW, .h = inH, .format = fmt,
                .renderable = true, .host_readable = true));
            if (!g_pMfxTex) {
                os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[MetalFX] offscreen pl_tex create failed");
                PXMfxFail(34, "offscreen pl_tex create");
                g_pMfxFailed = YES;
                return NO;
            }
        }
        g_pMfxTexW = inW; g_pMfxTexH = inH;
    }
    // 6132: HDR needs the 16-bit intermediate. If MetalFX could not give us
    // RGBA16Float (probe unsupported, export failed, or the BGRA8 CPU
    // fallback was taken), an 8-bit PQ upscale would band, so we keep the
    // plain libplacebo path instead of degrading the picture.
    if ([[NSUserDefaults standardUserDefaults] boolForKey:@"px.hdr10"] && g_pMfx16Mode != 1) {
        os_log(g_vdec_log, "[MetalFX] HDR needs 16-bit intermediate, keeping libplacebo path");
        PXMfxFail(36, "HDR needs 16-bit");
        g_pMfxFailed = YES;
        return NO;
    }
    PXMfxModeSet(g_pMfxDirect ? 1 : 2);

    // 6117: the direct path renders into ONE shared texture that MetalFX reads
    // asynchronously, so only one frame may be in flight (the next libplacebo
    // render must not overwrite it while MetalFX is still sampling it). The CPU
    // path uses two private input textures and can keep two frames in flight.
    if (!g_pMfxSem) g_pMfxSem = dispatch_semaphore_create(g_pMfxDirect ? 1 : 2);

    if (!g_pMfxDirect) {
        size_t need = (size_t)inW * (size_t)inH * 4u;
        if (!g_pMfxStage || g_pMfxStageSize < need) {
            if (g_pMfxStage) free(g_pMfxStage);
            g_pMfxStage = malloc(need);
            g_pMfxStageSize = g_pMfxStage ? need : 0;
            if (!g_pMfxStage) { g_pMfxFailed = YES; return NO; }
        }

        if (!g_pMfxIn[0] || g_pMfxInW != inW || g_pMfxInH != inH) {
            for (int i = 0; i < 2; i++) {
                MTLTextureDescriptor *d = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                 width:inW height:inH mipmapped:NO];
                d.usage = MTLTextureUsageShaderRead;
                d.storageMode = MTLStorageModeShared;
                g_pMfxIn[i] = [g_pMfxDev newTextureWithDescriptor:d];
            }
            if (!g_pMfxIn[0] || !g_pMfxIn[1]) {
                os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[MetalFX] input texture create failed");
                PXMfxFail(35, "cpu input texture create");
                g_pMfxFailed = YES;
                return NO;
            }
            g_pMfxInW = inW; g_pMfxInH = inH;
            g_pMfxInIdx = 0;
        }
    }

    if (!g_pMfxOut || g_pMfxOutW != outW || g_pMfxOutH != outH || !g_pMfxScaler) {
        MTLPixelFormat mf = PXMfxMTLFmt();
        MTLTextureDescriptor *d = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:mf
                                         width:outW height:outH mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModePrivate;
        g_pMfxOut = [g_pMfxDev newTextureWithDescriptor:d];
        g_pMfxOutW = outW; g_pMfxOutH = outH;
        g_pMfxScaler = nil;
        if (@available(iOS 16.0, *)) {
            MTLFXSpatialScalerDescriptor *sd = [[MTLFXSpatialScalerDescriptor alloc] init];
            sd.inputWidth = inW;
            sd.inputHeight = inH;
            sd.outputWidth = outW;
            sd.outputHeight = outH;
            sd.colorTextureFormat = mf;
            sd.outputTextureFormat = mf;
            // 6170: HDR (16F/10-bit PQ) must not get the perceptual SDR curve.
            BOOL hdrFmt = (mf == MTLPixelFormatRGBA16Float || mf == MTLPixelFormatBGR10A2Unorm);
            sd.colorProcessingMode = hdrFmt ? MTLFXSpatialScalerColorProcessingModeLinear
                                            : MTLFXSpatialScalerColorProcessingModePerceptual;
            g_pMfxScaler = [sd newSpatialScalerWithDevice:g_pMfxDev];
        }
        if (!g_pMfxOut || !g_pMfxScaler) {
            os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                             "[MetalFX] scaler %dx%d -> %dx%d unsupported, using libplacebo path",
                             inW, inH, outW, outH);
            PXMfxFail(36, "spatial scaler unsupported");
            g_pMfxFailed = YES;
            return NO;
        }
    }
    // The final blit copies straight into the drawable texture.
    g_pLayerRef.framebufferOnly = NO;
    return YES;
}

static void PXMetalFXWriteImage(void *base, int w, int h, size_t pitch,
                                NSString *name, BOOL lossless) {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef prov = CGDataProviderCreateWithData(NULL, base, (size_t)h * pitch, NULL);
    if (!cs || !prov) {
        if (prov) CGDataProviderRelease(prov);
        if (cs) CGColorSpaceRelease(cs);
        return;
    }
    // MetalFX output is BGRA8Unorm in memory.
    CGImageRef cg = CGImageCreate(w, h, 8, 32, pitch, cs,
        kCGBitmapByteOrder32Little | kCGImageAlphaNoneSkipFirst,
        prov, NULL, false, kCGRenderingIntentDefault);
    if (cg) {
        NSString *docs = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
        if (docs.length) {
            NSString *path = [docs stringByAppendingPathComponent:name];
            NSURL *url = [NSURL fileURLWithPath:path];
            CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url,
                lossless ? CFSTR("public.png") : CFSTR("public.jpeg"), 1, NULL);
            if (dest) {
                CGImageDestinationAddImage(dest, cg, NULL);
                CGImageDestinationFinalize(dest);
                CFRelease(dest);
            }
        }
        CGImageRelease(cg);
    }
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
}

static void PXMetalFXWriteJPEG(void *base, int w, int h, size_t pitch) {
    PXMetalFXWriteImage(base, w, h, pitch, @"final.jpg", NO);
}

// Renders the graded frame at source resolution and lets MetalFX scale it to
// the drawable. Returns YES only when a frame was actually presented.
static BOOL PXMetalFXPresent(struct pl_frame *sf, int srcW, int srcH,
                             CFAbsoluteTime *tSubmittedOut, BOOL skipSourceRender) {
    if (g_pMfxFailed || !g_pLayerRef) return NO;
    // 6120: Ensure() sets layer.device + framebufferOnly and creates the
    // offscreen target. It MUST run before -nextDrawable: a CAMetalLayer
    // without a device returns nil, which previously made every attempt fail
    // and the consecutive-failure guard disabled the path after 8 frames.
    CGSize layerSize = g_pLayerRef.drawableSize;
    int dw = (int)lround((double)layerSize.width);
    int dh = (int)lround((double)layerSize.height);
    if (dw < 64 || dh < 64) { PXMfxFail(1, "layer drawableSize not laid out"); return NO; }

    // 6117: MetalFX only ever sees the video content (16:9), never the
    // letterbox. The graded frame is upscaled to the widest 16:9 rect that
    // fits the drawable and then centred; the bars are cleared to black.
    int outW = dw, outH = (int)lround((double)dw * (double)srcH / (double)srcW);
    if (outH > dh) {
        outH = dh;
        outW = (int)lround((double)dh * (double)srcW / (double)srcH);
    }
    outW &= ~1; outH &= ~1;
    int inW = srcW & ~1, inH = srcH & ~1;
    if (inW < 32 || inH < 32 || outW < inW || outH < inH) { PXMfxFail(2, "geometry"); return NO; }
    if (!PXMetalFXEnsure(inW, inH, outW, outH)) return NO;

    id<CAMetalDrawable> drawable = [g_pLayerRef nextDrawable];
    if (!drawable) {
        if (!g_pMfxLoggedNoDrawable) {
            g_pMfxLoggedNoDrawable = YES;
            os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                             "[MetalFX] nextDrawable returned nil (layer %.0fx%.0f, dev=%d)",
                             layerSize.width, layerSize.height, g_pLayerRef.device != nil);
        }
        return NO;
    }
    id<MTLTexture> drawTex = drawable.texture;
    if (!drawTex) { PXMfxFail(5, "drawable has no texture"); return NO; }
    // 6123: the drawable format is not restricted any more; the final quad pass
    // converts the 8-bit MetalFX result into BGRA8 or 10-bit BGR10A2.
    dw = (int)drawTex.width;
    dh = (int)drawTex.height;
    if (dw < 64 || dh < 64) { PXMfxFail(52, "drawable size"); return NO; }

    // 6123: build the format-converting draw pipeline once, before any work is
    // done for this frame, so a pipeline failure costs neither a render nor a
    // semaphore slot.
    id<MTLRenderPipelineState> blitPipe = PXMfxPipelineFor(drawTex.pixelFormat);
    if (!blitPipe) return NO;

    // Wait for a free input slot. The direct path serialises on one shared
    // offscreen texture (count 1), the CPU fallback keeps two in flight.
    dispatch_semaphore_wait(g_pMfxSem, DISPATCH_TIME_FOREVER);

    struct pl_frame tf = {0};
    tf.num_planes = 1;
    tf.planes[0] = (struct pl_plane){
        .texture = g_pMfxTex, .components = 4,
        .component_mapping = {0, 1, 2, 3}, .flipped = false
    };
    // Exactly the swapchain target's colour space/repr (recorded per swapchain
    // frame), only the size differs. Never a different transfer curve, or the
    // MetalFX image would not match the 6114 grade. Measured swapchain values
    // on this iPad: prim BT.709 (3), transfer sRGB (2), sys RGB (12).
    if (!g_pOutKnown) {
        g_pOutColor = pl_color_space_srgb;
        g_pOutRepr = pl_color_repr_rgb;
        g_pOutRepr.alpha = PL_ALPHA_NONE;
        g_pOutKnown = YES;
    }
    // 6135: in HDR the CAMetalLayer is tagged ITUR_2100_PQ with EDR enabled, so
    // iOS reads the drawable as PQ. MoltenVK still reports the swapchain frame
    // as sRGB/BT.1886 (measured: px.plOutTransfer stayed 2 while the layer was
    // PQ), so the frame must be PQ-encoded here or the SDR-encoded image is
    // shown as PQ and washes out. Source and target are both HDR10 at 1000
    // nits, so this is a pure encode, no tone mapping.
    if ([[NSUserDefaults standardUserDefaults] boolForKey:@"px.hdr10"]) {
        g_pOutColor = pl_color_space_hdr10;
        // 6141: HDR10 mastering can go far above 1000 nits. Declare the real
        // ceiling so libplacebo neither clamps the source nor tone-maps against
        // a lower target; the panel clips at its own peak. Source and target
        // stay identical, so this is still pure PQ pass-through.
        g_pOutColor.hdr.max_luma = PXHdrDisplayPeak();   // 6148: display peak -> real tone mapping
        g_pOutKnown = YES;
        // 6135: report what is actually rendered (the placebo path only writes
        // these on its first frame, which never happens in a pure MetalFX run).
        if (!g_pOutLoggedMfx) {
            g_pOutLoggedMfx = YES;
            NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
            [ud setInteger:(NSInteger)g_pOutColor.transfer forKey:@"px.plOutTransfer"];
            [ud setFloat:g_pOutColor.hdr.max_luma forKey:@"px.plDstPeak"];
            [ud setInteger:1 forKey:@"px.plOutPQ"];
        }
    }
    tf.repr = g_pOutRepr;
    tf.color = g_pOutColor;
    // 6117: libplacebo renders the full 16:9 frame; the letterbox is added
    // AFTER MetalFX (see the blit below), so the scaler never processes bars.
    tf.crop = (pl_rect2df){ .x0 = 0, .y0 = 0, .x1 = (float)inW, .y1 = (float)inH };

    BOOL rendered = YES;
    if (!skipSourceRender) {
        PXUpdateRenderParams();
        rendered = pl_render_image(g_pRr, sf, &tf, &g_pRenderParams);
        if (!rendered && g_pRenderParams.num_hooks > 0) {
            struct pl_render_params saved = g_pRenderParams;
            g_pRenderParams.hooks = NULL;
            g_pRenderParams.num_hooks = 0;
            rendered = pl_render_image(g_pRr, sf, &tf, &g_pRenderParams);
            g_pRenderParams = saved;
        }
    }
    if (!rendered) {
        dispatch_semaphore_signal(g_pMfxSem);
        return NO;
    }
    // 6138: hand the freshly rendered frame to the motion-compensated frame
    // generator, so it can synthesize the in-between frames for the ticks that
    // would otherwise present nothing. Costs one 1080p copy per real frame.
    if (!skipSourceRender && PXFgActive() && PXFG_Ensure(g_pFg, inW, inH)) {
        pl_tex fgDst = PXFG_WriteTarget(g_pFg);
        if (fgDst) {
            pl_tex_blit(g_pVk->gpu, pl_tex_blit_params(.src = g_pMfxTex, .dst = fgDst));
            PXFG_Commit(g_pFg);
            if (!g_pFgLogged) {
                g_pFgLogged = YES;
                NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
                [ud setInteger:1 forKey:@"px.fgActive"];
                [ud setInteger:inW forKey:@"px.fgW"];
                [ud setInteger:inH forKey:@"px.fgH"];
            }
            g_pFgW = inW;
            g_pFgH = inH;
        }
    }

    // 6124: optional reference render of the SAME frame with the plain
    // libplacebo scaler at output resolution (left half of the split).
    // 6126: split 2 renders that reference WITHOUT the look shader, so one
    // frame shows the raw tone-mapped source next to the graded result.
    int split = skipSourceRender ? 0 : PXMetalFXSplitMode();
    if (split) {
        if (!PXMetalFXEnsureFull(outW, outH)) {
            split = 0;
        } else {
            struct pl_frame tfull = tf;
            tfull.planes[0].texture = g_pMfxFull;
            tfull.crop = (pl_rect2df){ .x0 = 0, .y0 = 0,
                                       .x1 = (float)outW, .y1 = (float)outH };
            struct pl_render_params rp = g_pRenderParams;
            if (split >= 2) {
                rp.hooks = NULL;
                rp.num_hooks = 0;
                rp.deband_params = NULL;
            }
            if (!pl_render_image(g_pRr, sf, &tfull, &rp)) split = 0;
            else pl_gpu_finish(g_pVk->gpu);
        }
    }

    id<MTLTexture> inTex = nil;
    if (g_pMfxDirect && g_pMfxDirectTex) {
        // 6117: zero-copy. The Vulkan render must be finished before Metal
        // samples the exported image; the two APIs are only ordered by the
        // GPU, not by any Metal/Vulkan queue relationship.
        pl_gpu_finish(g_pVk->gpu);
        inTex = g_pMfxDirectTex;
    } else {
        // 6116 CPU fallback: render to a host-readable texture and upload it
        // into a shared Metal texture.
        size_t pitch = (size_t)inW * 4u;
        if (!g_pMfxStage || !pl_tex_download(g_pVk->gpu, pl_tex_transfer_params(
                .tex = g_pMfxTex, .ptr = g_pMfxStage, .row_pitch = pitch))) {
            dispatch_semaphore_signal(g_pMfxSem);
            return NO;
        }
        g_pMfxInIdx ^= 1;
        inTex = g_pMfxIn[g_pMfxInIdx];
        [inTex replaceRegion:MTLRegionMake2D(0, 0, inW, inH) mipmapLevel:0
                   withBytes:g_pMfxStage bytesPerRow:pitch];
    }
    if (!inTex) {
        dispatch_semaphore_signal(g_pMfxSem);
        return NO;
    }

    BOOL shot = g_pWantShot;
    g_pWantShot = NO;
    BOOL shot16 = (g_pMfx16Mode == 1);
    if (shot && (!g_pMfxShot || g_pMfxShotW != outW || g_pMfxShotH != outH || g_pMfxShot16 != shot16)) {
        MTLTextureDescriptor *sd = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:PXMfxMTLFmt()
                                         width:outW height:outH mipmapped:NO];
        sd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        sd.storageMode = MTLStorageModeShared;
        g_pMfxShot = [g_pMfxDev newTextureWithDescriptor:sd];
        g_pMfxShotW = outW; g_pMfxShotH = outH;
        g_pMfxShot16 = shot16;
    }
    if (shot && !g_pMfxShot) shot = NO;
    if (shot && split && (!g_pRefShot || g_pRefShotW != outW || g_pRefShotH != outH)) {
        MTLTextureDescriptor *rd = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                         width:outW height:outH mipmapped:NO];
        rd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        rd.storageMode = MTLStorageModeShared;
        g_pRefShot = [g_pMfxDev newTextureWithDescriptor:rd];
        g_pRefShotW = outW; g_pRefShotH = outH;
    }

    id<MTLCommandBuffer> cb = [g_pMfxQueue commandBuffer];
    if (!cb) {
        PXMfxFail(6, "no command buffer");
        dispatch_semaphore_signal(g_pMfxSem);
        return NO;
    }
    g_pMfxScaler.colorTexture = inTex;
    g_pMfxScaler.outputTexture = g_pMfxOut;
    [g_pMfxScaler encodeToCommandBuffer:cb];

    // 6117: clear the letterbox bars, then draw the upscaled 16:9 image into
    // the centre of the drawable. 6123: a textured quad instead of a blit, so
    // the drawable may be BGRA8 or 10-bit BGR10A2 (after a live update).
    int dstX = (dw - outW) / 2;
    int dstY = (dh - outH) / 2;
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = drawTex;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
    id<MTLRenderCommandEncoder> rpe = [cb renderCommandEncoderWithDescriptor:rp];
    if (!rpe) {
        PXMfxFail(40, "no render encoder");
        dispatch_semaphore_signal(g_pMfxSem);
        return NO;
    }
    [rpe setRenderPipelineState:blitPipe];
    [rpe setViewport:(MTLViewport){ (double)dstX, (double)dstY,
                                    (double)outW, (double)outH, 0.0, 1.0 }];
    if (split) {
        // 6124: left half = plain libplacebo scaler, right half = MetalFX.
        // Same frame, same grade, same lighting: the only difference is the
        // upscaler, so any halo/ringing/oversharpening is directly visible.
        int half = outW / 2;
        float noSharp = 0.0f;
        [rpe setScissorRect:(MTLScissorRect){ dstX, dstY, half, outH }];
        [rpe setFragmentTexture:g_pMfxFullTex atIndex:0];
        [rpe setFragmentBytes:&noSharp length:sizeof(float) atIndex:0];
        [rpe drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [rpe setScissorRect:(MTLScissorRect){ dstX + half, dstY, outW - half, outH }];
        [rpe setFragmentTexture:g_pMfxOut atIndex:0];
        [rpe setFragmentBytes:&g_pCasAmount length:sizeof(float) atIndex:0];
        [rpe drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    } else {
        [rpe setFragmentTexture:g_pMfxOut atIndex:0];
        [rpe setFragmentBytes:&g_pCasAmount length:sizeof(float) atIndex:0];
        [rpe drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [rpe endEncoding];

    if (shot) {
        // 6124: in split mode capture BOTH upscalers from the same frame,
        // losslessly, so the comparison has zero motion and zero JPEG noise.
        // 6130: the capture is a plain quad draw (no grading), so it stays
        // format-safe for 8-bit and 16-bit intermediates alike.
        PXMfxQuadPass(cb, g_pMfxShot, g_pMfxOut,
                      PXMfxPipelineFor(g_pMfxShot.pixelFormat));
        if (split && g_pRefShot && g_pMfxFullTex) {
            if (split == 2) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                if (blit) {
                    [blit copyFromTexture:g_pMfxFullTex sourceSlice:0 sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0)
                               sourceSize:MTLSizeMake(outW, outH, 1)
                                toTexture:g_pRefShot destinationSlice:0 destinationLevel:0
                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                    [blit endEncoding];
                }
            } else {
                PXMfxQuadPass(cb, g_pRefShot, g_pMfxFullTex,
                              PXMfxPipelineFor(MTLPixelFormatBGRA8Unorm));
            }
        }
    }
    [cb presentDrawable:drawable];

    dispatch_semaphore_t sem = g_pMfxSem;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> buf) {
        if (buf.status != MTLCommandBufferStatusCompleted) {
            int code = buf.error ? 7 : 8;
            PXMfxFail(code, buf.error ? "command buffer error" : "command buffer not completed");
            if (buf.error) {
                os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                                 "[MetalFX] command buffer failed: %{public}@",
                                 buf.error.localizedDescription);
            }
        }
        dispatch_semaphore_signal(sem);
    }];
    [cb commit];
    *tSubmittedOut = CFAbsoluteTimeGetCurrent();
    PXMfxFail(0, "ok");

    if (shot) {
        // Only on demand: waiting here is the ~1 frame hitch of a capture.
        [cb waitUntilCompleted];
        size_t pitch8 = (size_t)outW * 4u;
        void *base = malloc((size_t)outH * pitch8);
        if (base) {
            BOOL ok = YES;
            if (g_pMfxShot16) {
                // 6127: RGBA16Float readback, converted to 8-bit BGRA here so
                // the capture path stays byte-identical to the 8-bit one.
                size_t pitch16 = (size_t)outW * 8u;
                void *h = malloc((size_t)outH * pitch16);
                ok = NO;
                if (h) {
                    [g_pMfxShot getBytes:h bytesPerRow:pitch16
                            fromRegion:MTLRegionMake2D(0, 0, outW, outH) mipmapLevel:0];
                    const _Float16 *s = (const _Float16 *)h;
                    uint8_t *d = (uint8_t *)base;
                    size_t n = (size_t)outW * (size_t)outH;
                    for (size_t i = 0; i < n; i++) {
                        for (int k = 0; k < 4; k++) {
                            float v = (float)s[i * 4 + k];
                            v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
                            d[i * 4 + k] = (uint8_t)(v * 255.0f + 0.5f);
                        }
                        // RGBA -> BGRA
                        uint8_t t = d[i * 4 + 0];
                        d[i * 4 + 0] = d[i * 4 + 2];
                        d[i * 4 + 2] = t;
                    }
                    free(h);
                    ok = YES;
                }
            } else {
                [g_pMfxShot getBytes:base bytesPerRow:pitch8
                        fromRegion:MTLRegionMake2D(0, 0, outW, outH) mipmapLevel:0];
            }
            if (ok) {
                if (split) {
                    PXMetalFXWriteImage(base, outW, outH, pitch8, @"final.png", YES);
                } else {
                    PXMetalFXWriteJPEG(base, outW, outH, pitch8);
                }
            }
            if (split && g_pRefShot) {
                [g_pRefShot getBytes:base bytesPerRow:pitch8
                        fromRegion:MTLRegionMake2D(0, 0, outW, outH) mipmapLevel:0];
                PXMetalFXWriteImage(base, outW, outH, pitch8, @"final_ref.png", YES);
            }
            free(base);
        }
    }

    g_pMfxFrames++;
    if (!g_pMfxLoggedOK || (g_pMfxFrames % 240) == 1) {
        g_pMfxLoggedOK = YES;
        os_log(g_vdec_log, "[MetalFX] %dx%d -> %dx%d active (frames=%llu)",
               inW, inH, outW, outH, (unsigned long long)g_pMfxFrames);
        NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
        [ud setInteger:1 forKey:@"px.metalFXActive"];
        [ud setInteger:inW forKey:@"px.mfxInW"];
        [ud setInteger:inH forKey:@"px.mfxInH"];
        [ud setInteger:outW forKey:@"px.mfxOutW"];
        [ud setInteger:outH forKey:@"px.mfxOutH"];
        [ud setInteger:(NSInteger)g_pMfxFrames forKey:@"px.mfxFrames"];
        [ud synchronize];
    }
    return YES;
}

// 6183: EWA presentation. The generator's output is a pl_tex at stream
// resolution; it is rendered to the swapchain with exactly the params (scaler,
// hooks, HDR encode) the real frames use, so both halves of the 120 Hz output
// look the same.
static BOOL PXEwaPresentInterp(void) {
    if (PXMetalFXWanted()) return NO;
    if (!PXFgActive() || !g_pFg || !g_pSc || !g_pRr) return NO;
    if (g_pFgW < 32 || g_pFgH < 32) return NO;
    if (!PXFG_CanInterpolate(g_pFg)) return NO;
    pl_tex tex = PXFG_Interpolate(g_pFg, 0.5f);
    if (!tex) return NO;
    g_pSecInterp++;
    return PXEwaPresentTexture(tex, g_pFgW, g_pFgH);
}

// 6192: present any 1080p texture (real or synthesized) through the same
// libplacebo path. The real frame is now rendered into the generator's ring
// buffer first and presented from there, so both halves of the 120 Hz output go
// through exactly one renderer pass with exactly the same hooks.
static BOOL PXEwaPresentTexture(pl_tex tex, int w, int h) {
    if (!tex || !g_pSc || !g_pRr) return NO;
    struct pl_swapchain_frame frame;
    if (!pl_swapchain_start_frame(g_pSc, &frame)) return NO;

    struct pl_frame sf = {0};
    sf.num_planes = 1;
    sf.planes[0] = (struct pl_plane){ .texture = tex, .components = 4,
        .component_mapping = {0, 1, 2, 3} };
    sf.repr = pl_color_repr_rgb;
    sf.repr.alpha = PL_ALPHA_NONE;
    sf.color = g_pSrcColor;
    sf.crop = (pl_rect2df){ .x0 = 0, .y0 = 0, .x1 = (float)w, .y1 = (float)h };

    struct pl_frame tf = {0};
    tf.num_planes = 1;
    tf.planes[0] = (struct pl_plane){ .texture = frame.fbo, .components = 4,
        .component_mapping = {0, 1, 2, 3}, .flipped = frame.flipped };
    tf.repr = frame.color_repr;
    tf.color = frame.color_space;
    if ([[NSUserDefaults standardUserDefaults] boolForKey:@"px.hdr10"]) {
        tf.color = pl_color_space_hdr10;
        tf.color.hdr.max_luma = PXHdrDisplayPeak();
    }
    int fw = frame.fbo->params.w, fh = frame.fbo->params.h;
    float dar = (float)w / (float)h;
    float vw = fw, vh = fw / dar;
    if (vh > fh) { vh = fh; vw = fh * dar; }
    tf.crop = (pl_rect2df){ .x0 = (fw - vw) * 0.5f, .y0 = (fh - vh) * 0.5f,
                            .x1 = (fw + vw) * 0.5f, .y1 = (fh + vh) * 0.5f };

    PXUpdateRenderParams();
    BOOL ok = pl_render_image(g_pRr, &sf, &tf, &g_pRenderParams);
    if (!pl_swapchain_submit_frame(g_pSc)) return NO;
    pl_swapchain_swap_buffers(g_pSc);
    return ok;
}

// 6138: present a synthesized frame on a display tick that has no decoded
// frame. Same MetalFX presentation path as a real frame; only the 1080p input
// is produced by the frame generator (motion-compensated warp at phase 0.5)
// instead of by the decoder. Returns NO when it cannot, in which case the tick
// simply presents nothing, exactly like before.
static BOOL PXMetalFGPresentInterp(void) {
    // 6178: never present a synthesized frame while the stream is rendered by
    // the libplacebo/EWA path - it would alternate between two images.
    if (!PXMetalFXWanted()) return NO;
    if (!PXFgActive() || !g_pFg || g_pFgW < 32 || g_pFgH < 32) return NO;
    if (!g_pMfxTex || g_pMfxFailed) return NO;
    if (!PXFG_CanInterpolate(g_pFg)) return NO;
    pl_tex tex = PXFG_Interpolate(g_pFg, 0.5f);
    if (!tex) return NO;
    // 6165: the synthesized frame is blitted into the SAME g_pMfxTex that the
    // previous MetalFX present may still be sampling. The semaphore is released
    // from the command-buffer completion handler, so acquire it BEFORE the
    // blit: otherwise the overwrite races the GPU and produces large blocks/
    // tearing during motion.
    BOOL semHeld = NO;
    if (g_pMfxSem) {
        dispatch_semaphore_wait(g_pMfxSem, DISPATCH_TIME_FOREVER);
        semHeld = YES;
    }
    pl_tex_blit(g_pVk->gpu, pl_tex_blit_params(.src = tex, .dst = g_pMfxTex));
    if (g_pVk && g_pVk->gpu) pl_gpu_finish(g_pVk->gpu);
    if (semHeld) dispatch_semaphore_signal(g_pMfxSem);
    CFAbsoluteTime tSubmit = 0;
    CFAbsoluteTime fgT0 = CFAbsoluteTimeGetCurrent();
    BOOL ok = PXMetalFXPresent(NULL, g_pFgW, g_pFgH, &tSubmit, YES);
    // 6140: this is the cost that has to fit into an 8.3 ms display tick.
    double fgMs = (CFAbsoluteTimeGetCurrent() - fgT0) * 1000.0;
    if (ok) {
        g_pFgSumMs += fgMs;
        if (fgMs > g_pFgMaxMs) g_pFgMaxMs = fgMs;
        g_pFgTimed++;
        g_pFgInterp++;
        g_pFgWin++;
        if ((g_pFgInterp % 60) == 1) {
            [[NSUserDefaults standardUserDefaults] setInteger:(NSInteger)g_pFgInterp
                                                       forKey:@"px.fgInterp"];
        }
    }
    return ok;
}

void PXPlaceboPresentFrame(CVPixelBufferRef src) {
    if (!g_pReady || !src) return;
    CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    int sw = (int)CVPixelBufferGetWidth(src);
    int sh = (int)CVPixelBufferGetHeight(src);
    if (sw <= 0 || sh <= 0) return;
    OSType fmt = CVPixelBufferGetPixelFormatType(src);
    BOOL tenBit = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
                   fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);

    if (g_pSW != sw || g_pSH != sh || g_pTenBit != tenBit) {
        if (g_pTY) pl_tex_destroy(g_pVk->gpu, &g_pTY);
        if (g_pTC) pl_tex_destroy(g_pVk->gpu, &g_pTC);
        int depth = tenBit ? 16 : 8;
        pl_fmt fy = pl_find_fmt(g_pVk->gpu, PL_FMT_UNORM, 1, depth, depth, PL_FMT_CAP_SAMPLEABLE);
        pl_fmt fc = pl_find_fmt(g_pVk->gpu, PL_FMT_UNORM, 2, depth, depth, PL_FMT_CAP_SAMPLEABLE);
        if (!fy || !fc) return;
        g_pTY = pl_tex_create(g_pVk->gpu, pl_tex_params(.w = sw, .h = sh, .format = fy,
                                                        .sampleable = true, .host_writable = true));
        g_pTC = pl_tex_create(g_pVk->gpu, pl_tex_params(.w = (sw + 1) / 2, .h = (sh + 1) / 2, .format = fc,
                                                        .sampleable = true, .host_writable = true));
        g_pSW = sw; g_pSH = sh; g_pTenBit = tenBit;
    }
    if (!g_pTY || !g_pTC) return;

    if (CVPixelBufferLockBaseAddress(src, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;
    void *yPtr = CVPixelBufferGetBaseAddressOfPlane(src, 0);
    size_t yPitch = CVPixelBufferGetBytesPerRowOfPlane(src, 0);
    void *cPtr = CVPixelBufferGetBaseAddressOfPlane(src, 1);
    size_t cPitch = CVPixelBufferGetBytesPerRowOfPlane(src, 1);
    BOOL upY = pl_tex_upload(g_pVk->gpu, pl_tex_transfer_params(.tex = g_pTY, .ptr = yPtr, .row_pitch = yPitch));
    BOOL upC = pl_tex_upload(g_pVk->gpu, pl_tex_transfer_params(.tex = g_pTC, .ptr = cPtr, .row_pitch = cPitch));
    CVPixelBufferUnlockBaseAddress(src, kCVPixelBufferLock_ReadOnly);
    if (!upY || !upC) return;

    struct pl_frame sf = {0};
    sf.num_planes = 2;
    sf.planes[0] = (struct pl_plane){ .texture = g_pTY, .components = 1, .component_mapping = {0, -1, -1, -1} };
    sf.planes[1] = (struct pl_plane){ .texture = g_pTC, .components = 2, .component_mapping = {1, 2, -1, -1} };
    // 6090 / 6054: source is the stream's HDR10 PQ, with no manual peak.
    // libplacebo then targets the fixed 1000-nit PQ hint (PXPlay's hdrPeak).
    if (tenBit) {
        sf.repr.sys = PL_COLOR_SYSTEM_BT_2020_NC;
        sf.repr.levels = PL_COLOR_LEVELS_LIMITED;
        sf.repr.alpha = PL_ALPHA_NONE;
        sf.color = pl_color_space_hdr10;
    // 6141: same ceiling as the MetalFX path - a game calibrated above 1000
    // nits must not be clipped by our declaration.
    sf.color.hdr.max_luma = PXHdrGamePeak();   // 6150: the game's own peak (px.hdrGamePeak) so libplacebo rolls highlights off instead of clipping at a hardcoded value
    } else {
        sf.repr.sys = PL_COLOR_SYSTEM_BT_709;
        sf.repr.levels = PL_COLOR_LEVELS_LIMITED;
        sf.repr.alpha = PL_ALPHA_NONE;
        sf.color = pl_color_space_bt709;
    }
    sf.crop = (pl_rect2df){ .x0 = 0, .y0 = 0, .x1 = sw, .y1 = sh };

    // 6192: 120 Hz path for EWA. The decoded frame is rendered ONCE into the
    // generator's ring buffer (1080p, no scaling, no hooks), and every
    // presentation - real or synthesized - is scaled by the same EWA pass with
    // the same hooks. One renderer pass per presented frame is what makes 120 Hz
    // fit: the old design rendered the frame twice (swapchain + feed).
    if (!PXMetalFXWanted() && PXFgActive() && g_pFg && PXFG_Ensure(g_pFg, sw, sh)) {
        pl_tex dst = (pl_tex)PXFG_WriteTarget(g_pFg);
        if (dst) {
            struct pl_frame tfg = {0};
            tfg.num_planes = 1;
            tfg.planes[0] = (struct pl_plane){ .texture = dst, .components = 4,
                .component_mapping = {0, 1, 2, 3} };
            tfg.repr = pl_color_repr_rgb;
            tfg.repr.alpha = PL_ALPHA_NONE;
            tfg.color = sf.color;
            tfg.crop = (pl_rect2df){ .x0 = 0, .y0 = 0, .x1 = (float)sw, .y1 = (float)sh };

            PXUpdateRenderParams();
            struct pl_render_params p = g_pRenderParams;
            p.hooks = NULL;
            p.num_hooks = 0;
            p.dither_params = NULL;
            if (pl_render_image(g_pRr, &sf, &tfg, &p)) {
                PXFG_Commit(g_pFg);
                g_pSrcColor = sf.color;
                g_pFgW = sw;
                g_pFgH = sh;
                CFAbsoluteTime tPre = CFAbsoluteTimeGetCurrent();
                if (PXEwaPresentTexture((pl_tex)PXFG_Latest(g_pFg), sw, sh)) {
                    PXPerfAccount(t0, tPre, CFAbsoluteTimeGetCurrent());
                    return;
                }
            }
        }
    }

    // 6116: MetalFX as the final upscaler (default off). On any failure this
    // falls through to the unchanged 6115 swapchain path, so a broken or
    // unsupported MetalFX path can never black-screen the stream.
    if (PXMetalFXWanted()) {
        if (g_pMfxFailed) {
            NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
            [ud setInteger:0 forKey:@"px.metalFXActive"];
        } else if (g_pMfxSkipTicks > 0) {
            // Backoff after soft misses (stalled stream / no drawable yet).
            // Not an error: frames keep flowing on the proven swapchain path.
            g_pMfxSkipTicks--;
        } else {
            CFAbsoluteTime tSubmit = 0;
            if (PXMetalFXPresent(&sf, sw, sh, &tSubmit, NO)) {
                g_pMfxConsecFails = 0;
                g_pMfxSkipTicks = 0;
                PXPerfAccount(t0, tSubmit, CFAbsoluteTimeGetCurrent());
                return;
            }
            // 6122: never disable permanently on a soft miss. Codes 1/2/4/5/52
            // happen before/without rendering (no drawable, layer not laid out,
            // stalled stream), so retrying costs nothing. After 30 misses skip
            // 90 frames (~1.5 s) and try again: a pause menu or a network stall
            // recovers by itself instead of needing a stream reconnect.
            if (++g_pMfxConsecFails >= 30) {
                g_pMfxConsecFails = 0;
                g_pMfxSkipTicks = 90;
                g_pMfxSoftFails++;
                [[NSUserDefaults standardUserDefaults] setInteger:g_pMfxSoftFails
                                                           forKey:@"px.mfxSoft"];
                os_log(g_vdec_log, "[MetalFX] soft miss #%{public}d, backing off 90 frames",
                       g_pMfxSoftFails);
            }
        }
    } else {
        // MetalFX is off this frame: clear the latched state so a later
        // remote "metalFX":1 (or the user re-enabling it) really retries.
        g_pMfxFailed = NO;
        g_pMfxConsecFails = 0;
        g_pMfxSkipTicks = 0;
        NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
        if ([ud integerForKey:@"px.metalFXActive"] != 0) {
            [ud setInteger:0 forKey:@"px.metalFXActive"];
        }
    }

    struct pl_swapchain_frame frame;
    if (!pl_swapchain_start_frame(g_pSc, &frame)) return;
    // Remember what the SDR swapchain target really is (MoltenVK reports
    // BT.709 / BT.1886, RGB, full range; the 10-bit bits are not relevant for
    // our 8-bit MetalFX intermediate).
    g_pOutColor = frame.color_space;
    g_pOutRepr = frame.color_repr;
    g_pOutRepr.bits = (struct pl_bit_encoding){0};
    g_pOutKnown = YES;

    struct pl_frame tf = {0};
    tf.num_planes = 1;
    tf.planes[0] = (struct pl_plane){
        .texture = frame.fbo, .components = 4, .component_mapping = {0, 1, 2, 3}, .flipped = frame.flipped
    };
    tf.repr = frame.color_repr;
    tf.color = frame.color_space;
    // 6135: the layer is tagged ITUR_2100_PQ (EDR on) but MoltenVK reports the
    // swapchain surface as sRGB, so an SDR-encoded frame would be displayed as
    // PQ and wash out. Encode PQ explicitly. This is the transfer curve, not the
    // 6083 max_luma override that caused the earlier wash-out.
    if ([[NSUserDefaults standardUserDefaults] boolForKey:@"px.hdr10"]) {
        tf.color = pl_color_space_hdr10;
        tf.color.hdr.max_luma = PXHdrDisplayPeak();   // 6148: display peak
        g_pOutColor = pl_color_space_hdr10;
        g_pOutColor.hdr.max_luma = PXHdrDisplayPeak();   // 6148: display peak -> real tone mapping
    }
    // 6086: like PXPlay's pl_frame_from_swapchain(), use the swapchain colour
    // space as-is. The 6083 manual tf.color.hdr.max_luma override was the
    // regression that washed out / brightened the image.
    // Preserve the video aspect ratio inside the drawable (letterbox), like
    // PXPlay's target aspect handling.
    float fw = (float)frame.fbo->params.w;
    float fh = (float)frame.fbo->params.h;
    float dar = (float)sw / (float)sh;
    float vw = fw, vh = fw / dar;
    if (vh > fh) { vh = fh; vw = fh * dar; }
    tf.crop = (pl_rect2df){
        .x0 = (fw - vw) * 0.5f, .y0 = (fh - vh) * 0.5f,
        .x1 = (fw + vw) * 0.5f, .y1 = (fh + vh) * 0.5f
    };

    // PXPlay: HQ preset + optional FSR hook, updated live from the slider.
    PXUpdateRenderParams();
    BOOL rendered = pl_render_image(g_pRr, &sf, &tf, &g_pRenderParams);
    if (!rendered && g_pRenderParams.num_hooks > 0) {
        g_pRenderParams.hooks = NULL;
        g_pRenderParams.num_hooks = 0;
        rendered = pl_render_image(g_pRr, &sf, &tf, &g_pRenderParams);
    }
    if (!rendered) {
        if (!g_pLogged) {
            g_pLogged = YES;
            os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[Placebo] pl_render_image failed");
        }
        return;
    }
    if (!pl_swapchain_submit_frame(g_pSc)) return;
    CFAbsoluteTime tSubmitted = CFAbsoluteTimeGetCurrent();
    pl_swapchain_swap_buffers(g_pSc);
    PXCaptureFinalFrame(&sf, &tf, (int)fw, (int)fh);
    CFAbsoluteTime tDone = CFAbsoluteTimeGetCurrent();

    // 6079 pacing diagnostics (read-only; never changes the rendered image).
    PXPerfAccount(t0, tSubmitted, tDone);
    if (!g_pLogged) {
        g_pLogged = YES;
        NSUserDefaults *fmtDefaults = [NSUserDefaults standardUserDefaults];
        [fmtDefaults setInteger:(NSInteger)tf.color.transfer forKey:@"px.plOutTransfer"];
        [fmtDefaults setInteger:(NSInteger)frame.color_space.primaries forKey:@"px.plOutPrim"];
        [fmtDefaults setInteger:(NSInteger)frame.color_repr.sys forKey:@"px.plOutSys"];
        [fmtDefaults setInteger:(NSInteger)frame.fbo->params.w forKey:@"px.plOutW"];
        [fmtDefaults setInteger:(NSInteger)frame.fbo->params.h forKey:@"px.plOutH"];
        [fmtDefaults setInteger:sw forKey:@"px.plSrcW"];
        [fmtDefaults setInteger:sh forKey:@"px.plSrcH"];
        [fmtDefaults setInteger:(NSInteger)sf.color.transfer forKey:@"px.plSrcTransfer"];
        [fmtDefaults setInteger:(NSInteger)sf.color.primaries forKey:@"px.plSrcPrim"];
        [fmtDefaults setFloat:sf.color.hdr.max_luma forKey:@"px.plSrcPeak"];
        [fmtDefaults setFloat:tf.color.hdr.max_luma forKey:@"px.plDstPeak"];
        if (frame.fbo->params.format && frame.fbo->params.format->name) {
            [fmtDefaults setObject:[NSString stringWithUTF8String:frame.fbo->params.format->name]
                            forKey:@"px.plOutFmt"];
        }
        [fmtDefaults synchronize];
        os_log(g_vdec_log, "[Placebo] presenting %dx%d -> %dx%d outTransfer=%d outPrim=%d outFmt=%{public}s srcTransfer=%d srcPeak=%.0f dstPeak=%.0f",
               sw, sh, frame.fbo->params.w, frame.fbo->params.h,
               (int)frame.color_space.transfer, (int)frame.color_space.primaries,
               frame.fbo->params.format ? frame.fbo->params.format->name : "-",
               (int)sf.color.transfer,
               sf.color.hdr.max_luma, tf.color.hdr.max_luma);
    }
}
#endif
#endif

/// Runs PXPlay's Apple upscaling path (MetalFX, Super Resolution 2K/4K).
/// Returns a +1 buffer or NULL when upscaling is off / unsupported.
static void PXCreateFSRBufferAsync(CVPixelBufferRef src, void (^completion)(CVPixelBufferRef)) { // 6428 (vorher PXCreateFSRBuffer sync)
    if (!src) { if (completion) completion(nil); return; }
    NSUserDefaults *defaults = [NSUserDefaults standardUserDefaults];
    int superRes = (int)[defaults integerForKey:@"px.superRes"];
    if (superRes <= 0) { if (completion) completion(nil); return; }
    double mult = (superRes == 2 || superRes >= 3) ? 2.0 : 1.5;
    int sw = (int)CVPixelBufferGetWidth(src);
    int sh = (int)CVPixelBufferGetHeight(src);
    if (sw <= 0 || sh <= 0) { if (completion) completion(nil); return; }
    int ow = (int)lround((double)sw * mult);
    int oh = (int)lround((double)sh * mult);
    BOOL panelNative = (superRes >= 3) &&
        ([defaults objectForKey:@"px.mfxPanel"] == nil ? YES : [defaults boolForKey:@"px.mfxPanel"]);
    if (panelNative) {
        CGSize bs = UIScreen.mainScreen.bounds.size;
        CGFloat sc = UIScreen.mainScreen.scale;
        int scrW = (int)lround(bs.width * sc);
        int scrH = (int)lround(bs.height * sc);
        if (scrW >= 320 && scrH >= 180) {
            int vw = scrW;
            int vh = (int)lround((double)scrW * (double)sh / (double)sw);
            if (vh > scrH) { vh = scrH; vw = (int)lround((double)vh * (double)sw / (double)sh); }
            if (vw > sw && vh > sh) { ow = vw; oh = vh; }
        }
    }
    if (ow > 4096) { ow = 4096; }
    if (oh > 2304) { oh = 2304; }
    if (ow <= sw || oh <= sh) { ow = sw; oh = sh; }
    { int rsPctA41 = (int)[defaults integerForKey:@"px.renderScalePctA41"];
      if (rsPctA41 < 50 || rsPctA41 >= 100) {
          if (PXAutoDRSOnA46()) { // A47 (A46): Auto-DRS Default AN (px.renderScaleAutoA42 explizit 0 = aus)
              if (++g_rsFrameA42 >= 20) {
                  g_rsFrameA42 = 0;
                  uint64_t fidA42 = 0; double rmsA42 = 0; PXReadRenderSnapshotA42(&rmsA42, &fidA42); // A42: Wert+Generation als konsistenter Snapshot (echte GPU-Gesamtzeit, nicht der sekündlich genullte g_pSecRenderMs)
                  if (fidA42 == g_rsSeenFrameIDA42 || fidA42 == 0) { /* A42: kein neuer abgeschlossener Frame seit letzter Auswertung -> nicht erneut zaehlen */ }
                  else { g_rsSeenFrameIDA42 = fidA42;
                  if (rmsA42 > 34.0 && g_rsCurA42 > 85) { if (++g_rsBadA42 >= 2) { g_rsCurA42 -= 5; g_rsBadA42 = 0; g_rsGoodA42 = 0; } } // A47/A46: Mindest-RenderScale 85 %
                  else if (rmsA42 > 0.0 && rmsA42 < 27.0 && [NSProcessInfo processInfo].thermalState < NSProcessInfoThermalStateSerious && g_rsCurA42 < 100) { if (++g_rsGoodA42 >= 4) { g_rsCurA42 += 5; g_rsGoodA42 = 0; g_rsBadA42 = 0; } }
                  else { g_rsBadA42 = 0; g_rsGoodA42 = 0; }
                  }
              }
              if (g_rsCurA42 < 85) g_rsCurA42 = 85; if (g_rsCurA42 > 100) g_rsCurA42 = 100; // A47/A46: Grenzen 85..100
              rsPctA41 = g_rsCurA42;
          } else { g_rsCurA42 = 100; g_rsBadA42 = 0; g_rsGoodA42 = 0; g_rsFrameA42 = 0; { double rsVtmpA42 = 0; PXReadRenderSnapshotA42(&rsVtmpA42, &g_rsSeenFrameIDA42); } }
      }
      if (rsPctA41 >= 50 && rsPctA41 < 100) { ow = (int)lround((double)ow * (double)rsPctA41 / 100.0); oh = (int)lround((double)oh * (double)rsPctA41 / 100.0); ow -= (ow & 1); oh -= (oh & 1); if (ow < sw) ow = sw; if (oh < sh) oh = sh; } } // A41/A42 Diagnose: interne Zielaufloesung skalieren/automatisch (Default 100)
#ifdef PX_HAVE_LIBPLACEBO
    if ([[NSUserDefaults standardUserDefaults] integerForKey:@"px.placebo"] > 0) {
        CVPixelBufferRef placeboOut = [[PXPlaceboRenderer shared] render:src width:ow height:oh];
        if (placeboOut) { if (completion) completion(placeboOut); return; }
    }
#endif
    static BOOL loggedUpscale = NO;
    if (!loggedUpscale) {
        loggedUpscale = YES;
        os_log(g_vdec_log, "[Upscale] MetalFX %{public}dx%{public}d -> %{public}dx%{public}d",
               sw, sh, ow, oh);
    }
    [[PXFSRRenderer shared] render:src width:ow height:oh sharpness:1.0f completion:completion]; // 6428
}


// MARK: - Async display enqueue (keeps the decoder thread free)

static void PXEnqueueFrame(AVSampleBufferDisplayLayer *layer, CVImageBufferRef displayBuffer, CMTime pts, uint64_t frameNum) { PXEnqueueFrameEx(layer, displayBuffer, pts, frameNum, -1, 0, -1); }
static void PXEnqueueFrameEx(AVSampleBufferDisplayLayer *layer,
                           CVImageBufferRef displayBuffer,
                           CMTime pts,
                           uint64_t frameNum,
                           int tag6486, uint64_t srcUid6486, long long srcSlot6486) {
    if (!layer || !displayBuffer) return;
    // 6467 (ChatGPT): erst Sample bauen, dann Zeitbasis ankern (nah am Enqueue), jeden Ausgang zaehlen, serialisiert
    CMVideoFormatDescriptionRef fmtDesc = NULL;
    OSStatus fst = CMVideoFormatDescriptionCreateForImageBuffer(kCFAllocatorDefault, displayBuffer, &fmtDesc);
    if (fst != noErr || !fmtDesc) { g_dbgFmtFail6467++; return; }
    CMSampleBufferRef sbuf = NULL;
    CMSampleTimingInfo timing = {
        .duration = CMTimeMake(1, 30),
        .presentationTimeStamp = pts,
        .decodeTimeStamp = kCMTimeInvalid
    };
    OSStatus err = CMSampleBufferCreateForImageBuffer(kCFAllocatorDefault, displayBuffer, true,
                                                      NULL, NULL, fmtDesc, &timing, &sbuf);
    if (err == noErr && sbuf) { // 6476 Metadaten aller drei Schichten am selben Enqueue (erste 3 + jeder 30.)
        BOOL cap6476 = NO;
        @synchronized ([NSNull null]) { // 6539/A12: Pruefung/Zaehler unter Telemetrie-Lock
            if (g_outMetaFirst6475.length == 0) cap6476 = YES;
            else { g_outMetaCnt6475++; if ((g_outMetaCnt6475 % 30) == 1) cap6476 = YES; }
        }
        if (cap6476) { // Formatierung ausserhalb des Locks; Zuweisung unter Lock
            PXCaptureOutMeta6476(fmtDesc, displayBuffer, sbuf);
            @synchronized ([NSNull null]) { if (g_outMetaFirst6475.length == 0) g_outMetaFirst6475 = g_outMeta6474; }
        }
    }
    CFRelease(fmtDesc);
    if (err != noErr || !sbuf) { g_dbgSbufFail6467++; return; }

    @synchronized ([NSNull null]) { // 6467 serialisiert: Zeitbasis + PTS-Wache + Enqueue + lastEnq
        if (g_pTb6465 == NULL || g_pTbLayer6465 != layer) {
            if (g_pTb6465) { CFRelease(g_pTb6465); g_pTb6465 = NULL; }
            CMTimebaseRef tb = NULL;
            if (CMTimebaseCreateWithSourceClock(kCFAllocatorDefault, CMClockGetHostTimeClock(), &tb) != noErr || !tb) { g_dbgTbFail6467++; CFRelease(sbuf); return; }
            g_lastEnqPts6466Valid = NO;
            CMTime hostNow6471 = CMClockGetTime(CMClockGetHostTimeClock());
            float leadMs6501 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.tbLeadMs"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tbLeadMs"] : 100.0f; // 6501
            if (leadMs6501 < 20.0f) leadMs6501 = 20.0f; if (leadMs6501 > 150.0f) leadMs6501 = 150.0f;
            CMTime init = CMTimeSubtract(hostNow6471, CMTimeMake((int64_t)llroundf(leadMs6501), 1000)); // 6471/6501 TB = HostClock - tbLeadMs (Default 100 ms)
            OSStatus ast = CMTimebaseSetRateAndAnchorTime(tb, 1.0, init, hostNow6471);
            g_tbLeadApplied6501 = leadMs6501; g_dbgLeadMs6501 = leadMs6501;
            if (ast != noErr) { g_dbgAncFail6467++; CFRelease(tb); CFRelease(sbuf); return; }
            g_pTb6465 = tb; g_pTbLayer6465 = layer;
            layer.controlTimebase = tb;
            if (@available(iOS 17.0, *)) { [layer.sampleBufferRenderer flush]; } // 6471 alte Samples gegen alte Timeline loeschen
        }
        float leadNow6501 = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.tbLeadMs"] ? [[NSUserDefaults standardUserDefaults] floatForKey:@"px.tbLeadMs"] : 100.0f; // 6501 Live-Umhaengung
        if (leadNow6501 < 20.0f) leadNow6501 = 20.0f; if (leadNow6501 > 150.0f) leadNow6501 = 150.0f;
        if (g_tbLeadApplied6501 > 0.0f && fabsf(leadNow6501 - g_tbLeadApplied6501) > 0.05f) { CMTime hostNowL = CMClockGetTime(CMClockGetHostTimeClock()); CMTime initL = CMTimeSubtract(hostNowL, CMTimeMake((int64_t)llroundf(leadNow6501), 1000)); OSStatus astL = CMTimebaseSetRateAndAnchorTime(g_pTb6465, 1.0, initL, hostNowL); if (astL == noErr) { g_tbLeadApplied6501 = leadNow6501; } }
        CMTime nowM = CMTimebaseGetTime(g_pTb6465);
        if (g_lastEnqPts6466Valid && CMTimeCompare(pts, g_lastEnqPts6466) <= 0) { g_dbgDupPts6466++; CFRelease(sbuf); return; }
        g_dbgPts6465 = CMTimeGetSeconds(pts); g_dbgTb6465 = CMTimeGetSeconds(nowM); g_dbgDiff6465 = g_dbgPts6465 - g_dbgTb6465; g_dbgRate6465 = CMTimebaseGetRate(g_pTb6465); g_dbgEff6465 = CMTimebaseGetEffectiveRate(g_pTb6465);
        g_dbgLeadMs6501 = leadNow6501; g_dbgTbRel6501 = CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock())) - g_dbgTb6465; // 6501 HostClock - Layer-TB (soll ~ lead)
        if (CMTimeCompare(CMTimeAdd(pts, CMTimeMake(1, 30)), nowM) <= 0) { g_dbgLate6465++; g_pAvDrop++; g_pSecAvDrop++; CFRelease(sbuf); return; }
        if (CMTimeGetSeconds(CMTimeSubtract(pts, nowM)) > 0.2) { g_dbgFut6471++; CFRelease(sbuf); return; } // 6471 verdaechtig weit in der Zukunft -> nicht einreihen
        BOOL ready6465 = layer.readyForMoreMediaData;
        if (@available(iOS 17.0, *)) { ready6465 = layer.sampleBufferRenderer.readyForMoreMediaData; g_dbgStat6465 = (int)layer.sampleBufferRenderer.status; }
        if (!ready6465) { g_dbgNotReady6465++; g_dbgNotReadyR6465++; g_pAvDrop++; g_pSecAvDrop++; CFRelease(sbuf); return; }
        if (@available(iOS 17.0, *)) {
            [layer.sampleBufferRenderer enqueueSampleBuffer:sbuf]; // 6460 thread-safe
            CFRelease(sbuf);
        } else {
            dispatch_async(dispatch_get_main_queue(), ^{
                [layer enqueueSampleBuffer:sbuf];
                CFRelease(sbuf);
            });
        }
        g_pAvEnq++;
        g_pSecAvEnq++;
        { CFAbsoluteTime nowE = CFAbsoluteTimeGetCurrent(); if (g_lastEnqT > 0) { double gapMs = (nowE - g_lastEnqT) * 1000.0; g_enqGapEmaMs = g_enqGapEmaMs * 0.9 + gapMs * 0.1; if (gapMs > g_enqGapMaxMs) g_enqGapMaxMs = gapMs; if (gapMs <= 10.0) g_gapB0++; else if (gapMs <= 20.0) g_gapB1++; else if (gapMs <= 34.0) g_gapB2++; else g_gapB3++; } g_lastEnqT = nowE; } // 6409/6422
        if (g_lastEnqPts6466Valid) { double gapMs6478 = (CMTimeGetSeconds(pts) - CMTimeGetSeconds(g_lastEnqPts6466)) * 1000.0; if (gapMs6478 > 0.0 && gapMs6478 < 100000.0) { int b6478 = gapMs6478 < 18.0 ? 0 : gapMs6478 < 25.0 ? 1 : gapMs6478 < 35.0 ? 2 : gapMs6478 < 50.0 ? 3 : gapMs6478 < 70.0 ? 4 : gapMs6478 < 100.0 ? 5 : 6; g_gapH6478[b6478]++; if (gapMs6478 > g_gapMaxW6478) g_gapMaxW6478 = gapMs6478; } } // 6478 Output-PTS-Luecken-Histogramm
        { PXOut6486 o6486; double psec6486 = CMTimeGetSeconds(pts); o6486.ptsMs = psec6486 * 1000.0; o6486.slot = (g_gridActive6485 && g_gridEpoch6485 >= 0.0) ? (long long)llround((psec6486 - g_gridEpoch6485) * 60.0) : -1; o6486.tag = tag6486; o6486.srcUid = srcUid6486; o6486.srcSlot = srcSlot6486; o6486.t = CFAbsoluteTimeGetCurrent(); g_outRing6486[g_outIdx6486] = o6486; g_outIdx6486 = (g_outIdx6486 + 1) % 256; if (g_outCount6486 < 256) g_outCount6486++; } // 6486 Output-Ring pro eingereihtem Sample
        g_lastEnqPts6466 = pts; g_lastEnqPts6466Valid = YES;
    }
}
static dispatch_queue_t gPXFSRQueue;
static dispatch_semaphore_t gPXFSRSem;
static dispatch_once_t gPXFSROnce;

static void PXFSRInitQueue(void) {
    dispatch_once(&gPXFSROnce, ^{
        gPXFSRQueue = dispatch_queue_create("com.playnation.fsr", DISPATCH_QUEUE_SERIAL);
        // At most two frames in flight: enough to keep the GPU busy without
        // building a latency queue when 4K is slower than real time.
        gPXFSRSem = dispatch_semaphore_create(3); // 6421: weniger stille Verwuerfe (Queue statt Drop)
    });
}

static NSLock *PXDupOutLock(void) { // 6407 Lock fuer g_pLastOutPB (kein dispatch_sync noetig)
    static NSLock *lk = nil;
    static dispatch_once_t onceTok;
    dispatch_once(&onceTok, ^{ lk = [[NSLock alloc] init]; });
    return lk;
}

// 6431/6475 Latest-Wins-Mailbox + geordnetes Duplikat-Output-Reuse (ChatGPT): ein Lock fuer Mailbox, Inflight/Pending-Records, LastOut+UID (Deklarationen oben bei den Globals)

static void PXFSRSubmitOne(CVPixelBufferRef input, CMTime pts, uint64_t frameNum, AVSampleBufferDisplayLayer *layerIn, uint64_t uid6475) { // 6431/6475 (uebernimmt Ownership von input)
    if (uid6475 != 0) g_pUniqProc6474++; // 6474/6475 Unique-Frame an GPU uebergeben
    __strong AVSampleBufferDisplayLayer *layerStrong = layerIn;
    dispatch_async(gPXFSRQueue, ^{
        PXCreateFSRBufferAsync(input, ^(CVPixelBufferRef out) { // 6428 async: Push erst bei GPU-Fertig
            PXDupRec6475 drained; memset(&drained, 0, sizeof(drained)); // 6475 Dups dieses Unique-Frames
            CVPixelBufferRef nPB = NULL; CMTime nPts = kCMTimeInvalid; uint64_t nNum = 0; AVSampleBufferDisplayLayer *nLayer = nil; uint64_t nUid = 0; BOOL hasNext = NO;
            CMTime contDrain6479[16]; uint8_t contKindDrain6479[16]; int contDrainN6479 = 0;
            [PXDupOutLock() lock]; // 6475 atomar: LastOut + Record, naechstes Pending -> Inflight
            drained = g_recInflight6475; g_recInflight6475.uid = 0; g_recInflight6475.n = 0;
            if (g_contN6479 > 0) { contDrainN6479 = g_contN6479; if (contDrainN6479 > 16) contDrainN6479 = 16; memcpy(contDrain6479, g_contPts6479, sizeof(CMTime) * (size_t)contDrainN6479); memcpy(contKindDrain6479, g_contKind6479, (size_t)contDrainN6479); g_contN6479 = 0; } // 6479b
            if (out) {
                if (g_pLastOutPB) CFRelease(g_pLastOutPB);
                g_pLastOutPB = (CVPixelBufferRef)CFRetain(out); // 6407 fuer Duplikat-Reuse
                g_lastOutUid6475 = uid6475;
            }
            if (g_mboxPB) {
                nPB = g_mboxPB; nPts = g_mboxPts; nNum = g_mboxNum; nLayer = g_mboxLayer; nUid = g_mboxUid6475; hasNext = YES;
                g_mboxPB = NULL; g_mboxLayer = nil; g_mboxUid6475 = 0;
                g_recInflight6475 = g_recPending6475; g_recPending6475.uid = 0; g_recPending6475.n = 0;
                if (g_recInflight6475.uid != nUid) { g_recInflight6475.uid = nUid; g_recInflight6475.n = 0; }
            } else { g_fsrBusy6431 = NO; }
            g_hasPendingUnique6482 = (g_mboxPB != NULL); // 6482 Pending-Flag fuer Piper-Druck
            [PXDupOutLock() unlock];
            if (out) {
                if (g_pMidReady && g_pMidPB && g_pPrevPtsValid) { // 6338: Mid vor dem echten Frame
                    CMTime diffT = CMTimeSubtract(pts, g_pPrevPts);
                    CMTime midPts = CMTimeAdd(g_pPrevPts, CMTimeMultiplyByRatio(diffT, 1, 2));
                    if (CMTimeCompare(midPts, g_pPrevPts) > 0 && CMTimeCompare(midPts, pts) < 0)
                        PXEnqueueFrame(layerStrong, (CVImageBufferRef)g_pMidPB, midPts, frameNum);
                }
                g_pMidReady = NO;
                if (!g_directPresented) { // 6409 Pacer: Latest speichern statt sofort enqueuen
                    NSUserDefaults *udP2 = [NSUserDefaults standardUserDefaults];
                    BOOL pacerOn2 = [udP2 objectForKey:@"px.pacer"] ? [udP2 boolForKey:@"px.pacer"] : YES;
                    if (pacerOn2 && !g_pTb6465) {
                        PX_PacePush((CVPixelBufferRef)out, pts, frameNum); // 6413 FIFO statt Latest-only
                    } else {
                        PXEnqueueFrameEx(layerStrong, (CVImageBufferRef)out, pts, frameNum, 1, uid6475, g_uidSlotMap6486[uid6475 & 63]);
                    }
                }
                for (int di6475 = 0; di6475 < drained.n; di6475++) { // 6475 Dups in Reihenfolge, gleicher Pixelbuffer, eigene PTS
                    if (CMTimeCompare(drained.pts[di6475], pts) > 0) { PXEnqueueFrameEx(layerStrong, (CVImageBufferRef)out, drained.pts[di6475], frameNum, 2, uid6475, g_uidSlotMap6486[uid6475 & 63]); g_pDupReuse6475++; }
                }
                for (int ci6479 = 0; ci6479 < contDrainN6479; ci6479++) { // 6479b Continuity fuer verdraengte Pending-Owner: NACH Inflight-PTS, VOR dem naechsten Unique
                    if (CMTimeCompare(contDrain6479[ci6479], pts) > 0) { PXEnqueueFrameEx(layerStrong, (CVImageBufferRef)out, contDrain6479[ci6479], 0, 3, uid6475, g_uidSlotMap6486[uid6475 & 63]); if (contKindDrain6479[ci6479]) g_pContUniq6479++; else g_pContDup6479++; }
                }
                if (contDrainN6479 > g_contRunMax6479) g_contRunMax6479 = contDrainN6479;
                { int tpm6480 = (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.hdrTestPattern"]; if (tpm6480 >= 4 && tpm6480 <= 6) { NSString *pyS6480 = PXSamplePatternGrid6480(out, tpm6480 - 3); @synchronized ([NSNull null]) { g_pipeY6480 = pyS6480; } } else if (tpm6480 == 12) { (void)PXSampleColorPatches6503(out); } else if (tpm6480 == 18) { PXSampleColor36_6511(out); } else if ((tpm6480 == 13 || tpm6480 == 14) && uid6475 != 0) { int ix65 = (int)(uid6475 & 63); if (g_tpUidValid6506[ix65]) { PXGhostSample6506(out, g_tpUidMode6506[ix65], g_tpUidOff6506[ix65], g_tpUidStep6506[ix65]); } } else if (tpm6480 == 15 && uid6475 != 0) { int ix67 = (int)(uid6475 & 63); if (g_tpUidValid6506[ix67]) { PXGhostOffSample6507(out, g_tpUidPhase6507[ix67]); } } else if ((tpm6480 == 16 || tpm6480 == 17) && uid6475 != 0) { int ix68 = (int)(uid6475 & 63); if (g_tpUidValid6506[ix68]) { PXGhostHudSample6508(out, g_tpUidPhase6507[ix68]); } } } // 6480/6503/6506/6507/6508 Output-Codes der Pipeline
                PXUpdateOutTemporal6490(out); // 6490 Output-Temporalitaet (Unique-Output)
                g_pPrevPts = pts; g_pPrevPtsValid = YES; // 6338
                CVPixelBufferRelease(out);
            } else {
                PXEnqueueFrameEx(layerStrong, (CVImageBufferRef)input, pts, frameNum, 1, uid6475, g_uidSlotMap6486[uid6475 & 63]);
                for (int di6475 = 0; di6475 < drained.n; di6475++) { // 6475 Fallback-Buffer fuer Dups
                    if (CMTimeCompare(drained.pts[di6475], pts) > 0) { PXEnqueueFrameEx(layerStrong, (CVImageBufferRef)input, drained.pts[di6475], frameNum, 2, uid6475, g_uidSlotMap6486[uid6475 & 63]); g_pDupReuse6475++; }
                }
                for (int ci6479 = 0; ci6479 < contDrainN6479; ci6479++) { // 6479b Continuity-Buffer-Fallback
                    if (CMTimeCompare(contDrain6479[ci6479], pts) > 0) { PXEnqueueFrameEx(layerStrong, (CVImageBufferRef)input, contDrain6479[ci6479], 0, 3, uid6475, g_uidSlotMap6486[uid6475 & 63]); if (contKindDrain6479[ci6479]) g_pContUniq6479++; else g_pContDup6479++; }
                }
                if (contDrainN6479 > g_contRunMax6479) g_contRunMax6479 = contDrainN6479;
            }
            { // 6483 Event-Ring (letzte 256 Unique-Frames inkl. Continuity/Spitzen-Flags)
                PXEv6483 ev6483; ev6483.uid = uid6475; ev6483.ptsMs = (CMTIME_IS_NUMERIC(pts) ? CMTimeGetSeconds(pts) : 0.0) * 1000.0; ev6483.tEvt = CFAbsoluteTimeGetCurrent();
                double rsnapA42 = 0; uint64_t rsidA42 = 0; PXReadRenderSnapshotA42(&rsnapA42, &rsidA42); // A42: konsistenter Snapshot statt ungeschütztem Zugriff
                ev6483.renderMs = (float)rsnapA42; ev6483.s1 = (float)g_lastS1_6483; ev6483.s2 = (float)g_lastS2_6483; ev6483.flowMs = (float)[[NSUserDefaults standardUserDefaults] doubleForKey:@"px.flowMsAvg"];
                int fl6483 = 0; if (contDrainN6479 > 0) fl6483 |= 1; if (rsnapA42 > 33.3) fl6483 |= 2; if (rsnapA42 > 40.0) fl6483 |= 4; if (rsnapA42 > 50.0) fl6483 |= 8; if (drained.n > 0) fl6483 |= 16;
                ev6483.flags = fl6483; ev6483.cont = contDrainN6479; ev6483.pend = g_hasPendingUnique6482 ? 1 : 0; ev6483.pip = PXPiperBusy();
                @synchronized ([NSNull null]) { g_evRing6483[g_evIdx6483] = ev6483; g_evIdx6483 = (g_evIdx6483 + 1) % 256; if (g_evCount6483 < 256) g_evCount6483++; }
            }
            CFRelease(input);
            if (hasNext) PXFSRSubmitOne(nPB, nPts, nNum, nLayer, nUid);
        });
    });
}
static void PXFSRMailboxOffer(CVPixelBufferRef pb, CMTime pts, uint64_t num, AVSampleBufferDisplayLayer *layer, uint64_t uid6475) { // 6431/6475/6479b (uebernimmt Ownership des Retain-Refs)
    BOOL submit = NO; CVPixelBufferRef runPB = NULL; CMTime runPts = kCMTimeInvalid; uint64_t runNum = 0; AVSampleBufferDisplayLayer *runLayer = nil;
    [PXDupOutLock() lock];
    if (g_fsrBusy6431) {
        if (g_mboxPB) {
            if (g_mboxUid6475 != 0) g_pUniqRepl6474++;
            uint64_t oldUid = g_mboxUid6475; int oldN = g_recPending6475.n;
            if (g_pLastOutPB && oldUid != 0) { // 6479b Continuity: PTS des verdraengten Owners + Dups geordnet vormerken (Drain beim Completion des Inflight)
                int added = 0;
                if (g_contN6479 < 16) { g_contPts6479[g_contN6479] = g_mboxPts; g_contKind6479[g_contN6479] = 1; g_contN6479++; added++; }
                for (int ci = 0; ci < oldN && g_contN6479 < 16; ci++) { if (CMTimeCompare(g_recPending6475.pts[ci], g_mboxPts) > 0) { g_contPts6479[g_contN6479] = g_recPending6475.pts[ci]; g_contKind6479[g_contN6479] = 0; g_contN6479++; added++; } }
                int uncovered = oldN - (added > 0 ? added - 1 : 0); if (uncovered > 0) g_pDupDropped6475 += (uint64_t)uncovered;
                if (g_contN6479 > g_contHWM6482) g_contHWM6482 = g_contN6479; // 6482 High-Water
                int needed6482 = 1 + oldN; if (added < needed6482) g_pContOverflow6482 += (uint64_t)(needed6482 - added); // 6482 Overflow-Zaehler
            } else {
                g_pDupDropped6475 += (uint64_t)oldN; // 6475/6479b kein Fallback-Output vorhanden
            }
            CFRelease(g_mboxPB); g_fsDrop++;
        }
        g_mboxPB = pb; g_mboxPts = pts; g_mboxNum = num; g_mboxLayer = layer; g_mboxUid6475 = uid6475;
        g_recPending6475.uid = uid6475; g_recPending6475.n = 0;
        g_hasPendingUnique6482 = YES; // 6482 Pending-Flag fuer Piper-Druck
    } else {
        g_fsrBusy6431 = YES; submit = YES; runPB = pb; runPts = pts; runNum = num; runLayer = layer;
        g_recInflight6475.uid = uid6475; g_recInflight6475.n = 0;
    }
    [PXDupOutLock() unlock];
    if (submit) PXFSRSubmitOne(runPB, runPts, runNum, runLayer, uid6475);
}
// 6478 Klassifikation v2: 10-Bit-Luma; global (mean/frac/shift) + lokale Aenderung (Zell-Cluster, 3x3-Tiles) + 96x54-Diagnose
static BOOL PXClassifyFrame6478(CVImageBufferRef buf, BOOL *globalOKOut, BOOL *localOKOut, BOOL *hadPrevOut) {
    if (globalOKOut) *globalOKOut = NO;
    if (localOKOut) *localOKOut = NO;
    if (hadPrevOut) *hadPrevOut = NO;
    if (!buf) return NO;
    int w = (int)CVPixelBufferGetWidth(buf), h = (int)CVPixelBufferGetHeight(buf);
    if (w < 64 || h < 48) return NO;
    OSType fmt = CVPixelBufferGetPixelFormatType(buf);
    BOOL biplanar = (CVPixelBufferGetPlaneCount(buf) >= 2);
    BOOL bgra = (fmt == kCVPixelFormatType_32BGRA || fmt == kCVPixelFormatType_32ARGB);
    if (!biplanar && !bgra) return NO;
    if (CVPixelBufferLockBaseAddress(buf, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return NO;
    const int GW = 48, GH = 27;
    static uint16_t cur10[48*27], curHi10[96*54];
    BOOL okSamp = NO;
    if (biplanar) {
        const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(buf, 0);
        size_t stride = CVPixelBufferGetBytesPerRowOfPlane(buf, 0);
        int pw = (int)CVPixelBufferGetWidthOfPlane(buf, 0), ph = (int)CVPixelBufferGetHeightOfPlane(buf, 0);
        if (base && stride > 0 && pw >= 64 && ph >= 48) {
            okSamp = YES;
            BOOL is10 = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);
            for (int y = 0; y < GH; y++) { for (int x = 0; x < GW; x++) { int acc = 0; for (int sy4 = 0; sy4 < 4; sy4++) { const uint8_t *row = base + (size_t)(((y * 4 + sy4) * ph) / (GH * 4)) * stride; for (int sx4 = 0; sx4 < 4; sx4++) { int px = (((x * 4 + sx4) * pw) / (GW * 4)); int v; if (is10) { const uint16_t *r16 = (const uint16_t *)row; v = (int)(r16[px] >> 6); } else { v = ((int)row[px]) << 2; } acc += v; } } cur10[y * GW + x] = (uint16_t)(acc >> 4); } }
            for (int y = 0; y < 54; y++) { for (int x = 0; x < 96; x++) { int acc = 0; for (int sy2 = 0; sy2 < 2; sy2++) { const uint8_t *row = base + (size_t)(((y * 2 + sy2) * ph) / (54 * 2)) * stride; for (int sx2 = 0; sx2 < 2; sx2++) { int px = (((x * 2 + sx2) * pw) / (96 * 2)); int v; if (is10) { const uint16_t *r16 = (const uint16_t *)row; v = (int)(r16[px] >> 6); } else { v = ((int)row[px]) << 2; } acc += v; } } curHi10[y * 96 + x] = (uint16_t)(acc >> 2); } }
        }
    } else {
        const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(buf);
        size_t stride = CVPixelBufferGetBytesPerRow(buf);
        int comp = (fmt == kCVPixelFormatType_32BGRA) ? 1 : 2;
        if (base && stride > 0) {
            okSamp = YES;
            for (int y = 0; y < GH; y++) { for (int x = 0; x < GW; x++) { int acc = 0; for (int sy4 = 0; sy4 < 4; sy4++) { const uint8_t *row = base + (size_t)(((y * 4 + sy4) * h) / (GH * 4)) * stride; for (int sx4 = 0; sx4 < 4; sx4++) { acc += ((int)row[(((x * 4 + sx4) * w) / (GW * 4)) * 4 + comp]) << 2; } } cur10[y * GW + x] = (uint16_t)(acc >> 4); } }
            for (int y = 0; y < 54; y++) { for (int x = 0; x < 96; x++) { int acc = 0; for (int sy2 = 0; sy2 < 2; sy2++) { const uint8_t *row = base + (size_t)(((y * 2 + sy2) * h) / (54 * 2)) * stride; for (int sx2 = 0; sx2 < 2; sx2++) { acc += ((int)row[(((x * 2 + sx2) * w) / (96 * 2)) * 4 + comp]) << 2; } } curHi10[y * 96 + x] = (uint16_t)(acc >> 2); } }
        }
    }
    CVPixelBufferUnlockBaseAddress(buf, kCVPixelBufferLock_ReadOnly);
    if (!okSamp) return NO;
    BOOL globalOK = NO, localOK = NO, hadPrev = NO;
    if (g_prev10Valid6478 && g_prev10W6478 == w && g_prev10H6478 == h) {
        hadPrev = YES;
        int d10[48*27]; long sum10 = 0; int changed = 0; int hist[1024]; memset(hist, 0, sizeof(hist)); int maxd = 0;
        for (int i = 0; i < 1296; i++) { int d = (int)cur10[i] - (int)g_prev10_6478[i]; if (d < 0) d = -d; d10[i] = d; sum10 += d; if (d > 16) changed++; hist[d]++; if (d > maxd) maxd = d; }
        double mean10 = (double)sum10 / 1296.0, mean8 = mean10 / 4.0, frac = (double)changed / 1296.0;
        int want = (int)(1296 * 0.95), acc = 0, p95 = 0; for (int bb = 0; bb < 1024; bb++) { acc += hist[bb]; if (acc >= want) { p95 = bb; break; } }
        // groesster Cluster geaenderter Zellen (4-Nachbarschaft)
        uint8_t vis[48*27]; memset(vis, 0, sizeof(vis)); int largest = 0; int st[48*27];
        for (int i = 0; i < 1296; i++) { if (d10[i] <= 16 || vis[i]) continue; int sp = 0, cnt = 0; st[sp++] = i; vis[i] = 1; while (sp > 0) { int c = st[--sp]; cnt++; int cx = c % GW, cy = c / GW; int nb[4] = { cx > 0 ? c - 1 : -1, cx < GW - 1 ? c + 1 : -1, cy > 0 ? c - GW : -1, cy < GH - 1 ? c + GW : -1 }; for (int k = 0; k < 4; k++) { int n = nb[k]; if (n >= 0 && !vis[n] && d10[n] > 16) { vis[n] = 1; st[sp++] = n; } } } if (cnt > largest) largest = cnt; }
        // geaenderte 3x3-Tiles (16x9), Mittel > 16 (10-Bit) und deren groesster Cluster
        BOOL tch[16*9]; for (int ty = 0; ty < 9; ty++) for (int tx = 0; tx < 16; tx++) { int sm = 0; for (int dy = 0; dy < 3; dy++) for (int dx = 0; dx < 3; dx++) sm += d10[(ty * 3 + dy) * GW + tx * 3 + dx]; tch[ty * 16 + tx] = ((sm / 9) > 16); }
        uint8_t visT[16*9]; memset(visT, 0, sizeof(visT)); int largestT = 0; int stT[16*9];
        for (int i = 0; i < 144; i++) { if (!tch[i] || visT[i]) continue; int sp = 0, cnt = 0; stT[sp++] = i; visT[i] = 1; while (sp > 0) { int c = stT[--sp]; cnt++; int cx = c % 16, cy = c / 16; int nb[4] = { cx > 0 ? c - 1 : -1, cx < 15 ? c + 1 : -1, cy > 0 ? c - 16 : -1, cy < 8 ? c + 16 : -1 }; for (int k = 0; k < 4; k++) { int n = nb[k]; if (n >= 0 && !visT[n] && tch[n]) { visT[n] = 1; stT[sp++] = n; } } } if (cnt > largestT) largestT = cnt; }
        // 96x54-Diagnose
        int hiMax = 0, hiCnt = 0; for (int i = 0; i < 96*54; i++) { int d = (int)curHi10[i] - (int)g_prevHi10_6478[i]; if (d < 0) d = -d; if (d > hiMax) hiMax = d; if (d > 16) hiCnt++; }
        // Versatzsuche (10-Bit) fuer globale Repeat-Aehnlichkeit
        double bestMean10 = mean10; int bestIx = 3, bestIy = 3; const float sh[7] = { -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f };
        for (int ix = 0; ix < 7; ix++) for (int iy = 0; iy < 7; iy++) { if (ix == 3 && iy == 3) continue; float dxf = sh[ix], dyf = sh[iy]; long ssum = 0; int cnt = 0; for (int yy = 2; yy < GH - 2; yy++) for (int xx = 2; xx < GW - 2; xx++) { float sx = (float)xx + dxf, sy = (float)yy + dyf; int x0 = (int)floorf(sx), y0 = (int)floorf(sy); float tx = sx - (float)x0, ty = sy - (float)y0; float pv = (float)g_prev10_6478[y0*GW+x0] * (1.0f - tx) * (1.0f - ty) + (float)g_prev10_6478[y0*GW+x0+1] * tx * (1.0f - ty) + (float)g_prev10_6478[(y0+1)*GW+x0] * (1.0f - tx) * ty + (float)g_prev10_6478[(y0+1)*GW+x0+1] * tx * ty; ssum += (long)(fabsf((float)cur10[yy*GW+xx] - pv) + 0.5f); cnt++; } float sm = (float)ssum / (float)cnt; if (sm < bestMean10) { bestMean10 = sm; bestIx = ix; bestIy = iy; } }
        float dxs = sh[bestIx] * (float)w / (float)GW, dys = sh[bestIy] * (float)h / (float)GH; float shiftPx = sqrtf(dxs * dxs + dys * dys);
        globalOK = (mean8 <= 2.0 && frac <= 0.02 && shiftPx <= 1.0f);
        int singleStrong = 0, pairStrong = 0; // 6478 abgestuftes lokales Veto: Einzelzelle >=8 (8-Bit), 2 benachbarte Zellen je >=3 (8-Bit)
        for (int i = 0; i < 1296; i++) { if (d10[i] > 32) singleStrong++; int cx = i % GW; if (cx < GW - 1 && d10[i] > 12 && d10[i + 1] > 12) pairStrong++; if (i + GW < 1296 && d10[i] > 12 && d10[i + GW] > 12) pairStrong++; }
        localOK = (largest < 3 && largestT < 2 && singleStrong == 0 && pairStrong == 0);
        g_lastMean8_6478 = mean8; g_lastFrac8_6478 = frac; g_lastP95Cell8_6478 = (double)p95 / 4.0; g_lastMaxCell8_6478 = maxd / 4; g_lastChangedCells6478 = changed; g_lastCluster6478 = largest; g_lastTileCluster6478 = largestT; g_lastHiresMax8_6478 = hiMax / 4; g_lastHiresCnt6478 = hiCnt; g_lastShiftPxInt6478 = (int)(shiftPx + 0.5f);
        g_cmpCnt6478++;
        double p958 = (double)p95 / 4.0, hi8 = (double)hiMax / 4.0, max8 = (double)(maxd / 4);
        g_sumMean8_6478 += mean8; g_sumP95_6478 += p958; g_sumCluster6478 += largest;
        if (mean8 > g_maxMean8_6478) g_maxMean8_6478 = mean8; if (p958 > g_maxP95_6478) g_maxP95_6478 = p958; if (max8 > g_maxCell8_6478) g_maxCell8_6478 = max8; if (largest > g_maxCluster6478) g_maxCluster6478 = largest; if (largestT > g_maxTileCluster6478) g_maxTileCluster6478 = largestT; if (hi8 > g_maxHires6478) g_maxHires6478 = hi8; if (hiCnt > g_maxHiresCnt6478) g_maxHiresCnt6478 = hiCnt;
        if (globalOK) { g_globalOKCnt6478++; if (!localOK) g_localRejCnt6478++; else { g_confCnt6478++; if (mean8 > g_confMaxMean8_6478) g_confMaxMean8_6478 = mean8; if (largest > g_confMaxCluster6478) g_confMaxCluster6478 = largest; if (largestT > g_confMaxTile6478) g_confMaxTile6478 = largestT; if (hi8 > g_confMaxHires6478) g_confMaxHires6478 = hi8; if (maxd / 4 > g_confMaxCell6478) g_confMaxCell6478 = maxd / 4; } }
        else { g_uniqByGlobalCnt6478++; if (largest < g_uniqMinCluster6478) g_uniqMinCluster6478 = largest; if (mean8 < g_uniqMinMean8_6478) g_uniqMinMean8_6478 = mean8; if (hiMax < g_uniqMinHires6478) g_uniqMinHires6478 = hiMax; }
    }
    memcpy(g_prev10_6478, cur10, sizeof(cur10)); memcpy(g_prevHi10_6478, curHi10, sizeof(curHi10)); g_prev10Valid6478 = YES; g_prev10W6478 = w; g_prev10H6478 = h;
    if (globalOKOut) *globalOKOut = globalOK; if (localOKOut) *localOKOut = localOK; if (hadPrevOut) *hadPrevOut = hadPrev;
    return (hadPrev && globalOK && localOK);
}

// 6477 PQ-Testmuster: absolute Nits -> ST2084 inverse EOTF -> lineare RGB -> BT.2020 NCL YCbCr -> limited 10-bit P010 (x420)
static double PXPQInv6477(double nits) {
    if (nits <= 0.0) return 0.0;
    double L = nits / 10000.0;
    const double m1 = 2610.0 / 16384.0, m2 = 2523.0 / 32.0, c1 = 3424.0 / 4096.0, c2 = 2413.0 / 128.0, c3 = 2392.0 / 128.0;
    double Ym = pow(L, m1);
    double N = pow((c1 + c2 * Ym) / (1.0 + c3 * Ym), m2);
    if (N < 0.0) N = 0.0; if (N > 1.0) N = 1.0;
    return N;
}
static void PXPQEncYCbCr6477(double rN, double gN, double bN, int *y10, int *cb10, int *cr10) {
    double Y = 0.2627 * rN + 0.6780 * gN + 0.0593 * bN; // BT.2020 NCL
    double Cb = (bN - Y) / 1.8814; // 2*(1-0.0593)
    double Cr = (rN - Y) / 1.4746; // 2*(1-0.2627)
    int yi = (int)lround(64.0 + Y * 876.0);
    int cbi = (int)lround(512.0 + Cb * 896.0);
    int cri = (int)lround(512.0 + Cr * 896.0);
    if (yi < 64) yi = 64; if (yi > 940) yi = 940;
    if (cbi < 64) cbi = 64; if (cbi > 960) cbi = 960;
    if (cri < 64) cri = 64; if (cri > 960) cri = 960;
    *y10 = yi; *cb10 = cbi; *cr10 = cri;
}
static CVPixelBufferRef g_testPatCache6477 = NULL; static int g_testPatMode6477 = -1, g_testPatW6477 = 0, g_testPatH6477 = 0;
static CVPixelBufferRef PXMakeTestPatternDims6477(int mode, int w, int h) {
    if (g_testPatCache6477 && g_testPatMode6477 == mode && g_testPatW6477 == w && g_testPatH6477 == h) return (CVPixelBufferRef)CFRetain(g_testPatCache6477);
    if (g_testPatCache6477) { CVPixelBufferRelease(g_testPatCache6477); g_testPatCache6477 = NULL; g_testPatMode6477 = -1; }
    int cols = (mode == 2) ? 1 : (mode == 3 ? 6 : 5), rows = (mode == 2) ? 1 : 2;
    int nReg = cols * rows;
    int *regY = (int *)calloc((size_t)nReg, sizeof(int)), *regCb = (int *)calloc((size_t)nReg, sizeof(int)), *regCr = (int *)calloc((size_t)nReg, sizeof(int));
    int *colY = NULL;
    if (mode == 2) { colY = (int *)malloc((size_t)w * sizeof(int)); for (int x = 0; x < w; x++) { double nits = 0.1 * pow(16000.0, (double)x / (double)(w - 1)); double N = PXPQInv6477(nits); int yv = (int)lround(64.0 + N * 876.0); if (yv < 64) yv = 64; if (yv > 940) yv = 940; colY[x] = yv; } }
    static const double kNits6477[10] = { 0.0, 1.0, 10.0, 50.0, 100.0, 203.0, 400.0, 600.0, 1000.0, 1600.0 };
    for (int r = 0; r < rows; r++) for (int c = 0; c < cols; c++) {
        int idx = r * cols + c; double rn = 0, gn = 0, bn = 0;
        if (mode == 1) { double N = PXPQInv6477(kNits6477[idx < 10 ? idx : 9]); rn = gn = bn = N; }
        else if (mode == 2) { rn = gn = bn = 0.5; } // Chroma neutral, Luma aus colY
        else { double L = (r < 1) ? 100.0 : 600.0; double N = PXPQInv6477(L); int ci = c; rn = (ci == 0 || ci == 4 || ci == 5) ? N : 0.0; gn = (ci == 1 || ci == 3 || ci == 5) ? N : 0.0; bn = (ci == 2 || ci == 3 || ci == 4) ? N : 0.0; PXPQEncYCbCr6477(rn, gn, bn, &regY[idx], &regCb[idx], &regCr[idx]); continue; }
        PXPQEncYCbCr6477(rn, gn, bn, &regY[idx], &regCb[idx], &regCr[idx]);
    }
    NSDictionary *attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
    CVPixelBufferRef pb = NULL;
    CVReturn cr = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, (__bridge CFDictionaryRef)attrs, &pb);
    if (cr != kCVReturnSuccess || !pb) { free(regY); free(regCb); free(regCr); free(colY); return NULL; }
    CVPixelBufferLockBaseAddress(pb, 0);
    uint16_t *yp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0); size_t ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0) / 2; int yh = (int)CVPixelBufferGetHeightOfPlane(pb, 0);
    uint16_t *cp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 1); size_t cs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1) / 2; int chh = (int)CVPixelBufferGetHeightOfPlane(pb, 1), cww = (int)CVPixelBufferGetWidthOfPlane(pb, 1);
    if (yp && cp) {
        if (mode == 2) {
            for (int y = 0; y < yh; y++) { uint16_t *row = yp + (size_t)y * ys; for (int x = 0; x < w; x++) row[x] = (uint16_t)(colY[x] << 6); }
            for (int cy = 0; cy < chh; cy++) { uint16_t *row = cp + (size_t)cy * cs; for (int cx = 0; cx < cww; cx++) { row[cx * 2] = (uint16_t)(512 << 6); row[cx * 2 + 1] = (uint16_t)(512 << 6); } }
        } else {
            for (int y = 0; y < yh; y++) { int r = (y * rows) / yh; if (r >= rows) r = rows - 1; uint16_t *row = yp + (size_t)y * ys; for (int c = 0; c < cols; c++) { int x0 = (c * w) / cols, x1 = ((c + 1) * w) / cols; uint16_t v = (uint16_t)(regY[r * cols + c] << 6); for (int x = x0; x < x1 && x < w; x++) row[x] = v; } }
            for (int cy = 0; cy < chh; cy++) { int yL = cy * 2; int r = (yL * rows) / yh; if (r >= rows) r = rows - 1; uint16_t *row = cp + (size_t)cy * cs; for (int c = 0; c < cols; c++) { int cx0 = (c * cww) / cols, cx1 = ((c + 1) * cww) / cols; uint16_t cbv = (uint16_t)(regCb[r * cols + c] << 6), crv = (uint16_t)(regCr[r * cols + c] << 6); for (int cx = cx0; cx < cx1 && cx < cww; cx++) { row[cx * 2] = cbv; row[cx * 2 + 1] = crv; } } }
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    free(regY); free(regCb); free(regCr); free(colY);
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    g_testPatCache6477 = pb; g_testPatMode6477 = mode; g_testPatW6477 = w; g_testPatH6477 = h;
    return (CVPixelBufferRef)CFRetain(pb);
}
static CVPixelBufferRef PXMakeTestPattern6477(int mode) { return PXMakeTestPatternDims6477(mode, 2732, 1537); } // 6480 Wrapper Panel-Format
// 6496: Bewegtes Testmuster (1920x1080) fuer MV-Richtungs-/Betragstest: helles 240x180-Karree +8 px/Frame (Modus 8 = X, 9 = Y)
static CVPixelBufferRef PXMakeMovingPattern6496(int mode, int w, int h, int step) {
    int yBg = (int)lround(64.0 + PXPQInv6477(2.0) * 876.0);
    int yHi = (int)lround(64.0 + PXPQInv6477(300.0) * 876.0);
    int yMid = (int)lround(64.0 + PXPQInv6477(120.0) * 876.0); (void)yMid;
    NSDictionary *attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
    CVPixelBufferRef pb = NULL;
    CVReturn cr = CVPixelBufferCreate(kCFAllocatorDefault, (size_t)w, (size_t)h, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, (__bridge CFDictionaryRef)attrs, &pb);
    if (cr != kCVReturnSuccess || !pb) return NULL;
    CVPixelBufferLockBaseAddress(pb, 0);
    uint16_t *yp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0); size_t ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0) / 2; int yh = (int)CVPixelBufferGetHeightOfPlane(pb, 0);
    uint16_t *cp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 1); size_t cs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1) / 2; int chh = (int)CVPixelBufferGetHeightOfPlane(pb, 1), cww = (int)CVPixelBufferGetWidthOfPlane(pb, 1);
    int bw = 240, bh = 180;
    int bx = (mode == 8) ? (300 + step) : 840; // 6497: step = Offset px
    int by = (mode == 8) ? 450 : (150 + step);
    if (yp) {
        uint16_t bg16 = (uint16_t)(yBg << 6);
        for (int y = 0; y < yh; y++) { uint16_t *row = yp + (size_t)y * ys; for (int x = 0; x < w; x++) row[x] = bg16; }
        { uint16_t sqLut6497[32]; for (int i = 0; i < 32; i++) { double nits = 8.0 + 280.0 * (double)i / 31.0; sqLut6497[i] = (uint16_t)(lround(64.0 + PXPQInv6477(nits) * 876.0) << 6); } for (int y = by; y < by + bh && y < yh; y++) { uint16_t *row = yp + (size_t)y * ys; int ly = y - by; for (int x = bx; x < bx + bw && x < w; x++) { int lx = x - bx; uint32_t hsh = ((uint32_t)(lx >> 4) * 73856093u) ^ ((uint32_t)(ly >> 4) * 19349663u); hsh ^= hsh >> 13; hsh *= 0x5bd1e995u; hsh ^= hsh >> 15; row[x] = sqLut6497[(hsh >> 5) & 31]; } } } // 6497 aperiodisches Blockmuster statt Schachbrett
    }
    if (cp) { uint16_t n16 = (uint16_t)(512 << 6); for (int cy = 0; cy < chh; cy++) { uint16_t *row = cp + (size_t)cy * cs; for (int cx = 0; cx < cww; cx++) { row[cx * 2] = n16; row[cx * 2 + 1] = n16; } } }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    return pb;
}
// 6497: Global scrollendes aperiodisches Texturmuster (Modus 10 = +X, 11 = +Y, offPx px/Frame) fuer MV-Einheiten-/Vorzeichen-Kalibrierung
static CVPixelBufferRef PXMakeScrollPattern6497(int mode, int w, int h, int offPx) {
    static CVPixelBufferRef base = NULL; static int baseW = 0, baseH = 0;
    if (!base || baseW != w || baseH != h) {
        if (base) { CVPixelBufferRelease(base); base = NULL; }
        NSDictionary *attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
        CVPixelBufferRef bpb = NULL;
        if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)w, (size_t)h, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, (__bridge CFDictionaryRef)attrs, &bpb) != kCVReturnSuccess || !bpb) return NULL;
        CVPixelBufferLockBaseAddress(bpb, 0);
        uint16_t *byp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(bpb, 0); size_t bys = CVPixelBufferGetBytesPerRowOfPlane(bpb, 0) / 2; int byh = (int)CVPixelBufferGetHeightOfPlane(bpb, 0);
        if (byp) {
            uint16_t lut[32]; for (int i = 0; i < 32; i++) { double nits = 4.0 + 300.0 * (double)i / 31.0; lut[i] = (uint16_t)(lround(64.0 + PXPQInv6477(nits) * 876.0) << 6); }
            for (int y = 0; y < byh; y++) { uint16_t *row = byp + (size_t)y * bys; int gy = y >> 3; for (int x = 0; x < w; x++) { uint32_t hsh = ((uint32_t)(x >> 3) * 73856093u) ^ ((uint32_t)gy * 19349663u); hsh ^= hsh >> 13; hsh *= 0x5bd1e995u; hsh ^= hsh >> 15; row[x] = lut[(hsh >> 5) & 31]; } }
        }
        CVPixelBufferUnlockBaseAddress(bpb, 0);
        base = bpb; baseW = w; baseH = h;
    }
    NSDictionary *attrs2 = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
    CVPixelBufferRef pb = NULL;
    if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)w, (size_t)h, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, (__bridge CFDictionaryRef)attrs2, &pb) != kCVReturnSuccess || !pb) return NULL;
    CVPixelBufferLockBaseAddress(pb, 0);
    CVPixelBufferLockBaseAddress(base, kCVPixelBufferLock_ReadOnly);
    uint16_t *yp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0); size_t ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0) / 2; int yh = (int)CVPixelBufferGetHeightOfPlane(pb, 0);
    const uint16_t *byp2 = (const uint16_t *)CVPixelBufferGetBaseAddressOfPlane(base, 0); size_t bys2 = CVPixelBufferGetBytesPerRowOfPlane(base, 0) / 2; int byh2 = (int)CVPixelBufferGetHeightOfPlane(base, 0);
    int offX = (mode == 10) ? ((offPx % w + w) % w) : 0; int offY = (mode == 11) ? ((offPx % h + h) % h) : 0;
    if (yp && byp2) {
        for (int y = 0; y < yh; y++) { int sy = (offY == 0) ? y : ((y - offY + byh2 * 8) % byh2); const uint16_t *srow = byp2 + (size_t)sy * bys2; uint16_t *drow = yp + (size_t)y * ys; if (offX == 0) { memcpy(drow, srow, (size_t)w * sizeof(uint16_t)); } else { memcpy(drow, srow + (w - offX), (size_t)offX * sizeof(uint16_t)); memcpy(drow + offX, srow, (size_t)(w - offX) * sizeof(uint16_t)); } }
    }
    uint16_t *cp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 1); size_t cs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1) / 2; int chh = (int)CVPixelBufferGetHeightOfPlane(pb, 1), cww = (int)CVPixelBufferGetWidthOfPlane(pb, 1);
    if (cp) { uint16_t n16 = (uint16_t)(512 << 6); for (int cy = 0; cy < chh; cy++) { uint16_t *row = cp + (size_t)cy * cs; for (int cx = 0; cx < cww; cx++) { row[cx * 2] = n16; row[cx * 2 + 1] = n16; } } }
    CVPixelBufferUnlockBaseAddress(base, kCVPixelBufferLock_ReadOnly);
    CVPixelBufferUnlockBaseAddress(pb, 0);
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    return pb;
}
// 6503: Farbdiagnose-Muster (4x6 Zellen 24 Patches) durch die echte Pipeline: Grau 2..1000 nits, RGB/CMY, Neutral-/Warmweiss
static CVPixelBufferRef PXMakeColorPattern6503(int w, int h) {
    static const double nits[24][3] = {
        {2,2,2},{5,5,5},{10,10,10},{18,18,18},{50,50,50},{100,100,100},
        {203,203,203},{400,400,400},{600,600,600},{1000,1000,1000},{150,150,150},{300,0,0},
        {0,300,0},{0,0,300},{0,300,300},{300,0,300},{300,300,0},{300,300,300},
        {300,240,180},{300,210,150},{75,75,75},{120,120,120},{250,250,250},{800,800,800}
    };
    static CVPixelBufferRef cache = NULL; static int cw = 0, ch = 0;
    if (cache && cw == w && ch == h) return (CVPixelBufferRef)CFRetain(cache);
    int py[24], pcb[24], pcr[24]; char sbuf[4096]; int sp = 0;
    for (int i = 0; i < 24; i++) {
        double rN = PXPQInv6477(nits[i][0]), gN = PXPQInv6477(nits[i][1]), bN = PXPQInv6477(nits[i][2]);
        PXPQEncYCbCr6477(rN, gN, bN, &py[i], &pcb[i], &pcr[i]);
        sp += snprintf(sbuf + sp, sizeof(sbuf) - (size_t)sp, "%s%d,%d,%d", i ? ";" : "", py[i], pcb[i], pcr[i]);
    }
    @synchronized ([NSNull null]) { strncpy(g_srcColor6503, sbuf, sizeof(g_srcColor6503) - 1); g_srcColor6503[sizeof(g_srcColor6503) - 1] = 0; }
    if (cache) { CVPixelBufferRelease(cache); cache = NULL; }
    NSDictionary *attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
    CVPixelBufferRef pb = NULL;
    if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)w, (size_t)h, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, (__bridge CFDictionaryRef)attrs, &pb) != kCVReturnSuccess || !pb) return NULL;
    CVPixelBufferLockBaseAddress(pb, 0);
    uint16_t *yp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0); size_t ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0) / 2; int yh = (int)CVPixelBufferGetHeightOfPlane(pb, 0);
    uint16_t *cp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 1); size_t cs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1) / 2; int chh = (int)CVPixelBufferGetHeightOfPlane(pb, 1), cww = (int)CVPixelBufferGetWidthOfPlane(pb, 1);
    if (yp && cp) {
        for (int i = 0; i < 24; i++) {
            int r = i / 6, c = i % 6;
            int x0 = (c * w) / 6, x1 = ((c + 1) * w) / 6, y0 = (r * h) / 4, y1 = ((r + 1) * h) / 4;
            uint16_t yv = (uint16_t)(py[i] << 6);
            for (int y = y0; y < y1 && y < yh; y++) { uint16_t *row = yp + (size_t)y * ys; for (int x = x0; x < x1 && x < w; x++) row[x] = yv; }
            int cx0 = (c * cww) / 6, cx1 = ((c + 1) * cww) / 6, cy0 = (r * chh) / 4, cy1 = ((r + 1) * chh) / 4;
            uint16_t cbv = (uint16_t)(pcb[i] << 6), crv = (uint16_t)(pcr[i] << 6);
            for (int y = cy0; y < cy1 && y < chh; y++) { uint16_t *row = cp + (size_t)y * cs; for (int x = cx0; x < cx1 && x < cww; x++) { row[x * 2] = cbv; row[x * 2 + 1] = crv; } }
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    cache = pb; cw = w; ch = h;
    return (CVPixelBufferRef)CFRetain(pb);
}
static NSString *PXSampleColorPatches6503(CVPixelBufferRef buf) {
    if (!buf) return @"";
    if (CVPixelBufferLockBaseAddress(buf, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return @"";
    char obuf[4096]; int op = 0; int ok = 0;
    if (CVPixelBufferGetPlaneCount(buf) >= 2) {
        const uint8_t *ybase = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(buf, 0);
        size_t ys = CVPixelBufferGetBytesPerRowOfPlane(buf, 0);
        int yw = (int)CVPixelBufferGetWidthOfPlane(buf, 0), yh = (int)CVPixelBufferGetHeightOfPlane(buf, 0);
        const uint8_t *cbase = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(buf, 1);
        size_t cs = CVPixelBufferGetBytesPerRowOfPlane(buf, 1);
        int cw = (int)CVPixelBufferGetWidthOfPlane(buf, 1), ch = (int)CVPixelBufferGetHeightOfPlane(buf, 1);
        OSType fmt = CVPixelBufferGetPixelFormatType(buf);
        BOOL is10 = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);
        if (ybase && cbase && yw > 0 && yh > 0 && cw > 0 && ch > 0) {
            ok = 1;
            for (int i = 0; i < 24; i++) {
                int r = i / 6, c = i % 6; double nx = ((double)c + 0.5) / 6.0, ny = ((double)r + 0.5) / 4.0;
                int yx = (int)(nx * (double)yw); if (yx >= yw) yx = yw - 1; int yy = (int)(ny * (double)yh); if (yy >= yh) yy = yh - 1;
                int yv; if (is10) { const uint16_t *row = (const uint16_t *)(ybase + (size_t)yy * ys); yv = (int)(row[yx] >> 6); } else { yv = (int)ybase[(size_t)yy * ys + yx]; }
                int cx = (int)(nx * (double)cw); if (cx >= cw) cx = cw - 1; int cy = (int)(ny * (double)ch); if (cy >= ch) cy = ch - 1;
                int cbv, crv; if (is10) { const uint16_t *row = (const uint16_t *)(cbase + (size_t)cy * cs); cbv = (int)(row[cx * 2] >> 6); crv = (int)(row[cx * 2 + 1] >> 6); } else { cbv = cbase[(size_t)cy * cs + cx * 2]; crv = cbase[(size_t)cy * cs + cx * 2 + 1]; }
                if (op > (int)sizeof(obuf) - 32) break; // 6512
                op += snprintf(obuf + op, sizeof(obuf) - (size_t)op, "%s%d,%d,%d", i ? ";" : "", yv, cbv, crv);
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(buf, kCVPixelBufferLock_ReadOnly);
    if (!ok) return @"";
    @synchronized ([NSNull null]) { strncpy(g_pipeColor6503, obuf, sizeof(g_pipeColor6503) - 1); g_pipeColor6503[sizeof(g_pipeColor6503) - 1] = 0; }
    return [NSString stringWithUTF8String:g_pipeColor6503] ?: @"";
}
// 6506: Ghost-Testmuster: 96x72 Quadrat (Zentrum 32x32 weiss 300 nits, Rand aperiodische Bloecke 60..300 nits) auf 2-nits-Hintergrund; Modus 13 = X (bx=300+off, by=450), 14 = Y (bx=900, by=300+off)
static CVPixelBufferRef PXMakeGhostPattern6506(int mode, int w, int h, int offPx) {
    int yBg = (int)lround(64.0 + PXPQInv6477(2.0) * 876.0);
    int yWhite = (int)lround(64.0 + PXPQInv6477(300.0) * 876.0);
    uint16_t lut[16]; for (int i = 0; i < 16; i++) { double nits = 60.0 + 240.0 * (double)i / 15.0; lut[i] = (uint16_t)lround(64.0 + PXPQInv6477(nits) * 876.0); }
    NSDictionary *attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
    CVPixelBufferRef pb = NULL;
    if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)w, (size_t)h, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, (__bridge CFDictionaryRef)attrs, &pb) != kCVReturnSuccess || !pb) return NULL;
    CVPixelBufferLockBaseAddress(pb, 0);
    uint16_t *yp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0); size_t ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0) / 2; int yh = (int)CVPixelBufferGetHeightOfPlane(pb, 0);
    uint16_t *cp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 1); size_t cs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1) / 2; int chh = (int)CVPixelBufferGetHeightOfPlane(pb, 1), cww = (int)CVPixelBufferGetWidthOfPlane(pb, 1);
    int bw = 96, bh = 72;
    int bx = (mode == 13) ? (300 + offPx) : 900;
    int by = (mode == 13) ? 450 : (300 + offPx);
    if (yp) {
        uint16_t bg16 = (uint16_t)(yBg << 6);
        for (int y = 0; y < yh; y++) { uint16_t *row = yp + (size_t)y * ys; for (int x = 0; x < w; x++) row[x] = bg16; }
        for (int ly = 0; ly < bh; ly++) { int y = by + ly; if (y < 0 || y >= yh) continue; uint16_t *row = yp + (size_t)y * ys; for (int lx = 0; lx < bw; lx++) { int x = bx + lx; if (x < 0 || x >= w) continue; uint16_t v; if (lx >= 32 && lx < 64 && ly >= 20 && ly < 52) v = (uint16_t)(yWhite << 6); else { uint32_t hsh = ((uint32_t)(lx >> 4) * 73856093u) ^ ((uint32_t)(ly >> 4) * 19349663u) ^ 0x9e3779b9u; hsh ^= hsh >> 13; hsh *= 0x5bd1e995u; hsh ^= hsh >> 15; v = (uint16_t)(lut[(hsh >> 5) & 15] << 6); } row[x] = v; } }
    }
    if (cp) { uint16_t n16 = (uint16_t)(512 << 6); for (int cy = 0; cy < chh; cy++) { uint16_t *row = cp + (size_t)cy * cs; for (int cx = 0; cx < cww; cx++) { row[cx * 2] = n16; row[cx * 2 + 1] = n16; } } }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    return pb;
}
static int PXSampleYNo6506(const uint8_t *base, size_t stride, int pw, int ph, BOOL is10, int xNom, int yNom, int wNom, int hNom) {
    int px = (int)((double)xNom * (double)pw / (double)wNom); if (px < 0) px = 0; if (px >= pw) px = pw - 1;
    int py = (int)((double)yNom * (double)ph / (double)hNom); if (py < 0) py = 0; if (py >= ph) py = ph - 1;
    if (is10) { const uint16_t *row = (const uint16_t *)(base + (size_t)py * stride); return (int)(row[px] >> 6); }
    return (int)base[(size_t)py * stride + px];
}
static void PXGhostSample6506(CVPixelBufferRef buf, int mode, int offPx, int stepPx) {
    if (!buf || stepPx <= 0) return;
    if (CVPixelBufferLockBaseAddress(buf, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;
    if (CVPixelBufferGetPlaneCount(buf) >= 2) {
        const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(buf, 0);
        size_t stride = CVPixelBufferGetBytesPerRowOfPlane(buf, 0);
        int pw = (int)CVPixelBufferGetWidthOfPlane(buf, 0), ph = (int)CVPixelBufferGetHeightOfPlane(buf, 0);
        OSType fmt = CVPixelBufferGetPixelFormatType(buf);
        BOOL is10 = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);
        if (base && pw > 0 && ph > 0) {
            int bx = (mode == 13) ? (300 + offPx) : 900;
            int by = (mode == 13) ? 450 : (300 + offPx);
            int cx = bx + 48, cy = by + 36;
            int codeCur = PXSampleYNo6506(base, stride, pw, ph, is10, cx, cy, 1920, 1080);
            int codeBg = PXSampleYNo6506(base, stride, pw, ph, is10, 1760, 980, 1920, 1080);
            float nitsCur = PXCode10ToNits6492(codeCur), nitsBg = PXCode10ToNits6492(codeBg);
            if (nitsCur - nitsBg >= 10.0f) {
                int slot = g_ghIdx6506;
                for (int n = 1; n <= 4; n++) {
                    float g = -1.0f;
                    int px = (mode == 13) ? (cx - n * stepPx) : cx;
                    int py = (mode == 13) ? cy : (cy - n * stepPx);
                    if (offPx - n * stepPx >= 0) { int codeN = PXSampleYNo6506(base, stride, pw, ph, is10, px, py, 1920, 1080); float nitsN = PXCode10ToNits6492(codeN); g = (nitsN - nitsBg) / (nitsCur - nitsBg); if (g < 0.0f) g = 0.0f; }
                    g_gh6506[n - 1][slot] = g;
                }
                g_gh6506[4][slot] = nitsCur; g_gh6506[5][slot] = nitsBg;
                g_ghIdx6506 = (g_ghIdx6506 + 1) % 320; if (g_ghCount6506 < 320) g_ghCount6506++;
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(buf, kCVPixelBufferLock_ReadOnly);
}
static NSString *PXGhostStats6506(void) {
    int n = g_ghCount6506; if (n <= 0) return @"";
    double med[4], p95[4], mx[4];
    for (int k = 0; k < 4; k++) {
        double tmp[320]; int m = 0;
        for (int i = 0; i < n && i < 320; i++) { double v = (double)g_gh6506[k][i]; if (v >= -0.5f) tmp[m++] = v * 100.0; }
        if (m > 0) { qsort(tmp, (size_t)m, sizeof(double), PXCmpD6478); med[k] = tmp[m / 2]; p95[k] = tmp[(int)(0.95 * (m - 1))]; mx[k] = tmp[m - 1]; } else { med[k] = p95[k] = mx[k] = -1.0; }
    }
    double curMed = 0.0, bgMed = 0.0;
    { double tmp[320]; int m = 0; for (int i = 0; i < n && i < 320; i++) { double v = (double)g_gh6506[4][i]; if (v > 0.0) tmp[m++] = v; } if (m > 0) { qsort(tmp, (size_t)m, sizeof(double), PXCmpD6478); curMed = tmp[m / 2]; } }
    { double tmp[320]; int m = 0; for (int i = 0; i < n && i < 320; i++) { double v = (double)g_gh6506[5][i]; if (v > 0.0) tmp[m++] = v; } if (m > 0) { qsort(tmp, (size_t)m, sizeof(double), PXCmpD6478); bgMed = tmp[m / 2]; } }
    return [NSString stringWithFormat:@"G1=%.2f/%.2f/%.2f%%;G2=%.2f/%.2f/%.2f%%;G3=%.2f/%.2f/%.2f%%;G4=%.2f/%.2f/%.2f%%;curMed=%.1f;bgMed=%.1f;n=%d", med[0], p95[0], mx[0], med[1], p95[1], mx[1], med[2], p95[2], mx[2], med[3], p95[3], mx[3], curMed, bgMed, n];
}
// 6507: On/Off-Patch-Muster: statisches 96x72 Quadrat (weisses 32x32 Zentrum 300 nits + aperiodischer Rand) auf 2-nits-BG; Phase 0..44 AN, 45..89 AUS (Zyklus 90 Frames = 3 s)
static CVPixelBufferRef PXMakeOnOffPattern6507(int w, int h, int phase) {
    int yBg = (int)lround(64.0 + PXPQInv6477(2.0) * 876.0);
    int yWhite = (int)lround(64.0 + PXPQInv6477(300.0) * 876.0);
    uint16_t lut[16]; for (int i = 0; i < 16; i++) { double nits = 60.0 + 240.0 * (double)i / 15.0; lut[i] = (uint16_t)lround(64.0 + PXPQInv6477(nits) * 876.0); }
    BOOL on = (phase >= 0 && phase < 45);
    NSDictionary *attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
    CVPixelBufferRef pb = NULL;
    if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)w, (size_t)h, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, (__bridge CFDictionaryRef)attrs, &pb) != kCVReturnSuccess || !pb) return NULL;
    CVPixelBufferLockBaseAddress(pb, 0);
    uint16_t *yp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0); size_t ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0) / 2; int yh = (int)CVPixelBufferGetHeightOfPlane(pb, 0);
    uint16_t *cp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 1); size_t cs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1) / 2; int chh = (int)CVPixelBufferGetHeightOfPlane(pb, 1), cww = (int)CVPixelBufferGetWidthOfPlane(pb, 1);
    int bw = 96, bh = 72, bx = 900, by = 450;
    if (yp) {
        uint16_t bg16 = (uint16_t)(yBg << 6);
        for (int y = 0; y < yh; y++) { uint16_t *row = yp + (size_t)y * ys; for (int x = 0; x < w; x++) row[x] = bg16; }
        if (on) {
            for (int ly = 0; ly < bh; ly++) { int y = by + ly; if (y < 0 || y >= yh) continue; uint16_t *row = yp + (size_t)y * ys; for (int lx = 0; lx < bw; lx++) { int x = bx + lx; if (x < 0 || x >= w) continue; uint16_t v; if (lx >= 32 && lx < 64 && ly >= 20 && ly < 52) v = (uint16_t)(yWhite << 6); else { uint32_t hsh = ((uint32_t)(lx >> 4) * 73856093u) ^ ((uint32_t)(ly >> 4) * 19349663u) ^ 0x9e3779b9u; hsh ^= hsh >> 13; hsh *= 0x5bd1e995u; hsh ^= hsh >> 15; v = (uint16_t)(lut[(hsh >> 5) & 15] << 6); } row[x] = v; } }
        }
    }
    if (cp) { uint16_t n16 = (uint16_t)(512 << 6); for (int cy = 0; cy < chh; cy++) { uint16_t *row = cp + (size_t)cy * cs; for (int cx = 0; cx < cww; cx++) { row[cx * 2] = n16; row[cx * 2 + 1] = n16; } } }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    (void)lut;
    return pb;
}
static void PXGhostOffSample6507(CVPixelBufferRef buf, int phase) {
    if (!buf) return;
    if (CVPixelBufferLockBaseAddress(buf, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;
    if (CVPixelBufferGetPlaneCount(buf) >= 2) {
        const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(buf, 0);
        size_t stride = CVPixelBufferGetBytesPerRowOfPlane(buf, 0);
        int pw = (int)CVPixelBufferGetWidthOfPlane(buf, 0), ph = (int)CVPixelBufferGetHeightOfPlane(buf, 0);
        OSType fmt = CVPixelBufferGetPixelFormatType(buf);
        BOOL is10 = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);
        if (base && pw > 0 && ph > 0) {
            int codeC = PXSampleYNo6506(base, stride, pw, ph, is10, 948, 486, 1920, 1080);
            int codeB = PXSampleYNo6506(base, stride, pw, ph, is10, 1760, 980, 1920, 1080);
            float nitsC = PXCode10ToNits6492(codeC), nitsB = PXCode10ToNits6492(codeB);
            if (phase >= 10 && phase < 45) { if (nitsC > 50.0f) g_ghOnRef6507 = nitsC; int b = 9; int ix = g_ghOffIdx6507[b]; g_ghOff6507[b][ix] = nitsC; g_ghOffIdx6507[b] = (ix + 1) % 160; if (g_ghOffCnt6507[b] < 160) g_ghOffCnt6507[b]++; }
            else if (phase >= 45) {
                int off = phase - 45;
                if (off >= 0 && off <= 8) {
                    float den = g_ghOnRef6507 - nitsB; if (den < 10.0f) den = 10.0f;
                    float g = (nitsC - nitsB) / den; if (g < 0.0f) g = 0.0f;
                    int b = off; int ix = g_ghOffIdx6507[b]; g_ghOff6507[b][ix] = g; g_ghOffIdx6507[b] = (ix + 1) % 160; if (g_ghOffCnt6507[b] < 160) g_ghOffCnt6507[b]++;
                }
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(buf, kCVPixelBufferLock_ReadOnly);
}
static NSString *PXGhostOffStats6507(void) {
    int any = 0; for (int b = 0; b <= 9; b++) if (g_ghOffCnt6507[b] > 0) any = 1;
    if (!any) return @"";
    NSMutableString *o = [NSMutableString string];
    for (int b = 0; b <= 8; b++) {
        int n = g_ghOffCnt6507[b]; if (n > 160) n = 160;
        if (n <= 0) { [o appendFormat:@"%@o%d=-/-", b ? @";" : @"", b]; continue; }
        double tmp[160]; int m = 0;
        for (int i = 0; i < n; i++) tmp[m++] = (double)g_ghOff6507[b][i] * 100.0;
        qsort(tmp, (size_t)m, sizeof(double), PXCmpD6478);
        [o appendFormat:@"%@o%d=%.2f/%.2f%%(n%d)", b ? @";" : @"", b, tmp[m / 2], tmp[m - 1], m];
    }
    double onMed = 0.0; int n9 = g_ghOffCnt6507[9]; if (n9 > 160) n9 = 160;
    if (n9 > 0) { double tmp9[160]; for (int i = 0; i < n9; i++) tmp9[i] = (double)g_ghOff6507[9][i]; qsort(tmp9, (size_t)n9, sizeof(double), PXCmpD6478); onMed = tmp9[n9 / 2]; }
    [o appendFormat:@";onRef=%.1f", onMed];
    return o;
}
// 6508: HUD-ueber-Scroll-Test: dimmendes aperiodisches Scroll-BG (2..8 nits) + statisches weisses HUD (32x32 Patch bei 900,420 + 24 duenne 3px-Balken x=400+8i, y=440..479), HUD an Phase 0..44, aus 45..89; Modus 16 = BG scrollt X, 17 = Y
static CVPixelBufferRef g_hudBase6508 = NULL; static int g_hudBaseW6508 = 0, g_hudBaseH6508 = 0;
static CVPixelBufferRef PXBuildHudBase6508(int w, int h) {
    if (g_hudBase6508 && g_hudBaseW6508 == w && g_hudBaseH6508 == h) return (CVPixelBufferRef)CFRetain(g_hudBase6508);
    if (g_hudBase6508) { CVPixelBufferRelease(g_hudBase6508); g_hudBase6508 = NULL; }
    NSDictionary *attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
    CVPixelBufferRef bpb = NULL;
    if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)w, (size_t)h, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, (__bridge CFDictionaryRef)attrs, &bpb) != kCVReturnSuccess || !bpb) return NULL;
    CVPixelBufferLockBaseAddress(bpb, 0);
    uint16_t *yp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(bpb, 0); size_t ys = CVPixelBufferGetBytesPerRowOfPlane(bpb, 0) / 2; int yh = (int)CVPixelBufferGetHeightOfPlane(bpb, 0);
    uint16_t *cp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(bpb, 1); size_t cs = CVPixelBufferGetBytesPerRowOfPlane(bpb, 1) / 2; int chh = (int)CVPixelBufferGetHeightOfPlane(bpb, 1), cww = (int)CVPixelBufferGetWidthOfPlane(bpb, 1);
    if (yp) {
        uint16_t lut[16]; for (int i = 0; i < 16; i++) { double nits = 2.0 + 6.0 * (double)i / 15.0; lut[i] = (uint16_t)lround(64.0 + PXPQInv6477(nits) * 876.0); }
        for (int y = 0; y < yh; y++) { uint16_t *row = yp + (size_t)y * ys; int gy = y >> 3; for (int x = 0; x < w; x++) { uint32_t hsh = ((uint32_t)(x >> 3) * 73856093u) ^ ((uint32_t)gy * 19349663u); hsh ^= hsh >> 13; hsh *= 0x5bd1e995u; hsh ^= hsh >> 15; row[x] = (uint16_t)(lut[(hsh >> 5) & 15] << 6); } }
    }
    if (cp) { uint16_t n16 = (uint16_t)(512 << 6); for (int cy = 0; cy < chh; cy++) { uint16_t *row = cp + (size_t)cy * cs; for (int cx = 0; cx < cww; cx++) { row[cx * 2] = n16; row[cx * 2 + 1] = n16; } } }
    CVPixelBufferUnlockBaseAddress(bpb, 0);
    g_hudBase6508 = bpb; g_hudBaseW6508 = w; g_hudBaseH6508 = h;
    return (CVPixelBufferRef)CFRetain(g_hudBase6508);
}
static CVPixelBufferRef PXMakeHudPattern6508(int mode, int w, int h, int offPx, int phase) {
    CVPixelBufferRef base = PXBuildHudBase6508(w, h);
    if (!base) return NULL;
    NSDictionary *attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
    CVPixelBufferRef pb = NULL;
    if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)w, (size_t)h, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, (__bridge CFDictionaryRef)attrs, &pb) != kCVReturnSuccess || !pb) { CFRelease(base); return NULL; }
    CVPixelBufferLockBaseAddress(base, kCVPixelBufferLock_ReadOnly);
    CVPixelBufferLockBaseAddress(pb, 0);
    const uint16_t *byp = (const uint16_t *)CVPixelBufferGetBaseAddressOfPlane(base, 0); size_t bys = CVPixelBufferGetBytesPerRowOfPlane(base, 0) / 2; int byh = (int)CVPixelBufferGetHeightOfPlane(base, 0);
    uint16_t *yp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0); size_t ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0) / 2; int yh = (int)CVPixelBufferGetHeightOfPlane(pb, 0);
    int offX = (mode == 16) ? ((offPx % w + w) % w) : 0; int offY = (mode == 17) ? ((offPx % h + h) % h) : 0;
    if (yp && byp) {
        for (int y = 0; y < yh; y++) { int sy = (offY == 0) ? y : ((y - offY + byh * 8) % byh); const uint16_t *srow = byp + (size_t)sy * bys; uint16_t *drow = yp + (size_t)y * ys; if (offX == 0) { memcpy(drow, srow, (size_t)w * sizeof(uint16_t)); } else { memcpy(drow, srow + (w - offX), (size_t)offX * sizeof(uint16_t)); memcpy(drow + offX, srow, (size_t)(w - offX) * sizeof(uint16_t)); } }
        if (phase >= 0 && phase < 45) {
            uint16_t wv = (uint16_t)((int)lround(64.0 + PXPQInv6477(300.0) * 876.0) << 6);
            for (int y = 420; y < 452 && y < yh; y++) { uint16_t *row = yp + (size_t)y * ys; for (int x = 900; x < 932 && x < w; x++) row[x] = wv; }
            for (int i = 0; i < 24; i++) { int x0 = 400 + 8 * i; for (int y = 440; y < 480 && y < yh; y++) { uint16_t *row = yp + (size_t)y * ys; for (int x = x0; x < x0 + 3 && x < w; x++) row[x] = wv; } }
        }
    }
    uint16_t *cp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 1); size_t cs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1) / 2; int chh = (int)CVPixelBufferGetHeightOfPlane(pb, 1), cww = (int)CVPixelBufferGetWidthOfPlane(pb, 1);
    if (cp) { uint16_t n16 = (uint16_t)(512 << 6); for (int cy = 0; cy < chh; cy++) { uint16_t *row = cp + (size_t)cy * cs; for (int cx = 0; cx < cww; cx++) { row[cx * 2] = n16; row[cx * 2 + 1] = n16; } } }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    CVPixelBufferUnlockBaseAddress(base, kCVPixelBufferLock_ReadOnly);
    CFRelease(base);
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    return pb;
}
static void PXGhostHudSample6508(CVPixelBufferRef buf, int phase) {
    if (!buf) return;
    if (CVPixelBufferLockBaseAddress(buf, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;
    if (CVPixelBufferGetPlaneCount(buf) >= 2) {
        const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(buf, 0);
        size_t stride = CVPixelBufferGetBytesPerRowOfPlane(buf, 0);
        int pw = (int)CVPixelBufferGetWidthOfPlane(buf, 0), ph = (int)CVPixelBufferGetHeightOfPlane(buf, 0);
        OSType fmt = CVPixelBufferGetPixelFormatType(buf);
        BOOL is10 = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);
        if (base && pw > 0 && ph > 0) {
            int codeP = PXSampleYNo6506(base, stride, pw, ph, is10, 916, 436, 1920, 1080);
            int codeBar = PXSampleYNo6506(base, stride, pw, ph, is10, 417, 460, 1920, 1080);
            int codeBg = PXSampleYNo6506(base, stride, pw, ph, is10, 1500, 800, 1920, 1080);
            float nitsP = PXCode10ToNits6492(codeP), nitsBar = PXCode10ToNits6492(codeBar), nitsBg = PXCode10ToNits6492(codeBg);
            if (phase >= 10 && phase < 45) { if (nitsP > 100.0f) g_hudOnRef6508 = nitsP; if (nitsBar > 100.0f) g_hudBarOn6508 = nitsBar; }
            else if (phase >= 45) {
                int off = phase - 45;
                if (off >= 0 && off <= 3) {
                    float dp = g_hudOnRef6508 - nitsBg; if (dp < 20.0f) dp = 20.0f;
                    float db = g_hudBarOn6508 - nitsBg; if (db < 20.0f) db = 20.0f;
                    float gp = (nitsP - nitsBg) / dp; if (gp < 0.0f) gp = 0.0f;
                    float gb = (nitsBar - nitsBg) / db; if (gb < 0.0f) gb = 0.0f;
                    int b1 = off, b2 = 4 + off;
                    g_hud6508[b1][g_hudIdx6508[b1]] = gp; g_hudIdx6508[b1] = (g_hudIdx6508[b1] + 1) % 160; if (g_hudCnt6508[b1] < 160) g_hudCnt6508[b1]++;
                    g_hud6508[b2][g_hudIdx6508[b2]] = gb; g_hudIdx6508[b2] = (g_hudIdx6508[b2] + 1) % 160; if (g_hudCnt6508[b2] < 160) g_hudCnt6508[b2]++;
                }
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(buf, kCVPixelBufferLock_ReadOnly);
}
static NSString *PXGhostHudStats6508(void) {
    int any = 0; for (int b = 0; b < 8; b++) if (g_hudCnt6508[b] > 0) any = 1;
    if (!any) return @"";
    NSMutableString *o = [NSMutableString stringWithString:@"patch="];
    for (int b = 0; b < 4; b++) {
        int n = g_hudCnt6508[b]; if (n > 160) n = 160;
        if (n <= 0) { [o appendFormat:@"%@o%d=-/-", b ? @"/" : @"", b]; continue; }
        double tmp[160]; for (int i = 0; i < n; i++) tmp[i] = (double)g_hud6508[b][i] * 100.0; qsort(tmp, (size_t)n, sizeof(double), PXCmpD6478);
        [o appendFormat:@"%@o%d=%.2f/%.2f%%(n%d)", b ? @"/" : @"", b, tmp[n / 2], tmp[n - 1], n];
    }
    [o appendString:@";bar="];
    for (int b = 4; b < 8; b++) {
        int n = g_hudCnt6508[b]; if (n > 160) n = 160;
        if (n <= 0) { [o appendFormat:@"%@o%d=-/-", (b > 4) ? @"/" : @"", b - 4]; continue; }
        double tmp[160]; for (int i = 0; i < n; i++) tmp[i] = (double)g_hud6508[b][i] * 100.0; qsort(tmp, (size_t)n, sizeof(double), PXCmpD6478);
        [o appendFormat:@"%@o%d=%.2f/%.2f%%(n%d)", (b > 4) ? @"/" : @"", b - 4, tmp[n / 2], tmp[n - 1], n];
    }
    [o appendFormat:@";onRef=%.1f;barOn=%.1f", g_hudOnRef6508, g_hudBarOn6508];
    return o;
}
// 6511: ColorChecker Classic 24 + 12 Referenzen (D65-Weiss 203 nits, Neutral 18%, Schwarz, Himmel, Vegetation, Gold, Haut, Sonne, Kuehltag) -> 6x6 Felder
static double PXSrgb8ToLin6511(int c) { double v = (double)c / 255.0; return (v <= 0.04045) ? (v / 12.92) : pow((v + 0.055) / 1.055, 2.4); }
static CVPixelBufferRef g_cc6511 = NULL; static int g_ccW6511 = 0, g_ccH6511 = 0;
static CVPixelBufferRef PXMakeColorCheckerPattern6511(int w, int h) {
    if (g_cc6511 && g_ccW6511 == w && g_ccH6511 == h) return (CVPixelBufferRef)CFRetain(g_cc6511);
    static const int cc24[24][3] = {
        {115,82,68},{194,150,130},{98,122,157},{87,108,67},{133,128,177},{103,189,170},
        {214,126,44},{80,91,166},{193,90,99},{94,60,108},{157,188,64},{224,163,46},
        {56,61,150},{70,148,73},{175,54,60},{231,199,31},{187,86,149},{8,133,161},
        {243,243,242},{200,200,200},{160,160,160},{122,122,121},{85,85,85},{52,52,52}
    };
    static const int refSrgb[9][3] = { {135,206,235},{70,130,200},{85,125,60},{170,190,60},{240,200,60},{230,190,170},{170,120,95},{255,220,170},{200,220,240} };
    double nits[36][3];
    for (int i = 0; i < 24; i++) for (int c = 0; c < 3; c++) nits[i][c] = PXSrgb8ToLin6511(cc24[i][c]) * 203.0;
    nits[24][0] = nits[24][1] = nits[24][2] = 203.0; // D65 Weiss 203 nits
    nits[25][0] = nits[25][1] = nits[25][2] = 36.54; // 18 % Grau
    nits[26][0] = nits[26][1] = nits[26][2] = 0.0; // Schwarz
    for (int i = 0; i < 9; i++) for (int c = 0; c < 3; c++) nits[27 + i][c] = PXSrgb8ToLin6511(refSrgb[i][c]) * 203.0;
    int py[36], pcb[36], pcr[36]; char sbuf[4096]; int sp = 0;
    for (int i = 0; i < 36; i++) {
        double rN = PXPQInv6477(nits[i][0]), gN = PXPQInv6477(nits[i][1]), bN = PXPQInv6477(nits[i][2]);
        PXPQEncYCbCr6477(rN, gN, bN, &py[i], &pcb[i], &pcr[i]);
        sp += snprintf(sbuf + sp, sizeof(sbuf) - (size_t)sp, "%s%d,%d,%d", i ? ";" : "", py[i], pcb[i], pcr[i]);
    }
    @synchronized ([NSNull null]) {
        strncpy(g_srcColor6503, sbuf, sizeof(g_srcColor6503) - 1); g_srcColor6503[sizeof(g_srcColor6503) - 1] = 0;
        snprintf(g_colorNames6503, sizeof(g_colorNames6503), "DC,LS,BS,FL,BF,BG,OR,PB,MR,PU,YG,OY,BL,GR,RD,YE,MA,CY,W95,N8,N65,N5,N35,N2,D65W,NG18,BLK,Sky,DeepSky,Fol,BGY,Gold,SkinL,SkinT,Sun,CoolDay");
    }
    if (g_cc6511) { CVPixelBufferRelease(g_cc6511); g_cc6511 = NULL; }
    NSDictionary *attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
    CVPixelBufferRef pb = NULL;
    if (w < 480 || h < 270) { g_colorDiagErr6503++; return NULL; } // 6512
    if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)w, (size_t)h, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, (__bridge CFDictionaryRef)attrs, &pb) != kCVReturnSuccess || !pb) { g_colorDiagErr6503++; return NULL; } // 6512
    CVPixelBufferLockBaseAddress(pb, 0);
    uint16_t *yp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 0); size_t ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0) / 2; int yh = (int)CVPixelBufferGetHeightOfPlane(pb, 0);
    uint16_t *cp = (uint16_t *)CVPixelBufferGetBaseAddressOfPlane(pb, 1); size_t cs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1) / 2; int chh = (int)CVPixelBufferGetHeightOfPlane(pb, 1), cww = (int)CVPixelBufferGetWidthOfPlane(pb, 1);
    if (!yp || !cp) { g_colorDiagErr6503++; CVPixelBufferUnlockBaseAddress(pb, 0); CVPixelBufferRelease(pb); return NULL; } // 6512
    if (yp && cp) {
        for (int i = 0; i < 36; i++) {
            int r = i / 6, c = i % 6;
            int x0 = (c * w) / 6, x1 = ((c + 1) * w) / 6, y0 = (r * h) / 6, y1 = ((r + 1) * h) / 6;
            uint16_t yv = (uint16_t)(py[i] << 6);
            for (int y = y0; y < y1 && y < yh; y++) { uint16_t *row = yp + (size_t)y * ys; for (int x = x0; x < x1 && x < w; x++) row[x] = yv; }
            int cx0 = (c * cww) / 6, cx1 = ((c + 1) * cww) / 6, cy0 = (r * chh) / 6, cy1 = ((r + 1) * chh) / 6;
            uint16_t cbv = (uint16_t)(pcb[i] << 6), crv = (uint16_t)(pcr[i] << 6);
            for (int y = cy0; y < cy1 && y < chh; y++) { uint16_t *row = cp + (size_t)y * cs; for (int x = cx0; x < cx1 && x < cww; x++) { row[x * 2] = cbv; row[x * 2 + 1] = crv; } }
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    g_cc6511 = pb; g_ccW6511 = w; g_ccH6511 = h;
    return (CVPixelBufferRef)CFRetain(pb);
}
static void PXSampleColor36_6511(CVPixelBufferRef buf) {
    if (!buf) return;
    if (CVPixelBufferLockBaseAddress(buf, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;
    char obuf[4096]; int op = 0; int ok = 0;
    if (CVPixelBufferGetPlaneCount(buf) >= 2) {
        const uint8_t *ybase = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(buf, 0);
        size_t ys = CVPixelBufferGetBytesPerRowOfPlane(buf, 0);
        int yw = (int)CVPixelBufferGetWidthOfPlane(buf, 0), yh = (int)CVPixelBufferGetHeightOfPlane(buf, 0);
        const uint8_t *cbase = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(buf, 1);
        size_t cs = CVPixelBufferGetBytesPerRowOfPlane(buf, 1);
        int cw = (int)CVPixelBufferGetWidthOfPlane(buf, 1), ch = (int)CVPixelBufferGetHeightOfPlane(buf, 1);
        OSType fmt = CVPixelBufferGetPixelFormatType(buf);
        BOOL is10 = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);
        if (ybase && cbase && yw > 0 && yh > 0 && cw > 0 && ch > 0) {
            ok = 1;
            for (int i = 0; i < 36; i++) {
                int r = i / 6, c = i % 6; double nx = ((double)c + 0.5) / 6.0, ny = ((double)r + 0.5) / 6.0;
                int yx = (int)(nx * (double)yw); if (yx >= yw) yx = yw - 1; int yy = (int)(ny * (double)yh); if (yy >= yh) yy = yh - 1;
                int yv; if (is10) { const uint16_t *row = (const uint16_t *)(ybase + (size_t)yy * ys); yv = (int)(row[yx] >> 6); } else { yv = (int)ybase[(size_t)yy * ys + yx]; }
                int cx = (int)(nx * (double)cw); if (cx >= cw) cx = cw - 1; int cy = (int)(ny * (double)ch); if (cy >= ch) cy = ch - 1;
                int cbv, crv; if (is10) { const uint16_t *row = (const uint16_t *)(cbase + (size_t)cy * cs); cbv = (int)(row[cx * 2] >> 6); crv = (int)(row[cx * 2 + 1] >> 6); } else { cbv = cbase[(size_t)cy * cs + cx * 2]; crv = cbase[(size_t)cy * cs + cx * 2 + 1]; }
                if (op > (int)sizeof(obuf) - 32) break; // 6512
                op += snprintf(obuf + op, sizeof(obuf) - (size_t)op, "%s%d,%d,%d", i ? ";" : "", yv, cbv, crv);
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(buf, kCVPixelBufferLock_ReadOnly);
    if (!ok) return;
    @synchronized ([NSNull null]) { strncpy(g_pipeColor6503, obuf, sizeof(g_pipeColor6503) - 1); g_pipeColor6503[sizeof(g_pipeColor6503) - 1] = 0; }
}
static int PXSampleLuma10_6480(CVPixelBufferRef buf, double nx, double ny) {
    if (!buf) return -1;
    if (CVPixelBufferLockBaseAddress(buf, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return -1;
    int w = (int)CVPixelBufferGetWidth(buf), h = (int)CVPixelBufferGetHeight(buf);
    int x = (int)(nx * (double)(w - 1) + 0.5), y = (int)(ny * (double)(h - 1) + 0.5);
    if (x < 0) x = 0; if (x >= w) x = w - 1; if (y < 0) y = 0; if (y >= h) y = h - 1;
    int val = -1;
    if (CVPixelBufferGetPlaneCount(buf) >= 2) {
        const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddressOfPlane(buf, 0);
        size_t stride = CVPixelBufferGetBytesPerRowOfPlane(buf, 0);
        int pw = (int)CVPixelBufferGetWidthOfPlane(buf, 0), ph = (int)CVPixelBufferGetHeightOfPlane(buf, 0);
        if (base && pw > 0 && ph > 0) { int px = x * pw / w, py = y * ph / h; const uint16_t *r16 = (const uint16_t *)(base + (size_t)py * stride); val = (int)(r16[px] >> 6); }
    }
    CVPixelBufferUnlockBaseAddress(buf, kCVPixelBufferLock_ReadOnly);
    return val;
}
static NSString *PXSamplePatternGrid6480(CVPixelBufferRef buf, int mode) {
    if (!buf) return @"";
    NSMutableArray *a = [NSMutableArray array];
    if (mode == 2) { for (int c = 0; c < 5; c++) { int v = PXSampleLuma10_6480(buf, (double)c / 4.0, 0.5); [a addObject:[NSString stringWithFormat:@"%d", v]]; } }
    else { for (int r = 0; r < 2; r++) for (int c = 0; c < 5; c++) { int v = PXSampleLuma10_6480(buf, ((double)c + 0.5) / 5.0, ((double)r + 0.5) / 2.0); [a addObject:[NSString stringWithFormat:@"%d", v]]; } }
    return [a componentsJoinedByString:@","];
}

static void outputCallback(void *decompressionOutputRefCon,
                           void *sourceFrameRefCon,
                           OSStatus status,
                           VTDecodeInfoFlags infoFlags,
                           CVImageBufferRef imageBuffer,
                           CMTime presentationTimeStamp,
                           CMTime presentationDuration) {
    (void)sourceFrameRefCon;
    (void)infoFlags;
    (void)presentationDuration;
    PyluxVideoDecoder *dec = (__bridge PyluxVideoDecoder *)decompressionOutputRefCon;
    if (status != noErr || !imageBuffer) {
#if DEBUG
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[outputCallback] VT decode status %d", (int)status);
#else
        /* kVTVideoDecoderBadDataErr (-12909): common when upstream drops/corrupts frames (FEC gaps). */
        if (status != -12909)
            os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[outputCallback] VT decode status %d", (int)status);
#endif
        return;
    }
    if (dec.framesDecoded < 3) { PXCaptureSrcMeta6473((CVPixelBufferRef)imageBuffer, dec.formatDesc); @synchronized ([NSNull null]) { if (!g_srcMetaInit6473) g_srcMetaInit6473 = [NSMutableString string]; [g_srcMetaInit6473 appendFormat:@"f%llu{%@} ", (unsigned long long)dec.framesDecoded, g_srcMeta6473]; } } else if ((dec.framesDecoded % 120) == 1) { PXCaptureSrcMeta6473((CVPixelBufferRef)imageBuffer, dec.formatDesc); } // 6474 f0-f2 pristine + periodisch
    g_pDec6473 += 1; // 6473 Transport-Frames/s
    dec.framesDecoded++;
    PXStreamDiagOutPts(presentationTimeStamp); // A64.7c
    PXWriteLiveSnapshot((CVPixelBufferRef)imageBuffer);
    if (!dec.loggedFirstFrame) {
        dec.loggedFirstFrame = YES;
        os_log(g_vdec_log, "[outputCallback] First decoded frame (status=%d)", (int)status);
    } else if (dec.framesDecoded % 300 == 0) {
        os_log(g_vdec_log, "[outputCallback] Decoded frame %llu", (unsigned long long)dec.framesDecoded);
    }
    if (dec.frameCallback) {
        dec.frameCallback(imageBuffer, presentationTimeStamp);
    }
    __strong AVSampleBufferDisplayLayer *layer = dec.displayLayer;
    if (!layer && dec.framesDecoded <= 3) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_DEFAULT, "[outputCallback] No displayLayer attached, frame %llu", (unsigned long long)dec.framesDecoded);
    }
    if (layer) {
        g_pAvLayer = layer; // 6409 Pacer-Ziel
        int testPat6477 = (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.hdrTestPattern"]; // 6477 PQ-Testmuster
        if (testPat6477 == 7) { // 6480 Test B: roher decodierter P010-Puffer direkt an die Layer (Original-PQ-Metadaten, kein Metal)
            CMTime ptsT6480 = presentationTimeStamp;
            if (!CMTIME_IS_VALID(ptsT6480) || !CMTIME_IS_NUMERIC(ptsT6480)) ptsT6480 = CMClockGetTime(CMClockGetHostTimeClock());
            PXEnqueueFrame(layer, imageBuffer, ptsT6480, dec.framesDecoded);
            return;
        }
        if (testPat6477 >= 8 && testPat6477 <= 18) { // 6496..6511 Testmuster durch die echte Pipeline (30 Uniques/s): ... 18 ColorChecker+Referenzen
            if ((dec.framesDecoded & 1ULL) == 0) return;
            static uint64_t tpMoveN6496 = 0;
            int tpStepPx6497 = (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.tpStep"];
            if (tpStepPx6497 <= 0) tpStepPx6497 = 8;
            if (tpStepPx6497 > 64) tpStepPx6497 = 64;
            uint64_t spanM6506 = (testPat6477 == 13) ? 1280ULL : ((testPat6477 == 14) ? 640ULL : 480ULL);
            uint64_t nNow6508 = tpMoveN6496++;
            int phaseM6508 = 0;
            int stepM6496;
            if (testPat6477 == 15) { stepM6496 = (int)(nNow6508 % 90ULL); phaseM6508 = stepM6496; }
            else if (testPat6477 == 16 || testPat6477 == 17) { stepM6496 = (int)((nNow6508 * (uint64_t)tpStepPx6497) % 480ULL); phaseM6508 = (int)(nNow6508 % 90ULL); }
            else { stepM6496 = (int)((nNow6508 * (uint64_t)tpStepPx6497) % spanM6506); }
            CVPixelBufferRef patM6496 = (testPat6477 == 12) ? PXMakeColorPattern6503(1920, 1080) : ((testPat6477 == 18) ? PXMakeColorCheckerPattern6511(1920, 1080) : ((testPat6477 == 13 || testPat6477 == 14) ? PXMakeGhostPattern6506(testPat6477, 1920, 1080, stepM6496) : ((testPat6477 == 15) ? PXMakeOnOffPattern6507(1920, 1080, stepM6496) : ((testPat6477 == 16 || testPat6477 == 17) ? PXMakeHudPattern6508(testPat6477, 1920, 1080, stepM6496, phaseM6508) : ((testPat6477 == 10 || testPat6477 == 11) ? PXMakeScrollPattern6497(testPat6477, 1920, 1080, stepM6496) : PXMakeMovingPattern6496(testPat6477, 1920, 1080, stepM6496))))));
            if (!patM6496 && testPat6477 == 18) { g_colorDiagErr6503++; } // 6512: Diagnose-Fehler -> Frame ueberspringen, Stream laeuft weiter
            if (patM6496) {
                CMTime ptsM6496 = presentationTimeStamp;
                if (!CMTIME_IS_VALID(ptsM6496) || !CMTIME_IS_NUMERIC(ptsM6496)) ptsM6496 = CMClockGetTime(CMClockGetHostTimeClock());
                uint64_t uidM6496 = ++g_nextUid6475; g_ownerUid6475 = uidM6496; g_ownerValid6475 = YES;
                g_pUniqOffer6474++;
                g_tpMoveStep6496 = stepM6496; g_tpMoveMode6496 = testPat6477;
                g_tpUidOff6506[uidM6496 & 63] = stepM6496; g_tpUidMode6506[uidM6496 & 63] = testPat6477; g_tpUidStep6506[uidM6496 & 63] = tpStepPx6497; g_tpUidPhase6507[uidM6496 & 63] = phaseM6508; g_tpUidValid6506[uidM6496 & 63] = 1; // 6506/6507/6508
                PXFSRMailboxOffer(patM6496, ptsM6496, dec.framesDecoded, layer, uidM6496);
                return;
            }
        }
        if (testPat6477 >= 4 && testPat6477 <= 6) { // 6480 Test A: synthetisches PQ-Muster 1920x1080 DURCH die echte Pipeline (Mailbox, 30 Uniques/s)
            if ((dec.framesDecoded & 1ULL) == 0) return;
            int pmode6480 = testPat6477 - 3;
            CVPixelBufferRef patIn6480 = PXMakeTestPatternDims6477(pmode6480, 1920, 1080);
            if (patIn6480) {
                CMTime ptsT6480 = presentationTimeStamp;
                if (!CMTIME_IS_VALID(ptsT6480) || !CMTIME_IS_NUMERIC(ptsT6480)) ptsT6480 = CMClockGetTime(CMClockGetHostTimeClock());
                uint64_t uid6480 = ++g_nextUid6475; g_ownerUid6475 = uid6480; g_ownerValid6475 = YES;
                g_pUniqOffer6474++;
                PXFSRMailboxOffer(patIn6480, ptsT6480, dec.framesDecoded, layer, uid6480); // uebernimmt Retain-Ref
                return;
            }
        }
        if (testPat6477 > 0) {
            CMTime ptsT6477 = presentationTimeStamp;
            if (!CMTIME_IS_VALID(ptsT6477) || !CMTIME_IS_NUMERIC(ptsT6477)) ptsT6477 = CMClockGetTime(CMClockGetHostTimeClock());
            CVPixelBufferRef pat6477 = PXMakeTestPattern6477(testPat6477);
            if (pat6477) {
                g_ownerValid6475 = NO; g_dupPrevValid = NO; // beim Zurueckschalten frischer Unique-Start
                PXEnqueueFrame(layer, (CVImageBufferRef)pat6477, ptsT6477, dec.framesDecoded);
                CVPixelBufferRelease(pat6477);
                return;
            }
        }
        CVPixelBufferRef filtered = PXCreateFilteredBuffer((CVPixelBufferRef)imageBuffer);
        CVImageBufferRef displayBuffer = filtered ? (CVImageBufferRef)filtered : imageBuffer;
        CMVideoFormatDescriptionRef fmtDesc = NULL;
        int pxfUpscaleMode = (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.superRes"];

#ifdef PX_HAVE_LIBPLACEBO
        // PXPlay renderer: libplacebo -> Vulkan swapchain -> CAMetalLayer.
        // MagicSR (3/4) deliberately uses the Metal AI path below instead.
        int pxfPlacebo = (int)[[NSUserDefaults standardUserDefaults] integerForKey:@"px.placebo"];
        if (pxfPlacebo > 0 && PXPlaceboIsReady() && pxfUpscaleMode < 3) {
            // Hand the newest frame to the display-link pacer.
            PXPlaceboSubmitFrame((CVPixelBufferRef)imageBuffer);
            if (filtered) CVPixelBufferRelease(filtered);
            return;
        }
#endif

        // Upscaling (MetalFX / MagicSR): render on a dedicated serial queue so
        // the VideoToolbox output callback never blocks. At most two frames in
        // flight; when the GPU falls behind we drop display frames instead of
        // building latency.
        if (pxfUpscaleMode > 0) {
            PXFSRInitQueue();
            BOOL globalOK6478 = NO, localOK6478 = NO, hadPrev6475 = NO, dupEnable6475 = YES; // 6478 Klassifikation v2 (10-Bit + lokale Aenderung)
            {
                NSUserDefaults *udDup = [NSUserDefaults standardUserDefaults];
                dupEnable6475 = [udDup objectForKey:@"px.dupSkip"] ? [udDup boolForKey:@"px.dupSkip"] : YES;
                if (dupEnable6475) { (void)PXClassifyFrame6478(imageBuffer, &globalOK6478, &localOK6478, &hadPrev6475); if (globalOK6478) g_pDupSkip++; } // dupSkip = globalOK-Metrik
            }
            CMTime ptsDup6475 = presentationTimeStamp;
            if (!CMTIME_IS_VALID(ptsDup6475) || !CMTIME_IS_NUMERIC(ptsDup6475)) ptsDup6475 = CMClockGetTime(CMClockGetHostTimeClock()); // 6469/6475 Fallback Host-Uhr
            if (([[[NSUserDefaults standardUserDefaults] objectForKey:@"px.ptsGrid"] integerValue]) != 0) { // 6485 A/B Phase-Locked 60-Hz-Ausgabe-PTS-Gitter
                double rawS6485 = CMTIME_IS_NUMERIC(ptsDup6475) ? CMTimeGetSeconds(ptsDup6475) : CFAbsoluteTimeGetCurrent();
                const double T6485 = 1.0 / 60.0;
                if (g_gridEpoch6485 < 0.0) g_gridEpoch6485 = rawS6485 - T6485;
                long long slot6485 = (long long)llround((rawS6485 - g_gridEpoch6485) / T6485);
                long long rawSlot6485 = slot6485; int monoFix6485 = 0; g_gridActive6485 = 1;
                int skip6485 = 0;
                if (g_gridLastSlot6485 >= 0) { if (slot6485 <= g_gridLastSlot6485) { g_pMonotonicFix6485++; monoFix6485 = 1; slot6485 = g_gridLastSlot6485 + 1; } else if (slot6485 > g_gridLastSlot6485 + 1) skip6485 = (int)(slot6485 - g_gridLastSlot6485 - 1); }
                g_lastRawSlot6485 = rawSlot6485; g_lastMonotonicFixed6485 = monoFix6485;
                double gridS6485 = g_gridEpoch6485 + (double)slot6485 * T6485;
                double phErr6485 = rawS6485 - gridS6485;
                g_gridEpoch6485 += phErr6485 * 0.002; // langsames PLL (ca. 500 Frames)
                g_gridLastSlot6485 = slot6485;
                if (skip6485 > 0) g_pSlotSkip6485 += (uint64_t)skip6485;
                g_lastPhaseErrMs6485 = phErr6485 * 1000.0; g_lastRawPtsMs6485 = rawS6485 * 1000.0; g_lastGridPtsMs6485 = gridS6485 * 1000.0; g_lastSlot6485 = slot6485;
                ptsDup6475 = CMTimeMake((int64_t)llround(gridS6485 * 60000.0), 60000); // exakt 1/60-Raster
            } else {
                double rawS6485 = CMTIME_IS_NUMERIC(ptsDup6475) ? CMTimeGetSeconds(ptsDup6475) : 0.0;
                g_lastRawPtsMs6485 = rawS6485 * 1000.0; g_lastGridPtsMs6485 = g_lastRawPtsMs6485; g_lastPhaseErrMs6485 = 0.0; g_lastSlot6485 = -1; g_gridActive6485 = 0; g_lastRawSlot6485 = -1; g_lastMonotonicFixed6485 = 0;
            }
            NSUserDefaults *udDup6495 = [NSUserDefaults standardUserDefaults];
            int dupMode6495 = [udDup6495 objectForKey:@"px.dupMode"] ? (int)[udDup6495 integerForKey:@"px.dupMode"] : 0;
            float dupMax6495 = [udDup6495 objectForKey:@"px.dupMaxMean8"] ? [udDup6495 floatForKey:@"px.dupMaxMean8"] : 0.05f;
            BOOL nearRep6495 = (hadPrev6475 && globalOK6478 && localOK6478 && (g_lastMean8_6478 <= (double)dupMax6495));
            BOOL confirmedDup6475;
            if (dupMode6495 == 1) confirmedDup6475 = (dupEnable6475 && hadPrev6475 && nearRep6495 && g_ownerValid6475 && !g_prevWasDup6495); // 6495 Cadence-Pair
            else confirmedDup6475 = (dupEnable6475 && hadPrev6475 && globalOK6478 && localOK6478 && g_ownerValid6475);
            BOOL auditForced6484 = NO; // 6484 Input-Ring: Grund
            if (confirmedDup6475) { // 6478 Audit-Refresh: 100 ms ohne Unique (10 Hz) oder 8 Dups in Folge -> aktuelles Frame als Unique verarbeiten
                NSUserDefaults *udA = [NSUserDefaults standardUserDefaults];
                int auditOn = [udA objectForKey:@"px.dupAudit"] ? (int)[udA integerForKey:@"px.dupAudit"] : 1;
                CFAbsoluteTime nowA = CFAbsoluteTimeGetCurrent();
                g_dupRun6478++;
                if (auditOn && (g_dupRun6478 >= 8 || (g_lastNonDupT6478 > 0 && nowA - g_lastNonDupT6478 >= 0.100))) {
                    BOOL hasPending6479 = NO;
                    [PXDupOutLock() lock]; hasPending6479 = (g_mboxPB != NULL); [PXDupOutLock() unlock];
                    if (!hasPending6479) { confirmedDup6475 = NO; g_dupRun6478 = 0; g_pAuditForced6478++; auditForced6484 = YES; } // 6479 Audit ersetzt nie ein wartendes Unique
                    else { g_pAuditDeferred6479++; }
                }
            }
            if (!confirmedDup6475) { g_dupRun6478 = 0; g_lastNonDupT6478 = CFAbsoluteTimeGetCurrent(); }
            g_prevWasDup6495 = confirmedDup6475; // 6495 Cadence-Pair Zustand
            { // 6484 Input-/Klassifikator-Ring pro decodiertem Frame (Quell-PTS, Ankunft, Entscheidung, Metriken)
                PXIn6484 ir6484; ir6484.seq = dec.framesDecoded; ir6484.ptsMs = (CMTIME_IS_NUMERIC(ptsDup6475) ? CMTimeGetSeconds(ptsDup6475) : 0.0) * 1000.0; ir6484.tArr = CFAbsoluteTimeGetCurrent();
                int cls6484 = 0; if (dupMode6495 == 1) { if (!dupEnable6475 || !hadPrev6475) cls6484 = 0; else if (confirmedDup6475) cls6484 = 1; else if (nearRep6495) cls6484 = 4; else if (auditForced6484) cls6484 = 3; else cls6484 = 0; } else { if (!dupEnable6475 || !hadPrev6475 || !globalOK6478) cls6484 = 0; else if (!localOK6478) cls6484 = 2; else if (auditForced6484) cls6484 = 3; else cls6484 = 1; } // 6495
                ir6484.cls = cls6484; ir6484.mean8 = (float)g_lastMean8_6478; ir6484.frac = (float)g_lastFrac8_6478; ir6484.maxCell8 = g_lastMaxCell8_6478; ir6484.cluster = g_lastCluster6478; ir6484.tileCluster = g_lastTileCluster6478; ir6484.hires = g_lastHiresMax8_6478; ir6484.rawPtsMs = g_lastRawPtsMs6485; ir6484.gridPtsMs = g_lastGridPtsMs6485; ir6484.phaseErrMs = g_lastPhaseErrMs6485; ir6484.slot = g_lastSlot6485; ir6484.rawSlot = g_lastRawSlot6485; ir6484.monoFix = g_lastMonotonicFixed6485; ir6484.flowMag = sqrt((double)g_gmX6410 * (double)g_gmX6410 + (double)g_gmY6410 * (double)g_gmY6410);
                @synchronized ([NSNull null]) { g_inRing6484[g_inIdx6484] = ir6484; g_inIdx6484 = (g_inIdx6484 + 1) % 256; if (g_inCount6484 < 256) g_inCount6484++; }
            }
            if (!confirmedDup6475) {
                g_ownerUid6475 = ++g_nextUid6475; g_ownerValid6475 = YES; // 6475 neue Unique-Identitaet
                g_uidSlotMap6486[g_ownerUid6475 & 63] = g_lastSlot6485;
                PXUpdateInTemporal6490(imageBuffer); // 6490 Input-Temporalitaet (nur Unique)
                PXAccumulateSrcHist6492(imageBuffer); // 6492 Quell-Histogramm (absolute Nits)
                CVPixelBufferRef input = (CVPixelBufferRef)imageBuffer;
                CFRetain(input); // Ownership geht an die Mailbox
                g_pUniqOffer6474++;
                PXFSRMailboxOffer(input, ptsDup6475, dec.framesDecoded, layer, g_ownerUid6475);
            } else { // 6475 bestaetigtes Duplikat: kein GPU-Durchlauf, Output des Owner-Unique mit eigener PTS
                g_pDupOffer6474++;
                uint64_t ownerUid = g_ownerUid6475;
                BOOL appended = NO, immediate = NO, unmatched = NO, overflow = NO;
                CVPixelBufferRef reusePB = NULL;
                [PXDupOutLock() lock];
                if (g_mboxPB && g_recPending6475.uid == ownerUid) {
                    if (g_recPending6475.n < 8) { g_recPending6475.pts[g_recPending6475.n++] = ptsDup6475; appended = YES; if (g_recPending6475.n > g_dupListMax6475w) g_dupListMax6475w = g_recPending6475.n; } else overflow = YES;
                } else if (g_recInflight6475.uid == ownerUid) {
                    if (g_recInflight6475.n < 8) { g_recInflight6475.pts[g_recInflight6475.n++] = ptsDup6475; appended = YES; if (g_recInflight6475.n > g_dupListMax6475w) g_dupListMax6475w = g_recInflight6475.n; } else overflow = YES;
                } else if (g_pLastOutPB && g_lastOutUid6475 == ownerUid) {
                    reusePB = (CVPixelBufferRef)CFRetain(g_pLastOutPB); immediate = YES;
                } else { unmatched = YES; }
                [PXDupOutLock() unlock];
                if (appended) { g_pDupQueued6475++; }
                else if (immediate && reusePB) {
                    PXEnqueueFrameEx(layer, (CVImageBufferRef)reusePB, ptsDup6475, dec.framesDecoded, 2, g_lastOutUid6475, g_uidSlotMap6486[g_lastOutUid6475 & 63]);
                    CFRelease(reusePB);
                    g_pDupReuse6475++; g_pDupReuseImm6475++; // 6476 sofortige Wiederverwendung
                } else if (overflow) {
                    g_pDupOverflow6475++; // Cap erreicht: verwerfen (Timeline haelt letztes Sample)
                } else if (unmatched) {
                    g_pDupUnmatched6475++;
                    g_ownerUid6475 = ++g_nextUid6475; g_ownerValid6475 = YES; // 6475 Fallback: als Unique behandeln
                    g_uidSlotMap6486[g_ownerUid6475 & 63] = g_lastSlot6485;
                    PXUpdateInTemporal6490(imageBuffer); // 6490 Input-Temporalitaet (Fallback unique)
                    PXAccumulateSrcHist6492(imageBuffer); // 6492 Quell-Histogramm (Fallback unique)
                    CVPixelBufferRef input = (CVPixelBufferRef)imageBuffer;
                    CFRetain(input);
                    g_pUniqOffer6474++;
                    PXFSRMailboxOffer(input, ptsDup6475, dec.framesDecoded, layer, g_ownerUid6475);
                }
            }
            if (filtered) CVPixelBufferRelease(filtered);
            return;
        }

        OSStatus err = CMVideoFormatDescriptionCreateForImageBuffer(kCFAllocatorDefault, displayBuffer, &fmtDesc);
        if (err == noErr && fmtDesc) {
            CMSampleBufferRef sbuf = NULL;
            // Order: duration, presentationTimeStamp, decodeTimeStamp (not PTS first).
            CMTime pts = presentationTimeStamp;
            if (!CMTIME_IS_VALID(pts) || !CMTIME_IS_NUMERIC(pts)) {
                pts = CMClockGetTime(CMClockGetHostTimeClock()); // 6469 Fallback: Host-Uhr
            }
            CMSampleTimingInfo timing = {
                .duration = kCMTimeInvalid, // 6457fix2 zurueck (Raster-PTS fror Layer ein)
                .presentationTimeStamp = pts,
                .decodeTimeStamp = kCMTimeInvalid
            };
            err = CMSampleBufferCreateForImageBuffer(kCFAllocatorDefault, displayBuffer, true, NULL, NULL, fmtDesc, &timing, &sbuf);
            CFRelease(fmtDesc);
            if (err == noErr && sbuf) {
                CMSetAttachment(sbuf, kCMSampleAttachmentKey_DisplayImmediately, kCFBooleanTrue, kCMAttachmentMode_ShouldNotPropagate);
                __strong AVSampleBufferDisplayLayer *layerStrong = layer;
                uint64_t frameNum = dec.framesDecoded;
                dispatch_async(dispatch_get_main_queue(), ^{
                    CGRect b = layerStrong.bounds;
                    if (frameNum <= 2) {
                        os_log(g_vdec_log, "[outputCallback] enqueue frame %llu bounds=%.0fx%.0f", (unsigned long long)frameNum, b.size.width, b.size.height);
                    }
                    [layerStrong enqueueSampleBuffer:sbuf];
                    CFRelease(sbuf);
                });
            }
        }
        if (filtered) CVPixelBufferRelease(filtered);
    }
}

@implementation PyluxVideoDecoder

+ (void)initialize {
    if (self == [PyluxVideoDecoder class]) {
        g_vdec_log = os_log_create("com.pylux.stream", "VideoDecoder");
#ifdef PX_HAVE_LIBPLACEBO
        struct pl_log_params lp = {0};
        lp.log_level = PL_LOG_WARN;
        pl_log pllog = pl_log_create(PL_API_VER, &lp);
        os_log(g_vdec_log, "[Placebo] libplacebo linked, api=%d log=%{public}p", PL_API_VER, pllog);
#ifdef PX_HAVE_MOLTENVK
        VkApplicationInfo app = {0};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "PlayNation";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici = {0};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        VkResult vr = vkCreateInstance(&ici, NULL, &inst);
        os_log(g_vdec_log, "[Placebo] MoltenVK vkCreateInstance=%d instance=%{public}p", (int)vr, inst);
        if (vr == VK_SUCCESS)
            vkDestroyInstance(inst, NULL);
#ifdef PX_HAVE_LIBPLACEBO
        if (pllog) {
            struct pl_vulkan_params vp = pl_vulkan_default_params;
            vp.get_proc_addr = vkGetInstanceProcAddr;
            vp.allow_software = false;
            pl_vulkan pvk = pl_vulkan_create(pllog, &vp);
            os_log(g_vdec_log, "[Placebo] pl_vulkan_create=%{public}p gpu=%{public}p",
                   pvk, pvk ? pvk->gpu : NULL);
            if (pvk)
                pl_vulkan_destroy(&pvk);
        }
#endif
#endif
        if (pllog)
            pl_log_destroy(&pllog);
#endif
    }
}

- (instancetype)initWithWidth:(int32_t)width height:(int32_t)height codec:(PyluxVideoCodec)codec {
    self = [super init];
    if (self) {
        _width = width;
        _height = height;
        _codec = codec;
        _presentationTimeStamp = 0;
        _framesDecoded = 0;
        _loggedFirstFrame = NO;
        os_log(g_vdec_log, "[init] VideoDecoder %dx%d codec=%{public}@", width, height, codec == PyluxVideoCodecH265 ? @"HEVC" : @"H264");
    }
    return self;
}

- (void)dealloc {
    [self reset];
}

static BOOL findNextNAL(const uint8_t *data, size_t size, size_t *startOut, size_t *lenOut) {
    // A NAL begins after a 3-byte (00 00 01) or 4-byte (00 00 00 01) start code
    // and ends at the next start code OF EITHER STYLE (or the buffer end).
    // Streams freely mix styles within one access unit — PSNOW PS3 frames carry
    // slice 1 behind a 4-byte code and slice 2 behind a 3-byte code. Scanning
    // only for the same style (as this function once did) merges the slices into
    // one corrupt "NAL" with an embedded start code, which hardware VideoToolbox
    // rejects (-12909) for every frame.
    size_t i = 0;
    while (i + 3 <= size) {
        size_t nalStart;
        if (data[i] == 0 && data[i+1] == 0 && data[i+2] == 1)
            nalStart = i + 3;
        else if (i + 4 <= size && data[i] == 0 && data[i+1] == 0 && data[i+2] == 0 && data[i+3] == 1)
            nalStart = i + 4;
        else {
            i++;
            continue;
        }
        if (nalStart >= size) return NO;
        size_t j = nalStart;
        while (j + 3 <= size) {
            if (data[j] == 0 && data[j+1] == 0
                && (data[j+2] == 1 || (j + 4 <= size && data[j+2] == 0 && data[j+3] == 1)))
                break;
            j++;
        }
        size_t nalEnd = (j + 3 <= size) ? j : size;
        if (nalEnd == nalStart) {
            // Adjacent start codes (zero-length NAL, only in malformed streams):
            // skip past it and keep scanning instead of dropping the rest of the
            // buffer's NALs.
            i = nalStart;
            continue;
        }
        *startOut = nalStart;
        *lenOut = nalEnd - nalStart;
        return YES;
    }
    return NO;
}

static uint8_t h264NALType(const uint8_t *nal, size_t len) {
    if (len < 1) return 0;
    return nal[0] & 0x1f;
}

static uint8_t h265NALType(const uint8_t *nal, size_t len) {
    if (len < 2) return 0;
    return (nal[0] >> 1) & 0x3f;
}

// 6474 HEVC SPS VUI-Parser (Bitstream-Wahrheit, unabhaengig von Pixelbuffer-Attachments)
typedef struct { const uint8_t *p; size_t bits; size_t pos; } PXBR6474;
static uint32_t pxbr6474_bits(PXBR6474 *b, int n) { uint32_t v = 0; for (int i = 0; i < n; i++) { v <<= 1; if (b->pos < b->bits) { v |= (uint32_t)((b->p[b->pos >> 3] >> (7 - (b->pos & 7))) & 1); } b->pos++; } return v; }
static uint32_t pxbr6474_ue(PXBR6474 *b) { int z = 0; while (z < 31 && b->pos < b->bits && pxbr6474_bits(b, 1) == 0) z++; uint32_t suffix = z ? pxbr6474_bits(b, z) : 0; return (uint32_t)(((1ull << z) - 1ull) + (uint64_t)suffix); }
static int pxparse_hevc_sps6474(const uint8_t *nal, size_t len) {
    if (!nal || len < 20 || len > 4096) return 0;
    uint8_t rbsp[4096]; size_t rn = 0; int zeros = 0;
    for (size_t i = 2; i < len; i++) { uint8_t c = nal[i]; if (zeros >= 2 && c == 3) { zeros = 0; continue; } if (rn < sizeof(rbsp)) rbsp[rn++] = c; if (c == 0) zeros++; else zeros = 0; }
    PXBR6474 b = { rbsp, rn * 8, 0 };
    (void)pxbr6474_bits(&b, 4); // sps_video_parameter_set_id
    int maxSub = (int)pxbr6474_bits(&b, 3); (void)pxbr6474_bits(&b, 1);
    if (maxSub > 6) return 0;
    (void)pxbr6474_bits(&b, 8); (void)pxbr6474_bits(&b, 32); (void)pxbr6474_bits(&b, 4); (void)pxbr6474_bits(&b, 44); (void)pxbr6474_bits(&b, 8); // profile_tier_level general
    int subProf[8] = {0}, subLev[8] = {0};
    for (int i = 0; i < maxSub; i++) { subProf[i] = (int)pxbr6474_bits(&b, 1); subLev[i] = (int)pxbr6474_bits(&b, 1); }
    if (maxSub > 0) { for (int i = maxSub; i < 8; i++) (void)pxbr6474_bits(&b, 2); }
    for (int i = 0; i < maxSub; i++) { if (subProf[i]) (void)pxbr6474_bits(&b, 2 + 1 + 5 + 32 + 4 + 44); if (subLev[i]) (void)pxbr6474_bits(&b, 8); }
    int spsId = (int)pxbr6474_ue(&b);
    int chroma = (int)pxbr6474_ue(&b); if (chroma == 3) (void)pxbr6474_bits(&b, 1);
    int spsW = (int)pxbr6474_ue(&b), spsH = (int)pxbr6474_ue(&b);
    if (pxbr6474_bits(&b, 1)) { (void)pxbr6474_ue(&b); (void)pxbr6474_ue(&b); (void)pxbr6474_ue(&b); (void)pxbr6474_ue(&b); }
    int bitL = (int)pxbr6474_ue(&b) + 8; (void)pxbr6474_ue(&b);
    int log2Poc = (int)pxbr6474_ue(&b) + 4;
    int subOrder = (int)pxbr6474_bits(&b, 1);
    for (int i = (subOrder ? 0 : maxSub); i <= maxSub; i++) { (void)pxbr6474_ue(&b); (void)pxbr6474_ue(&b); (void)pxbr6474_ue(&b); }
    (void)pxbr6474_ue(&b); (void)pxbr6474_ue(&b); (void)pxbr6474_ue(&b); (void)pxbr6474_ue(&b); (void)pxbr6474_ue(&b); (void)pxbr6474_ue(&b);
    if (pxbr6474_bits(&b, 1)) { if (pxbr6474_bits(&b, 1)) { for (int size = 0; size < 4; size++) { for (int mid = 0; mid < 6; mid += (size == 3 ? 3 : 1)) { if (!pxbr6474_bits(&b, 1)) { (void)pxbr6474_ue(&b); } else { int coefNum = 1 << (4 + (size << 1)); if (coefNum > 64) coefNum = 64; if (size > 1) (void)pxbr6474_ue(&b); for (int i = 0; i < coefNum; i++) (void)pxbr6474_ue(&b); } } } } }
    (void)pxbr6474_bits(&b, 1); (void)pxbr6474_bits(&b, 1); // amp, sao
    if (pxbr6474_bits(&b, 1)) { (void)pxbr6474_bits(&b, 4); (void)pxbr6474_bits(&b, 4); (void)pxbr6474_ue(&b); (void)pxbr6474_ue(&b); (void)pxbr6474_bits(&b, 1); }
    int numSt = (int)pxbr6474_ue(&b); if (numSt > 64) numSt = 64;
    int ndp[64]; memset(ndp, 0, sizeof(ndp));
    for (int i = 0; i < numSt; i++) {
        int inter = (i != 0) ? (int)pxbr6474_bits(&b, 1) : 0;
        if (inter) { (void)pxbr6474_bits(&b, 1); (void)pxbr6474_ue(&b); int n = ndp[i - 1] + 1; if (n > 33) n = 33; int used = 0; for (int j = 0; j < n; j++) { int u = (int)pxbr6474_bits(&b, 1); int us = 1; if (!u) us = (int)pxbr6474_bits(&b, 1); if (u || us) used++; } ndp[i] = used; }
        else { int neg = (int)pxbr6474_ue(&b), pos = (int)pxbr6474_ue(&b); if (neg > 32) neg = 32; if (pos > 32) pos = 32; ndp[i] = neg + pos; for (int j = 0; j < neg; j++) { (void)pxbr6474_ue(&b); (void)pxbr6474_bits(&b, 1); } for (int j = 0; j < pos; j++) { (void)pxbr6474_ue(&b); (void)pxbr6474_bits(&b, 1); } }
    }
    if (pxbr6474_bits(&b, 1)) { int nlt = (int)pxbr6474_ue(&b); if (nlt > 64) nlt = 64; for (int i = 0; i < nlt; i++) { (void)pxbr6474_bits(&b, log2Poc); (void)pxbr6474_bits(&b, 1); } }
    (void)pxbr6474_bits(&b, 1); (void)pxbr6474_bits(&b, 1); // temporal mvp, strong intra smoothing
    int hasVui = (int)pxbr6474_bits(&b, 1);
    int sigType = 0, full = -1, colDesc = -1, prim = -1, xfer = -1, mat = -1;
    if (hasVui) {
        if (pxbr6474_bits(&b, 1)) { int ar = (int)pxbr6474_bits(&b, 8); if (ar == 255) { (void)pxbr6474_bits(&b, 16); (void)pxbr6474_bits(&b, 16); } }
        if (pxbr6474_bits(&b, 1)) (void)pxbr6474_bits(&b, 1);
        sigType = (int)pxbr6474_bits(&b, 1);
        if (sigType) { (void)pxbr6474_bits(&b, 3); full = (int)pxbr6474_bits(&b, 1); colDesc = (int)pxbr6474_bits(&b, 1); if (colDesc) { prim = (int)pxbr6474_bits(&b, 8); xfer = (int)pxbr6474_bits(&b, 8); mat = (int)pxbr6474_bits(&b, 8); } }
    }
    g_vui6474OK = hasVui ? 1 : 0; g_vuiSigType6474 = sigType; g_vuiRange6474 = full; g_vuiColDesc6474 = colDesc; g_vuiPrim6474 = prim; g_vuiXfer6474 = xfer; g_vuiMat6474 = mat;
    g_spsW6474 = spsW; g_spsH6474 = spsH; g_spsBit6474 = bitL; g_spsId6474 = spsId;
    return 1;
}

- (BOOL)updateFormatFromAnnexB:(const uint8_t *)buf size:(size_t)bufSize {
    const uint8_t *params[3] = { NULL, NULL, NULL }; // H265: VPS/SPS/PPS, H264: SPS/PPS
    size_t paramSizes[3] = { 0, 0, 0 };
    size_t paramCount = 0;
    BOOL isH265 = (self.codec == PyluxVideoCodecH265);
    size_t off = 0;
    size_t start, len;
    while (findNextNAL(buf + off, bufSize - off, &start, &len)) {
        const uint8_t *nal = buf + off + start;
        uint8_t type = isH265 ? h265NALType(nal, len) : h264NALType(nal, len);
        if (isH265) {
            if (type == 32) { params[0] = nal; paramSizes[0] = len; } // VPS
            else if (type == 33) { params[1] = nal; paramSizes[1] = len; } // SPS
            else if (type == 34) { params[2] = nal; paramSizes[2] = len; } // PPS
            if (params[1] && params[2]) {
                // Prefer VPS+SPS+PPS when available, but still accept SPS+PPS only.
                paramCount = params[0] ? 3 : 2;
                break;
            }
        } else {
            if (type == 7) { params[0] = nal; paramSizes[0] = len; } // SPS
            else if (type == 8 && params[0]) { params[1] = nal; paramSizes[1] = len; paramCount = 2; break; } // PPS
        }
        off += start + len;
    }
    if (paramCount < 2 && !isH265) {
        if (params[0]) { paramCount = 1; params[1] = NULL; paramSizes[1] = 0; }
    }
    if (paramCount < 1) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[updateFormatFromAnnexB] No param sets found");
        return NO;
    }
    CMVideoFormatDescriptionRef newFmt = NULL;
    if (isH265) {
        if (paramCount < 2) return NO;
        g_codec2656474 = 1;
        if (params[1]) { // 6474 SPS VUI parsen + Hexdump
            size_t n = paramSizes[1] < 128 ? paramSizes[1] : 128;
            NSMutableString *hx = [NSMutableString stringWithCapacity:n * 2];
            for (size_t i = 0; i < n; i++) [hx appendFormat:@"%02x", params[1][i]];
            @synchronized ([NSNull null]) { // 6539/A12 Telemetrie-Lock
                g_spsHex6474 = [hx copy];
                if (![g_spsPrevHex6474 isEqualToString:g_spsHex6474]) { g_spsChg6474++; g_spsPrevHex6474 = g_spsHex6474; }
            }
            int ok = pxparse_hevc_sps6474(params[1], paramSizes[1]);
            os_log(g_vdec_log, "[6474] HEVC SPS parse=%d len=%zu vui=%d sig=%d full=%d colDesc=%d prim=%d xfer=%d mat=%d %dx%d bit=%d id=%d chg=%d", ok, paramSizes[1], g_vui6474OK, g_vuiSigType6474, g_vuiRange6474, g_vuiColDesc6474, g_vuiPrim6474, g_vuiXfer6474, g_vuiMat6474, g_spsW6474, g_spsH6474, g_spsBit6474, g_spsId6474, g_spsChg6474);
        }
        const uint8_t *paramSetPointers[3] = { 0 };
        size_t paramSetSizes[3] = { 0 };
        if (paramCount == 3) {
            // VPS + SPS + PPS
            paramSetPointers[0] = params[0];
            paramSetPointers[1] = params[1];
            paramSetPointers[2] = params[2];
            paramSetSizes[0] = paramSizes[0];
            paramSetSizes[1] = paramSizes[1];
            paramSetSizes[2] = paramSizes[2];
        } else {
            // SPS + PPS fallback
            paramSetPointers[0] = params[1];
            paramSetPointers[1] = params[2];
            paramSetSizes[0] = paramSizes[1];
            paramSetSizes[1] = paramSizes[2];
        }
        OSStatus err = CMVideoFormatDescriptionCreateFromHEVCParameterSets(kCFAllocatorDefault, paramCount, paramSetPointers, paramSetSizes, 4, NULL, &newFmt);
        if (err != noErr) return NO;
    } else {
        OSStatus err = CMVideoFormatDescriptionCreateFromH264ParameterSets(kCFAllocatorDefault, paramCount, params, paramSizes, 4, &newFmt);
        if (err != noErr) return NO;
    }
    if (self.formatDesc) CFRelease(self.formatDesc);
    self.formatDesc = newFmt;
    os_log(g_vdec_log, "[updateFormatFromAnnexB] Format created paramCount=%zu %{public}s", (size_t)paramCount, isH265 ? "HEVC" : "H264");
    [self createSession];
    PXStartLiveParamTimer();
    return YES;
}

- (void)createSession {
    if (self.session) {
        os_log(g_vdec_log, "[createSession] invalidating previous session");
        VTDecompressionSessionInvalidate(self.session);
        CFRelease(self.session);
        self.session = NULL;
    }
    self.presentationTimeStamp = 0;
    if (!self.formatDesc) return;
    os_log(g_vdec_log, "[createSession] VTDecompressionSessionCreate");
    NSDictionary *attrs = @{
        (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{}
    };
    VTDecompressionOutputCallbackRecord cb = { outputCallback, (__bridge void *)self };
    OSStatus err = VTDecompressionSessionCreate(kCFAllocatorDefault, self.formatDesc, NULL, (__bridge CFDictionaryRef)attrs, &cb, &_session);
    os_log(g_vdec_log, "[createSession] err=%d session=%p", (int)err, (void *)self.session);
    if (err != noErr) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[createSession] VTDecompressionSessionCreate FAILED %d", (int)err);
    }
}

- (void)setDisplayLayer:(AVSampleBufferDisplayLayer *)layer {
    _displayLayer = layer;
    if (g_pTb6465 && g_pTbLayer6465 != layer) { CFRelease(g_pTb6465); g_pTb6465 = NULL; g_pTbLayer6465 = nil; } // 6465 neue Zeitbasis beim Layerwechsel
    if (layer) {
        CGRect b = layer.bounds;
        os_log(g_vdec_log, "[setDisplayLayer] bounds=%.0fx%.0f superlayer=%d", b.size.width, b.size.height, layer.superlayer ? 1 : 0);
    } else {
        os_log(g_vdec_log, "[setDisplayLayer] cleared");
    }
}

- (void)reset {
    if (self.session) {
        VTDecompressionSessionInvalidate(self.session);
        CFRelease(self.session);
        _session = NULL;
    }
    if (self.formatDesc) {
        CFRelease(self.formatDesc);
        _formatDesc = NULL;
    }
}

// IQ-013: opt-in diagnostic capture of raw HEVC Access Units immediately before VideoToolbox (default OFF).
extern uint32_t g_iq013_last_frame_index;
static BOOL g_iq013Started = NO, g_iq013Done = NO, g_iq013Overflow = NO;
static double g_iq013T0 = 0.0;
static NSMutableData *g_iq013Data = nil, *g_iq013Manifest = nil, *g_iq013Cfg = nil;
static NSUInteger g_iq013Count = 0;
static inline BOOL PXIQ013On(void) {
    NSUserDefaults *u = [NSUserDefaults standardUserDefaults];
    return [u objectForKey:@"px.preVtAuDump"] != nil && [u integerForKey:@"px.preVtAuDump"] != 0;
}
static void PXIQ013ResetCfg(void) { g_iq013Cfg = nil; }
static void PXIQ013NoteParam(const uint8_t *nal, size_t len) {
    if (!PXIQ013On() || !nal || len == 0 || len > 65536) return;
    if (!g_iq013Cfg) g_iq013Cfg = [NSMutableData data];
    if (g_iq013Cfg.length + len + 4 > 1024 * 1024) return;
    const uint8_t sc[4] = {0,0,0,1};
    [g_iq013Cfg appendBytes:sc length:4];
    [g_iq013Cfg appendBytes:nal length:len];
}
static void PXIQ013Finalize(BOOL overflow, NSString *reason, double dur) {
    if (!g_iq013Started || g_iq013Done) return;
    g_iq013Done = YES; g_iq013Overflow = overflow;
    NSData *data = g_iq013Data ? [g_iq013Data copy] : [NSData data];
    NSData *man = g_iq013Manifest ? [g_iq013Manifest copy] : [NSData data];
    NSData *cfg = g_iq013Cfg ? [g_iq013Cfg copy] : [NSData data];
    NSUInteger count = g_iq013Count;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        @autoreleasepool {
            NSString *docs = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
            if (!docs.length) return;
            NSString *dir = [docs stringByAppendingPathComponent:@"preVT_AU_dump"];
            NSFileManager *fm = [NSFileManager defaultManager];
            [fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
            [data writeToFile:[dir stringByAppendingPathComponent:@"access_units.bin"] atomically:YES];
            [man writeToFile:[dir stringByAppendingPathComponent:@"manifest.jsonl"] atomically:YES];
            [cfg writeToFile:[dir stringByAppendingPathComponent:@"codec_config.bin"] atomically:YES];
            NSDictionary *meta = @{@"complete": @(!overflow), @"end_reason": reason ?: @"stopped", @"overflow": @(overflow),
                                   @"record_count": @(count), @"au_bytes": @(data.length), @"duration_s": @(dur),
                                   @"max_duration_s": @12, @"max_bytes": @(32 * 1024 * 1024), @"pref": @"px.preVtAuDump",
                                   @"note": @"Original Annex-B HEVC access units captured in feedSample immediately before VTDecompressionSessionDecodeFrame. access_units.bin contains concatenated unmodified AU bytes; manifest.jsonl records offsets/lengths/sha256. frame_index is Chiaki receiver frame_index_cur (g_iq013_last_frame_index), not PTS. arrival_monotonic_ns is CACurrentMediaTime host monotonic time. slice_type is not parsed (null); keyframe is derived from HEVC NAL types 16..21. codec_config.bin holds parameter-set NALs with 4-byte start codes."};
            NSData *mj = [NSJSONSerialization dataWithJSONObject:meta options:NSJSONWritingPrettyPrinted error:nil];
            [mj writeToFile:[dir stringByAppendingPathComponent:@"meta.json"] atomically:YES];
        }
    });
    g_iq013Data = nil; g_iq013Manifest = nil; g_iq013Cfg = nil;
}
static void PXIQ013OnAU(const uint8_t *buf, size_t bufSize, NSArray<NSNumber *> *nalTypes, BOOL hasKey, int32_t lost, BOOL recovered) {
    if (!PXIQ013On()) {
        if (g_iq013Started && !g_iq013Done) { double now = CACurrentMediaTime(); PXIQ013Finalize(NO, @"stopped", now - g_iq013T0); }
        g_iq013Started = NO; g_iq013Done = NO; g_iq013Overflow = NO; g_iq013Count = 0; g_iq013T0 = 0.0; g_iq013Data = nil; g_iq013Manifest = nil; PXIQ013ResetCfg();
        return;
    }
    if (g_iq013Done || !buf || bufSize == 0) return;
    double now = CACurrentMediaTime();
    if (!g_iq013Started) {
        if (!hasKey) return;
        g_iq013Started = YES; g_iq013T0 = now;
        g_iq013Data = [NSMutableData data]; g_iq013Manifest = [NSMutableData data]; g_iq013Count = 0;
    }
    double dur = now - g_iq013T0;
    if (dur > 12.0) { PXIQ013Finalize(NO, @"duration_limit", dur); return; }
    if ((uint64_t)g_iq013Data.length + (uint64_t)bufSize > 32ULL * 1024ULL * 1024ULL) { PXIQ013Finalize(YES, @"size_limit", dur); return; }
    uint64_t offset = (uint64_t)g_iq013Data.length;
    [g_iq013Data appendBytes:buf length:bufSize];
    unsigned char dig[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(buf, (CC_LONG)bufSize, dig);
    NSMutableString *hex = [NSMutableString stringWithCapacity:CC_SHA256_DIGEST_LENGTH * 2];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) [hex appendFormat:@"%02x", dig[i]];
    NSDictionary *rec = @{@"record": @(g_iq013Count), @"frame_index": @(g_iq013_last_frame_index), @"arrival_monotonic_ns": @((unsigned long long)llround(now * 1e9)),
                          @"offset": @(offset), @"payload_size": @(bufSize), @"frames_lost": @(lost), @"recovered": @(recovered ? YES : NO),
                          @"keyframe": @(hasKey ? YES : NO), @"nal_types": nalTypes, @"slice_type": [NSNull null], @"sha256": hex};
    NSData *jd = [NSJSONSerialization dataWithJSONObject:rec options:0 error:nil];
    if (jd) { [g_iq013Manifest appendData:jd]; const char nl = '\n'; [g_iq013Manifest appendBytes:&nl length:1]; }
    g_iq013Count++;
}

- (BOOL)feedSample:(const uint8_t *)buf size:(size_t)bufSize framesLost:(int32_t)framesLost frameRecovered:(BOOL)frameRecovered {
    static uint64_t s_callbackCount = 0;
    s_callbackCount++;
    if (s_callbackCount <= 3 || (s_callbackCount % 300 == 0)) {
        os_log(g_vdec_log, "[feedSample] #%llu size=%zu lost=%d recovered=%{public}s", (unsigned long long)s_callbackCount, bufSize, (int)framesLost, frameRecovered ? "Y" : "N");
    }
    if (!buf || bufSize == 0) return YES;
    BOOL isH265 = (self.codec == PyluxVideoCodecH265);
    size_t off = 0;
    size_t start, len;
    BOOL hasSlice = NO;
    BOOL hasKey = NO; // A64.7c
    BOOL needsFormatUpdate = NO;  // Track if we have param NALs; update format once per buffer
    NSMutableArray<NSNumber *> *iq013NalTypes = [[NSMutableArray alloc] init]; // IQ-013 diagnostic manifest
    while (findNextNAL(buf + off, bufSize - off, &start, &len)) {
        const uint8_t *nal = buf + off + start;
        uint8_t type = isH265 ? h265NALType(nal, len) : h264NALType(nal, len);
        if (isH265 && iq013NalTypes.count < 64) [iq013NalTypes addObject:@(type)];
        if (isH265) {
            if (type == 32 || type == 33 || type == 34) {
                needsFormatUpdate = YES;
                PXIQ013NoteParam(nal, len);
            } else if (type <= 31) {
                hasSlice = YES; if (type >= 16 && type <= 21) hasKey = YES;
            }
        } else {
            if (type == 7 || type == 8) {
                needsFormatUpdate = YES;
            } else if (type == 5 || type == 1) { hasSlice = YES; if (type == 5) hasKey = YES; }
        }
        off += start + len;
    }
    if (needsFormatUpdate && [self updateFormatFromAnnexB:buf size:bufSize]) {
        os_log(g_vdec_log, "[feedSample] format updated from param NALs");
    }
    // Header-only buffers (SPS/PPS or VPS/SPS/PPS): always acknowledge without decoding.
    if (!hasSlice) {
        if (s_callbackCount <= 5) os_log(g_vdec_log, "[feedSample] header-only size=%zu, ack", bufSize);
        return YES;
    }
    PXStreamDiagPacket(bufSize, hasKey, framesLost); // A64.7c nur Metadaten
    PXIQ013OnAU(buf, bufSize, iq013NalTypes, hasKey, framesLost, frameRecovered); // IQ-013 pre-VT diagnostic dump (default off)
    if (!self.formatDesc && ![self updateFormatFromAnnexB:buf size:bufSize]) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR,
                         "[feedSample] No format description (codec=%{public}s, buf=%zu, lost=%d, recovered=%{public}s)",
                         isH265 ? "H265" : "H264",
                         bufSize,
                         (int)framesLost,
                         frameRecovered ? "true" : "false");
        return NO;
    }
    if (!self.session) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[feedSample] Decoder session not available");
        return NO;
    }
    NSMutableData *avcc = [NSMutableData dataWithCapacity:bufSize + 256];
    off = 0;
    while (findNextNAL(buf + off, bufSize - off, &start, &len)) {
        const uint8_t *nal = buf + off + start;
        uint32_t lenBe = CFSwapInt32HostToBig((uint32_t)len);
        [avcc appendBytes:&lenBe length:4];
        [avcc appendBytes:nal length:len];
        off += start + len;
    }
    if (avcc.length < 5) return YES;
    void *avccCopy = CFAllocatorAllocate(kCFAllocatorDefault, avcc.length, 0);
    if (!avccCopy) return YES;
    memcpy(avccCopy, avcc.bytes, avcc.length);
    CMBlockBufferRef blockBuf = NULL;
    OSStatus err = CMBlockBufferCreateWithMemoryBlock(kCFAllocatorDefault, avccCopy, avcc.length, kCFAllocatorDefault, NULL, 0, avcc.length, kCMBlockBufferAssureMemoryNowFlag, &blockBuf);
    if (err != noErr || !blockBuf) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[feedSample] CMBlockBufferCreateWithMemoryBlock failed: %d", (int)err);
        CFAllocatorDeallocate(kCFAllocatorDefault, avccCopy);
        return NO;
    }
    CMSampleBufferRef sampleBuf = NULL;
    CMSampleTimingInfo timing = {
        .duration = kCMTimeInvalid, // 6457fix2 zurueck (Raster-PTS fror Layer ein)
        .presentationTimeStamp = CMClockGetTime(CMClockGetHostTimeClock()), // 6469 Decoder-PTS = dieselbe Host-Uhr wie die Zeitbasis (monoton, kein Wall-Clock-Sprung)
        .decodeTimeStamp = kCMTimeInvalid
    };
    err = CMSampleBufferCreate(kCFAllocatorDefault, blockBuf, TRUE, NULL, NULL, self.formatDesc, 1, 1, &timing, 0, NULL, &sampleBuf);
    CFRelease(blockBuf);
    if (err != noErr || !sampleBuf) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[feedSample] CMSampleBufferCreate failed: %d", (int)err);
        return NO;
    }
    self.presentationTimeStamp++;
    VTDecodeFrameFlags flags = kVTDecodeFrame_EnableAsynchronousDecompression;
    // 6208: pass NULL as sourceFrameRefCon. Handing the sample buffer itself
    // made VideoToolbox keep one reference per frame alive; at a 25 Mbit
    // stream that leaked ~3 MB/s (the compressed data), until iOS killed the
    // app after a few minutes. The output callback never used the refcon.
    err = VTDecompressionSessionDecodeFrame(self.session, sampleBuf, flags, NULL, NULL);
    CFRelease(sampleBuf);
    if (err != noErr) {
        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[feedSample] VTDecompressionSessionDecodeFrame err=%d buf=%zu lost=%d", (int)err, bufSize, (int)framesLost);
        return NO;
    }
    if (s_callbackCount <= 5 || (self.presentationTimeStamp > 0 && self.presentationTimeStamp % 300 == 1)) {
        os_log(g_vdec_log, "[feedSample] queued frame pts=%llu", (unsigned long long)self.presentationTimeStamp);
    }
    return YES;
}

@end

bool PyluxVideoDecoderVideoSampleCallback(uint8_t *buf, size_t buf_size, int32_t frames_lost, bool frame_recovered, void *user) {
    if (!user) return true;
    PyluxVideoDecoder *dec = (__bridge PyluxVideoDecoder *)user;
    // 6209: this callback runs on chiaki's receive thread, which has no
    // autorelease pool. Every frame builds an NSMutableData with the compressed
    // payload (~bitrate/60), and those objects were only freed when the thread
    // died - measured +1.5 MB/s after the refcon fix. One pool per frame keeps
    // it flat.
    @autoreleasepool {
        return [dec feedSample:buf size:buf_size framesLost:frames_lost frameRecovered:frame_recovered];
    }
}

