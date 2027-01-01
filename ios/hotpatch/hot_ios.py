#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hot_ios.py -- Build + Sign + Install einer Aenderung an ios/Pylux/Bridge/VideoDecoder.m
OHNE macOS, OHNE GitHub-Runner, OHNE gemieteten Mac (nur Windows + MSYS2 + iOS-SDK + zsign + pymobiledevice3).

Idee (Hot-Patch-Verfahren):
  1. clang (MSYS2, arm64-apple-ios) uebersetzt die aktuelle VideoDecoder.m + die CI-PATCH_HDR-Patches
     gegen das iPhoneOS-SDK in ein Mach-O-Objekt.
  2. Alle Klassen der Datei werden umbenannt (PNHotVideoDecoder / PNHotFSRRenderer / PNHotPlaceboRenderer),
     damit sie in einer Dylib leben koennen, die zur Laufzeit in die bestehende App injiziert wird.
  3. HotGlue.m haengt sich per +allocWithZone: auf PyluxVideoDecoder und liefert stattdessen
     PNHotVideoDecoder-Instanzen aus -> der gesamte neue Code (Shader-Strings, O3D-Pipeline,
     Parser, Renderpfad) laeuft, ohne Swift/App neu zu bauen.
  4. App-lokale C-Funktionen (im Main-Binary nur lokal, nicht exportiert -> dyld findet sie nicht per
     dynamic_lookup) werden ueber generierte Assembly-Trampolines + nlist-Resolver angebunden:
        - erster Link mit -undefined dynamic_lookup
        - llvm-nm vergleicht undefinierte Symbole mit der Symboltabelle des Basis-Binaries
        - fuer jedes app-lokale Symbol: Trampoline (Tramps.s) + Resolver-Eintrag (Resolver.c)
        - zweiter Link
  5. LC_LOAD_DYLIB (@executable_path/Frameworks/libpxhot.dylib) wird in den freien Header-Padding-Bereich
     des Basis-Binaries geschrieben (keine Offsets verschieben!), Dylib nach Frameworks/,
     IPA zippen, mit zsign signieren.
  6. Optional: per pymobiledevice3 installieren/starten, Preset pushen, pxhot.txt-Log pruefen.

WICHTIG / GRENZEN:
  - Deckt Aenderungen ab, die in ios/Pylux/Bridge/VideoDecoder.m liegen (inkl. aller O3D-Shader-Strings,
    Defaults, Parser). Aenderungen an Swift-Dateien oder anderen ObjC-Dateien brauchen weiterhin einen
    Full-Build (GitHub-Runner/CI), sind aber mit derselben Toolchain grundsaetzlich moeglich.
  - Die Telemetrie-Felder o3d* in Documents/perf.json werden von der ALTEN Binary geschrieben und sind
    im Hot-Modus 0 (kosmetisch). Verifikation: Documents/pxhot.txt, Screenshots, Strong-Preset-Test.
  - libplacebo-Direktausgabe (px.placebo) ist im Hot-Modus nicht garantiert (Standard aus).
  - Basis-IPA ist ein vorhandenes unsigned IPA (hier 6758). Ein neueres Basis-IPA kann per Umgebungsvariable
    PXHOT_BASE_IPA gesetzt werden.

Beispiele:
  python ios/hotpatch/hot_ios.py                 # bauen + signieren -> <OUT>/PlayNation-hot-signed.ipa
  python ios/hotpatch/hot_ios.py --install       # zusaetzlich installieren + starten
  python ios/hotpatch/hot_ios.py --no-build --install   # nur vorhandenes IPA installieren
"""
import argparse, json, os, re, shutil, subprocess, sys, time, zipfile

# ----------------------------------------------------------------------------- Pfade (per Env ueberschreibbar)
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
MSYS = os.environ.get('PXHOT_MSYS', r'C:\msys64\clang64\bin')
CLANG = os.path.join(MSYS, 'clang.exe')
LD = os.path.join(MSYS, 'ld64.lld.exe')
NM = os.path.join(MSYS, 'llvm-nm.exe')
SDK = os.environ.get('PXHOT_SDK', r'E:\pxplay\iossdks\iPhoneOS26.4.sdk')
BASE_IPA = os.environ.get('PXHOT_BASE_IPA', r'E:\pxplay\iosBuilds\base\PlayNation-6758-unsigned.ipa')
OUT = os.environ.get('PXHOT_OUT', r'E:\pxplay\iosBuilds')
WORK = os.path.join(OUT, 'work')
ZSIGN = os.environ.get('PXHOT_ZSIGN', r'E:\playnation\zsign\zsign.exe')
P12 = os.environ.get('PXHOT_P12', r'E:\playnation\signing.p12')
P12PW = os.environ.get('PXHOT_P12PW', 'playnation')
PROV = os.environ.get('PXHOT_PROV', r'E:\playnation\profiles\playnation.mobileprovision')
BID = os.environ.get('PXHOT_BID', 'com.playnation.app.H73JD7H62N')
TARGET = os.environ.get('PXHOT_TARGET', 'arm64-apple-ios18.4')
SDKV = '26.4'
DYLIB_NAME = 'libpxhot.dylib'

SRC_M = os.path.join(REPO, 'ios', 'Pylux', 'Bridge', 'VideoDecoder.m')

FRAMEWORKS = ['Foundation', 'UIKit', 'Metal', 'CoreML', 'Vision', 'AVFoundation', 'VideoToolbox', 'CoreMedia',
              'CoreVideo', 'CoreImage', 'QuartzCore', 'MetalFX', 'MetalKit', 'MetalPerformanceShaders', 'ReplayKit',
              'CoreGraphics', 'Security', 'AudioToolbox', 'AVKit', 'CoreServices', 'ImageIO', 'Accelerate', 'IOSurface']

# ----------------------------------------------------------------------------- HotGlue.m (Laufzeit-Hook)
HOTGLUE_M = r'''// PXHOT: Laufzeit-Hot-Patch-Glue + Tracing (erzeugt von hot_ios.py)
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <os/log.h>

@interface PyluxVideoDecoder : NSObject
@end
@interface PNHotVideoDecoder : NSObject
@end

static void pxHotLog(NSString *line) {
    @try {
        NSString *p = [NSHomeDirectory() stringByAppendingPathComponent:@"Documents/pxhot.txt"];
        NSFileHandle *fh = [NSFileHandle fileHandleForWritingAtPath:p];
        if (!fh) { [[NSFileManager defaultManager] createFileAtPath:p contents:nil attributes:nil]; fh = [NSFileHandle fileHandleForWritingAtPath:p]; }
        if (fh) { [fh seekToEndOfFile]; [fh writeData:[(line ?: @"") dataUsingEncoding:NSUTF8StringEncoding]]; [fh closeFile]; }
    } @catch (NSException *e) { (void)e; }
}

static id pxHotAlloc(id self, SEL _cmd) __attribute__((ns_returns_retained));
static id pxHotAlloc(id self, SEL _cmd) {
    pxHotLog([NSString stringWithFormat:@"alloc on %@\n", NSStringFromClass(self)]);
    return class_createInstance(objc_getClass("PNHotVideoDecoder"), 0);
}

static id pxHotAllocWithZone(id self, SEL _cmd, void *zone) __attribute__((ns_returns_retained));
static id pxHotAllocWithZone(id self, SEL _cmd, void *zone) {
    pxHotLog([NSString stringWithFormat:@"allocWithZone on %@\n", NSStringFromClass(self)]);
    Class hot = objc_getClass("PNHotVideoDecoder");
    id o = class_createInstance(hot, 0);
    pxHotLog([NSString stringWithFormat:@"created %@ %p\n", NSStringFromClass(object_getClass(o)), o]);
    return o;
}

@implementation PNHotVideoDecoder (PXHotTrace)

static void pxSwizzle(Class c, const char *origSel, SEL replSel) {
    Method o = class_getInstanceMethod(c, sel_registerName(origSel));
    Method r = class_getInstanceMethod(c, replSel);
    if (o && r) method_exchangeImplementations(o, r);
}

+ (void)load {
    Class c = objc_getClass("PNHotVideoDecoder");
    if (!c) return;
    // KEIN init-Swizzle! ARC wuerde sonst den +1-Return der init-Methode zusaetzlich releasen (Use-after-free).
    pxSwizzle(c, "setOutput10Bit:", @selector(pxh_setOutput10Bit:));
    pxSwizzle(c, "setDisplayLayer:", @selector(pxh_setDisplayLayer:));
    pxSwizzle(c, "reset", @selector(pxh_reset));
    pxSwizzle(c, "createSession", @selector(pxh_createSession));
    pxSwizzle(c, "feedSample:size:framesLost:frameRecovered:", @selector(pxh_feedSample:size:framesLost:frameRecovered:));
    pxSwizzle(c, "updateFormatFromAnnexB:size:", @selector(pxh_updateFormatFromAnnexB:size:));
    pxSwizzle(c, "dealloc", @selector(pxh_dealloc));
}

- (void)pxh_setOutput10Bit:(BOOL)v { pxHotLog([NSString stringWithFormat:@"setOutput10Bit %d\n", (int)v]); [self pxh_setOutput10Bit:v]; }
- (void)pxh_setDisplayLayer:(id)layer { pxHotLog([NSString stringWithFormat:@"setDisplayLayer %p\n", layer]); [self pxh_setDisplayLayer:layer]; }
- (void)pxh_reset { pxHotLog(@"reset enter\n"); [self pxh_reset]; pxHotLog(@"reset done\n"); }
- (void)pxh_createSession { pxHotLog(@"createSession enter\n"); [self pxh_createSession]; pxHotLog(@"createSession done\n"); }
- (BOOL)pxh_feedSample:(const uint8_t *)buf size:(size_t)sz framesLost:(int32_t)fl frameRecovered:(BOOL)fr { return [self pxh_feedSample:buf size:sz framesLost:fl frameRecovered:fr]; }
- (BOOL)pxh_updateFormatFromAnnexB:(const uint8_t *)buf size:(size_t)sz { return [self pxh_updateFormatFromAnnexB:buf size:sz]; }
- (void)pxh_dealloc { pxHotLog(@"dealloc enter\n"); [self pxh_dealloc]; }

- (BOOL)respondsToSelector:(SEL)sel {
    BOOL r = [super respondsToSelector:sel];
    if (!r) pxHotLog([NSString stringWithFormat:@"MISSING respondsTo %@\n", NSStringFromSelector(sel)]);
    return r;
}
- (void)doesNotRecognizeSelector:(SEL)sel {
    pxHotLog([NSString stringWithFormat:@"DNR selector %@\n", NSStringFromSelector(sel)]);
    [super doesNotRecognizeSelector:sel];
}
@end

__attribute__((constructor))
static void pxHotInit(void) {
    Class cls = objc_getClass("PyluxVideoDecoder");
    Class hot = objc_getClass("PNHotVideoDecoder");
    if (!cls || !hot) { pxHotLog(@"missing classes\n"); return; }
    Class meta = object_getClass(cls);
    Method m = class_getClassMethod(cls, sel_registerName("alloc"));
    const char *types = m ? method_getTypeEncoding(m) : "@@:";
    BOOL ok1 = class_addMethod(meta, sel_registerName("alloc"), (IMP)pxHotAlloc, types);
    Method mz = class_getClassMethod(cls, sel_registerName("allocWithZone:"));
    const char *typesz = mz ? method_getTypeEncoding(mz) : "@@:@";
    BOOL ok2 = class_addMethod(meta, sel_registerName("allocWithZone:"), (IMP)pxHotAllocWithZone, typesz);
    pxHotLog([NSString stringWithFormat:@"constructor alloc=%d awz=%d\n", (int)ok1, (int)ok2]);
}
'''


def run(cmd, timeout=900):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)
    if r.returncode != 0:
        print('CMD FAILED:', ' '.join(cmd)[:300])
        print((r.stdout or '')[-1500:])
        print((r.stderr or '')[-1500:])
        sys.exit(1)
    return r.stdout


# ----------------------------------------------------------------------------- Quelltext-Transformation
def apply_ci_patch_hdr(s):
    """Dieselben Aenderungen, die ci/build_playnation.sh (PATCH_HDR) an VideoDecoder.m/.h macht."""
    old_fmt = '(id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),'
    new_fmt = '(id)kCVPixelBufferPixelFormatTypeKey: @(self.output10Bit ? kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),'
    if old_fmt in s and 'self.output10Bit ?' not in s:
        s = s.replace(old_fmt, new_fmt, 1)
    old_err = '    if (err != noErr) {\n        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[createSession] VTDecompressionSessionCreate FAILED %d", (int)err);\n    }'
    new_err = ('    if (err != noErr && self.output10Bit) {\n'
               '        NSDictionary *attrs8 = @{\n'
               '            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),\n'
               '            (id)kCVPixelBufferIOSurfacePropertiesKey: @{}\n'
               '        };\n'
               '        err = VTDecompressionSessionCreate(kCFAllocatorDefault, self.formatDesc, NULL, (__bridge CFDictionaryRef)attrs8, &cb, &_session);\n'
               '        os_log(g_vdec_log, "[createSession] 10-bit Fallback 8-bit err=%d", (int)err);\n'
               '    }\n'
               '    if (err != noErr) {\n'
               '        os_log_with_type(g_vdec_log, OS_LOG_TYPE_ERROR, "[createSession] VTDecompressionSessionCreate FAILED %d", (int)err);\n'
               '    }')
    if old_err in s and 'Fallback 8-bit' not in s:
        s = s.replace(old_err, new_err, 1)
    old_hdr = '    if (layer) {\n        CVPixelBufferRef filtered = PXCreateFilteredBuffer((CVPixelBufferRef)imageBuffer);\n        CVImageBufferRef displayBuffer = filtered ? (CVImageBufferRef)filtered : imageBuffer;\n        CMVideoFormatDescriptionRef fmtDesc = NULL;'
    new_hdr = ('    if (layer) {\n'
               '        CVPixelBufferRef filtered = PXCreateFilteredBuffer((CVPixelBufferRef)imageBuffer);\n'
               '        CVImageBufferRef displayBuffer = filtered ? (CVImageBufferRef)filtered : imageBuffer;\n'
               '        OSType pxFmt = CVPixelBufferGetPixelFormatType(imageBuffer);\n'
               '        if (dec.output10Bit &&\n'
               '            (pxFmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||\n'
               '             pxFmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange)) {\n'
               '            CVBufferSetAttachment(imageBuffer, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);\n'
               '            CVBufferSetAttachment(imageBuffer, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, kCVAttachmentMode_ShouldPropagate);\n'
               '        }\n'
               '        CMVideoFormatDescriptionRef fmtDesc = NULL;')
    if old_hdr in s and 'SMPTE_ST_2084_PQ' not in s:
        s = s.replace(old_hdr, new_hdr, 1)
    return s


DECL = '''
// >>> PXHOT_DECL (erzeugt von ios/hotpatch/hot_ios.py)
@interface PyluxVideoDecoder ()
@property (nonatomic, assign) BOOL output10Bit;
@end
@interface PNHotVideoDecoder : NSObject
@end
@interface PNHotVideoDecoder () {
    int32_t _width;
    int32_t _height;
    PyluxVideoCodec _codec;
    PyluxVideoDecoderFrameCallback _frameCallback;
    BOOL _output10Bit;
}
@property (nonatomic, assign) int32_t width;
@property (nonatomic, assign) int32_t height;
@property (nonatomic, assign) PyluxVideoCodec codec;
@property (nonatomic, copy, nullable) PyluxVideoDecoderFrameCallback frameCallback;
@property (nonatomic, assign) BOOL output10Bit;
@end
// <<< PXHOT_DECL
'''


def make_hot_source(s):
    s = apply_ci_patch_hdr(s)
    s2 = re.sub(r'\bPyluxVideoDecoder\b', 'PNHotVideoDecoder', s)
    s2 = re.sub(r'\bPXFSRRenderer\b', 'PNHotFSRRenderer', s2)
    s2 = re.sub(r'\bPXPlaceboRenderer\b', 'PNHotPlaceboRenderer', s2)
    s2 = re.sub(r'\bPyluxVideoDecoderVideoSampleCallback\b', 'PNHotVideoSampleCallback', s2)
    anchor = '#import "VideoDecoder.h"\n'
    i = s2.find(anchor)
    assert i >= 0, 'Anker #import "VideoDecoder.h" nicht gefunden'
    s2 = s2[:i + len(anchor)] + DECL + s2[i + len(anchor):]
    impl = '@implementation PNHotVideoDecoder\n'
    j = s2.rfind(impl)
    assert j >= 0, '@implementation PNHotVideoDecoder nicht gefunden'
    synth = '@synthesize width = _width, height = _height, codec = _codec, frameCallback = _frameCallback, output10Bit = _output10Bit;\n'
    s2 = s2[:j + len(impl)] + synth + s2[j + len(impl):]
    return s2


# ----------------------------------------------------------------------------- Build-Schritte
def compile_obj(src, obj, extra=None, is_c=False):
    cmd = [CLANG, '-target', TARGET, '-isysroot', SDK, '-fobjc-arc', '-fblocks', '-O1', '-Wno-everything']
    cmd += [src, '-c', '-o', obj]
    run(cmd) if is_c else run(cmd)


def clang_c(cmd_extra):
    base = [CLANG, '-target', TARGET, '-isysroot', SDK, '-O1', '-Wno-everything'] + cmd_extra
    run(base)


def link_dylib(objs, out):
    cmd = [LD, '-arch', 'arm64', '-platform_version', 'ios', '18.4', SDKV, '-dylib', '-syslibroot', SDK, '-o', out] + objs
    for fw in FRAMEWORKS:
        cmd += ['-framework', fw]
    cmd += ['-undefined', 'dynamic_lookup', '-L' + os.path.join(SDK, 'usr', 'lib'), '-lSystem', '-lz', '-lc++',
            '-install_name', '@executable_path/Frameworks/' + DYLIB_NAME]
    run(cmd)


def extract_base_app():
    app = os.path.join(WORK, 'base_app')
    binp = os.path.join(app, 'Payload', 'PlayNation.app', 'PlayNation')
    if not os.path.exists(binp):
        if os.path.exists(app):
            shutil.rmtree(app)
        os.makedirs(app, exist_ok=True)
        with zipfile.ZipFile(BASE_IPA) as z:
            z.extractall(app)
    return app, binp


def nm_symbols(binp):
    out = run([NM, binp])
    syms = {}
    for ln in (out or '').splitlines():
        p = ln.split()
        if len(p) >= 3:
            syms[p[2]] = p[1]
    gout = run([NM, '-g', binp])
    exported = set()
    for ln in (gout or '').splitlines():
        p = ln.split()
        if len(p) >= 3:
            exported.add(p[2])
    return syms, exported


def undef_symbols(dylib):
    out = run([NM, '-u', dylib])
    return [ln.strip().split()[-1] for ln in (out or '').splitlines() if ln.strip()]


def classify(undef, base_syms, exported):
    """app-lokal = im Basis-Binary vorhanden, aber NICHT exportiert (dyld findet nur exportierte per dynamic_lookup)."""
    fn, data, cls = [], [], []
    for s in undef:
        if s not in base_syms or s in exported:
            continue
        t = base_syms[s]
        if s.startswith(('_OBJC_CLASS_$_', '_OBJC_METACLASS_$_', '_OBJC_IVAR_$_')):
            cls.append(s)
        elif t in ('t', 'T'):
            fn.append(s)
        else:
            data.append((s, t))
    return fn, data, cls


def gen_tramps(fns, data, cls, work):
    names = [s[1:] if s.startswith('_') else s for s in fns]
    asm = ['.section __TEXT,__text,regular,pure_instructions']
    for n in names:
        asm += ['.p2align 2', '.globl _' + n, '_' + n + ':',
                '    adrp x16, _pxPtr_' + n + '@GOTPAGE',
                '    ldr  x16, [x16, _pxPtr_' + n + '@GOTPAGEOFF]',
                '    br   x16']
    open(os.path.join(work, 'Tramps.s'), 'w', encoding='utf-8', newline='\n').write('\n'.join(asm) + '\n')
    c = [RESOLVER_C_HEAD]
    for n in names:
        c.append('void *pxPtr_%s = 0;' % n)
    # Daten-Symbole: lokale Kopie in der Dylib (keine Trampolines fuer Daten moeglich)
    for s, t in data:
        n = s[1:] if s.startswith('_') else s
        c.append('char pxData_%s[64] __asm__("_%s") = {0};' % (n, n))
    c.append('\n__attribute__((constructor))\nstatic void pxResolveInit(void) {\n    int ok = 0, bad = 0;')
    for n in names:
        c.append('    pxPtr_%s = pxLookupAppSym("_%s"); if (pxPtr_%s) ok++; else bad++;' % (n, n, n))
    c.append('    (void)ok; (void)bad;\n}\n')
    open(os.path.join(work, 'Resolver.c'), 'w', encoding='utf-8', newline='\n').write('\n'.join(c))
    return names


RESOLVER_C_HEAD = r'''#include <stdint.h>
#include <string.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>

// Sucht ein Symbol (auch lokales, nicht exportiertes) in der Symboltabelle des Main-Executables.
static void *pxLookupAppSym(const char *name) {
    uint32_t n = _dyld_image_count();
    for (uint32_t i = 0; i < n; i++) {
        const struct mach_header_64 *mh = (const struct mach_header_64 *)_dyld_get_image_header(i);
        if (!mh || mh->magic != MH_MAGIC_64 || mh->filetype != MH_EXECUTE) continue;
        intptr_t slide = _dyld_get_image_vmaddr_slide(i);
        const struct load_command *lc = (const struct load_command *)((const char *)mh + sizeof(struct mach_header_64));
        const struct symtab_command *st = NULL;
        uint64_t leVm = 0, leOff = 0; int haveLe = 0;
        for (uint32_t k = 0; k < mh->ncmds; k++) {
            if (lc->cmd == LC_SYMTAB) st = (const struct symtab_command *)lc;
            else if (lc->cmd == LC_SEGMENT_64) {
                const struct segment_command_64 *sg = (const struct segment_command_64 *)lc;
                if (strncmp(sg->segname, "__LINKEDIT", 10) == 0) { leVm = sg->vmaddr; leOff = sg->fileoff; haveLe = 1; }
            }
            lc = (const struct load_command *)((const char *)lc + lc->cmdsize);
        }
        if (!st || !haveLe) continue;
        const char *le = (const char *)(leVm + (uint64_t)slide);
        const struct nlist_64 *syms = (const struct nlist_64 *)(le + (st->symoff - leOff));
        const char *strs = le + (st->stroff - leOff);
        for (uint32_t k = 0; k < st->nsyms; k++) {
            const struct nlist_64 *s = &syms[k];
            if (s->n_un.n_strx == 0) continue;
            if ((s->n_type & N_STAB) != 0) continue;
            if ((s->n_type & N_TYPE) != N_SECT) continue;
            if (strcmp(strs + s->n_un.n_strx, name) == 0) {
                if (s->n_value == 0) continue;
                return (void *)(s->n_value + (uint64_t)slide);
            }
        }
    }
    return NULL;
}
'''


def patch_load(path, dylib_path):
    import struct
    d = bytearray(open(path, 'rb').read())
    magic, cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, res = struct.unpack_from('<8I', d, 0)
    assert magic == 0xfeedfacf and cputype == 0x0100000c, (hex(magic), hex(cputype))
    end = 32 + sizeofcmds
    min_sect = None
    off = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from('<2I', d, off)
        if cmd in (0xc, 0x80000018, 0x8000001f):
            no = struct.unpack_from('<I', d, off + 8)[0]
            if bytes(d[off + no:off + cmdsize]).split(b'\0')[0].decode('latin1') == dylib_path:
                return False
        if cmd == 0x19:
            nsects = struct.unpack_from('<I', d, off + 64)[0]
            so = off + 72
            for _ in range(nsects):
                ssize, soff = struct.unpack_from('<QI', d, so + 40)
                if soff > 0 and ssize > 0:
                    min_sect = soff if min_sect is None else min(min_sect, soff)
                so += 80
        off += cmdsize
    name = dylib_path.encode('ascii')
    cmdsize = (24 + len(name) + 1 + 7) & ~7
    assert min_sect is None or end + cmdsize <= min_sect, 'Kein Platz im Header-Padding!'
    lc = struct.pack('<6I', 0xc, cmdsize, 24, 2, 0x10000, 0x10000) + name + b'\0'
    lc += b'\0' * (cmdsize - len(lc))
    d[end:end + cmdsize] = lc
    struct.pack_into('<2I', d, 16, ncmds + 1, sizeofcmds + cmdsize)
    open(path, 'wb').write(d)
    return True


def build(work):
    os.makedirs(work, exist_ok=True)
    print('[1/6] Quelltext transformieren ...', flush=True)
    s = open(SRC_M, encoding='utf-8').read()
    hot = make_hot_source(s)
    open(os.path.join(work, 'VideoDecoderHot.m'), 'w', encoding='utf-8', newline='\n').write(hot)
    open(os.path.join(work, 'HotGlue.m'), 'w', encoding='utf-8', newline='\n').write(HOTGLUE_M)

    inc = ['-I' + os.path.join(REPO, 'ios', 'Pylux', 'Bridge'),
           '-I' + os.path.join(REPO, 'lib', 'include'),
           '-I' + os.path.join(REPO, 'ios', 'Vendor', 'placebo', 'include'),
           '-I' + os.path.join(REPO, 'ios', 'Vendor', 'moltenvk', 'include'),
           '-I' + os.path.join(REPO, 'ios', 'Pylux', 'Vendor', 'MagicSR')]
    flags = ['-DPL_STATIC', '-DPL_HAVE_PTHREAD'] + inc
    print('[2/6] VideoDecoderHot.m kompilieren (arm64-apple-ios) ...', flush=True)
    run([CLANG, '-target', TARGET, '-isysroot', SDK, '-fobjc-arc', '-fblocks', '-O1', '-Wno-everything'] + flags +
        ['-c', os.path.join(work, 'VideoDecoderHot.m'), '-o', os.path.join(work, 'VideoDecoderHot.o')])
    print('[3/6] HotGlue.m kompilieren ...', flush=True)
    run([CLANG, '-target', TARGET, '-isysroot', SDK, '-fobjc-arc', '-fblocks', '-O1', '-Wno-everything',
         '-c', os.path.join(work, 'HotGlue.m'), '-o', os.path.join(work, 'HotGlue.o')])

    print('[4/6] Erstlink + app-lokale Symbole aufloesen ...', flush=True)
    probe = os.path.join(work, 'libpxhot_probe.dylib')
    link_dylib([os.path.join(work, 'VideoDecoderHot.o'), os.path.join(work, 'HotGlue.o')], probe)
    app, binp = extract_base_app()
    base_syms, exported = nm_symbols(binp)
    undef = undef_symbols(probe)
    fn, data, cls = classify(undef, base_syms, exported)
    print('    app-lokal (nicht exportiert): %d Funktionen, %d Daten, %d ObjC-Klassen' % (len(fn), len(data), len(cls)), flush=True)
    if cls:
        print('    WARNUNG ObjC-Klassen aus der App referenziert:', cls)
    names = gen_tramps(fn, data, cls, work)
    print('    Trampolines:', ', '.join(names) if names else '(keine)', flush=True)
    if data:
        print('    Daten-Kopien:', ', '.join(d[0] for d in data), flush=True)
    clang_c(['-c', os.path.join(work, 'Tramps.s'), '-o', os.path.join(work, 'Tramps.o')])
    clang_c(['-c', os.path.join(work, 'Resolver.c'), '-o', os.path.join(work, 'Resolver.o')])
    dylib = os.path.join(OUT, DYLIB_NAME)
    link_dylib([os.path.join(work, 'VideoDecoderHot.o'), os.path.join(work, 'HotGlue.o'),
                os.path.join(work, 'Tramps.o'), os.path.join(work, 'Resolver.o')], dylib)
    # Nachkontrolle
    fn2, data2, cls2 = classify(undef_symbols(dylib), base_syms, exported)
    print('    Nachkontrolle unaufgeloest: %d Funktionen, %d Daten, %d Klassen' % (len(fn2), len(data2), len(cls2)), flush=True)
    assert not fn2 and not cls2, 'Es bleiben app-lokale Funktionen/Klassen offen!'

    print('[5/6] App patchen (LC_LOAD_DYLIB + Frameworks/%s) ...' % DYLIB_NAME, flush=True)
    appdir = os.path.join(app, 'Payload', 'PlayNation.app')
    model_src = os.path.join(HERE, 'models', 'FastSAM_s.mlpackage')
    model_dst = os.path.join(appdir, 'FastSAM_s.mlpackage')
    if os.path.isdir(model_src):
        if os.path.exists(model_dst):
            shutil.rmtree(model_dst)
        shutil.copytree(model_src, model_dst, ignore=shutil.ignore_patterns('._*'))
        print('    FastSAM_s.mlpackage ins Bundle kopiert', flush=True)
    for ms_item in ('mobile_sam_encoder.mlpackage', 'mobile_sam_decoder.mlpackage'):
        ms_src = os.path.join(HERE, 'models', ms_item)
        ms_dst = os.path.join(appdir, ms_item)
        if os.path.isdir(ms_src):
            if os.path.exists(ms_dst):
                shutil.rmtree(ms_dst)
            shutil.copytree(ms_src, ms_dst, ignore=shutil.ignore_patterns('._*'))
            print('    %s ins Bundle kopiert' % ms_item, flush=True)
    ms_pe_src = os.path.join(HERE, 'models', 'mobile_sam_pe.json')
    ms_pe_dst = os.path.join(appdir, 'mobile_sam_pe.json')
    if os.path.isfile(ms_pe_src):
        shutil.copy2(ms_pe_src, ms_pe_dst)
        print('    mobile_sam_pe.json ins Bundle kopiert', flush=True)
    # 6722: PiperSR (ANE-Super-Resolution) mit ins Bundle, damit piperOnA46 im Hot-Build testbar ist
    piper_src_dir = os.path.join(HERE, '..', 'Pylux', 'Bridge', 'PiperSR_2x_video_720p.mlpackage')
    piper_dst_dir = os.path.join(appdir, 'PiperSR_2x_video_720p.mlpackage')
    if os.path.isdir(piper_src_dir):
        if os.path.exists(piper_dst_dir):
            shutil.rmtree(piper_dst_dir)
        shutil.copytree(piper_src_dir, piper_dst_dir, ignore=shutil.ignore_patterns('._*'))
        print('    PiperSR_2x_video_720p.mlpackage ins Bundle kopiert', flush=True)
    esr_src_dir = os.path.join(HERE, 'models', 'RealESRGAN-x4v3.mlpackage')
    esr_dst_dir = os.path.join(appdir, 'RealESRGAN-x4v3.mlpackage')
    if os.path.isdir(esr_src_dir):
        if os.path.exists(esr_dst_dir):
            shutil.rmtree(esr_dst_dir)
        shutil.copytree(esr_src_dir, esr_dst_dir, ignore=shutil.ignore_patterns('._*'))
        print('    RealESRGAN-x4v3.mlpackage ins Bundle kopiert', flush=True)
    os.makedirs(os.path.join(appdir, 'Frameworks'), exist_ok=True)
    shutil.copyfile(dylib, os.path.join(appdir, 'Frameworks', DYLIB_NAME))
    added = patch_load(os.path.join(appdir, 'PlayNation'), '@executable_path/Frameworks/' + DYLIB_NAME)
    print('    LC_LOAD_DYLIB neu eingefuegt:', added, flush=True)

    print('[6/6] IPA packen + zsign ...', flush=True)
    uns = os.path.join(OUT, 'PlayNation-hot-unsigned.ipa')
    if os.path.exists(uns):
        os.remove(uns)
    z = zipfile.ZipFile(uns, 'w', zipfile.ZIP_DEFLATED, compresslevel=6)
    for root, dirs, files in os.walk(app):
        for f in files:
            full = os.path.join(root, f)
            z.write(full, os.path.relpath(full, app).replace(os.sep, '/'))
    z.close()
    signed = os.path.join(OUT, 'PlayNation-hot-signed.ipa')
    run([ZSIGN, '-k', P12, '-p', P12PW, '-m', PROV, '-b', BID, '-o', signed, uns], timeout=300)
    print('FERTIG:', signed, os.path.getsize(signed), 'Bytes', flush=True)
    return signed


def deploy(signed):
    sys.path.insert(0, r'E:\pxplay\sr001')
    import pn_remote as pr
    pr.pkill()
    ver = pr.install_streaming(signed, 240)
    print('installiert, Version:', ver, flush=True)
    time.sleep(1.0)
    r = pr.run(['developer', 'dvt', 'launch', pr.BID], 60)
    print('launch rc', r.returncode, (r.stdout or '').strip()[:100], flush=True)
    time.sleep(5)
    loc = os.path.join(OUT, 'pxhot_pulled.txt')
    if os.path.exists(loc):
        os.remove(loc)
    pr.run(['apps', 'pull', pr.BID, 'Documents/pxhot.txt', loc], 25)
    if os.path.exists(loc):
        t = open(loc, encoding='utf-8', errors='replace').read()
        i = t.rfind('constructor')
        print('pxhot.txt (letzte Session):', t[max(0, i - 20):].replace('\n', ' | ')[-400:], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-build', action='store_true')
    ap.add_argument('--install', action='store_true')
    a = ap.parse_args()
    signed = os.path.join(OUT, 'PlayNation-hot-signed.ipa')
    if not a.no_build:
        signed = build(WORK)
    if a.install:
        deploy(signed)
