import zipfile, plistlib, hashlib, shutil, sys, io
from pathlib import Path

SRC = Path(r'E:\pxplay\playnation\PlayNation-6580.ipa')
MLPKG = Path(r'E:\pxplay\work\pylux-repo\tools\CoreMLProbe\A64ResidualV2.mlpackage')
OUT_UNSIGNED = Path(r'E:\pxplay\work\out\a64\PlayNation-6582-unsigned-patched.ipa')
OUT_PLAY = Path(r'E:\pxplay\playnation\PlayNation-6582.ipa')
OUT_UNSIGNED.parent.mkdir(parents=True, exist_ok=True)

MIL = 'Payload/PlayNation.app/A64ResidualV2.mlmodelc/model.mil'
WEIGHT = 'Payload/PlayNation.app/A64ResidualV2.mlmodelc/weights/weight.bin'
META = 'Payload/PlayNation.app/A64ResidualV2.mlmodelc/metadata.json'
EXE = 'Payload/PlayNation.app/PlayNation'
PLIST = 'Payload/PlayNation.app/Info.plist'

OLD_BIAS = b'[-0x1.188p-5, -0x1.2ccp-5, -0x1.28p-5, -0x1.2c8p-5]'
NEW_BIAS = b'[0x1.a28p-7, 0x1.664p-7, 0x1.aa0p-7, 0x1.98cp-7]'

new_weight = (MLPKG / 'Data/com.apple.CoreML/weights/weight.bin').read_bytes()
print('new weight bytes', len(new_weight), 'sha256', hashlib.sha256(new_weight).hexdigest())
assert len(new_weight) == 57024
assert hashlib.sha256(new_weight).hexdigest().startswith('e9402020')

zin = zipfile.ZipFile(SRC)
names = zin.namelist()
for n in (MIL, WEIGHT, EXE, PLIST, META):
    assert n in names, n

# --- model.mil: patch inline tail bias (the only inline constant that differs old->new) ---
mil = zin.read(MIL)
print('model.mil len', len(mil), 'old bias count', mil.count(OLD_BIAS))
assert mil.count(OLD_BIAS) == 1
mil2 = mil.replace(OLD_BIAS, NEW_BIAS)
assert mil2.count(OLD_BIAS) == 0 and mil2.count(NEW_BIAS) == 1
print('model.mil len', len(mil), '->', len(mil2))
print('model.mil tail_bias line now:', [l for l in mil2.decode('utf-8').splitlines() if 'tail_bias_to_fp16' in l and 'tensor<fp16, [4]>' in l][0].strip())

# --- executable: patch A64 pre-kernel shader factor to exact 1023.984375 in the A64 shader source only ---
# The complete A64 shader is one NUL-terminated C string in the binary. Replacing 3x "1023.0" -> "1023.984375"
# adds 15 bytes; we remove exactly 15 leading indentation spaces inside the same shader string so its byte length
# and all following Mach-O strings stay at their original offsets. Indentation whitespace is semantically irrelevant.
exe = bytearray(zin.read(EXE))
pat = b'y * 1023.0 - 64.0'
positions = []
idx = 0
while True:
    i = exe.find(pat, idx)
    if i < 0: break
    positions.append(i); idx = i + 1
print('binary len', len(exe), '1023.0 shader positions', positions)
assert len(positions) == 3
a64_pos = [p for p in positions if b'float2 puv' in bytes(exe[max(0, p-600):p])]
print('a64 shader positions', a64_pos)
assert len(a64_pos) == 1
p0 = a64_pos[0]
s_start = bytes(exe).rfind(b'\x00', 0, p0) + 1
s_end = bytes(exe).find(b'\x00', p0)
s = bytes(exe[s_start:s_end])
assert b'float2 puv' in s and b'#include <metal_stdlib>' in s
assert s.count(b'1023.0') == 6
print('A64 shader string bounds', s_start, s_end, 'len', len(s))
repls = [
    (b'float yy = (y * 1023.0 - 64.0)', b'float yy = (y * 1023.984375 - 64.0)'),
    (b'float cb = (c.x * 1023.0 - 512.0)', b'float cb = (c.x * 1023.984375 - 512.0)'),
    (b'float cr = (c.y * 1023.0 - 512.0)', b'float cr = (c.y * 1023.984375 - 512.0)'),
]
for old, new in repls:
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)
assert len(s) == (s_end - s_start) + 15
# remove exactly 15 leading indentation spaces from safe non-preprocessor lines inside the same shader string
lines = s.split(b'\n')
need = 15; removed = 0
for li in range(1, len(lines)):
    if need == 0: break
    line = lines[li]
    if line.lstrip().startswith(b'#'): continue
    n = len(line) - len(line.lstrip(b' '))
    if n == 0: continue
    k = min(n, need)
    lines[li] = line[k:]
    need -= k; removed += k
assert need == 0 and removed == 15, (need, removed)
s2 = b'\n'.join(lines)
assert len(s2) == (s_end - s_start), (len(s2), s_end - s_start)
exe[s_start:s_end] = s2
# checks
assert bytes(exe).count(b'1023.984375') == 3
assert bytes(exe).count(b'y * 1024.0 - 64.0') == 0
assert bytes(exe).count(b'y * 1023.0 - 64.0') == 2  # two non-A64 shaders untouched
a64_after = bytes(exe[s_start:s_end]).decode('latin1')
for ln in a64_after.splitlines():
    if '1023.984375' in ln or 'yy =' in ln or 'cb =' in ln or 'cr =' in ln:
        print('  A64 shader:', ln.strip()[:130])

# --- Info.plist: build number 6582 ---
pl = plistlib.loads(zin.read(PLIST))
print('Info old', pl.get('CFBundleIdentifier'), pl.get('CFBundleVersion'), pl.get('CFBundleShortVersionString'))
pl['CFBundleVersion'] = '6582'
pl_bytes = plistlib.dumps(pl, fmt=plistlib.FMT_BINARY, sort_keys=False)

# --- metadata.json: inspect, update shortDescription only if present? keep functional fields ---
meta = zin.read(META)
print('metadata.json len', len(meta), 'contains old desc:', b'Init=V1-Scale' in meta)

out = zipfile.ZipFile(OUT_UNSIGNED, 'w')
for info in zin.infolist():
    data = zin.read(info.filename)
    if info.filename == MIL: data = mil2
    elif info.filename == WEIGHT: data = new_weight
    elif info.filename == EXE: data = bytes(exe)
    elif info.filename == PLIST: data = pl_bytes
    zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
    zi.compress_type = info.compress_type
    zi.external_attr = info.external_attr
    zi.internal_attr = info.internal_attr
    zi.create_system = info.create_system
    zi.flag_bits = info.flag_bits
    zi.comment = info.comment
    zi.extra = info.extra
    out.writestr(zi, data)
out.close(); zin.close()

# copy to playnation folder as unsigned 6582 artifact (same as CI would place)
shutil.copyfile(OUT_UNSIGNED, OUT_PLAY)
print('written', OUT_UNSIGNED, OUT_UNSIGNED.stat().st_size)
print('copied ', OUT_PLAY, OUT_PLAY.stat().st_size)

# verify repacked archive
z = zipfile.ZipFile(OUT_UNSIGNED)
assert z.testzip() is None
assert z.read(MIL) == mil2 and z.read(WEIGHT) == new_weight and z.read(EXE) == bytes(exe)
assert z.getinfo(EXE).external_attr >> 16 & 0o111
assert z.getinfo(MIL).external_attr >> 16 == 0o100644
p2 = plistlib.loads(z.read(PLIST)); assert p2['CFBundleVersion'] == '6582'
print('verify PASS: entries', len(z.infolist()), 'exe mode', oct(z.getinfo(EXE).external_attr >> 16), 'plist version', p2['CFBundleVersion'])
