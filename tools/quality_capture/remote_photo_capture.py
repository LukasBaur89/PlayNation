import os, sys, json, subprocess, time, plistlib
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
OUT = Path(r'F:\a64data\iq005_photo_mode'); OUT.mkdir(parents=True, exist_ok=True)
BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8')
BASE = ['px.chromaPhaseFix=1', 'px.a61Minimal=1', 'px.scalerMode=1', 'px.hdrLinear=1']

def run(c, t=60):
    return subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + c, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t, env=env)

def push(lines, tag, wait=3.0):
    pf = OUT / f'params_{tag}.txt'; pf.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    r = run(['apps', 'push', BID, str(pf), 'Documents/params.txt', '--mobdev2-host', HOST], 60)
    time.sleep(wait); print('[push %s] rc=%s' % (tag, r.returncode), flush=True)

def pull(remote, local, t=180, retries=3):
    local = Path(local)
    for a in range(retries):
        if local.exists(): local.unlink()
        run(['apps', 'pull', BID, remote, str(local), '--mobdev2-host', HOST], t)
        if local.exists() and local.stat().st_size > 0: return True
        time.sleep(1.5)
    return False

def rm(remote):
    try: run(['apps', 'rm', BID, remote, '--mobdev2-host', HOST], 30)
    except Exception: pass

DIAG = ['Documents/shotflag', 'Documents/shotmeta.json', 'Documents/shotY.raw', 'Documents/shotC.raw', 'Documents/final16.json', 'Documents/final16.raw']
def clean():
    for r in DIAG: rm(r)

RES = {'started': time.strftime('%Y-%m-%d %H:%M:%S')}
try:
    clean()
    push(BASE + ['px.easu=0', 'px.freeze=1'], 'freeze', 3.5); time.sleep(1.5)
    flag = OUT / 'shotflag'; flag.write_text('1\n', encoding='utf-8')
    r = run(['apps', 'push', BID, str(flag), 'Documents/shotflag', '--mobdev2-host', HOST], 60)
    got = False; t0 = time.time()
    while time.time() - t0 < 40:
        time.sleep(0.7)
        if pull('Documents/shotmeta.json', OUT / 'shotmeta.json', 20, retries=1):
            got = True; break
    rm('Documents/shotflag')
    RES['shotmeta_ok'] = got
    if got:
        pull('Documents/final16.json', OUT / 'final16.json', 30)
        pull('Documents/final16.raw', OUT / 'final16.raw', 240, retries=4)
        pull('Documents/shotY.raw', OUT / 'shotY.raw', 180, retries=3)
        pull('Documents/shotC.raw', OUT / 'shotC.raw', 120, retries=3)
        for fn in ('shotmeta.json', 'final16.json'):
            if (OUT / fn).exists(): RES[fn] = json.loads((OUT / fn).read_text(encoding='utf-8', errors='replace'))
        for fn in ('final16.raw', 'shotY.raw', 'shotC.raw'):
            RES[fn + '_bytes'] = (OUT / fn).stat().st_size if (OUT / fn).exists() else 0
    print('[photo shot]', json.dumps(RES)[:500], flush=True)
finally:
    push(BASE + ['px.easu=0', 'px.freeze=0'], 'restore', 3.0); time.sleep(1.5)
    rm('Documents/params.txt'); clean()
    p = OUT / 'prefs_after.plist'
    if pull('Library/Preferences/%s.plist' % BID, p, 60):
        try:
            pl = plistlib.loads(p.read_bytes())
            RES['prefs_after'] = {k: pl.get(k) for k in ['px.chromaPhaseFix', 'px.freeze', 'px.a61Minimal', 'px.scalerMode', 'px.hdrLinear', 'px.easu']}
        except Exception as e: RES['prefs_after_error'] = str(e)
    if pull('Documents/perf.json', OUT / 'perf_after.json', 60):
        try:
            d = json.loads((OUT / 'perf_after.json').read_text(encoding='utf-8', errors='replace'))
            RES['perf_after'] = {k: d.get(k) for k in ['hdrLin', 'linActive', 'rcasMode', 'scalerMode', 'rP50', 'rP95', 'uniqProc', 'edrCur', 'thermal']}
        except Exception as e: RES['perf_after_error'] = str(e)
    RES['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'capture.json').write_text(json.dumps(RES, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    print('PHOTO_CAPTURE_DONE', json.dumps({k: RES.get(k) for k in ['prefs_after', 'perf_after']}), flush=True)
