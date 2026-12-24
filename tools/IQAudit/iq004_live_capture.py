import os, sys, json, subprocess, time, plistlib
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
OUT = Path(r'F:\a64data\iq004_live'); OUT.mkdir(parents=True, exist_ok=True)
BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'; UDID = '00008103-000871D2020B001E'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8')
BASE = ['px.chromaPhaseFix=1', 'px.a61Minimal=1', 'px.scalerMode=1', 'px.hdrLinear=1']

def run(c, t=60, inp=None):
    return subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + c, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t, env=env, input=inp)

def push_lines(lines, tag, wait=2.5):
    pf = OUT / f'params_{tag}.txt'; pf.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    r = run(['apps', 'push', BID, str(pf), 'Documents/params.txt', '--mobdev2-host', HOST], 60)
    time.sleep(wait); print('[push %s] rc=%s' % (tag, r.returncode), flush=True)

def pull(remote, local, t=180, retries=3):
    local = Path(local)
    for a in range(retries):
        if local.exists(): local.unlink()
        r = run(['apps', 'pull', BID, remote, str(local), '--mobdev2-host', HOST], t)
        if local.exists() and local.stat().st_size > 0: return True
        time.sleep(1.5)
    return False

def rm(remote):
    try: run(['apps', 'rm', BID, remote, '--mobdev2-host', HOST], 30)
    except Exception: pass

def prefs(tag):
    p = OUT / f'prefs_{tag}.plist'
    if pull('Library/Preferences/%s.plist' % BID, p, 60):
        try: return plistlib.loads(p.read_bytes())
        except Exception: return None
    return None

DIAG = ['Documents/shotflag', 'Documents/shotmeta.json', 'Documents/shotY.raw', 'Documents/shotC.raw', 'Documents/final16.json', 'Documents/final16.raw']

def clean_diag():
    for r in DIAG: rm(r)

def do_shot(tag, timeout=40):
    """push shotflag, wait for new shotmeta.json, stop flag, pull all dumps with prefix tag"""
    clean_diag(); time.sleep(0.5)
    flag = OUT / 'shotflag'; flag.write_text('1\n', encoding='utf-8')
    r = run(['apps', 'push', BID, str(flag), 'Documents/shotflag', '--mobdev2-host', HOST], 60)
    print('[%s push shotflag] rc=%s' % (tag, r.returncode), flush=True)
    got = False; t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(0.7)
        if pull('Documents/shotmeta.json', OUT / f'{tag}_shotmeta.json', 20, retries=1):
            got = True; break
    rm('Documents/shotflag')  # stop continuous dumping asap
    res = {'shotmeta_ok': got}
    if got:
        pull('Documents/final16.json', OUT / f'{tag}_final16.json', 30, retries=2)
        pull('Documents/final16.raw', OUT / f'{tag}_final16.raw', 240, retries=4)
        pull('Documents/shotY.raw', OUT / f'{tag}_shotY.raw', 180, retries=3)
        pull('Documents/shotC.raw', OUT / f'{tag}_shotC.raw', 120, retries=3)
        if (OUT / f'{tag}_shotmeta.json').exists():
            res['shotmeta'] = json.loads((OUT / f'{tag}_shotmeta.json').read_text(encoding='utf-8', errors='replace'))
        for fn in ['final16.raw', 'shotY.raw', 'shotC.raw']:
            p = OUT / f'{tag}_{fn}'
            res[fn.replace('.raw', '_bytes')] = p.stat().st_size if p.exists() else 0
    print('[%s done]' % tag, json.dumps(res)[:400], flush=True)
    return res

RES = {'started': time.strftime('%Y-%m-%d %H:%M:%S')}
try:
    pl = prefs('before')
    RES['prefs_before'] = {k: pl.get(k) for k in ['px.chromaPhaseFix', 'px.freeze', 'px.a61Minimal', 'px.scalerMode', 'px.hdrLinear', 'px.easu']} if pl else None
    print('[prefs before]', RES['prefs_before'], flush=True)
    clean_diag()
    # 1) MetalFX (6573 baseline) frozen frame
    push_lines(BASE + ['px.easu=0', 'px.freeze=1'], 'mf_freeze', 3.5); time.sleep(1.5)
    pl = prefs('mf_frozen')
    RES['prefs_mf_frozen'] = {k: pl.get(k) for k in ['px.chromaPhaseFix', 'px.freeze', 'px.a61Minimal', 'px.scalerMode', 'px.hdrLinear', 'px.easu']} if pl else None
    print('[prefs mf frozen]', RES['prefs_mf_frozen'], flush=True)
    RES['metalfx'] = do_shot('metalfx')
    # 2) same frozen frame, EASU path (existing compiled 6573 pref, default off)
    push_lines(BASE + ['px.easu=1', 'px.freeze=1'], 'easu_frozen', 3.5); time.sleep(2.0)
    pl = prefs('easu_frozen')
    RES['prefs_easu_frozen'] = {k: pl.get(k) for k in ['px.chromaPhaseFix', 'px.freeze', 'px.a61Minimal', 'px.scalerMode', 'px.hdrLinear', 'px.easu']} if pl else None
    print('[prefs easu frozen]', RES['prefs_easu_frozen'], flush=True)
    RES['easu'] = do_shot('easu')
finally:
    push_lines(BASE + ['px.easu=0', 'px.freeze=0'], 'restore', 3.0); time.sleep(1.5)
    rm('Documents/params.txt'); clean_diag()
    pl = prefs('after')
    RES['prefs_after'] = {k: pl.get(k) for k in ['px.chromaPhaseFix', 'px.freeze', 'px.a61Minimal', 'px.scalerMode', 'px.hdrLinear', 'px.easu']} if pl else None
    print('[prefs after]', RES['prefs_after'], flush=True)
    RES['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'capture.json').write_text(json.dumps(RES, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    print('IQ004_LIVE_CAPTURE_DONE', flush=True)
