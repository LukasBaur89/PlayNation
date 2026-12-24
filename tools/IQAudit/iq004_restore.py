import os, sys, json, subprocess, time, plistlib
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
OUT = Path(r'F:\a64data\iq004_live'); OUT.mkdir(parents=True, exist_ok=True)
BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8')
def run(c, t=60):
    return subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + c, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t, env=env)
def pull(remote, local, t=90):
    local = Path(local)
    if local.exists(): local.unlink()
    run(['apps', 'pull', BID, remote, str(local), '--mobdev2-host', HOST], t)
    return local.exists()
pf = OUT / 'params_restore_fix.txt'
pf.write_text('\n'.join(['px.chromaPhaseFix=1', 'px.freeze=0', 'px.easu=0', 'px.a61Minimal=1', 'px.scalerMode=1', 'px.hdrLinear=1']) + '\n', encoding='utf-8')
r = run(['apps', 'push', BID, str(pf), 'Documents/params.txt', '--mobdev2-host', HOST], 60)
print('push restore rc', r.returncode)
time.sleep(3.0)
# remove params file and diagnostics
for rem in ['Documents/params.txt', 'Documents/shotflag', 'Documents/shotmeta.json', 'Documents/shotY.raw', 'Documents/shotC.raw', 'Documents/final16.json', 'Documents/final16.raw']:
    try: run(['apps', 'rm', BID, rem, '--mobdev2-host', HOST], 30)
    except Exception: pass
time.sleep(1.0)
p = OUT / 'prefs_restored_check.plist'
if pull('Library/Preferences/%s.plist' % BID, p):
    pl = plistlib.loads(p.read_bytes())
    print('prefs after restore:', {k: pl.get(k) for k in ['px.chromaPhaseFix', 'px.freeze', 'px.a61Minimal', 'px.scalerMode', 'px.hdrLinear', 'px.easu', 'px.freeze', 'px.storeNeutralFast']})
# also check perf hdrLin/linActive fields
if pull('Documents/perf.json', OUT / 'perf_after_restore.json'):
    d = json.loads((OUT / 'perf_after_restore.json').read_text(encoding='utf-8', errors='replace'))
    print('perf after restore:', {k: d.get(k) for k in ['hdrLin', 'linActive', 'a61Min', 'rcasMode', 'scalerMode', 'rP50', 'rP95', 'uniqProc', 'edrCur', 'thermal']})
print('RESTORE_DONE')
