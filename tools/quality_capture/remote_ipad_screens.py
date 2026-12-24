import os, sys, time, subprocess, json
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
UDID = '00008103-000871D2020B001E'
scene = sys.argv[1] if len(sys.argv) > 1 else 'night_scene'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 14
base = Path(r'F:\a64data\iq005_remote') / scene
OUT = base / 'screens'; OUT.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8')
log = []
t_start = time.time()
for i in range(N):
    p = OUT / ('raw_%02d.png' % i)
    if p.exists(): p.unlink()
    t0 = time.time(); ok = False; err = ''
    for a in range(4):
        r = subprocess.run([sys.executable, '-m', 'pymobiledevice3', 'developer', 'dvt', 'screenshot', str(p), '--udid', UDID, '--remotepairing'], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45, env=env)
        if p.exists() and p.stat().st_size > 100000:
            ok = True; break
        err = (r.stderr or r.stdout or '')[-200:]
        time.sleep(0.5)
    log.append({'i': i, 't': round(time.time() - t_start, 2), 'ok': ok, 'size': p.stat().st_size if p.exists() else 0, 'dt': round(time.time() - t0, 2), 'err': err if not ok else ''})
    print(log[-1], flush=True)
    if i < N - 1:
        time.sleep(max(0.0, 1.0 - (time.time() - t0)))
(base / 'screen_capture_log.json').write_text(json.dumps(log, indent=1))
print('SCREEN_LOOP_DONE', scene, flush=True)
