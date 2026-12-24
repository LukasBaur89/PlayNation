import os, sys, time, json, subprocess
from pathlib import Path
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
RAW = Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_diag'); RAW.mkdir(parents=True, exist_ok=True)
UDID = '00008103-000871D2020B001E'; BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8')
def run(c, t=120):
    return subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + c, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t, env=env)
def pull(remote, local, t=90):
    local = Path(local)
    if local.exists(): local.unlink()
    try: run(['apps', 'pull', BID, remote, str(local), '--mobdev2-host', HOST], t)
    except Exception: pass
    return local.exists()
def push(local, remote, t=120):
    try:
        r = run(['apps', 'push', BID, str(local), remote, '--mobdev2-host', HOST], t)
        return r.returncode
    except Exception as e: return -1
def tap(px=150, py=700):
    rx = int(round(py / 2048.0 * 65535.0)); ry = int(round((2732.0 - px) / 2732.0 * 65535.0))
    try: run(['developer', 'core-device', 'universal-hid-service', 'session', '--udid', UDID, '--remotepairing'], 60, )
    except Exception: pass
    try:
        subprocess.run([sys.executable, '-m', 'pymobiledevice3', 'developer', 'core-device', 'universal-hid-service', 'session', '--udid', UDID, '--remotepairing'], input='tap %d %d\nsleep 1\n' % (rx, ry), capture_output=True, text=True, timeout=60, env=env)
    except Exception: pass
def perf(tag, tries=20):
    for w in range(tries):
        p = RAW / f'perf_{tag}.json'
        if pull('Documents/perf.json', p, 90):
            try:
                d = json.loads(p.read_text(encoding='utf-8', errors='replace'))
                if d and time.time() - (d.get('t') or 0) < 12: return d
            except Exception: pass
        time.sleep(3)
    return None
res = {}
try:
    # 1) params sichern
    orig = RAW / 'params_before.txt'
    had = pull('Documents/params.txt', orig, 60)
    base = orig.read_text(encoding='utf-8', errors='replace') if had else ''
    res['params_before_existed'] = had
    (OUT / 'params_before_65720.txt').write_text(base, encoding='utf-8')
    p_on = RAW / 'params_on.txt'; p_on.write_text(base.rstrip('\n') + '\npx.streamDiag=1\n', encoding='utf-8')
    p_off = RAW / 'params_off.txt'; p_off.write_text(base.rstrip('\n') + '\npx.streamDiag=0\n', encoding='utf-8')
    # 2) Diagnose-IPA signieren
    diag_ipa = Path(r'E:\pxplay\playnation\PlayNation-65720.ipa'); signed = WORK / 'out' / 'PlayNation-65720-signed.ipa'
    r = subprocess.run([r'E:\playnation\zsign\zsign.exe', '-k', r'E:\playnation\signing.p12', '-p', 'playnation', '-m', r'E:\playnation\profiles\playnation.mobileprovision', '-b', BID, '-o', str(signed), str(diag_ipa)], capture_output=True, text=True, encoding='utf-8', errors='replace')
    print('[zsign diag]', r.returncode, flush=True)
    run(['developer', 'dvt', 'pkill', 'PlayNation', '--udid', UDID, '--remotepairing'], 60); time.sleep(2)
    ok = False
    for a in range(3):
        ri = run(['apps', 'install', str(signed), '--mobdev2-host', HOST], 240); print('[install diag]', a + 1, ri.returncode, flush=True)
        if ri.returncode == 0: ok = True; break
        time.sleep(3)
    if not ok: raise RuntimeError('diag install failed')
    print('[push params on]', push(p_on, 'Documents/params.txt'), flush=True)
    time.sleep(2)
    rl = run(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
    print('[launch diag]', ((rl.stdout or '') + (rl.stderr or '')).strip().splitlines()[-1:], flush=True)
    time.sleep(8)
    # Stream starten falls noetig
    d = None
    for w in range(25):
        p = RAW / 'perf_diag.json'
        if pull('Documents/perf.json', p, 90):
            try:
                dd = json.loads(p.read_text(encoding='utf-8', errors='replace'))
                sd = dd.get('streamDiag') or {}
                if dd and time.time() - (dd.get('t') or 0) < 10 and sd.get('frames', 0) > 15:
                    d = dd; break
            except Exception: pass
        tap(); time.sleep(4)
    # noch ein paar Sekunden streamen lassen fuer 1s-Bitratenfenster/GOP
    for _ in range(4):
        time.sleep(3); pull('Documents/perf.json', RAW / 'perf_diag_late.json', 90)
    late = RAW / 'perf_diag_late.json'
    if late.exists():
        try:
            dd = json.loads(late.read_text(encoding='utf-8', errors='replace'))
            if dd and time.time() - (dd.get('t') or 0) < 12: d = dd
        except Exception: pass
    if d: (OUT / 'perf_diag65720.json').write_text(json.dumps(d, indent=1), encoding='utf-8')
    res['diag_perf'] = d
    sd = (d or {}).get('streamDiag')
    print('[diag streamDiag]', json.dumps(sd, ensure_ascii=False), flush=True)
    print('[diag stream]', json.dumps({k: (d or {}).get(k) for k in ('scalerMode','decFps','uniqProc','rP50','rP95','thermal','codec265','spsW','spsH','spsBit','spsId','spsHex','srcMeta','outMeta')}, ensure_ascii=False)[:1800], flush=True)
    # 3) Diagnose-Pref aus, 6572 wiederherstellen
    print('[push params off]', push(p_off, 'Documents/params.txt'), flush=True)
    time.sleep(1)
    run(['developer', 'dvt', 'pkill', 'PlayNation', '--udid', UDID, '--remotepairing'], 60); time.sleep(2)
    ok2 = False
    for a in range(3):
        ri = run(['apps', 'install', str(WORK / 'out' / 'PlayNation-6572-signed.ipa'), '--mobdev2-host', HOST], 240); print('[restore 6572]', a + 1, ri.returncode, flush=True)
        if ri.returncode == 0: ok2 = True; break
        time.sleep(3)
    time.sleep(2)
    rl = run(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
    print('[relaunch 6572]', ((rl.stdout or '') + (rl.stderr or '')).strip().splitlines()[-1:], flush=True)
    time.sleep(8)
    a = None
    for w in range(20):
        dd = perf('after6572', 1)
        if dd and (dd.get('rP50') or 0) > 0 and dd.get('decFps', 0) > 20:
            a = dd; break
        tap(); time.sleep(4)
    if a:
        (OUT / 'perf_after6572.json').write_text(json.dumps(a, indent=1), encoding='utf-8')
        print('[after 6572]', json.dumps({k: a.get(k) for k in ('scalerMode','decFps','uniqProc','rP50','rP95','thermal','edrCur','tLogMode')}, ensure_ascii=False), flush=True)
    print('A64_DIAG_RUN_DONE', flush=True)
finally:
    (OUT / 'diag_run.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
