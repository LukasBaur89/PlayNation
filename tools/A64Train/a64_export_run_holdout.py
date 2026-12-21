import os, sys, time, json, subprocess, shutil
from pathlib import Path
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
RAW = Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_exp60'); RAW.mkdir(parents=True, exist_ok=True)
DEST = Path(r'F:\a64data\pairs\dvb_holdout12'); DEST.mkdir(parents=True, exist_ok=True)
SRC60 = DEST / 'stream12_comp.yuv'
UDID = '00008103-000871D2020B001E'; BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8')
def run(c, t=120):
    return subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + c, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t, env=env)
def pull(remote, local, t=120):
    local = Path(local)
    if local.exists(): local.unlink()
    run(['apps', 'pull', BID, remote, str(local), '--mobdev2-host', HOST], t)
    return local.exists() and local.stat().st_size > 0
res = {}
try:
    unsigned = WORK / 'out' / 'SpatialExport-unsigned.ipa'; signed = WORK / 'out' / 'SpatialExport-signed.ipa'
    r = subprocess.run([r'E:\playnation\zsign\zsign.exe', '-k', r'E:\playnation\signing.p12', '-p', 'playnation', '-m', r'E:\playnation\profiles\playnation.mobileprovision', '-b', BID, '-o', str(signed), str(unsigned)], capture_output=True, text=True, encoding='utf-8', errors='replace')
    print('[zsign]', r.returncode, flush=True)
    run(['developer', 'dvt', 'pkill', 'PlayNation', '--udid', UDID, '--remotepairing'], 60); time.sleep(2)
    for a in range(3):
        ri = run(['apps', 'install', str(signed), '--mobdev2-host', HOST], 200); print('[install export]', a + 1, ri.returncode, flush=True)
        if ri.returncode == 0: break
        time.sleep(3)
    time.sleep(2)
    # push 60-frame input into app Documents
    t = time.time(); rp = run(['apps', 'push', BID, str(SRC60), 'Documents/A64Stream60.yuv', '--mobdev2-host', HOST], 900)
    print('[push stream60] rc', rp.returncode, 'dt', round(time.time() - t, 1), (rp.stderr or '')[-150:].replace('\n', ' '), flush=True)
    rl = run(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
    print('[launch]', ((rl.stdout or '') + (rl.stderr or '')).strip().splitlines()[-1:], flush=True)
    # alte Remote-Ergebnisse entfernen, damit nicht alter done/Output als neuer Lauf gilt
    for rem in ('Documents/a64_export_done.json', 'Documents/a64_export_progress.json', 'Documents/spatial_base_rgb10_60.bin'):
        rr = run(['apps', 'rm', BID, rem, '--mobdev2-host', HOST], 120)
        print('[rm old]', rem, rr.returncode, flush=True)
    launch_t = time.time()
    rl = run(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
    print('[launch]', ((rl.stdout or '') + (rl.stderr or '')).strip().splitlines()[-1:], flush=True)
    done = None
    for w in range(300):
        time.sleep(3)
        if w % 10 == 0:
            pr = RAW / 'prog.json'
            if pull('Documents/a64_export_progress.json', pr, 60):
                try: print('[progress]', json.loads(pr.read_text(encoding='utf-8')), flush=True)
                except Exception: pass
        p = RAW / 'a64_export_done.json'
        if pull('Documents/a64_export_done.json', p, 60):
            try:
                d = json.loads(p.read_text(encoding='utf-8'))
                if d.get('done') and d.get('t', 0) > launch_t - 1:
                    done = d; break
            except Exception: pass
    print('[done]', json.dumps(done, ensure_ascii=False)[:800], flush=True); res['done'] = done
    if done and done.get('ok'):
        fname = done.get('file', 'spatial_base_rgb10_60.bin')
        dst = DEST / fname
        t = time.time(); ok = pull('Documents/' + fname, dst, 1200)
        res['pulled'] = ok; res['bytes'] = dst.stat().st_size if dst.exists() else None
        print('[pull output]', ok, res['bytes'], 'expected', done.get('bytes'), 'dt', round(time.time() - t, 1), flush=True)
        if ok: (DEST / 'export_meta.json').write_text(json.dumps(done, indent=1), encoding='utf-8')
    run(['developer', 'dvt', 'pkill', 'SpatialExport', '--udid', UDID, '--remotepairing'], 60)
    run(['developer', 'dvt', 'pkill', 'PlayNation', '--udid', UDID, '--remotepairing'], 60); time.sleep(2)
    for a in range(3):
        ri = run(['apps', 'install', str(WORK / 'out' / 'PlayNation-6572-signed.ipa'), '--mobdev2-host', HOST], 220); print('[restore 6572]', ri.returncode, flush=True)
        if ri.returncode == 0: break
        time.sleep(3)
    time.sleep(2); rl = run(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
    print('[relaunch PlayNation]', ((rl.stdout or '') + (rl.stderr or '')).strip().splitlines()[-1:], flush=True)
    print('A64_EXPORT_RUN_DONE', flush=True)
finally:
    (OUT / 'export60_run.json').write_text(json.dumps(res, indent=1), encoding='utf-8')

