import os, sys, time, json, subprocess
from pathlib import Path
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
RAW = Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_exp'); RAW.mkdir(parents=True, exist_ok=True)
DEST = Path(r'F:\a64data\pairs\dvb_f25'); DEST.mkdir(parents=True, exist_ok=True)
UDID = '00008103-000871D2020B001E'; BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8')
def run(c, t=120):
    return subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + c, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t, env=env)
def pull(remote, local, t=120):
    local = Path(local)
    if local.exists(): local.unlink()
    run(['apps', 'pull', BID, remote, str(local), '--mobdev2-host', HOST], t)
    return local.exists()
res = {}
try:
    unsigned = WORK / 'out' / 'SpatialExport-unsigned.ipa'
    signed = WORK / 'out' / 'SpatialExport-signed.ipa'
    r = subprocess.run([r'E:\playnation\zsign\zsign.exe', '-k', r'E:\playnation\signing.p12', '-p', 'playnation', '-m', r'E:\playnation\profiles\playnation.mobileprovision', '-b', BID, '-o', str(signed), str(unsigned)], capture_output=True, text=True, encoding='utf-8', errors='replace')
    print('[zsign]', r.returncode, flush=True)
    run(['developer', 'dvt', 'pkill', 'PlayNation', '--udid', UDID, '--remotepairing'], 60); time.sleep(2)
    for a in range(3):
        ri = run(['apps', 'install', str(signed), '--mobdev2-host', HOST], 200)
        print('[install export]', a + 1, ri.returncode, flush=True)
        if ri.returncode == 0: break
        time.sleep(3)
    time.sleep(2)
    rl = run(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
    print('[launch]', ((rl.stdout or '') + (rl.stderr or '')).strip().splitlines()[-1:], flush=True)
    launch_t = time.time(); done = None
    for w in range(45):
        time.sleep(2)
        p = RAW / 'a64_export_done.json'
        if pull('Documents/a64_export_done.json', p, 60):
            try:
                d = json.loads(p.read_text(encoding='utf-8', errors='replace'))
                if d.get('done'):
                    done = d; break
            except Exception: pass
    print('[done]', done, flush=True)
    res['done'] = done
    if done and done.get('ok') and done.get('bytes') == 2732 * 1537 * 4:
        dst = DEST / 'spatial_base_rgb10.bin'
        ok = pull('Documents/spatial_base_rgb10.bin', dst, 180)
        res['pulled'] = ok; res['bytes'] = dst.stat().st_size if ok else None
        print('[pull base]', ok, res['bytes'], flush=True)
        if ok: (DEST / 'export_meta.json').write_text(json.dumps(done, indent=1), encoding='utf-8')
    # restore PlayNation 6572
    run(['developer', 'dvt', 'pkill', 'SpatialExport', '--udid', UDID, '--remotepairing'], 60)
    run(['developer', 'dvt', 'pkill', 'PlayNation', '--udid', UDID, '--remotepairing'], 60); time.sleep(2)
    for a in range(3):
        ri = run(['apps', 'install', str(WORK / 'out' / 'PlayNation-6572-signed.ipa'), '--mobdev2-host', HOST], 220)
        print('[restore 6572]', ri.returncode, flush=True)
        if ri.returncode == 0: break
        time.sleep(3)
    time.sleep(2)
    rl = run(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
    print('[relaunch PlayNation]', ((rl.stdout or '') + (rl.stderr or '')).strip().splitlines()[-1:], flush=True)
    print('A64_EXPORT_RUN_DONE', flush=True)
finally:
    (OUT / 'export_run.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
