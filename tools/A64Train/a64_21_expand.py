# -*- coding: utf-8 -*-
"""A64.21: Datensatz-Erweiterung: 5 neue unabhaengige Trainingsclips (12 Frames) + 3 bline Holdout-Clips.
M1-SpatialExport je Clip, korrigierte A64.20c-Pipeline, Materialisierung:
  Training -> E:\\pxplay\\work\\a64_materialized\\<clip>
  Blind    -> E:\\pxplay\\work\\a64_materialized_blind\\<clip> (nur finale Qualitaetspruefung)
Temporaere Rohdaten auf F:\\a64data\\tmp_regen (F bleibt >=4 GB frei), je Clip geloescht.
Danach PlayNation 6572 wiederherstellen. Kein Training in diesem Skript."""
import os, sys, time, json, subprocess, shutil
from pathlib import Path
RAW = Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_21'); RAW.mkdir(parents=True, exist_ok=True)
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
TMPROOT = Path(r'F:\a64data\tmp_regen'); TMPROOT.mkdir(parents=True, exist_ok=True)
MAT = WORK / 'a64_materialized'; BLIND = WORK / 'a64_materialized_blind'; BLIND.mkdir(parents=True, exist_ok=True)
TS = Path(r'F:\a64data\raw\dvb\DVB_2160p50_HDR_with_2094-10_DM.ts')
FF = r'C:\Users\Tt89\AppData\Local\ffmpegio\ffmpeg-downloader\ffmpeg\bin\ffmpeg.exe'
UDID = '00008103-000871D2020B001E'; BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
CLIPS = [('dvb_trainB', 1560, 'train'), ('dvb_trainC', 1780, 'train'), ('dvb_trainD', 1950, 'train'),
         ('dvb_trainE', 2220, 'train'), ('dvb_trainF', 2560, 'train'),
         ('dvb_blind1', 2150, 'blind'), ('dvb_blind2', 2700, 'blind'), ('dvb_blind3', 2940, 'blind')]
if len(sys.argv) > 1:
    ONLY = set(sys.argv[1:]); CLIPS = [c for c in CLIPS if c[0] in ONLY]
print('[clips]', CLIPS, flush=True)

def p3(c, t=90):
    return subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + c, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t, env=env)
def pull(remote, local, t=180):
    local = Path(local)
    if local.exists(): local.unlink()
    try: p3(['apps', 'pull', BID, remote, str(local), '--mobdev2-host', HOST], t)
    except Exception: pass
    return local.exists() and local.stat().st_size > 0
def wake_device():
    try:
        px, py = 300, 800
        rx = int(round(py / 2048.0 * 65535.0)); ry = int(round((2732.0 - px) / 2732.0 * 65535.0))
        subprocess.run([sys.executable, '-m', 'pymobiledevice3', 'developer', 'core-device', 'universal-hid-service', 'session', '--udid', UDID, '--remotepairing'], input='tap %d %d\nsleep 1\n' % (rx, ry), capture_output=True, text=True, timeout=40, env=env)
    except Exception: pass
def push(local, remote, t=300):
    for a in range(4):
        try:
            r = p3(['apps', 'push', BID, str(local), remote, '--mobdev2-host', HOST], t)
            if r.returncode == 0: return 0
            print('[push try %d rc=%s] %s' % (a + 1, r.returncode, ((r.stderr or '') + (r.stdout or '')).strip()[-160:].replace('\n', ' ')), flush=True)
        except Exception as e:
            print('[push try %d exc] %s' % (a + 1, type(e).__name__), flush=True)
        time.sleep(3); wake_device()
    return -1
def restore_playnation():
    for nm in ('SpatialExport', 'PlayNation'):
        try: p3(['developer', 'dvt', 'pkill', nm, '--udid', UDID, '--remotepairing'], 60)
        except Exception: pass
    time.sleep(2); ok = False
    for a in range(4):
        try:
            r = p3(['apps', 'install', str(WORK / 'out' / 'PlayNation-6572-signed.ipa'), '--mobdev2-host', HOST], 220)
            print('[restore 6572]', a + 1, r.returncode, flush=True)
            if r.returncode == 0: ok = True; break
        except Exception as e: print('[restore timeout]', a + 1, type(e).__name__, flush=True)
        time.sleep(3)
    if ok:
        time.sleep(2)
        try:
            r = p3(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
            print('[relaunch 6572]', ((r.stdout or '') + (r.stderr or '')).strip().splitlines()[-1:], flush=True)
        except Exception as e: print('[relaunch err]', e, flush=True)
    return ok
def run_ff(cmd, logfn, timeout=300):
    r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if r.returncode != 0:
        Path(logfn).write_bytes(r.stderr[-4000:]); raise RuntimeError('ffmpeg failed: %s' % r.stderr[-300:])

res = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'clips': []}
_prev = OUT / 'a64_21_expand.json'
if _prev.exists():
    try:
        _old = json.loads(_prev.read_text(encoding='utf-8'))
        cur = {c[0] for c in CLIPS}
        res['clips'] = [c for c in _old.get('clips', []) if c.get('pipeline_pass') and c.get('name') not in cur]
    except Exception:
        pass
try:
    signed = WORK / 'out' / 'SpatialExport-signed.ipa'; unsigned = WORK / 'out' / 'SpatialExport-unsigned.ipa'
    rz = subprocess.run([r'E:\playnation\zsign\zsign.exe', '-k', r'E:\playnation\signing.p12', '-p', 'playnation', '-m',
                         r'E:\playnation\profiles\playnation.mobileprovision', '-b', BID, '-o', str(signed), str(unsigned)], capture_output=True, text=True)
    print('[zsign]', rz.returncode, flush=True)
    try: p3(['developer', 'dvt', 'pkill', 'PlayNation', '--udid', UDID, '--remotepairing'], 60)
    except Exception: pass
    time.sleep(2); installed = False
    for a in range(4):
        try:
            ri = p3(['apps', 'install', str(signed), '--mobdev2-host', HOST], 200); print('[install SpatialExport]', a + 1, ri.returncode, flush=True)
            if ri.returncode == 0: installed = True; break
        except Exception as e: print('[install export timeout]', a + 1, type(e).__name__, flush=True)
        time.sleep(3)
    if not installed: raise RuntimeError('SpatialExport install failed')
    for name, start, kind in CLIPS:
        end = start + 11
        d = TMPROOT / name
        if d.exists(): shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
        print('=== CLIP', name, start, end, kind, 'Ffree', round(shutil.disk_usage('F:/').free / 1e9, 2), flush=True)
        src12 = d / 'src12.yuv'; hevc = d / 'holdout12.hevc'; yuv = d / 'stream60_comp.yuv'; ref = d / 'ref2732_60.rgb'
        vf = "select='between(n\\,%d\\,%d)'" % (start, end)
        t0 = time.time()
        run_ff([FF, '-y', '-v', 'error', '-i', str(TS), '-vf', vf + ',scale=1920:1080:flags=lanczos,format=yuv420p10le', '-vsync', '0', '-frames:v', '12', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(src12)], str(d / 'ff1.log'))
        run_ff([FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', '1920x1080', '-r', '50',
                '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc', '-color_range', 'tv', '-i', str(src12),
                '-frames:v', '12', '-c:v', 'libx265', '-preset', 'medium', '-b:v', '8960k',
                '-x265-params', 'keyint=1850:min-keyint=1850:bframes=4:b-adapt=2:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:log-level=error',
                '-pix_fmt', 'yuv420p10le', str(hevc)], str(d / 'ff2.log'))
        src12.unlink()
        run_ff([FF, '-y', '-v', 'error', '-i', str(hevc), '-frames:v', '12', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(yuv)], str(d / 'ff3.log'))
        run_ff([FF, '-y', '-v', 'error', '-i', str(TS), '-vf', vf + ',scale=out_color_matrix=bt2020:out_range=full:flags=lanczos,format=rgb48le,scale=2732:1537:flags=lanczos', '-vsync', '0', '-frames:v', '12', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', str(ref)], str(d / 'ff4.log'))
        print('[ffmpeg]', name, 's=%.1f' % (time.time() - t0), 'Ffree', round(shutil.disk_usage('F:/').free / 1e9, 2), flush=True)
        try: p3(['developer', 'dvt', 'pkill', 'SpatialExport', '--udid', UDID, '--remotepairing'], 60)
        except Exception: pass
        time.sleep(1)
        rc = push(yuv, 'Documents/A64Stream60.yuv', 300); assert rc == 0, 'push failed'
        for rem in ('Documents/a64_export_done.json', 'Documents/a64_export_progress.json', 'Documents/spatial_base_rgb10_60.bin'):
            try: p3(['apps', 'rm', BID, rem, '--mobdev2-host', HOST], 60)
            except Exception: pass
        launch_t = time.time(); rl = p3(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
        print('[launch export]', name, ((rl.stdout or '') + (rl.stderr or '')).strip().splitlines()[-1:], flush=True)
        done = None
        for w in range(90):
            time.sleep(2); p = RAW / ('done_%s.json' % name)
            if pull('Documents/a64_export_done.json', p, 45):
                try:
                    dd = json.loads(p.read_text(encoding='utf-8', errors='replace'))
                    if dd.get('done') and dd.get('t', 0) > launch_t - 1: done = dd; break
                except Exception: pass
        print('[done]', name, json.dumps({k: done.get(k) for k in ('ok', 'frame_count', 'bytes')} if done else None), 'selftest=' + str(bool(done and done.get('channel_selftest', {}).get('passed'))), flush=True)
        assert done and done.get('ok') and done.get('frame_count') == 12 and done.get('bytes') == 201556032 and done.get('channel_selftest', {}).get('passed'), 'export failed'
        outbin = d / 'spatial_base_rgb10_60.bin'
        assert pull('Documents/spatial_base_rgb10_60.bin', outbin, 240) and outbin.stat().st_size == 201556032, 'pull spatial failed'
        (d / 'export_meta.json').write_text(json.dumps(done, indent=1), encoding='utf-8')
        if kind == 'blind':
            wp = '/mnt/f/a64data/tmp_regen/' + name; matwsl = '/mnt/e/pxplay/work/a64_materialized_blind/' + name; split = 'blind_holdout'
        else:
            wp = '/mnt/f/a64data/tmp_regen/' + name; matwsl = '/mnt/e/pxplay/work/a64_materialized/' + name; split = 'train_expansion'
        cmd = ['wsl', '-d', 'Ubuntu-A64', '-u', 'root', '-e', 'bash', '-lc',
               "cd /mnt/e/pxplay/work/pylux-repo && /root/venvs/a64/bin/python tools/A64Train/a648_pipeline.py --data-root %s --repo-root /mnt/e/pxplay/work/pylux-repo --out-root /mnt/f/a64data/pipeline_runs --frames 12 --clip-id %s --split %s --source-start %d --materialize-dir %s" % (wp, name, split, start, matwsl)]
        pr = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=900)
        (OUT / ('a64_21_%s.log' % name)).write_text((pr.stdout or '') + (pr.stderr or ''), encoding='utf-8')
        okp = 'PASS True frames 12' in (pr.stdout or '')
        stats_line = [l for l in (pr.stdout or '').splitlines() if l.startswith('STATS ')]
        outdir_line = [l for l in (pr.stdout or '').splitlines() if l.startswith('OUTDIR ')]
        print('[pipeline]', name, 'ok=' + str(okp), (stats_line[-1][:230] if stats_line else ''), (outdir_line[-1] if outdir_line else ''), flush=True)
        res['clips'].append({'name': name, 'start': start, 'kind': kind, 'pipeline_pass': okp, 'outdir': outdir_line[-1].replace('OUTDIR ', '') if outdir_line else None,
                             'stats': (stats_line[-1][6:] if stats_line else None)})
        assert okp, 'pipeline failed for ' + name
        shutil.rmtree(d, ignore_errors=True)
        print('[cleanup]', name, 'E free GB', round(shutil.disk_usage('E:/').free / 1e9, 2), 'F free GB', round(shutil.disk_usage('F:/').free / 1e9, 2), flush=True)
finally:
    res['playnation_restored'] = restore_playnation()
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'a64_21_expand.json').write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
    print('A64_21_EXPAND_DONE', res.get('playnation_restored'), len(res.get('clips', [])), flush=True)
