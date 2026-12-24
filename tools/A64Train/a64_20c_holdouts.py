# -*- coding: utf-8 -*-
"""A64.20c: Holdout-Clips (9) mit korrigierter Pipeline neu materialisieren.
Spatial-Basis erneut auf M1 via SpatialExport exportieren, Stream/Referenz deterministisch aus DVB-TS,
dann a648_pipeline.py (A64.20c, korrigierte Normalisierung) -> E:\\pxplay\\work\\a64_materialized\\<clip>.
Temporaere Rohdaten liegen auf E (F bleibt >=4 GB frei) und werden je Clip geloescht.
Danach PlayNation 6572 wiederherstellen. Kein Training/Shipping."""
import os, sys, time, json, subprocess, shutil, hashlib
from pathlib import Path
RAW = Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_20c'); RAW.mkdir(parents=True, exist_ok=True)
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
TMPROOT = WORK / 'a64_regen_tmp'; TMPROOT.mkdir(parents=True, exist_ok=True)
MAT = WORK / 'a64_materialized'
TS = Path(r'F:\a64data\raw\dvb\DVB_2160p50_HDR_with_2094-10_DM.ts')
FF = r'C:\Users\Tt89\AppData\Local\ffmpegio\ffmpeg-downloader\ffmpeg\bin\ffmpeg.exe'
UDID = '00008103-000871D2020B001E'; BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
CLIPS = [('dvb_holdout12', 2500), ('dvb_holdoutA', 1700), ('dvb_holdoutB', 2000), ('dvb_holdoutC', 2900),
         ('dvb_holdoutE', 1600), ('dvb_holdoutF', 1650), ('dvb_holdoutG', 1750), ('dvb_holdoutH', 1900), ('dvb_holdoutI', 2100)]
if len(sys.argv) > 1:
    ONLY = set(sys.argv[1:])
    CLIPS = [c for c in CLIPS if c[0] in ONLY]
print('[clips]', CLIPS, flush=True)

def p3(c, t=90):
    return subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + c, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t, env=env)
def pull(remote, local, t=180):
    local = Path(local)
    if local.exists(): local.unlink()
    try: p3(['apps', 'pull', BID, remote, str(local), '--mobdev2-host', HOST], t)
    except Exception: pass
    return local.exists() and local.stat().st_size > 0
def push(local, remote, t=300):
    for a in range(4):
        try:
            r = p3(['apps', 'push', BID, str(local), remote, '--mobdev2-host', HOST], t)
            if r.returncode == 0: return 0
            print('[push try %d rc=%s] %s' % (a + 1, r.returncode, ((r.stderr or '') + (r.stdout or '')).strip()[-160:].replace('\n', ' ')), flush=True)
        except Exception as e:
            print('[push try %d exc] %s' % (a + 1, type(e).__name__), flush=True)
        time.sleep(3)
        wake_device()
    return -1
def wake_device():
    try:
        px, py = 300, 800
        rx = int(round(py / 2048.0 * 65535.0)); ry = int(round((2732.0 - px) / 2732.0 * 65535.0))
        subprocess.run([sys.executable, '-m', 'pymobiledevice3', 'developer', 'core-device', 'universal-hid-service', 'session', '--udid', UDID, '--remotepairing'], input='tap %d %d\nsleep 1\n' % (rx, ry), capture_output=True, text=True, timeout=40, env=env)
    except Exception:
        pass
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
        Path(logfn).write_bytes(r.stderr[-4000:])
        raise RuntimeError('ffmpeg failed: %s' % r.stderr[-300:])

res = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'clips': []}
_prev = OUT / 'a64_20c_holdouts.json'
if _prev.exists():
    try:
        _old = json.loads(_prev.read_text(encoding='utf-8'))
        done_names = {c['name'] for c in _old.get('clips', []) if c.get('pipeline_pass')}
        res['clips'] = [c for c in _old.get('clips', []) if c.get('pipeline_pass') and c.get('name') not in {x[0] for x in CLIPS}]
        res['previous_done'] = sorted(done_names)
    except Exception:
        pass
try:
    signed = WORK / 'out' / 'SpatialExport-signed.ipa'; unsigned = WORK / 'out' / 'SpatialExport-unsigned.ipa'
    rz = subprocess.run([r'E:\playnation\zsign\zsign.exe', '-k', r'E:\playnation\signing.p12', '-p', 'playnation', '-m',
                         r'E:\playnation\profiles\playnation.mobileprovision', '-b', BID, '-o', str(signed), str(unsigned)],
                        capture_output=True, text=True)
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
    for name, start in CLIPS:
        end = start + 11
        d = TMPROOT / name
        if d.exists(): shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
        print('=== CLIP', name, start, end, flush=True)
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
        print('[ffmpeg]', name, 's=%.1f' % (time.time() - t0), 'yuv=%d ref=%d' % (yuv.stat().st_size, ref.stat().st_size), flush=True)
        # SpatialExport auf M1
        try: p3(['developer', 'dvt', 'pkill', 'SpatialExport', '--udid', UDID, '--remotepairing'], 60)
        except Exception: pass
        time.sleep(1)
        rc = push(yuv, 'Documents/A64Stream60.yuv', 180); assert rc == 0, 'push failed'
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
        # korrigierte Pipeline (A64.20c)
        wp = '/mnt/e/pxplay/work/a64_regen_tmp/' + name
        cmd = ['wsl', '-d', 'Ubuntu-A64', '-u', 'root', '-e', 'bash', '-lc',
               "cd /mnt/e/pxplay/work/pylux-repo && /root/venvs/a64/bin/python tools/A64Train/a648_pipeline.py --data-root %s --repo-root /mnt/e/pxplay/work/pylux-repo --out-root /mnt/f/a64data/pipeline_runs --frames 12 --clip-id %s --split holdout --source-start %d --materialize-dir /mnt/e/pxplay/work/a64_materialized/%s" % (wp, name, start, name)]
        pr = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=900)
        (OUT / ('a64_20c_%s.log' % name)).write_text((pr.stdout or '') + (pr.stderr or ''), encoding='utf-8')
        okp = 'PASS True frames 12' in (pr.stdout or '')
        stats_line = [l for l in (pr.stdout or '').splitlines() if l.startswith('STATS ')]
        outdir_line = [l for l in (pr.stdout or '').splitlines() if l.startswith('OUTDIR ')]
        print('[pipeline]', name, 'ok=' + str(okp), (stats_line[-1][:260] if stats_line else ''), (outdir_line[-1] if outdir_line else ''), flush=True)
        res['clips'].append({'name': name, 'start': start, 'pipeline_pass': okp, 'outdir': outdir_line[-1].replace('OUTDIR ', '') if outdir_line else None,
                             'stats': (stats_line[-1][6:] if stats_line else None)})
        assert okp, 'pipeline failed for ' + name
        shutil.rmtree(d, ignore_errors=True)
        print('[cleanup]', name, 'E free GB', round(shutil.disk_usage('E:/').free / 1e9, 2), 'F free GB', round(shutil.disk_usage('F:/').free / 1e9, 2), flush=True)
        pl = Path(r'F:\a64data\pairs') / name / 'export_meta.json'
        pl.write_text(json.dumps(done, indent=1), encoding='utf-8')
finally:
    res['playnation_restored'] = restore_playnation()
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'a64_20c_holdouts.json').write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
    print('A64_20C_HOLDOUTS_DONE', res.get('playnation_restored'), len(res.get('clips', [])), flush=True)
