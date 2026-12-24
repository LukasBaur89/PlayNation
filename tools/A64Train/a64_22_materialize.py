# -*- coding: utf-8 -*-
"""A64.21b: generische Materialisierung einer neuen 16:9-Quelle (RGB48 BT.2020/PQ bereits vorbereitet).
Stream: RGB48 -> [crop] -> 1080p yuv420p10le limited BT.2020/PQ -> HEVC 8.96M -> Decode.
Referenz: RGB48 -> [crop] -> 2732x1537 Lanczos. M1-SpatialExport, A64.20c-Pipeline, PlayNation 6572 Restore.
"""
import os, sys, time, json, subprocess, argparse, shutil
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True); ap.add_argument('--clip', required=True)
ap.add_argument('--src', required=True); ap.add_argument('--inw', type=int, required=True); ap.add_argument('--inh', type=int, required=True)
ap.add_argument('--crop', default=''); ap.add_argument('--fps', default='60000/1001'); ap.add_argument('--start', type=int, default=0)
ap.add_argument('--keep-src', action='store_true')
ap.add_argument('--tmp-root', default=r'F:\a64data\tmp_regen'); ap.add_argument('--mat-root', default=r'E:\pxplay\work\a64_materialized_new')
a = ap.parse_args()
RAW = Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_22'); RAW.mkdir(parents=True, exist_ok=True)
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
TMP = Path(a.tmp_root) / ('mat_' + a.clip); TMP.mkdir(parents=True, exist_ok=True)
SRC = Path(a.src)
def wslpath(p):
    p = str(p).replace('\\', '/')
    if len(p) > 1 and p[1] == ':': return '/mnt/' + p[0].lower() + p[2:]
    return p
FF = r'C:\Users\Tt89\AppData\Local\ffmpegio\ffmpeg-downloader\ffmpeg\bin\ffmpeg.exe'
UDID = '00008103-000871D2020B001E'; BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
CLIP = a.clip; START = a.start

def p3(c, t=90):
    return subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + c, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t, env=env)
def wake_unlock():
    try:
        script = 'tap 32768 32768\nsleep 1\ndrag 32768 64000 32768 20000 10 0.3\nsleep 0.5\n'
        subprocess.run([sys.executable, '-m', 'pymobiledevice3', 'developer', 'core-device', 'universal-hid-service', 'session', '--udid', UDID, '--remotepairing'], input=script, capture_output=True, text=True, timeout=40, env=env)
    except Exception as e:
        print('[wake err]', type(e).__name__, flush=True)
def pull(remote, local, t=240):
    local = Path(local)
    if local.exists(): local.unlink()
    try: p3(['apps', 'pull', BID, remote, str(local), '--mobdev2-host', HOST], t)
    except Exception: pass
    return local.exists() and local.stat().st_size > 0
def push(local, remote, t=300):
    for at in range(4):
        try:
            r = p3(['apps', 'push', BID, str(local), remote, '--mobdev2-host', HOST], t)
            if r.returncode == 0: return 0
            print('[push try %d rc=%s] %s' % (at + 1, r.returncode, ((r.stderr or '') + (r.stdout or '')).strip()[-160:].replace('\n', ' ')), flush=True)
        except Exception as e: print('[push try %d exc] %s' % (at + 1, type(e).__name__), flush=True)
        time.sleep(2); wake_unlock()
    return -1
def restore_playnation():
    for nm in ('SpatialExport', 'PlayNation'):
        try: p3(['developer', 'dvt', 'pkill', nm, '--udid', UDID, '--remotepairing'], 60)
        except Exception: pass
    time.sleep(1); ok = False
    for at in range(6):
        wake_unlock(); time.sleep(1)
        try:
            r = p3(['apps', 'install', str(WORK / 'out' / 'PlayNation-6572-signed.ipa'), '--mobdev2-host', HOST], 45)
            print('[restore 6572]', at + 1, r.returncode, ((r.stderr or '') + (r.stdout or '')).strip()[-120:].replace('\n', ' '), flush=True)
            if r.returncode == 0: ok = True; break
        except Exception as e: print('[restore timeout]', at + 1, type(e).__name__, flush=True)
        time.sleep(2)
    if ok:
        time.sleep(2)
        try:
            r = p3(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
            print('[relaunch 6572]', ((r.stdout or '') + (r.stderr or '')).strip().splitlines()[-1:], flush=True)
        except Exception as e: print('[relaunch err]', e, flush=True)
    return ok
def run_ff(cmd, logfn, timeout=900):
    r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if r.returncode != 0:
        Path(logfn).write_bytes(r.stderr[-4000:]); raise RuntimeError('ffmpeg failed: %s' % r.stderr[-400:])

res = {'clip': CLIP, 'source': a.name, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
ok = False
try:
    assert SRC.exists(), SRC
    src10 = TMP / 'src10.yuv'; hevc = TMP / 'holdout12.hevc'; yuv = TMP / 'stream60_comp.yuv'; ref = TMP / 'ref2732_60.rgb'
    crop = ('crop=%s,' % a.crop) if a.crop else ''
    run_ff([FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', '%dx%d' % (a.inw, a.inh), '-r', a.fps,
            '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'rgb', '-i', str(SRC), '-frames:v', '12',
            '-vf', crop + 'scale=1920:1080:flags=lanczos:in_range=full:out_range=limited:out_color_matrix=bt2020,format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=limited',
            '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(src10)], TMP / 'ff1.log')
    # HEVC-Ziel ~8,96 Mbit/s: x265-ABR versagt bei 12-Frame-Clips @59.94/120 (nur ~18 KB, Motion eingefroren).
    # Daher CRF-Suche (gleiche GOP-Parameter) bis Zielgroesse = bitrate*12/fps/8 Bytes.
    from fractions import Fraction
    fr = Fraction(a.fps); fps_v = float(fr); target_bytes = int(8960000 * 12 / fps_v / 8)
    def enc(crf):
        cmd = [FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', '1920x1080', '-r', a.fps,
               '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc', '-color_range', 'tv', '-i', str(src10),
               '-frames:v', '12', '-c:v', 'libx265', '-preset', 'medium', '-crf', '%.2f' % crf,
               '-x265-params', 'keyint=1850:min-keyint=1850:bframes=4:b-adapt=2:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:log-level=error',
               '-pix_fmt', 'yuv420p10le', str(hevc)]
        run_ff(cmd, TMP / 'ff2.log')
        return hevc.stat().st_size
    lo, hi = 8.0, 26.0; best = None
    for it in range(8):
        mid = round((lo + hi) / 2, 2); szb = enc(mid)
        if best is None or abs(szb - target_bytes) < abs(best[1] - target_bytes): best = (mid, szb)
        print('[crf-search] it=%d crf=%.2f bytes=%d target=%d' % (it + 1, mid, szb, target_bytes), flush=True)
        if szb > target_bytes: lo = mid
        else: hi = mid
    enc(best[0]); szb = hevc.stat().st_size
    print('[hevc] final crf=%.2f bytes=%d (%.1f kbps) target=%.1f kbps' % (best[0], szb, szb * 8 * fps_v / 12 / 1000, 8960), flush=True)
    res['hevc'] = {'crf': best[0], 'bytes': szb, 'kbps': round(szb * 8 * fps_v / 12 / 1000, 1), 'target_bytes': target_bytes, 'mode': 'crf_search_target_bitrate'}
    run_ff([FF, '-y', '-v', 'error', '-i', str(hevc), '-frames:v', '12', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(yuv)], TMP / 'ff3.log')
    run_ff([FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', '%dx%d' % (a.inw, a.inh), '-r', a.fps,
            '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'rgb', '-i', str(SRC), '-frames:v', '12',
            '-vf', crop + 'scale=2732:1537:flags=lanczos,format=rgb48le', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', str(ref)], TMP / 'ff4.log')
    print('[ffmpeg] sizes src=%d yuv=%d ref=%d' % (src10.stat().st_size, yuv.stat().st_size, ref.stat().st_size), flush=True)
    src10.unlink()
    signed = WORK / 'out' / 'SpatialExport-signed.ipa'; unsigned = WORK / 'out' / 'SpatialExport-unsigned.ipa'
    rz = subprocess.run([r'E:\playnation\zsign\zsign.exe', '-k', r'E:\playnation\signing.p12', '-p', 'playnation', '-m', r'E:\playnation\profiles\playnation.mobileprovision', '-b', BID, '-o', str(signed), str(unsigned)], capture_output=True, text=True)
    print('[zsign]', rz.returncode, flush=True)
    wake_unlock(); time.sleep(1)
    try: p3(['developer', 'dvt', 'pkill', 'PlayNation', '--udid', UDID, '--remotepairing'], 60)
    except Exception: pass
    time.sleep(2); installed = False
    for at in range(4):
        try:
            ri = p3(['apps', 'install', str(signed), '--mobdev2-host', HOST], 90); print('[install SpatialExport]', at + 1, ri.returncode, flush=True)
            if ri.returncode == 0: installed = True; break
        except Exception as e:
            print('[install export timeout]', at + 1, type(e).__name__, flush=True); wake_unlock()
        time.sleep(2); wake_unlock()
    assert installed, 'SpatialExport install failed'
    try: p3(['developer', 'dvt', 'pkill', 'SpatialExport', '--udid', UDID, '--remotepairing'], 60)
    except Exception: pass
    time.sleep(1)
    rc = push(yuv, 'Documents/A64Stream60.yuv', 300); assert rc == 0, 'push failed'
    for rem in ('Documents/a64_export_done.json', 'Documents/a64_export_progress.json', 'Documents/spatial_base_rgb10_60.bin'):
        try: p3(['apps', 'rm', BID, rem, '--mobdev2-host', HOST], 60)
        except Exception: pass
    launch_ok = False
    for la in range(4):
        wake_unlock(); time.sleep(1)
        launch_t = time.time(); rl = p3(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
        lout = ((rl.stdout or '') + (rl.stderr or '')).strip()
        print('[launch export try %d]' % (la + 1), lout.splitlines()[-1:], flush=True)
        if 'Process launched' in lout: launch_ok = True; break
        time.sleep(2)
    assert launch_ok, 'SpatialExport launch failed'
    done = None
    for w in range(120):
        time.sleep(2); p = RAW / 'done.json'
        if pull('Documents/a64_export_done.json', p, 45):
            try:
                dd = json.loads(p.read_text(encoding='utf-8', errors='replace'))
                if dd.get('done') and dd.get('t', 0) > launch_t - 1: done = dd; break
            except Exception: pass
    print('[done]', json.dumps({k: done.get(k) for k in ('ok', 'frame_count', 'bytes')} if done else None), 'selftest=' + str(bool(done and done.get('channel_selftest', {}).get('passed'))), flush=True)
    assert done and done.get('ok') and done.get('frame_count') == 12 and done.get('bytes') == 201556032 and done.get('channel_selftest', {}).get('passed'), 'export failed'
    outbin = TMP / 'spatial_base_rgb10_60.bin'
    assert pull('Documents/spatial_base_rgb10_60.bin', outbin, 240) and outbin.stat().st_size == 201556032, 'pull spatial failed'
    (TMP / 'export_meta.json').write_text(json.dumps(done, indent=1), encoding='utf-8')
    wp = wslpath(TMP); matwsl = wslpath(Path(a.mat_root) / CLIP)
    cmd = ['wsl', '-d', 'Ubuntu-A64', '-u', 'root', '-e', 'bash', '-lc',
           "cd /mnt/e/pxplay/work/pylux-repo && /root/venvs/a64/bin/python tools/A64Train/a648_pipeline.py --data-root %s --repo-root /mnt/e/pxplay/work/pylux-repo --out-root /mnt/f/a64data/pipeline_runs --frames 12 --clip-id %s --split new_source_holdout --source-start %d --materialize-dir %s" % (wp, CLIP, START, matwsl)]
    pr = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=900)
    (OUT / ('a64_22_%s.log' % CLIP)).write_text((pr.stdout or '') + (pr.stderr or ''), encoding='utf-8')
    print('[pipeline]', (pr.stdout or '')[-1600:], flush=True)
    res['pipeline_pass'] = 'PASS True frames 12' in (pr.stdout or '')
    res['done'] = {k: done.get(k) for k in ('ok', 'frame_count', 'bytes', 'device', 'config')}
    ok = bool(res.get('pipeline_pass'))
finally:
    restore_playnation()
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / ('a64_22_%s_run.json' % a.name)).write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
    if ok:
        try:
            dc = json.loads((TMP / 'export_meta.json').read_text(encoding='utf-8'))
            import re
            m = re.search(r'a648_\d+_\d+', open(OUT / ('a64_22_%s.log' % CLIP), encoding='utf-8').read().split('OUTDIR ')[-1])
            if m:
                sub = WORK / 'pylux-repo' / 'tools' / 'A64Train' / 'a64_20c_runs' / m.group(0); sub.mkdir(parents=True, exist_ok=True)
                for fn in ('manifest.json', 'config.json', 'validation_report.json', 'SHA256SUMS'):
                    s = Path(r'F:\a64data\pipeline_runs') / m.group(0) / fn
                    if s.exists(): shutil.copy2(s, sub / fn)
                print('[copied run]', m.group(0), flush=True)
        except Exception as e: print('[copy run err]', e, flush=True)
        shutil.rmtree(TMP, ignore_errors=True)
        if not a.keep_src:
            try: SRC.unlink()
            except Exception: pass
    print('A64_22_' + a.name.upper() + '_DONE', res.get('pipeline_pass'), flush=True)
