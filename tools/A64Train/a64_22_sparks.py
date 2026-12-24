# -*- coding: utf-8 -*-
"""A64.21a: erste unabhaengige neue Quelle (Netflix Sparks HDR10 2020/PQ, 12 Frames 6000..6011)
-> Stream/Referenz erzeugen, M1-SpatialExport, korrigierte A64.20c-Pipeline, Materialisierung.
Danach PlayNation 6572 wiederherstellen."""
import os, sys, time, json, subprocess, shutil
from pathlib import Path
RAW = Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_22'); RAW.mkdir(parents=True, exist_ok=True)
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
TMP = Path(r'F:\a64data\tmp_regen\netflix_sparks_6000'); TMP.mkdir(parents=True, exist_ok=True)
SRC = Path(r'F:\a64data\raw\new_sources\netflix_sparks\hdr10_tiff')
MATNEW = WORK / 'a64_materialized_new'
FF = r'C:\Users\Tt89\AppData\Local\ffmpegio\ffmpeg-downloader\ffmpeg\bin\ffmpeg.exe'
UDID = '00008103-000871D2020B001E'; BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
CLIP = 'netflix_sparks_6000'; START = 6000

def p3(c, t=90):
    return subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + c, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t, env=env)
def pull(remote, local, t=240):
    local = Path(local)
    if local.exists(): local.unlink()
    try: p3(['apps', 'pull', BID, remote, str(local), '--mobdev2-host', HOST], t)
    except Exception: pass
    return local.exists() and local.stat().st_size > 0
def wake_device():
    try:
        rx = int(round(800 / 2048.0 * 65535.0)); ry = int(round((2732.0 - 300) / 2732.0 * 65535.0))
        subprocess.run([sys.executable, '-m', 'pymobiledevice3', 'developer', 'core-device', 'universal-hid-service', 'session', '--udid', UDID, '--remotepairing'], input='tap %d %d\nsleep 1\n' % (rx, ry), capture_output=True, text=True, timeout=40, env=env)
    except Exception: pass
def push(local, remote, t=300):
    for a in range(4):
        try:
            r = p3(['apps', 'push', BID, str(local), remote, '--mobdev2-host', HOST], t)
            if r.returncode == 0: return 0
            print('[push try %d rc=%s] %s' % (a + 1, r.returncode, ((r.stderr or '') + (r.stdout or '')).strip()[-160:].replace('\n', ' ')), flush=True)
        except Exception as e: print('[push try %d exc] %s' % (a + 1, type(e).__name__), flush=True)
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
def run_ff(cmd, logfn, timeout=600):
    r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if r.returncode != 0:
        Path(logfn).write_bytes(r.stderr[-4000:]); raise RuntimeError('ffmpeg failed: %s' % r.stderr[-400:])

res = {'clip': CLIP, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
try:
    # 1) Stream: RGB16 PQ2020 -> crop 16:9 -> 1080p yuv420p10le limited BT.2020 PQ -> HEVC 8.96M -> decode
    pat = str(SRC / 'SPARKS_HDR10_4K_2020_PQ_1000nits_%05d.tif')
    src12 = TMP / 'src12.yuv'; hevc = TMP / 'holdout12.hevc'; yuv = TMP / 'stream60_comp.yuv'; ref = TMP / 'ref2732_60.rgb'
    run_ff([FF, '-y', '-v', 'error', '-framerate', '25', '-start_number', str(START), '-i', pat, '-frames:v', '12',
            '-vf', 'crop=3840:2160:128:0,scale=1920:1080:flags=lanczos:in_range=full:out_range=limited:out_color_matrix=bt2020,format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=limited',
            '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(src12)], TMP / 'ff1.log')
    run_ff([FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', '1920x1080', '-r', '25',
            '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc', '-color_range', 'tv', '-i', str(src12),
            '-frames:v', '12', '-c:v', 'libx265', '-preset', 'medium', '-b:v', '8960k',
            '-x265-params', 'keyint=1850:min-keyint=1850:bframes=4:b-adapt=2:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:log-level=error',
            '-pix_fmt', 'yuv420p10le', str(hevc)], TMP / 'ff2.log')
    run_ff([FF, '-y', '-v', 'error', '-i', str(hevc), '-frames:v', '12', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(yuv)], TMP / 'ff3.log')
    # 2) Referenz: RGB48 PQ2020 -> crop -> 2732x1537 Lanczos
    run_ff([FF, '-y', '-v', 'error', '-framerate', '25', '-start_number', str(START), '-i', pat, '-frames:v', '12',
            '-vf', 'crop=3840:2160:128:0,scale=2732:1537:flags=lanczos,format=rgb48le', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', str(ref)], TMP / 'ff4.log')
    print('[ffmpeg] sizes src=%d yuv=%d ref=%d' % (src12.stat().st_size, yuv.stat().st_size, ref.stat().st_size), flush=True)
    src12.unlink()
    # 3) SpatialExport auf M1
    signed = WORK / 'out' / 'SpatialExport-signed.ipa'; unsigned = WORK / 'out' / 'SpatialExport-unsigned.ipa'
    rz = subprocess.run([r'E:\playnation\zsign\zsign.exe', '-k', r'E:\playnation\signing.p12', '-p', 'playnation', '-m', r'E:\playnation\profiles\playnation.mobileprovision', '-b', BID, '-o', str(signed), str(unsigned)], capture_output=True, text=True)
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
    assert installed, 'SpatialExport install failed'
    try: p3(['developer', 'dvt', 'pkill', 'SpatialExport', '--udid', UDID, '--remotepairing'], 60)
    except Exception: pass
    time.sleep(1)
    rc = push(yuv, 'Documents/A64Stream60.yuv', 300); assert rc == 0, 'push failed'
    for rem in ('Documents/a64_export_done.json', 'Documents/a64_export_progress.json', 'Documents/spatial_base_rgb10_60.bin'):
        try: p3(['apps', 'rm', BID, rem, '--mobdev2-host', HOST], 60)
        except Exception: pass
    launch_t = time.time(); rl = p3(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
    print('[launch export]', ((rl.stdout or '') + (rl.stderr or '')).strip().splitlines()[-1:], flush=True)
    done = None
    for w in range(90):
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
    # 4) Pipeline (A64.20c)
    wp = '/mnt/f/a64data/tmp_regen/netflix_sparks_6000'; matwsl = '/mnt/e/pxplay/work/a64_materialized_new/' + CLIP
    cmd = ['wsl', '-d', 'Ubuntu-A64', '-u', 'root', '-e', 'bash', '-lc',
           "cd /mnt/e/pxplay/work/pylux-repo && /root/venvs/a64/bin/python tools/A64Train/a648_pipeline.py --data-root %s --repo-root /mnt/e/pxplay/work/pylux-repo --out-root /mnt/f/a64data/pipeline_runs --frames 12 --clip-id %s --split new_source_holdout --source-start %d --materialize-dir %s" % (wp, CLIP, START, matwsl)]
    pr = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=900)
    (OUT / ('a64_22_%s.log' % CLIP)).write_text((pr.stdout or '') + (pr.stderr or ''), encoding='utf-8')
    print('[pipeline]', (pr.stdout or '')[-1200:], flush=True)
    res['pipeline_pass'] = 'PASS True frames 12' in (pr.stdout or '')
    res['done'] = {k: done.get(k) for k in ('ok', 'frame_count', 'bytes', 'device', 'config')}
finally:
    restore_playnation()
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'a64_22_sparks_run.json').write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
    print('A64_22_SPARKS_DONE', res.get('pipeline_pass'), flush=True)
