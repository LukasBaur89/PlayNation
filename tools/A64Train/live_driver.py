import subprocess, json, sys, time, os
from pathlib import Path
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
# list of (ref_name, start_frame, fps_str, clip_id)
CLIPS = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else r'E:\pxplay\work\live_clips_plan.json').read_text(encoding='utf-8'))
def run(cmd, t=1500):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout or '')[-1500:], (r.stderr or '')[-800:]
for c in CLIPS:
    name, start, fps, clip = c['name'], int(c['start']), c['fps'], c['clip']
    rgb = r'D:\a64data\tmp_regen\live_%s.rgb' % name
    print('=== CLIP', clip, 'name', name, 'start', start, 'fps', fps, flush=True)
    res_json = OUT / ('a64_22_%s_run.json' % ('live_' + name))
    if res_json.exists():
        try:
            old = json.loads(res_json.read_text(encoding='utf-8'))
            if old.get('pipeline_pass') is True: print('already PASS', clip, flush=True); continue
        except Exception: pass
    if not Path(rgb).exists() or Path(rgb).stat().st_size != 12 * 3840 * 2160 * 6:
        rc, so, se = run(['wsl', '-d', 'Ubuntu-A64', '-u', 'root', '-e', 'bash', '-lc', '/root/venvs/a64/bin/python /mnt/e/pxplay/work/live_extract_clip.py %s %d %s' % (name, start, fps)], 900)
        print('extract rc', rc, so[-300:], se[-200:], flush=True)
        if rc != 0 or not Path(rgb).exists(): print('EXTRACT_FAILED', clip, flush=True); continue
    cmd = [sys.executable, '-u', str(WORK / 'a64_22_materialize.py'), '--name', 'live_' + name, '--clip', clip, '--src', rgb, '--inw', '3840', '--inh', '2160', '--fps', fps, '--start', str(start), '--tmp-root', r'D:\a64data\tmp_regen', '--mat-root', r'D:\a64data\materialized_new']
    logf = OUT / ('a64_22_%s.log' % ('live_' + name))
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
        tail = ((r.stdout or '') + (r.stderr or ''))[-2500:]
        logf.write_text((r.stdout or '') + (r.stderr or ''), encoding='utf-8')
        print('mat rc', r.returncode, 'dur %.0fs' % (time.time() - t0), tail[-600:].replace('\n', ' | '), flush=True)
    except Exception as e:
        print('MAT_EXC', clip, type(e).__name__, flush=True)
    # device check/restore
    rc, so, se = run([sys.executable, str(WORK / 'pn_state_mob.py')], 60)
    if '"6572"' not in so:
        print('device not 6572 after', clip, '- restoring', so[-200:], flush=True)
        run([sys.executable, str(WORK / 'restore_now.py')], 300)
        rc, so, se = run([sys.executable, str(WORK / 'pn_state_mob.py')], 60)
        print('after manual restore:', so[-200:], flush=True)
    try:
        rj = json.loads(res_json.read_text(encoding='utf-8'))
        print('RESULT', clip, 'pass=', rj.get('pipeline_pass'), flush=True)
    except Exception as e: print('NO RESULT JSON', clip, e, flush=True)
print('LIVE_DRIVER_DONE', flush=True)
