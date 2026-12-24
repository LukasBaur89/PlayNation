import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path('/mnt/f/a64data/iq005_remote')
RAW_KEEP = Path('/mnt/d/a64data/iq005_remote_raw')
FF = '/usr/bin/ffmpeg'
SCENES = sys.argv[1:] if len(sys.argv) > 1 else [p.name for p in ROOT.iterdir() if p.is_dir()]

def make_mp4(frames_dir, meta_frames, out_mp4, hh, y0):
    # build concat list with durations from logged timestamps (fallback 6s)
    lines = []
    ts = [m.get('t_log') for m in meta_frames]
    for i, m in enumerate(meta_frames):
        dur = 6.0
        if i + 1 < len(ts) and ts[i] is not None and ts[i + 1] is not None:
            dur = max(0.5, ts[i + 1] - ts[i])
        lines.append("file '%s'" % (frames_dir / ('frame_%02d.jpg' % i)).as_posix())
        lines.append('duration %.3f' % dur)
    lines.append("file '%s'" % (frames_dir / ('frame_%02d.jpg' % (len(meta_frames) - 1))).as_posix())
    lst = frames_dir.parent / 'concat.txt'
    lst.write_text('\n'.join(lines) + '\n')
    subprocess.run([FF, '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(lst), '-vf', 'scale=1366:768:flags=lanczos,format=yuv420p',
                    '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-movflags', '+faststart', str(out_mp4)], check=True)
    lst.unlink(missing_ok=True)

def process(scene):
    d = ROOT / scene
    scr = d / 'screens'
    src_files = sorted(scr.glob('raw_*.png')) if scr.exists() else []
    moved_dir = RAW_KEEP / scene
    moved_files = sorted(moved_dir.glob('raw_*.png')) if moved_dir.exists() else []
    files = src_files if src_files else moved_files
    log = json.loads((d / 'screen_capture_log.json').read_text()) if (d / 'screen_capture_log.json').exists() else []
    if not files:
        pngs = sorted(d.glob('*.png'))
        if pngs:
            im = Image.open(pngs[0]).convert('RGB'); a = np.array(im)
            rows = a.mean(axis=(1, 2)); nz = np.where(rows > 1.0)[0]
            y0 = int(nz.min()); h = int(nz.max() - y0 + 1)
            crop = a[y0:y0 + h]
            Image.fromarray(crop).save(d / 'frame_00_videoarea.png')
            Image.fromarray(crop).resize((1366, 768)).save(d / 'preview_00.jpg', quality=90)
            meta = {'scene': scene, 'mode': 'single_screenshot', 'screen_size': list(im.size), 'video_area': {'y0': y0, 'height': h, 'width': int(a.shape[1])},
                    'notes': 'single screenshot only (scene window too short for sequence); Control Center overlay visible on right side of this frame',
                    'files': [p.name for p in pngs]}
            (d / 'metadata.json').write_text(json.dumps(meta, indent=1))
            print('SINGLE', scene, meta['video_area'], flush=True)
        return
    frames_dir = d / 'frames'; frames_dir.mkdir(exist_ok=True)
    arrs = []; meta_frames = []
    y0 = None; hh = None; screen_size = None
    for i, f in enumerate(files):
        a = np.array(Image.open(f).convert('RGB'))
        if screen_size is None: screen_size = [int(a.shape[1]), int(a.shape[0])]
        if y0 is None:
            rows = a.mean(axis=(1, 2)); nz = np.where(rows > 1.0)[0]
            y0 = int(nz.min()); hh = int(nz.max() - y0 + 1)
        crop = a[y0:y0 + hh]
        Image.fromarray(crop).save(frames_dir / ('frame_%02d.jpg' % i), quality=95)
        meta_frames.append({'i': i, 'raw': f.name, 't_log': log[i]['t'] if i < len(log) else None})
        arrs.append(crop)
    diffs = [float(np.abs(arrs[i].astype(np.float32) - arrs[i - 1].astype(np.float32)).mean()) for i in range(1, len(arrs))]
    first_last = float(np.abs(arrs[-1].astype(np.float32) - arrs[0].astype(np.float32)).mean())
    for idx, tag in [(0, 'first'), (len(arrs) // 2, 'mid'), (len(arrs) - 1, 'last')]:
        Image.fromarray(arrs[idx]).resize((1366, 768)).save(d / f'preview_{tag}.jpg', quality=90)
    mp4 = d / f'{scene}_remote_frames_{len(arrs)}.mp4'
    make_mp4(frames_dir, meta_frames, mp4, hh, y0)
    # move raw PNGs from F to D
    if src_files:
        dst_raw = moved_dir; dst_raw.mkdir(parents=True, exist_ok=True)
        for f in src_files:
            try:
                if f.exists(): shutil.move(str(f), str(dst_raw / f.name))
            except Exception as e:
                print('move fail', f, e)
    ts = [m['t_log'] for m in meta_frames if m['t_log'] is not None]
    meta = {'scene': scene, 'mode': 'sequence', 'n_frames': len(arrs), 'screen_size': screen_size,
            'video_area': {'y0': y0, 'height': hh, 'width': int(arrs[0].shape[1])},
            'frame_interval_s_mean': round(float(np.mean(np.diff(ts))), 2) if len(ts) > 1 else None,
            'duration_logged_s': (ts[-1] - ts[0]) if ts else None,
            'consecutive_diff_mean_abs_0_255': diffs, 'diff_mean': float(np.mean(diffs)) if diffs else None,
            'first_last_diff_mean_abs': first_last, 'frames_jpg': f'frames/frame_XX.jpg (0..{len(arrs)-1})', 'mp4': mp4.name,
            'raw_png_moved_to': str(moved_dir), 'capture_times_s': [m['t_log'] for m in meta_frames]}
    (d / 'metadata.json').write_text(json.dumps(meta, indent=1))
    print('SEQ', scene, 'n', len(arrs), 'bbox', y0, hh, 'diff_mean', round(meta['diff_mean'] or 0, 2), 'first_last', round(first_last, 2), flush=True)

for sc in SCENES:
    process(sc)
print('REMOTE_PROCESS_DONE')
