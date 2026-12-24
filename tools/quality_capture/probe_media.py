#!/usr/bin/env python3
"""IQ-AUDIT-005 media probe (offline; no app changes).

Extracts coded/container metadata, HDR/colour tags, bitrate, GOP/keyframe stats,
timestamp/interval statistics and duplicate-frame (unique fps) statistics.

Usage:
  python probe_media.py FILE [FILE ...] [--json-out result.json] [--no-dups]
Dependencies: ffmpeg/ffprobe on PATH (or /usr/bin), numpy for duplicate detection.
"""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

try:
    import numpy as np
except Exception:
    np = None

FFMPEG = shutil.which('ffmpeg') or '/usr/bin/ffmpeg'
FFPROBE = shutil.which('ffprobe') or '/usr/bin/ffprobe'


def run(cmd, binary=False):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError('command failed: %s\n%s' % (' '.join(cmd), r.stderr.decode('utf-8', 'replace')[-800:]))
    return r.stdout if binary else r.stdout.decode('utf-8', 'replace')


def parse_frac(s):
    if not s or s in ('0/0', 'N/A'):
        return None
    try:
        if '/' in s:
            a, b = s.split('/')
            b = float(b)
            return float(a) / b if b else None
        return float(s)
    except Exception:
        return None


def parse_bit_depth(pix_fmt, bits_per_raw_sample=None):
    if bits_per_raw_sample:
        try:
            b = int(bits_per_raw_sample)
            if b > 0:
                return b
        except Exception:
            pass
    pf = (pix_fmt or '').lower()
    for depth, toks in [(16, ['16le', '16be', 'rgb48', 'rgba64', 'gray16']), (14, ['14le', '14be']), (12, ['12le', '12be']),
                        (10, ['10le', '10be', 'p010', 'p016']), (9, ['9le', '9be']), (8, ['8', 'p008'])]:
        if any(t in pf for t in toks):
            return depth
    return None


def parse_chroma(pix_fmt):
    pf = (pix_fmt or '').lower()
    if 'p010' in pf or 'p016' in pf:
        return '4:2:0'
    if '420' in pf:
        return '4:2:0'
    if '422' in pf:
        return '4:2:2'
    if '444' in pf:
        return '4:4:4'
    if 'gbr' in pf or 'rgb' in pf or 'bgr' in pf:
        return 'rgb'
    if 'gray' in pf:
        return 'gray'
    return 'unknown'


def probe(path, do_dups=True, max_dup_frames=6000):
    path = str(path)
    out = {'path': path, 'ok': False}
    try:
        fmt_s = run([FFPROBE, '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', path])
        info = json.loads(fmt_s)
    except Exception as e:
        out['error'] = 'ffprobe failed: %s' % e
        return out
    fmt = info.get('format', {})
    vstreams = [s for s in info.get('streams', []) if s.get('codec_type') == 'video']
    if not vstreams:
        out['error'] = 'no video stream'
        return out
    v = vstreams[0]
    fps = parse_frac(v.get('avg_frame_rate')) or parse_frac(v.get('r_frame_rate'))
    pix_fmt = v.get('pix_fmt')
    bit_depth = parse_bit_depth(pix_fmt, v.get('bits_per_raw_sample'))
    transfer = (v.get('color_transfer') or '').lower()
    primaries = (v.get('color_primaries') or '').lower()
    space = (v.get('color_space') or '').lower()
    rng = (v.get('color_range') or '').lower()
    is_pq = transfer in ('smpte2084', 'smpte-st-2084', 'st2084', 'pq')
    is_bt2020 = primaries in ('bt2020', 'bt.2020')
    # packets for timestamps / bitrate / GOP
    pk = {'count': None, 'keyframes': None, 'gop_frames_mean': None, 'gop_frames_max': None, 'gop_seconds_mean': None,
          'packet_bitrate_kbps': None, 'interval_ms': None, 'gaps_gt_2x_p95': None, 'first_pts': None, 'last_pts': None, 'error': None}
    try:
        pj = json.loads(run([FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                             'packet=pts_time,dts_time,duration_time,size,flags', '-of', 'json', path]))
        packets = pj.get('packets', [])
        pts = []; sizes = []; keys = []
        for p in packets:
            t = p.get('pts_time') or p.get('dts_time')
            try: t = float(t)
            except Exception: t = None
            if t is not None: pts.append(t)
            try: sizes.append(int(p.get('size', 0)))
            except Exception: pass
            keys.append('K' in (p.get('flags') or ''))
        pk['count'] = len(packets)
        pk['keyframes'] = int(sum(keys)) if keys else None
        if pts:
            pk['first_pts'] = float(min(pts)); pk['last_pts'] = float(max(pts))
            dur = (max(pts) - min(pts)) if len(pts) > 1 else None
            if sizes and dur and dur > 0:
                pk['packet_bitrate_kbps'] = round(sum(sizes) * 8 / dur / 1000.0, 2)
            diffs = np.diff(sorted(pts)) if len(pts) > 1 else []
            if len(diffs) > 0:
                d = np.array(diffs, dtype=np.float64)
                pk['interval_ms'] = {'mean': float(d.mean() * 1000), 'median': float(np.median(d) * 1000),
                                     'p5': float(np.quantile(d, 0.05) * 1000), 'p95': float(np.quantile(d, 0.95) * 1000),
                                     'max': float(d.max() * 1000)}
                pk['gaps_gt_2x_p95'] = int((d > 2.0 * max(float(np.quantile(d, 0.95)), 1e-6)).sum())
            kidx = [i for i, k in enumerate(keys) if k]
            if len(kidx) >= 2:
                g = np.diff(kidx)
                pk['gop_frames_mean'] = float(g.mean()); pk['gop_frames_max'] = int(g.max()); pk['gop_frames_min'] = int(g.min())
                ktimes = [pts[i] for i in kidx if i < len(pts)]
                if len(ktimes) >= 2:
                    pk['gop_seconds_mean'] = float(np.diff(ktimes).mean())
    except Exception as e:
        pk['error'] = str(e)
    # duplicate frame detection on low-res gray decode at native frame cadence
    dups = {'available': False, 'frames_decoded': 0, 'duplicate_frames': 0, 'duplicate_fraction': None, 'unique_fps': None,
            'threshold_mae_codes': 0.10, 'error': None}
    if do_dups and np is not None:
        try:
            w, h = 64, 36
            raw = run([FFMPEG, '-v', 'error', '-threads', '4', '-i', path, '-map', '0:v:0', '-vsync', '0',
                       '-vf', 'scale=%d:%d:flags=area,format=gray' % (w, h), '-frames:v', str(max_dup_frames), '-f', 'rawvideo', '-'], binary=True)
            n = len(raw) // (w * h)
            a = np.frombuffer(raw[:n * w * h], dtype=np.uint8).reshape(n, h, w).astype(np.float32)
            if n > 1:
                d = np.abs(np.diff(a, axis=0)).mean(axis=(1, 2))
                dup = d < 0.10
                dups.update({'available': True, 'frames_decoded': int(n), 'duplicate_frames': int(dup.sum()),
                             'duplicate_fraction': float(dup.mean())})
                dur = (pk.get('last_pts') or 0) - (pk.get('first_pts') or 0)
                if dur and dur > 0:
                    dups['unique_fps'] = round((n - int(dup.sum())) / dur, 3)
            else:
                dups.update({'available': True, 'frames_decoded': int(n), 'duplicate_frames': 0, 'duplicate_fraction': 0.0})
        except Exception as e:
            dups['error'] = str(e)
    out.update({
        'ok': True,
        'container': {'format_name': fmt.get('format_name'), 'duration_s': _f(fmt.get('duration')), 'size_bytes': _i(fmt.get('size')),
                      'format_bitrate_kbps': _kbps(fmt.get('bit_rate')), 'n_streams': fmt.get('nb_streams')},
        'video': {'index': v.get('index'), 'codec_name': v.get('codec_name'), 'profile': v.get('profile'), 'level': v.get('level'),
                  'codec_tag': v.get('codec_tag_string'), 'width': _i(v.get('width')), 'height': _i(v.get('height')),
                  'pix_fmt': pix_fmt, 'bit_depth': bit_depth, 'chroma_subsampling': parse_chroma(pix_fmt),
                  'chroma_location': v.get('chroma_location'), 'field_order': v.get('field_order'),
                  'r_frame_rate': v.get('r_frame_rate'), 'avg_frame_rate': v.get('avg_frame_rate'), 'fps': fps,
                  'nb_frames': _i(v.get('nb_frames')), 'color_primaries': v.get('color_primaries'),
                  'color_transfer': v.get('color_transfer'), 'color_space': v.get('color_space'), 'color_range': v.get('color_range'),
                  'side_data_types': [sd.get('side_data_type') for sd in (v.get('side_data_list') or []) if isinstance(sd, dict)]},
        'bitrate': {'format_kbps': _kbps(fmt.get('bit_rate')), 'stream_kbps': _kbps(v.get('bit_rate')), 'packet_kbps': pk.get('packet_bitrate_kbps'),
                    'note': 'MKV/WebM container often has no format/stream bitrate; packet_kbps is computed from video packet sizes over PTS span'},
        'packets': pk,
        'duplicates': dups,
        'hdr_check': {'transfer_pq': bool(is_pq), 'primaries_bt2020': bool(is_bt2020), 'bit_depth_ge_10': bool(bit_depth is not None and bit_depth >= 10),
                      'range': rng, 'matrix': space,
                      'hdr_verified': bool(is_pq and is_bt2020 and bit_depth is not None and bit_depth >= 10)},
    })
    return out


def _f(x):
    try: return float(x)
    except Exception: return None


def _i(x):
    try: return int(x)
    except Exception: return None


def _kbps(x):
    try: return round(float(x) / 1000.0, 2)
    except Exception: return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--json-out', default=None)
    ap.add_argument('--no-dups', action='store_true')
    a = ap.parse_args()
    res = {'tool': 'probe_media.py', 'files': {}}
    for f in a.files:
        res['files'][f] = probe(f, do_dups=not a.no_dups)
    txt = json.dumps(res, indent=1, ensure_ascii=False)
    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_out).write_text(txt, encoding='utf-8')
    else:
        print(txt)


if __name__ == '__main__':
    main()
