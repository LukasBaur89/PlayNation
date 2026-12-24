import hashlib, json, re
from pathlib import Path
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()
plan = json.loads((WORK / 'live_clips_plan.json').read_text(encoding='utf-8'))
inv = json.loads((OUT / 'livehdr_zip_inventory_raw.json').read_text(encoding='utf-8'))
scan = json.loads((OUT / 'livehdr_motion_scan.json').read_text(encoding='utf-8'))
refs_dir = Path(r'F:\a64data\raw\new_sources\live_hdr\refs')
man = {'schema': 'a64.23_livehdr_sources', 'origin': 'LIVE_HDR_UT_Austin', 'collection': {'name': 'LIVE_HDR_Database', 'origin_id': '06dd66cf-9281-4099-869e-f67f3b356cd6', 'file': 'LIVE_HDR_MP4.zip', 'zip_bytes': 6282588368, 'zip_entries': 632, 'inventory': '310 MP4 = 31 contents x 10 variants (540p/720p/1080p/4k 1M-15M + 4k_ref) + 3 MOS CSVs + .DS_Store'},
       'license': 'LIVE HDR Video Quality Assessment Database Copyright Notice (UT Austin 2016; use/copy/modify/distribute for any purpose, notice retained; cite Shang et al. ICIP 2022) -> docs/LIVE_HDR_copyright_notice.txt',
       'source_format': '4k_ref_<content>.mp4: HEVC Main10 3840x2160 yuv420p10le tv bt2020nc/smpte2084/bt2020, 50/59.94/60 fps, ~159-161 Mbps, 301-668 frames',
       'selection': '9 unabhaengige Originalinhalte (nicht 9 Bitratenvarianten); Auswahl und Fenster von ChatGPT A64.21c bestaetigt; keine Interpolation, keine Duplikate; 9 Quellgruppen (12 Frames je Gruppe bleiben zusammen)',
       'sources': {}, 'pipeline_runs': {}, 'split_plan_14_groups': {
           'train': ['netflix_sparks', 'netflix_meridian', 'netflix_chimera', 'live_hdr_Bonfire', 'live_hdr_Furniture', 'live_hdr_Light2'],
           'dev': ['netflix_nocturne', 'live_hdr_CourtYard', 'live_hdr_Flowers', 'live_hdr_NighTraffic'],
           'blind': ['netflix_sollevante', 'live_hdr_firework', 'live_hdr_football1', 'live_hdr_Porsche']}}
for c in plan:
    name = c['name']; start = int(c['start']); clip = c['clip']
    ref = refs_dir / ('4k_ref_%s.mp4' % name)
    audit = json.loads((OUT / ('live_%s_color_audit.json' % name)).read_text(encoding='utf-8'))
    rec = {'group_id': 'live_hdr_' + name, 'clip_id': clip, 'title': 'LIVE HDR - ' + name, 'start_frame': start, 'frames': list(range(start, start + 12)), 'fps': c['fps'],
           'ref_file': ref.name, 'ref_bytes': ref.stat().st_size if ref.exists() else None, 'ref_sha256': sha(ref) if ref.exists() else None,
           'motion_scan_coarse': scan.get(name), 'color_audit': audit}
    sp = OUT / ('live_scan_%s.json' % name)
    if sp.exists():
        sd = json.loads(sp.read_text(encoding='utf-8'))
        rec['scan_window_540x960'] = next((w for w in sd['windows'] if w['start'] == start), None)
    # pipeline log / run
    plog = OUT / ('a64_22_%s.log' % clip)
    run = None; manifest_sha = None
    if plog.exists():
        txt = plog.read_text(encoding='utf-8', errors='replace')
        m = re.search(r'OUTDIR \S*/(a648_\d+_\d+)', txt)
        if m:
            run = m.group(1); d = Path(r'F:\a64data\pipeline_runs') / run
            if (d / 'manifest.json').exists():
                manifest_sha = sha(d / 'manifest.json')
                mj = json.loads((d / 'manifest.json').read_text(encoding='utf-8'))
                rec['pipeline_statistics'] = mj.get('statistics')
                rec['pipeline_frames'] = mj.get('frames', {}).get('count')
                rec['pipeline_run_sha256'] = manifest_sha
    rec['pipeline_run'] = run
    matdir = Path(r'D:\a64data\materialized_new') / clip
    rec['materialized_dir'] = str(matdir) if matdir.exists() else None
    rec['materialized_files'] = len(list(matdir.glob('*.npy'))) if matdir.exists() else 0
    man['sources']['live_hdr_' + name] = rec
    if run: man['pipeline_runs'][clip] = {'run': run, 'manifest_sha256': manifest_sha}
outp = OUT / 'a64_23_livehdr_sources.json'
outp.write_text(json.dumps(man, indent=1), encoding='utf-8')
print('wrote', outp)
for k, v in man['sources'].items(): print(k, 'run', v['pipeline_run'], 'matfiles', v['materialized_files'], 'sha', (v['ref_sha256'] or '')[:12], 'diffs', (v['color_audit']['frame_stats'].get('luma_diffs') or [])[:2])
