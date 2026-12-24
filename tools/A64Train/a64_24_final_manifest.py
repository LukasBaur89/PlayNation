import json, hashlib, re
from pathlib import Path
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()
net = json.loads((OUT / 'a64_22_sources_v2.json').read_text(encoding='utf-8'))
live = json.loads((OUT / 'a64_23_livehdr_sources.json').read_text(encoding='utf-8'))
groups = {}
def add_group(gid, origin, title, license, clip, materialized_dir, run_id, src_rec):
    d = Path(materialized_dir)
    files = sorted(p.name for p in d.glob('*.npy')) if d.exists() else []
    run_dir = Path(r'F:\a64data\pipeline_runs') / run_id
    mpath = run_dir / 'manifest.json'
    m = json.loads(mpath.read_text(encoding='utf-8')) if mpath.exists() else None
    recs = m['frames']['records'] if m else []
    first_rec = {k: recs[0].get(k) for k in ('frame_id', 'source_frame_index', 'align_abs_mean')} if recs else None
    groups[gid] = {'group_id': gid, 'origin': origin, 'title': title, 'license': license, 'clip_id': clip, 'frames': 12,
                   'materialized_dir': str(d), 'materialized_files': len(files), 'materialized_ok': len(files) == 24,
                   'pipeline_run': run_id, 'pipeline_manifest_sha256': sha(mpath) if mpath.exists() else None,
                   'pipeline_stats': m.get('statistics') if m else None, 'pipeline_source': m.get('source') if m else None,
                   'per_frame_input_sha256': [r.get('input_sha256') for r in recs], 'per_frame_target_sha256': [r.get('target_sha256') for r in recs],
                   'source_record': src_rec}
netmap = [('netflix_sparks', 'netflix_sparks', 'Sparks (2017)', 'a648_20261222_211142', r'E:\pxplay\work\a64_materialized_new\netflix_sparks_6000', 'netflix_sparks_6000'),
          ('netflix_meridian', 'netflix_meridian', 'Meridian (2016)', 'a648_20261222_215529', r'E:\pxplay\work\a64_materialized_new\netflix_meridian_11988', 'netflix_meridian_11988'),
          ('netflix_chimera', 'netflix_chimera', 'Chimera (2014)', 'a648_20261222_221326', r'E:\pxplay\work\a64_materialized_new\netflix_chimera_500', 'netflix_chimera_500'),
          ('netflix_nocturne', 'netflix_nocturne', 'Nocturne (2018) stride-4', 'a648_20261222_220932', r'E:\pxplay\work\a64_materialized_new\netflix_nocturne_4000_s4', 'netflix_nocturne_4000_s4'),
          ('netflix_sollevante', 'netflix_sollevante', 'Sol Levante (2020)', 'a648_20261222_221713', r'E:\pxplay\work\a64_materialized_new\netflix_sollevante_2160', 'netflix_sollevante_2160')]
for gid, key, title, run, mdir, clip in netmap:
    add_group(gid, 'Netflix Open Content (CC BY 4.0)', title, 'CC BY 4.0 (Netflix Open Content)', clip, mdir, run, net['sources'][key])
for key, rec in live['sources'].items():
    run = rec.get('pipeline_run'); clip = rec['clip_id']
    add_group(key, 'LIVE HDR (UT Austin / U Colorado Boulder)', rec['title'], 'LIVE HDR Copyright Notice (UT Austin 2016; any purpose, notice retained; cite Shang et al. ICIP 2022)',
              clip, r'D:\a64data\materialized_new\%s' % clip, run, {k: v for k, v in rec.items() if k not in ('pipeline_statistics',)})
split = {'train': ['netflix_sparks', 'netflix_meridian', 'netflix_chimera', 'live_hdr_Bonfire', 'live_hdr_Furniture', 'live_hdr_Daylight1'],
         'dev': ['netflix_nocturne', 'live_hdr_CourtYard', 'live_hdr_Flowers', 'live_hdr_Chasing4'],
         'blind': ['netflix_sollevante', 'live_hdr_firework', 'live_hdr_football1', 'live_hdr_Porsche']}
for gid, g in groups.items():
    g['split'] = next((s for s, l in split.items() if gid in l), None)
# blind freeze hash
blind = []
for gid in split['blind']:
    g = groups[gid]; blind.append({'group_id': gid, 'clip_id': g['clip_id'], 'pipeline_manifest_sha256': g['pipeline_manifest_sha256'], 'per_frame_input_sha256': g['per_frame_input_sha256'], 'per_frame_target_sha256': g['per_frame_target_sha256']})
freeze = hashlib.sha256(json.dumps(blind, sort_keys=True).encode('utf-8')).hexdigest()
final = {'schema': 'a64.24_final_14groups', 'created': __import__('time').strftime('%Y-%m-%d %H:%M:%S'), 'status': 'awaiting_chatgpt_approval_before_training',
         'contract': '12 independent source groups min (6 train / 3 dev / 3 blind); here 14 groups: 5 Netflix Open Content + 9 LIVE HDR; split 6/4/4; each split contains both origins; blind frozen before training',
         'origins': {'Netflix Open Content': 'CC BY 4.0', 'LIVE HDR': 'Copyright Notice UT Austin 2016 (use/copy/modify/distribute for any purpose; notice retained)'},
         'split': split, 'blind_freeze_sha256': freeze, 'blind_freeze_components': blind, 'groups': groups,
         'supplementary_or_rejected': {'netflix_cosmos': 'supplementary only (2048x858 2.39:1, no native 16:9 A64 geometry)', 'el_fuente': 'NO-GO HDR (SDR BT.709)',
                                       'live_hdr_Light2': 'rejected (stream_unique_fp16 431 < 512; content too smooth)', 'live_hdr_NighTraffic': 'rejected (stream_guide_corr 0.9381-0.9420 < 0.95 in two windows)'},
         'deviations': ['x265 ABR fails on short 59.94/120fps clips -> CRF search to target bytes 8.96Mbps*12/fps/8 with unchanged GOP params',
                        'Meridian window 6000 failed alignment (static) -> window 11988 (motion) PASS; Cosmos not materialized',
                        'LIVE: window changes Furniture 404->326, football1 328->455 (unique<512); Light2 replaced by Daylight1@112; NighTraffic replaced by Chasing4@357 (corr<0.95) - all approved by ChatGPT A64.21c']}
outp = OUT / 'a64_24_final_manifest.json'
outp.write_text(json.dumps(final, indent=1), encoding='utf-8')
print('groups', len(groups), 'ok', sum(1 for g in groups.values() if g['materialized_ok']), 'blind_freeze', freeze[:16])
for gid, g in groups.items():
    st = g['pipeline_stats']['stream_yprime'] if g['pipeline_stats'] else {}
    print('%-20s %-5s ok=%s run=%s mean=%.4f std=%.4f' % (gid, g['split'], g['materialized_ok'], g['pipeline_run'], st.get('mean', 0), st.get('std', 0)))
