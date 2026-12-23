import json
from pathlib import Path
OUT = Path(r'E:\pxplay\work\out\a64'); WORK = Path(r'E:\pxplay\work')
live = json.loads((WORK / 'live23_plan.json').read_text(encoding='utf-8'))
groups = []
for g in live:
    wins = g['windows']; name = g['name']; fps = g['fps']; fpsv = float(eval(fps)) if '/' in fps else float(fps)
    frames = [wins[w] + k for k in range(12) for w in range(5)]
    clip = 'a6423_live_hdr_%s_60' % name
    matroot = r'C:\a64tmp\materialized23' if g['split'] == 'dev' else r'D:\a64data\materialized23'
    srcjson = {
        'source_dataset': 'LIVE HDR Video Quality Assessment Database (9 independent LIVE groups)',
        'source_file': 'LIVE_HDR_MP4.zip::LIVE_HDR_MP4/4k_ref_%s.mp4 (ref variant: HEVC Main10 3840x2160 yuv420p10le tv bt2020nc/smpte2084/bt2020, 4k_ref)' % name,
        'license': 'LIVE HDR Video Quality Assessment Database Copyright Notice (UT Austin 2016; use/copy/modify/distribute for any purpose; notice retained; cite Shang et al. ICIP 2022) -> docs/LIVE_HDR_copyright_notice.txt',
        'license_scope': 'A64.23 extended frames from same 6 train / 4 dev source groups (ChatGPT GO A64.23)',
        'commercial_training_allowed': True,
        'clip_id': clip, 'split': 'a64_23_extended', 'source_fps': fpsv,
        'source_frame_start': min(frames), 'source_frame_end': max(frames),
        'frame_mapping': 'A64.23 60-frame combo = 5 non-overlapping 12-frame windows (windows=%s); order k=0..11 outer, window slot w=0..4 inner: frame=windows[w]+k; window0=existing A64.21c window' % wins,
        'a64_23_group': g['group'], 'a64_23_windows': wins, 'a64_23_frame_order_source_frames': frames,
        'allowed_fixture': False, 'for_training_now': 'A64.23 training/dev dataset (extended frames from same source groups)',
        'color_space': 'BT.2020nc', 'transfer_function': 'SMPTE_ST_2084_PQ (PQ10)', 'range': 'Video/Limited (YUV 10-bit)',
    }
    p = OUT / ('a64_23_src_%s.json' % g['group']); p.write_text(json.dumps(srcjson, indent=1), encoding='utf-8')
    groups.append({'group': g['group'], 'clip': clip, 'src_rgb': r'D:\a64data\tmp_regen\a6423\%s_combo.rgb' % name, 'inw': 3840, 'inh': 2160, 'crop': '', 'fps': fps, 'start': g['windows'][0], 'matroot': matroot, 'source_json': str(p), 'split_role': g['split'], 'kind': 'live'})
# Netflix
nf = {
 'netflix_sparks': dict(windows=[6000, 500, 4500, 9000, 10500], stride=1, fps='25', inw=4096, inh=2160, crop='3840:2160:128:0', matroot=r'D:\a64data\materialized23', role='train'),
 'netflix_meridian': dict(windows=[11988, 719, 17982, 23256, 34045], stride=1, fps='60000/1001', inw=3840, inh=2160, crop='', matroot=r'D:\a64data\materialized23', role='train'),
 'netflix_chimera': dict(windows=[500, 1582, 4316, 6402, 8200], stride=1, fps='24000/1001', inw=4096, inh=2160, crop='3840:2160:128:0', matroot=r'D:\a64data\materialized23', role='train'),
 'netflix_nocturne': dict(windows=[4000, 6500, 9000, 22000, 26000], stride=4, fps='30', inw=3840, inh=2160, crop='', matroot=r'C:\a64tmp\materialized23', role='dev'),
}
for gname, n in nf.items():
    wins = n['windows']; st = n['stride']; frames = [wins[w] + st * k for k in range(12) for w in range(5)]
    clip = 'a6423_%s_60' % gname
    if gname == 'netflix_sparks':
        srcfile = 'sparks/HDR10_1000nit_PQ_2020_image_sequence/SPARKS_HDR10_4K_2020_PQ_1000nits_%05d.tif (HDR10 1000nit PQ BT.2020; 16:9 center crop 3840x2160)'
        lic = 'CC BY 4.0 (Netflix Open Content)'
    elif gname == 'netflix_meridian':
        srcfile = 'Meridian/tiffs/Meridian_UHD4k5994p_HDR_P3PQ_%05d.tif (P3-D65/PQ -> linear-light P3->BT.2020 convert)'
        lic = 'CC BY 4.0 (Netflix Open Content)'
    elif gname == 'netflix_chimera':
        srcfile = 'Chimera/tif_DCI4k2398p/Chimera_DCI4k2398p_HDR_P3PQ_%05d.tif (P3-D65/PQ -> linear-light convert; center crop 3840x2160)'
        lic = 'CC BY 4.0 (Netflix Open Content)'
    else:
        srcfile = 'Nocturne/nocturne_120fps/.../3840x2160/...dovi_4000nit_%07d.exr (P3-D65/PQ codes -> linear-light convert; stride 4 = 30fps grid)'
        lic = 'CC BY 4.0 (Netflix Open Content)'
    fpsv = float(eval(n['fps'])) if '/' in n['fps'] else float(n['fps'])
    srcjson = {'source_dataset': 'Netflix Open Content (CC BY 4.0)', 'source_file': srcfile, 'license': lic,
               'license_scope': 'A64.23 extended frames from same train/dev source groups', 'commercial_training_allowed': True,
               'clip_id': clip, 'split': 'a64_23_extended', 'source_fps': fpsv, 'source_frame_start': min(frames), 'source_frame_end': max(frames),
               'frame_mapping': 'A64.23 60-frame combo = 5 non-overlapping 12-frame windows (windows=%s, stride=%d); order k=0..11 outer, window slot w=0..4 inner: frame=windows[w]+%d*k; window0=existing A64.21c window' % (wins, st, st),
               'a64_23_group': gname, 'a64_23_windows': wins, 'a64_23_stride': st, 'a64_23_frame_order_source_frames': frames,
               'allowed_fixture': False, 'for_training_now': 'A64.23 training/dev dataset (extended frames from same source groups)',
               'color_space': 'BT.2020nc', 'transfer_function': 'SMPTE_ST_2084_PQ (PQ10)', 'range': 'Video/Limited (YUV 10-bit)'}
    p = OUT / ('a64_23_src_%s.json' % gname); p.write_text(json.dumps(srcjson, indent=1), encoding='utf-8')
    groups.append({'group': gname, 'clip': clip, 'src_rgb': r'D:\a64data\tmp_regen\a6423\%s_combo.rgb' % gname, 'inw': n['inw'], 'inh': n['inh'], 'crop': n['crop'], 'fps': n['fps'], 'start': wins[0], 'matroot': n['matroot'], 'source_json': str(p), 'split_role': n['role'], 'kind': 'netflix'})
(WORK / 'a64_23_plan.json').write_text(json.dumps(groups, indent=1), encoding='utf-8')
for g in groups: print(g['split_role'], g['group'], g['clip'], g['fps'], g['windows'] if 'windows' in g else '', g['matroot'])
print('wrote', len(groups), 'groups')
