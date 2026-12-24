import hashlib, json
from pathlib import Path
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()
out = {'sources': {}}
srcs = {
    'netflix_sparks': {'title': 'Sparks (2017), Netflix Open Content', 'license': 'CC BY 4.0 (Netflix Open Content)', 'origin': 'netflix_opencontent', 'group_id': 'netflix_sparks',
                       'dir': 'F:/a64data/raw/new_sources/netflix_sparks/hdr10_tiff', 'pattern': 'SPARKS_HDR10_4K_2020_PQ_1000nits_%05d.tif', 'frames': list(range(6000, 6012)),
                       'source_format': 'TIFF 4096x2160 gbrp16le, HDR10 2020/PQ 1000nit (PQ codes up to 0.752), cropped center 3840x2160 for A64'},
    'netflix_meridian': {'title': 'Meridian (2016), Netflix Open Content', 'license': 'CC BY 4.0 (Netflix Open Content)', 'origin': 'netflix_opencontent', 'group_id': 'netflix_meridian',
                         'dir': 'F:/a64data/raw/new_sources/netflix_meridian_tiff', 'pattern': 'Meridian_UHD4k5994p_HDR_P3PQ_%05d.tif', 'frames': list(range(6000, 6012)),
                         'source_format': 'TIFF 3840x2160 rgb48le, HDR P3-D65/PQ (PQ 16-bit container), requires P3->BT.2020 conversion before A64 domain'},
}
for k, v in srcs.items():
    d = Path(v['dir']); fl = []
    for i in v['frames']:
        p = d / (v['pattern'] % i)
        if p.exists(): fl.append({'file': p.name, 'bytes': p.stat().st_size, 'sha256': sha(p)})
    out['sources'][k] = {kk: vv for kk, vv in v.items() if kk not in ('dir', 'pattern', 'frames')}
    out['sources'][k]['files'] = fl
    out['sources'][k]['n_files'] = len(fl)
run = Path('F:/a64data/pipeline_runs/a648_20261222_211142')
m = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
out['sparks_pipeline'] = {'run': run.name, 'clip_id': m['source']['clip_id'], 'split': m['source']['split'], 'frames': m['frames']['count'],
                          'manifest_sha256': sha(run / 'manifest.json'), 'source_files_sha256': m['source_files_sha256'],
                          'statistics': m['statistics'], 'source': m['source']}
Path(r'E:\pxplay\work\out\a64\a64_22_sources.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
print(json.dumps({k: {'n_files': v['n_files'], 'first_sha': v['files'][0]['sha256'][:16] if v['files'] else None} for k, v in out['sources'].items()}, indent=1))
print('sparks stats stream', out['sparks_pipeline']['statistics']['stream_yprime'])
print('sparks run sha', out['sparks_pipeline']['manifest_sha256'][:16])
