import hashlib, json
from pathlib import Path
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()
SRC = Path(r'F:\a64data\raw\new_sources')
out = {'schema': 'a64.22_new_sources_v2', 'license': 'Creative Commons Attribution 4.0 International (Netflix Open Content)', 'origin': 'netflix_opencontent', 'sources': {}, 'pipeline_runs': {}, 'rejected_or_supplementary': {}}
def add(name, group_id, title, subdir, pattern, frames, fmt, fps, color, notes):
    d = SRC / subdir; files = []
    for i in frames:
        p = d / (pattern % i)
        if p.exists(): files.append({'index': i, 'file': p.name, 'bytes': p.stat().st_size, 'sha256': sha(p)})
    out['sources'][name] = {'group_id': group_id, 'title': title, 'origin': 'netflix_opencontent', 'license': 'CC BY 4.0 (Netflix Open Content)', 'source_subdir': 'F:/a64data/raw/new_sources/' + subdir, 'pattern': pattern, 'frames': frames, 'n_files': len(files), 'files': files, 'format': fmt, 'fps': fps, 'color': color, 'notes': notes}
add('netflix_sparks', 'netflix_sparks', 'Sparks (2017)', 'netflix_sparks/hdr10_tiff', 'SPARKS_HDR10_4K_2020_PQ_1000nits_%05d.tif', list(range(6000, 6012)), 'TIFF 4096x2160 gbrp16le', 25, 'HDR10 BT.2020/PQ 1000nit', '16:9 center crop 3840x2160 (x=128)')
add('netflix_meridian', 'netflix_meridian', 'Meridian (2016)', 'netflix_meridian_tiff', 'Meridian_UHD4k5994p_HDR_P3PQ_%05d.tif', list(range(11988, 12000)), 'TIFF 3840x2160 rgb48le', '60000/1001', 'P3-D65/PQ -> linear-light P3->BT.2020 convert (audit a64_22_meridian_color_audit.json)', 'window t=200s (proxy motion scan 0.0092/frame); window 6000 too static -> alignment fail')
add('netflix_chimera', 'netflix_chimera', 'Chimera (2014)', 'netflix_chimera_tiff2398', 'Chimera_DCI4k2398p_HDR_P3PQ_%05d.tif', list(range(500, 512)), 'TIFF 4096x2160 rgb48le', '24000/1001', 'P3-D65/PQ -> linear-light convert (a64_22_chimera2398_color_audit.json)', 'DCI 4k 2398p sequence; center crop 3840x2160 (x=128) for A64; motion pair diff 0.043')
add('netflix_nocturne', 'netflix_nocturne', 'Nocturne (2018) 120fps master, stride 4 (30fps grid)', 'netflix_nocturne_exr_s4', 'nocturne_120fps_s01e04_vdm_hdr_p3d65_pq_20180307_02_3840x2160_dovi_4000nit_%07d.exr', [4000 + 4 * k for k in range(12)], 'OpenEXR 3840x2160 gbrpf32le (PQ codes)', '120 (frames sampled every 4th -> 30fps grid)', 'P3-D65/PQ -> linear-light convert (a64_22_nocturne_s4_color_audit.json)', 'frames 4000,4004,...,4044; stride-4 motion luma diff 0.0144-0.0181; no frame duplication/interpolation')
add('netflix_cosmos', 'netflix_cosmos', 'Cosmos Laundromat (2016) [SUPPLEMENTARY ONLY]', 'netflix_cosmos_exr', 'CosmosLaundromat_2k24p_HDR_P3PQ_%05d.exr', list(range(6000, 6012)), 'OpenEXR 2048x858 gbrpf32le (PQ codes)', '24000/1001', 'P3-D65/PQ -> linear-light convert (a64_22_cosmos_color_audit.json)', 'SUPPLEMENTARY ONLY: native 2048x858 (2.39:1) does not fit 16:9 A64 geometry; not counted among 12/14 groups')
out['sources']['netflix_sollevante'] = {'group_id': 'netflix_sollevante', 'title': 'Sol Levante (2020)', 'origin': 'netflix_opencontent', 'license': 'CC BY 4.0 (Netflix Open Content)', 'source_file': 'SolLevante/hdr10/SolLevante_HDR10_r2020_ST2084_UHD_24fps_1000nit.mov', 'source_bytes': 37392798951, 'format': 'ProRes 4444 XQ (ap4x) yuv444p12le 3840x2160 24fps 6314 frames', 'frames_used': list(range(2160, 2172)), 'fps': 24, 'color': 'BT.2020nc/PQ (HDR10 1000nit)', 'extraction': 'HTTP Range via ffmpeg -ss 90.0 -frames:v 12 -> scale BT.2020 limited->RGB48 full; audit a64_22_sollevante_color_audit.json (sha ce7e8866bbe4c2c3...)', 'sample_provenance_download': '12 ProRes samples 6000..6011 via HTTP Range for metadata probing (a64_22_sollevante_samples.json); not used as training frames (dark credits)'}
# pipeline run manifests
for clip, run in [('netflix_sparks_6000', 'a648_20261222_211142'), ('netflix_meridian_11988', 'a648_20261222_215529'), ('netflix_chimera_500', 'a648_20261222_221326'), ('netflix_nocturne_4000_s4', 'a648_20261222_220932'), ('netflix_sollevante_2160', 'a648_20261222_221713')]:
    d = Path(r'F:\a64data\pipeline_runs') / run
    m = json.loads((d / 'manifest.json').read_text(encoding='utf-8'))
    out['pipeline_runs'][clip] = {'run': run, 'manifest_sha256': sha(d / 'manifest.json'), 'statistics': m['statistics'], 'frames': m['frames']['count'], 'split': m['source']['split'], 'source': m['source']}
out['rejected_or_supplementary']['el_fuente'] = {'decision': 'NO-GO HDR (ChatGPT A64.21b): SDR BT.709, not HDR10/PQ; excluded; Y4M frames deleted', 'title': 'El Fuente (2013)'}
Path(r'E:\pxplay\work\out\a64\a64_22_sources_v2.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
print('sources', {k: v.get('n_files', None) for k, v in out['sources'].items()})
print('runs', {k: v['manifest_sha256'][:16] for k, v in out['pipeline_runs'].items()})
