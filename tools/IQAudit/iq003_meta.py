import json
from pathlib import Path

ROOT = Path('/mnt/f/a64data/iq003')
OUT = ROOT / 'iq003_out'
OUT.mkdir(exist_ok=True)
prep = json.loads((ROOT / 'prep_summary.json').read_text())
freq = json.loads((ROOT / 'frequency_analysis.json').read_text())

TRAIN = ['Bonfire', 'Chasing4', 'CourtYard', 'Furniture', 'football1', 'firework']
VAL = ['Daylight1']
TEST = ['Flowers', 'Porsche']
NAMES = TRAIN + VAL + TEST

# ---------------- dataset manifest ----------------
clips = []
for n in NAMES:
    m = prep[n]
    ps = m['src_probe']
    c = freq['clips'][n]
    clips.append({
        'name': n,
        'split': 'train' if n in TRAIN else ('val' if n in VAL else 'test'),
        'source': {
            'path_host': 'F:\\a64data\\raw\\new_sources\\live_hdr\\refs\\4k_ref_%s.mp4' % n,
            'codec': ps.get('codec_name'), 'profile': ps.get('profile'), 'pix_fmt': ps.get('pix_fmt'),
            'width': ps.get('width'), 'height': ps.get('height'), 'r_frame_rate': ps.get('r_frame_rate'),
            'color_primaries': ps.get('color_primaries'), 'color_transfer': ps.get('color_transfer'), 'color_space': ps.get('color_space'),
        },
        'frames': m['frames'], 'fps': m['fps'], 'start_ss_s': m['ss'],
        'representations': {
            'ref4k_luma': {'resolution': [3840, 2160], 'format': 'HEVC Main10 yuv420p10le 4K reference (decoded to gray10le for FFT only, not stored)'},
            'target_luma': {'resolution': [2732, 1537], 'format': 'uint16 npy, 4K->2732x1537 Lanczos-3 gray10le (ffmpeg scale flags=lanczos)'},
            'clean_1080_luma': {'resolution': [1920, 1080], 'format': 'uint16 npy, 4K->1920x1080 Lanczos-3 gray10le'},
            'degraded_1080_luma': {'resolution': [1920, 1080], 'format': 'x265 Main10 encode of clean 1920x1080 yuv420p10le (chroma neutral), decoded luma uint16'},
        },
        'degraded_encode': m['compress'],
        'dec_vs_clean_mae_codes': m['dec_vs_clean_MAE_codes'],
        'baseline_spatial_lanczos_psnr_db': c['spatial_baseline']['psnr_db'],
        'baseline_spatial_lanczos_mae_codes': c['spatial_baseline']['mae_codes'],
    })

manifest = {
    'audit': 'IQ-AUDIT-003',
    'title': 'High-resolution reference pairs for Super-Resolution feasibility and Temporal Oracle (offline, read-only w.r.t. app/6573)',
    'created': '2026-12-24',
    'generator': 'tools/IQAudit/iq003_prep.py (offline PC/WSL GTX1060; data on F: only; 6573 untouched)',
    'frames_per_clip': 12,
    'fps': 30,
    'target_ratio': {'x': 2732 / 1920, 'y': 1537 / 1080},
    'splits': {'train': TRAIN, 'val': VAL, 'test': TEST, 'rule': 'split by complete clips, never by adjacent frames'},
    'pipeline': [
        '1. ffmpeg decode 4K HDR10 source at ss=2.0s, fps=30, 12 frames',
        '2. split -> (a) 4K luma gray10le (FFT only), (b) scale 2732x1537 Lanczos -> target_luma, (c) scale 1920x1080 Lanczos -> clean_1080_luma',
        '3. clean 1080p luma duplicated to yuv420p10le (neutral chroma 512), x265 Main10 medium, keyint=1850/min-keyint=1850, bframes=4, b-adapt=2, PQ/BT.2020 limited tags',
        '4. CRF binary search (5 iterations 10..38) to ~12.9 Mbit/s (12.9e6 bit/s), final encode at best CRF, ffmpeg decode to dec luma uint16',
    ],
    'limitations': [
        'Luma-only SR feasibility: experiments operate on Y; chroma is not part of the reference pairs (chroma neutral in simulation encode).',
        '4K references are LIVE-HDR camera/video clips, not PS5 game captures; no real PS5 4K-HDMI vs stream pairs exist yet.',
        '12-frame windows (0.4 s) over-represent the first IDR when estimating bitrate; per-clip CRF search targets 12.9 Mbit/s within 11.5-14.2 Mbit/s.',
        'No HUD/text in reference pairs; a synthetic HUD overlay test is added for negative testing (sr_baseline.json/hud).',
        'Real PS5 stream is 60 fps transport with ~30 unique content frames/s; simulation encodes 30 fps unique frames (content-equivalent).',
    ],
    'clips': clips,
    'checks': {'clips_complete': len(clips), 'all_12_frames': all(c['frames'] == 12 for c in clips), 'no_overlap_splits': len(set(TRAIN) & set(VAL)) == 0 and len(set(TRAIN) & set(TEST)) == 0 and len(set(VAL) & set(TEST)) == 0},
}
(OUT / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=1))

# ---------------- degradation profile ----------------
bitrates = [prep[n]['compress']['kbps'] for n in NAMES]
maes = [prep[n]['dec_vs_clean_MAE_codes'] for n in NAMES]
hf_losses = [freq['clips'][n]['compression']['hf_band_0.375_0.500_loss_pct'] for n in NAMES]
degrad = {
    'audit': 'IQ-AUDIT-003',
    'ps5_live_profile_evidence': {
        'sources': ['docs/A64.7c_ps5_stream_profile.md', 'docs/A64.24_chroma_offline_audit.md', 'docs/A64.25_hdr_output_readonly_audit.md'],
        'container_transport': 'Annex-B HEVC access units from Chiaki video callback (no PS5 PTS/DTS)',
        'codec': 'HEVC/H.265 Main10, profile_idc=2, level 5.0, 10-bit, chroma_format_idc=1 (4:2:0)',
        'coded_resolution': '1920x1088 with conformance crop bottom 4 (8 lines) -> visible 1920x1080',
        'color': 'VUI limited/video range, primaries=9 BT.2020, transfer=16 ST2084 PQ, matrix=9 BT.2020nc, chroma_loc_info_present_flag=0 -> left-sited chroma',
        'gop': 'GOP ~1850 frames (~30.8 s at 60 fps decode); keyframes IRAP 16-21',
        'fps': '59.92-60 fps decode; ~29.96-30 unique content frames/s (duplicate frames present)',
        'bitrate_measured_live': {'mean_single_session_39.5s_mbit': 8.961, 'p95_1s_window_mbit': 18.93,
                                  'note': 'live session 65720; other scenes/perf.json report ~12.9 Mbit/s average; PS5-side encoder limits well below requested 80 Mbit/s'},
        'decoder_output': 'P010 420 10-bit, FullRangeVideo=false, BT.2020/PQ attachments, ChromaLocation Left',
    },
    'simulation_profile': {
        'encoder': 'libx265 via ffmpeg, preset medium, pixel format yuv420p10le',
        'params': 'keyint=1850:min-keyint=1850:bframes=4:b-adapt=2, colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited',
        'input': '1080p clean luma from 4K LIVE-HDR (Lanczos), 30 fps, 12 frames, neutral chroma',
        'crf_search': '5-step binary search 10..38 targeting 12.9 Mbit/s (bitrate = encoded bytes*8*30/12)',
        'achieved_bitrate_mbit': {'min': min(bitrates) / 1000, 'max': max(bitrates) / 1000, 'mean': sum(bitrates) / len(bitrates) / 1000,
                                  'per_clip': {n: prep[n]['compress']['kbps'] for n in NAMES}},
        'crf_per_clip': {n: prep[n]['compress']['crf'] for n in NAMES},
        'dec_vs_clean_luma_mae_codes': {'min': min(maes), 'max': max(maes), 'mean': sum(maes) / len(maes), 'per_clip': {n: prep[n]['dec_vs_clean_MAE_codes'] for n in NAMES}},
        'compression_hf_loss_pct_0.375_0.500_cyc': {'min': min(hf_losses), 'max': max(hf_losses), 'mean': sum(hf_losses) / len(hf_losses), 'per_clip': {n: freq['clips'][n]['compression']['hf_band_0.375_0.500_loss_pct'] for n in NAMES}},
        'rate_control': 'CRF constant quality per clip; targets average bitrate, no VBV/maxrate cap modeled',
    },
    'match_to_ps5': {
        'matched': ['HEVC Main10 10-bit 4:2:0', '1080p output with PQ/BT.2020 limited-range tags', 'long GOP + B-frames', '30 fps unique content frames', 'bitrate mean 11.5-14.2 Mbit/s vs live ~9-13 Mbit/s'],
        'not_matched': ['60 fps transport with duplicate frames (simulation is 30 fps unique only)', 'chroma content (neutral chroma)', 'HUD/UI/text overlays and game-content statistics (camera/video clips only)', 'PS5 encoder exact x265 parameters/rate control (unknown; no stream dump)', 'true 4K reference (4K refs are video, not PS5 rendered frames)'],
        'bit_depth_clarification': 'The P010 decoder output format alone does not prove a 10-bit bitstream; however the live PS5 SPS parse (perf.json spsHex) confirms Main10 profile_idc=2 and spsBit=10 in docs/A64.7c; therefore 10-bit simulation is justified.',
    },
    'sensitivity_note': 'Target 12.9 Mbit/s is at the upper end of the observed live range (8.96 Mbit/s mean in the 39.5 s 65720 session, ~12.9 Mbit/s in other 6573 measurements). A lower bitrate would increase compression artifacts and the headroom for restoration.',
}
(OUT / 'degradation_profile.json').write_text(json.dumps(degrad, indent=1))
print('META_DONE')
