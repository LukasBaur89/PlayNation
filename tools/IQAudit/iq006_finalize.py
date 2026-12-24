import hashlib, json, datetime
from pathlib import Path

OUT = Path(r'F:\a64data\iq006\out')
PHOTO = Path(r'F:\a64data\iq005_photo_mode')
REC = Path(r'F:\a64data\iq005_input\screen_recordings')
REMOTE = Path(r'F:\a64data\iq005_remote')
RECORDIT_META = Path(r'F:\a64data\iq005_recordit')

def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def finfo(p, extra=None):
    p = Path(p)
    d = {'path': str(p), 'exists': p.exists(), 'size_bytes': p.stat().st_size if p.exists() else None,
         'sha256': sha(p) if p.exists() and p.stat().st_size < 80e6 else None,
         'mtime': datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S') if p.exists() else None}
    if p.exists() and p.stat().st_size >= 80e6:
        d['sha256_note'] = 'skipped for >80MB (not required)'
    if extra: d.update(extra)
    return d

integ = json.loads((OUT / 'gta6_frame_integrity.json').read_text())
hpro = json.loads((OUT / 'gta6_hdr_signal_profile.json').read_text())
chroma = json.loads((OUT / 'gta6_chroma_profile.json').read_text())
freq = json.loads((OUT / 'gta6_frequency_profile.json').read_text())
recs = json.loads((OUT / 'recordit_motion_screening.json').read_text())

# ---------------- provenance ----------------
prov = {'audit': 'IQ-AUDIT-006', 'generated': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'measurement_classes': {
            'signal': 'derived from internal linear RGBA16F signal / P010 output of the running PS5 stream on 6573; nominal signal luminance (1000-nit units); NOT a photometric display measurement',
            'display_capture_domain': 'SDR 8-bit screen recording / iPad display screenshots; brightness/gamma are display/capture artifacts; NOT HDR signal and NOT ground truth',
            'reference_visual_only': 'visual/motion reference without paired reference or ground truth; no quality/P SNE claim',
        },
        'app_state': {'version': '6573 (unchanged, active)', 'build_or_install_done': False, 'swift_metal_coreml_changes': False,
                      'capture_mechanism': 'existing diagnostic px.freeze=1 + Documents/shotflag (no code change); params.txt and diag files removed after capture; prefs/perf verified restored',
                      'prefs_after': json.loads((PHOTO / 'capture.json').read_text()).get('prefs_after'),
                      'perf_after': json.loads((PHOTO / 'capture.json').read_text()).get('perf_after')},
        'materials': {
            'recordit_screen_recordings': [finfo(REC / fn, {'classification': 'single_side=true, pair_status=NONE, status=HDR_UNVERIFIED, allowed_use=visual_motion_reference_only_not_training', 'measurement_class': 'display_capture_domain', 'original_download': 'C:\\Users\\Tt89\\Downloads\\RecordIt-*.mp4 (copied unchanged 24.12.2026 18:29)',
                                                         'scene': sc}) for sc, fn in [('scene1_night', 'scene1_night_recordit.mp4'), ('scene2_day_waterfront', 'scene2_day_waterfront_recordit.mp4'), ('scene3_city_street', 'scene3_city_street_recordit.mp4')]],
            'gta6_photo_mode_frame': [finfo(PHOTO / fn, {'classification': 'REAL_GAME_SINGLE_FRAME_REFERENCE (single frame, no 4K reference, no pair)', 'measurement_class': 'signal'}) for fn in ['final16.raw', 'shotY.raw', 'shotC.raw', 'shotmeta.json', 'final16.json', 'capture.json', 'photo_mode_stats.json']],
            'photo_mode_image_files': [finfo(PHOTO / fn, {'classification': 'REAL_GAME_SINGLE_FRAME_REFERENCE (render)', 'measurement_class': 'display_capture_domain (gamma-2.2 preview of signal)'}) for fn in ['photo_mode_preview.jpg', 'photo_mode_crop_1to1.png', 'rois_overlay.jpg'] if (PHOTO / fn).exists()],
            'remote_ipad_stream_screenshots': {
                'method': 'pymobiledevice3 developer dvt screenshot of iPad running 6573 Remote Play; SDR display capture; visual/motion reference only',
                'night_scene': {'frames': 14, 'duration_logged_s': 84.2, 'mean_consecutive_diff_0_255': 7.62, 'first_last_diff': 13.21,
                                'metadata': str(REMOTE / 'night_scene' / 'metadata.json'), 'frames_dir': str(REMOTE / 'night_scene' / 'frames'), 'raw_png_moved_to': 'D:\\a64data\\iq005_remote_raw\\night_scene'},
                'scene2_day_waterfront': {'frames': 1, 'note': 'scene window too short; iPad Control Center overlay visible on right side', 'file': str(REMOTE / 'scene2_day_water' / 'screenshot_with_controlcenter_overlay.png')},
                'scene3_city_street': {'frames': 16, 'usable_city_street_frames': '0..6', 'note': 'from frame 7 on iPad switched to RecordIt app UI (player/file list); metadata', 'frames_dir': str(REMOTE / 'scene3_city_street' / 'frames'), 'raw_png_moved_to': 'D:\\a64data\\iq005_remote_raw\\scene3_city_street'},
            },
        },
        'scripts': ['tools/IQAudit/iq006_photo_frame.py (photo frame signal/ROI analysis)', 'tools/IQAudit/iq006_recordit.py (RecordIt domain screening)', 'tools/quality_capture/remote_ipad_screens.py', 'tools/quality_capture/remote_ipad_process.py', 'tools/quality_capture/remote_photo_capture.py', 'tools/quality_capture/remote_photo_analyze.py', 'tools/quality_capture/screen_recording_analyze.py'],
        'provenance_limitations': ['RecordIt files are copies of the user-attached Downloads RecordIt-*.mp4 (iPad screen recorder, SDR 8-bit); they are not original PS5/PC capture files.',
                                    'Photo-mode frame dumped from the already installed 6573 via its pre-existing diagnostic freeze/shotflag path; no new export function was built.',
                                    'Photo mode may apply game-internal processing; not verified.',
                                    'Remote screenshot captures happened while the user switched scenes live; scene2 was missed except one screenshot; scene3 later shows the RecordIt app UI.']}
(OUT / 'capture_provenance.json').write_text(json.dumps(prov, indent=1))

# ---------------- capture gap report ----------------
ls = hpro['luma_nits']
gap = {
    'audit': 'IQ-AUDIT-006',
    'generated': prov['generated'],
    'status': 'NO_ACCEPTED_CAPTURE_PAIR (0 pairs; captures remain single-side only)',
    'summary': 'Available real-game material: one GTA-6 photo-mode final signal frame (final16 linear + P010) and three RecordIt SDR screen recordings (iPad display, 1280x960, 8-bit BT.709) plus sparse iPad display screenshots. None is a valid PS5-4K-reference + PC-Remote-Play pair.',
    'gaps': [
        {'id': 'G1_no_ps5_4k_reference', 'severity': 'blocking_for_training', 'detail': 'No PS5 4K reference recordings (manual 4K gameplay via Media Gallery/USB export) exist.', 'impact': 'No high-resolution ground truth; PSNR/LPIPS/SR training/evaluation impossible.'},
        {'id': 'G2_no_pc_remote_play_capture', 'severity': 'blocking_for_pair', 'detail': 'No PC official PS Remote Play + OBS MKV capture exists (the PC has neither PS Remote Play nor OBS installed; none was used).', 'impact': 'No paired Remote-Play stream; no sync/geometry/drift QA possible.'},
        {'id': 'G3_recordit_is_display_screen_recording', 'severity': 'blocking_for_hdr_and_training', 'detail': 'The 3 supplied clips are iPad display screen recordings (RecordIt): 1280x960 (content 1280x720 + letterbox), 59.6 fps, HEVC Main 8-bit yuvj420p BT.709/sRGB, ~3.1 Mbit/s, SDR.', 'impact': 'HDR/PQ/10-bit unverified; screen-capture tonemapping makes the video look brighter than the actual stream (user note); cannot be used as HDR signal, color/exposure reference, or training/eval data.'},
        {'id': 'G4_photo_frame_is_final_output_only', 'severity': 'blocking_for_sr_reference', 'detail': 'The GTA-6 photo-mode frame is the final 6573 output after MetalFX Spatial + neutral P010 store (P010 2732x1537 10-bit + final16 RGBA16F linear). There is no pre-MetalFX 1080p decoder input and no 4K reference target.', 'impact': 'Signal/HDR/chroma/frequency profile is valid; cannot measure reconstruction error, MetalFX detail loss, or train/evaluate SR.'},
        {'id': 'G5_photo_mode_game_processing_unknown', 'severity': 'moderate', 'detail': 'GTA-6 photo mode may apply in-game image processing/pausing; unknown and undocumented.', 'impact': 'Do not over-generalize photo-mode signal statistics to normal gameplay.'},
        {'id': 'G6_display_vs_signal', 'severity': 'note_for_interpretation', 'detail': 'All nits are nominal signal values derived from internal linear RGBA16F (1.0=1000 nits), not photometric panel measurements. perf edrCur=3.90 is an EDR headroom ratio, not 390 or 3900 physical nits.', 'impact': 'Do not convert signal nits to physical display brightness; brightness judgments require photometric display measurement.'},
        {'id': 'G7_no_raw_temporal_sequence', 'severity': 'blocking_for_temporal_work', 'detail': 'Only one raw final signal frame (photo mode) exists; remote captures are sparse display screenshots (0.17 fps) and RecordIt is SDR screen recording, not raw P010 sequence.', 'impact': 'No temporal/flicker/decoder-stability analysis on raw PS5 signal.'},
        {'id': 'G8_ipad_pre_metalfx_frames_missing', 'severity': 'future_prerequisite', 'detail': 'No original decoded P010 frames before MetalFX from the iPad app; a separate diagnostic export function would need approval.', 'impact': 'Final production-grade training pairs still need a real PS5 4K reference + approved pre-MetalFX stream/decoder frame export.'},
        {'id': 'G9_scene2_remote_capture_incomplete', 'severity': 'minor', 'detail': 'Remote screenshot sequence missed scene 2 except one frame with Control Center overlay; scene 3 screenshots later show the RecordIt app UI. RecordIt videos cover the full scenes though.', 'impact': 'Remote screenshots are only partial visual documentation; no training impact.'},
    ],
    'what_data_is_sufficient_for': ['Real-game single-frame signal/HDR/chroma/frequency profile (GTA-6 photo mode, tagged signal)',
                                    'Real-game domain screening of three scenes (motion intensity, camera/object motion, cuts, duplicates, encoding artifact proxy, suitable windows for future capture)',
                                    'Baseline reference for later comparison once proper 4K/PC pairs exist'],
    'what_data_is_not_sufficient_for': ['Any SR/restoration training or evaluation', 'PSNR/LPIPS/SSIM vs 4K reference', 'MetalFX quality loss/gain claims', 'HDR/color/exposure conclusions from RecordIt/screen recordings', 'Physical display brightness/photometric claims'],
    'missing_for_training': 'Two original files per scene: PS5 manual 4K gameplay recording exported to USB (unmodified) + Windows PC official PS Remote Play window captured by OBS to MKV (1920x1080, 60fps, no scaling, HEVC Main10/P010 if source truly HDR, else SDR labelled); same gameplay interval with motion sync pattern; no RecordIt/iPad screen recordings/screenshots as substitutes.',
    'signal_profile_available': {'luma_nits': {k: ls[k] for k in ('mean', 'p0.1', 'p1', 'p5', 'p50', 'p95', 'p99', 'p99.9', 'max')},
                                 'highlight_fraction': hpro['highlight_fraction'], 'integrity': integ['verdict'], 'p010_vs_final16_consistency': {k: integ['final16_to_p010_consistency'][k] for k in ('y_code_diff_mean_abs', 'cb_code_diff_mean_abs', 'cr_code_diff_mean_abs')}},
    'accepted_training_pairs': 0, 'accepted_single_side_recordings': 3,
}
(OUT / 'capture_gap_report.json').write_text(json.dumps(gap, indent=1))

# ---------------- go/no-go ----------------
# summarize some recordit metrics
rec_sum = {}
for sc, v in recs['clips'].items():
    rec_sum[sc] = {'duration_s': v['duration_s'], 'frame_diff_mean_0_255': round(v['motion']['frame_diff_mean_0_255'], 2),
                   'camera_shift_720p_px_per_0_1s_mean': round(v['motion']['camera_shift_720p_px_per_frame_mean'], 2),
                   'object_residual_mean': round(v['motion']['object_residual_diff_mean'], 2),
                   'candidate_cuts_s': v['motion']['candidate_cuts_s'], 'duplicate_fraction_native': v['duplicates_native_from_probe'].get('duplicate_fraction'),
                   'unique_fps_native': v['duplicates_native_from_probe'].get('unique_fps'),
                   'block_edge_ratio_mean': round(v['compression_artifact_profile_native_1280x720']['block_edge_ratio_mean_of_samples'], 4),
                   'best_future_capture_windows': [{'start_s': c['start_s'], 'end_s': c['end_s'], 'score': round(c['score'], 2)} for c in v['suitable_sections_for_future_capture'][:3]]}
go = {
    'audit': 'IQ-AUDIT-006',
    'title': 'Real-Game Signal Quality Audit (GTA-6 photo-mode raw final frame + RecordIt domain screening)',
    'generated': prov['generated'],
    'baseline_app': '6573 unchanged and active; no build/install; no Swift/Metal/CoreML changes; no training runs; capture prefs restored/verified',
    'decisions': {
        'iq_audit_006_real_game_signal_audit': 'GO — completed offline on available GTA-6 photo-mode frame and RecordIt clips',
        'training': 'LOCKED — no accepted PS5-4K-reference/PC-Remote-Play pair exists (0 accepted pairs)',
        'further_unaimed_captures': 'NO-GO — no more screenshots/identical photo-mode frames without a concrete hypothesis',
        'recordit_clips': 'HDR_UNVERIFIED, single_side=true, allowed_use=visual_motion_reference_only_not_training (no proxy-SR evaluation)',
        'gta6_photo_frame': 'REAL_GAME_SINGLE_FRAME_REFERENCE — signal/HDR audit only, not ground truth',
        'next_prerequisite': 'proper original two-file capture per scene: PS5 4K manual recording via USB + Windows PC PS Remote Play captured with OBS (MKV, no scaling, no screen recorder); follow IQ-AUDIT-005 protocol',
    },
    'measurement_class_rules': {'signal': 'internal linear RGBA16F / P010 output; nominal signal luminance; not photometric',
                                'display_capture_domain': 'SDR screen recordings/screenshots; display/capture artifacts (brightness looks brighter than actual stream per user)',
                                'reference': 'no ground-truth reference pair exists in this audit'},
    'key_results': {
        'signal_integrity': {'nan_inf': 0, 'clipping_linear_gt1': integ['signal_integrity']['clipping_linear_gt1'], 'p010_out_of_range': integ['p010_integrity']['c10_outside_64_960'] + int(integ['p010_integrity']['y10_le_64_frac'] * 0) , 'final16_vs_p010_mae_codes': {'y': round(integ['final16_to_p010_consistency']['y_code_diff_mean_abs'], 3), 'cb': round(integ['final16_to_p010_consistency']['cb_code_diff_mean_abs'], 3), 'cr': round(integ['final16_to_p010_consistency']['cr_code_diff_mean_abs'], 3)}},
        'hdr_signal_luma_nits': {k: round(ls[k], 3) for k in ('mean', 'p0.1', 'p1', 'p5', 'p50', 'p95', 'p99', 'p99.9', 'max')},
        'highlight_shares': {k: round(v, 6) for k, v in hpro['highlight_fraction'].items()},
        'black_level': {'p0.1_nits': hpro['black_level']['p0_1_nits'], 'p1_nits': hpro['black_level']['p1_nits'], 'frac_lt_1nit': hpro['black_level']['frac_lt_1nit'], 'p010_y_le_64_frac': hpro['black_level']['p010_y_le_64_frac']},
        'chroma_p010': {'cb_mean': round(chroma['chroma_plane']['cb_stats_codes']['mean'], 3), 'cr_mean': round(chroma['chroma_plane']['cr_stats_codes']['mean'], 3),
                        'cb_range': chroma['chroma_plane']['cb_codes_range'], 'cr_range': chroma['chroma_plane']['cr_codes_range'],
                        'cb_std': round(chroma['chroma_plane']['cb_std_vs_512'], 3), 'cr_std': round(chroma['chroma_plane']['cr_std_vs_512'], 3)},
        'frequency_global': {'hf_fraction_gt_0_375': round(freq['global']['high_freq_fraction_gt_0_375'], 6), 'gradient_pq_codes_mean': round(freq['global']['gradient_pq_codes']['mean'], 3), 'local_contrast_8x8_pq_codes': round(freq['global']['local_contrast_8x8_pq_codes'], 3)},
        'regional_highlights': {k: {'luma_nits_mean': round(freq['regional'][k]['luma_nits_mean'], 2), 'hf_gt_0_25': round(freq['regional'][k]['hf_fraction_gt_0_25'], 5), 'gradient_mean': round(freq['regional'][k]['gradient_pq_codes']['mean'], 2)} for k in freq['regional']},
        'recordit_screening': rec_sum,
    },
    'quality_claims': {'image_quality_gain_claimed': False, 'psnr_against_4k_reference': None, 'metalfx_loss_gain_claim': 'not assessable (no pre-MetalFX input/reference)', 'display_vs_signal': 'all nits are nominal signal values; edrCur 3.90 is a ratio, not physical nits'},
    'limitations': ['Single photo-mode frame only; photo mode may include game-internal processing', 'RecordIt clips are SDR 8-bit 1280x960 screen recordings with display-capture brightness artifact; not HDR/training data', 'No pre-MetalFX input, no 4K reference, no temporal raw sequence'],
}
(OUT / 'go_no_go.json').write_text(json.dumps(go, indent=1))
print('FINALIZE_DONE')
print('PROV materials', len(prov['materials']['recordit_screen_recordings']))
