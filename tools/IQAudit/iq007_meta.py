import json, datetime
from pathlib import Path
OUT = Path(r'F:\a64data\iq007_out'); OUT.mkdir(parents=True, exist_ok=True)
edge = json.loads((OUT / 'edge_forensics.json').read_text())
syn = json.loads((OUT / 'synthetic_validation.json').read_text())

schema = {
    'schema_name': 'iq007_pair_evaluation', 'version': '1.0', 'generated': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'produced_by': 'tools/quality_capture/evaluate_pair.py',
    'description': 'Output schema for offline paired reference evaluation (PS5 reference + Remote-Play capture). All metrics are categorized by measurement class; LPIPS is null/NOT_MEASURED unless a real LPIPS backend produced it.',
    'top_level': {
        'audit': 'string (IQ-AUDIT-007)', 'framework': 'string', 'origin': 'enum[pc_proxy, ipad_pre_metalfx, ipad_original]',
        'inputs': {'ref': {'path': 'string', 'sha256': 'hex', 'size_bytes': 'int'}, 'cap': {'path': 'string', 'sha256': 'hex', 'size_bytes': 'int'}},
        'evaluation_grid': '[width, height] pixels', 'measurement_domains': 'object: which domain each metric family belongs to',
        'status': 'enum[VALID_PAIR, PROXY_ONLY, HDR_UNVERIFIED, REJECTED]',
        'data_use_status': 'enum[REAL_GAME_PROXY, IPAD_PRE_METALFX, IPAD_ORIGINAL]',
        'stages': {
            'stage_proxy_sr_evaluation': {'approved': 'bool', 'requires': 'PS5 reference + PC Remote Play proxy + HDR metadata verified (PQ+BT.2020+>=10bit both) + sync_ok + geometry_ok + origin=pc_proxy; proxy-SR evaluation only, never production approval'},
            'stage_ipad_pipeline_evaluation': {'approved': 'bool', 'requires': 'approved iPad original pre-MetalFX frames + PS5 reference + HDR verified + sync/geometry'},
            'stage_production_training_approved': {'approved': 'bool (default false)', 'requires': 'VALID_PAIR (iPad original frames) + HDR verified + sync/geometry + explicit --production-approval; never automatic'},
        },
        'probe': {'ref': 'probe_media.probe() dict', 'cap': 'probe_media.probe() dict'},
        'alignment': {'stats': {'offset_start_s': 'float', 'offset_end_s': 'float', 'drift_ppm': 'float', 'mean_corr': 'float', 'overlap_fraction_of_ref': 'float', 'frac_corr_ge_0.85': 'float', 'frac_corr_lt_0.60': 'float'},
                      'geometry': {'ref_active_bbox': 'x0,x1,y0,y1 fractions', 'cap_active_bbox': 'fractions', 'aspect_diff_pct': 'float', 'geometry_ok': 'bool'},
                      'sync_ok': 'bool', 'mismatch_detected': 'bool'},
        'geometry_processing': {'ref_crop_filter': 'ffmpeg filter or null', 'cap_crop_filter': 'ffmpeg filter or null'},
        'normalization_report': {'working_space': 'string', 'mixed_hdr_sdr': 'bool', 'color_domain_match': 'bool', 'hdr_verified_both': 'bool', 'warnings': 'list[string]', 'assumptions': 'list[string]', 'ref_meta': 'object', 'cap_meta': 'object'},
        'detail': {'status': 'enum[EVALUATED, NOT_EVALUATED]', 'frames': 'int',
                   'mean': {'psnr_db': 'float', 'ssim': 'float', 'hf_err_rms': 'float', 'hf_err_rel_ref': 'float', 'grad_mean_eval/ref': 'float', 'grad_energy_ratio': 'float', 'edge_sharpness_ratio_top10pct': 'float', 'halo_mean': 'float', 'halo_p95': 'float', 'halo_p99': 'float'},
                   'lpips': {'lpips': 'float or null', 'status': 'enum[MEASURED, NOT_MEASURED]', 'backend': 'string/null', 'note': 'string'},
                   'per_frame': 'list[{ref_t, cap_t, psnr_db, ssim, color_luma_bias_codes}]'},
        'colour': {'status': 'enum[EVALUATED, NOT_EVALUATED]', 'frames': 'int', 'mean': {'rgb_mean_bias_R/G/B_codes': 'float', 'rgb_rmse_R/G/B_codes': 'float', 'luma_bias_codes': 'float', 'luma_rmse_codes': 'float', 'cb_bias_codes': 'float', 'cr_bias_codes': 'float', 'cb_rmse_codes': 'float', 'cr_rmse_codes': 'float', 'chroma_magnitude_ratio': 'float', 'deltaE_ITP': 'null (NOT_IMPLEMENTED)'}},
        'temporal': {'status': 'enum[EVALUATED, NOT_EVALUATED, SKIPPED]', 'start_ref_s': 'float', 'start_cap_s': 'float', 'fps': 'int', 'size': '[w,h]',
                     'metrics': {'frames_analyzed': 'int', 'flicker_error_mean_codes': 'float', 'flicker_error_p95_codes': 'float', 'ref_motion_mean_codes': 'float', 'flicker_rel_motion': 'float', 'static_ghosting_mean_codes': 'float', 'temporal_delta_corr_mean': 'float/null', 'per_frame': 'list'}},
        'warnings': 'list[string]',
    },
    'stage_rules': {
        'HDR_dataset_acceptance': 'hdr_verified (PQ + BT.2020 + >=10 bit) on BOTH files; otherwise status HDR_UNVERIFIED and all stages approved=false',
        'PROXY_ONLY': 'valid PS5 reference + PC Remote Play proxy pair with HDR verified + sync/geometry ok: only stage_proxy_sr_evaluation may be true; NOT production',
        'VALID_PAIR': 'iPad original frames + PS5 reference + HDR verified + sync/geometry ok; production training still requires explicit --production-approval',
        'REJECTED': 'probe failure, sync/geometry gate failure or content mismatch: no metrics evaluation',
    },
}
(OUT / 'pair_evaluation_schema.json').write_text(json.dumps(schema, indent=1))

metrics = {
    'audit': 'IQ-AUDIT-007', 'version': '1.0', 'generated': schema['generated'],
    'measurement_classes': {
        'reference': 'PS5 4K reference recording (ground truth source of the pair)',
        'proxy_input': 'PC Remote Play capture (or approved iPad pre-MetalFX frames): evaluated reconstruction vs reference',
        'display_capture_domain': 'SDR screen recordings/screenshots: never used for HDR/quality claims',
        'tool_validation': 'synthetic fixtures: prove tool mechanics only, never real quality gains',
    },
    'alignment_metrics': {
        'offset_start_s/offset_end_s': {'definition': 'linear-fit temporal offset of capture relative to reference (cap_time = ref_time - offset)', 'unit': 's', 'source': 'align_pairs.py', 'class': 'reference/alignment'},
        'drift_ppm': {'definition': 'relative drift of offset over reference frames (lag frames per ref frame * 1e6)', 'unit': 'ppm', 'class': 'reference/alignment'},
        'mean_corr/median_corr/p05_corr': {'definition': 'Pearson correlation of 32x18 luma+gradient feature vectors at matched frames (30 Hz analysis grid)', 'unit': '0..1', 'class': 'reference/alignment'},
        'overlap_fraction_of_ref': {'definition': 'fraction of reference analysis frames with an in-range capture partner', 'class': 'reference/alignment'},
        'geometry_ok': {'definition': 'active content aspect difference <=2% and active area >=80% width/height', 'class': 'reference/alignment'},
        'sync_gates': {'mean_corr_min': 0.85, 'overlap_fraction_min': 0.80, 'abs_drift_ppm_max': 2000.0, 'frac_corr_ge_0.85_min': 0.80, 'frac_corr_lt_0.60_max': 0.05, 'max_low_corr_run_s': 1.0, 'mismatch_mean_corr_below': 0.60},
    },
    'detail_metrics': {
        'evaluation_domain': 'luma = 0.2627R+0.678G+0.0593B of RGB codes converted to the reference transfer curve (PQ or SDR) after colour normalization; data_range=1.0; grids 2732x1537 default',
        'psnr_db': {'definition': '10*log10(data_range^2 / MSE) on aligned luma code frames', 'unit': 'dB', 'class': 'computable metric vs reference'},
        'ssim': {'definition': 'global mean SSIM, uniform 8x8 window, K1=0.01, K2=0.03, data_range=1.0, valid border trimmed', 'unit': '0..1', 'class': 'computable metric vs reference'},
        'hf_err_rms / hf_err_rel_ref': {'definition': 'RMS of (high-pass(eval) - high-pass(ref)) with high-pass = x - 3x3 box blur; relative = hf_err_rms / RMS(high-pass(ref))', 'class': 'computable metric vs reference'},
        'grad_energy_ratio': {'definition': 'mean gradient magnitude of eval / reference (central difference)', 'class': 'computable metric vs reference'},
        'edge_sharpness_ratio_top10pct': {'definition': 'mean gradient magnitude on top-10% reference-gradient pixels: eval / reference', 'class': 'computable metric vs reference'},
        'halo_mean/p95/p99': {'definition': 'overshoot+undershoot of eval beyond local 5x5 reference min/max', 'unit': 'luma code units', 'class': 'computable metric vs reference'},
        'lpips': {'definition': 'Learned Perceptual Image Patch Similarity. ONLY reported if a real LPIPS backend/weights were executed; otherwise value=null, status=NOT_MEASURED. No Laplacian/gradient proxy may be reported as LPIPS.', 'status_values': ['MEASURED', 'NOT_MEASURED'], 'class': 'computable metric (if backend available)'},
    },
    'colour_metrics': {
        'domain': 'RGB code arrays in the reference transfer domain after normalization to BT.2020 linear working space; no colorimetric reference claim',
        'rgb_mean_bias_X_codes / rgb_rmse_X_codes': {'definition': 'mean bias and RMSE per R/G/B channel, normalized difference * 1023', 'class': 'colour bias proxy'},
        'luma_bias/rmse_codes': {'definition': 'BT.2020 luma (0.2627R+0.678G+0.0593B in code domain), *1023', 'class': 'colour bias proxy'},
        'cb_bias/cr_bias, cb_rmse/cr_rmse_codes': {'definition': 'Cb=(B-Y)/1.8814, Cr=(R-Y)/1.4746 in code domain, *1023', 'class': 'colour bias proxy'},
        'chroma_magnitude_ratio': {'definition': 'mean sqrt(Cb^2+Cr^2) eval / reference', 'class': 'colour bias proxy'},
        'deltaE_ITP': {'definition': 'NOT_IMPLEMENTED in v1; optionally added later with ICtCp conversion and fixed white; never guessed', 'class': 'colorimetric difference'},
        'normalization': {'rule': 'Metadata-driven transfer/primaries/range; PQ -> BT.2020 linear (1.0=10000 nits); SDR -> relative linear; mixed HDR/SDR maps SDR white with explicit sdr_white_nits=203 default and flags warning; unknown metadata -> NOT_EVALUATED'},
    },
    'temporal_metrics': {
        'method': 'frame-aligned temporal differences at temporal_fps (no optical flow/motion compensation); frames decoded in sequence within the overlap at reduced resolution (<=960 wide)',
        'flicker_error_mean_codes': {'definition': 'mean |(eval_t - eval_t-1) - (ref_t - ref_t-1)| * 1023', 'class': 'computable metric vs reference'},
        'flicker_rel_motion': {'definition': 'flicker_error / mean |ref_t - ref_t-1|', 'class': 'computable metric vs reference'},
        'static_ghosting_mean_codes': {'definition': 'mean |eval_t - eval_t-1| *1023 inside pixels where |ref_t - ref_t-1| < 0.002 (static in reference)', 'class': 'ghosting/static flutter proxy'},
        'temporal_delta_corr_mean': {'definition': 'mean Pearson correlation between eval and ref temporal deltas', 'class': 'temporal consistency proxy'},
    },
    'release_stage_gates': {
        'stage_proxy_sr_evaluation': {'approved_if': 'probe_ok AND hdr_verified_both(PQ+BT.2020+>=10bit) AND sync_ok AND geometry_ok AND origin=pc_proxy', 'meaning': 'evaluate whether a method applied to PC Remote Play proxy improves toward PS5 reference; NOT production approval'},
        'stage_ipad_pipeline_evaluation': {'approved_if': 'probe_ok AND hdr_verified_both AND sync_ok AND geometry_ok AND origin in (ipad_pre_metalfx, ipad_original)', 'meaning': 'evaluate actual iPad input pipeline using original pre-MetalFX frames'},
        'stage_production_training_approved': {'approved_if': 'status=VALID_PAIR (origin=ipad_original) AND hdr_verified_both AND sync_ok AND geometry_ok AND explicit --production-approval', 'meaning': 'production model training release; never automatic, never implied by proxy results'},
    },
    'known_limitations_v1': ['LPIPS not measured offline (no backend/weights) -> field null', 'deltaE_ITP not implemented', 'temporal metrics frame-aligned without optical flow', 'RGB extraction uses ffmpeg swscale with metadata-driven transfer/primaries; verify on first real pair', 'synthetic validation proves mechanics only, not real quality gains', 'mixed HDR/SDR needs explicit SDR white assumption (default 203 nits)'],
}
(OUT / 'metric_definitions.json').write_text(json.dumps(metrics, indent=1))

go = {
    'audit': 'IQ-AUDIT-007', 'edge_audit': 'EDGE-001', 'generated': schema['generated'],
    'baseline_app': '6573 unchanged and active; no build, no install, no Swift/Metal/CoreML change, no training on real data',
    'edge_001': {
        'status': 'RESOLVED — intentional shipping store edge blend, not a defect',
        'root_cause': 'px_store_p010_neutral (and luma/chroma split variants) edges: for x in 0..11 and x>W-13 the store blends border pixels toward clamped interior column 12 / W-13 with weight x/12 or (W-1-x)/12 (patch 6449). final16.raw is the pre-store dump; P010 is post-store. Initial IQ-006 model omitted this blend and therefore saw border differences.',
        'not_a_bug_in': ['pitch/stride (final16 pitch 21856 = 2732*8; P010 pitch 5504 bytes, 20 zero padding samples, left-aligned)', 'final16 dump size/layout', 'coordinate convention/row order (global shift tests fail)', 'RGB->Y/CbCr conversion (exact model matches everywhere)'],
        'verification': {
            'simple_model_without_edge_blend': edge['simple_model_vs_shotY'],
            'exact_store_model_with_edge_blend': {'Y': edge['exact_store_model_vs_shotY'], 'Cb': edge['exact_store_model_vs_shotC']['cb_full'], 'Cr': edge['exact_store_model_vs_shotC']['cr_full']},
            'pitch_layout_checks': edge['files_and_layout'],
            'edge_example_check': edge['edge_semantics']['example_check'],
        },
        'shipping_effect': 'Outer 12 horizontal pixel columns of the P010 output intentionally cross-fade toward interior; not visible in central area; no app change requested.',
        'app_change': 'NONE',
    },
    'iq007_framework': {
        'status': 'GO — tools implemented & synthetic-validated offline; ready for first proper PS5-4K-reference + PC-Remote-Play pair',
        'tools': ['tools/quality_capture/evaluate_pair.py', 'color_normalize.py', 'compare_detail.py', 'compare_temporal.py', 'edge_forensics.py'],
        'synthetic_validation': {'all_pass': syn['all_pass'], 'unit_checks_all_pass': syn['unit_checks_all_pass'], 'evaluation_checks_all_pass': syn['evaluation_checks_all_pass'],
                                 'purpose': 'synthetic tool verification only; no real quality gain is claimed'},
        'lpips_rule': 'LPIPS is null/NOT_MEASURED unless a real backend is executed; no proxy is ever labelled LPIPS',
        'release_stages': metrics['release_stage_gates'],
    },
    'current_data_state': {'accepted_pairs': 0, 'real_pair_evaluations_run': 0,
                           'note': 'Available GTA-6 Photo-Mode frame and RecordIt clips remain single-side only (HDR_UNVERIFIED); evaluate_pair.py has not been run on a real pair yet'},
    'next_step': {
        'required_input': 'Two original files per scene: PS5 4K manual gameplay recording (USB export, unmodified) + Windows PC PS Remote Play captured with OBS (MKV, 1920x1080 60fps, no scaling, HEVC Main10/P010 only if source truly HDR, else SDR labelled). No RecordIt/iPad screen recordings/screenshots as pair substitutes.',
        'after_capture': 'Run tools/quality_capture/validate_capture.py (IQ-005) and tools/quality_capture/evaluate_pair.py --origin pc_proxy --ref ... --cap ... --out ...; if status PROXY_ONLY + stage_proxy_sr_evaluation approved -> proxy-SR evaluation may begin; production training stays locked until VALID_PAIR (approved iPad pre-MetalFX frames) + explicit approval.',
    },
    'decisions': {'EDGE-001': 'RESOLVED (no open border bug; intentional 12-px edge blend in store, reproduced <1 code)', 'IQ-AUDIT-007': 'GO completed', 'further_unaimed_captures': 'NO-GO', 'new_training': 'LOCKED', '6573': 'UNCHANGED ACTIVE', 'build_install': 'NOT APPROVED'},
}
(OUT / 'go_no_go.json').write_text(json.dumps(go, indent=1))
print('IQ007_META_DONE')
print('edge exact Y', edge['exact_store_model_vs_shotY']['full'], 'edge exact Y border', edge['exact_store_model_vs_shotY']['edge_columns_0_11_and_2720_2731'])
print('syn all_pass', syn['all_pass'])
