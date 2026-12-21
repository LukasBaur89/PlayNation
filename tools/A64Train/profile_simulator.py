"""A64.7e: Offline-Profil-Simulator (nur Konfiguration/Validierung, kein Encoding/Export/Training).
Liest v1_data_profile.json v1.0-frozen und erzeugt/validiert:
 - getrennte 59,92 Decode-/Output-fps und 29,96 uniqProc-fps (KEINE 'jeder zweite Frame'-Regel),
 - Access-Unit-Payload-Bitrate 8,96 Mbps / P95-1s 18,93 Mbps als Validierungsziel (keine Netzwerk-Simulation),
 - beobachteten Keyframe-Abstand 1850 Frames (nicht als garantierte GOP-Konstante),
 - Host-Clock-PTS synthetisch, Original-PTS/DTS unavailable,
 - Shipping-nahe libx265/ffmpeg-Argumentliste (Main10, 10 Bit 4:2:0, 1920x1080 coded 1088, limited, PQ/BT.2020).
"""
import json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROFILE = HERE / 'v1_data_profile.json'

def load_profile(p=PROFILE):
    d = json.loads(Path(p).read_text(encoding='utf-8'))
    assert d['schema'] == 'pylux.a64.v1.data_profile' and d['version'] == '1.0-frozen'
    return d

def validate_addendum(d):
    # Schema-Addendum 1: Output [1,5,540,960], 4 Delta-Logits + 1 gemeinsame Maske
    assert d['tensor_schema']['output_shape'] == [1, 5, 540, 960]
    add = HERE / 'v1_schema_addendum1.md'
    return {'output_shape': [1, 5, 540, 960], 'delta_logits': 4, 'mask_logits': 1,
            'effective_correction': 'sigmoid(m) * (0.12 * tanh(delta))',
            'equivalent_export': 'ch0..3=0.12*tanh(delta); ch4=sigmoid(m)',
            'addendum_present': add.exists()}

def build_schedule(d, duration_s=None):
    sp = d['stream_profile']
    dur = float(duration_s or sp['duration_sec'])
    dec_fps = float(sp['decode_output_fps']); uniq_fps = float(sp['uniq_proc_fps'])
    # Getrennte Raten; keine implizite Auswahlregel 'jeder zweite Decode-Frame'
    n_dec = int(math.floor(dur * dec_fps + 1e-9))
    n_uniq = int(math.floor(dur * uniq_fps + 1e-9))
    dec_t = [round(i / dec_fps, 6) for i in range(n_dec)]
    uniq_t = [round(j / uniq_fps, 6) for j in range(n_uniq)]
    assert not (dec_fps == 2 * uniq_fps and 'second_frame_rule' in sp)
    return {'duration_s': dur, 'decode_fps': dec_fps, 'uniq_fps': uniq_fps,
            'decode_count': n_dec, 'uniq_count': n_uniq,
            'decode_times_head': dec_t[:3], 'decode_times_tail': dec_t[-2:],
            'unique_times_head': uniq_t[:3], 'unique_times_tail': uniq_t[-2:],
            'rule': 'separate event schedules; upstream unique-ID/decimation logic required; no hardcoded every-second-frame rule',
            'timestamp_source': 'host_clock_synthetic', 'original_pts_dts_available': False,
            'network_simulation': 'not derived from AU payload rate'}

def encode_args(d):
    sp = d['stream_profile']
    # libx265/ffmpeg Argumente fuer Offline-Profil-Simulation (nicht ausgefuehrt)
    avg_bps = int(round(float(sp['access_unit_payload_bitrate_avg_mbps']) * 1_000_000))
    keyint = int(sp['keyframe_distance_observed_frames'])
    x265 = (f"keyint={keyint}:min-keyint={keyint}:bframes=4:b-adapt=2:"
            "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:"
            "profile=main10")
    return {
        'note': 'argument template only; x265 ABR target is an approximation, measured AU rate is validated separately',
        'ffmpeg': ['ffmpeg', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', '1920x1080', '-r', str(sp['decode_output_fps']),
                   '-color_primaries', 'bt2020', '-color_trc', 'smpte2084', '-colorspace', 'bt2020nc', '-color_range', 'tv',
                   '-i', '<stream.yuv>', '-c:v', 'libx265', '-preset', 'medium', '-pix_fmt', 'yuv420p10le',
                   '-b:v', str(avg_bps), '-x265-params', x265, '<out.hevc>'],
        'coded_width': sp['coded_resolution'][0], 'coded_height_padded': sp['coded_height_padded'],
        'keyint_observed_frames': keyint,
        'keyframe_rule': 'observed distance between 2 IRAPs; not guaranteed constant GOP length',
        'bitrate_validation_targets_mbps': {
            'avg_au_payload': sp['access_unit_payload_bitrate_avg_mbps'],
            'p95_1s_window': sp['access_unit_payload_bitrate_p95_1s_mbps'],
            'definition': sp['bitrate_definition']},
        'x265_params': x265,
    }

def validate_manifest_fields(d):
    req = set(d['dataset_manifest_required_fields'])
    must = {'source_sequence','source_url','license','license_scope','commercial_training_allowed',
            'color_space','transfer_function','matrix_coefficients','range','bit_depth','pixel_format',
            'width','height','fps','frame_mapping','split','working_domain','simulated_profile',
            'timestamp_source','original_pts_dts_available'}
    missing = sorted(must - req)
    return {'required_fields': len(req), 'missing_required': missing, 'passed': not missing}

def main():
    d = load_profile(Path(sys.argv[1]) if len(sys.argv) > 1 else PROFILE)
    rep = {
        'simulator': 'A64.7e offline profile simulator (no encode/export/training)',
        'profile_version': d['version'], 'model': d['model'],
        'addendum': validate_addendum(d),
        'manifest_validation': validate_manifest_fields(d),
        'schedule_measured_span': build_schedule(d),
        'schedule_short_test': build_schedule(d, 2.0),
        'encode_template': encode_args(d),
        'limitations': d['stream_profile']['limitations'],
    }
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if out:
        out.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding='utf-8')
    assert rep['manifest_validation']['passed']
    assert rep['addendum']['addendum_present']

if __name__ == '__main__':
    main()
