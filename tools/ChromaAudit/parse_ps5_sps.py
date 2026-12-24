import json, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
perf = json.load(open(r'D:\a64data\chroma_audit\perf_now.json', encoding='utf-8'))
hx = perf['spsHex']
print('SPS hex len chars', len(hx), 'first bytes', hx[:16])
raw = bytes.fromhex(hx)
print('NAL header: type=%d layer=%d tid=%d' % ((raw[0] >> 1) & 0x3f, ((raw[0] & 1) << 5) | (raw[1] >> 3), raw[1] & 7))
# remove emulation prevention bytes after 2-byte NAL header
rb = bytearray(); zeros = 0
for b in raw[2:]:
    if zeros >= 2 and b == 3:
        zeros = 0; continue
    rb.append(b)
    zeros = zeros + 1 if b == 0 else 0
class BR:
    def __init__(self, data): self.d = data; self.p = 0
    def u(self, n):
        v = 0
        for _ in range(n):
            bit = (self.d[self.p >> 3] >> (7 - (self.p & 7))) & 1
            v = (v << 1) | bit; self.p += 1
        return v, self.p - n
    def ue(self):
        z = 0
        while True:
            b, _ = self.u(1)
            if b: break
            z += 1
        suf, _ = self.u(z) if z else (0, 0)
        return ((1 << z) - 1) + suf, self.p
    def se(self):
        c, _ = self.ue()
        return (c + 1) // 2 if c & 1 else -(c // 2)
b = BR(rb)
def U(n, name):
    v, pos = b.u(n); print('  %-42s @%4d = %d' % (name, pos, v)); return v
def UE(name):
    v, pos = b.ue(); print('  %-42s @%4d = %d' % (name, pos, v)); return v
def S(n, name): return U(n, name)
U(4, 'sps_video_parameter_set_id')
maxSub = U(3, 'sps_max_sub_layers_minus1')
U(1, 'sps_temporal_id_nesting_flag')
# profile_tier_level(1, maxSub)
U(2, 'general_profile_space'); U(1, 'general_tier_flag'); U(5, 'general_profile_idc')
U(32, 'general_profile_compatibility_flags')
for nm in ['general_progressive_source_flag', 'general_interlaced_source_flag', 'general_non_packed_constraint_flag', 'general_frame_only_constraint_flag']:
    U(1, nm)
# 43 bits constraint/reserved + 1 bit
U(43, 'reserved/constraint 43 bits'); U(1, 'inbld/reserved 1 bit')
U(8, 'general_level_idc')
subProf = [0] * maxSub; subLev = [0] * maxSub
for i in range(maxSub):
    subProf[i] = U(1, 'sub_layer_profile_present_flag[%d]' % i)
    subLev[i] = U(1, 'sub_layer_level_present_flag[%d]' % i)
if maxSub > 0:
    for i in range(maxSub, 8): U(2, 'reserved_zero_2bits[%d]' % i)
for i in range(maxSub):
    if subProf[i]: U(88, 'sub_layer_profile[%d] (88 bits)' % i)
    if subLev[i]: U(8, 'sub_layer_level_idc[%d]' % i)
spsId = UE('sps_seq_parameter_set_id')
chroma = UE('chroma_format_idc')
if chroma == 3: U(1, 'separate_colour_plane_flag')
W = UE('pic_width_in_luma_samples'); H = UE('pic_height_in_luma_samples')
cw = U(1, 'conformance_window_flag')
if cw:
    UE('conf_win_left_offset'); UE('conf_win_right_offset'); UE('conf_win_top_offset'); UE('conf_win_bottom_offset')
bdl = UE('bit_depth_luma_minus8'); bdc = UE('bit_depth_chroma_minus8')
log2poc = UE('log2_max_pic_order_cnt_lsb_minus4')
subOrd = U(1, 'sps_sub_layer_ordering_info_present_flag')
for i in range((0 if subOrd else maxSub), maxSub + 1):
    UE('sps_max_dec_pic_buffering_minus1[%d]' % i); UE('sps_max_num_reorder_pics[%d]' % i); UE('sps_max_latency_increase_plus1[%d]' % i)
UE('log2_min_luma_coding_block_size_minus3'); UE('log2_diff_max_min_luma_coding_block_size')
UE('log2_min_luma_transform_block_size_minus2'); UE('log2_diff_max_min_luma_transform_block_size')
UE('max_transform_hierarchy_depth_inter'); UE('max_transform_hierarchy_depth_intra')
sl = U(1, 'scaling_list_enabled_flag')
if sl:
    slp = U(1, 'sps_scaling_list_data_present_flag')
    if slp:
        for size in range(4):
            for mid in range(0, 6, 3 if size == 3 else 1):
                if not U(1, 'scaling_list_pred_mode_flag'):
                    UE('scaling_list_pred_matrix_id_delta')
                else:
                    coefNum = min(64, 1 << (4 + (size << 1)))
                    if size > 1: UE('scaling_list_dc_coef_minus8'); 
                    for k in range(coefNum - (1 if size > 1 else 0)):
                        UE('scaling_list_delta_coef')
U(1, 'amp_enabled_flag'); U(1, 'sample_adaptive_offset_enabled_flag')
def st_ref_pic_set(stRpsIdx, numSt):
    inter = 0
    if stRpsIdx != 0: inter = U(1, 'inter_ref_pic_set_prediction_flag')
    if inter:
        U(1, 'delta_rps_sign'); UE('abs_delta_rps_minus1')
        # need NumDeltaPocs from previous set; approximate parse not trivial; we stop if needed
        raise SystemExit('unexpected inter rps in SPS')
    else:
        neg = UE('num_negative_pics'); pos = UE('num_positive_pics')
        for _ in range(neg):
            UE('delta_poc_s0_minus1'); U(1, 'used_by_curr_pic_s0_flag')
        for _ in range(pos):
            UE('delta_poc_s1_minus1'); U(1, 'used_by_curr_pic_s1_flag')
        return neg + pos
pcm = U(1, 'pcm_enabled_flag')
if pcm:
    U(4, 'pcm_sample_bit_depth_luma_minus1'); U(4, 'pcm_sample_bit_depth_chroma_minus1')
    UE('log2_min_pcm_luma_coding_block_size_minus3'); UE('log2_diff_max_min_pcm_luma_coding_block_size'); U(1, 'pcm_loop_filter_disabled_flag')
numSt = UE('num_short_term_ref_pic_sets')
for i in range(numSt): st_ref_pic_set(i, numSt)
lt = U(1, 'long_term_ref_pics_present_flag')
if lt:
    nlt = UE('num_long_term_ref_pics_sps')
    for i in range(nlt):
        U(log2poc + 4, 'lt_ref_pic_poc_lsb_sps[%d]' % i); U(1, 'used_by_curr_pic_lt_sps_flag[%d]' % i)
tmvp = U(1, 'sps_temporal_mvp_enabled_flag')
U(1, 'strong_intra_smoothing_enabled_flag')
vui = U(1, 'vui_parameters_present_flag')
res = dict(spxHex=hex(0), W=W, H=H, chroma=chroma, bdl=bdl, bdc=bdc, log2poc=log2poc, conf=cw, vui=vui, bitpos=b.p)
if vui:
    arp = U(1, 'aspect_ratio_info_present_flag')
    if arp:
        aridc = U(8, 'aspect_ratio_idc')
        if aridc == 255: U(16, 'sar_width'); U(16, 'sar_height')
    ov = U(1, 'overscan_info_present_flag')
    if ov: U(1, 'overscan_appropriate_flag')
    vst = U(1, 'video_signal_type_present_flag')
    if vst:
        U(3, 'video_format'); fr = U(1, 'video_full_range_flag')
        cd = U(1, 'colour_description_present_flag')
        if cd:
            U(8, 'colour_primaries'); U(8, 'transfer_characteristics'); U(8, 'matrix_coeffs')
    cl = U(1, 'chroma_loc_info_present_flag')
    res['chroma_loc_info_present_flag'] = cl
    if cl:
        top = UE('chroma_sample_loc_type_top_field'); bot = UE('chroma_sample_loc_type_bottom_field')
        res['chroma_sample_loc_type_top'] = top; res['chroma_sample_loc_type_bottom'] = bot
    U(1, 'neutral_chroma_indication_flag'); U(1, 'field_seq_flag'); U(1, 'frame_field_info_present_flag')
    ddw = U(1, 'default_display_window_flag')
    if ddw:
        UE('def_disp_win_left_offset'); UE('def_disp_win_right_offset'); UE('def_disp_win_top_offset'); UE('def_disp_win_bottom_offset')
    U(1, 'vui_timing_info_present_flag')
print('\nSUMMARY', json.dumps(res, indent=1))
