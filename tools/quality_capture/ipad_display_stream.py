#!/usr/bin/env python3
"""iOS 27+ CoreDevice display stream recorder post-processor (offline, no app changes).

Live capture is performed with:
  python -m pymobiledevice3 developer core-device display start-video-stream OUT.rtp --duration N --remotepairing --udid UDID
This tool depacketizes the saved [4-byte BE length][RTP] dump (RFC 7798 RTP/HEVC, video PT=100;
other PT packets such as PT=72 control packets are skipped), groups NALs by RTP timestamp (24 kHz
media clock per pymobiledevice3 screen_stream) into Annex-B access units and writes an HEVC
elementary stream plus an H.264 preview MP4. The raw display stream is rotated 180 degrees
(upside down and mirrored horizontally): the preview therefore applies hflip+vflip by default
(orientation=rot180); vflip alone is mirrored/wrong and kept only for diagnostics.

Usage:
  python ipad_display_stream.py depacketize INPUT.rtp --out-hevc OUT.hevc [--out-mp4 OUT.mp4] [--crf 20]
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path

try:
    from pymobiledevice3.remote.core_device.screen_stream import depacketize_hevc
except Exception as e:  # pragma: no cover
    depacketize_hevc = None
    _IMPORT_ERR = str(e)

FF = shutil.which('ffmpeg') or '/usr/bin/ffmpeg'
RTP_HZ = 24000.0


def parse_rtp_packets(data):
    pos = 0
    while pos + 4 <= len(data):
        ln = int.from_bytes(data[pos:pos + 4], 'big'); pos += 4
        pkt = data[pos:pos + ln]; pos += ln
        if len(pkt) < 12:
            continue
        b0, b1 = pkt[0], pkt[1]
        version = b0 >> 6; ext = (b0 >> 4) & 1; cc = b0 & 0xF
        marker = (b1 >> 7) & 1; pt = b1 & 0x7F
        seq = int.from_bytes(pkt[2:4], 'big'); ts = int.from_bytes(pkt[4:8], 'big')
        off = 12 + 4 * cc
        if ext:
            if off + 4 > len(pkt): continue
            extw = int.from_bytes(pkt[off + 2:off + 4], 'big')
            off += 4 + 4 * extw
        if off > len(pkt): continue
        yield {'version': version, 'pt': pt, 'seq': seq, 'ts': ts, 'marker': marker, 'payload': pkt[off:], 'len': ln}


def depacketize(inp, out_hevc, video_pt=100):
    if depacketize_hevc is None:
        raise RuntimeError('pymobiledevice3 screen_stream.depacketize_hevc not importable: %s' % _IMPORT_ERR)
    data = Path(inp).read_bytes()
    fu = bytearray(); cur_ts = None; cur_au = []; aus = []
    stats = {'packets_total': 0, 'video_packets': 0, 'other_packets': 0, 'payload_types': {}, 'markers': 0,
             'seq_gaps': 0, 'aus': 0, 'nal_types': {}}
    last_seq = None
    for p in parse_rtp_packets(data):
        stats['packets_total'] += 1
        stats['payload_types'][p['pt']] = stats['payload_types'].get(p['pt'], 0) + 1
        if p['pt'] != video_pt:
            stats['other_packets'] += 1; continue
        stats['video_packets'] += 1
        if last_seq is not None and ((p['seq'] - last_seq) & 0xFFFF) not in (0, 1):
            stats['seq_gaps'] += 1
        last_seq = p['seq']
        stats['markers'] += p['marker']
        if cur_ts is not None and p['ts'] != cur_ts:
            if cur_au: aus.append((cur_ts, cur_au)); cur_au = []
        cur_ts = p['ts']
        nals = []
        depacketize_hevc(p['payload'], fu, nals)
        for nal in nals:
            if nal:
                nt = (nal[0] >> 1) & 0x3F
                stats['nal_types'][nt] = stats['nal_types'].get(nt, 0) + 1
                cur_au.append(nal)
    if cur_au: aus.append((cur_ts, cur_au))
    with open(out_hevc, 'wb') as f:
        for ts, nals in aus:
            for nal in nals:
                f.write(b'\x00\x00\x00\x01'); f.write(nal)
    ts = [a[0] for a in aus]
    # unwrap 32-bit RTP timestamps relative to first
    if ts:
        tsec = [((x - ts[0]) & 0xFFFFFFFF) / RTP_HZ for x in ts]
        dts = [tsec[i + 1] - tsec[i] for i in range(len(tsec) - 1)]
        stats['rtp_duration_s'] = tsec[-1]
        stats['fps_mean_by_rtp'] = (len(aus) - 1) / tsec[-1] if tsec[-1] > 0 else None
        stats['frame_interval_s'] = {'mean': sum(dts) / len(dts) if dts else None, 'min': min(dts) if dts else None, 'max': max(dts) if dts else None}
        stats['duplicate_rtp_timestamps'] = int(sum(1 for d in dts if d <= 0))
    stats['aus'] = len(aus)
    stats['hevc_bytes'] = Path(out_hevc).stat().st_size
    stats['keys_idr'] = stats['nal_types'].get(20, 0) + stats['nal_types'].get(19, 0) + stats['nal_types'].get(21, 0)
    return stats


def make_mp4(hevc, out_mp4, fps, crf=20, orientation='rot180'):
    # CoreDevice display stream is bottom-up and 180-degree rotated in our captures:
    # hflip+vflip (rotate 180) yields upright, left-to-right readable UI text.
    vf = {'rot180': 'hflip,vflip', 'vflip': 'vflip', 'none': 'null'}.get(orientation)
    if vf is None: raise ValueError('orientation must be rot180|vflip|none')
    subprocess.run([FF, '-y', '-v', 'error', '-framerate', '%.6f' % fps, '-i', str(hevc), '-vf', vf,
                    '-c:v', 'libx264', '-preset', 'medium', '-crf', str(crf), '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', str(out_mp4)], check=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('depacketize')
    d.add_argument('input')
    d.add_argument('--out-hevc', default=None)
    d.add_argument('--out-mp4', default=None)
    d.add_argument('--crf', type=int, default=20)
    d.add_argument('--fps', type=float, default=None)
    d.add_argument('--orientation', default='rot180', choices=['rot180', 'vflip', 'none'])
    a = ap.parse_args()
    if a.cmd == 'depacketize':
        inp = Path(a.input)
        hevc = Path(a.out_hevc) if a.out_hevc else inp.with_suffix('.hevc')
        st = depacketize(inp, hevc)
        fps = a.fps or st.get('fps_mean_by_rtp')
        st['fps_used_for_mp4'] = fps
        if a.out_mp4:
            make_mp4(hevc, a.out_mp4, fps, a.crf, orientation=a.orientation)
            st['mp4'] = str(a.out_mp4); st['mp4_bytes'] = Path(a.out_mp4).stat().st_size
        st['hevc'] = str(hevc)
        outp = hevc.with_suffix('.stream.json')
        outp.write_text(json.dumps(st, indent=1))
        print(json.dumps(st, indent=1))


if __name__ == '__main__':
    main()
