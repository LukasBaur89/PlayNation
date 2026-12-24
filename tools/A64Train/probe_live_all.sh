#!/bin/bash
for f in /mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_ref_*.mp4; do
  echo "=== $(basename "$f")"
  ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,nb_frames,duration,bit_rate,color_range,color_space,color_transfer,color_primaries -of csv=p=0 "$f"
done
