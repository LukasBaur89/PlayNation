#!/bin/bash
for f in /mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_ref_CargoBoat.mp4 /mnt/f/a64data/raw/new_sources/live_hdr/refs/4k_15M_CargoBoat.mp4; do
  echo "=== $f"
  ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,bit_rate,color_range,color_space,color_transfer,color_primaries -of default=nw=1 "$f"
done
