#!/bin/bash
set -e
URL="http://download.opencontent.netflix.com.s3.amazonaws.com/SolLevante/hdr10/SolLevante_HDR10_r2020_ST2084_UHD_24fps_1000nit.mov"
OUT=/mnt/f/a64data/tmp_regen/sollevante_bt2020.rgb
ffmpeg -y -v error -ss 90 -i "$URL" -frames:v 12 -vf "scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb48le" -f rawvideo -pix_fmt rgb48le "$OUT"
ls -l "$OUT"
