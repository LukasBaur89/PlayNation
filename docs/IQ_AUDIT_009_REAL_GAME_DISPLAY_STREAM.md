# IQ-AUDIT-009: Real-Game Display-Stream-Domain-Audit (CoreDevice iPad-Displaystream)

Stand: 24.12.2026. Offline, read-only Analyse gespeicherter Streams. **6573 unverändert aktiv; kein Build, keine Installation, keine Swift-/Metal-/CoreML-/Runtime-Änderung, kein Training, keine neuen Filter/Modelle.** Alle Messwerte sind **`display_capture_domain`**: Sie beschreiben die gesamte iPad-Displaystream-Aufnahmekette (iPad-Display → CoreDevice-Stream/HEVC ~5,2–5,3 Mbit/s), **nicht** den 6573-GPU-Output isoliert und **nicht** ein HDR-/4K-/Pre-MetalFX-Signal.

Artefakte: `out/quality_audit/iq009/{stream_integrity,rtp_timing,frame_cadence,duplicate_analysis,real_game_detail_profile,motion_profile,hud_profile,capture_quality,scene_coverage,go_no_go}.json`, Belege `out/quality_audit/iq009/crops/{rois_A.jpg,rois_B.jpg,rois_C.jpg,hud_prompt_B_t12s_1to1.png}`, Tool `tools/quality_capture/ipad_display_stream.py`. Rohdaten (außerhalb des Repos, Capture-Datenträger): `iq008_stream/` (`*.rtp`, `*_clean.hevc`, `*.stream.json`, `gta6_ds0{1,2,3}_*.mp4`), Arbeits-/Zwischenwerte `work/iq009/`, RecordIt-Vergleich `recordit_clips/`.

## 1. Material, Klassifizierung und Capture-Klasse

Neue Capture-Klasse **`IPAD_DISPLAY_STREAM`**: `origin=ipad_display_stream`, `domain=display_capture_domain`, `capture_layer=iPad-Displaystream`, `single_side=true`, Farbmetadaten **UNKNOWN**, Status **`HDR_UNVERIFIED`**. Freigabe **nur** als reale 60-fps-Gameplay-Displayreferenz für visuelle/temporale Forschung; **keine** SR-Referenzevaluation, **keine** iPad-Pipeline-Bewertung, **kein** Training. 8-Bit/fehlende Metadaten beweisen nicht allein SDR-Herkunft.

Aufnahme mit `pymobiledevice3 developer core-device display start-video-stream OUT.rtp --remotepairing --udid <UDID>`; HID-Tap schloss das Pausenmenü. `ipad_display_stream.py` depacketisiert `[4-byte BE len][RTP]`, filtert Video-PT=100 (PT=72 = 20 Pakete je Clip ignoriert), gruppiert NALs nach RTP-Timestamp (24-kHz-Uhr) und schreibt Annex-B-HEVC. Der rohe Stream ist **180° rotiert**; korrekte Vorschau/MP4 nur mit `hflip,vflip`. Frühere Nur-`vflip`-MP4s wurden auf `iq008_stream/DEPRECATED_mirrored_vflip_only_*` umbenannt und sind **keine** Evidenz. `ffprobe` auf rohem HEVC rät fälschlich 25 fps → Timing stets aus RTP.

| Clip | Label | Datei (clean HEVC) | Frames / Dauer / RTP-fps | Aktiver Inhalt | Bitrate HEVC / RTP-Payload |
|---|---|---|---|---:|---:|
| A | Tag Park/Palmen/Gras | `live_20261224_212526_clean.hevc` | 1186 / 19,94175 s / 59,423 | 2736×1539 (16:9 in 2736×2064) | 5,318 / 5,329 Mbit/s |
| B | Tag Stadtstraße + HUD | `live2_20261224_212923_clean.hevc` | 1186 / 19,94175 s / 59,423 | 2736×1539 | 5,161 / 5,172 Mbit/s |
| C | Tag TIDEMARK-Architektur | `live3_clean.hevc` | 1193 / 19,95017 s / 59,749 | 2736×1539 | 5,286 / 5,297 Mbit/s |

Gemeinsam: HEVC Main, `yuvj420p` 8 Bit, Full-Range (`pc`), 2736×2064 encodiert, aktive Zeilen 254..1792 → **2736×1539**; angefragte 30/60/24 s lieferten jeweils ~19,94–19,95 s (Geräte-/Stream-Grenze).

## 2. A – Technische Stream-Validierung (`stream_integrity.json`, `rtp_timing.json`)

| Prüfung | A | B | C |
|---|---:|---:|---:|
| RTP-Pakete gesamt / Video PT=100 / sonstige PT=72 | 11803 / 11783 / 20 | 11490 / 11470 / 20 | 11739 / 11719 / 20 |
| RTP-Sequenzlücken | **0** | **0** | **0** |
| Marker-Bits = Access Units | 1186 | 1186 | 1193 |
| RTP-Timestamps (24 kHz) | 1186 AUs | 1186 AUs | 1193 AUs |
| HEVC-AUs dekodiert (ffprobe `nb_read_frames`) | **1186 = AUs** | **1186 = AUs** | **1193 = AUs** |
| NAL-Struktur | VPS/SPS/PPS + 1 IDR_W_RADL (20) + 1185 TRAIL_R | dito | VPS/SPS/PPS + 1 IDR + 1192 TRAIL_R |
| ffmpeg-Decode-Fehler/-Warnzeilen | 0 | 0 | 0 |
| RTP-Intervall Median / max | 16,667 / 66,667 ms | 16,667 / 50,042 ms | 16,667 / 50,000 ms |
| Nicht-uniforme Intervalle (>1,5× Median) | 8 | 8 | 4 |
| Fehlende Nominal-60-Hz-Slots in Timestamps | 10 (3 im ersten Intervall + 7 mittendrin) | 10 (2 + 8) | 5 (2 + 3) |
| Anteil fehlender Slots an ~1198 60-Hz-Slots | 0,84 % | 0,84 % | 0,42 % |

**Bewertung A – gültiger Transport, keine verlorenen HEVC-AUs:** 0 RTP-Sequenzlücken, alle AUs vollständig dekodiert, ein IDR + TRAIL_R (ein langer GOP), Decoder sauber. **0 RTP-Seq-Gaps beweist allein keine ausgelassenen Frames** – deshalb separat geprüft: RTP-Timestamps zeigen meist exakt 400 Ticks (16,667 ms), gelegentlich 800/1200/1600 Ticks (33,3–66,7 ms). Das sind 0,4–0,8 % fehlende Nominal-60-Hz-Slots; 2–3 davon liegen im ersten Intervall (Anlaufphase), mittendrin 3–8. Da AUs und dekodierte Frames exakt übereinstimmen und keine Decoderfehler auftreten, sind dies **Capture-Clock-/Encoder-Skips**, kein Paket-/AU-Verlust im HEVC-File. Ein einzelner langer GOP hat zwar keine periodische IDR-Recovery, es wurde aber kein Verlust/Bitstream-Schaden beobachtet. Ursache (Geräte-Capture vs. Encoder-Timing) ist aus dem Stream allein nicht unterscheidbar.

## 3. B – Real-Game-Bildprofil (`display_capture_domain`)

### 3.1 Detail- und Frequenzprofil (`real_game_detail_profile.json`)

Methode: exakter Graustufen-Crop `format=gray,crop=2736:1539:0:254` (keine Skalierung), danach 180°-Rotation für aufrechte ROIs; 27 Samples alle 45 Frames (~0,76 s). Frequenz in **Zyklen pro 1080p-äquivalentem Pixel** (Nyquist der 2736-px-Breite = **0,7125** cyc/1080p-px; Bänder bis 1,0 nur zur Vergleichbarkeit). Werte enthalten die HEVC-Capture-Kompression.

| Clip | Luma mean/std (Codes) | Gradient mean (P50/P90/P95/P99) | Lokaler Kontrast 8×8 | HF >0,25 | HF >0,375 |
|---|---:|---:|---:|---:|---:|
| A | 104,77 / 48,89 | 7,00 (4,32/16,91/23,08/39,91) | 12,33 | **1,158 %** | **0,202 %** |
| B | 98,67 / 51,53 | 5,25 (2,50/13,45/20,30/37,85) | 9,48 | **0,565 %** | **0,098 %** |
| C | 124,00 / 63,29 | 4,06 (0,72/12,70/21,14/40,33) | 7,30 | **0,781 %** | **0,180 %** |

Radialbänder (Anteil AC-Energie, A/B/C): 0–0,125: 92,81/96,97/97,33 %; 0,125–0,25: 6,03/2,47/1,89 %; 0,25–0,375: 0,957/0,467/0,602 %; 0,375–0,5: 0,137/0,059/0,112 %; 0,5–0,6: 0,037/0,017/0,027 %; 0,6–0,71: 0,021/0,017/0,028 %; 0,71–1,0: 0,007/0,004/0,013 %.

ROIs (aufrechte aktive Koordinaten xyxy; HF-Anteile >0,25 / >0,375):

| Clip / ROI | Box | Gradient | Lok. Kontrast | HF >0,25 | HF >0,375 |
|---|---|---:|---:|---:|---:|
| A `vegetation_grass` | 1500,850,2600,1400 | 7,56 | 12,33 | **2,42 %** | 0,37 % |
| A `vegetation_palms` | 1300,80,2400,520 | 5,77 | 10,71 | 0,55 % | 0,09 % |
| A `path_distant` | 0,500,900,760 | 7,42 | 13,88 | 0,82 % | 0,14 % |
| B `road_surface` | 1300,650,2650,1250 | 3,22 | 5,66 | 0,55 % | 0,12 % |
| B `building_facade` | 850,0,2500,420 | 7,59 | 14,08 | **2,74 %** | 0,47 % |
| B `vehicle_body` | 0,560,900,1000 | 3,06 | 6,19 | 0,39 % | 0,06 % |
| C `building_facade` | 0,80,1000,520 | 4,33 | 8,04 | 1,29 % | 0,24 % |
| C `vegetation_shrubs` | 1700,330,2650,1050 | **9,50** | **15,20** | **8,90 %** | **2,01 %** |
| C `sidewalk_pavement` | 100,950,1300,1500 | 1,76 | 3,56 | 0,98 % | 0,15 % |

Beobachtung: Vegetation (C-Strauch, A-Gras) trägt die höchste Feinstruktur-/HF-Energie; Fassaden mittlere; Straße/Himmel/Fahrzeugflächen niedrige. Overlays: `out/quality_audit/iq009/crops/rois_{A,B,C}.jpg`. Alles szenenabhängig und durch die 5,3-Mbit/s-HEVC-Aufnahme mitgeprägt.

### 3.2 Bewegung, Temporalität und Frame-Wiederholungen (`motion_profile.json`, `duplicate_analysis.json`, `frame_cadence.json`)

Pixel-Kadenz auf 342×192-Grauwerten des aktiven Bilds (mittlere absolute Differenz in 0–255-Codes); Schwelle **0,35** trennt echte Wiederholungen (Low-Gruppe P95 0,20–0,23) von Bewegung (>1,0).

| Clip | Diff mean/P50/P95/max | Kamera-Shift 1080p-px/Frame mean/P50/P95/max | Kamera-Speed | Objekt-Residual mean | Luma-Flicker HP-Std | Cuts | Duplikate <0,35 (unique fps) | Duplikate <0,15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 5,67 / 5,46 / 16,14 / 21,77 | 2,06 / 0,04 / 11,09 / 31,65 | 122,7 px/s | 3,29 | 0,136 | 0 | **49,45 %** (30,09/s) | 41,86 % |
| B | 2,86 / 0,13 / 14,05 / 23,06 | 2,46 / 0,01 / 10,98 / 67,55 | 146,3 px/s | 1,74 | 0,130 | 0 | **63,46 %** (21,76/s) | 53,50 % |
| C | 0,12 / 0,09 / 0,38 / 1,10 | 0,02 / 0,00 / 0,11 / 0,22 | 1,3 px/s | 0,11 | 0,013 | 0 | **94,13 %** (3,56/s) | 69,38 % |

- **A – strikte 2-Frame-Wiederholung:** 49,45 % der Übergänge <0,35 Codes (Mittel 0,06) wechseln sich mit 50,38 % >1,0 Codes (Mittel 11,19) ab; dominante Periode 2,01 Frames, Autokorrelation Lag1 **−0,814**, Lag2 **+0,971**. Das entspricht **~30 sichtbaren Inhalts-Updates/s in einem 59,42-fps-Stream** (jedes einzigartige Frame wird im nächsten Capture-Frame wiederholt). Per-Frame-Mittel von Kamera/Objekt sind daher durch Duplikate verdünnt; px/s ist zeitbasiert.
- **B – gemischte Kadenz:** erste 5 s wie A (49,2 % <0,35, 50,5 % >1,0); danach statischer (5–10 s 63,6 %, 10–15 s 81,1 %, 15–20 s 59,9 % <0,35). Periode-2-Autokorrelation bleibt (Lag2 +0,957; Lag1 −0,307).
- **C – nahezu statisch:** 94,13 % aller Übergänge <0,35 Codes, mittlere Frame-Differenz 0,12 Codes; Aktivität konzentriert in den ersten 5 s (77,3 % <0,35; alle 12 Übergänge >1,0 dort), später 99,3–100 % <0,35. Even/Odd-Parität 0,21 vs 0,03 Codes ist sub-Code-Mikrofluktuation, keine echte Bewegung.
- **Wichtig:** RTP-Timestamps (~59,4–59,75 fps) sind der **Stream-Takt**, nicht die Inhalts-Update-Rate; Frame-Wiederholungen sind Inhalt/Kadenz der Displayausgabe.

### 3.3 HUD/Textprofil (`hud_profile.json`)

Nur in **B**: Prompt **„EINBRECHEN“** mit Dreieck-/Schild-Icons im unteren linken Bereich. Detektor auf weitem ROI `[260,1170,760,1320]` (aktive, aufrechte Koordinaten), Roh-HEVC-Crop `[1976,473,500,150]` rückrotiert: Anteil Pixel >215 Codes >1 % für ≥2 Frames.

- **Präsenz:** strikt **7,539–16,324 s** (Frames 448–970, 8,80 s); sensitiv **7,506–16,357 s**; bei Vollband-Prüfung um **16,45 s** verschwunden. 0,168–0,219 s kleiner Ausreißer >0,5 % vorher ist Hintergrund, kein HUD.
- **Bewegung:** nicht bildschirmfixiert; Schwerpunkt (helle Pixel >200) wandert von (223, 84) bei t=10 s auf (153, 122) bei t=13 s → **~70 px links, ~38 px runter**, danach stabil bis ~16 s; danach aus/verdeckt. Passt zu einem welt-/kameragekoppelten Interaktions-Prompt.
- **Messwerte während Präsenz:** Gradient mean 4,14 (2,60–4,73) Codes, lokaler Kontrast 11,75, Luma P99 221, max 239,6, Anteil >215 Codes 2,0 % (1,7–2,3 %), außerhalb 0 %. Lesbarkeit im **1:1-Crop** bei t=12 s visuell klar („EINBRECHEN“, scharfe weiße Glyphen mit dunkler Kontur; Textbereich >180-Codes-Anteil 0,1032, max 237); **kein OCR** durchgeführt. Beleg: `out/quality_audit/iq009/crops/hud_prompt_B_t12s_1to1.png`. A/C: kein HUD in Kontaktbögen/Stichproben beobachtet (kein Detektor-Claim).

### 3.4 Capture-Qualität (`capture_quality.json`)

27 Samples je Clip, gleiche aktive 2736×1539-Fläche; Blockkanten-Ratio = mittlerer Gradient über Blockgrenzen / im Blockinneren (1,0 = keine Blockkanten-Erhöhung; szenenabhängig).

| Clip | Block-Ratio 8/16/32/64 | Laplacian in Flachflächen (Codes) | Flachanteil (Gradient <3) |
|---|---|---:|---:|
| A | 0,9789 / 0,9669 / 0,9784 / 0,9853 | 1,461 | 21,3 % |
| B | 0,9866 / 0,9930 / 0,9931 / 0,9871 | 1,503 | 28,5 % |
| C | 0,9766 / 0,9900 / 0,9670 / 0,9823 | 0,864 | 56,5 % |

Keine erhöhten Blockkanten bei 8/16/32/64 (alle Raten <1,0); niedriger Luma-Flicker (HP-Std 0,013–0,136 Codes), keine Cuts. Beschreibt die 8-Bit-HEVC-Capture-Kette bei ~5,2–5,3 Mbit/s, nicht die GPU allein.

### 3.5 Szenenabdeckung (`scene_coverage.json`)

- **A:** Tag, Park/Promenade, Palmen/Gras, Charakter geht, Kamera bewegt vorwärts; starke Vegetation + Schatten.
- **B:** Tag, Stadtstraße, Fahrzeuge, Palmen, Hochhausfassaden, HUD „EINBRECHEN“ (7,54–16,32 s), viele Objekte/Verkehr.
- **C:** Tag, TIDEMARK-Gebäude/Einfahrt, Säulen, Fassade, Sträucher, Gehweg/Kanaldeckel; Charakter steht fast still → statische Detailreferenz.
- **Abdeckung:** Vegetation (A/B/C), Straße/Gehweg (B/C), Gebäude (B/C), HUD (B), starke Kamerabewegung (A/B), statische Szene (C). **Lücken:** Nacht/Low-Light-Vegetation, Wasser/Reflexionen/bewegte Glanzlichter, echte Nahaufnahme feiner Oberflächen (Blätter/Rinde/Stoff), kontrollierter Kameraschwenk über Fassade/Markierungen. Nur Empfehlungen – **kein** weiterer Capture automatisch freigegeben.

## 4. C – Vergleich CoreDevice-Displaystream vs. RecordIt-Clips

RecordIt-Vergleich auf den 3 vorhandenen Clips (54,2/99,2/56,7 s, 1280×960 HEVC `yuvj420p` 8 Bit, aktiver Inhalt 1280×720, 59,58–59,67 fps, 3,08–3,13 Mbit/s). **Andere Szenen, Inhalte und Laufzeiten** → Frequenz-/Gradientenmittel sind **kein** Same-Scene-Qualitätsvergleich.

| Kriterium | CoreDevice-Displaystream | RecordIt | Einordnung |
|---|---|---|---|
| Aktive Auflösung | 2736×1539 | 1280×720 | **4,57× Pixelarea, 2,1375× linear** |
| Nyquist (cyc/1080p-px) | **0,7125** | **0,3333** | RecordIt kann 0,375–0,71 nicht tragen |
| AC-Energie 0,375–0,710 | **0,093–0,195 %** | **0,002–0,003 %** (+0,007–0,011 % in 0,3334–0,375, Resampling-Leak) | Displaystream trägt messbar Feinstruktur oberhalb der RecordIt-Grenze |
| Bitrate | 5,17–5,33 Mbit/s HEVC-Payload | 3,08–3,13 Mbit/s Container | eine HEVC-Generation vs. Zweit-Reencode |
| Blockkanten-Ratio BS8 | 0,977–0,987 | 1,002–1,017 | Displaystream ohne erhöhte 8-px-Blockkanten; RecordIt leicht >1 |
| Duplikate <0,35 Codes | A 49,45 %, B 63,46 %, C 94,13 % | 34,1–36,6 % | RecordIt-Zweitkodierung hebt Repeat-Differenzen an; echte Paare nicht trennbar |
| 2-Frame-Periode (Autokorr. Lag1/Lag2) | A −0,814/+0,971; B −0,307/+0,957; C −0,361/+0,985 | −0,476..−0,572 / +0,966..+0,969 | Beide ~30-fps-Inhalt in ~60-fps-Stream, aber Displaystream zeigt exakte Wiederholungen (A Mittel 0,06 Codes) |
| HUD-Lesbarkeit | B: „EINBRECHEN“ 1:1 lesbar, 7,54–16,32 s | kein vergleichbarer Prompt in Stichproben | kein identischer HUD-Vergleich möglich; 2,14× lineare Auflösung spricht für Displaystream |
| Gradient/Kontrast-Mittel | Gradient 4,06–7,00; LC 7,30–12,33 | Gradient 3,75–8,86; LC 6,39–13,83 | **nicht** als Qualitätsgewinn werten (andere Szenen) |

**Fazit C:** Der CoreDevice-Displaystream ist das deutlich bessere **Forschungs-Aufnahmewerkzeug**: 2736×1539 aktiv, 4,57× Pixelarea, Nyquist 0,7125 statt 0,3333, höhere Bitrate, keine erhöhten Blockkanten, exakt sichtbare Frame-Wiederholungen (~30-fps-Inhalt in ~59,4-fps-Stream) und ein nativ lesbares HUD. RecordIt verliert hochfrequente Struktur bereits durch 720p-Abtastung, verschleiert Wiederholungen durch Zweit-Reencode und enthält keinen vergleichbaren HUD. **Grenzen:** unterschiedliche Szenen/Laufzeiten, keine Same-Scene-Paare; beide sind SDR-Bildschirmaufnahmen, Displaystream mit unbekannten Farbmetadaten (`HDR_UNVERIFIED`), 8 Bit; keine Aussage über 6573-GPU-Leistung, MetalFX, HDR oder Produktionsqualität.

## 5. Go/No-Go und Grenzen (`go_no_go.json`)

- **Go (Forschung, eingeschränkt):** Clips A/B/C sind gültige `IPAD_DISPLAY_STREAM`-Referenzen (`display_capture_domain`, `single_side=true`) für visuelle Inspektion, Detail-/Kadenz-/HUD-/Capture-Kettenanalyse; Transport-/Decode-Integrität belegt.
- **No-Go (bleibt gesperrt):** `sdr_proxy_sr_evaluation_allowed=false`, `hdr_proxy_sr_evaluation_allowed=false`, `hdr_quality_evaluation_allowed=false`, `ipad_pipeline_evaluation_allowed=false`, `production_training_approved=false`, `build_install_runtime_change_approved=false`, `new_capture_approved=false`, `model_training_approved=false`.
- **Fehlende Referenzen:** kein originaler PS5-4K-USB-Export, kein PC-Remote-Play-OBS-MKV, keine originalen Pre-MetalFX-Decoderframes, keine HDR-Referenz, **0 akzeptierte Paare**. Displaystream ist 8-Bit-HEVC-Bildschirmaufnahme (Farbmetadaten UNKNOWN, `HDR_UNVERIFIED`); Detail/Blockiness enthalten die Capture-Kompression; keine HDR-/4K-/GPU-/Trainingsaussage.
- **Stopp-Regel:** Nach IQ-009 zunächst **keine weiteren ungezielten Aufnahmen**; keine neuen Modelle/Filter/Builds. Gezielte Zusatzclips (Nah-Vegetation, kontrollierter Schwenk Gebäude/Straße, Wasser/Reflexionen, ggf. Nacht) nur nach erneuter Freigabe durch ChatGPT (`$deep-research Websuche `).
- **6573 bleibt unverändert aktiv** (HDR-linear-PQ + MetalFX Spatial + neutraler P010-Store).
