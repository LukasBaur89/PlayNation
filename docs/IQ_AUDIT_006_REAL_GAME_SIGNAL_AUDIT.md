# IQ-AUDIT-006: Real-Game Signal Quality Audit (GTA 6)

Stand: 24.12.2026. Offline, read-only. **6573 unverändert aktiv; kein Build, keine Installation, keine Swift/Metal/CoreML-Änderung, kein Training, keine neue Exportfunktion.** Alle Messwerte sind explizit einer Kategorie zugeordnet:
- **signal**: aus der internen linearen RGBA16F-Signalrepräsentation bzw. dem P010-Output abgeleitet; nominelle Signal-Luminanz (1,0 = 1000 nits), **keine photometrische Display-Messung**.
- **display_capture_domain**: SDR-Bildschirmaufnahmen/-Screenshots der iPad-Anzeige; Helligkeit/Gamma sind Display-/Capture-Artefakte, kein HDR-Signal und keine Ground Truth.
- **reference_visual_only**: visuelle/Motion-Referenz ohne Partner/Referenz.

Dateien: `out/quality_audit/iq006/{gta6_frame_integrity,gta6_hdr_signal_profile,gta6_chroma_profile,gta6_frequency_profile,recordit_motion_screening,capture_provenance,capture_gap_report,go_no_go}.json`; Rohdaten `F:\a64data\iq005_photo_mode\`, `F:\a64data\iq005_input\screen_recordings\`, `F:\a64data\iq005_remote\`, Arbeitsdaten `F:\a64data\iq006\out\`; Skripte `tools/IQAudit/iq006_*.py`.

## 1. Material und Einstufung

| Material | Umfang | Kategorie / Verwendung |
|---|---|---|
| **GTA-6-Fotomodus-Frame** (vom Nutzer im Fotomodus stehen gelassen; mit vorhandenem 6573-Diagnosepfad `px.freeze=1` + `Documents/shotflag` gedumpt) | 1 Frame: `final16.raw` RGBA16F 2732×1537 linear (1,0=1000 nits), `shotY.raw`/`shotC.raw` P010 2732×1537 10-bit (Pitch 5504), `shotmeta.json`, `final16.json`, Screenshot | **REAL_GAME_SINGLE_FRAME_REFERENCE**; `signal`-Audit; **kein Paar, keine 4K-Referenz, kein Ground Truth, kein Training**. Fotomodus kann spielinterne Verarbeitung enthalten (unverifiziert). |
| **RecordIt-Clips** (3 vom Nutzer geliefert, Kopien unverändert) | `scene1_night_recordit.mp4` 54,22 s; `scene2_day_waterfront_recordit.mp4` 99,19 s; `scene3_city_street_recordit.mp4` 56,69 s; 1280×960 (Inhalt 1280×720 + Letterbox 120 px), ~59,6 fps, HEVC Main 8-bit yuvj420p BT.709/sRGB, ~3,1 Mbit/s | **single_side=true, HDR_UNVERIFIED**; `display_capture_domain`; `allowed_use=visual_motion_reference_only_not_training` (kein Proxy-SR, kein HDR-/SR-Training). Nutzerhinweis: Video wirkt heller als der reale Stream (SDR-Display-/Capture-Tonemapping). |
| **iPad-Remote-Screenshots** (pymobiledevice3, während der Szenen) | Nacht: 14 Frames/84 s; Tag/Wasser: 1 Frame (Control-Center-Overlay); Stadt: 16 Frames, davon 0..6 Stadtstraße, danach RecordIt-App-UI | `display_capture_domain`, nur visuelle/Motion-Referenz; kein Trainingsmaterial. |

Capture-Restore nach Fotomodus-Dump: `px.freeze=0`, `params.txt` + Diagnosedateien entfernt, Prefs verifiziert (`chromaPhaseFix=1, freeze=0, a61Minimal=1, scalerMode=1, hdrLinear=1, easu=0`), perf `hdrLin=1, linActive=1, rcasMode=0, scalerMode=1, rP50=8,57 ms, uniqProc=29,98/s, edrCur=3,90, thermal=0`.

## 2. A – Signalintegrität des GTA-6-Frames (`gta6_frame_integrity.json`)

- **final16 (linear, 2732×1537×3):** 0 NaN, 0 Inf, Alpha durchgehend 1,0; Werte 0,0..0,55957 (linear; 1,0 = 1000 nits); **0 Pixel < 0**, **0 Pixel > 1,0**; PQ-Code-Clipping (≥0,999) = 0. RGB-Mittel linear: R 0,04961 / G 0,05090 / B 0,04655 (×1000 nits); R/G = 0,9747, B/G = 0,9144; max. Kanalabweichung vom Pixelmittel 0,1636 (normaler Farbinhalt). `unexpected_range=false`.
- **P010:** Y 10-Bit-Codes **64..663** (Y≤64: 0,214 %, Y≥940: 0 %); Cb/Cr-Codes **428..563**, kein Wert außerhalb 64..960; Pitch-Padding 20 Samples/Zeile; C-Plane 769×1366 (Cb/Cr verschränkt).
- **Konsistenz final16 → P010 (neutraler Store nachgerechnet):** Y MAE **0,447 Codes** (P95 0,687, Korrelation 0,99965), Cb MAE 0,388 (P95 0,640), Cr MAE 0,364 (P95 0,500) — konsistent mit Quantisierung.
- **Rand-Auffälligkeit (offener Integritäts-Hinweis):** Größere Abweichungen zwischen `final16.raw` und `shotY.raw` liegen **nur** in ~12 linken (x=0..11) und ~12 rechten (x=2720..2731) Randspalten (≈0,63 % Pixel, max ~353 Codes; Innenbereich x=16..2715: Y MAE 0,302, P95 0,674, **max 2,28 Codes**, kein Pixel >10). Vermutlich Edge-Handling von Dump/Store; alle ROIs schließen den 16-px-Rand aus. Kein Hinweis auf ein Problem im zentralen Bild.
- **Verdikt:** Signalintegrität **PASS** (kein NaN/Inf, kein Clipping, plausible Bereiche, P010 konsistent), mit dokumentierter Randspalten-Auffälligkeit.

## 3. B – HDR-/Luminanz-Signalprofil (`gta6_hdr_signal_profile.json`)

**measurement_class: signal** (nominelle Luminanz aus linearem Signal, 1000-nit-Einheiten; **keine** photometrische Display-Messung). `edrCur=3,90` ist ein iOS-EDR-Headroom-Verhältnis und bedeutet weder 390 noch 3900 physische Nits.

| Luma (Rec.2020, nits) | Wert |
|---|---:|
| Mean / Std | 50,31 / 61,85 |
| P0,1 / P1 / P5 | 0,00014 / 0,00107 / 0,484 |
| P50 / P95 / P99 / P99,9 | **14,01** / **169,75** / **197,84** / **228,59** |
| Max | **536,46** |

- **Histogramm (Anteil Pixel):** <0,1 nit 2,08 %; 0,1–1 7,58 %; 1–10 37,08 %; 10–50 18,45 %; 50–100 10,47 %; 100–203 23,78 %; **203–400 0,555 %**; 400–600 0,000095 %; **>600 0 %**; >1000 0 %.
- **Highlights:** >100 nits 24,34 %; **>203 nits 0,555 %**; >400 nits ~9,5×10⁻⁷; >600 nits 0 %; kein Clipping.
- **Schwarzpegel:** 9,66 % der Pixel <1 nit, 2,08 % <0,1 nit; P010 Y≤64: 0,214 %; lineares Minimum 0,0.
- **Kanäle (nits):** R mean 49,61 / P99 202,27 / max 559,57; G 50,90 / 198,24 / 528,81; B 46,55 / 197,88 / 521,48.
- **Einordnung:** Die Szene ist ein eher dunkles Tageslicht-/Schattenbild (Median 14 nits, 90,3 % <100 nits), mit moderaten Highlights (max 536 nits, 0,56 % >203 nits) und ohne Clipping. Das ist ein Signalprofil, keine Aussage über die Panel-Helligkeit.

## 4. C – Chroma-Profil (`gta6_chroma_profile.json`)

**measurement_class: signal** (P010-Chroma + lineare RGB-Statistik; kein Colorimetric-Referenzziel).

- **P010 Cb/Cr (10-Bit-Codes, neutral 512):**
  - **Cb:** mean **503,57** (Δ −8,43), std 16,18, Bereich **428..551**, P5/P50/P95 = 472/506/523; RMS um 512 = 18,25; ±2 Codes: 11,4 %, ±10 Codes: 54,1 %.
  - **Cr:** mean **512,91** (Δ +0,91), std 6,67, Bereich **482..563**, P5/P50/P95 = 505/512/522; RMS um 512 = 6,73; ±2 Codes: 40,5 %, ±10 Codes: 95,0 %.
- **RGB-Bias-Proxy (linear):** Mittel 0,04961 / 0,05090 / 0,04655 (R/G 0,9747, B/G 0,9144); mittlere lineare Sättigung 0,3377 (P95 0,7486). Kein Ground-Truth-Farbziel → nur Proxy, keine Farbgenauigkeitsaussage.
- **Chroma-Siting (Code-Pfad, kein Messbeweis):** PS5-Quelle Left-Siting (SPS VUI `chroma_loc_info_present_flag=0`); 6573 `chromaPhaseFix=1` verschiebt Chroma um +0,5 Luma-Pixel; der neutrale Store bildet Cb/Cr aus 2×2-even/even-Mittelung (769×1366). Ohne Testmuster/Referenz ist Siting-Korrektheit nicht beweisbar; im Signalintegritätscheck kein Siting-Defekt festgestellt.
- **Konsistenz final16→P010:** Cb/Cr MAE 0,388/0,364 Codes (siehe §2).

## 5. D – Frequenz- und Regionalprofil (`gta6_frequency_profile.json`)

**measurement_class: signal** (relative räumliche Signalmetriken auf dem GTA-6-Frame; **keine** 4K-Referenz → kein Nachweis, dass MetalFX Details verliert/gewinnt). Frequenzachse: Zyklen pro 1080p-Pixel (Frame 2732×1537 = 1,4229×/1,4231×; Nyquist 0,7115 cyc/1080p-px). Luma in PQ-Code-Domäne (Codes 64..940).

**Global:** Radialbänder (Anteil AC-Energie): 0–0,125: 96,89 %; 0,125–0,25: 2,04 %; 0,25–0,375: 0,75 %; 0,375–0,5: 0,171 %; 0,5–0,6: 0,0505 %; 0,6–0,71: 0,0608 %; 0,71–1,0: 0,0399 %; **HF >0,375 cyc = 0,322 %**. Gradientenenergie (PQ-Codes): mean **12,60**, P50 3,99, P90 37,94, P99 94,70, max 228,91; lokaler Kontrast (8×8): **20,66**.

**Regionen (feste ROIs, xyxy im 2732×1537-Frame; 16-px-Rand ausgeschlossen):**

| ROI | Box (x0,y0,x1,y1) | Luma mean / P50 / P95 (nits) | Lokaler Kontrast | Gradient mean | HF-Anteil >0,25 / >0,375 |
|---|---|---|---:|---:|---:|
| Straßenoberfläche (`road_surface`) | 1200,1330,2500,1525 | 3,21 / 3,15 / 5,36 | 8,90 | 5,24 | 3,08 % / **1,07 %** |
| Gebäudefassade (`building_facade`) | 160,120,1280,620 | 75,04 / 58,43 / 167,90 | 19,45 | 12,62 | 1,75 % / **0,45 %** |
| Vegetation (`vegetation`) | 1850,360,2660,980 | 58,43 / 32,21 / 173,03 | **45,62** | **30,86** | **13,20 % / 3,78 %** |
| Schatten (`shadows`) | 1740,760,2600,1040 | 23,82 / 3,49 / 140,96 | 43,72 | 27,70 | 4,54 % / 1,25 % |
| Heller Himmel/Highlights (`bright_sky_highlights`) | 1500,0,2250,170 | 148,93 / 143,60 / 201,97 | 3,63 | 1,92 | 0,53 % / **0,19 %** |
| Helle Autofläche (`bright_car_paint`) | 1650,930,2450,1080 | 29,78 / 2,00 / 166,78 | 34,92 | 20,11 | 1,89 % / **0,60 %** |

- **Beobachtung:** Vegetation trägt die höchste Detail-/HF-Energie und den höchsten Gradienten, Schatten und Autoflächen mittlere hohe lokale Kontraste (Kanten/Glanz), Fassade moderate Details, Straße/Himmel am glattesten. Schatten-ROI mischt dunkle Flächen mit hellen Kanten (P95 141 nits) — daher lokaler Kontrast hoch. Alles ist ein **Signalprofil** (Baseline für spätere Referenzvergleiche), kein Qualitätsgewinn-/Verlustnachweis. Overlay: `out/quality_audit/iq006/crops/rois_overlay.jpg`.

## 6. E – RecordIt-Domänenanalyse (`recordit_motion_screening.json`)

**measurement_class: display_capture_domain** (SDR-8-Bit-Bildschirmaufnahmen; Helligkeit/Farben NICHT auf HDR-Stream rückrechenbar). Inhaltsbereich 1280×720 (Letterbox oben/unten je 120 px in 1280×960). Motion bei 10 fps analysiert; Kamera-Shift = grobe Phasenkorrelations-Translation in 720p-Pixeln **pro 0,1 s** (Proxy für Bewegungsintensität, keine echte 60-fps-Kamerabewegung; in repetitiven Texturen fehleranfällig). Objekt-Residual = mittlere absolute Differenz nach globalem Shift (0..255).

| Metrik | Szene 1 Nacht (54,22 s) | Szene 2 Tag/Wasser (99,19 s) | Szene 3 Stadt (56,69 s) |
|---|---:|---:|---:|
| Mittlere Frame-Differenz (0..255) / P95 | 9,05 / 18,14 | 12,86 / 24,63 | 11,38 / 24,38 |
| Kamera-Shift 720p-Px/0,1 s: Mean / P50 / P90 / P95 / Max | 15,75 / 8,0 / 45,25 / 88,0 / 222,3 | 10,89 / 8,0 / 24,0 / 48,0 / 112,0 | 11,77 / 8,0 / 32,0 / 50,1 / 112,0 |
| Kamera-Bewegungsanteil (>0,5 px/0,1 s) | 58,6 % | 55,0 % | 50,2 % |
| Objekt-Residual Mean / P95 | 8,59 / 17,07 | 10,47 / 20,47 | 8,74 / 16,12 |
| Kandidaten-Cuts | 0 | 3 (0,2 s; 98,4 s; 98,5 s — nur Start/Ende) | 1 (56,0 s — Ende) |
| Native Duplikate / unique fps | 0,329 / 40,0 (1064/3233) | 0,317 / 40,8 (1875/5918) | 0,339 / 39,4 (1145/3378) |
| 8×8-Blockkanten-Ratio (x / y) | **1,0386** (1,0482 / 1,0289) | **1,0005** (1,0048 / 0,9963) | **1,0146** (1,0177 / 1,0116) |
| Laplacian in Flachflächen (Codes) / Flachanteil | 1,13 / 45,8 % | 1,49 / 25,1 % | 1,52 / 34,3 % |
| Mittlerer Gradient (Codes) | 4,99 | 10,03 | 7,65 |
| Codec/Format | HEVC Main, 8-bit, 4:2:0, yuvj420p full, BT.709/sRGB, ~59,6 fps, Audio-Stream vorhanden, ~3,13 Mbit/s | dito, ~3,08 Mbit/s | dito, ~3,12 Mbit/s (Header r_frame_rate 120, avg 59,59) |

- **Keine harten Szenenwechsel im Inhalt:** Kandidaten-Cuts liegen ausschließlich am Start/Ende (Fade/Anfang/Ende), nicht mitten in der Szene.
- **Artefakte:** Blockkanten-Ratio nahe 1,0–1,04 (nur leichte 8×8-Blockung in Szene 1), Flachflächen-Laplacian klein (1,1–1,5 Codes von 255) → RecordIt-Encoding ist bei ~3,1 Mbit/s für 720p überwiegend unauffällig; die sichtbare Weichheit/Helligkeit kommt primär aus Skalierung 2732→1280 und SDR-Display-Capture, nicht aus starkem Blocking.
- **Geeignete Zeitfenster für spätere echte Kontrollaufnahmen** (10-s-Fenster, Score aus Textur + moderater Bewegung ohne Cuts; aus den Top-5):
  - **Szene 1 Nacht:** 4–14 s (Score 2,54) oder 6–16 s (2,53); 0–10 s (2,52).
  - **Szene 2 Tag/Wasser:** **22–32 s** (3,50) oder 20–30 s (3,47); 18–28 s (3,17).
  - **Szene 3 Stadt:** **10–20 s** (3,60) oder 12–22 s (3,24); 8–18 s (3,16).
  Diese Fenster sind Kandidaten für die erneute Aufnahme als echtes PS5-4K-/PC-Remote-Play-Paar (auf 20–30 s auf ca. 2–12 s erweiterbar), kein Trainingsmaterial.

## 7. F – Herkunft, Lücken und Entscheidung

- **Provenienz:** `capture_provenance.json` (Hashes/Größen/SHA256 der RecordIt-Kopien, Fotomodus-Rohdaten, Remote-Captures, 6573-Zustand, Skripte).
- **Lückenbericht:** `capture_gap_report.json` — **0 akzeptierte Paare**. Blockierend: kein PS5-4K-Referenzclip, kein PC-Remote-Play-Clip; RecordIt = SDR-8-Bit-Displayaufnahme; Fotomodus-Frame nur finaler Output nach MetalFX (keine 4K-Referenz, kein Pre-MetalFX-Input); nur 1 roher Signal-Frame; SDR-Helligkeit ist Capture-Artefakt; Display vs. Signal strikt getrennt (`edrCur` = Ratio).
- **Nutzbar für:** reales GTA-6-Signal-/HDR-/Chroma-/Frequenzprofil, RecordIt-Domänen-Screening (Bewegung, Fenster, Artefakt-Proxy), Baseline für spätere echte Paare.
- **Nicht nutzbar für:** SR-Training/-Evaluation, PSNR/LPIPS gegen 4K, MetalFX-Verlust-/Gewinnnachweis, HDR-/Farb-/Exposure-Aussagen aus RecordIt, physische Display-Helligkeit.
- **Entscheidung (`go_no_go.json`):**
  - IQ-AUDIT-006 Real-Game-Signal-Audit: **GO / abgeschlossen** (offline).
  - Training: **gesperrt**; 0 akzeptierte Paare.
  - Weitere ungezielte Captures: **NO-GO**.
  - RecordIt-Clips: `HDR_UNVERIFIED`, `single_side=true`, nur visuelle/Motion-Referenz; kein Proxy-SR.
  - GTA-6-Frame: `REAL_GAME_SINGLE_FRAME_REFERENCE` (Signal-/HDR-Audit).
  - **Nächster Voraussetzungsschritt:** echtes Original-Dateipaar pro Szene — PS5 4K-Spielaufnahme (Create → manuelle 4K-Aufnahme → Mediengalerie → USB-Export, unverändert) **plus** Windows-PC PS Remote Play (1080p/60 fps) mit OBS als MKV (keine Skalierung, HEVC Main10/P010 nur bei echtem HDR-Input, sonst SDR gekennzeichnet); **kein RecordIt, keine iPad-Bildschirmaufnahme, keine Screenshots als Ersatz**. Danach `validate_capture.py` (IQ-AUDIT-005) und erst mit akzeptiertem Paar neue KI-Architektur/-Training.
- **6573 bleibt unverändert aktiv; kein Build, keine Installation, keine App-Änderung.**
