# IQ-AUDIT-003: Super-Resolution Feasibility (offline)

Stand: 24.12.2026. Read-only/offline auf dem PC (WSL Ubuntu-A64, GTX 1060 6 GB, thermal-throttled 493-658 MHz @ 91 °C); **keine App-/Runtime-/Build-Aenderung, 6573 unveraendert aktiv; kein Training des Produktionsmodells**. Ergebnisse: `out/quality_audit/iq003/{dataset_manifest,degradation_profile,frequency_analysis,sr_baseline,go_no_go}.json`; Rohdaten `F:\a64data\iq003\`; Skripte `tools/IQAudit/iq003_*.py`.

## 1. Hochaufloesende Referenzpaare (9 LIVE-HDR-Clips, neue Pipeline)

Fuer jeden Clip 12 Frames bei 30 fps ab t=2,0 s:
1. 4K-Referenz (HEVC Main10, 3840x2160, PQ/BT.2020) dekodieren (4K-Luma nur fuer FFT).
2. **Display-Ziel `target`**: 4K -> **2732x1537** Lanczos-3, Luma uint16 (`target.npy`).
3. **Saubere 1080p-Referenz `clean`**: 4K -> 1920x1080 Lanczos-3 (`clean.npy`).
4. **Degradierter Eingang `dec`**: `clean` als yuv420p10le (neutrale Chroma) -> x265 Main10 (medium, keyint=1850/min-keyint=1850, bframes=4, b-adapt=2, PQ/BT.2020 limited) -> CRF-Suche (5 Schritte, Ziel 12,9 Mbit/s) -> Decode-Luma (`dec.npy`).

Split **nach vollstaendigen Clips**: Training = Bonfire, Chasing4, CourtYard, Furniture, football1, firework (6); Validierung = Daylight1 (1); Test = Flowers, Porsche (2). Kein Frame-Overlap zwischen Splits. Manifest: `dataset_manifest.json`.

| Clip | Split | Mbit/s | CRF | Dec vs Clean MAE (Codes) | HF-Band-Verlust 0,375-0,5 cyc (%) | Baseline PSNR Frame 6 (dB) | HF-Fehler/Target (Frame 6) |
|---|---|---:|---:|---:|---:|---:|---:|
| Bonfire | train | 14,20 | 15,25 | 3,70 | 79,9 | 45,247 | 0,893 |
| Chasing4 | train | 12,53 | 17,00 | 3,88 | 19,5 | 39,895 | 0,873 |
| CourtYard | train | 13,16 | 20,50 | 6,90 | 12,5 | 35,463 | 0,828 |
| Furniture | train | 13,20 | 16,12 | 4,14 | 69,7 | 44,840 | 0,872 |
| football1 | train | 13,62 | 13,50 | 3,12 | 22,6 | 44,793 | 0,897 |
| firework | train | 11,51 | 24,88 | 13,92 | 51,0 | 33,209 | 0,929 |
| **Daylight1** | **val** | 12,60 | 17,00 | 2,64 | 12,3 | 46,236 | 0,428 |
| **Flowers** | **test** | 12,47 | 17,00 | 3,86 | 35,0 | 43,925 | 0,797 |
| **Porsche** | **test** | 12,77 | 10,88 | 2,07 | 12,4 | 48,613 | 0,779 |

**Limitationen:** nur Luma (Chroma neutral im Simulations-Encode); Quellen sind LIVE-HDR-Video-/Kinoclips, keine echten PS5-Spiele/HUD/Text; 12-Frame-Fenster (0,4 s) ueberbetonen den ersten IDR bei der Bitratschaetzung; keine echten 4K-HDMI-vs-Stream-Paare.

## 2. Kompressions- und Frequenzanalyse

Frequenzachse in Zyklen pro 1080p-Luma-Pixel (1080p-Nyquist = 0,5; Display-Ziel-Nyquist = 0,7115). Mittel ueber alle 9 Clips (vgl. `frequency_analysis.json`):
- Mittlere Bitrate 12,895 Mbit/s (11,51-14,20), mittlere Dec-vs-Clean-MAE **4,91 Codes**.
- **Kompressionsverlust oberes 1080p-Band (0,375-0,500 cyc): −35,0 %** Energie im Mittel (12-80 % je Inhalt; Feuer/Bonfire/Furniture stark, ruhige Clips schwach).
- **Ziel-HF > 0,5 cyc/1080p-px:** 0,345 % der AC-Energie, RMS **5,67 Codes**; Lanczos-Baseline hat dort nur 0,065 % AC-Energie und einen **HF-Fehler von 4,82 Codes RMS** (Fehler/Target = **0,811**).
- **Lanczos-Basis erfasst nur ~32,3 % der Ziel-HF-Energie** (Capture Fraction = 1 − 0,811²); Gradienten-Energie der Basis nur **0,742** des Ziels.
- **Headroom-Gate: PASS.** Es existiert ein messbarer Rekonstruktionsspielraum oberhalb der 1080p-Grenze plus Kompressionsverlust im oberen 1080p-Band. Die Lanczos-Basis ist dabei bereits die staerkste klassische Spatial-Referenz (Bicubic/Bilinear liegen in PSNR darunter, z. B. Mittel 42,64 dB Lanczos vs. ~42,3/41,2 dB in Stichproben).

## 3. Degradationsprofil (PS5 vs. Simulation)

**PS5-Live-Profil (Evidenz: SPS/VUI aus `spsHex`, `docs/A64.7c`, `A64.24`, `A64.25`):** HEVC/H.265 **Main10** (`profile_idc=2`), 10 Bit (`spsBit=10`), 4:2:0, 1920x1088 mit Crop auf 1920x1080, limited/video range, BT.2020/PQ/BT.2020nc, `chroma_loc_info_present_flag=0` -> Left-Siting, GOP ~1850 Frames (~30,8 s bei 60 fps), 60 fps Decode / **~30 unique Frames/s**, gemessene Bitrate ~8,96 Mbit/s im Mittel (39,5 s, P95 1-s-Fenster 18,93 Mbit/s; andere Messungen/6573 ~12,9 Mbit/s). Der P010-Decoder-Output allein beweist **nicht**, dass der Bitstream 10 Bit ist — der Live-SPS-Parse (`general_profile_idc=2`, `spsBit=10`) tut es.

**Simulation:** HEVC Main10 10 Bit 4:2:0, 1080p, yuv420p10le, PQ/BT.2020 limited, langer GOP (keyint=1850) + 4 B-Frames, 30 fps unique frames, 11,5-14,2 Mbit/s (Mittel 12,9). **Nicht abgedeckt:** 60-fps-Transport mit Duplikaten (30 unique/s), echte Chroma-Inhalte, HUD/UI/Text, Spiel-Texturstatistik, exakte PS5-Encoder-Parameter/Rate-Control, echte 4K-Referenz. Details `degradation_profile.json`.

## 4. Single-Frame-SR-Feasibility (RFDN-lite, 1080p -> 2732x1537)

**Modell (`sr_baseline.json`):** RFDN-lite, C=24, 6 Residual-Bloecke (Depthwise 3x3 + Pointwise 1x1), Pre-Tail-DW3x3, bilineares Feature-Upsample auf 273x273 (Training) bzw. 2732x1537 (Inferenz), Tail-Conv 3x3 24->2 (Residual `tanh*0,10` + Confidence `sigmoid`), Tail zero-init (Start = Identitaet), **5.954 Parameter**, Rezeptivfeld **≥ 17 Input-Pixel**, ca. **6.059 MAC/Input-Pixel** = **~25,1 GFLOPs pro 1080p-Frame**. Basis = Lanczos-3-Upscale des degradierten Frames.

**Training:** 192x192-Input-Crop -> 273x273-Target-Crop (exakte bilineare Target-Grid-Ausrichtung auf die Full-Frame-Rekonstruktionsgeometrie; ein erster Lauf mit gerundeten Integer-Crops war misaligned und wurde archiviert: `sr_results_misaligned.json`, Trainingsloss 0,0186 vs. 0,0136 nach Fix). Batch 16, Adam 5e-4 cosine, max. 12.000 Steps geplant, Eval alle 500, geplantes Early Stopping 2.000 Steps. Loss = 1,00 Charbonnier + 0,10 Multi-Scale-Gradient (1,2,4) + 0,02 Halo (7x7-Min/Max-Ueberschwinger) + 0,02 LPIPS-Proxy (Multi-Scale-Laplacian-L1; **echtes LPIPS offline nicht verfuegbar** — kein Paket/VGG-Gewichte ohne Netzwerk/Install). Kein GAN, keine Diffusion.

**Abbruch nach 1.500 Steps:** GPU drosselte thermisch auf 493-658 MHz (91 °C, ~0,55-0,65 s/Step; 12.000 Steps > 2 h). Wichtiger: Validierungs-PSNR war bei allen Evals negativ und verschlechterte sich leicht, waehrend der HF-Fehler nur langsam sank — die Gates lagen ausser Reichweite:

| Step | Val PSNR Basis | Val PSNR Out | Δ PSNR (dB) | HF-Fehler-Ratio | Val MAE Basis→Out | Confidence Mean |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 47,074 | 47,028 | **−0,046** | 1,0004 | 2,705 → 2,725 | 0,911 |
| 1000 | 47,074 | 47,013 | **−0,061** | 0,9896 | 2,705 → 2,731 | 0,949 |
| 1500 | 47,074 | 47,008 | **−0,066** | 0,9779 | 2,705 → 2,742 | 0,967 |

Bester Checkpoint nach Val-PSNR = Step 500. **Finale Auswertung des besten Checkpoints** (12 Frames/Clip):

| Split/Clip | PSNR Basis→Out (dB) | Δ PSNR (dB) | HF-Fehler-Ratio | HF-Reduktion | MAE Basis→Out | Grad-Ratio Basis→Out | Halo Mean Basis→Out | Flicker-Ratio Out/Base | Conf / Resid (Codes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Val Daylight1 | 46,964 → 46,916 | −0,048 | 1,0004 | −0,04 % | 2,724 → 2,744 | 0,925 → 0,913 | 0,106 → 0,115 | 1,0026 | 0,911 / 0,23 |
| **Test Flowers** | 44,640 → 44,564 | **−0,076** | 1,0001 | −0,01 % | 4,188 → 4,204 | 0,917 → 0,903 | 0,025 → 0,022 | 1,0013 | 0,913 / 0,44 |
| **Test Porsche** | 48,524 → 48,343 | **−0,181** | 1,0004 | −0,04 % | 2,432 → 2,459 | 0,866 → 0,849 | 0,020 → 0,015 | 1,0086 | 0,903 / 0,31 |
| **Test Mean** | | **−0,129** | **1,0002** | **−0,024 %** | | | | **1,0050** | |

- Train-Subset (4 Frames/Clip, gleicher Checkpoint): PSNR-Gewinn Bonfire +0,020, Chasing4 −0,102, CourtYard −0,139, Furniture −0,012, football1 −0,081, firework −0,029 dB → selbst auf Trainingsclips keine stabile Verbesserung (kleines Modell, 72 Trainingsframes, Domain-Mismatch, nur 1.500 Steps).
- Gradienten-Ratio sinkt (0,917→0,903 / 0,866→0,849): das Modell glaettet leicht statt Detail zu rekonstruieren; HF-Fehler bleibt praktisch unveraendert.
- HUD-/Text-Negativtest (synthetischer 203-nit-HUD-Overlay, 18.824 Pixel, Schrifthoehen 26/44 px, Rahmen/Balken/Crosshair): HUD-wMAE gegen Overlay-Ziel Flowers 45,16→45,31, Porsche 63,43→63,67 Codes; mittleres |Residual| im HUD-Bereich 3,00 / 4,06 Codes, Confidence 0,94. 1:1-Crop (`F:\a64data\iq003\hud_Flowers_crop.png`): keine sichtbare Zerstoerung/Verfaelschung, aber auch keine Verbesserung — Gate „keine sichtbare Verfaelschung" visuell unauffaellig, numerisch leicht schlechter.
- 1:1-Crops Ziel | Basis | SR: `F:\a64data\iq003\sr_Flowers_f6_crop.png`, `sr_Porsche_f6_crop.png`, `sr_Daylight1_f6_crop.png` — visuell nahezu identisch zur Basis, kein sichtbarer Detailgewinn.

## 5. Gate-Bewertung (Test-Clips Flowers, Porsche; gegen 2732x1537-Referenz)

| Gate (ChatGPT IQ-AUDIT-003) | Anforderung | Ergebnis | Status |
|---|---|---|---|
| PSNR vs. Spatial-Basis | ≥ +0,20 dB | Test-Mittel **−0,129 dB** (Flowers −0,076 / Porsche −0,181; Val −0,048) | **FAIL** |
| Hochfrequenzfehler | ≥ 10 % geringer | Test-Mittel **+0,024 %** (Fehler leicht hoeher; Val −0,04 %; bester Val-Zwischenstand bei Step 1500 nur −2,2 % bei PSNR −0,066) | **FAIL** |
| LPIPS | ≥ 3 % Verbesserung | **NOT MEASURED** (offline nicht verfuegbar; Laplacian-Proxy) | **offen** |
| Halos | keine Verschlechterung | Halo-P95 Test 0 → 0,00015 Codes (praktisch null); Halo-Mittel auf Test leicht niedriger (Glaettung), Val leicht hoeher (0,106→0,115) | **neutral / grenzwertig** |
| Flimmern | nicht schlechter als Basis | Test-Mittel Ratio **1,0050** (Val 1,0026) | **FAIL (leicht)** |
| Text/HUD | keine sichtbare Verfaelschung | Crop unauffaellig; wMAE +0,15/+0,24 Codes, Resid 3-4 Codes | **visuell ok, numerisch leicht schlechter** |
| Vegetation/Wasser | natuerliche Details, kein Verschmieren | visuelle Abnahme auf iPad steht aus; offline keine Detailverbesserung, leichte Glaettung | **offen / negativ** |
| CoreML P95 | ≤ 6 ms/unique Frame | offline projiziert **~25,1 GFLOPs/Frame** (gleiche Groessenordnung wie gescheitertes A64 V2 mit ~29 GFLOPs -> 13,7 ms P50 ANE); kein Build/Inference erlaubt | **Projektion FAIL-Risiko** |
| Gesamt P95/P99 | ≤ 12 / ≤ 16,7 ms; Thermik/Taktung | nicht gemessen (kein Build); 6573-Baseline unveraendert | **offen** |

## 6. Entscheidung & Empfehlung

- **Referenzpaare/Headroom: PASS** (messbarer HF- und Kompressionsspielraum).
- **Temporal-Oracle & Optical Flow: NO-GO** (siehe `IQ_AUDIT_003_TEMPORAL_ORACLE.md`: bestes Oracle +0,08 dB Mean, Flow +0,03 dB, HF-Reduktion < 0,4 %).
- **Single-Frame-RFDN-lite-Feasibility: NO-GO (offline).** Alle gemessenen Pflichtgates (PSNR, HF-Fehler, Flimmern) werden deutlich verfehlt; Halos/LPIPS/HUD sind nicht besser; Modell glaettet und kostet ~25 GFLOPs/Frame. Kein Preview-Build, kein Training des Produktionsmodells, **6573 bleibt unveraendert aktiv**.
- **Einordnung der Aussagekraft:** eingeschraenkt durch (a) nur 72 Trainingsframes aus 6 Kamera-/Videoclips (keine PS5-Spiele/HUD), 12 Frames/Clip; (b) Training nach 1.500 von max. 12.000 Steps wegen thermischem Throttling und negativem Val-Trend gestoppt; (c) echte LPIPS nicht gemessen. Der HF-Fehler-Trend (Val 1,0004→0,9779) zeigt, dass ein laengeres Training kleine HF-Gewinne (~2 %) erzielen koennte, aber nicht die geforderten ≥ 10 % HF bzw. +0,20 dB, und nicht ohne PSNR-Verlust.
- **Naechster Entscheidungsbedarf (an ChatGPT):** Kein blindes groesseres Modell (NO-GO laut Entscheidung). Optionen: (1) echte PS5-Daten (PS5-4K-Spielaufnahme + synchroner Remote-Play-Stream) als Trainingsdomäne, (2) klarer begrenzter Detail-Synthese-Ansatz auf 2732x1537 mit identitaetsnaher Confidence und deutlich mehr Diversitaet, (3) Datenmenge/Domain zuerst (z. B. 9 Clips x mehr Frames, Game/HUD) und erst dann Architektur, (4) Parken des SR-Zweigs. 6573 bleibt unangetastet, bis ein belastbarer positiver Nachweis vorliegt.
