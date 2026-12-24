# IQ-AUDIT-002: Offline-Baselines Temporale Rekonstruktion & Neuronale Restauration

Stand: 24.12.2026. Read-only/offline Experimente auf dem PC (GTX 1060 6 GB via WSL), keine App-/Build-Aenderung, 6573 unveraendert aktiv.

## 1. Testdaten (PS5-aehnliche Degradation, 1080p 30 fps, HDR10)

- Quellen: LIVE-HDR-Referenzclips (4K60 HDR10, BT.2020/PQ), 4K→1080p Lanczos, 30 fps, yuv420p10le, x265 Main10 (medium, keyint 1850, bframes 4, CRF-Suche auf ~12-13 Mbit/s), decode mit ffmpeg auf 1080p-P010.
- Clips: Flowers (11,90 Mbit/s), Courtyard (12,73), Bonfire (12,70), Daylight1 (12,33), Chasing4 (13,37), Furniture (11,77). Je 16-24 Frames; Referenz = unkomprimierte 1080p-Luma (srcY), Test = decodierte Luma (decY). Nur Luma; Chroma/HUD/Game-UI noch nicht enthalten.
- Daten/Logs: `D:\a64data\iq_temporal\`, `D:\a64data\iq_ai\`; Skripte `tools/IQAudit/temporal_prep.py`, `temporal_proto.py`, `ai_prep.py`, `ai_train_restore.py`.

## 2. Temporale Rekonstruktion – einfacher Motion-Compensated-IIR-Filter (negativ)

- Setup: 2 Clips (Flowers, Courtyard) × 16 Frames. Block-Matching 8×8-Blöcke, ±3 px Suche, bilineares Warp, Residual-Reliability `alpha = amax * exp(-(r/sigma)^2)` (7×7 geglättet), State rekursiv; Varianten amax 0.35/0.5, sigma 3/4; Vergleich noMotion-Blend.
- Ergebnis Flowers (Decode-Baseline vs Referenz): PSNR 45,9631 dB / MAE 3,5601 Codes / Gradientenenergie 17,62 (Ref 18,31).
  - noMotion a0.5: PSNR 45,9501 (schlechter), MAE 3,5787.
  - **MC a0.35/s3:** PSNR **45,9974 (+0,034 dB)**, MAE 3,5554 (−0,005 Codes), Gradient 17,58 (leicht weicher), temporal_diff 10,25→10,18; a0.5/s3 45,9941; a0.5/s4 45,9788.
- Courtyard: Baseline 42,6085 dB / MAE 5,258; **MC a0.35/s3: 42,6124 (+0,004 dB)**; noMotion schlechter (42,5957).
- Rechenzeit: Block-Matching + Filter 63–105 ms/Frame auf GTX 1060 (nicht ansatzweise Echtzeit auf M1 ohne Spezialhardware).
- **Schlussfolgerung:** Klassisches temporales Blending/Denoise bringt bei 30 unique/s fast nichts (≤0,03 dB), leicht weicher; Kompressionsrauschen ist nicht der Hauptverlust. Der Verlust liegt raeumlich/high-frequency (Gradientenenergie ~3,8 % unter Referenz) → temporale Super-Resolution/BasicVSR++-artige KI waere ein anderes Projekt, einfacher History-Warp ist kein Hebel. `D:\a64data\iq_temporal\*\temporal_results.json`, Crops `temporal_crop_f10.png`.

## 3. Neuronale Restauration – Tiny-Depthwise-CNN (Baseline, negativ)

- Modell `TinyRestore`: 1→16 Conv3x3, 2 Depthwise-Separable-Residual-Bloecke (24 Kanaele), Tail 3x3→1 Residual; **2.897 Parameter**, ~3.376 MAC/px, ~14 GFLOPs pro 1080p-Frame; letzte Schicht Null-init (Start = Identitaet).
- Training: 4 Trainingsclips (Flowers, Courtyard, Bonfire, Daylight1) ×16 Frames; Val: Chasing4, Furniture ×16. 128×128-Patches, Batch 12, 2500 Steps, Adam 2e-3 cosine, 87 s auf GTX 1060. Loss: Charbonnier + 0,5×Gradient-L1 + 0,005×Residual-L1 (kein LPIPS/GAN).
- Validierung (1080p-Vollbilder, Codes):
  - Chasing4: Decode MAE 3,1409 Codes / PSNR 45,3525 dB / Gradient 0,9772 (rel. Ref) → Modell MAE 3,1547 / PSNR 45,3513 / Gradient 0,9781.
  - Furniture: Decode 3,6554 Codes / 45,2314 dB / Gradient 0,8950 → Modell 3,6617 / 45,2340 / 0,8958.
  - Beste mittlere PSNR-Aenderung über alle Evaluierungen: **+0,0024 dB** (praktisch null), MAE ±0,01 Codes.
- **Schlussfolgerung:** Ein 7×7-Rezeptivfeld-Restaurator (2,9k Parameter) kann bei 12-13 Mbit/s x265-1080p fast nichts messbar verbessern; der Decode ist bereits PSNR 42,6–46,0 dB, und der Detailverlust ist eher strukturell/hochfrequent als Rauschen. Das bestätigt: kein blindes Training kleiner Restauratoren. Fuer einen sichtbaren DLSS-artigen Sprung braucht es (a) groesseres Rezeptivfeld/Multi-Scale (RFDN/IMDN/ESPCN-Feature-Domain) + deutlich mehr und passendere Daten (Game/HUD/Text, echte 4K-HDMI-vs-Stream-Paare), (b) perzeptuelle/Gradienten-Loss und ggf. generative Detail-Synthese, (c) klare M1-Latenzbudgets (<8-10 ms) und (d) Temporalitaet nur mit echtem Multi-Frame-Rekonstruktionsmodell.
- `D:\a64data\iq_ai\train_restore.log`, `restore_results.json`, `tiny_restore_best.pt`, Crops `restore_val_chasing4_s*.png`, `restore_val_furniture_s*.png`.

## 4. Naechste Experimente (offline, priorisiert)

1. **Stufe-1-Modell groesser/zielgerichteter:** RFDN/IMDN-artiger 1080p-Restaurator mit Multi-Scale-Featuren, groesserem RF (≥15x15), LPIPS/Gradienten-Loss und Residual-Guard; zunaechst offline auf erweitertem Clip-Set (alle 9 LIVE-HDR-Referenzen + Netflix-Quellen + synthetische HUD-/Text-Grafiken); Metriken PSNR/MAE + Gradient/Detail + Halb-/Viertel-Residualstatistik; M1-Latenz abschaetzen.
2. **Echte PS5-Paare:** 4K-HDR-HDMI-Capture + synchroner Remote-Play-Stream; Alignment/Frame-Mapping; Trainingsziel „Referenz aus Stream rekonstruieren"; sonst synthetische PS5-Degradation mit HUD/Text und Game-nahen Inhalten erweitern.
3. **Temporale KI (Stufe 2):** BasicVSR++-artige Multi-Frame-Rekonstruktion erst nach Stufe-1-Erfolg; 30 unique/s, Duplikate/Dedup, Occlusion-Masken; offline Flow-Qualitaet prüfen.
4. **HDR/QHDR:** display-adaptive lokale Highlight-Verarbeitung erst wenn Restauration steht; keine globalen Farb-/Gain-Kurven.
