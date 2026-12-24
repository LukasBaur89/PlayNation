# IQ-AUDIT-004: Spatial Reconstruction Bake-off (FSR1 EASU vs Lanczos vs 6573 MetalFX)

Stand: 24.12.2026. **6573 bleibt unveraendert aktiv** (kein Build, keine Installation, keine Code-/HDR-Pipeline-Aenderung, kein Training). Offline auf PC/WSL (GTX 1060, thermal-throttled) + ein notwendiger Diagnose-Capture mit der bereits installierten 6573 (Details §4; danach Baseline-Prefs verifiziert wiederhergestellt). Ergebnisse: `out/quality_audit/iq004/{easu_metrics,hdr_comparison,metalfx_comparison,nis_metrics,go_no_go}.json`, Crops `out/quality_audit/iq004/crops/`; Skripte `tools/IQAudit/iq004_*.py`; Rohdaten `F:\a64data\iq003\iq004\`, `F:\a64data\iq004_live\`.

## 0. Ergebnis in einem Satz

**EASU ist deutlich schlechter als die Lanczos-Basis und sichtbar weicher als der echte 6573-MetalFX-Output → EASU NO-GO; NIS wurde gemaess ChatGPT-Bedingung nicht untersucht; keine weiteren synthetischen Spatial-Experimente; 6573 bleibt aktiv.**

## 1. Umsetzung und Testdesign

- **EASU-Referenz:** offizielle AMD FidelityFX FSR 1 v1.20210629 `ffx_fsr1.h` (`FsrEasuF`, MIT-Lizenz), portiert in PyTorch (`tools/IQAudit/iq004_easu.py`). **Kein RCAS, keine Schaerfung, kein Zusatzpass.** Exakte `FsrEasuCon`-Konstanten fuer Eingang 1920x1080 → Ausgang exakt **2732x1537**. `easu_gray` ist bit-identisch zu `easu_rgb` auf Graustufen (max. Differenz 0.0).
- **Domänen getrennt:** (a) **PQ-codiert** (ST2084-Signal normiert, Display-/Perceptual-artig) und (b) **Linear-Light** (PQ-EOTF → EASU in linearem Licht, 1.0 = 1000 nits → PQ-OETF), wie von ChatGPT gefordert. Kein zusaetzliches Tonemapping, kein Highlight-Gain.
- **Referenz-Baseline:** Lanczos-3 (1920x1080 → 2732x1537), dieselbe Baseline wie IQ-AUDIT-003; zusätzlich der echte 6573-MetalFX-Output (§4).
- **Testdaten:** dieselben 9 LIVE-HDR-Clips × 12 Frames (4K→1080p x265 Main10 ~12,9 Mbit/s → Decode; Ziel = 4K→2732x1537 Lanczos), zwei zurueckgehaltene Testclips **Flowers, Porsche**; fuer Farb-/Chroma/HDR zusaetzlich echte Farbpaare (echte 4:2:0-Chroma im x265-Encode, 4 Frames: 0,3,6,9; Flowers CRF 17,0 ≈ 14,8 Mbit/s, Porsche CRF 10,88 ≈ 12,8 Mbit/s; Ziel RGB48 PQ/BT.2020).
- **Metriken:** PSNR/MAE gegen 2732x1537-Referenz; HF-Fehler-RMS (>0,5 cyc/1080p-Px) und Ratio zur Lanczos-Basis; Gradienten-Energie-Ratio zum Ziel; Edge-Sharpness (P90-Target-Kanten); Halo (Ueberschwinger ueber lokales 7x7-Ziel-Min/Max); Flicker (zeitlicher Fehler gegen Ziel-Differenz); Chroma (Cb/Cr PSNR/RMS/Bias/Magnitude); Highlight-PSNR (>203 nits); Linear-Luma-Ratio, PQ-Clipping.

## 2. Luma-Ergebnisse offline (9 Clips × 12 Frames)

Per-Clip (Mittel ueber 12 Frames, Δ = EASU − Lanczos):

| Clip | Split | Lanczos PSNR | EASU PQ Δ dB | EASU PQ HF-Ratio | EASU lin Δ dB | EASU lin HF-Ratio | Flicker-Ratio PQ / lin |
|---|---|---:|---:|---:|---:|---:|---:|
| Bonfire | train | 45,889 | −0,032 | 1,041 | −0,322 | 1,086 | 0,9998 / 1,0098 |
| Chasing4 | train | 39,734 | −0,954 | 1,112 | −1,954 | 1,240 | 1,0791 / 1,1543 |
| CourtYard | train | 35,936 | −1,391 | 1,153 | −2,856 | 1,366 | 1,0199 / 1,0670 |
| Daylight1 | val | 46,964 | −0,470 | 1,637 | −1,744 | 2,190 | 1,0360 / 1,0967 |
| firework | train | 33,026 | −0,222 | 1,043 | −1,019 | 1,181 | 1,0071 / 1,0433 |
| **Flowers** | **test** | 44,640 | **−0,600** | 1,222 | **−1,605** | 1,446 | 1,0331 / 1,0685 |
| football1 | train | 44,559 | −0,443 | 1,050 | −1,148 | 1,115 | 1,0080 / 1,0192 |
| Furniture | train | 44,744 | −0,302 | 1,147 | −0,758 | 1,249 | 1,0074 / 1,0167 |
| **Porsche** | **test** | 48,524 | **−1,146** | 1,195 | **−3,364** | 1,515 | 1,0713 / 1,1694 |
| **Test Mean** | | **46,582** | **−0,873** | **1,209** | **−2,485** | **1,480** | **1,052 / 1,119** |

Aggregat:

| Methode | Mean PSNR alle 9 | Mean PSNR Test | HF-Fehler-Ratio Test | HF-Reduktion Test | Grad-Ratio Test (Ziel=1) | Edge-Sharpness Test (Ziel=1) | Halo Mean Test | Halo P95 Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lanczos-3 | 42,669 | 46,582 | 1,000 | 0 % | 0,8915 | 0,9473 | 0,0224 | 0,000 |
| **EASU PQ** | 42,051 | 45,709 | **1,2088** | **−20,88 %** | **0,8613** | 0,9551 | 0,0142 | 0,000 |
| **EASU lin** | 41,027 | 44,098 | **1,4805** | **−48,05 %** | **0,8672** | 0,9719 | 0,0144 | 0,000 |

- EASU verliert in **allen 9 Clips** sowohl PQ-codiert als auch linear; PQ-codiert ist die guenstigere Domäne, linear verliert deutlich staerker.
- **HF-Fehler steigt** statt zu sinken (+20,9 % Test-Mean PQ, +48,0 % linear); HF-Fehler-Ratio > 1 in jedem Clip (PQ), d. h. EASU entfernt sich vom 4K-Ziel.
- Gradienten-Energie liegt weiter vom Ziel entfernt (0,861 PQ / 0,867 lin vs 0,892 Lanczos); die Edge-Sharpness auf den staerksten 10 % Zielkanten ist bei EASU minimal hoeher (0,955 PQ) — EASU kompensiert mit Randkontrast, ohne echte Details zu rekonstruieren; netto Gradient naeher an Lanczos/weicher.
- Halo/Hard-Clip: keine Verschlechterung (P95 0 in Testclips, Mean sogar niedriger = weicher); Flicker verschlechtert sich um +5,2 % (PQ) / +11,9 % (linear) relativ zur Lanczos-Basis.
- 1:1-Crops (Ziel | Lanczos | EASU PQ | EASU lin): `crops/Flowers_f6_luma.png`, `crops/Porsche_f6_luma.png`, `crops/Daylight1_f6_luma.png` (alle 9 Clips im Rohordner `F:\a64data\iq003\iq004\crops\`).

## 3. Chroma-, HDR- und Farbvergleich (echte Farbpaare, Testclips)

| Metrik (Test-Mean) | Lanczos | EASU PQ | EASU lin |
|---|---:|---:|---:|
| Luma PSNR (dB) | 45,932 | 45,189 (−0,743) | 44,291 (−1,642) |
| Cb PSNR (dB) / Cb RMS (Codes) | 42,515 / 7,097 | 42,609 / 7,022 | 42,411 / 7,225 |
| Cr PSNR (dB) / Cr RMS (Codes) | 47,893 / 3,826 | 47,949 / 3,804 | 47,908 / 3,824 |
| Chroma-RMS-Ratio vs Lanczos (Cb / Cr) | — | 0,989 / 0,994 | 1,012 / 0,998 |
| Chroma-Bias |Cb/Cr| (Codes) | — | 0,145 / 0,133 | — |
| Chroma-Magnitude-Ratio | 0,998 | 0,999 | 1,001 |
| Highlight-PSNR >203 nits (dB) | 46,648 | 45,727 | 45,613 |
| Linear-Luma-Ratio (Out/Target) | 1,021 | 1,022 | 1,019 |
| PQ-Clipping-Anteil | 0 | 0 | 0 |

Per-Clip: Flowers Luma Lanczos 44,248 → EASU PQ 43,666 (−0,582) / lin 43,182 (−1,066); Porsche 47,617 → 46,712 (−0,905) / 45,399 (−2,218). Highlights (>203 nits) verlieren ebenfalls (Flowers 44,94→44,32/44,49; Porsche 48,36→47,14/46,74).

**Bewertung Chroma/HDR:** Keine sichtbare Farb-/Chroma-Verfaelschung (Cb/Cr-RMS innerhalb ±1,2 % von Lanczos, Bias |Mittel| < 0,15 Code, Chroma-Magnitude ~1,000, Linear-Luma-Ratio wie Lanczos ~1,02, kein PQ-Clipping, keine neuen Halos). **Aber:** kein Chroma-/HDR-Gewinn; Highlights und Luma werden schlechter. 1:1-Farbcrops: `crops/color_Flowers_f6.png`, `crops/color_Porsche_f6.png` (Ziel | Lanczos | EASU PQ | EASU lin).

## 4. Vergleich gegen den echten 6573-MetalFX-Output

**Verfuegbarkeit:** Fuer die 9 Offline-Clips liegen **keine** Full-Resolution-MetalFX-Outputs gespeichert vor (A64.23-Materialisierung enthaelt nur einen auf 540x960 herunterskalierten Guide aus anderen 60-Frame-Fenstern; nicht dasselbe Material und nicht full-res → keine Referenz-PSNR gegen 2732x1537 möglich). Fuer den geforderten echten 6573-Vergleich wurde deshalb mit der **bereits installierten 6573** auf dem iPad ein eingefrorener Frame ueber den vorhandenen Diagnose-Mechanismus (`px.freeze=1` + `Documents/shotflag`) gedumpt — **kein Build, keine Installation, keine Code-Aenderung**. Derselbe eingefrorene Quellframe wurde zweimal gerendert:
1. **6573-Baseline:** `px.easu=0` (MetalFX Spatial Linear, RGBA16F) → `final16.raw` (RGBA16F 2732x1537 linear, 1.0=1000 nits), `shotY.raw`/`shotC.raw` (P010-Output), `shotmeta.json`.
2. **EASU (bereits in 6573 kompilierter optionaler Pfad, Default aus):** `px.easu=1` (im Linearpfad arbeitet `px_easu` auf den linearen RGBA16F-Daten und schreibt gesaettigt in RGBA16F; entspricht damit dem **Linear-Light**-EASU-Test) → gleiche Dumps fuer denselben eingefrorenen Frame.
Danach: `px.easu=0`, `px.freeze=0`, `px.a61Minimal=1`, `px.scalerMode=1`, `px.hdrLinear=1`, `px.chromaPhaseFix=1`, `params.txt` + Diagnosedateien entfernt; **Prefs verifiziert:** chromaPhaseFix=true, freeze=false, a61Minimal=true, scalerMode=1, hdrLinear=true, easu=false; perf: `hdrLin=1, linActive=1, rcasMode=0, scalerMode=1, rP50=8,49 ms, uniqProc=29,98/s, edrCur=3,90, thermal=0`. (Provenienz: `metalfx_comparison.json`, `live_capture.json`.)

**Ergebnis am selben Frame (MetalFX vs EASU linear, final16/P010):**

| Metrik | MetalFX (6573) | EASU linear | EASU/MetalFX |
|---|---:|---:|---:|
| Mittlerer Gradient (PQ-Codes) | 15,58 | 11,93 | **0,765** |
| Top-5%-Kanten-Gradient | 89,92 (P99) | 77,36 (P99) | 0,819 |
| HF-Energie >0,5 cyc/1080p-Px | 0,001521 (0,152 % AC) | 0,000568 (0,057 % AC) | **0,373 (−63 %)** |
| Luma-PQ-Differenz RMS (Codes) | — | 7,98 (MAE 4,78, P95 17,8) | PSNR zueinander 42,16 dB |
| Pixel-Versatz (beste Verschiebung) | — | dy=0, dx=0 | keine Verschiebung |
| Chroma Cb/Cr RMS-Diff (Codes) | — | 0,65 / 0,51 | Bias < 0,1 Code |
| RGB-Mittel PQ-Codes (R/G/B) | 391,9 / 380,5 / 338,6 | 392,5 / 381,1 / 339,1 | +0,6 alle Kanaele |
| Mittlere Saettigung | 0,2111 | 0,2092 | leicht geringer |

- **Sichtbar:** Im 1:1-Crop ist MetalFX (links) klar schaerfer/detailreicher (Blaetter, Dach, Haare), EASU (rechts) deutlich weicher/verwaschener: `crops/live_metalfx_vs_easu_crop.png`, Vollbild `crops/live_metalfx_vs_easu_full.jpg`.
- **Fazit MetalFX:** EASU ist dem echten 6573-Output auf demselben Frame in Detail/HF/Gradient eindeutig unterlegen; Chroma/Farbe bleiben nahezu unveraendert (keine Farbverfaelschung), aber ohne jeden Gewinn. Der Live-Frame hat kein 4K-Referenzziel (anderer Inhalt als die 9 Clips), daher keine Referenz-PSNR fuer diesen Frame; die Referenz-PSNR-Gates werden ueber die Offline-Testclips (§2/§3) bewertet.

## 5. Gate-Bewertung (ChatGPT IQ-AUDIT-004)

| Gate | Grenze | Ergebnis | Status |
|---|---|---|---|
| Test-PSNR gegen 6573 (beide Testclips) | ≥ +0,15 dB, beide positiv | Offline vs. Lanczos-Spatial: Flowers **−0,600 dB**, Porsche **−1,146 dB** (PQ; linear −1,605/−3,364; Farbpaare −0,582/−0,905 bzw. −1,066/−2,218). Live vs. echtem MetalFX: EASU sichtbar weicher (Gradient 0,765×, HF −63 %). | **FAIL** |
| HF-Fehler | ≥ 5 % geringer | Test-Mean HF-Fehler **+20,9 %** (PQ) / **+48,1 %** (linear) hoeher | **FAIL** |
| Gradiententreue | naeher an 4K-Referenz | Test-Mean Grad-Ratio 0,861 (PQ) / 0,867 (lin) vs Lanczos 0,892; live 0,765 vs MetalFX | **FAIL** |
| Halo-Fehler | keine relevante Verschlechterung | Halo-P95 0 in Testclips, Halo-Mean niedriger (weicher); keine Overshoot-Zunahme | **PASS** |
| Chroma/HDR | keine sichtbare Farbverfaelschung | Cb/Cr-RMS ±1,2 % um Lanczos, Bias < 0,15 Code, Magnitude ~1,000, kein PQ-Clipping; Highlights PSNR −0,9/−1,0 dB | **PASS (keine Verfaelschung) / kein Gewinn** |
| Vegetation, Wasser, Text | keine neuen Artefakte | Keine neuen Ringing-/Halo-Artefakte, aber sichtbar weicher (Blaetter/Texturen/Haare im 1:1-Crop), kein Detailgewinn; Text/HUD nicht neu offline getestet | **FAIL (Qualitaet)** |
| NIS | vollständig nur bei EASU-Gewinn | Bedingung nicht erfuellt → **nicht untersucht** (`nis_metrics.json`: NOT_INVESTIGATED_CONDITIONAL) | — |

**Beide Testclips muessen positiv sein** — Flowers und Porsche sind beide klar negativ; ein Durchschnitt kaschiert nichts.

## 6. Entscheidung und naechster Schritt

- **FSR1 EASU: NO-GO.** Kein Testclip positiv, HF-Fehler deutlich hoeher, Gradient weiter vom Ziel entfernt, Flicker leicht schlechter; live gegen echten 6573-MetalFX sichtbar weicher (Gradient 0,765×, HF −63 %). PQ-codiert ist besser als linear, aber beide verlieren klar; Halo/Chroma/HDR unauffaellig ohne Gewinn.
- **NIS: nicht untersucht** (ChatGPT-Bedingung: nur bei relevantem EASU-/Erstvergleichsgewinn); `px.nis` bleibt Default aus, 6573 unberuehrt.
- **Keine weiteren synthetischen Spatial-Experimente** (RCAS-/Detail-Tuning, weitere Spatial-Upscaler). Gemaess ChatGPT: Wenn EASU ebenfalls verliert, ist **echte PS5-Datenerfassung die Voraussetzung fuer neue KI-Arbeit**.
- **Naechster Schritt: PS5-Erfassungspaket** (von ChatGPT spezifiziert): auf der PS5 manuelle 4K-Spielaufnahmen (Einstellungen → Aufnahmen und Übertragungen → Aufnahmen → 3840×2160 bei kompatiblem 4K-Display), Export der Originaldateien ueber die Mediengalerie auf USB; gleichzeitig denselben Spielabschnitt ueber Remote Play erfassen (moeglichst originale dekodierte P010-Frames vor MetalFX inkl. Zeitstempeln/Farbmetadaten; iPad-Bildschirmaufnahme ist kein Ersatz; eine neue Frame-Export-Diagnosefunktion waere separat freizugeben). Drei Szenen à ca. 20–30 s: (1) Vegetation/Gras/feine Oberflaechen, (2) Strassen/Gebaeude/Pflaster, (3) Bewegung/Kameraschwenks/Wasser. Beide Aufnahmen muessen dieselbe laufende Spielsituation zeigen; PS5-4K-Aufnahme ist komprimierte Referenz, keine verlustfreie HDMI-Aufnahme; Synchronisierung/Qualitaetspruefung zwingend. Diese Anleitung kann dem Nutzer direkt gegeben werden.
- **6573 bleibt unveraendert aktiv** (Baseline-Prefs und Perf nach dem Capture verifiziert); kein Build, keine Installation, keine HDR-Pipeline-Aenderung, kein Training.

**Limitationen:** (1) Fuer die 9 Offline-Clips existiert kein gespeicherter full-res MetalFX-Output; Referenz-PSNR-Gates nutzen Lanczos-3 als Spatial-Baseline, der echte 6573-MetalFX-Vergleich erfolgt am eingefrorenen Live-Frame (ohne 4K-Referenzziel). (2) Offline-EASU: 12 Frames/Clip Luma, 4 Farbframes/Clip fuer die zwei Testclips. (3) EASU linear-light ist ausserhalb der AMD-Empfehlung (perceptual/display-referred), wurde aber wie gefordert getestet; auch die guenstigere PQ-Domaene verliert deutlich. (4) Der Diagnose-Capture nutzte vorhandene 6573-Prefs (`px.freeze`, `shotflag`, `px.easu`), keine neue Funktion; Baseline danach verifiziert.
