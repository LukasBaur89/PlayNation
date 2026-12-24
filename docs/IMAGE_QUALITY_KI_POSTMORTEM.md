# IMAGE_QUALITY_KI_POSTMORTEM (A64.23 / 6582 / E1)

Stand: 24.12.2026. Read-only Postmortem der zwei KI-Trainingstage; keine neuen Trainingslaeufe, keine Aenderung an 6573.

## 1. Was gebaut wurde

- **Modell A64ResidualV2** (`tools/A64Train/a64_model_v2.py`): 6× Conv2d 3x3 (C=24, ReLU, 3 Residual-Bloecke) + Tail Conv 24→4, `tanh` · `RES_SCALE=0.12`; **28.012 Parameter**, ca. **29 GFLOPs** pro 540×960-Frame (4 Ausgabekanaele = 2×2-Luma-Residual je Input-Pixel).
- **Eingabe 5×540×960 fp16:** 4 Luma-Phasen (2×2-Pixel-Unshuffle des dekodierten 1080p-Stream-Luma) + 1 Guide (bilinear auf 540×960 verkleinerte MetalFX-Spatial-Basis).
- **Ziel 4×540×960 fp16:** Residual = `(Ref_Y' − Spatial_Y')` (2732×1537-4:4:4-Referenz, auf 540×960 2×2-unshuffled), geclippt auf ±0.12 (PQ-Code-Domaene).
- **Daten (A64.23):** 6 Trainingsgruppen × 60 Frames = 360 (Sparks, Meridian, Chimera, live_hdr Bonfire, Furniture, Daylight1), 4 Dev-Gruppen × 60 = 240 (Nocturne, CourtYard, Flowers, Chasing4), 4×12 historische Blind-Clips (Sol Levante etc., nicht neu ausgewertet). Quellen: Netflix CC-BY + LIVE-HDR, 4K→1080p Lanczos-Downscale, x265-Encode per CRF-Suche auf ~8,96 Mbit/s, 60-Frame-Kombi-Clips aus 5 Fenstern; Materialisierung mit 1228 Checks/Alignment 60/60 PASS.
- **Training:** V2-only, L1 auf effektiver Korrektur, 128×128-Patches, Batch 8, Adam 1e-3, FP32-Master/FP16-Autocast, Seeds 20261221/22/23, max. 24k Steps, Patience 2000, clip-balanciert.
- **CoreML/Preview:** `.mlmodelc`/MLProgram (A64ResidualV2, tail-bias-gepatcht), Integration in Build 6580/6582 (`px.a64Mode`), Warmup 3 Pässe, Live-Preview 6582 auf iPad getestet.

## 2. Ergebnis

| Modell | Dev-240 MAE | rel. vs Zero | Anmerkung |
|---|---:|---:|---|
| Zero (keine Korrektur) | 0,01289547 | 0 % | Referenz |
| A64.22 V2 alt (72 Frames, 8k) | 0,0120791 | 6,33 % | Referenz alt |
| **A64.23 V2 neu (360 Frames, 24k)** | **0,0119460 ± 0,0000081** | **7,36 %** | 3 Seeds konsistent, +1,03 Pp. vs alt |
| A64.24 E1 (Dead-Zone, Step 7250) | 0,01287675 | +0,145 % | Kollaps Richtung Zero |
| A64.23 V2 Einzel-Dev | | | Nocturne **+2,6 % schlechter**, CourtYard −0,95 %, Flowers −1,88 %, Chasing4 −1,34 % |

- **6582 Preview (offizielles CI-IPA, A64 Mode an):** stabil, `state=2`, 4.250+ Frames, 0 Bypass/0 nonfinite, aber **Inferenz P50 13,74 / P95 14,22 / P99 14,47 ms**, `totalMs` P50 28,67 / P95 31,73 / P99 33,74 ms, `over33_33 = 1,4 %` (Deadline-Gate verfehlt), mem 289 MB, rP50 10,9/P95 13,4.
- **Visueller A/B (frozen):** A64 vs Spatial mean_abs 1,65/255, P95 6, P99 9, max 27; 6582-A64 annähernd bitidentisch (deterministisch).
- **VISUAL_NO_GO (Nutzer + eigene WLAN-Beobachtung):** waechsern/malerisch, feine Strukturen weg, Halos/Doppelkonturen, Moire an Gelaendern, Wasser verschmiert, Haut/Haare plastikartig/fleckig, Schatten fleckig, krisselige Ueberschaerfung, Flimmern/Ghosting in Bewegung.

## 3. Was schiefgelaufen ist (Root Causes, priorisiert)

1. **Falsches Rekonstruktionsproblem:** Das Modell sollte ein Luma-Residual (±0,12 ≈ ±123 10-Bit-Codes) auf einer 540×960-Basis vorhersagen, deren einziger Guide die bereits weichgezeichnete MetalFX-Spatial-Ausgabe (bilinear auf 540×960) ist. Echte Hochfrequenz-Details (Blaetter, Gras, Zaeune, Text) sind in dieser Repräsentation nicht enthalten → das Netz lernt mittlere Korrekturmuster/Klumpen („wax/painterly“) statt Detail-Rekonstruktion.
2. **Datendomäne ≠ PS5-Live:** Training auf synthetisch aus 4K herunterskalierten Kino-/Testclips (Netflix/LIVE-HDR) bei ~8,96 Mbit/s und 60-Frame-Fenstern; realer Stream ist 1080p-Game-Content mit ~12,9 Mbit/s, HUD/Text/UI, anderen Bewegungs-/Texturstatistiken, 30 unique/s. Kein einziges echtes PS5-/Game-Paar im Training; Nocturne-Dev-Regression (+2,6 %) war Warnsignal.
3. **Keine Temporalität:** Frameweise unabhängige Residuals auf 30 Hz → Flimmern, Ghosting, instabile Details; keinerlei Motion-/Warp-/History-Konsistenz im Loss oder in der Architektur.
4. **Zielfunktion/Metrik:** reines L1 im PQ-Code-Raum; keine Gradienten-/Perceptual-/Textur-/Halo-/Overshoot-/Temporal-Terme; Dev-MAE-Verbesserung von ~7 % korreliert nicht mit visueller Qualität; kleine MAE-Gewinne wurden mit massiven Strukturartefakten erkauft.
5. **Kein Confidence-/Guard-Mechanismus:** keine Maske/Schwelle, die zwischen sicherer Restauration und Halluzination unterscheidet; Residual unbegrenzt bis ±0,12; erzeugte Overshoot/Halos und zerstörte feine Strukturen.
6. **Dead-Zone E1 (A64.24):** Ziel `|t|≤0,005 → 0` setzte **46,16 % der Pixel** auf 0, die aber nur **11,38 % der L1-Masse** trugen; unveränderte L1 bestrafte korrekte kleine Korrekturen → Modell kollabierte auf Zero (E1 Step 7250 MAE 0,012877 = +0,15 % vs Zero; V2 0,012093 = +6,22 %; E1-Trainings-Loss 0,00713 künstlich niedriger als V2 0,00791).
7. **Latenz/Integration:** 28k-Param-CNN auf 540×960 = ~29 GFLOPs; auf M1/ANE 13,7 ms Inferenz + Pre-/Post-Pässe → Gesamtpfad P50 ~28 ms, P95 ~31,7, P99 ~33,7 ms, 1,4 % Deadline-Misses; mit 30-fps-Ziel (33,3 ms) kein Puffer für Stabilitaet/thermische Reserve.
8. **Architektur-/Repräsentationslimit:** Nur Luma (kein Chroma) und 540×960-Auflösung; 2×2-Unshuffle-Phasen sind eine lineare Umordnung, keine Detailinformation; kein Multi-Scale-Kontext, keine Nachbarschaft über 5×5 effektiv hinaus (7 Lagen 3x3).

## 4. Was behalten wird

- Materialisierungs-/Validierungs-Pipeline (1228 Checks, Alignment-Audit, Hashes, Manifeste), CoreML-Konvertierung/MLProgram-Patching, Laufzeit-Fallback (`a64Mode` State-Machine, 0-Bypass/Nonfinite-Checks), deterministische Dev-/Eval-Skripte, Duplikat-/Frame-Pacing-Erkenntnisse.
- Erkenntnis: 10-Bit-PQ-Pipeline neutral und korrekt; Grenze liegt in Quellenbandbreite/-auflösung + fixed MetalFX, nicht in einem Farb-/Range-Bug.

## 5. Rettungsplan (an ChatGPT-Strategie ausgerichtet)

- **Stufe 1 – Neural Restoration (klein, kontrolliert):** ESPCN/RFDN-artiges Modell (FP16, ANE-tauglich) auf 1080p-Luma/Chroma oder 540p-Feature-Domain, das reale Kompressionsartefakte (Blocking/Ringing) reduziert und vorhandene Details schärft, **ohne** neue Texturen zu halluzinieren. Daten: PS5-ähnliche Degradation (x265 Main10 ~12,9 Mbit/s, 4:2:0 Left-Siting, PQ/BT.2020) auf hochwertigen 1080p/4K-Quellen inkl. synthetischer HUD-/Text-Grafiken; ideal echte 4K-HDMI-vs-Stream-Paare.
- **Stufe 2 – Neural Detail Reconstruction:** erst nach Stufe-1-Erfolg; Multi-Scale-Netz (RFDN/IMDN/leichter Swin-Alternative) mit Confidence-Maske und Residual-Limit; optional temporal (BasicVSR++-artig) unter Beachtung von 30 unique/s.
- **Loss:** Charbonnier/Huber + Multi-Scale-Gradient + vorsichtig gewichtetes LPIPS + Temporal-Warp-/Konsistenz + explizite Halo-/Overshoot-Strafe; Dead-Zone-Loss verwerfen.
- **Inferenz:** FP16 CoreML, CPU+ANE, Tiling nur falls nötig; Ziel < ~8–10 ms Inferenz bei 1080p (oder 540p-Feature-Domain), damit Gesamtbudget < 16 ms bleibt; INT8/6-Bit-Palettisierung nur messen, nicht voraussetzen.
- **Temporal-Prototyp (offline):** Optical-Flow/Warp + History auf den 30 unique/s testen (Vegetation, Pflaster, Wasser, Himmel, dunkle Verläufe) vor jedem MetalFX-Temporal-Einsatz.
- **HDR/QHDR:** erst nach Daten-/Restaurationsbasis; display-adaptiv (EDR 3,9/Potenzial 16) + lokales Highlight-Management, keine globalen Blau-/Gain-Kurven.
- **Preview-Disziplin:** eigener opt-in Qualitätsmodus, 6573 jederzeit aktiv/Default; feste 5 Szenentypen; Abbruch bei Halos, Flimmern, Ghosting, künstlichen Texturen oder Latenz-/Thermal-Regression.
