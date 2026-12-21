# A64.1 CoreMLProbe + Residual-Kandidat A64ResidualV0 (Diagnose, NICHT Shipping)

Build 6572 (Spatial-Basis) bleibt unangetastet. Dieses Verzeichnis enthaelt die eigenstaendige
Diagnose-App `CoreMLProbe` (eigenes CI-Workflow `coremlprobe.yml`, nicht Teil des PlayNation-Targets)
und den ersten Kandidaten `A64ResidualV0.mlpackage`.

## Kandidat A64ResidualV0 (Initialgewichte, noch nicht trainiert)
- Eingang: `[1,5,540,960]` float16 = 4 Kanaele aus 2x2-Pixel-Unshuffle des aktuellen 1080p-P010-Luma
  + 1 Guidance-Kanal (Spatial-Basis-Luma, 2x verkleinert).
- Ausgang: `[1,5,540,960]` = 4 Residual-Kanaele (tanh * 0.12, begrenztes Luma-Detailresiduum, via Pixel-Shuffle
  zurueck auf 1080p) + 1 Zuverlaessigkeitsmaske (sigmoid). Keine Farben, keine Geometrie; Chroma/HDR bleiben unberuehrt.
- Architektur: 7x Conv2d 3x3 (5->36, 5x 36->36 mit ReLU/Residual-Skips, 36->5) -> 61.781 Parameter.
- Rechenlast (960x540 = 518.400 px): 31,91 GMACs = 63,83 GOPS (Details: `A64ResidualV0_report.json`).
  Hochrechnung mit PiperSR-Anker (~5 TOPS effektiv auf M1 ANE): ~12,8 ms; bei 4 TOPS ~16,0 ms.
- Konvertierung: coremltools 9.0 (WSL), mlprogram, compute_precision=FLOAT16, minimum iOS 18.
  Modellgroesse ~138 KB.

## Revidiertes M1-Gate (A64.0, ChatGPT)
- CoreML-Inferenz P50 <= 16 ms, P95 <= 23 ms; Pre/Post GPU P50 <= 1 ms, P95 <= 2 ms; gesamt P50/P95 <= 17/25 ms; 30 Hz.
- Bei verspaeteter/ungueltiger Ausgabe: reines Spatial, niemals altes Residuum auf neues Frame.
- 10-min-Lauf: >= 29,5 Unique FPS, Thermal nicht relevant hoeher als Spatial-Baseline, EDR stabil.

## Probe-App
- `CoreMLProbe.swift`: laedt `A64ResidualV0.mlmodelc`, erzeugt synthetischen Input `[1,5,540,960]`,
  misst fuer `.cpuAndNeuralEngine`, `.all`, `.cpuOnly`: Ladezeit, erste Prediction, Warm-up (10),
  dann bis 500 Prediction-Laeufe (Abbruch nach 8 s, min. 25), P50/P95/min/max, Speicher-Footprint,
  Thermal; `MLComputePlan`-Zuordnung (Ops -> ane/gpu/cpu/none). Ergebnis: `Documents/a64_probe.json`.
- Build: `ci/build_coremlprobe.sh` via Workflow `coremlprobe.yml` (swiftc + coremlcompiler, keine Xcode-Projektdatei).

## Datenquellen (A64.0, geplant; Lizenzen zu dokumentieren)
- Singularity (Blender Studio, CC BY 4.0) - 4K-HDR-Referenz.
- Big Buck Bunny (Blender Foundation, CC BY 3.0) - Bewegung/Textur (SDR, nicht als HDR-Referenz behandeln).
- Sintel (Blender Foundation, CC BY 3.0) - Strukturen/Bewegung (4K-Master verfuegbar).
- GTA-6-Holdout: nur lokal aufgezeichnete PS5-Stream-Sequenzen, ausschliesslich Abnahme, nicht Training.
