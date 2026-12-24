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
- `CoreMLProbe.swift` (A64.2): vollstaendiger Metal-Datenpfad auf echtem Frame-Inhalt
  (`A64RealLuma1920x1080.raw` aus dataset3/ref/f043.png, als 10-Bit-limited P010-Code in r16Unorm):
  - Pre-Kernel `a64_pre`: 2x2-Pixel-Unshuffle 1920x1080 -> 4 Kanaele [960x540] fp16 + bilineare Spatial-Guidance.
  - CoreML `A64ResidualV0.mlpackage` -> `[1,5,540,960]` (4 Residualkanaele + Maske).
  - Post-Kernel `a64_post`: Pixel-Shuffle der 4 Residuen auf 1920x1080, bilinear auf 2732x1537, Maske,
    `base + clamp(res)*mask`; Spatial-Basis als `rgba16Float`, Chroma/PQ bleiben unberuehrt.
  - Tests: Pre-Unshuffle-Exaktheit (echtes Frame, synthetischer Impuls/Kante/1px-Schachbrett), Post-Injektion
    (Konstante, lokalisierter Impuls, alternierendes Muster), Null-Modell-Identitaet
    (`A64ResidualV0_zero.mlpackage`, tail=0 -> Residuum 0, Maske 0.5 -> Ausgang == Spatial), Latenz.
- Zusaetzlich CoreML-Benchmark fuer `.cpuAndNeuralEngine`, `.all`, `.cpuOnly` (Ladezeit, erste Prediction,
  Warm-up 10, bis 500 Laeufe / 8 s, P50/P95/min/max, Speicher, Thermal, MLComputePlan-Ops->Device).
- Ergebnis: `Documents/a64_probe.json`.
- Build: `ci/build_coremlprobe.sh` via `playnation.yml` Job `probe` (`build_num=probe`), swiftc +
  coremlcompiler (main + zero), kein Xcode-Projekt/Shipping-Target.

## Datengrenze (Update A64.3)
- **dataset3 ist Holdout und für Training gesperrt**: Herkunft aus GTA-6-Screenshots nicht
  ausgeschlossen; außerdem 1920×1080 SDR-8-Bit-H.264-Paare gleicher Auflösung (kein echtes
  4K→1080p, kein PQ/HDR). Keine Trainingsnutzung. Alle Altlasten bleiben unangetastet
  (Manifest `out/a64/inventory.json`).

## Datenquellen (A64.0, geplant; Lizenzen zu dokumentieren)
- Singularity (Blender Studio, CC BY 4.0) - 4K-HDR-Referenz.
- Big Buck Bunny (Blender Foundation, CC BY 3.0) - Bewegung/Textur (SDR, nicht als HDR-Referenz behandeln).
- Sintel (Blender Foundation, CC BY 3.0) - Strukturen/Bewegung (4K-Master verfuegbar).
- GTA-6-Holdout: nur lokal aufgezeichnete PS5-Stream-Sequenzen, ausschliesslich Abnahme, nicht Training.
