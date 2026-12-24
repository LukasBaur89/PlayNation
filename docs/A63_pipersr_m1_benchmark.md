# A63.1 – PiperSR M1 Reality Benchmark (dokumentiert, Assets nicht mehr im App-Bundle)

Datum: 2026-12-21. Gerät: iPad Pro 12.9" M1 (iPad13,8), iPadOS 27.2.1 (24B156), Build 6565 (Commit facf872).
A61-Live-Stream (Vision an) lief parallel. Modell: PiperSR by ModelPiper (CC BY 4.0, https://modelpiper.com).

## Ergebnis

| Test | ComputeUnits | Latenz |
|---|---|---|
| Tile-Modell `PiperSR_2x` 128×128→256×256 (n=200) | .cpuOnly | P50 38,0 ms / P95 39,4 ms |
| | .cpuAndNeuralEngine | **P50 2,98 ms / P95 5,23 ms** |
| | .all | P50 3,00 ms / P95 4,96 ms |
| Tile-Modell, dynamisch zur Laufzeit kompiliert (`MLModel.compileModel`, 132 ms) | .cpuAndNeuralEngine | P50 3,00 ms / P95 5,38 ms (kein Unterschied zu statisch) |
| Vollbild-Tiling 1920×1080→3840×2160 (128px-Tiles, 16px Overlap, 180 Tiles/Frame, inkl. Crop/Assembly) | .cpuAndNeuralEngine | **697,6 ms/Frame** (~1,43 fps) |
| Full-Frame `PiperSR_2x_video_720p` 640×360→1280×720 | .cpuAndNeuralEngine | P50 91,5 ms / P95 101,3 ms |
| 854×480→1708×960 | .cpuAndNeuralEngine | P50 177,0 ms / P95 184,8 ms |
| 1280×720→2560×1440 | .cpuAndNeuralEngine | P50 373,2 ms / P95 378,8 ms |

- MLComputePlan: Tile-Modell 138 Ops – 30 auf ANE, 2 auf CPU (cast), 106 const; `.all` identischer Plan, aber Full-Frame-Modell mit `.all` ~22–32 % langsamer als `.cpuAndNeuralEngine`.
- Speicher-Footprint: 451 MB → 468 MB (nach Tile-Bench) → 948 MB (Ende inkl. Video-Bench).
- Bildvergleich (echter GTA-V-Frame, sRGB-Testpfad): leichte Schärfe-/Detailzunahme gegenüber Bicubic, keine Tile-Seams, aber kein „Wow"-Sprung.
- Entscheidung: PiperSR nicht als Live-Upscaler; Modell-Assets (PiperSR_2x, PiperSR_2x_video_720p, Roh-mlpackage) aus dem App-Bundle entfernt; Benchmark-Ergebnisse hier dokumentiert.
