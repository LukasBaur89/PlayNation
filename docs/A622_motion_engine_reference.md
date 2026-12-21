# A62.2 / A62.3 – Eigene Metal-Motion-Engine (Referenz, NICHT im Shipping-Target)

Status: **A62.4-Sichtabnahme nicht bestanden** (Nutzer: Vision gefühlt etwas stärker, Engine kein Vorteil, leichtes Wobbeln).
A62.5: `px.motionEngine`, Live-Dispatch, Runtime-Umschaltung und Probe-Code wurden aus `VideoDecoder.m` /
`A622MotionEngine.swift` entfernt. Der komplette Quellcode bleibt als Referenz in
`docs/a622/A622MotionEngine.swift.reference`; A62-Probe (`A62Probe.swift`, VTFrameProcessor) bleibt separat.

## Architektur (A62.2)
- Eingang: P010-Luma direkt (R16Unorm); Pyramide L2 240×135 / L1 120×68 / L0 60×34.
- L0 60×34: 5×5-SAD, Radius 4 px, Penalty 0,02/px gegen Randausreißer.
- L1 120×68: lokale Suche Radius 3 um L0-Flow; L2 240×135: Radius 2, 5×5-SAD; Konfidenz = (Mittel-SAD − Best-SAD)/(Mittel-SAD), SAD-Metrik.
- LK-Subpixel 240×135 (3×3, 2 Iterationen), luma-geführte 3×3-Glättung (`a622_smooth`, aus `px_mv_smooth` abgeleitet).
- K2-Reuse: `px_mv_blend` (alpha 0,45) + `px_mv_expand_depth` (mvsign +1, gmv 0, depthMix 0,5) verbatim.
- Ausgabe: 240×135-Grid, rg = Flow in Full-Res-Pixeln (cur→prev), b = Konfidenz, a = SAD; optional dichter 1920×1080-MV + Depth.
- Scene-Cut: mean SAD > 0,03 oder mean Konfidenz < 0,45 → `cut` (Live: `_tResetPending` → MetalFX `reset`/resetHistory, 1 Frame verzögert).

## Messungen (Build 6569, iPadOS 27.2.1, iPad13,8 M1)
### Synthetisch (Value-Noise 1920×1080 P010; Soll = cur→prev, Full-Res-px)
| Shift (+dx/+dy) | Soll | Engine mean | meanErr | p50Err | p95Err | conf | SAD | cut |
|---|---|---|---|---|---|---|---|---|
| +8/+4 | (−8,−4) | (−7,98,−3,91) | 1,36 | 1,15 | 3,06 | 0,62 | 0,0209 | nein |
| +24/+12 | (−24,−12) | (−23,98,−11,94) | 1,44 | 1,12 | 3,06 | 0,63 | 0,0203 | nein |
| +48/+24 | (−48,−24) | (−47,87,−23,77) | 1,06 | 0,17 | 1,25 | 0,82 | 0,0095 | nein |
| +96/+64 | (−96,−64) | (−95,19,−63,07) | 2,71 | 0,05 | 5,30 | 0,92 | 0,0055 | nein |
| statisch | 0 | 0 | – | – | – | 1,00 | 0 | nein |
| unähnlich (Cut) | – | – | – | – | – | 0,34 | 0,044 | **ja** |

### Vision-Vergleich (gleiche synthetische Paare, Vision 96×54, acc=0)
- +24/+12: Engine (−23,80,−11,97) vs Vision-kalibriert (−24,30,−12,32); meanCos 0,964; 97,7 % Zellen cos>0,5; Vision 51,8 ms.
- +96/+64: Engine (−91,13,−59,31) vs Vision-kalibriert (−93,44,−63,02); meanCos 0,943; 96,0 % Zellen cos>0,5; Vision 54,5 ms.

### Timing (30 Iterationen, Live-Stream parallel, thermal 2)
- Core (Pyramide + L0/L1/L2 + LK×2 + FlowOut + Smooth): GPU **P50 0,81–0,82 ms**, P95 1,45 ms (Lauf 1) / 2,36 ms (Lauf 2, zwei Contention-Ausreißer), min 0,78 ms.
- Post (px_mv_blend + px_mv_expand_depth 1920×1080 + Blit): GPU P50 0,50 ms, P95 3,6–3,7 ms.
- Vision pro Request: 48,6–57,5 ms.

## A62.3 Live-A/B (Build 6570, px.motionEngine 0=Vision / 1=Engine, Umschaltung ohne Neustart)
- Umschaltung 0→1→0: wirksam in <4 s, `motionActive` 0→1→0, kein Crash, shader ok.
- 8 Fenster (16 s + 4 s Settle, GTA 6): Vision rP50 Ø 13,52 ms; Engine Ø 14,96 ms (+1,44 ms); uniq ~30–37; dec 60; thermal 2; cut 0; inv 0.
- Nutzer-Sichtvergleich (2 angesagte Blöcke, gleiche Szene):
  - ENGINE: Kantenflimmern ja, Details stabil, Wobbeln „vielleicht ganz leicht", kein Ghosting.
  - VISION: „wobbelt", Kantenflimmern ja, kein Ghosting, Details gefühlt etwas stärker (minimal), „allgemein fühlt sich hier das Bild etwas stärker an".
- Fazit: Engine kein sichtbarer Gewinn, +~1,4 ms rP50 → A62.4 nicht bestanden; Vision bleibt Standard (A61).
