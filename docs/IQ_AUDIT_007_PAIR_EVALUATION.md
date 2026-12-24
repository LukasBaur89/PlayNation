# IQ-AUDIT-007: Paired Reference Evaluation Framework (offline)

Stand: 24.12.2026. Offline; **keine App-/Build-/Installations-/Training-Änderung; 6573 unverändert aktiv**. Dieses Audit baut das Bewertungswerkzeug für das erste korrekte PS5-4K-Referenz-/Remote-Play-Paar und validiert es synthetisch; es enthält **keinen** realen Qualitätsgewinn-Nachweis. EDGE-001 ist separat in `docs/IQ_AUDIT_007_EDGE_FORENSICS.md` dokumentiert.

Artefakte: `tools/quality_capture/{evaluate_pair.py, color_normalize.py, compare_detail.py, compare_temporal.py, edge_forensics.py}`; `out/quality_audit/iq007/{pair_evaluation_schema.json, metric_definitions.json, edge_forensics.json, synthetic_validation.json, go_no_go.json}`.

## 1. Werkzeuge und Aufgaben

| Tool | Aufgabe |
|---|---|
| `color_normalize.py` | Metadatengetriebene Farbnormalisierung: Transfer (PQ ST2084 exakt, BT.709/BT.1886 Gamma 2.4, sRGB stückweise), Primaries (BT.709↔BT.2020 in linearem Licht, D65), Range; gemeinsamer Arbeitsraum (BT.2020 linear, PQ: 1,0 = 10000 nits; SDR: Weiß = 1,0; gemischtes HDR/SDR mit explizit gekennzeichnetem SDR-Weiß, Default 203 nits). Unbekannte/fehlende Metadaten → Fehler, kein Raten. |
| `compare_detail.py` | Detail-/Kanten-/Halo-Metriken (PSNR, SSIM, HF-Fehler, Gradienten-/Edge-Sharpness-Ratio, Halo-Overshoot) und Farb-Bias-Proxies (RGB, Luma, Cb/Cr, Chroma-Magnitude). **LPIPS nur mit echtem Backend; sonst `null`/`NOT_MEASURED` — niemals Proxy als LPIPS.** |
| `compare_temporal.py` | Zeitliche Metriken auf zeitlich/geometrisch gepaarten Frames: Flicker-Fehler (Differenz der Temporal-Deltas), relative Flicker-Rate, Static-Ghosting (Eval-Delta in Referenz-statischen Pixeln), Temporal-Delta-Korrelation. Kein Optical Flow (framegleiche Differenzen). |
| `evaluate_pair.py` | Orchestriert Probe (`probe_media.py`) → Sync/Geometrie (`align_pairs.py`) → Farbnormalisierung → Detail-/Farb-/Temporalmetriken → Status- und Stufenfreigaben; Output gemaß `pair_evaluation_schema.json`. Enthält `--synthetic-validation`. |
| `edge_forensics.py` | EDGE-001-Reproduktion (exaktes Store-Modell inkl. 6449-Randblend); siehe `IQ_AUDIT_007_EDGE_FORENSICS.md`. |

Aufruf:
```
python tools/quality_capture/evaluate_pair.py --ref PS5_ref.* --cap remoteplay_pc.* --out out.json --origin pc_proxy
python tools/quality_capture/evaluate_pair.py --synthetic-validation out/quality_audit/iq007/synthetic_validation.json
```

## 2. Bewertungspipeline

1. **Synchronisierung:** 30-Hz-Bildmerkmale (32×18 Luma + Gradienten), vollständige Ähnlichkeitsmatrix, globales Lag, 2-s-Fenster-Driftfit → `offset_start_s`/`offset_end_s`, `drift_ppm`, Per-Frame-Korrelationen, Overlap, Low-Corr-Läufe, Cuts, Duplikate (aus `align_pairs.py`).
2. **Geometrie:** aktive Inhalts-BBox (Letterbox/Chrome-Erkennung), Aspekt-Differenz; bei >1,5 % Letterbox/Chrome wird automatisch auf den aktiven Bereich gecroppt und auf das Evaluationsraster (Default 2732×1537) skaliert. Beide Seiten werden auf dasselbe Raster gebracht.
3. **Farbnormalisierung:** RGB-Codes (ffmpeg RGB48) → linear (Transfer/Matrix aus Metadaten) → BT.2020 linear; gemeinsamer Arbeitsraum; Rücktransformation in die Referenz-Transferkurve (PQ oder SDR) für die Metrikdomäne. Mischpaare HDR/SDR werden markiert (SDR-Weiß-Annahme 203 nits explizit).
4. **Detail/Farbe:** Pro gesampeltem Frame im Overlap: PSNR (data_range=1,0), SSIM (8×8-Fenster), HF-Fehler (Box-Hochpass), Gradienten-Energie-Ratio, Edge-Sharpness (Top-10%-Referenzkanten), Halo (lokales 5×5-Referenz-Min/Max), RGB/Luma/Cb/Cr-Bias/RMSE, Chroma-Magnitude, LPIPS (nur falls echtes Backend).
5. **Temporal:** Sequenz aus `--temporal-frames` Frames bei `--temporal-fps` im Overlap (≤960 px Breite) → Flicker-/Ghosting-/Korrelationsmetriken.
6. **Freigabestufen** (strikt getrennt):

| Stufe | Bedingung | Bedeutung |
|---|---|---|
| `stage_proxy_sr_evaluation` | `origin=pc_proxy`, HDR verifiziert (PQ+BT.2020+≥10 Bit auf **beiden** Dateien), `sync_ok`, `geometry_ok` | Proxy-SR-Evaluation/Forschung (ob ein Verfahren aus dem PC-Remote-Play-Bild die PS5-Referenz besser rekonstruiert); **keine** Produktionsfreigabe |
| `stage_ipad_pipeline_evaluation` | zusätzlich/alternativ Originalframes der iPad-Pipeline **vor MetalFX** (freigegebene Diagnosefunktion) + PS5-Referenz, HDR verifiziert, Sync/Geometrie ok | Bewertung der konkreten 6573-Eingangspipeline |
| `stage_production_training_approved` | nur `VALID_PAIR` (iPad-Originalframes) + HDR verifiziert + Sync/Geometrie ok + explizites `--production-approval` | Produktionstraining; **nie automatisch**, nicht aus Proxy-Erfolg ableitbar |

Statusvergabe wie IQ-005: `VALID_PAIR` / `PROXY_ONLY` / `HDR_UNVERIFIED` / `REJECTED`. Bei `HDR_UNVERIFIED` werden Metriken nur zur Diagnose berechnet (Warnung), **alle** Freigabestufen bleiben `false`. Bei `REJECTED` keine Metriken.

## 3. Metrikdefinitionen (Kurzfassung; vollständig in `metric_definitions.json`)

- **PSNR/SSIM:** Luma = 0,2627R+0,678G+0,0593B der RGB-Codes in der Referenz-Transferkurve, data_range=1,0; SSIM globales Mittel mit uniformem 8×8-Fenster (K1=0,01, K2=0,03), gültiger Rand beschnitten.
- **HF-Fehler:** Hochpass = x − 3×3-Box-Blur; RMS(Eval-HP − Ref-HP), relativ zur RMS(Ref-HP).
- **Gradient/Edge:** zentrale Differenzen; Edge-Sharpness = mittlerer Gradient auf den Top-10 % Referenz-Gradientenpixeln, Eval/Ref.
- **Halo:** Überschwinger/Unterschwinger von Eval außerhalb des lokalen 5×5-Referenz-Min/Max.
- **Farbe:** RGB-Bias/RMSE, Luma-/Cb-/Cr-Bias/RMSE (jeweils ×1023 Codes), Chroma-Magnitude-Ratio; **ΔE_ITP nicht implementiert** (`null`, „NOT_IMPLEMENTED“) — kein Ersatzwert.
- **Temporal:** Flicker-Fehler = mean |ΔEval − ΔRef| ×1023; relative Flicker-Rate = Flicker / mean|ΔRef|; Static-Ghosting = mean |ΔEval| in Referenz-statischen Pixeln (|ΔRef| < 0,002); Temporal-Delta-Korrelation.
- **LPIPS:** nur `MEASURED` mit realem Backend; sonst `{"lpips": null, "status": "NOT_MEASURED"}`. Ein Laplacian-/Gradienten-Proxy wird nie als LPIPS bezeichnet.

## 4. Synthetische Tool-Validierung (`synthetic_validation.json`)

Nur Mechanik-Nachweis, **kein** realer Qualitätsgewinn: synthetisches SDR-BT.709-Paar (256×144, 30 fps, 6 s), Capture startet 0,4 s später und ist degradiert (3×3-Blur, Rauschen σ=0,006, R×1,05+0,02, G×0,99, B×0,98). Temporäre Dateien nach Lauf gelöscht.

- **Unit-Checks:** Farb-Roundtrip max. Abs.-Fehler PQ 7,31×10⁻⁷, BT.709 0,0, sRGB 1,11×10⁻¹⁶ (Toleranz 1×10⁻⁵); SSIM identisch 1,0 / verrauscht 0,99765; PSNR identisch ∞ / verrauscht 34,08 dB; LPIPS `null/NOT_MEASURED` → **bestanden**.
- **Evaluations-Checks (alle bestanden):**
  - Status `HDR_UNVERIFIED` (SDR), `stage_proxy_sr_evaluation=false`, `stage_production_training_approved=false`;
  - erkannter Offset **0,400 s** (Drift 0 ppm), Mean-Korrelation 0,99884, Overlap 0,9333;
  - Detail: PSNR 34,87 dB, SSIM 0,97495, HF-Fehler rel. Ref 0,883, Gradienten-Ratio 1,035, Edge-Sharpness 0,836, Halo-P95 0,0109;
  - Farbe: RGB-Bias R +22,16 / G +1,05 / B −9,39 Codes, Luma +5,98, Cb −8,17, Cr +10,97 Codes (erwartete Rot-/Helligkeitsabweichung detektiert);
  - Temporal: 6 Frames, Flicker 4,50 Codes (rel. 0,191), Static-Ghosting 0,190 Codes, Temporal-Delta-Korrelation 0,9820;
  - LPIPS nicht gefälscht (`null/NOT_MEASURED`).
- `all_pass = true`.

## 5. Grenzen / offene Punkte (v1)

- **LPIPS** ist offline nicht gemessen (kein Backend/Gewichte) → Feld bleibt `null/NOT_MEASURED`; für spätere echte LPIPS-Auswertung muss ein Backend bereitgestellt werden.
- **ΔE_ITP** nicht implementiert; Farbaussagen sind Bias-Proxies, keine farbmetrische Referenz.
- **Temporal** ohne Bewegungsvektoren/Optical Flow; framegleiche Differenzen.
- **Farbnormalisierung** nutzt ffmpeg-RGB-Extraktion + metadatengetriebene Transfer-/Primaries-Konvertierung; am ersten echten Paar zu verifizieren (bes. PQ limited→RGB-Code-Mapping und gemischtes HDR/SDR mit SDR-Weiß-Annahme 203 nits).
- **Geometrie-Crop** basiert auf der aktiven BBox aus 32×18-Thumbnails; bei sehr dunklen/ähnlichen Szenen Grenzen möglich.
- **Synthetische Validierung** belegt ausschließlich korrekte Werkzeugfunktion, keinen realen Qualitätsgewinn.
- Aktueller Datenstand: **0 akzeptierte Paare**; `evaluate_pair.py` wurde noch nicht auf ein echtes Paar angewandt. Nächster Schritt bleibt das korrekte Original-Dateipaar (PS5-4K-USB-Export + PC-Remote-Play-OBS-MKV) gemaß `docs/IQ_AUDIT_005_CAPTURE_PROTOCOL.md`; danach `validate_capture.py` + `evaluate_pair.py`.
- **6573 unverändert aktiv; kein Build/Install; kein Training.**
