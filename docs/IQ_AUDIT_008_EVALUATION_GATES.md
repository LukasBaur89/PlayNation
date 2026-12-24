# IQ-AUDIT-008: Evaluationslogik-Korrektur & Regressionstests (SDR/HDR getrennt)

Stand: 24.12.2026. Offline; **keine App-/Build-/Installations-/Training-Änderung; 6573 unverändert aktiv**. Dieses Audit korrigiert die IQ-007-Freigabelogik (SDR- und HDR-Pfade getrennt), testet sechs Pflichtfälle per Regression und liefert das einseitige Capture-Protokoll (`docs/IQ_AUDIT_008_CAPTURE_RUN_SHEET.md`). Artefakte: `out/quality_audit/iq008/{regression_results.json, go_no_go.json}`; Test: `tools/quality_capture/iq008_regression_tests.py`; aktualisierte Tools/Schema: `tools/quality_capture/evaluate_pair.py`, `out/quality_audit/iq007/{pair_evaluation_schema.json, metric_definitions.json, synthetic_validation.json, go_no_go.json}`.

## 1. Korrigierte Freigabelogik

Die bisherigen drei `stage_*`-Felder werden durch **fünf getrennte Flags** ersetzt (`evaluate_pair.py` → `release_flags`; Begründung und Kriterien in `release_flags_requirements` / `release_gate_details`):

| Flag | Freigabebedingung | Bedeutung |
|---|---|---|
| `sdr_proxy_sr_evaluation_allowed` | `probe_ok` + `sync_ok` + `geometry_ok` + **beide Quellen SDR** mit bekannten Farbmetadaten (Transfer/Primaries) + `origin=pc_proxy` | SDR-Proxy-SR-Evaluation/Forschung; **keine** HDR-Aussagen; keine Produktionsfreigabe |
| `hdr_proxy_sr_evaluation_allowed` | `probe_ok` + `sync_ok` + `geometry_ok` + **beide Quellen echtes HDR** (PQ + BT.2020 + ≥10 Bit) + `origin=pc_proxy` | HDR-Proxy-SR-Evaluation/Forschung; keine Produktionsfreigabe |
| `hdr_quality_evaluation_allowed` | `hdr_proxy_sr_evaluation_allowed` + gleiche HDR-Primaries + bekannte Colour-Ranges beider Dateien | HDR-Qualitätsbewertung mit verlässlicher HDR-Referenz und korrekter Luminanznormalisierung |
| `ipad_pipeline_evaluation_allowed` | `probe_ok` + `sync_ok` + `geometry_ok` + `origin` in (`ipad_pre_metalfx`, `ipad_original`) + nicht-gemischte bekannte Farbdomäne (`SDR_BOTH` oder `HDR_BOTH`) | Bewertung der echten iPad-Pipeline (nur mit freigegebenen Originalframes vor MetalFX) |
| `production_training_approved` | `status=VALID_PAIR` (iPad-Originalframes + HDR verifiziert) + `sync_ok` + `geometry_ok` + explizites `--production-approval` | Produktionstraining; **nie automatisch**, nie aus Proxy-Ergebnissen ableitbar |

**Farbdomänen (`color_domain`):** `HDR_BOTH` (PQ+BT.2020+≥10 Bit auf beiden Dateien), `SDR_BOTH` (beide SDR mit bekannten Metadaten), `MIXED_SDR_HDR` (eine Seite PQ, andere SDR → **alle Flags false**, nur Diagnose-Metriken), `UNKNOWN` (Metadaten unvollständig/unbekannt → alle Flags false, Metriken `NOT_EVALUATED`).

**Status:** `VALID_PAIR` nur bei iPad-Originalframes + HDR verifiziert + Sync/Geometrie; `PROXY_ONLY` bei PC-Proxy + HDR verifiziert; `HDR_UNVERIFIED` bei SDR/ Mixed/ohne HDR-Nachweis (kann bei gültigem SDR-Paar `sdr_proxy_sr_evaluation_allowed=true` haben); `REJECTED` bei Probe-/Sync-/Geometrie-/Mismatch-Fehler (keine Metriken, alle Flags false).

**Klarstellung zur Statusbezeichnung (ChatGPT-Notiz):** `HDR_UNVERIFIED` wird auch für bekannte, gültige SDR-Paare verwendet und bedeutet **nicht** automatisch „ungültiges SDR“. `SDR_BOTH` mit bekannten Farbmetadaten kann eine gültige SDR-Proxy-Evaluation erlauben (`sdr_proxy_sr_evaluation_allowed=true`). Für HDR-Aussagen sind ausschließlich die HDR-spezifischen Flags (`hdr_proxy_sr_evaluation_allowed`, `hdr_quality_evaluation_allowed`) maßgeblich; `HDR_UNVERIFIED` allein sagt nichts über die Gültigkeit einer SDR-Proxy-Evaluation aus.

**Unverändert:** LPIPS bleibt `null/NOT_MEASURED` ohne echtes Backend (kein Proxy als LPIPS); ΔE_ITP bleibt `null/NOT_IMPLEMENTED`; Farbnormalisierung weiterhin metadatengetrieben (PQ exakt, BT.709/sRGB, BT.709↔BT.2020 in linear, SDR/HDR-Mischung nur mit expliziter SDR-Weiß-Annahme und Warnung).

## 2. Regressionstests (`regression_results.json`)

Synthetische Clips (256×144, 30 fps, 5 s; **nur Werkzeug-/Gate-Mechanik, kein realer Qualitätsgewinn**), erzeugt und ausgewertet mit `iq008_regression_tests.py`; temporäre Dateien danach gelöscht. Jeder Fall wurde über `evaluate_pair.py` (Grid 256×144, 3 Frames, 4 Temporal-Frames, `--origin`/`--production-approval` wie angegeben) ausgeführt.

| Fall | Inputs (synthetisch) | Status | color_domain | Offset / Mean-Korr | sdr_proxy | hdr_proxy | hdr_quality | ipad_pipeline | production |
|---|---|---|---|---:|---|---|---|---|---|
| 1 Identisches SDR-Paar | ref_sdr vs. ref_sdr | HDR_UNVERIFIED | SDR_BOTH | 0,000 s / 1,000 | **true** | false | false | false | false |
| 2 Degradiertes SDR-Paar | ref_sdr vs. cap_sdr (Blur/Rauschen/R-Bias, +0,333 s) | HDR_UNVERIFIED | SDR_BOTH | 0,333 s / 0,997 | **true** | false | false | false | false |
| 3 Echtes HDR-Paar | ref_hdr vs. cap_hdr (10-Bit PQ/BT.2020, +0,200 s); `--production-approval` gesetzt, origin=pc_proxy | PROXY_ONLY | HDR_BOTH | 0,200 s / 0,996 | false | **true** | **true** | false | **false** |
| 4 Gemischtes SDR/HDR-Paar | ref_hdr vs. cap_sdr (+0,333 s); origin=ipad_original, `--production-approval` gesetzt | HDR_UNVERIFIED | MIXED_SDR_HDR | 0,333 s / 0,996 (sync ok) | false | false | false | false | **false** |
| 5 Unbekannte Farbmetadaten | ref_sdr vs. cap_unknown (ohne Color-Tags, +0,267 s) | HDR_UNVERIFIED | UNKNOWN | 0,267 s / 0,997 | false | false | false | false | **false** |
| 6 Fehlerhaft synchronisiertes Paar | ref_sdr vs. unabhängiger Inhalt | REJECTED | SDR_BOTH | −2,233 s / 0,012 (Mismatch) | false | false | false | false | **false** |

- **Alle sechs Fälle bestanden (`all_pass=true`)**; `no_case_approved_production=true`.
- **Zusatz-Guards (Mechanik):** `VALID_PAIR` (origin=ipad_original, echtes HDR-Paar) ohne `--production-approval` → `production_training_approved=false`; mit explizitem Flag → `true` (synthetischer Mechanik-Test, **kein** Freigabe für reales Training). Ein PC-Proxy-Paar bleibt selbst mit `--production-approval` bei `false` (Fall 3); ein gemischtes Paar bleibt selbst mit `ipad_original` + Flag bei `false` (Fall 4).
- **IQ-007-Synthetikvalidierung** wurde auf die neue Logik aktualisiert und erneut bestanden (`synthetic_validation.json`: SDR-Paar → `sdr_proxy_sr_evaluation_allowed=true`, HDR/Qualität/iPad/Produktion false; alle Unit-/Evaluationschecks true).

## 3. Einordnung und nächster Schritt

- Die Korrektur erlaubt nun ein vollständig korrektes SDR-Paar für die SDR-Proxy-SR-Evaluation, ohne es fälschlich als HDR-Paar zu behandeln; HDR-Qualitätsbewertung bleibt strikt an echtes PQ/BT.2020/≥10 Bit gebunden.
- **Kein Fall gibt versehentlich Produktionstraining frei**; Produktion bleibt an `VALID_PAIR` + explizite Freigabe gebunden.
- **Synthetische Regressionen validieren nur die Werkzeug-/Gate-Mechanik**, keine realen Spielszenen. Es liegen weiterhin **0 echte Paare** vor.
- Das einseitige Capture-Protokoll mit den RecordIt-Szenenfenstern als Hinweise steht in `docs/IQ_AUDIT_008_CAPTURE_RUN_SHEET.md`.
- **Nach IQ-AUDIT-008 keine weiteren Offline-Experimente** (keine synthetischen Upscaler/Modelle/Filterkombinationen); der nächste Schritt sind die echten PS5-/Remote-Play-Originaldateien. **6573 unverändert aktiv; kein Build/Install/Training.**
