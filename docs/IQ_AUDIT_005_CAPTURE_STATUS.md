# IQ-AUDIT-005 Capture Status: eingegangene Materialien (24.12.2026)

Status: **AWAITING_PROPER_PAIRS** — 6573 unverändert aktiv, kein Build, keine App-Änderung. Dieses Dokument ergänzt `IQ_AUDIT_005_CAPTURE_PROTOCOL.md` um die tatsächlich vom Nutzer gelieferten/aufgenommenen Materialien und deren QA-Einordnung. QA-Artefakte: `out/quality_audit/iq005/{capture_manifest,media_probe,sync_report,pair_quality,go_no_go}.json` (Abschnitt `single_side`).

## 1. Vom Nutzer gelieferte Dateien: 3 RecordIt-Screenrecordings (iPad-Anzeige)

Originale in `F:\a64data\iq005_input\screen_recordings\` (Kopien der Downloads, SHA256 in `pair_quality.json`):

| Datei | Zuordnung (visuell geprüft) | Dauer | Auflösung | FPS | Codec/Profil | Pixfmt / Range | Primaries / Transfer / Matrix | Bitrate | Duplikate / unique fps |
|---|---|---:|---:|---:|---|---|---|---:|---|
| `scene1_night_recordit.mp4` (RecordIt-1798133017) | **Szene 1 – Nacht**: GTA-6-Nachtspaziergang, Vegetation, Schilder, Mond, Figuren | 54,22 s | 1280×960 (Inhalt 1280×720, Letterbox oben/unten je 120 px) | 59,62 | HEVC Main | yuvj420p, 8 Bit, 4:2:0, full/PC range | bt709 / iec61966-2-1 (sRGB) / bt709 | ~3133 kbit/s | 0,329 / 40,0 |
| `scene2_day_waterfront_recordit.mp4` (RecordIt-1798133145) | **Szene 2 – Tag/Wasser**: Garten, Palmen, Promenade, Skyline, Wasser | 99,19 s | 1280×960 (Inhalt 1280×720) | 59,66 | HEVC Main | yuvj420p, 8 Bit, 4:2:0, full/PC range | bt709 / iec61966-2-1 / bt709 | ~3081 kbit/s | 0,317 / 40,8 |
| `scene3_city_street_recordit.mp4` (RecordIt-1798133281) | **Szene 3 – Architektur/Stadt**: Straße, Autos, Hochhäuser, Palmen, TIDEMARK-Gebäude | 56,69 s | 1280×960 (Inhalt 1280×720) | 59,59 | HEVC Main | yuvj420p, 8 Bit, 4:2:0, full/PC range | bt709 / iec61966-2-1 / bt709 | ~3124 kbit/s | 0,339 / 39,4 |

**QA-Einordnung (automatisch durch `validate_capture.py --single-side-dir`):**
- `single_side = true`, `pair_status = NONE`, **Status `HDR_UNVERIFIED`** (Metadaten bestätigen kein PQ/BT.2020/10-Bit; es ist ein SDR-BT.709-8-Bit-Bildschirmmitschnitt der iPad-Anzeige).
- `accepted_hdr = false`, `accepted_sr = false`, `proxy_sr_evaluation_allowed = false`, `production_training_approved = false`.
- `allowed_use = visual_motion_reference_only_not_training`.
- Es gibt **keinen PS5-4K-Referenzpartner** und **keinen PC-Remote-Play-Proxypartner**; damit sind diese Dateien **keine Paare** und für HDR-Training, SR-Training oder Proxy-SR-Evaluation nicht freigegeben.
- **Helligkeits-/Farbhinweis (Nutzer):** „aufm Video sieht das hell aus, ist aber nur wegen dem Video" — der Screenrecorder erfasst die iPad-Anzeige als SDR-BT.709-8-Bit (Display-/Capture-Tonemapping); Luma-Mittel 32,4/255 (Nacht), 109,9/255 (Tag/Wasser), 89,7/255 (Stadt) sind **keine** HDR-/Nits-/Farbmessung. Keine Exposure-/HDR-/Farbaussagen aus diesen Clips ableiten. (`F:\a64data\iq005_recordit\recordit_analysis.json`, Kontaktbögen `RecordIt-*_sheet.jpg`.)

## 2. Remote-Mitschnitte über die iPad-Stream-Verbindung (pymobiledevice3)

Während der Szenen wurden iPad-Screenshots (2732×2048, Videoarea 2732×1537, Letterbox y=255..1791) ferngesteuert aufgenommen (`F:\a64data\iq005_remote\`):
- **Szene 1 Nacht:** 14 Frames über 84,2 s (`night_scene/frames/frame_00..13.jpg`, `night_scene_remote_frames_14.mp4`, Previews); mittlere Differenz aufeinanderfolgender Frames 7,62/255, First-Last 13,21/255 → echte Bewegung (Gehen/Kamera). Roh-PNGs nach `D:\a64data\iq005_remote_raw\night_scene\` ausgelagert.
- **Szene 2 Tag/Wasser:** nur **1 Screenshot** (`scene2_day_water/screenshot_with_controlcenter_overlay.png`) — Szene war vor Start der Sequenz beendet; iPad-Control-Center ist rechts eingeblendet. Kein verwertbarer Sequenz-Mitschnitt.
- **Szene 3 Stadt:** 16 Screenshots über ~110 s; **nur Frames 0..6 zeigen die Stadtstraße** (inkl. Bewegung), ab Frame 7 wechselte die iPad-Anzeige in die RecordIt-App/Player-Ansicht (Aufnahme-App mit Video-Vorschau, rosa Hintergrund), letzte Frames zeigen Dateiliste. 1:1-Stadtstraßen-Frame als `first_check.png`, Sequenz `frames/frame_00..06.jpg` nutzbar; `scene3_city_street_remote_frames_16.mp4` enthält auch die App-Ansicht (nur als Ablauf dokumentiert).
- Screenshots sind Anzeige-/SDR-Display-Captures (kein Original-Decoderframe, kein HDR-PQ), daher ebenfalls nur visuelle Referenz/Motion-Dokumentation, kein Trainingsmaterial.

## 3. GTA 6 Fotomodus-Referenzframe (statisch vom Nutzer angelassen)

Der Nutzer ließ GTA 6 im **Fotomodus** auf einer Tagesstraßen-Szene (TIDEMARK-Gebäude, rote Auto, Palmen) stehen. Mit der bereits installierten 6573 und dem vorhandenen Diagnose-Mechanismus (`px.freeze=1` + `Documents/shotflag`, keine Codeänderung/Build) wurde **derselbe eingefrorene Frame** als
- `final16.raw`: RGBA16F 2732×1537, linear (1,0 = 1000 nits), vor dem Store (33,59 MB),
- `shotY.raw`/`shotC.raw`: P010 2732×1537 (10 Bit, Video-Range), 5504er Pitch,
- `shotmeta.json`/`final16.json`/Screenshot
nach `F:\a64data\iq005_photo_mode\` gedumpt; danach `px.freeze=0`, `params.txt` + Diagnosedateien entfernt, Baseline verifiziert (`chromaPhaseFix=true, freeze=false, a61Minimal=true, scalerMode=1, hdrLinear=true, easu=false`; perf `hdrLin=1, linActive=1, rcasMode=0, scalerMode=1, rP50=8,57 ms, uniq=29,98/s, edrCur=3,90, thermal=0`). Details `F:\a64data\iq005_photo_mode\capture.json`, `photo_mode_stats.json`.

**Messwerte des Fotomodus-Frames** (Rec.2020-Luma aus linearem final16 bzw. P010):
- Linear (final16): RGB-Mittel 0,0496 / 0,0509 / 0,0465 (×1000 nits); Luma **Mittel 50,3 nits**, P5 0,48 / P50 14,0 / P95 169,7 / P99 197,8 / P99,9 230,5 / **Max 536,5 nits**; **>203 nits: 0,556 %**, >400 nits: 0,0001 %, >600/1000 nits: 0 %; kein Clipping (linear >1,0: 0; NaN 0).
- P010: Y-Codes 64..663, Y-Mittel 50,05 nits, P99 197,1 nits, max 534,5 nits; Y≤64: 0,21 %, Y≥940: 0 %; Cb/Cr-Mittel 508,2, Bereich 428..563. `final16` vs P010 innerhalb der erwarteten PQ-Quantisierung konsistent; keine App-Anomalie.
- Einordnung: **einzelner Referenzframe** (kein Paar, keine 4K-Referenz, keine Bewegung); echte GTA-6-Spieldaten für visuelle/HDR-Analyse (z. B. Tageslicht-Highlights, Schwarzpegel, Chroma), aber **nicht** für Paar-Training/SR freigegeben. Fotomodus kann seitens des Spiels eigene Bildverarbeitung enthalten — nicht verifiziert.

## 4. QA-Gesamtstatus

- `capture_manifest.json`: `status=AWAITING_CAPTURE`, `capture_status_detail=AWAITING_PROPER_PAIRS`, `single_side_recordings` mit 3 RecordIt-Dateien; Selftest unverändert PASS.
- `go_no_go.json`: `tooling_verdict=GO`, `capture_status=AWAITING_REAL_PS5_CAPTURES`, `capture_status_detail=AWAITING_PROPER_PAIRS (single-side screen recordings only, no PS5-reference/PC-proxy pair)`; `single_side`-Status `HDR_UNVERIFIED` für alle drei.
- **Es liegt weiterhin kein gültiges PS5-4K-Referenz-/PC-Remote-Play-Paar vor.** Die 3 RecordIt-Clips sind wertvolle visuelle/Motion-Referenzen für die drei Szenen, aber keine HDR-/10-Bit-Originaldaten und keine Paare. Für KI-/SR-Training bleibt der Status gesperrt; Entscheidung über nächste Schritte über ChatGPT.
