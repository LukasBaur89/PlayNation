# IQ-AUDIT-005: Capture Protocol & Offline QA Tooling (PS5 reference + Windows PC Remote Play)

Stand: 24.12.2026. **Keine Aenderung an der App, keine neue Exportfunktion, kein Build**; 6573 bleibt unveraendert aktiv. Dieses Audit liefert das Erfassungsprotokoll fuer echte PS5-Spieldaten und das automatisierte Offline-Werkzeug zur sofortigen Pruefung/Synchronisation/Freigabe neuer Paare. Ergebnisse: `out/quality_audit/iq005/{capture_manifest,media_probe,sync_report,pair_quality,go_no_go}.json`; Tools: `tools/quality_capture/{probe_media,align_pairs,validate_capture}.py`.

**Aktueller Status:** `AWAITING_CAPTURE` — es liegen noch keine echten PS5-/Remote-Play-Aufnahmen vor. Das Tooling ist implementiert und mit einem synthetischen 3-Szenen-Fixture vollstaendig selbstgetestet (siehe §5).

## 1. Rollen und Status

- **PS5-Aufnahme = hochaufloesende Referenz** (manuelle Gameplay-Aufnahme, moeglichst 3840x2160, Originaldatei via USB).
- **Windows-PC Remote-Play-Mitschnitt = Remote-Play-Eingang** (offizielle PS Remote Play App + OBS). Das ist zunaechst ein **Referenz-Surrogat** (`REAL_GAME_PROXY`): echte PS5-Spielinhalte und echte Remote-Play-Kompression, aber **nicht garantiert identisch** zum iPad-Stream (Bitrate, Decoder-Ausgabe, Chroma-Verarbeitung, Frame-Duplikate, keine originalen P010-Decoderframes vor MetalFX der iPad-App).
- Fuer spaeteres produktionsnahes KI-Training braucht es zusaetzlich einen echten Frame-Export aus der iPad-App vor MetalFX — das waere eine separate Diagnosefunktion und ist **nicht freigegeben**.
- Datensatz-Status je Paar (QA): **VALID_PAIR** (HDR verifiziert + Sync/Geometrie ok + iPad-Originalframes), **PROXY_ONLY** (HDR verifiziert + Sync/Geometrie ok, aber PC-Proxy = REAL_GAME_PROXY), **HDR_UNVERIFIED** (Metadaten bestaetigen PQ+BT.2020+10 Bit nicht auf beiden Dateien → nicht fuer HDR-Datensatz akzeptiert), **REJECTED** (Datei fehlt/unlesbar, Geometrie-/Inhalts-Mismatch oder Sync-Gate verfehlt).

| Status | Erlaubte Verwendung |
|---|---|
| PROXY_ONLY | **Proxy-SR-Evaluation** (Forschung/Proxy-Training). `accepted_sr=true` ist **ausdruecklich keine Freigabe fuer produktives M1-Training** (`production_training_approved=false`). |
| VALID_PAIR | Validierte Originaldaten (Training erst nach separatem Go; `production_training_approved` nur hier moeglich). |
| HDR_UNVERIFIED | Kein HDR-Trainingsnachweis; SDR-Proxy nur wenn explizit gekennzeichnet, kein HDR-Datensatz. |
| REJECTED | Keine Verwendung. |

**Wichtig (QA-Ergaenzung, ChatGPT):** `PROXY_ONLY` darf nicht automatisch als Freigabe fuer ein produktives M1-Training interpretiert werden; `accepted_sr=true` bedeutet dort ausschliesslich Proxy-SR-Evaluation. Die Tools tragen dies explizit als `allowed_use`, `proxy_sr_evaluation_allowed` und `production_training_approved` in `pair_quality.json`/`go_no_go.json` ein.

## 2. Aufnahme-Anleitung fuer den Nutzer

### A. PS5: hochaufloesende Referenz
1. PS5 moeglichst mit kompatiblem 4K-Display verbinden.
2. Create-Taste druecken → Capture-Optionen → manuelle Aufloesung **3840x2160** (falls verfuegbar) → „Neue Aufzeichnung starten".
3. Nach der Szene: **Mediengalerie → Mehr → Auf USB-Laufwerk kopieren** (Originaldatei; kein Schnitt, keine Neukodierung, kein Share-Factory).
4. Wichtig: **Nicht automatisch annehmen, dass die exportierte PS5-Videodatei HDR-PQ ist.** Sonys Doku beschreibt die HDR-Option explizit beim Screenshot-Format; Video hat eigene Format-/Aufloesungseinstellungen. Deshalb prueft das Tool Transferfunktion, Farbraum und Bit-Tiefe aus der Originaldatei (`HDR_UNVERIFIED`, falls nicht PQ/BT.2020/10 Bit).

### B. Windows-PC: Remote-Play-Eingang
1. Offizielle **PS Remote Play App** fuer Windows installieren, mit demselben PlayStation-Konto anmelden; DualSense per USB verbinden.
2. Settings → Video Quality for Remote Play: hoechste verfuegbare Aufloesung/Bildrate, **1080p / 60 fps** (soweit angeboten).
3. HDR ist nur moeglich, wenn die komplette Windows-Ausgabekette HDR unterstuetzt (HDR-faehiges Display, Microsoft HEVC Video Extensions, Windows HDR aktiviert, Option „Enable HDR" in Remote Play). Falls die HDR-Kette nicht funktioniert: **trotzdem in SDR aufnehmen und kennzeichnen** — kein kuenstliches HDR nachtraeglich erzeugen.

### C. OBS: Remote-Play-Bild aufnehmen
| Einstellung | Wert |
|---|---|
| Quelle | PS Remote Play-Fenster |
| Aufloesung | 1920x1080 |
| Framerate | 60 fps |
| Skalierung | Keine |
| Container | MKV |
| Encoder | HEVC Main10 |
| Farbsystem | P010 |
| Farbraum bei HDR | Rec.2100 PQ |

**Wichtig (Quelle vs. Ausgabeformat):** P010 und Rec.2100 PQ als OBS-Ausgabeformat beweisen **nicht**, dass die urspruengliche Remote-Play-Fensterquelle tatsaechlich HDR und 10 Bit enthaelt; OBS braucht dafuer eine echte 10-Bit-Eingangskette. HDR nur deklarieren, wenn die Quelle tatsaechlich HDR liefert; **keine kuenstlichen PQ-Metadaten setzen**; SDR ist als Proxy-Datensatz voellig akzeptabel (wird als `HDR_UNVERIFIED` markiert). Keine Skalierung, Filter oder Nachbearbeitung. Ob tatsaechlich 1080p60 geliefert wird, stellt `ffprobe`/das Tool fest.

Die HDR-Aufnahme erfordert die komplette HDR-Kette (siehe B). OBS unterstuetzt P010/Rec.2100-PQ und 10-Bit-HEVC; die vorhandene GTX 1060 gehoert zur unterstuetzten NVIDIA-10-Serie. Bei SDR-Fallback entsprechend kennzeichnen (Tool erkennt es automatisch und setzt `HDR_UNVERIFIED`).

### D. Szenen und Synchronisierung (3 Paare, je 20–30 s)
- **vegetation:** Gras, Blaetter, Palmen, feine Strukturen.
- **architecture:** Pflaster, Strassen, Gebaeudefassaden, kleine Details und Text.
- **motion_water:** Wasser, Kameraschwenks, bewegte Objekte.

**Bewegungsmuster je Szene** (fuer inhaltliche Synchronisation, nicht ueber Startzeit/Systemuhr):
1. 2 s Kamera stillhalten,
2. 3 s gleichmaessiger Kameraschwenk,
3. 2 s stillhalten,
4. in Gegenrichtung schwenken.

Beide Aufnahmen muessen **dieselbe laufende Spielsituation** zeigen. Dateien bitgetreu unveraendert lassen (kein Schnitt, keine Neukodierung, keine nachtraegliche Skalierung, keine Share-Factory-Bearbeitung).

### E. Ablage
```
IQ005/
  vegetation/
    ps5_reference_4k.<ext>
    remoteplay_pc.mkv
  architecture/
    ps5_reference_4k.<ext>
    remoteplay_pc.mkv
  motion_water/
    ps5_reference_4k.<ext>
    remoteplay_pc.mkv
```
(Dateiendungen duerfen abweichen; das Tool erkennt `ps5`/`reference`/`ref` bzw. `remoteplay`/`remote`/`capture`/`obs` im Namen.)

## 3. Offline-Tooling (`tools/quality_capture/`)

Voraussetzungen: Python 3 + `numpy`; `ffmpeg`/`ffprobe` im PATH (oder `/usr/bin`). Kein Netzwerk, keine App-Aenderung.

### `probe_media.py`
```
python tools/quality_capture/probe_media.py FILE [FILE ...] [--json-out media.json] [--no-dups]
```
- ffprobe: Aufloesung, FPS, Codec/Profil/Level, Pixelformat/Bit-Tiefe, Chroma-Subsampling, Color Primaries/Transfer/Matrix/Range, Side-Data-Typen; Bitrate (Format/Stream/Paketdurchschnitt), Zeitstempel-Intervalle (Mean/Median/P5/P95/Max), Luecken >2x P95, Keyframes/GOP (Frames/Sekunden), PTS-Spanne.
- **Frame-Duplikate:** Low-Res-Luma-Decode (64x36, `vsync 0`) ueber alle Frames; aufeinanderfolgende Frames mit MAE < 0,10 Codes = Duplikat → `duplicate_frames`, `duplicate_fraction`, `unique_fps`. (60-fps-Capture eines 30-fps-Spiels hat legitim ~50 % Duplikate, unique ~30/s.)
- **HDR-Check:** `hdr_verified = (color_transfer=pq/smpte2084) AND (color_primaries=bt2020) AND (bit_depth>=10)` auf Basis der tatsaechlichen Metadaten.

### `align_pairs.py`
```
python tools/quality_capture/align_pairs.py --ref ps5_reference_4k.* --cap remoteplay_pc.* [--json-out sync.json] [--analysis-fps 30]
```
- Frames beider Dateien → 32x18-Luma-Thumbnails bei gemeinsamer Analyse-FPS (Default 30).
- Feature-Vektoren (mean-entfernte Luma + horizontale/vertikale Gradienten, L2-normiert) → vollstaendige Aehnlichkeitsmatrix `S = F_ref @ F_cap^T`; globales Lag = beste Diagonale (robuste Start-Offset-Suche auch bei versetztem Start).
- Drift: lokale Lag-Suche in 2-s-Fenstern (±0,5 s) + robuster linearer Fit → **Start-/End-Offset in s, Drift in ppm**, Fehlfit-Info.
- Pro Referenzframe: gematchte Korrelation → Mean/Median/P5/P95, Anteil ≥0,85, Anteil <0,60, nicht zugeordnete Frames, **Low-Correlation-Laeufe ≥0,3 s** (Occlusion/Verdeckung/Mismatch), **Kandidaten-Cuts** (grosse Frame-Differenz) in Ref und Capture, Duplikatanteil bei Analyse-FPS.
- **Geometrie:** aktive Inhalts-Bounding-Box aus mittlerem Thumbnail (Letterbox/Chrome-Erkennung), Aspekt-Differenz in %, `geometry_ok`.
- Gates (`sync_ok`): Mean-Korrelation ≥ 0,85; Overlap-Anteil ≥ 0,80; |Drift| ≤ 2000 ppm; Anteil Korrelation ≥ 0,85 mindestens 0,80; Anteil < 0,60 höchstens 0,05; kein Low-Corr-Lauf > 1,0 s; Geometrie ok (Aspekt-Differenz ≤ 2 %, aktive Fläche ≥ 80 %). `mismatch_detected` bei Mean-Korrelation < 0,60 (falsche Spielsituation).

### `validate_capture.py`
```
python tools/quality_capture/validate_capture.py --capture-root IQ005 --out-dir out/quality_audit/iq005 [--origin proxy|ipad_original]
```
- Durchsucht `IQ005/<scene>/` nach Paaren, erzeugt SHA256/für Manifest, fuehrt Probe + Alignment aus, vergibt Status (`VALID_PAIR`/`PROXY_ONLY`/`HDR_UNVERIFIED`/`REJECTED`) und schreibt `capture_manifest.json`, `media_probe.json`, `sync_report.json`, `pair_quality.json`, `go_no_go.json`.
- `origin=proxy` (Standard fuer PC-Mitschnitt) → bei HDR-verifiziertem, synchronem Paar **PROXY_ONLY** (`REAL_GAME_PROXY`, `accepted_sr=true` nur fuer Forschung/Proxy-Training); `origin=ipad_original` waere spaeter `VALID_PAIR`.
- Freigabe-Regeln: HDR-Datensatz nur bei `hdr_verified` auf beiden Dateien (PQ + BT.2020 + ≥10 Bit); SR-Freigabe nur bei zusaetzlich `sync_ok` + `geometry_ok`; `HDR_UNVERIFIED`/`REJECTED` muessen wiederholt werden.

## 4. Aktuelle Ergebnisdateien (`out/quality_audit/iq005/`)

- `capture_manifest.json`: Status `AWAITING_CAPTURE`, erwartete Szenen/Dauern, Protokoll-Kurzfassung, `captures: {}` (noch keine echten Dateien), Selftest-Verweis.
- `media_probe.json`, `sync_report.json`, `pair_quality.json`: `captures: {}` (leer, da noch keine echten Aufnahmen) + vollstaendige `selftest`-Ergebnisse.
- `go_no_go.json`: `tooling_verdict: GO`, `capture_status: AWAITING_REAL_PS5_CAPTURES`, App-Aenderungen: keine; naechster Aufruf nach Ablage der Aufnahmen.

## 5. Selbsttest (synthetisches 3-Szenen-Fixture aus LIVE-HDR-Material)

Fixture unter `F:\a64data\iq005_selftest\` (nicht im Repo): 3 Szenenordner mit je einem Referenz- und Capture-Clip, erzeugt aus vorhandenem LIVE-HDR-4K-Material (Referenz 1920x1080/30 fps H.264 10-bit PQ/BT.2020; Capture 1280x720/60 fps HEVC Main10 HDR, +0,7 s Offset, 60→30-fps-Duplikate; Szenen: valide HDR-Proxy, SDR/8-Bit-Capture, falscher Inhalt). Ergebnis (siehe `selftest` in den JSONs):

| Fixture-Szene | Probe | Sync | Status | accepted_sr |
|---|---|---|---|---:|
| vegetation (HDR ref + HDR cap, +0,7 s Offset) | ref H.264 High 10 1920x1080 30fps PQ/BT.2020/10-bit; cap HEVC Main 10 1280x720 60fps 10-bit, Duplikatanteil 0,504, unique 29,998 fps | Offset Start/Ende **0,700 s**, Drift 0 ppm, Mean-Korrelation **0,991**, Überlappung 0,850, Geometrie ok | **PROXY_ONLY** | true |
| architecture (HDR ref + SDR-8-bit cap) | cap H.264 High yuv420p 8-bit → `hdr_verified=false` | Offset 0,000 s, Mean-Korrelation 0,989, Geometrie ok | **HDR_UNVERIFIED** | false |
| motion_water (Referenz Flowers vs Capture Furniture) | beide HDR | Mean-Korrelation 0,178, Überlappung 0,063 → Mismatch erkannt | **REJECTED** | false |

Damit sind alle vier Erkennungspfade (Offset/Drift/Qualität, HDR-Metadatenpruefung, Mismatch, Geometrie) praktisch validiert; die Zeitversatz-Schaetzung traf den synthetischen Offset von 0,700 s exakt.

## 6. Grenzen und offene Punkte

- **PC-Proxy:** Alle PC-Mitschnitte erhalten `REAL_GAME_PROXY`/`PROXY_ONLY`; sie ersetzen nicht die originalen iPad-Decoderframes vor MetalFX. Fuer produktionsnahes Training ist spaeter ein freizugebender Frame-Export der iPad-App noetig.
- **HDR:** PS5-Videoexport kann SDR sein; PC-OBS-HDR erfordert vollstaendige HDR-Kette. Das Tool akzeptiert nur tatsaechlich PQ/BT.2020/10-bit; SDR-Fallback wird als `HDR_UNVERIFIED` markiert (nicht verworfen, aber nicht HDR-tauglich).
- **Synchronisation** basiert auf Bildmerkmalen (Luma+Gradienten, 30 Hz, 2-s-Fenster, linearer Drift); starke Szenen mit Verdeckungen/Cuts werden als Low-Corr-Laeufe/Cut-Kandidaten ausgewiesen. Bei sehr aehnlichen Szenen oder starkem Rolling Shutter sind Grenzen der Korrelation moeglich — das Tool meldet dann `REJECTED`/niedrige Korrelation statt falscher Freigabe.
- **Keine App-Aenderung, kein Build, kein Install; 6573 unveraendert aktiv.**
