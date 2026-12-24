# IQ-AUDIT-008 Capture Run Sheet (1 Seite) — echtes PS5-/PC-Remote-Play-Paar

Ziel: pro Szene **zwei Originaldateien** derselben laufenden Spielsituation — **PS5-4K-Referenz** + **PC-Remote-Play-Mitschnitt**. **Kein RecordIt, kein iPad-Bildschirmvideo, keine Screenshots, keine Skalierung/Nachbearbeitung** als Ersatz. 6573 bleibt unverändert aktiv; kein Build/Install.

## Szenen (je 20–30 s; bisherige RecordIt-Fenster nur als Szenen-Hinweis, **nicht** als Sync-Zeitpunkt)

| Szene | Ordner | Inhalt | Bisheriges RecordIt-Fenster (nur Hinweis) |
|---|---|---|---|
| 1 Nacht / Vegetation | `IQ005/vegetation/` | Nachtspaziergang, Gras, Blätter, Palmen, Schilder | ca. 4–14 s |
| 2 Tag / Wasser | `IQ005/motion_water/` | Garten, Palmen, Promenade, Skyline, Wasser, Schwenks | ca. 22–32 s |
| 3 Stadt / Architektur | `IQ005/architecture/` | Straße, Autos, Hochhäuser, Fassaden, Text (TIDEMARK) | ca. 10–20 s |

**Bewegungsmuster je Aufnahme (für inhaltliche Synchronisierung):** 2 s Kamera still → 3 s gleichmäßiger Schwenk → 2 s still → 3 s Schwenk in Gegenrichtung → Rest frei bewegen. Beide Aufnahmen zeigen **dieselbe laufende Szene**.

## Aufnahme A — PS5-4K-Referenz
1. PS5 an kompatiblem 4K-Display; Create-Taste → Aufnahmeoptionen → manuelle Auflösung **3840×2160** (falls verfügbar).
2. „Neue Aufzeichnung starten" — Szene 20–30 s spielen.
3. Danach **Mediengalerie → Mehr → Auf USB-Laufwerk kopieren** (Originaldatei unverändert).
4. Nicht schneiden, nicht neu kodieren, nicht skalieren, keine Share-Factory-Bearbeitung. HDR nicht voraussetzen — das Tool prüft die echten Metadaten.

## Aufnahme B — Windows-PC Remote Play + OBS
1. Offizielle **PS Remote Play App** (Windows), gleiches PSN-Konto, DualSense per USB; unter Einstellungen → Videoqualität höchste tatsächlich angebotene Auflösung/Bildrate (angestrebt 1080p/60 fps).
2. HDR nur, wenn die komplette Windows-HDR-Kette wirklich läuft (HDR-Display, HEVC Video Extensions, Windows HDR an, „Enable HDR" in Remote Play). **Sonst SDR aufnehmen und kennzeichnen** — keine künstlichen PQ-Tags, kein Upscaling.
3. **OBS:** Quelle PS Remote Play-Fenster; Auflösung 1920×1080; 60 fps; **keine Skalierung/Filter**; Container **MKV**; Encoder HEVC Main10; P010; Farbraum bei echtem HDR Rec.2100 PQ (sonst SDR). Aufnahme gleichzeitig mit Szene starten/stoppen.

## Ablage (Dateien unverändert)
```
IQ005/
  vegetation/     ps5_reference_4k.<ext>   remoteplay_pc.mkv
  motion_water/   ps5_reference_4k.<ext>   remoteplay_pc.mkv
  architecture/   ps5_reference_4k.<ext>   remoteplay_pc.mkv
```
Dateiendungen dürfen abweichen; Namen mit `ps5`/`reference` bzw. `remoteplay`/`capture` werden erkannt. Originale in `F:\a64data\iq005_input\` ablegen oder Pfad nennen.

## Danach automatisch (offline, keine App-Änderung)
```
python tools/quality_capture/validate_capture.py --capture-root IQ005 --out-dir out/quality_audit/iq005
python tools/quality_capture/evaluate_pair.py --origin pc_proxy --ref IQ005/<scene>/ps5_reference_4k.* --cap IQ005/<scene>/remoteplay_pc.mkv --out IQ005_eval_<scene>.json
```
`validate_capture`: Media-Probe, HDR-/10-Bit-Check, Auto-Sync (Offset/Drift/Geometrie), Duplikate, Status (`VALID_PAIR`/`PROXY_ONLY`/`HDR_UNVERIFIED`/`REJECTED`). `evaluate_pair`: getrennte Flags `sdr_proxy_sr_evaluation_allowed`, `hdr_proxy_sr_evaluation_allowed`, `hdr_quality_evaluation_allowed`, `ipad_pipeline_evaluation_allowed`, `production_training_approved` (Produktion nur `VALID_PAIR` + explizite Freigabe). Hinweis: `HDR_UNVERIFIED` bedeutet nicht automatisch „ungültiges SDR“ — ein gültiges SDR-Paar (`SDR_BOTH`, bekannte Farbmetadaten, Sync ok) kann `sdr_proxy_sr_evaluation_allowed=true` erhalten; für HDR-Aussagen zählen nur die HDR-Flags.

## Don'ts
- Kein RecordIt/Screen-Recorder der iPad-Anzeige als „Clip"; kein iPad-Bildschirmvideo/Screenshot als Paar; kein OBS-Aufnehmen des iPad-Screens; kein Schneiden/Neukodieren/Skalieren; keine PQ-Tags auf SDR-Quellen; kein Training/kein Build aus diesen Daten ohne separate Freigabe.
