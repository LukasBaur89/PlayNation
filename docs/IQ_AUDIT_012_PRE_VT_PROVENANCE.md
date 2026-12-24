# IQ-AUDIT-012: Pre-VideoToolbox Frame Provenance (Read-only Quellcode-Audit)

Stand: 24.12.2026. **Read-only Quellcode-Audit** des lokalen Repos (Commit `80f8918`); keine Geräteinteraktion, keine Änderung an 6573, kein Build, keine Installation, keine Pref-Änderung, kein Training, keine neuen Captures, kein Pairing-Key-Export. Ergebnis: `out/quality_audit/iq012/{ios_decoder_path,existing_capture_paths,pre_vt_access_unit_availability,chiaki_repository_inventory,chiaki_callback_feasibility,takion_capture_feasibility,cadence_attribution_plan,go_no_go}.json`.

## 1. Frage und Ergebnis

**Frage:** Sind die ~30 Unique-Bilder/s schon im komprimierten PS5-Stream vorhanden oder entstehen sie erst im iPad-Decoder? Dafür muss der komprimierte HEVC-Zugriffspunkt **vor** VideoToolbox verfügbar sein.

**Ergebnis:** Der Übergabepunkt existiert in-memory **vor** VideoToolbox, aber es gibt **keinen vorhandenen Dump/pref**, der die komprimierten Access Units ohne App-Änderung speichert. Der Desktop-Chiaki-Code im Repo hat denselben Callback vor FFmpeg, aber kein vorgebautes Desktop-Binary und keinen Dump. Ein passiver Netzwerk-Mitschnitt ist wegen Takion-/ChiakiGKCrypt-Verschlüsselung zunächst **NO-GO**. Damit ist ohne separate, eng begrenzte Diagnosefreigabe oder Desktop-Referenz-Wrapper keine Upstream-Attribution möglich.

## 2. iPad-Pfad bis VideoToolbox (`ios_decoder_path.json`, `existing_capture_paths.json`, `pre_vt_access_unit_availability.json`)

- **Netz/Takion → Reassembly:** `lib/src/videoreceiver.c:84` (`chiaki_video_receiver_av_packet`) nimmt Takion-Pakete mit `frame_index`; Frame-Processor setzt FEC/Referenz-Recovery um; `chiaki_video_receiver_flush_frame` (161–222) baut den vollständigen Annex-B-HEVC-Frame und ruft **`video_sample_cb(frame, frame_size, frames_lost, recovered, user)`** (220–222) auf.
- **Callback-Metadaten:** Pointer + Größe + `frames_lost` + `recovered` sind da; **`frame_index` wird nicht an den Callback übergeben** (existiert nur im Receiver, Zeile 87/140), **Original-PTS fehlt** ebenfalls.
- **iOS-Brücke:** `StreamSession.swift:660` setzt `PyluxVideoDecoderVideoSampleCallback`; `VideoDecoder.m:13783–13794` → **`feedSample`** (13680–13778), läuft auf dem Chiaki-Receive-Thread.
- **`feedSample`:** loggt Größe/lost/recovered nur für die ersten 3 und jeden 300. Callback (13683–13685); parst NALs, überspringt Header-only-Buffer, sendet `PXStreamDiagPacket` (nur Metadaten), konvertiert Annex-B zu AVCC und setzt **Host-Clock-PTS** (Zeile 13754), dann `VTDecompressionSessionDecodeFrame` (Zeile 13769). **Kein Schreiben der AU-Bytes.**
- **Vorhandene Diagnosepfade – alle ungeeignet für komprimierte AUs:** `liveSnapshot` (dekodiertes JPEG nach VT, opt-in `px.liveSnapshot`, Default aus), `PXCaptureSrcMeta6473` (dekodierte Metadaten nach VT), `streamDiag` (nur Byte-/Timing-Metadaten, Default aus, ausdrücklich kein Bitstream-/Bildexport), optionaler `frameCallback` (dekodiertes CVPixelBuffer), Freeze/Testmuster (Renderer-Diagnose). **Kein Raw-HEVC-AU-Dump im iOS-Code.**
- **Antwort auf „ohne App-Änderung aktivierbar?“:** **Nein** für komprimierte HEVC-AUs vor VT. `feedSample` ist der exakte Punkt für eine spätere minimale, opt-in Diagnosefunktion (Default aus; nur AU-Bytes + Größe/lost/recovered/key + Frame-Zähler/Host-Ankunftszeit; keine Shader-/Farb-/Render-/Bitstromänderung; separater Freigabe/Build nötig).

## 3. Desktop-Chiaki-Pfad (`chiaki_repository_inventory.json`, `chiaki_callback_feasibility.json`)

- Lokal vorhanden: `lib/src/videoreceiver.c`, `lib/src/ffmpegdecoder.c` (`chiaki_ffmpeg_decoder_video_sample_cb` Zeile 116–166: erhält den vollständigen AU-Puffer und ruft `avcodec_send_packet` Zeile 128), `lib/src/pidecoder.c` (Zeile 239), Desktop-Registrierung in `gui/src/streamsession.cpp` Zeilen 485/489, Callback-Signatur in `lib/include/chiaki/session.h` 262–263.
- **Kein vorgebautes Desktop-Binary** im geprüften Arbeitsbaum; kein Build durchgeführt (read-only). Der Callback wäre für eine unabhängige FFmpeg-Referenz geeignet, aber auch dort wird kein Roh-AU-Dump geschrieben; ein Wrapper/Diagnose-Build wäre nötig.
- **Vergleichsgrenzen:** Ein PC-Client öffnet eine eigene Remote-Play-Sitzung, nicht garantiert identischer Bitstream (Auflösung/Codec/HDR/FPS/Bitrate können abweichen); nur statistischer Kadenzvergleich, keine pixelidentischen Frames. Chiaki-ng-Linie ist AGPL-3.0 → Codeübernahme müsste lizenzrechtlich getrennt geprüft werden.

## 4. Takion-Mitschnitt (`takion_capture_feasibility.json`)

**NO-GO für ersten Anlauf:** Takion-/Remote-Play-Videopakete sind mit ChiakiGKCrypt/Session-Verschlüsselung geschützt; ein UDP-Mitschnitt liefert keine lesbaren HEVC-AUs. Pairing-Key-Export ist untersagt und ohne aktiven Session-Schlüsselzustand nicht ausreichend. Später höchstens als ergänzende Timing-/Paketgrößen-Evidenz.

## 5. Messplan / Entscheidungsmatrix (`cadence_attribution_plan.json`)

Drei Ebenen: **L1 komprimierte HEVC-AUs** (AUs/s, NAL-Typen, Frame-IDs/PTS/Ankunft, Größen, lost) → **L2 unabhängiger FFmpeg-Decode** (Frames/s + Pixelvergleich/Unique-Rate) → **L3 iPad-VideoToolbox** (bekannt: ~59,96 Decoder-Callbacks/s, ~30 pixelklassifizierte Unique/s, `uniqProc` ~29,98/s, Displaystream ~30 Unique-Updates/s).

| L1 komprimiert | L2 FFmpeg-Bild | L3 iPad VT | Schlussfolgerung |
|---|---|---|---|
| 30 unique/s | 30 unique/s | 30 unique/s | Duplikation bereits upstream (PS5/Encoder/Transport) |
| 60 unique/s | 60 unique/s | 30 unique/s | iPad-Decoder-/Output-Verhalten untersuchen |
| 60 AUs/s | 30 unique/s | 30 unique/s | Decoder-/Stream-Semantik untersuchen |
| 60 AUs/s, davon 30 bildidentisch | 30 unique/s | 30 unique/s | PS5-/Encoder-Bildduplikation wahrscheinlich |

Wichtig: Unterschiedliche AUs bedeuten nicht automatisch unterschiedliche Bildinhalte → unabhängiger FFmpeg-Decode + Pixelvergleich nötig.

## 6. Go/No-Go (`go_no_go.json`)

- **IQ-012 abgeschlossen** (`status=COMPLETE`, `decision=PRE_VT_HANDOFF_EXISTS_IN_MEMORY_NO_EXISTING_DUMP`). Keine Änderung an Code/6573/Build/Prefs; 6573 unverändert aktiv.
- **Gates:** nur `audit_complete=true`, `read_only_analysis_allowed=true`; `production_training_approved=false`, `model_training_approved=false`, `build_install_runtime_change_approved=false`, `new_capture_approved=false`, `hdr_quality_evaluation_allowed=false`, `ipad_pipeline_evaluation_allowed=false`, `sdr_proxy_sr_evaluation_allowed=false`, `hdr_proxy_sr_evaluation_allowed=false`.
- **Nächster Hebel:** Ohne vorhandenen Pre-VT-Dump ist die Upstream-Attribution nicht abschließend möglich. Optionen für eine separate ausdrückliche Freigabe: (1) Desktop-Chiaki-Referenz mit AU-Dump-Wrapper (Build/Änderung nötig), (2) eng begrenzte iPad-Diagnosefunktion in `feedSample` (opt-in, Default aus, nur HEVC-AU-Export, keine Bild-/Shader-/Renderänderung; separater Build). Keine Umsetzung in IQ-012, kein Training, keine weiteren Audits ohne diesen Hebel.
