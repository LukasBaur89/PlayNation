# IQ-014 – Experiment 1: Pre-VT-AU-Bitrate-Messung (Spec, kein Code)

Stand: 25.12.2026, rev. 3 (ChatGPT-Reviews Runden 6+8, Schritt-1-Umsetzung
lokal uncommitted). Abgestimmt mit ChatGPT
(Deep Research, Runden 1–6, Chat „Forschung zu Videoschärfung"). Build 6573
bleibt Standard und wird nicht verändert. Diese Spec beschreibt einen
separaten, opt-in Experiment-Branch. ChatGPT hat keinen direkten Zugriff auf
diese Datei; sein Review gilt dem beschriebenen Inhalt (Transparenz-Hinweis
aus Runde 6).

## Ziel

Misst die tatsächlich gelieferte HEVC-Bitrate (fer­tige AUs vor VideoToolbox)
und trennt sie von der Takion-Netzwerkseite (inkl. FEC/Overhead). Dient dem
A1/B/A2-Crossover: PS5 WLAN → Ethernet → WLAN, iPad/Szene/`reqBr` konstant.
GO: B ≥ +25 % Median-HEVC-Bitrate vs. A-Mittel bei A1/A2 ≤ 10 % auseinander.
NO-GO: B < +10 % oder mehr Verluste/Profilwechsel in B.

## Messpunkte (Shared-C, `lib/`)

1. **Takion-Empfang** (`lib/src/takion.c`, `takion_handle_packet_av`, vor
   MAC-Prüfung): Video-Datagramme + UDP-Payload-Bytes (Takion-Header inkl.).
   MAC-Fehler separat zählen. `buf_size` ist die Takion-Datagramm-Payload
   ab Socket-Empfang (ohne IP/UDP-Header; Router-Mirror = Kontrolle inkl.
   Overhead).
2. **AU-Reassembly** (`lib/src/videoreceiver.c`): `av_packet`-Eingang,
   Flush-Ergebnisse aus `chiaki_frame_processor_flush`
   (`frameprocessor.h`: SUCCESS/FEC_SUCCESS/FEC_FAILED/FAILED).
3. **Flush/Callback-Übergabe** (`chiaki_video_receiver_flush_frame`,
   `frame_size` bei `:166`): fertige AU-Bytes + Count, IDR (HEVC NAL 19/20),
   CRA (21) separat. Nur echte Frame-Callbacks, nicht Profilheader (:112).

## Zähler-Semantik (wichtig!)

- `fecRecoveredAu` = FLUSH_RESULT_FEC_SUCCESS (AU nur via FEC vollständig).
- `fecFailedAu` = FLUSH_RESULT_FEC_FAILED (kein Callback, Resend-Request).
- `refRepairAu` = Callback-Flag `recovered` (videoreceiver.c:186/203):
  P-Slice-Referenz wurde ersetzt. **Das ist keine FEC-Recovery** – niemals
  mit FEC-Zählern summieren.
- `fecRecoveredSourceUnits` = bei FEC_SUCCESS:
  `units_source_expected − units_source_received` (Stand vor FEC;
  `chiaki_frame_processor_fec` erhöht `units_source_received` nicht,
  Duplikate werden in `put_unit` vor dem Zählen abgewiesen,
  frameprocessor.c:175–192). Bei SUCCESS = 0, bei FEC_FAILED nicht zählen.
  Keine API-Änderung nötig (gleiche lib-Strukturen).
- `lostAu`: Frame-Indizes, die nie an VT übergeben wurden (aus
  `frames_lost`/`cumulative_frames_lost` ableitbar, :224–226).
- Profilheader-Callback (`videoreceiver.c:112`) ist keine Video-AU:
  `profileHeaderBytes` separat, nie in `auBytes`.
- Flush vs. Übergabe trennen: `auFlushSuccess`, `auCallbackAccepted`,
  `auBytesCallbackAccepted`. Ein `auBytes`-Duplikat wurde in rev. 3 entfernt
  (Totals = callback-accepted). `flushFailedAu` zählt **alle** fehlgeschlagenen
  Flushes (FAILED + FEC_FAILED); `fecFailedAu` ist die Teilmenge.
  `auFlushSuccess` zählt SUCCESS + FEC_SUCCESS; `fecRecoveredAu` ist Teilmenge.

## Reset-, Thread- und Bucket-Semantik (Runde 6, verbindlich)

- **Kumulativ statt Reset:** Zähler leben über die `ChiakiVideoReceiver`-
  Lebensdauer; Reset nur bei Session-Init. Snapshot enthält
  `sessionEpoch` + `monotonicNs`; A1/B/A2-Auswertung bildet Differenzen
  (Snapshot A nach 10 s Einschwingen, Snapshot B nach 70 s → 60-s-Fenster).
  Profilwechsel resettet **niemals**; stattdessen Felder
  `profileSwitchCount`, `profileIndexStart/End`, AU-Bytes je Profil bzw.
  `profileMixedBuckets`. Profilwechsel innerhalb der 60 s macht den Lauf
  für den direkten Vergleich ungültig (dokumentieren, nicht verstecken).
  Session-Neustart/Abbruch via Epoch als `interrupted` markieren.
- **Thread-Sicherheit:** Empfangsthread ist alleiniger Schreiber.
  Zähler als C11-`_Atomic uint64_t`, Snapshot mit atomarem Sequence-Zähler
  (Retry-Loop); sequenzbasiertes Lesen nicht-atomarer Felder wäre ein
  Data Race. Lock-free-Check der 64-Bit-Atomics auf ARM64 bei Init.
  Kein Mutex im Hot Path, kein Statistik-Callback in `video_sample_cb`,
  vorhandenes `frames_lost_mutex` nicht zweckentfremden.
- **Buckets:** Ursprung = Monotonzeit der ersten vollständigen AU.
  Buckets 0–9 = Warm-up (verwerfen), 10–69 = Messung (60 s). Leere
  Sekunden als Null-Buckets **behalten** (sonst wird Stillstand
  herausgerechnet); zusätzlich `zeroVideoBuckets`, `maxNoAuGapMs`,
  `interrupted`, `profileMixedBuckets`. Median/P95 über alle 60 Buckets
  inkl. Nullen; unvollständiges Schluss-Bucket ausschließen.
  Bucket-Bitrate = 8 × AU-Bytes/s. `bucketWindowValid` ist true, sobald
  die erste AU bekannt ist: Lücken im Fenster sind logische Nullen
  (absolute Slot-Indizes entscheiden), nicht „ungültig" (rev. 3).

## Ausgabe (perf.json, additiv, kompatibel)

Neues optionales Feld `videoRx` (schema 1): `sessionEpoch, monotonicNs,
durationMs, auCount, auBitrateBps, auFps, idrCount, idrAuBytesSum,
idrAuBytesMax, fecRecoveredAu, fecRecoveredSourceUnits, fecFailedAu,
lostAu, refRepairAu, auFlushSuccess, auCallbackAccepted,
auBytesCallbackAccepted, profileHeaderBytes, profileSwitchCount,
profileIndexStart, profileIndexEnd, zeroVideoBuckets, maxNoAuGapMs,
interrupted, profileMixedBuckets, videoDatagrams, videoUdpPayloadBytes,
oneSecondBitrateBps[60]`. (Struktur intern typisiert-opak:
`typedef struct chiaki_video_rx_stats ChiakiVideoRxStats;` – Definition nur
in `videoreceiver.c`, keine Atomics im Public Header.)
Bestehende Felder (`br`, `upBr`, `reqBr`) werden nicht umgedeutet.
iOS serialisiert nur den exportierten Snapshot (keine Doppelzählung in
`feedSample`); neue Getter nur als `CHIAKI_EXPORT`-Wrapper in
`lib/src/ios_bridge_helpers.c` (Repo-Regel: keine static-inline-chiaki-
Aufrufe aus `ios/Pylux/**`).

## Erster Code-Schritt (erst nach separater Freigabe)

1. Statistik-Struct im `ChiakiVideoReceiver` (opt-in, default aus):
   C11-Atomics + Sequence-Zähler, kumulative Zählung, Epoch bei Init.
2. Zähler an den drei Messpunkten + Monotonzeit + 1-s-Buckets in Shared-C
   (Ursprung: erste vollständige AU; Null-Buckets behalten).
3. Exportierter Snapshot-Getter (atomar konsistente Kopie, Retry-Loop).
4. Shared-C-Tests: FEC_SUCCESS, FEC_FAILED, Reference-Repair, AU-Größen,
   Epoch-/Snapshot-Differenz statt Reset, Profilwechsel ohne Reset.
5. Danach Takion-Netzzähler, dann iOS-Anbindung/perf.json als eigene Schritte.

## Abnahme vor A1/B/A2

- AU-Anzahl und AU-Byte-Summe identisch zur IQ-013-Dump-Methode
  (`docs/IQ_AUDIT_013_PRE_VT_CAPTURE.md`, Branch `diag-iq013`).
- IDR/CRA-Zuordnung plausibel und separat.
- FEC-Zähler in gezielten Testfällen korrekt.
- perf.json rückwärtskompatibel, kein Streaming-Verhaltenswechsel.
