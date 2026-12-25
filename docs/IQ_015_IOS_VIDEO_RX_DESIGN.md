# IQ-015 – iOS-Integrationdesign: videoRx-Snapshot → perf.json (nur Design)

Stand: 25.12.2026. Designphase nach ChatGPT-Runde 9 (NO-GO für iOS-Code vor
Compile-Gate von IQ-014 Schritt 1). Build 6573 bleibt unberührt.

## Befund (lokal gelesen)

- iOS↔lib über `_ex`-Wrapper (`lib/src/ios_bridge_helpers.c`): z. B.
  `chiaki_session_get_stream_metrics_ex(session, ...)` – iOS ruft nie
  static-inline-chiaki-Funktionen auf `ChiakiSession` (Layout-Abweichung
  durch fehlende CMake-Config im Xcode-Build; Repo-Regel in CLAUDE.md).
- Thread-sichere Receiver-Zugriffe in lib laufen über
  `ChiakiStreamConnection.state_mutex`: Muster
  `chiaki_stream_connection_video_frames_lost(sc)` (streamconnection.c:473)
  liest `video_receiver->cumulative_frames_lost` nur unter Mutex, weil der
  Takion-Thread den Receiver beim Teardown freigeben kann, während der
  Metrics-Poll läuft (F5-Kommentar in ios_bridge_helpers.c:97).
- Bridge-Einstieg iOS-seitig: `chiaki_session_bridge_get_metrics`
  (ChiakiSessionBridge.m:393) → `_ex`-Wrapper.
- `perf.json` wird in VideoDecoder.m (~10883) aus Dict `d` geschrieben
  (1-s-Fenster, async auf Utility-QoS). Dort ist aktuell **kein**
  Session-Zugriff sichtbar (nur decoder-globale Zähler).

## Design (3 Bausteine, Reihenfolge nach IQ-014-Compile-Gate)

### 1. lib: Mutex-guarded Accessor (streamconnection.c/.h)

```c
CHIAKI_EXPORT bool chiaki_stream_connection_video_rx_snapshot(
    ChiakiStreamConnection *sc, ChiakiVideoRxSnapshot *out, uint64_t now_us);
```

Implementierung exakt nach frames_lost-Muster: `state_mutex` sperren,
prüfen `sc && sc->video_receiver && sc->video_receiver->rx_stats`,
`chiaki_video_receiver_get_rx_snapshot(...)` unter dem Mutex kopieren,
entsperren. Writer (Empfangsthread) zählt nur Atomics ohne Mutex →
kein Deadlock; seq-Retry (32) läuft unter dem Mutex kurz (Copy ~2 KB).
Kein Snapshot bei fehlendem Receiver → `false`, `out` vorher genullt.

### 2. lib: `_ex`-Wrapper (ios_bridge_helpers.c)

```c
CHIAKI_EXPORT bool chiaki_session_get_video_rx_snapshot_ex(
    ChiakiSession *session, ChiakiVideoRxSnapshot *out, uint64_t now_us);
```

Nullt `out`, ruft (1) mit `&session->stream_connection`. Exportiert, weil
iOS `ChiakiSession`-Offsets nicht trauen darf.

### 3. iOS: Bridge + perf.json (VideoDecoder.m)

- `ChiakiSessionBridge.m`: neue Funktion
  `chiaki_session_bridge_get_video_rx_snapshot(ref, out*)` analog zu
  `..._get_metrics` (ref → `s->session` → `_ex`-Wrapper, `now` =
  `chiaki_time_now_monotonic_us()`).
- **Offener Punkt (Plumbing):** VideoDecoder.m (perf-Dict) hat keinen
  Session-Zugriff. Optionen:
  a) Provider-Block: Bridge registriert bei Session-Start einen
     `ChiakiVideoRxSnapshot`-Provider (analog `video_sample_cb_user`),
     den VideoDecoder.m pro perf-Fenster pollt. Sauberste Trennung.
  b) Globale letzte Snapshot-Werte aus dem Metrics-Poll der Bridge
     (Swift pollt get_metrics bereits periodisch?) – Zeitbasis/Erneuerung
     unscharf, nicht empfohlen.
  Empfehlung: (a), als Teil der Implementierung mit ChatGPT final klären.
- perf.json: neues Feld `videoRx` = {sessionEpoch, monotonicUs,
  auCount, auBytesCallbackAccepted, auBitrateBps (aus Snapshot-Diff
  Fenster), auFps, idrCount, craCount, fecRecoveredAu,
  fecRecoveredSourceUnits, fecFailedAu, flushFailedAu, refRepairAu,
  lostAuCum, auFlushSuccess, auCallbackAccepted, profileHeaderBytes,
  profileSwitchCount, profileIndexStart/End, currentBucketIndex,
  bucketWindowValid, oneSecondBitrateBps[60]}.
  Buckets 10–69 (relativ firstAu) → Bytes×8/s; Null-Buckets bleiben 0.
  Bestehende Felder unverändert; fehlt Snapshot (false) → Feld weglassen.

## Was dieses Design NICHT tut

Kein iOS-Code vor Compile-Gate (MSVC + iOS-Clang CI grün, IQ-014 Schritt 2).
Keine Takion-Netzzähler (späterer Schritt, Router-Mirror bleibt Kontrolle).
Kein Reset der Zähler durch iOS (Snapshot-Differenzen in der Auswertung).
