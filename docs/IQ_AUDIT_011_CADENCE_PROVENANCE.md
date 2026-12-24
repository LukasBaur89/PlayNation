# IQ-AUDIT-011: Decoder-to-Display Cadence Provenance (Read-only Quellcode-Audit)

**Befundklasse: `APP_CLASSIFIED_UNIQUE_VT_OUTPUT`** – ~30 Unique-Bildinhalte/s werden am iPad-VideoToolbox-Output durch Pixelklassifikation der App erkannt, **nicht** durch MetalFX/Store/Display. VideoToolbox liefert weiterhin ~60 Decoder-Callbacks/s. Der Upstream-Ursprung (PS5-Spiel/Encoder/Transport/VideoToolbox) bleibt offen.

Stand: 24.12.2026. **Rein statisches, read-only Quellcode-Audit** von `ios/Pylux/Bridge/VideoDecoder.m` (Commit `d41650a`, 6573-Baseline) plus vorhandene Runtime-Perf-Auszüge. **Keine Codeänderung, kein Build, keine Installation, keine Preview, kein Preference-Eingriff, kein Training, keine neuen Captures**; 6573 unverändert aktiv. D–F bleiben übersprungen, keine On-Screen-Controls aktiviert. Ergebnisdateien: `out/quality_audit/iq011/{counter_provenance,decoder_callback_path,render_submission_path,frame_drop_analysis,cadence_attribution,go_no_go}.json`. Vorhandene Runtime-Evidenz: `out/quality_audit/runtime_path.json` (`decFps 59.97`, `uniqueProcPerSec 29.98`, `rP50 8.4 ms`, `scalerMode 1`, `a61Minimal true`, `hdrLinear true`), `docs/A64.24_6573_device_test.json` (`perf_after`: `decFps 59.9648`, `uniqProc 29.9824`, `dupUniqGlobal 29.9824`, `renderMs 8.796`, `scalerMode 1`, `hdrLin 1`). Die IQ-011-Prüfung ist eine statische Quelltextanalyse; die Rohdaten und perf.json konnten in diesem Audit nicht auf dem Gerät neu abgefragt werden.

## 1. Kurzantwort auf die Kernfragen

| Frage | Befund im 6573-Code |
|---|---|
| Wo wird `dec` erhöht? | `g_pDec6473 += 1` in `outputCallback()` Zeile **13160**, direkt nach erfolgreichem VideoToolbox-Decode (`status==noErr && imageBuffer`), vor Filter/Duplikatklassifikation/GPU/Display. |
| Wo wird `uniq` erhöht? | `g_pUniqOffer6474++` beim Unique-Angebot an die Mailbox (Zeilen **13322**, Fallback **13353**; Testmuster 13205/13220 nur diagnostisch). `g_pUniqProc6474++` in `PXFSRSubmitOne()` Zeile **12402** = **`unique_frame_submit_entry`** (Eintritt vor asynchroner GPU-/MetalFX-Verarbeitung, **nicht** `unique_frame_gpu_completed`). Runtime `uniqProc ~29.98/s` ist der zweite Zähler. |
| Wodurch wird `uniq` bestimmt? | **Tatsächlicher Pixelinhalt** in `PXClassifyFrame6478()` (48×27-Luma-Zellen + 96×54-Diagnose, 10-Bit/8-Bit) auf dem **rohen VideoToolbox-Ausgabeframe** (`imageBuffer`, Aufruf Zeile **13263**). Nicht Frame-IDs, nicht Zeitstempel. |
| Vor oder nach MetalFX? | **Davor.** Klassifikation auf rohem Decoder-Frame; `uniqProc` am Eintrag von `PXFSRSubmitOne`, bevor `dispatch_async`/`PXCreateFSRBufferAsync`/MetalFX-Spatial-Pass/Store laufen. Keine Messung nach MetalFX. |
| Wie werden Frames an den Renderer übergeben? | Non-Duplikate bekommen `ownerUid` und gehen per `PXFSRMailboxOffer` (Latest-Wins-Mailbox) in `PXFSRSubmitOne` → serielle Queue → `PXCreateFSRBufferAsync` → `PXFSRRenderer render` → MetalFX Spatial + neutraler P010-Store → Completion → `PXEnqueueFrameEx` an `AVSampleBufferDisplayLayer`. |
| Wo werden Frames verworfen/wiederholt/zusammengeführt? | (1) Decode-Fehler früh raus (13149–13157). (2) Bestätigte Duplikate überspringen die GPU und **wiederholen den Besitzer-Output** mit Duplikat-PTS am Display-Layer (Zeilen 13324–13355, 12443/12456/13340). (3) Mailbox Latest-Wins verdrängt wartende Uniques (Continuity-Ring max. 16; `uniqRepl`, `dupDropped`). (4) Display-Layer-Drops bei nicht-monotoner PTS, zu spät (>1/30 s), zu weit in der Zukunft (>0,2 s) oder Layer nicht bereit. Details in `frame_drop_analysis.json`. |

## 1a. Verbindliche Begriffspräzisierungen (ChatGPT-Korrektur)

- **A – Decoder-Callbacks sind keine Unique-Frames.** `decFps ~59,97/s` bedeutet ~60 erfolgreiche VideoToolbox-Ausgaben/s, **nicht** ~60 Unique-Frames/s und **nicht**, dass der Decoder nur 30 fps liefert. Erst die App-Pixelklassifikation teilt die ~60 Decoder-Ausgaben in ~30 neue Bildinhalte und ~30 Duplikate.
- **B – `uniqProc` = `unique_frame_submit_entry`.** Der Zähler wird am Eintritt in `PXFSRSubmitOne` (Zeile 12402) vor asynchroner GPU-/MetalFX-Verarbeitung erhöht. Er bedeutet **nicht** `unique_frame_gpu_completed` und ist keine Post-MetalFX-/Anzeige-Messung.
- **C – Upstream-Ursprung unbekannt.** Nachgewiesen ist die ~30-fps-Kadenz am iPad-VideoToolbox-Ausgang vor App-GPU. Eine Zuschreibung an PS5-Spiel/Encoder/Remote-Play-Transport/VideoToolbox ist mit den vorhandenen Daten nicht möglich.
- **Befundklasse:** **`APP_CLASSIFIED_UNIQUE_VT_OUTPUT`** (in allen IQ-011-JSONs als `finding_class` geführt).

## 2. Counter-Provenienz (`counter_provenance.json`)

| Perf-Key | Global | Inkrement | Messpunkt / Bedeutung | Caveats |
|---|---|---|---|---|
| `decFps` | `g_pDec6473` | Zeile 13160 | VideoToolbox-Output-Frames/s; ~59,97/s | zählt auch spätere Duplikate, GPU-Fehler, Display-Drops; nicht Netzwerk/Bitstream/Display |
| `uniqOffer` | `g_pUniqOffer6474` | 13322/13353 | Unique-Angebote an Mailbox/s | inkl. später ersetzter Pending-Frames (`uniqRepl`) |
| `uniqProc` | `g_pUniqProc6474` | 12402 | **vor GPU** tatsächlich in FSR-Queue submitted, ~29,98/s | zählt Submissions, nicht GPU-Erfolg oder Präsentation; Fehler/Drops werden nicht abgezogen |
| `uniqRepl` | `g_pUniqRepl6474` | 12481 | wartender Unique durch neueres Angebot ersetzt | nicht verarbeitet; `mailboxReplace`/`g_fsDrop` Zeile 12493 |
| `dupOffer` | `g_pDupOffer6474` | 13325 | bestätigtes Duplikat, GPU übersprungen | Repeat-Pfad, absichtliche Display-Wiederholung |
| `dupRepl` | `g_pDupRepl6474` | **nirgends** | deklariert/ausgegeben/zurückgesetzt, aber **nie inkrementiert** | **Dead Counter, immer 0; nicht als Evidenz verwenden** |
| `strictFps`/`dupConf` | `g_confCnt6478` | 12572 | Klassifikator `globalOK && localOK`/s | vor Audit-Override; nicht identisch mit tatsächlich geskippten Frames |
| `dupGlobalOK` | `g_globalOKCnt6478` | 12572 | globales Duplikatkriterium bestanden | lokales Veto kann noch ablehnen |
| `dupLocalRej` | `g_localRejCnt6478` | 12572 | globalOK, aber lokal abgelehnt | – |
| `dupUniqGlobal` | `g_uniqByGlobalCnt6478` | 12573 | globales Kriterium **nicht** bestanden/s | Runtime `perf_after` ~29,98/s deckt sich mit `uniqProc` ~29,98/s |
| `auditForced`/`auditDeferred` | `g_pAuditForced6478`/`g_pAuditDeferred6479` | 13303/13304 | Duplikat wird nach ≥8 Dups oder ≥100 ms ohne Unique zum Unique (Mailbox leer) bzw. verschoben | verhindert Einfrieren bei statischer Szene |
| `dupReuse`/`dupQueued`/`dupDropped`/`dupOverflow`/`dupUnmatched` | `g_pDupReuse6475` usw. | 12443/12456/13342, 13338, 12487/12491, 13344, 13346 | Reuse-Buchhaltung des Besitzer-Outputs | Listen-Cap 8; Overflow/Unmatched/Dropped möglich |

**Kernaussage Counter:** `decFps ~59,97/s` = erfolgreiche VideoToolbox-Decoder-Callbacks (Decoder-Callbacks sind **keine** Unique-Frames; der Decoder liefert nicht nur 30 fps). `uniqProc ~29,98/s` = **`unique_frame_submit_entry`**: nur die Decoder-Frames, die der Pixel-Klassifikator vor GPU als nicht-duplikat einstuft und dem GPU-Pfad übergibt; **nicht** `unique_frame_gpu_completed`, nicht nach MetalFX. `dupUniqGlobal ~29,98/s` (Runtime `perf_after`) bestätigt unabhängig, dass etwa die Hälfte der Decoder-Frames das globale Duplikatkriterium nicht besteht. **`uniqProc` wird nicht nach MetalFX gemessen.**

## 3. Decoder-Callback-Pfad (`decoder_callback_path.json`)

1. **`outputCallback()`** (13138): VideoToolbox liefert `imageBuffer` + `presentationTimeStamp`. Bei `status != noErr` oder fehlendem Buffer: Return vor jedem Zähler (13149–13157).
2. **`g_pDec6473 += 1`** (13160), `dec.framesDecoded++` (13161), Diagnose/Live-Snapshot/optionaler `frameCallback` (13162–13171).
3. **Testmuster-Zweige** 13179–13234 (`px.hdrTestPattern` 4–18) sind diagnostisch; Produktion `testPat=0`.
4. **`px.superRes > 0`** aktiviert den Upscale-/Duplikat-Pfad (13257; `pxfUpscaleMode` = `px.superRes`). Ist `superRes<=0`, folgt der Direktpfad (13361–13389) ohne Duplikat-Skip und ohne `uniqProc`.
5. **Duplikatklassifikation**: `PXClassifyFrame6478(imageBuffer, ...)` (13263) vergleicht den aktuellen rohen Decoder-Frame mit dem vorherigen auf Luma-Gittern: `globalOK = mean8<=2,0 && changed_frac(d>16)<=0,02 && shiftPx<=1,0`; `localOK = largest_cluster<3 && largest_tile_cluster<2 && singleStrong==0 (d>32) && pairStrong==0 (benachbarte d>12)`. `confirmedDup` (Modus 0 Default): `dupEnable && hadPrev && globalOK && localOK && ownerValid`. `dupEnable=px.dupSkip` Default YES; `dupMode` Default 0; `dupAudit` Default 1.
6. **PTS**: `presentationTimeStamp` (Fallback Host-Clock); optionales `px.ptsGrid` remappt auf 1/60-Raster (Slot-Skip/Monotonie-Fix); sonst Roh-PTS.
7. **Unique-Zweig** (13315–13324): neue `ownerUid`, Input-Temporal-/Histogramm-Akkumulatoren, `g_pUniqOffer6474++`, `PXFSRMailboxOffer(input, pts, ...)`.
8. **Duplikat-Zweig** (13325–13355): `g_pDupOffer6474++`; Duplikat-PTS an Pending/Inflight-Owner anhängen (max. 8), sofortiges Reuse bei passendem `g_pLastOutPB`, sonst Unmatched-Fallback als Unique. GPU wird **nicht** aufgerufen.
9. **Mailbox** (12476–12504, 12401–12474): GPU frei → sofort `PXFSRSubmitOne`; GPU beschäftigt → `g_mboxPB` wird durch neueres Unique ersetzt (Latest-Wins), alter Pending-PTS in Continuity-Ring (max. 16) bzw. Drop. `uniqProc` zählt nur tatsächliche Submits.
10. **Display-Enqueue**: `PXEnqueueFrameEx` (12301–12377) baut CMSampleBuffer, prüft PTS-Monotonie, Zeitbasis (Lead 100 ms Default), zu spät/zu weit in der Zukunft/Layer nicht bereit und enqueued an `AVSampleBufferDisplayLayer`.

## 4. Render-Submission-Pfad 6573 (`render_submission_path.json`)

Aktiver 6573-Pfad laut `runtime_path.json` (Stufen 4–7) und Code: **HDR-linear + MetalFX Spatial + neutraler P010-Store**, `a61Minimal=true` überspringt RCAS/Detail/Denoise/EdgeAA/Refine, `scalerMode=1` = Spatial-Kontrollpfad. 10-Bit-HDR-Quelle setzt `magic=false` (Zeile 5868/5135), daher wird `_scaler` (MetalFX Spatial) verwendet; kein MagicSR.

- **Ausgabegröße:** `PXCreateFSRBufferAsync` (12236–12263): `superRes>0`, Multiplikator 2,0 für superRes 2/3/4; `panelNative` bei superRes≥3 klemmt auf Bildschirmbreite 2732 (1366 pt @2x) → 1920×1080 wird **2732×1537**; DRS-Clamp 12264–12281. [Der konkrete `px.superRes`-Wert wurde in diesem Audit nicht vom Gerät gelesen; 2732×1537 plus aktiver MetallFX-Spatial-Pfad und `uniqProc>0` belegen `superRes>0`/Panel-Native-Zweig.]
- **Render:** `PXFSRRenderer render:...completion:` (5791 ff.). `px.freeze=1` würde `_frozen` wiederverwenden (Produktion `freeze=0`). GPU-Pass: YUV→linear (`hdrLinear`), dann MetalFX Spatial (`_scaler.colorTexture/outputTexture`, `encodeToCommandBuffer` Zeilen 6778–6781), dann neutraler P010-Store; BT.2020/PQ-Attachments am 10-Bit-Output (8425–8431). `a61Minimal` lässt die Zusatzfilter aus.
- **Completion:** `addCompletedHandler` (8306) statt `waitUntilCompleted`; Erfolg → `completion(out)` (8471), Fehler → `completion(nil)` + Log (8415/8421). Completion im `PXFSRSubmitOne`-Handler (12405 ff.) entleert Inflight-/Continuity-Records, enqueued Unique-Output (Tag 1), Duplikat-PTS mit demselben Output-Puffer (Tag 2, `g_pDupReuse6475++`), Continuity-PTS (Tag 3) und startet ggf. das nächste Pending-Unique (`PXFSRSubmitOne` 12472).
- **Kernpunkt:** Unique-Erkennung und `uniqProc` liegen **vor** diesem GPU-Pfad. Die GPU erhält ~30 Unique-Frames/s; die Display-Timeline erhält zusätzlich ~30/s Wiederholungen desselben Besitzer-Outputs. MetalFX/Store/Display-Skalierung sind damit **nicht** die Ursache der 30-fps-Wiederholungen; sie sieht man bereits am rohen Decoder-Output.

## 5. Drop-/Repeat-/Merge-Pfade (`frame_drop_analysis.json`)

| Pfad | Bedingung | Wirkung | Zähler |
|---|---|---|---|
| Decode-Fehler | `status!=noErr`/kein Buffer | Frame verworfen vor jedem Zähler | Log; `decFps` sinkt |
| Duplikat-Skip | `confirmedDup` | **kein GPU-Lauf**, Besitzer-Output mit Duplikat-PTS erneut enqueued (gewollte Wiederholung) | `dupOffer`, `dupReuse`, `dupQueued`, `dupOverflow` (Cap 8), `dupDropped` |
| Audit-Refresh | ≥8 Dups in Folge oder ≥100 ms ohne Unique, Mailbox leer | Duplikat wird zum Unique (GPU-Lauf) | `auditForced`/`auditDeferred` |
| Mailbox Latest-Wins | GPU beschäftigt + Pending belegt + neues Unique | wartendes Unique wird nie GPU-verarbeitet; PTS in Continuity-Ring (max. 16) bzw. Drop; Continuity zeigt späteren Output-Puffer unter verschobener PTS | `uniqRepl`, `mailboxReplace` (`g_fsDrop`), `dupDropped`, `contOverflow`, `contUniq/contDup` |
| GPU-Fehler | `doneCb.error` | `completion(nil)`; Fallback enqueued rohen Input statt prozessierten Output | Log; `uniqProc` bereits gezählt |
| Display-Layer-Drops | PTS nicht monoton, >1/30 s zu spät, >0,2 s Zukunft, Layer nicht bereit | Sample wird nicht angezeigt | `dbgDupPts`, `dbgLate`, `dbgFut`, `dbgNotReady`, `avDrop`, `avEnq` |
| `px.ptsGrid` | optionales Diagnose-Gitter | PTS-Remapping, Slot-Skip, Monotonie-Fix | `slotSkip`, `monotonicFix` |
| `px.freeze`/Testmuster | Diagnose | erstarrter Quellframe bzw. Testbilder | Produktion aus |

**Runtime-Einordnung:** `decFps 59,97/s` vs. `uniqProc 29,98/s` ⇒ ca. 30 Duplikate/s nehmen den Repeat-Pfad. Die vorhandenen 6573-Perf-Auszüge enthalten keine `avDrop`/`dupDropped`/`uniqRepl`-Werte; deren tatsächliche Höhe in den Aufnahmen ist **nicht gemessen** (`NOT_MEASURED`). `dupRepl` ist ein toter Zähler (immer 0). Bei 6573 mit rP50 ~8,4 ms (<16,7 ms) ist GPU-Druck gering, aber das ist kein Nachweis von null Drops.

## 6. Cadence-Attribution und Grenzen (`cadence_attribution.json`)

**Befundklasse `APP_CLASSIFIED_UNIQUE_VT_OUTPUT`; gemessen/bewiesen (am iPad-App-Decoderausgang):**
- Der VideoToolbox-Output liefert ~59,96 decodierte Frames/s (`decFps`), aber der Pixel-Klassifikator (`PXClassifyFrame6478`) stuft etwa die Hälfte als near-identical ein; nur ~29,98 Unique/s werden vor MetalFX an den GPU-Pfad übergeben (`uniqProc`), gestützt durch `dupUniqGlobal ~29,98/s` in `perf_after`. Das deckt sich mit IQ-010: Displaystream ~59,4–59,75 fps nominal, aber ~30 neue Inhaltszustände/s in A.
- Die App wiederholt bestätigte Duplikate absichtlich am Display-Layer (Besitzer-Output mit Duplikat-PTS), statt sie neu zu rendern. Die Display-Timeline bleibt ~60 Hz, die Bildinhalte wechseln ~30/s.

**Zuordnung der ChatGPT-Möglichkeiten:**
1. **30 unterschiedliche Frames bereits am Decoder-Ausgang** → **bestätigt für den iPad-VideoToolbox-Output** (vor App-GPU/MetalFX/Store). Nicht bewiesen für den PS5-GPU-Output.
2. **60 unterschiedliche Decoderframes, aber 30 Displayupdates** → **nicht gestützt** für den iPad-Decoderausgang; dort sind bereits ~50 % Pixel-Near-Repeats, und die App wiederholt den Besitzer-Output explizit.
3. **`uniq` erst nach MetalFX gemessen** → **widerlegt**: Klassifikation auf rohem Decoder-Frame, `uniqProc` am Eintrag von `PXFSRSubmitOne` vor asynchronem MetalFX/FSR-Pass.
4. **Zähler misst nur Callback-/Frame-IDs** → **teilweise widerlegt**: Unique-Klassifikation ist echte Pixel-Luma-Vergleicherei (keine IDs/Zeitstempel). Aber `decFps` zählt Decoder-Callbacks, `uniqProc` zählt Submissions (nicht GPU-Erfolg/Anzeige), `strictFps/dupConf` sind Klassifikatorentscheidungen vor Audit-Override; `dupRepl` ist toter Zähler.

**Nicht beweisbar mit 6573-Code + Displaystream allein:** Ob die ~30-fps-Duplikate im **PS5-Spiel/Decoder** (z. B. 30-fps-Rendering in 60-Hz-Präsentation) oder erst im **PS5-Remote-Play-Encoder/Transport/VideoToolbox-Output** entstehen. Dafür bräuchte es einen Bitstrom-/Pre-Encode-Audit auf PS5-Seite oder Originalframes vor der iPad-Stufe (PS5-4K-USB, PC-Remote-Play-Capture, Pre-MetalFX-Decoderframes). Die App-Erkenntnis ändert die strategische Konsequenz: **Temporale SR am iPad-GPU-Punkt kann keine >30 Unique-Zustände/s rekonstruieren, die dort nie ankommen**; ohne Nachweis einer echten 60-fps-Quelle upstream bleibt temporale KI-Rekonstruktion nicht gerechtfertigt.

## 7. Go/No-Go (`go_no_go.json`)

- **IQ-011 abgeschlossen** (`status=COMPLETE`, `decision=APP_CLASSIFIED_UNIQUE_VT_OUTPUT`): gelesen/belegt ist der App-Pfad bis zum Decoder-Output und zur GPU-/Display-Übergabe; die PS5-seitige Ursache bleibt offen. Keine Codeänderung, kein Build, keine Installation, kein Geräte-/Pref-Eingriff.
- **Gates:** `audit_complete=true`, `read_only_source_analysis_allowed=true`; `production_training_approved=false`, `model_training_approved=false`, `build_install_runtime_change_approved=false`, `new_capture_approved=false`, `hdr_quality_evaluation_allowed=false`, `ipad_pipeline_evaluation_allowed=false`, `sdr_proxy_sr_evaluation_allowed=false`, `hdr_proxy_sr_evaluation_allowed=false`.
- **Restriktionen:** keine weiteren D–F-Captures erforderlich; weitere Temporal-IIR-Tests NO-GO; neue temporale oder Single-Frame-KI gesperrt; weitere Spatial-Filter NO-GO; Build/Installation/6573-Änderung nicht freigegeben.
- **Fazit:** Keine weiteren Audits ohne konkreten neuen technischen Hebel. Der nächste echte Bildqualitätsschritt bräuchte einen nachweislich geeigneten Referenzpfad (Original-PS5/PC-4K/HDR/Pre-MetalFX); **6573 bleibt unverändert aktiv**.
