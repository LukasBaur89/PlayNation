# HANDOFF – IQ-091 PlayNation iPad-Stream (Stand: Build 6707, Branch `iq014-exp1`)

## 0) Auftrag & Spielregeln (Nutzer)
- Ziel: Der PS5-Remote-Play-Stream der PlayNation-App auf dem iPad Pro M1 (iPad13,8) soll **sichtbar besser** aussehen: Texturdetails, Texturtiefe, Detail, 3D-/„DLSS-/Raytracing"-Tiefe – **ohne** Flimmern, Nachziehen/Ghosting, Unschärfe, Rauschen, künstliche Schärfe/Halos, **ohne Performance-Verlust**.
- Nutzer will **selbstständige, ununterbrochene Arbeit** – nicht bei jedem Schritt auf „ok" warten, nicht ständig fragen. Keine „Regler-Türmerei": echte Funktionen umsetzen. **Nichts deaktivieren, um Performance zu retten** („die Lösung ist nicht deaktiviere das").
- Größere Entscheidungen mit ChatGPT abstimmen (Browser-Tab; siehe §8), Ergebnisse ernst nehmen.
- Kein iPad-Reboot (RemotePairing braucht entsperrtes Gerät). Nach jedem Install/Launch muss der Stream per HID-Tap neu gestartet werden (§3).
- Nutzer spricht deutsch; Antworten knapp, mit Messwerten.

## 1) Stand (Build 6707, alles auf Gerät verifiziert)
Pipeline: PS5-Stream **1920×1080, 10-bit HDR (tenBit=1, Linear RGBA16F)** → **30 fps** (Budget 33,3 ms/Frame) → MetalFX Spatial → Detail-Pass → Gate/RCAS → O3D/GTAO-Look → 10-bit-Store/P010 → Panel 2732×1537.

Aktiv (UserDefaults persistieren über Reinstalls!):
```
flowAA=0 denseFlow=0 tempScaler=0 scalerMode=1 easu=0 tempJitter=0 tempReactive=0
smaa=0 smaaPre=0 smaaPost=1 smaaQuality=1 casStrength=0 deblock=0
fsr1Sharpness=-0.2 detailEn=1 detailAmt=1.5 freeze=0
o3d.exMM=0 o3d.eyMM=0 o3d.fastsam=0 o3d.aoNew=1 o3d.aoGain=1.5 o3d.ssao=0.07
o3d.relief=0.12 o3d.clarity=0.12 o3d.contrast=0.08 o3d.grade=0.06 o3d.sharp=0.22
o3d.vignette=0.07 o3d.temp=0.04 o3d.depthEma=0.5 o3d.nrmLight=0 o3d.popScale=0 o3d.fgShift=0.5
```
(letzter Commit: `git log -1` → „IQ-091 6707: GTAO-Bewegungs-Gate entfernt"; davor 6706 temporale Detail-Akkumulation, 6705 Detail-Pass ohne Blit/9 Samples, 6704 pxtime-Messung, 6703 Diag-I/O nur bei Änderung, 6702 EASU in gemeinsamen Post-Pfad, 6701 Diag `pxdiag.txt`.)

Features in `VideoDecoder.m` (alles in `render:width:height:sharpness:completion:`, Beginn ~Z. 12947):
- **Upscaler-Wahl** (~Z. 16187–16695): `if (magic) {…} else { if (NO && easuOn…) alte EASU-Solo-Branch (deaktiviert) } else { NIS…; if (!nisReady) { temporal-Pfad (px.tempScaler) …; if (!useTemp || _tOut1080) { if (easuOn && _easuPipe) EASU-Dispatch nach _texRcas; else MetalFX Spatial; } } }`.
  `g_upscalePath6701`: 1=EASU, 2=NIS, 3=MetalFX Spatial, 4=Temporal.
- **Detail-Pass** (~Z. 16720–16820): `px_o3d_tdet` (6706) als Standard: liest `_texRcas`, schreibt `_o3dDetScratch` (= `detOut6705`, **kein Blit zurück**), History `_o3dTDetHistA/B` (RG32F Ping-Pong, Index `_o3dTDetHistIdx`, `_o3dTDetInit`), Parameter `dp6706 = {0.20*detAmt, 0.025, 0.55 (alpha), 0.012 (Luma-Gate)}`. Fallback: alter `px_o3d_detail` (9 Samples). Danach lesen Gate-Map, HP-Fallback-Map (`detOut6705`) und der fusionierte RCAS-Detail-Pass (`px_rcas_detail`) von `detOut6705` statt `_texRcas`.
- **GTAO/AO**: `o3dAoGate` in `render` (~Z. 14306) = 1.0 seit 6707 (vorher bewegungsabhängig: `1 - clamp((mad-0.02)/0.08)` → AO im Gameplay aus).
- **Diag/Telemetrie** (~Z. 16695): `pxdiag.txt` (nur bei Änderung) + `pxtime.txt` (2-s-Fenster, async Write): `frames= fps= gapAvg= gapMax= late>22ms= gpuAvg= gpuMax= gpu>25ms= >33ms= cpu= last= ov33= ov40= ov50= sp1= sp2=`. GPU-Zeit = `MTLCommandBuffer.GPUEndTime-GPUStartTime` (g1+g2), Ring `g_rendRing6478[240]`.
- Shader-Quelle: `E:\pxplay\o3d\o3d.metal` → wird per `reembed.py` als `PXOrbit3DShaderSource` in `VideoDecoder.m` eingebettet (`px_o3d_detail`, `px_o3d_tdet`, `px_o3d_gtao`, `px_o3d_static`, …).

## 2) Messergebnisse (gemessen, nicht geschätzt)
- Detail-Pass (alt, 13 Samples + Vollbild-Blit): GPU **+6 ms** (24,5→30,5 ms) → Budget-Riss → ~24 fps. Nach 6705 (9 Samples, kein Blit): mit temporalem Detail **GPU ≈ 21–22,5 ms, 30 fps**, danach im Betrieb Drift auf **~28–31 ms / 27–28 fps** (Thermik vermutet; noch nicht isoliert).
- `flowAA=1` (von Temporal-Tests hängengeblieben) kostete pro Frame CIImage-Render+CPU-Blocksearch → **mit Ursache der Ruckler**; dauerhaft 0 lassen.
- `detailAmt` 1,5 vs 2,0: identisch (Mittel 0,05, p99 1) → **Clamp ±0,025 ist der Limiter**; 1,0→1,5: HF Körper 16,26→17,07, Gras 16,49→17,36.
- **EASU** (nach Fix 6702, inkl. Detail/RCAS): weicher als Spatial (HF Text 19,9 vs 33) → aus.
- **MetalFX Temporal + Jitter** (scalerMode 0, tempJitter=1, tempGrid 96, Reactive an/aus, JitSign ±1): akkumuliert, aber zu weich (HF Text ~12, auch mit fsr1Sharpness −0,2/detailAmt 2) → aus.
- **SMAA** Post (Q1, 2732×1537): GPU **42 ms** → Zeitlupe. SMAA Pre (1080p, Q0): GPU ~30 ms, 29 fps → Gate verfehlt → aus. Auf diesem Gerät nicht bezahlbar.
- Deblock 0,8: marginal, kostet Texturschärfe → aus. O3D-Tiefenparameter stark erhöht (relief .30/clarity .30/ssao .15/aoGain 2,5/contrast .15/grade .30/sharp .30): nur Diff 4,9/255, HF sinkt → zurückgesetzt. `o3d.nrmLight 0,18/nrmK 60`: Diff 0,04/255 → wirkungslos, 0.
- GTAO-Gate aus (6707): AO-Schatten im Spiel **sichtbar** (Nutzer bestätigt), GPU direkt nach Install 22 ms / 30 fps, später Drift wie oben.
- Nutzer-Feedback: „Spiel-Texturen sehen echt gut aus" (nach 6706), AO sichtbar (6707), aber: „läuft wieder leicht in Zeitlupe".

## 3) Build / Install / Bedienung (wichtig!)
Repo: `E:\pxplay\work\pn_clean` (Branch `iq014-exp1`, kein git remote nötig). Nur `ios/Pylux/Bridge/VideoDecoder.m` (+ via reembed `o3d.metal`) ist hot-patchbar. **Swift-/andere Dateien brauchen einen Full-Build** (nicht über hot_ios.py; GitHub-Runner/Xcode – siehe `docs/` bzw. Fragerunde; im Hot-Modus wird nur `VideoDecoder.m` in `libpxhot.dylib` kompiliert und per LC_LOAD_DYLIB in Basis-IPA 6758 injiziert; Klassen werden zu `PNHotVideoDecoder` umbenannt, `+allocWithZone:`-Hook).
```powershell
# Vorher: E:-Platte ist chronisch voll (~0,7–0,9 GB frei) -> alte Shots loeschen
Remove-Item E:\pxplay\o3d\live\shot_*.png -ErrorAction SilentlyContinue
cd E:\pxplay\work\pn_clean
$env:PYTHONIOENCODING='utf-8'
python ios\hotpatch\hot_ios.py --install      # baut+signiert+installiert+startet (~1-2 min; --no-build --install nutzt vorhandenes IPA)
```
- Nach Install startet App neu → Verbindungsbildschirm → **HID-Tap** (Stream starten):
```python
import sys, time; sys.path.insert(0, r'E:\pxplay\sr001'); import pn_remote as pr
pr.run(['developer','core-device','universal-hid-service','session'], 40, inp='tap 32767 40790\nsleep 1\n')
```
- `pn_remote.py` (`E:\pxplay\sr001\pn_remote.py`): `pr.run([...])`, `pr.BID = 'com.playnation.app.H73JD7H62N'`. Jeder `pr.run` dauert aktuell **5–20 s** (langsam!).
- Screenshot: `pr.run(['developer','dvt','screenshot', r'E:\pxplay\o3d\live\shot_x.png'], 30)` → 2732×2048 PNG (Video in Zeilen 255–1791).
- Dateien holen/schicken: `pr.run(['apps','pull', pr.BID, 'Documents/<f>', local])`, `pr.run(['apps','push', pr.BID, local, 'Documents/params.txt'])`.
- **Shader-Edit:** `E:\pxplay\o3d\o3d.metal` ändern → `python E:\pxplay\o3d\reembed.py` (schreibt `PXOrbit3DShaderSource` in `VideoDecoder.m`) → optional `python E:\pxplay\o3d\sync_msl_dump.py` → dann hot_ios.py.
- MSL-Fehler → `Documents/o3d_lib_error.txt`; Hot-Log `Documents/pxhot.txt`.
- **Shader-Namen in `o3d.metal` müssen zur Pipeline-Erzeugung passen** (`_o3dTDetPipe = [self pipeline:dpLib name:@"px_o3d_tdet"]`).

## 4) Parameter pushen (Race!) – verifiziert pushen
- Die App liest `Documents/params.txt` alle 0,5 s in `PXApplyLiveParams` und **löscht sie danach**. Es gibt ZWEI Parser (Alt-Binary 6758 + Hot-Code) – wer zuerst liest, gewinnt. Neue Keys (z. B. `easu`, `tempScaler`, `flowAA`) kennt nur der Hot-Parser. Deshalb: kleine Datei pushen, mit Log-Marker verifizieren, ggf. wiederholen.
- `pxFsLog` schreibt `Documents/pxfs.txt` (überschrieben) nur für: `detailEn` (`PARSE detailEn=0/1`), `fastsam`, `aoNew`, `popScale`, `fgShift`, `nrmLight`.
- Bewährtes Muster (siehe `C:\Users\Tt89\AppData\Local\Temp\opencode\test_6705.py` usw.): Datei mit gewünschten `px.key=value`-Zeilen + am Ende `px.detailEn=0` und `px.detailEn=1`; push; 1,5 s warten; `pxfs.txt` pullen; Erfolg wenn `PARSE detailEn=1` (bei „aus"-Tests `...=0`). Bis zu 8× wiederholen.
- `oc.push(extra)` aus `E:\pxplay\o3d\o3d_ctl.py` schickt das 306-Zeilen-Preset (`params_l3d_preset.txt` + OVERRIDES, enthält `px.tdp=1`, `tdpVisionFlow=1`, …) – oft verliert es das Race und setzt viele Keys; für gezielte Änderungen lieber winzige params-Dateien nutzen.
- `freeze=1` friert den Quellframe ein → **A/B-Screenshots vergleichbar** (danach `freeze=0`!).
- Nutzlast-Dateien: `E:\pxplay\o3d\live\` (Shots, Crops, `pxtime.txt`-Kopien); Testskripte `C:\Users\Tt89\AppData\Local\Temp\opencode\*.py` (u. a. `test_6705.py`, `measure_detail.py`, `push_flowoff.py`, `test_depth_ab.py`, `patch_noblit.py`, `patch_tdet2.py`, `test_detailmax.py`).

## 5) Diagnose-Dateien auf dem Gerät (`Documents/`)
- `pxtime.txt` (Hot-Code, alle 2 s async): fps, frame gap avg/max, late>22ms, GPU avg/max (Ring letzte 240 Frames), gpu>25ms/240, >33ms, cpu ms.
- `pxdiag.txt` (nur bei Änderung): `up=… tenBit=… lin=… fmt=… sw=… sh=… out=… eager=… easuPipe=…` (fmt 115 = RGBA16F; up 3 = MetalFX Spatial).
- `perf.json`: wird von der **Alt-Binary** geschrieben → Hot-Felder (rP95, stage2Ms, …) sind 0; `videoRx`-Zähler eingefroren. Nicht als Messquelle für den Hot-Pfad nutzen. `px.sentAxes`/`sentButtons` (Input) landen in UserDefaults des Hot-Code-Inputs (in `perf.json` der Alt-Binary ggf. sichtbar).
- `pxfs.txt`, `pxhot.txt`, `o3d_lib_error.txt`.

## 6) Offene Punkte (Priorität)
1. **Linkszieh-Bug (nur App, nicht Bluetooth):** `ios/Pylux/Services/StreamInput.swift` (Swift → Full-Build nötig). Verdacht: „breiter, stabiler Restabgleich (bias bis 0,22)" (6263) – Variablen `restMin/restMax/restSum/restCount`, Logik ab ~Z. 787–860 (Fenster `restCount`, Span-Prüfung, gelernter Bias). Wenn beim Linkslenken ein kurzes ruhiges Fenster als „Rest" gilt, wird eine links ausgelenkte Position als Nullpunkt gelernt → danach zieht es stark nach links. Fix: Bias nur in Neutralzone (|x|,|y| nahe Deadzone, langes stabiles Fenster) oder für linken Stick deaktivieren; außerdem `applyMotion` (Z. 654) und die `stickCentre`-Lernung (Z. 56–69, einmalig) prüfen. Diagnose: `px.sentAxes` (alle 60 Input-Ticks in UserDefaults, Z. 678–684) – steht `left_x` beim Ziehen ≠ 0 → Input-Pfad; steht 0 → Spiel/Stream.
2. **GPU-Drift 21→31 ms:** `pxtime.txt` über Minuten sammeln (auch bei Stand vs. Fahrt), prüfen ob Thermik (iPad) oder ein Pass; falls dauerhaft > 28 ms: teuersten Post-Pass finden (z. B. `px.perfPassSplit`/`g_pc`-Ringe oder eigene Zeitstempel), Kosten senken (Pässe fusionieren/Dispatch-Tuning) – **nichts abschalten**.
3. **Kanten/Detail weiter:** billiger Kanten-/Detail-Zusatz im bereits vorhandenen Pass `px_o3d_tdet` (1 Pass im Budget): z. B. datenabhängiger Clamp (nur wo Struktur stabil & rauschfrei, statt fix ±0,025) und/oder kantenrichtungs-basierte Stabilisierung über die History (kein SMAA). SMAA/EASU/Temporal-Scaler sind auf diesem Gerät gemessen zu teuer bzw. zu weich.
4. **3D-Tiefe:** AO (6707) ist sichtbar; weitere Tiefe nur über echte Funktionen (z. B. Kontaktschatten/Occlusion stärker koppeln, Tiefen-EMA-Qualität), nicht über wirkungslose Parameter (`nrmLight` bringt nichts).

## 7) Fallstricke
- Kein periodisches File-I/O im Renderpfad (0,4-s-Write verursachte Ruckler) – Diag nur bei Änderung + async.
- `flowAA=1` nie angelassen (teuer). `tempScaler`, `easu`, `smaa` aus lassen (gemessen schlechter/teurer).
- Nach jedem Install: Tap nicht vergessen, sonst kein Bild/keine Messwerte. `pxdiag/pxtime` aktualisieren nur bei laufendem Stream.
- `detailEn=0` bei Detail-Tests nicht vergessen zurückzusetzen; Clamp ±0,025 ist im Kernel hart kodiert (`p0.y`), `k = 0.20*detailAmt`.
- E:-Platte: vor jedem Build `E:\pxplay\o3d\live\shot_*.png` löschen (Build scheitert sonst mit „No space left on device"); `E:\pxplay\iosBuilds` + `E:\pxplay\iosBuilds\work` (VideoDecoderHot.m) belegen Platz.
- `pr.run` ist langsam (5–20 s) → Skripte mit wenigen Calls schreiben; Ausgaben mit `$env:PYTHONIOENCODING='utf-8'`.

## 8) ChatGPT-Tab
- Tool: `tools.browser.*` aus Code-Mode; Tab-ID per `tools.browser.tabs.list()` holen. Der alte Chat „Layer-Pop Diagnose (1)" hat kein Kontextfenster mehr; daraus wurde per „Neuer Chat" der Chat **„Layer-Pop Diagnose (2)"** (chatgpt.com/c/6b36ba9a-6f10-83ed-94f9-2dad48e9bc04). Dort weiterfragen (kurz, mit Messwerten + Fragen), Antwort per `evaluate`: `document.body.innerText.lastIndexOf('ChatGPT hat gesagt:')`.
- Sein Plan (zuletzt): erst messen, dann teure Speicherbewegungen entfernen (Detail-Blit weg – erledigt 6705), Threadgroups 16×16 vs 32×8 messen, SMAA nur als A/B mit Gate (gemessen zu teuer), temporales Luma-Detail (umgesetzt 6706 mit alpha 0,55). Gates: stabile 30 fps, keine systematischen Gaps, GPU im Budget; Qualität nur per eingefrorenem A/B + echtem Gameplay.

## 9) Dateien (Kurzliste)
- `E:\pxplay\work\pn_clean\ios\Pylux\Bridge\VideoDecoder.m` – Render-Pipeline, O3D, Parser, Diag, Input-Deadzone-Keys.
- `E:\pxplay\o3d\o3d.metal` + `reembed.py` + `sync_msl_dump.py` – O3D/Detail-Shader (`px_o3d_detail`, `px_o3d_tdet`, `px_o3d_gtao`, `px_o3d_static`).
- `E:\pxplay\work\pn_clean\ios\hotpatch\hot_ios.py` – Build/Sign/Install.
- `E:\pxplay\work\pn_clean\ios\Pylux\Services\StreamInput.swift` – Controller-/Stick-Logik (Linkszieh-Bug).
- `E:\pxplay\sr001\pn_remote.py`, `E:\pxplay\sr001\params_l3d_preset.txt`; `E:\pxplay\o3d\o3d_ctl.py`.
- `E:\pxplay\iosBuilds\PlayNation-hot-signed.ipa`, `libpxhot.dylib`, `work\VideoDecoderHot.m`.
- `E:\pxplay\o3d\live\` – Shots/Crops/Beweise (u. a. `shot_tdet.png`, `shot_6705.png`, `cmp_dm15_20.png`, `cmp_depth_AB.png`, `cmp_nrm_AB.png`).
- `C:\Users\Tt89\AppData\Local\Temp\opencode\` – Testskripte (s. §4).
