# HANDOFF – IQ-091 PlayNation iPad-Stream (Stand: Build 6709, Branch `iq014-exp1`)

Basis: `docs/HANDOFF_6707.md` (Auftrag, Spielregeln, Build/Install, Push-Race, Dateipfade gelten weiter).
Hier nur, was seit 6707 passiert ist.

## 1) Stand auf dem Gerät (hot-patch 6709 installiert, Stream läuft)

Aktive UserDefaults (neu/geaendert gegenueber 6707):
```
o3d.sharp=0.0  o3d.clarity=0.06  o3d.contrast=0.04  o3d.grade=0.03
o3d.vignette=0.05  o3d.bgDesat=0.08
fsr1Sharpness=0.0  texRCASEdge=0.22  texDetailEdgeScale=0.95
detailAmt=1.5  detailEn=1  freeze=0  perfPassSplit=0
```
Rest wie 6707 (flowAA=0, easu=0, tempScaler=0, smaa=0, o3d.aoNew=1, aoGain=1.5, ssao=0.07,
relief=0.12, popX=6, popY=-2, parallaxGamma=0.75, depthEma=0.5, o3d.static=1, o3d.combo=1 …).

Anlass: Nutzer-Feedback „Bild wirkt sehr hart, kantig, nicht freundlich; leichte 3D-Effekte waeren cool;
Texturstaerke ist ok, soll nicht weicher werden."
→ Kanten/Schaerfe-Stapel zurueckgenommen (o3d.sharp 0.22→0, clarity 0.12→0.06, contrast 0.08→0.04,
grade 0.06→0.03, vignette 0.07→0.05, bgDesat 0.14→0.08, RCAS-Edge-Schaerfung 0.10→0.22,
Detail-Edge-Scale 1.10→0.95). Texturdetail (detailAmt 1.5, tdet, HP-Detail) unangetastet.
Beweis: eingefrorenes A/B/C (hart vs weich) in `E:\pxplay\o3d\live\shot_B_hard.png`, `shot_C_soft.png`;
1:1-Crops `cmp_car.jpg`, `cmp_ui.jpg`, `cmp_center.jpg` (weich = weniger harte Kanten, Text bleibt lesbar/scharf).
Screenshots 6709/6710: `shot_6709.png` (Strasse), `shot_6710.png` (Graffiti-Wand), Crops `c6710_*.jpg` — keine Halos/Doppelkanten.

## 2) Code-Aenderungen

### VideoDecoder.m + o3d.metal (hot, committet `01abf44a`)
- **Diagnose 6708**: `px.perfPassSplit=1` (Parser-Key ergaenzt) splittet die Frame-CB an 12 Stellen in
  Einzel-CBs und schreibt Phasen-GPU-Zeiten (GPUEndTime-GPUStartTime) an `pxtime.txt` an:
  `ph=…` (altes 8-Phasen-Schema, ph[3]=Spatial+tdet, ph[4]=Gate, ph[7]=Store) und
  `dso=0..11` (dso0 YUV/Clean, dso1 Tiefen-Pipeline, dso3 O3D-Prep, dso6 BG-Down/Push-Pull/JFA/Mean,
  dso7 o3dBg, dso4 Vert+Mesh, dso2 Static-Look, dso5 HP-Map+Detail/RCAS), `phm` = Phase-Maske.
  Achtung: Split-Mode verteuert das Bild (~0.5–1 ms pro CB-Grenze) — nur fuer Shares, nicht fuer Absolutmessungen.
  **`px.echo=<nonce>`**: Hot-Parser schreibt `PARSE echo=<nonce>` in `pxfs.txt` → verifizierter Push
  (ersetzt das unzuverlaessige `PARSE detailEn`-Muster; Helper `C:\Users\Tt89\AppData\Local\Temp\opencode\pxlib.py`:
  `push_verified([...], tag)` wiederholt bis der Nonce in pxfs.txt steht).
- **JFA 6709**: Jump-Liste 10→6 (`{32,16,8,4,2,1}`) in beiden JFA-Schleifen (Warp-Pfad + Platten-Pfad).
  Grund: `px.o3d.fsFillMax` ist auf ≤32 (960er-Pixel) begrenzt, `jfa_fill` verwirft Seeds mit dist>32 →
  Jumps 512/256/128/64 waren wirkungslos. Visuell identisch, 4 Passes weniger.
- **tdet v2 (6709)** in `o3d.metal` (`px_o3d_tdet`), weiter 1 Pass:
  - `ys` = ein Bilinear-Sample bei +(0.7,0.7)px statt 4 Diagonal-Taps (identische Gewichte 0.09/0.21/0.21/0.49)
    → 6 statt 9 Samples/Pixel.
  - History RG32F → **RG16F** (halbe Bandbreite; D/Y in half ausreichend).
  - Kantengewichteter Achsentiefpass (Luma-Bilateral σ=0.030) → kein Ueberspreizen ueber starke Kanten.
  - Weiche Gates: Luma-Gate als smoothstep(thr*0.6, thr*2.2), Vorzeichen-Kohaerenz stetig.
  - Kantengerichtete Stabilisierung: an Kanten (edgeAmt) History-Nachbarn entlang der KANTENTANGENTE
    mit gleichem Vorzeichen mitteln (0.35*wn) → ruhigere Kanten, kein Querverwischen.
  - Datenabhaengige Delta-Grenze: `lim = maxD*(1-0.40*edgeAmt)`, zusaetzlich `min(lim, max(0.0045, 0.55*Luma-Range))`
    → weniger Overshoot an Kanten, Rauschbremse in Flaechen, normale Textur weiter bis maxD.
- `msl_dump.metal` per `sync_msl_dump.py` nachgezogen.

### StreamInput.swift (Swift → braucht FULL BUILD, committet `3f8a411e`, NICHT auf dem Gerät!)
- **Linkszieh-Fix**: Restabgleich lief bisher, wenn die ROHE Auslenkung < 0.22 war (`mag = max|raw|`),
  45 Polls stabil. Poll ist 120 Hz → 0.375 s; ein leicht links gehaltener Stick (0.20–0.22) oder ein
  ruhiges Fenster beim Linkslenken galt als „Rest" und wanderte mit 5 %/Fenster ins Zentrum (bis 0.22).
- Jetzt: Restabgleich nur, wenn die ABWEICHUNG vom gelernten Zentrum auf allen 4 Achsen < 0.06 ist,
  Fenster ≥ 1.2 s zeitlich stabil (span < 0.02, bei Verletzung Neustart), Schritt 5 %, hart begrenzt auf
  ±0.05 um `stickCentreBase` (beim Laden/Lernen gesetzt; kein Aufschaukeln).
- Erstlernung: `nearRest` roh < 0.12 auf allen 4 Achsen (vorher 0.35) und ≥ 1.2 s stabil (vorher 45 Polls).
- `px.sentAxes` / `stick.json` bleiben als Diagnose. Full-Build-Wege (GitHub-Runner) siehe HANDOFF_6707 §3;
  Runner-Lage am 31.12. abends: 0 self-hosted, macos-Dispatches haengen → Full-Build offen.

## 3) Messungen (pxtime.txt)
- **Drift 21→31 ms ist Thermik** (ProcessInfo.thermalState = 2/serious, Akku laedt 80 %):
  direkt nach App-Neustart (Install) GPU 18.7–21.7 ms / 30 fps, innerhalb von 2–4 min Anstieg auf ~30 ms,
  danach langsam weiter (bis ~33 ms in langer Session); fps dann 26–28 (frame = GPU + ~7 ms Overhead).
  Phase-Split zeigt: alle Phasen skalieren ~1.4–1.6× (kein einzelner Pass waechst) → Throttling, kein Leck.
- Frischer Zustand (Split-Mode, inflationaer durch CB-Grenzen), nach 6709:
  YUV/Clean 0.44 · Tiefen-Pipeline 1.95 · O3D-Prep 2.8 · BG-Down/Push-Pull/JFA/Mean 3.9 · o3dBg 1.1 ·
  Vert+Mesh 5.5 · Static-Look 0.9 · **Spatial+tdet 8.3** · Gate 0.6 · Store/Tail 1.1 ms.
  → groesste Posten: Mesh-Warp ~5.5, Spatial+tdet ~8.3, JFA/Pyramide ~3.9.
- Effekt der 6709-Optimierungen: frisch 21.7 → **19.3 ms** (unsplit). Im gedrosselten Zustand bleibt
  gpuAvg ~30–31 ms (Thermik-Decke; das Geraet ist hitzegesaettigt), fps 27–29 — kein messbarer
  Durchsatz-Gewinn im Steady-State, nur im frischen Fenster (dort dauerhaft 30–32 fps).
- Frueher gemessene A/B-Deltas (steady, verrauscht ±1.5 ms): detailEn=0 ≈ −3 ms, cubic=0 ≈ −0.6–1.2 ms,
  aoNew=0 (alte AO) ≈ −1.5 ms.
- Phasen-Hinweis: `ph[5]`/`ph[6]` sind 0, weil die CBs zwischen dem Detail/RCAS-Pass und dem Store leer
  sind (alle Extras aus). Der HP-Map-Build (`px_detailmap`) + fused `px_rcas_detail` liegen im CB, der
  mit `dso5` committet wird; `dso5` kann 0.00 lesen (kein gueltiger Timestamp) — Kosten dieses Blocks
  daher ueber `A/B detailEn bzw. texDetailEdgeScale` oder Gesamt-gpuAvg messen.

## 4) Offene Punkte (Prioritaet)
1. **Full-Build fuer StreamInput.swift** (Linkszieh-Fix liegt nur im Repo). Danach: Stick links langsam
   halten / links lenken und `px.sentAxes` + `stick.json` pruefen (left_x bei Ruhe = 0).
2. **Thermik/fps**: weitere GPU-Einsparungen, damit auch im gedrosselten Zustand (×1.5) 30 fps stehen:
   - Mesh-Warp (~5.5 ms frisch): 1M Dreiecke + Cubic im Fragment. Ideen: Gitter aufloesen (Risiko: 4px-Kanten),
     Cubic nur im Mesh/BG, oder leichtere Warp-Variante. Messen mit `px.o3d.cubic=0/1`.
   - JFA/Pyramide (~3.9 ms): `fsFillMax` ist 32, Fill-Holes sind ~6–8 (960er) → Jumps {16,8,4,2,1} + fsFillMax ≤16
     wuerden 1–2 Passes sparen; Platte/Push-Pull nur bei Bedarf.
   - Detailmap (`px_detailmap`, 5 Taps auf 2732×1537) + `px_rcas_detail` koennten zusammengelegt werden;
     `px_o3d_static` (combo) laeuft auf 1080p, o3d.sharp=0 spart den 4-Tap-CAS-Zweig schon.
3. **Look**: Rueckmeldung des Nutzers zum weichen Profil abwarten. Falls weiter „hart": als naechstes
   `px.tempPiperAmt` (Detail-Zusatz im RCAS-Pass, Default 0.6) senken oder `detailAmt` leicht runter
   (nicht die Textur-Schärfe), `popX/popY` (6/-2) sanfter (z. B. 4/-1.5) — „leichte 3D-Effekte".
4. **Tiefe**: AO ist sichtbar; Kontaktschatten/Cast (contactAmt/castAmt=0) sind aus — opt-in testen.

## 5) Diagnose-Hilfen neu
- `px.perfPassSplit=1 | 0` (nur Diagnose, wieder ausschalten! pxtime `gpuAvg` ist dann nur die letzte CB).
- `px.echo=<token>` → Push-Bestaetigung in `pxfs.txt`.
- Helper: `C:\Users\Tt89\AppData\Local\Temp\opencode\pxlib.py` (`push_verified`, `pull_doc`, `pxtime`),
  `soft_shots.py` (freeze-A/B), `view_shot.py` (Video-Crop/Preview/1:1-Crop-Vergleich), `phase3.py` (Phasen).
- Payload: `E:\pxplay\o3d\live\drift_6709.txt` (Drift-Log 6709), `drift_log.txt` (6707), `shot_*.png`.
