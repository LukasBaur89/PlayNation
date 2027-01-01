# HANDOFF – IQ-091 PlayNation iPad-Stream (Stand: Build 6711, Branch `iq014-exp1`)

Basis: `docs/HANDOFF_6707.md` (Auftrag, Spielregeln, Build/Install, Push-Race, Dateipfade gelten weiter).
Hier nur, was seit 6707 passiert ist.

## 1) Stand auf dem Gerät (hot-patch 6709 installiert, Stream läuft)

Aktive UserDefaults (neu/geaendert gegenueber 6707):
```
o3d.sharp=0.0  o3d.clarity=0.06  o3d.contrast=0.04  o3d.grade=0.03
o3d.vignette=0.05  o3d.bgDesat=0.08
fsr1Sharpness=0.0  texRCASEdge=0.22  texDetailEdgeScale=0.95
detailAmt=1.5  detailEn=1  freeze=0  perfPassSplit=0
o3d.mesh=0   (6710, NEU: leichter 3D-Modus, siehe §1b)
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

## 1b) 6710: leichter 3D-Modus `px.o3d.mesh=0` (committet `c2941995`, auf dem Geraet aktiv)
- Neuer Parser-Key `px.o3d.mesh` (Default 1 = bisher). 0 ueberspringt nur das FG-Mesh-Raster
  (`o3dVert` + Mesh-Render), NICHT den BG-Warp (`o3dBg` verschiebt nahe Tiefen weiter per Pop-Offset)
  und NICHT den combo-Static-Look. Code: `BOOL o3dMeshOn` (bei `o3dMaskFg`), `} else if (o3dMeshOn) {`.
- Messung (steady/gedrosselt, gleiche Szene direkt nacheinander):
  `mesh=1` gpuAvg 30.65 / 29.70 ms, fps 27.7 / 28.5  →  `mesh=0` gpuAvg **22.64 ms, fps 30.1**;
  danach 19.7–20.9 ms / 30.0 fps (weniger Abwaerme → Throttle laesst nach).
  = **−7 bis −8 ms** (groesster Einzelposten war das Mesh-Raster ~5.5 ms frisch, ~8 ms gedrosselt).
- Visuell (eingefrorenes A/B `shot_mesh_on.png` / `shot_mesh_off.png`, Diff `diff_mesh.jpg`):
  Unterschied nur an Silhouetten (Near-Layer-Versatz etwas anders), 1:1-Crops zeigen keinen Smear/Halo,
  Text auf dem Monitor gleich scharf. Live-Shots mit mesh=0: `shot_6710_mesh0.png`, Crops `cm0_car.jpg`,
  `cm0_bins.jpg`, `cm0_graffiti.jpg` — sauber.
- Zurueck auf den vollen Mesh-Pfad: `px.o3d.mesh=1` pushen (oder Default im Code aendern).
- Idee fuer spaeter: den BG-Warp (nur 1.1 ms) um eine echte 2-Layer-Kante (Near-Maske) ergaenzen,
  falls an bewegten Silhouetten doch Smear auffaellt.

## 1c) 6711: Artefakt von `o3d.mesh=0` behoben — „Objekte mit unsichtbarem Rand ausgeschnitten" (committet `55b68ae4`, auf dem Geraet)
- Ursache: `px_o3d_bg` ersetzt Pixel, deren QUELLposition `dbg.g` (Near-Maske) traegt, durch die Fill-Platte
  (`mq>0` → `mix(cs, cf, mq)`). Das ist fuer den 2-Layer-Pfad gedacht (BG wird ausgeschnitten, FG-Mesh/FastSAM
  legt das Objekt darueber). Mit `mesh=0` fehlte die FG-Schicht → um jedes nahe Objekt blieb ein ~6–12 px
  breiter Cutout-Rand (Fill/Platte) stehen = „unsichtbarer Rand, der das Objekt ausschneidet".
- Fix: Fill/Cutout nur noch, wenn danach eine FG-Schicht gezeichnet wird:
  `o3dBg1[3] = (o3dFillOn && (o3dMaskFg || o3dMeshOn)) ? 1.0 : 0.0;` (fillOn=0 → `mq=0` → `col=cs`).
  Zusaetzlich wird die ganze Fill-Kette (BG-Down, Push-Pull-Pyramide, JFA, Mean) uebersprungen, wenn
  `!(o3dMaskFg || o3dMeshOn)` (Guard um den Block) — das sind die ~4–6 ms, die 6710 noch unnötig liefen.
- Messung nach Install (frisch, mesh=0): **gpuAvg 13.2–13.8 ms / 30.0 fps**; +20 s 14.85 ms; +40 s 15.75 ms / 30.5 fps
  (Drosselung setzt viel spaeter ein, weil ~10 ms weniger Arbeit/Frame). Kontrolle `mesh=1`: 19.47 ms.
- Eingefrorenes A/B `shot_ab_m0.png` (mesh=0, Fix) vs `shot_ab_m1.png`: Diff `diff_ab2.jpg` (mean 1.08, 3.7 % > 6/255,
  nur 1–3-px-Silhouettenlinien; vorher mit Cutout: mean 2.45, 8.4 %). 1:1-Crops `cmp_man2.jpg`, `cmp_gate2.jpg`:
  sauber, kein Rand, kein Smear; `cmp_sign_m0_m1.jpg` (alter Zustand ohne Fix) zeigt den Cutout als Vergleich.
- Frisch-Check nach Install: `px.o3d.mesh` bleibt 0 (UserDefaults), `detailEn=1`, soft-Profil bleibt.

## 1d) 6712: Immersion-Parameter + Stick-Ring-Diagnose
- **WICHTIG ab 6711**: Auf dem Geraet laeuft ein FULL BUILD (Version 6711). `hot_ios.py --install` wuerde wieder
  die alte 6758-Basis (ohne Swift-Fix!) installieren → **ab jetzt nur noch Full Builds** ueber
  `E:\pxplay\sr001\auto_build6711.py <BN>` (dispatcht playnation.yml auf PlayNation; 31.12. Laufzeit ~2.5 min)
  → `C:\Users\Tt89\AppData\Local\Temp\opencode\deploy6712.py <BN>` (zsign+install+launch+tap+Params).
- `px.o3d.radial` (0..0.08, Default 0, Parser-Key): radialer Tiefen-Pop in `px_o3d_bg`. Nahe Tiefenschichten
  (dn ueber `popD0..popD1`) werden um `radial` um einen Punkt (0.5, 0.58) der Bildmitte nach aussen skaliert
  (q = p − radK*popS*(p−ctrR)) → „Dolly hinein", hohe/nahe Strukturen (Gebaeude oben, Baeume, Bordsteine)
  wirken praesenter. Nur im Ein-Schicht-Warp aktiv (`mesh=0` und keine FastSAM-Maske; sonst 0, damit
  BG und FG-Mesh nicht auseinanderlaufen). Default bewusst 0 — per params testen/bewerten.
- **Stick-Ring-Diagnose** (StreamInput.swift): `Documents/stick_ring.txt`, 480 Polls (~4 s @120 Hz),
  alle 0.5 s asynchron geschrieben. Header `t=… seq=… n=… c=lx,ly,rx,ry ready=… ctrl=…`, danach pro Poll
  `rawLx,rawLy,rawRx,rawRy,sentLx,sentLy,sentRx,sentRy` (roh / tatsaechlich gesendet). Damit trennbar:
  roh schon links (GameController/Bluetooth/Hardware) vs. roh neutral aber gesendet links (App-Pfad).
  Watcher: `C:\Users\Tt89\AppData\Local\Temp\opencode\ring_watch.py [n] [iv]` → `stick_ring_full.txt`.
- Befund Watcher 23:42–23:44 (stick.json, 6-s-Raster): rawL springt zwischen exakt (0,0) in Ruhe und
  (−0.25..−0.43, +0.02..+0.23) (23:42:57–23:43:18), rawR in Ruhe exakt (0,0); Zentrum c bleibt ~0.
  Kein Muster, das ein App-seitiges „Haengenbleiben" zeigt — der Ring soll klaeren, was im Moment des
  Ziehens roh ankommt (Verdacht: Rohwert selbst / Hardware-/GameController-Seite, oder Filter-Edge).

### 6712 deployed (31.12. ~23:52, Run 53050667176, sha ea34a3dd → `b6712\PlayNation-6712-signed.ipa`)
- Version 6712 auf dem Geraet, Stream laeuft, Params: soft-Profil + `o3d.mesh=0` + `detailEn=1` + **`o3d.radial=0.025`** +
  **`o3d.haze=0.04`** (Testzustand; `bloom=0`). pxtime: gpuAvg 12.5–12.7 ms / 30 fps.
- `stick_ring.txt` schreibt (481 Zeilen, n=480, seq ~28k, c≈0). Erste Ringe: in Ruhe (Pause-Menue) roh exakt 0;
  Menue-Navigation links (23:55:41, 66 Polls ≈ 0.56 s @ −1.0) → sent −1.0, danach sauber 0. Kein Haenger.
  Ein 4-s-Ring zeigte 23:55:58 rawLx min −0.31 → sentLx min −0.14 (Deadzone 0.20 korrekt).
- Immersion-A/B (freeze, `im_R0/025/045/R025_H04/R025_H04_B06.png`) traf leider das PAUSE-MENUE (weiches Bild) →
  nicht bewertbar. Diff-Staerken: radial 0.025 mean 3.2 (5.4 % >6/255), radial 0.045 mean 4.1 (10.4 %),
  haze 0.04 mean 0.29 (sehr dezent), bloom 0.06 zusaetzlich mean 0.08. **Bewertung im Gameplay steht aus.**
- Ring-Watcher 23:56–00:35 (320 Pulls): **keine Aktivitaet** — 322 von 324 Ringen exakt 0 (Stream stand im
  Pause-Menue), nur 23:55:41/58 (Menue) nicht-null. Der Linkszieh-Vorfall des Nutzers ist damit noch NICHT
  erfasst; `ring_loop.py` laeuft jetzt dauerhaft im Hintergrund und archiviert nur aktive Ringe
  (`stick_ring_events.txt`, Longest-run-Statistik in der Ausgabe). Sobald der Nutzer spielt/den Fehler
  reproduziert: `stick_ring_events.txt` / `stick_ring_full.txt` (23:42–23:44, stick.json) auswerten:
  roh schon links → Quelle GameController/Bluetooth/Hardware; roh 0 aber sent links → App-Pfad (Filter/Merge).
- Verbleibende ToDos: Immersion-A/B im Gameplay (radial 0.025 + haze 0.04 aktuell aktiv, unbewertet),
  links Event-Log des Nutzers auswerten.

### 6713 (01.01.): Nutzer-Feedback „Kanten flimmern; links unten ein kleines Fenster"
- **Fenster unten links = HUD-Rect-Bypass in `px_o3d_bg`.** `hudRectArr[0]` ist immer das HUD-Rechteck
  (0, 0.73, 0.18, 1.0); der BG-Warp schrieb dort ungewarpete Originalpixel hin und kehrte zurueck. Mit
  `mesh=1` deckte das FG-Mesh die Zone zu; mit `mesh=0` + Radial/Pop blieb die Kante zwischen ungewarpetem
  HUD-Kasten und gewarpter Umgebung als Rechteck stehen (besonders an der Letterbox-Kante der Cutscene,
  Screenshot `c_jan1_bl3.jpg`: Rechteck x 0..~490 px, y ~1441..1515).
  Fix: HUD-Bypass nur noch mit FG-Schicht: `hudMaskBg.y = (o3dMaskFg || o3dMeshOn)`; Kernel prueft
  `hudMask.y > 0.5`. Ohne FG-Schicht wird die HUD-Zone genauso gewarpt wie alles andere.
- **Kantenflimmern**: Pop-/Radial-Staerke kam aus rohem `dn` (pro Pixel, pro Frame) — Tiefen-Rauschen an
  Silhouetten liess den Versatz frame-zu-frame springen. Fix: im Ein-Schicht-Warp (`mesh=0`) kommt die
  Staerke jetzt aus der **stabilen Pop-Maske** `px_o3d_pop` (3×3-geglaettete Tiefe, Hysterese, Kanten-Guard;
  existierte seit 6760, lief aber nur mit fastsam/fgBoost). `px.o3d.popStable` (Default 1) → `o3dNeedPopMaps`
  auch ohne fastsam/fgBoost; `popT` als `texture(7)` in `px_o3d_bg`; Flag `hudMask.z`; `popS = popT(uv)` statt
  `smoothstep(popD0,popD1,dn)`; `popOff3 = popXY*popS`, `radOff = (p−ctrR)*radK*popS`. Damit ist der Versatz
  pro Region konstant (nur an Kanten weiche 0/1-Rampe), kein dn-Flackern mehr. Schwelle ueber
  `px.o3d.popLo/popHi` (Default 0.64/0.94 → on ab dn≈0.86) einstellbar.
- **Stick-Ring-Befund 00:47–00:50 (Gameplay, `stick_ring_events.txt`)**: `sent` ist immer exakt die
  Deadzone-Abbildung von `raw` (z. B. rawL −0.50,+0.98 → sentL −0.52,−1.00); bei 00:48:17 hielt der Nutzer
  ~2.6 s links-oben (rawLx −0.50..−0.90) plus rechter Stick — normales Lenken. Kein Abschnitt mit
  „links haengt, Y≈0, konstant" gefunden (`scan_const.py`). Vorfall also noch nicht im Ring; Watcher laeuft.

### 6713 deployed (01.01. ~00:57, Run 53058084376, sha bfac2edb → `b6713\PlayNation-6713-signed.ipa`)
- Version 6713 auf dem Geraet, Stream laeuft; pxtime gpuAvg ~12.7–13.3 ms / 29.6–30 fps.
- Prefs aktiv: soft-Profil, `o3d.mesh=0`, `o3d.radial=0.025`, `o3d.haze=0.04`, `o3d.popStable=True`,
  `o3d.popLo=0.64`, `o3d.popHi=0.94`, `detailEn=1`, `freeze=0`, `perfPassSplit=0`.
- Kontrolle: `shot_6713_live.png` (Spiel: Auto vor Maschendrahtzaun, Palmen, Minimap) + Crop `c_6713_bl.jpg`
  (Minimap-Ecke): kein Rechteck-Seam mehr sichtbar (HUD-Zone wird mitgewarpt). Eingefrorenes A/B
  `ps_on.png` (Maske) vs `ps_off.png` (rohes dn), Diff `d_ps.jpg` (mean 8.3, 20.6 % > 6/255 — Pop-Region
  deutlich anders, Maske wirkt); 1:1 `c_ps_rail.jpg` sauber.
- Offen: Rueckmeldung zum Flimmern (im Standbild nicht messbar; Maske sollte es stark reduzieren, falls
  noch: `o3d.radial` runter auf 0.012–0.015, `o3d.depthEma` 0.5→0.65, `o3d.popLo/Hi` anpassen).

### 6714 (01.01.): Menue-Bewegung + Controller-Aussetzer-Untersuchung
- **Menue bewegt sich staendig** (Nutzer): Diff zweier Menue-Shots (statisches Pause-Bild) zeigt breite Aenderungen
  im unscharfen Hintergrund + an Textkanten (mean 3.5–9, 19–44 % > 6/255). Verdacht: TDP-Tiefe + Perzentil-
  Normalisierung (`stats_stab`) pumpen auf eingefrorenem/unscharfem Material → dn driftet → Pop-Maske/Haze/BG-Tonung/
  Warp wandern. Fix: **Standbild-Erkennung** im Render: 48×27-Y-Raster, mittlere |ΔY| zwischen Folge-Frames
  (10-bit auf 0..1 normiert), `frameStatic = md < 0.0012`; nach ≥ 8 identischen Frames (~0.27 s) `o3dHoldDepth6714 = YES`
  → `o3dNewDepth = ((dpCopied||tdpRan) && !hold)` → keine Tiefen-Updates mehr (EMA/prep/pop/idx/gain/gtao/lumblur
  uebersprungen), O3D-Texturen bleiben stehen → Menue steht still. `pxtime` hat jetzt `hold=N` (Standbild-Zaehler).
  Bewegung → hold 0 → alles laeuft sofort weiter.
- **Controller hat „nicht reagiert"** (Nutzer, ~01:01): Ring 01:01:04/01:01:11 zeigt: raw folgt sauber,
  `sent` = Deadzone(raw) die ganze Zeit (Laufen mit Y=+1.00, Kamera mit rechtem Stick; Release bei 01:01:12.5,
  danach 0). `ctrl=1` durchgehend. Scan aller Event-Ringe (`scan_frozen_nz.py`): keine langen eingefrorenen
  Rohwerte mitten in Bewegung (nur Limit-Werte ±1.0 und Ruhe), kein `raw>0.25 & sent≈0`. Rings sind 4-s-Fenster
  mit ~2-s-Luecken → ein Aussetzer im Luecken-Intervall waere unsichtbar. Zusaetzlich laeuft jetzt `ptime_loop.py`
  (pxtime alle ~5 s → `ptime_log.txt`, Alarme bei gapMax>55 / fps<24 / >33ms>5). Erste Werte 01:09: gapMax 69/78 ms
  bei fps 30 (sporadische Frame-Hitches im Stream, evtl. Ursache des „haengt kurz"-Gefuehls).
- Offen: nach 6714 pruefen (Menue still? Screenshots gingen 01:04–01:07 nicht: rc=1, 0 Bytes — Tablet evtl. gesperrt).

### 6714 deployed (01.01. ~01:18, Run 53060103501, sha 2765ee96 → `b6714\PlayNation-6714-signed.ipa`)
- Build lief durch; wait_build-Download war abgebrochen, weil **E: voll lief (0 MB frei)** → `6714.zip` abgeschnitten.
  Aufgeraeumt: `sr001\b67xx`-Altbauten (32 Ordner), `img_*`-Ordner, alte `b6711/6712/6713`-Zips/IPAs, alte
  `iosBuilds\PlayNation-hot-*.ipa`, alte `o3d\live\shot_*.png` → ~1,3 GB frei. Artifact per `fetch_art.py` neu
  geladen, dann zsign/install/tap/Params ueber `deploy6712.py 6714`.
- Version 6714 auf dem Geraet, Stream laeuft: gpuAvg ~13,0–13,3 ms, fps 30 (in Bewegung `hold=0`).
- **Standbild-Test mit `px.freeze=1`**: `hold=373` nach 2 s (Zaehler laeuft) und gpuAvg **10,7 ms** (Tiefen-Pipeline/
  Prep/Pop/Gain/GTAO/LumBlur uebersprungen) → Mechanik funktioniert; `freeze=0` danach zurueckgesetzt (hold=0).
  Menue-Stillstand selbst noch vom Nutzer pruefen lassen (Screenshots gehen wieder; 01:04–01:17 dvt rc=1 vermutlich
  gesperrtes Tablet).
- Achtung bei manuellen Pullen: `pxlib.pull_doc` nutzt `dl_<tag>.txt` — parallele Watcher nutzen `pt` (ptime_loop)
  und `ring` (ring_loop); manuell andere Tags verwenden (sonst WinError 32).
- Watcher laufen: `ring_loop.py` (stick_ring_events.txt), `ptime_loop.py` (ptime_log.txt; Alarme gapMax>55,
  fps<24, >33ms>5). ptime_log 01:14–01:21: gapMax haeufig 55–64 ms (einzelne Frame-Hitches, fps im Mittel 30),
  teils 37–48 ms; Ursache offen (Watcher-AFC-Traffic? App-Ring-Writes 2/s? Stream-Jitter?) — testen indem Watcher
  kurz pausieren und pxtime manuell (eigener Tag!) vergleichen.

### 6715 (01.01. ~01:35): 2D-Menue/Karte wird von der binären Pop-Maske zerschnitten
- Nutzer: „irgendwas stimmt mit dem Bild nicht" (Beispiel: Pause-Map-Menue). Screenshot `shot_check0.png`:
  im linken Menue-Panel (x≈500–580 px) eine diagonale **Schnittkante** quer durch den gewaehlten Balken
  („Lucias Fahrzeug") und die Kartenlinien (Crop `c_map_list.jpg`). Ursache: `px.o3d.popStable` (binaere
  Pop-Maske aus TDP-Fake-Tiefe) — auf 2D-UI liefert der Tiefenschaetzer beliebige Tiefen-Inseln, die
  Maskenkante schneidet mit vollem Pop-/Radial-Versatz hart durchs Menue. Beweis: `px.o3d.popStable=0`
  (weicher dn-Verlauf) → Balken wieder sauber/abgerundet (`c_map_ps0.jpg` vs `c_map_ps1.jpg`),
  Diff `d_ps_menu.jpg` (mean 2.35, 7.3 % > 6).
- Fix 6715: Im Standbild (`o3dHoldDepth6714`, also Menue/Pause/Karte) wird der Tiefen-Warp (Pop + Radial)
  weich auf 0 gefadet: `sWarpScale6715` (−0.06/Frame solange hold, +0.10/Frame beim Weiterbewegen);
  `o3dBg3.xy = popXY*scale`, `o3dBg2.w = radial*scale`. Menue dann ungewarpet (scharf, gerade Kanten);
  in Gameplay (hold=0) volle Wirkung. `pxtime` hat jetzt `ws=…` (1=voll, 0=aus).
- Build 6715 dispatched (auto_build6711.py 6715).

### 6715 deployed (01.01. ~01:35, Run 53062406521, sha 3ab54f44) + Warp vorerst per Params aus
- Version 6715 auf dem Geraet (gpuAvg ~12.5–13.2 ms, 30 fps, `hold=0 ws=1.00` in Bewegung).
- Nutzer-Feedback danach: „(Menue) sah normal aus, aber wenn ich mich bewege im Menue dann wieder so … im Spiel
  sieht man diese komischen Linien oder dass etwas durchs Bild faehrt". → Das sind die harten Kanten der
  **binaeren Pop-Maske** (Versatz springt um bis zu 12–20 px): in Bewegung (hold=0, ws=1) auch im Menue und
  im Gameplay als Linie/Schnitt sichtbar (auf 2D-UI besonders; im Spiel an Masken-Inseln auf Boden/Waenden).
- **Sofortmassnahme (Params, auf dem Geraet aktiv)**: `px.o3d.popX=0`, `px.o3d.popY=0`, `px.o3d.radial=0`
  → kein geometrischer Versatz mehr, Linien/Schnittkanten weg (auch im bewegten Menue; `shot_6715_clean0.png`).
  Aktiv bleiben: Static-Look (grade/contrast/clarity/vignette/temp…), `o3d.haze=0.04`, AO/GTAO, Relief,
  Detail-Pass/tdet, `mesh=0`. → **Immersion ohne Warp**; ein neuer Warp muesste weiche, breite Uebergaenge
  haben (oder ganz andere Technik), nicht binaere Masken.
- **Linkszieh-Ausbrecher im Ring gefunden (Rohdaten!)**: z. B. Ring 01:37:33: `rawLx` springt in EINEM Sample
  von −0.044 auf −0.426 (GameController-Rohwert `leftThumbstick.xAxis.value`), bleibt ~0.3 s bei −0.42…−0.65
  (rawLy wackelt 0.01–0.11), springt dann auf −0.104 → 0.000. Mehrfach 01:34–01:38 (Zielwerte meist ≈ −0.43),
  rechter Stick/andere Achsen unauffaellig; `sent` ist immer Deadzone(raw) → App-Pfad reicht nur durch.
  Controller-Meldungen kommen effektiv mit ~30 Hz (jeder Rohwert ~4 Polls identisch bei 120 Hz Poll).
  → Ursache liegt VOR der App: linker Stick des Controllers (Sensor/Wackler) oder BT/GameController.
  Empfehlung an Nutzer: anderen Controller testen / neu koppeln; wenn nur dieser Controller → Hardware.
  Ein App-Filter kann einen 0.3-s-Rechtecksprung nicht sicher von echtem schnellem Lenken trennen.

### 6716 (01.01. ~02:10): Immersion-Paket ohne geometrischen Warp (nur Params, auf dem Geraet aktiv)
- Nach Warp-aus (popX/popY/radial=0) neue Tiefen-Cues gesetzt und in Gameplay-Shots geprueft
  (`shot_imm_final.png` – Strassenszene mit Van, Truck, Gebaeude, Palme, Baumschatten; sauber, keine Linien):
```
o3d.haze=0.06        Luftperspektive: ferne Tiefe (dn<0.5..0.04) leicht kuehler Dunst + Lift
o3d.bgDim=0.08       Hintergrund (dn<0.55..0.25) leicht abgedunkelt -> FG/BG-Trennung
o3d.bgDesat=0.12     Hintergrund leicht entsaettigt
o3d.bloom=0.05 thr=0.80  dezentes Highlight-Gluehen (Sonne/Lichter)
o3d.contactAmt=0.12  o3d.castAmt=0.06  Kontakt-/Wurfschatten (aus Tiefenkanten, 960er)
o3d.relief=0.15  o3d.aoGain=1.6  o3d.ssao=0.08  Form/AO etwas praesenter
unveraendert: contrast .04 clarity .06 grade .03 vignette .05 temp .04; detailAmt 1.5; popX/PopY/radial 0; mesh 0
```
- GPU-Kosten (Menue-/Gameplay-Messung): Basis 13.1 ms; Kontaktschatten +0.6; Bloom ~1.4; relief/aoGain/ssao
  ~1.7; Paket frisch ~17.3–17.9 ms bei fps 30–34 (Budget 33 ms; Thermik-Drossel kann ~1.4x drauflegen →
  ~24–25 ms, noch im Budget). Falls zu teuer/zu stark: bloom 0.03–0.04, contactAmt 0.08, relief 0.12.
- Naechste Immersion-Ideen (sauber, ohne Linien): Haze/bg-Tonung staerker staffeln; Bloom-Farbe/Schwelle;
  Kontaktschatten-Guete; ggf. weicher Mini-Parallax mit sehr breiter Rampe (nicht binaer!) — nur mit A/B.
- Hinweis: A/B im eingefrorenen Stand (`freeze=1`) testet nur Parameter, die im `px_o3d_static`-Kernel direkt
  gelesen werden (haze/bgDim/bgDesat/ssao); bloom/contact/relief/aoGain werden im tiefen-gebundenen Prep-Block
  gerechnet und sind bei `hold` (Standbild) eingefroren → solche Parameter live testen (freeze=0).

### 6716 (01.01. ~02:3x): Starkes Ton-Paket zurueckgenommen; weicher Tiefen-Warp vorbereitet
- Nutzer auf das starke „Immersion"-Paket (haze .16, bgDim .16, bgDesat .32, bloom .12, contact .25,
  cast .15, relief .24, aoGain 2.0, ssao .12): **„Grauschleier drueber und Nachschatten"** → sofort per Params
  zurueckgenommen: haze/bgDim/bgDesat/bloom/contact/cast = 0, relief .12, aoGain 1.5, ssao .07, Warp 0.
  Lehre: Dunst+Abdunklung = grauer Schleier; Kanten-Schatten haengen nach; starke Tonwerte nie ungeprueft
  aktiv lassen. Und: die **weichen Ton-Cues (Paket 6716-soft) merkt der Nutzer gar nicht** → „Tiefe ohne Warp"
  auf diesem Weg bringt gefuehlt nichts. Sichtbare Tiefe braucht Bewegung/Parallaxe.
- **6716 Code (committet 98d66266, Build laeuft)**: `px.o3d.softWarp` (Default 0) — weicher Tiefen-Warp in
  `px_o3d_bg`: Staerke `popS = smoothstep(popD0, popD1, dnSmooth)`, wobei dnSmooth = 3×3-Mittel von `dbg.b`
  mit Abstand 4 Texeln auf dem 960er-Feld (~8 px @1080p); kein binaerer Masken-Sprung mehr → Versatzfeld
  stetig (keine Schnittlinien), Rauschen ~3× kleiner (weniger Flimmern). Amplitude weiter ueber
  `popX/popY` und `radial`; `hudMask.w` = softWarp-Flag, Pop-Masken-Pass wird dann uebersprungen.
  Im Standbild (hold) fadet `sWarpScale6715` Pop/Radial weiter auf 0 (Menue sauber).
- Naechster Schritt nach Deploy: A/B eingefroren softWarp=0 vs 1 (Amplituden z. B. pop 4/−1.5 + radial .02,
  pop 6/−2 + radial .03; popD1 variieren) → selbst auf Linien/Flimmern pruefen, dann erst aktivieren.
  Alternative saubere „Dolly"-Option: `px.o3d.bgZoom` (1.0–1.1, statischer Zoom um Bildmitte, 0 Linien).

### 6717/6718 (01.01. ~02:50): ChatGPT-Konsultation + weicher Tiefen-Warp (kantenerhaltend) getestet
- ChatGPT (Chat "Layer-Pop Diagnose (2)", mit Nachdenken+Websuche) empfahl: Soft-Warp nur als kleiner
  kontrollierter Test (Pop 1.5 px @1080p, radial 0.3 %, popD0 0.35, popD1 0.80, 3×3-Tiefenglättung
  kantenerhaltend, EMA 0.65–0.75, keine binaere Hysterese; Abbruch bei Linie/UI-Versatz/Nachziehen/verformter
  Kontur; nicht blind auf 6–12 px erhoehen). Favoriten fuer „Drin-Gefuehl": (1) tiefenabhaengige
  Normalenbeleuchtung (aus Tiefengradient, subtiles Licht ueber Fassaden/Stämme/Strassen), (2) gezielte
  Kontakt-AO nur an Beruehrungspunkten (nicht global), (3) richtungsabhaengige lokale Kontrastmodellierung
  (Strasse/Fassade/Vegetation getrennt). Z-Buffer-Mesh derzeit nicht bauen (Tiefe 10–30 Hz, Nachhinken).
- 6717 (`ea84a507`): softWarp-Glaettung bilateral (3×3, 1 Texel, sigma 0.05 auf dn) statt 4-Texel-Box.
- 6718 (`c0ae3caa`): `px.freeze` schaltet den Statik-Hold aus (sonst fadet sWarpScale im Freeze auf 0 →
  Warp-A/B waere wirkungslos). Beide Builds deployed (6718 seit ~02:47).
- **A/B eingefroren, softWarp=1, popD 0.35–0.80, depthEma 0.7** (gleicher Frame, vs. pop=0/radial=0):
  - pop 1.5 px + radial 0.3 %: Diff mean 0.50, 1.2 % > 6/255
  - pop 3.0 px + radial 0.6 %: mean 0.88, 3.3 % > 6
  - pop 6.0 px + radial 1.2 %: mean 1.48, 7.5 % > 6 — 1:1-Crop `cmp_c_w60_water.jpg`: sauber, keine harten
    Linien/Doppelkonturen (weiches Feld). Schriften `w0/w15/w30/w60.png`, Diffs `d_w15/30/60.jpg`.
  - `sw_on` vs `sw_off` (Glaettung an/aus) bei 1.5 px: mean 0.295 (0.53 % > 6) → Glaettung aendert kaum,
    der Versatz selbst ist bei 1.5 px winzig. GPU softWarp: ~14.4–15.2 ms (vs 13.1 ohne) also +1.3 ms.
- **Aktiv auf dem Geraet (Teststufe)**: `softWarp=1, popX=3.5, popY=-1.2, radial=0.007, popD0=0.35, popD1=0.80,
  depthEma=0.70, mesh=0, haze/bgDim/bgDesat/bloom/contact/cast=0, freeze=0`. Rueckfall: softWarp=0 + pop/radial 0.
- Offen: Nutzer-Feedback zu Sichtbarkeit/Flimmern bei 3.5 px; wenn nicht spuerbar → Warp als Hauptweg beenden,
  weiter mit tiefenabhaengiger Normalenbeleuchtung (nrmLight wirkte frueher nicht: Diff 0.04/255 → neu angehen)
  und gezielter Kontakt-AO.

### 6719-Test (01.01. ~03:0x): Tiefen-Normalenbeleuchtung (ChatGPT-Favorit) geprueft
- `nrmLight` (px_o3d_static, aus dbg.b-Gradienten, Licht von oben-links) eingefroren A/B: 0.25@k60 / k150 / k200
  vs 0: Diff mean 0.63 / 0.79 / 0.76 (nur 0.3–0.5 % Pixel > 6/255). Diff-Bild `d_n200.jpg`: Aenderung NUR
  entlang der Silhouetten (Palmwedel, Lampe, Frau, Baumkronen) — die TDP-Tiefe hat kaum Flaechenneigung,
  also Rim-Licht statt plastischer Oberflaechen. 1:1 `c_nrm_palm.jpg`: minimal hellere Wedelraender.
  → bringt das gewuenschte „plastische" nicht; zurueck auf `nrmLight=0, nrmK=60` (Halo-Risiko in dunklen Szenen).
- Stand auf dem Geraet: `softWarp=1, popX=3.5, popY=-1.2, radial=0.007, popD0=0.35, popD1=0.80, depthEma=0.70`,
  `mesh=0`, haze/bgDim/bgDesat/bloom/contact/cast=0, nrmLight=0, relief .12, aoGain 1.5, ssao .07,
  detailEn=1; GPU ~12.5–15 ms, fps 30. Watcher (ring_loop, ptime_loop) nach Server-Neustart wieder aktiv.
- Lehre: Mit der heuristischen TDP-Tiefe (10–30 Hz, grob) sind Parallax-Warp (weich) und Normalenlicht nur
  schwach wirksam; echte „Drin"-Wirkung braucht eine deutlich bessere Tiefenkarte (dichter, 30 Hz, kantenkonsistent)
  oder den Z-Buffer-Mesh-Weg (hohes Risiko). Kontakt-AO aus Tiefenkanten = contact/cast (hatten bei 0.25/0.15
  „Nachschatten" erzeugt) → nur sehr niedrig dosieren oder aus lassen.

### 6719 (01.01. ~03:2x): Soft-Warp-Test negativ → aus; ChatGPT-Plan: zuerst Tiefenkarte verbessern
- Nutzer zu softWarp 3.5px/0.7% live: „nichts sichtbar, ich merke nichts" → Warp aus (softWarp=0, popX/popY/radial=0,
  haze/bgDim/bgDesat/bloom/contact/cast/nrmLight=0) = sauberer Zustand, GPU 13.2 ms / 30 fps.
- ChatGPT (2. Antwort im selben Strang) auf die negativen Messwerte: **kein weiterer Warp, kein Dolly, kein
  Z-Buffer-Mesh**; zuerst eine bessere, zeitlich stabile, kantenkonsistente **Tiefenkarte**:
  1. Depth-Anything-V2-Small nicht auf 30 Hz treiben (Inferenz ~54 ms @518×392); Modell alle 2 echten Quellframes
     (~15 Hz bei 30-fps-Quelle).
  2. Zwischenframes: letzte Tiefenkarte per Optical Flow auf den aktuellen Frame propagieren.
  3. Kantenkorrektur anhand aktueller RGB-Kanten (Tiefe nicht ueber Objektgrenzen mischen).
  4. Confidence: bei grossem Flow-Fehler/Disocclusion/Szenenwechsel propagierte Tiefe lokal verwerfen, auf
     letzte Modellkarte zurueckfallen.
  5. Perzentil-Normalisierung zeitlich stabil halten (nicht pro Inferenz neu).
  6. Erster Schritt: isolierter Depth-Propagation-Test mit 3 Ausgaben: A = Modellkarte (TDP-Ausgabe),
     B = flow-propagierte Karte, C = RGB-kantenkorrigierte Karte; Sequenz mit Auto, Palmen, Fassaden, bewegten
     Objekten; pruefen: Konturen auf Objektkanten? Flaechen stabil? Geister an bewegten Objekten? plausible
     Tiefenverteilung bei Kamerabewegung? Erst wenn C nachweisbar besser als A → neuer 3D-Look-Test.
- Bestand im Code: `ios/Pylux/Services/DepthParallax.swift` (DepthAnythingV2SmallF16.mlmodelc, PXDepthParallax*),
  TDP-/Flow-Pipes in VideoDecoder.m (`tdpVisionFlow`, `_tdFlowPipe`, `_mvEstPipe`, `_depthJbuPipe` …).

### 6719 Depth-Dump-Kontrolle (01.01. ~03:4x)
- `px.o3d.dump=1/2` -> `Documents/o3d_00_depth.jpg` (960x540, RGBA8) gezogen (`E:\pxplay\o3d\live\dl_o3d_00_depth.jpg`):
  Tiefenkarte ist brauchbar: Auto hell/nah, Strasse mit Verlauf, Baeume/Masten, Personen; keine offensichtlichen
  Loecher. Zwei Folge-Depth-Frames (`o3d_00/01_depth.jpg`, Diff `d_depth01.jpg`, mean 13.0): Aenderungen folgen
  den bewegten Silhouetten (kohaerente Verschiebung, kein Rauschmuster erkennbar) — TDP laeuft also plausibel.
- Bestand: TDP implementiert ChatGPTs Vorschlag bereits (DepthAnythingV2SmallF16 Keyframes ~15 Hz ueber
  PXDepthParallaxSubmitV2/jobID, Block-/Vision-Flow 30 Hz, `_confTex`, `_cutTex`, `tEdgeProt`, `tdpPropPipe`
  518x392, JBU -> `_depthRefinedTex` 960x540). Ein komplettes Depth-Rewrite ist damit nicht der fehlende Baustein;
  die Effekte darauf (weicher Warp 1.5–6 px, nrmLight, contact/cast, haze/bg) sind das Problem: unsichtbar oder
  artefaktbehaftet. Sauberer Endzustand aktiv: Warp aus, haze/bg/bloom/contact/cast/nrmLight 0, Detail-Pass an,
  AO/GTAO 1.5/0.07, GPU ~12.5–13.2 ms, 30 fps. Watcher (ring_loop/ptime_loop) laufen.

### 6719 (01.01.): Zwei-Layer-View-Synthesis (ChatGPT-Plan, Prototyp) implementiert — Build 6719
- Quelle: ChatGPT-Antwort auf die negativen Tests (Nachdenken+Websuche+Deep-Research aktiv, Antwort vom Nutzer zugestellt):
  kein weiterer Einzel-Warp, kein Dolly, kein Mesh; **Zwei-Layer-View-Synthesis**: FG (Auto/Personen/nahe Palmen) eigene
  Tiefenkarte+Alpha, BG eigene Schicht + **temporale BG-Platte** aus letzten 4–8 Frames per Optical Flow reprojiziert
  (BG-Pixel nur geometrisch/photometrisch plausibel uebernehmen, FG darf Platte nicht ueberschreiben), getrennte Warps
  (FG 12 px @1080p, BG 0 px, optional 2 px Gegenversatz), Disocclusion-Maske: erst BG-Platte, nur kleine Restloecher
  max 3–4 px lokal inpainten, Alpha-Kanten nur schmal (nicht ganze Silhouette weichzeichnen). Startwerte FG 12 px,
  max Test 18 px; Abbruch bei Doppelkonturen (Haare/Palmwedel/Auto), Fuellmustern, Nachziehen, instabiler History.
  GPU-Ziel <= 3 ms zusaetzlich; Layer-Trennung/History bei 960x540, Komposition auf Ausgabe. Nicht gleichzeitig
  Materialkontrast/AO aendern; Materialkontrast (kantengebunden, mittleres Luma-Band) erst danach.
- Umsetzung (Default AUS, Params `px.o3d.twoLayer=1`, `px.o3d.lfg` px@1920 Default 12 max 24, `px.o3d.lfillR` max 24):
  - `VideoDecoder.m`: TDP setzt `tdpFlowNew` wenn 30-Hz-Blockflow/Conf/Cut neu; O3D-Block fuehrt `px_bghist_update`
    (vorhandene 960x540-BG-Historie: BG seedet aus src, FG traegt Historie per Flow weiter, Conf/Cut/Depth-Guard) aus
    und uebergibt Platte (`_bghColor*`, `_bghValid*`) + `q0={aktiv, fgShift*ws,0,0}`, `q1={dLo,dHi,fillR,0}` an
    `px_o3d_bg`; FG/BG-Schwelle im bghist-Update auf dn-dLo abgebildet (p0.w=dLo; raw = q05+dLo*(q95-q05), soft 0.12*span)
    damit Platte und Komposition dieselbe FG-Maske nutzen; HUD-Bypass auch im Zwei-Layer; im Standbild Fade ueber ws.
  - `o3d.metal` `px_o3d_bg`: neuer Zweig `q0.x>0.5`: M(q)=smoothstep(dLo,dHi,dnSmooth(q)); verschobene FG-Schicht
    fgColor=src(q-sh), Deckung aFG=M(q-sh); BG-Schicht = src(q) wo Quelle BG, sonst Platte (valid) sonst horizontale
    Restloch-Suche bis fillR; out = mix(bg, fg, aFG). `pxO3dDnSmooth` = bilaterale 3x3-Glaettung wie softWarp.
  - Erwartung/Testplan: live einschalten, freezen A/B `twoLayer=0/1`, Diffs + 1:1-Crops auf Doppelkonturen/Fuellmuster/
    Nachziehen; danach lfg 12 -> 18; Hintergrund-Gegenversatz erst wenn sauber. GPU-Zuwachs messen (pxtime gpuAvg).

### 6719 Ergebnis (01.01. ~13:xx): lokal per Hot-Patch ueber 6718-Basis gebaut (kein GitHub)
- Lokaler Build: `PXHOT_BASE_IPA=E:\pxplay\sr001\b6718\PlayNation-unsigned.ipa python ios/hotpatch/hot_ios.py --install`
  (Basis = 6718-Full-Build ohne GitHub, enthaelt Swift-Fix; „installed version 6758" ist nur die Info.plist-Marketing-Version).
  Achtung: E: war voll (0 MB) → zsign „Archive failed!"; b6713/14/17 + alte o3d\live-Shots geloescht (~930 MB frei).
  Nach Install Start-Tap noetig (`universal-hid-service session` tap 32767 40790, bis pxdiag `up=3`).
- Bug beim ersten Lauf: `o3dTwoLayerOn6719` war mit `_bghFlip` (anfangs NO) gegated → Platte nie aktiv (Diff 0.004). Gefixt.
- **Freeze-A/B (gleicher Frame, zweiLayer 0 vs 1, lfg=12 px @1920)**: Diff mean 4.76/255, 16.2 % Pixel >6,
  1.8 % >60; lfg=18: mean 5.62, 17.7 % >6. 1:1-Crops (Fuss/Rad/Speichen, `c_tl12_foot.jpg`, `c_tl18_foot.jpg`):
  verschobene FG-Schicht sauber (Rad/Fuss/Bein 12 bzw. 18 px nach rechts, keine Doppelkonturen an Speichen/Kante).
  Im Freeze ist die Platte an FG-Pixeln erwartungsgemaess ungueltig → Spaltfuellung = horizontale Restloch-Suche
  (Wiederholspalte bis 12 px) → auf dieser Szene (Beton) unauffaellig; auf texturreichem Hintergrund noch pruefen.
- **Live (twoLayer=1, lfg=12, freeze=0)**: GPU 12.6–12.8 ms (Baseline 11.8–12.0) = **+0.6–0.8 ms**, fps 30,
  gapMax 46–62 ms. Aktuelle Quelle ist statisch (hold>0 → ws fadet auf 0) → Bewegungs-/History-Test (Platte bei
  Kamera-/Objektbewegung, Nachziehen, Fuellmuster) steht noch aus, sobald wieder Bewegung im Stream ist.
- Aktueller Zustand auf dem Geraet: `twoLayer=1, lfg=12, lfillR=12, freeze=0`, sonst sauber (haze/bg/bloom/contact/cast/
  nrmLight=0, softWarp=0, popX/popY/radial=0, mesh=0).

### 6719b (01.01. ~14:0x): Doppelbilder-Fix (schmale FG-Maske 0.72/0.80) + Streifen-Fix (lfillR=0, Spiegel-Fill verworfen)
- Nutzer zu 6719a (popD0/1 = 0.35/0.80 als Maske): „alles was ich sehe sind doppelte texturen überall im ganzen Bild".
  Ursache: breite dn-Rampe 0.35–0.80 → fast die ganze Szene halbtransparenter Blend aus verschobener FG-Kopie und BG
  (Doppelbild). Fix: eigene Maskenschwellen `px.o3d.tlD0/tlD1` Default 0.72/0.80 (schmal, fuer Comp und BG-Platte).
  Freeze-A/B danach: Diff mean 1.97 (vorher 4.76), 10 % >6; 1:1-Crop: Radfahrerin sauber verschoben, aber links am
  Koerper ein 12-px-Streifen mit horizontalen Wiederholspalten (Fallback-Suche).
- Live (Bewegung, hold=0): gleiche Streifen/Ausreisser am linken Rand der Radfahrerin bzw. Mann im Cutscene-Bild —
  BG-Platte an freigelegten Kanten ungueltig (dort war nie BG zu sehen; Flow an bewegten FG-Kanten unzuverlaessig).
  Versuch: gleiches-Pixel-Carry in `px_bghist_update` (p0.w>0.05: Platte unter FG an gleicher Position halten, erst
  dann Flow-Carry) → Platte blieb am Rand trotzdem leer. Versuch Spiegel-Fill → ergab helle ausgefranste
  Himmel/Sand-Kontur („gerissenes Papier") um die Figur → verworfen.
- **Loesung fuer sauberes Bild**: Fallback bei ungueltiger Platte = FG-Stretch (src(q), also alte FG-Kante stehen
  lassen; kein BG-Fill) → `px.o3d.lfillR=0` als Default. Live-Crop Mann (Cutscene): Kontur sauber, kein Halo, keine
  Doppelbilder; nur leichte 12-px-Verbreiterung der Silhouette nach links (kaum sichtbar). A/B live (off/on):
  Mann-Region mean 5.11 (13 % >6), BG-Ecke 0.54/0.000 (nur Meeresbewegung), ganzes Bild mean 1.75, 4.1 % >6.
- GPU live zweiLayer=1 lfg=12 lfillR=0: 13.0–13.5 ms avg, fps 30. Auf dem Geraet aktiv: `twoLayer=1, lfg=12,
  lfillR=0, tlD0=0.72, tlD1=0.80, freeze=0`. (Default lfillR im Parser jetzt 0.)
- Offen: Rueckmeldung Nutzer, ob die 12-px-FG-Verschiebung live als Tiefe wirkt; Plate-Nutzen (echter BG-Fund)
  nur bei Kamera-Pan/History sichtbar; Materialkontrast/AO unveraendert.

### 6719c (01.01. ~16:1x): Zwei-Layer in Bewegung = wieder Doppeltexturen → zurückgenommen; ChatGPT: Ende mit dieser Tiefenkarte
- Nutzer live: „indem die texturen wieder doppelt sind" (mit schmaler Maske 0.72/0.80, lfg=12, lfillR=0). Ursache:
  TDP-Tiefe trennt keine einzelne Vordergrundschicht — in einer Stadt-Szene haben 26 % aller Pixel dn>0.72
  (Gebäude, Bäume, Autos, Personen alle „nah"); 12-px-Versatz erzeugt an jeder dieser Grenzen Doppelkonturen;
  BG-Platte an freigelegten Kanten ungültig/stale. Im Standbild ist der Versatz per Hold-Fade ohnehin 0.
- Alles zurückgenommen: `twoLayer=0, freeze=0`, haze/bg/bloom/contact/cast/nrmLight=0, softWarp=0, popX/Y/radial=0,
  mesh=0 → sauberes Bild, GPU ~11,2 ms, 30 fps (auch der Test-Hintergrund-Job hatte zwischenzeitlich freeze=1
  gesetzt → danach explizit freeze=0 gepusht).
- ChatGPT (Nachdenken+Websuche, Deep-Research-App lieferte in diesem UI leere Antworten): **Nein** — kein weiterer
  Build mit dieser Tiefenkarte; keine weiteren Regler/Lichtmodelle stapeln. Ohne Pixelversatz/zweite Ansicht/
  Kopfbewegung fehlt Parallaxe/Stereoskopie; Helligkeit/Schatten/Kontrast sind schon im Original; ungenaue Tiefe
  kann sie nicht in Oberflächenplastik wandeln (Normalenlicht nur Silhouetten-Rim, Schatten künstlich,
  View-Synthesis = DIBR-Doppelkonturen). Deutlich stärkeres „Drin-Gefühl" bräuchte echte Stereo-Ausgabe,
  verlässliche 3D-Geometrie oder View-Synthesis mit korrekten Objektmasken + Hintergrunddaten.
- Empfehlung: sauberen Bildpfad behalten, 3D-Effekt-Entwicklung mit dieser Tiefenkarte stoppen.

### 6719d/e (01.01. ~17:xx): Schärfe/Detail-Pass wirksam gemacht (Detailband v2)
- Befund: Die bestehenden Regler (`detailAmt`, `fsr1Sharpness`, `texRCASFlat/Edge`) waren praktisch tot — HF (Laplacian-RMS) identisch
  über alle Varianten; Diff mean 0.02–0.05/255; selbst Detail+RCAS komplett aus nur 0.32/255. Ursache: altes Detailband
  (0.7px-Bilinear vs. 1.8px-Achsentiefpass) liefert in Textur fast nur |D|<0.0015 → Gate `w=smoothstep(0.0015,0.018)` schluckt alles;
  RCAS adaptiv (flat 0.80/edge 0.22) und `fsr1Sharpness` wirkt nur im nicht-adaptiven Pfad. MetalFX Temporal (up=4) getestet:
  HF bricht ein (0.042→0.014) = viel zu weich, bestätigt alte Notiz. Bleibt MetalFX Spatial (up=3).
- Neu `px.detBand=1`: Detailband auf 1-px-Skala (Zentrum − bilateraler 3×3-Nachbarschaftsmittel, 8 Taps), sonst gleiche
  History-/Kantenlogik; Limits konfigurierbar `px.detMax` (0.005–0.25), `px.detRngK` (0.05–2.0), `px.detMin` (0–0.08),
  `px.detailAmt` jetzt bis 4.0.
- Messung (freeze, Stadt-Szene, 2732×1537): HF alle 0.0504 (alt) → **0.0577 (+14.5 %)** mit detBand=1, `detailAmt=1.5,
  detMax=0.04, detRngK=0.35, detMin=0.006`; Bauten 0.0395→0.0438, Palmen 0.0459→0.0488, Auto 0.0404→0.0453, Strasse
  0.0228→0.0247. 1.9 % Pixel >6/255 geändert (0.5 % >16). Detail aus: HF 0.0527 (altes Band war sogar leicht weicher als aus).
  Crop Palmen 1:1: sichtbar knackigere Wedel, keine auffälligen Halos. Stärkere Stufen (v2/v3) sättigen (gleiche HF).
  GPU live: 12.4–12.7 ms vs. 11.4–12.1 ms Basis = **+0.5–0.8 ms**, 30 fps, gapMax ~41–45.
- Auf dem Gerät aktiv: `detBand=1, detailAmt=1.5, detMax=0.04, detRngK=0.35, detMin=0.006, tempScaler=0, scalerMode=1,
  detailEn=1, fsr1Sharpness=0, texAdaptiveRCAS=1, texRCASFlat=0.80, texRCASEdge=0.22`; alles andere sauber aus.
- Fallstrick: nach langem `px.freeze=1` blieb der Frame trotz `freeze=0` im laufenden Prozess stehen (Decoder lieferte alte Frames);
  App neu starten + Tap (32767 40790) entsperrt. Nach Freeze-Tests daher immer Live-Check + ggf. Relaunch.

### 6720 (01.01. ~18:xx): Screen-Space-Raytracing-Prototyp (px.o3d.ssrt) — erster Lauf nicht lauffaehig, Default aus
- Code: neuer Kernel `px_o3d_ssrt` (o3d.metal, 1920x1080): 2.5D-Pseudogeometrie aus TDP-dn (z=0.5+(1-dn)*3),
  Normalen aus Tiefen-Nachbarn, Ray-marchte Spiegelung (bis 48 Schritte, Fresnel-Gewicht, Kanten-Fade), Blend
  col*(1-0.35w)+refl*w; Host-Pass im O3D-Pfad nach Warp/Mesh (`_o3dSsrtPipe/_o3dSsrtTex`), Params `px.o3d.ssrt` (0..1),
  `ssrtSteps` (4..48), `ssrtThick` (0.005..0.3), `ssrtDbg` (Diag: R=hit, G=fres, B=kein hit).
- Erster Test (freeze): alle Varianten ssrt=0/0.3/0.6/1.0 bit-identisch → Pass/Hit-Pfad griff nicht (Hit-Bedingung
  zu eng: diff>0 && diff<thick bei dt=0.13; danach gelockert auf Kreuzung diff>0 mit Toleranz thick+dt).
- Zweiter Test: mit ssrt=0.5+Dbg lieferte `dvt screenshot` 0-Byte-Dateien (App weiter am Leben, pushes brauchten
  Retries, pxtime danach normal) → Kernel bei 48 Schritten x 1920x1080 offenbar viel zu teuer/blockierend (oder GPU-
  Timeout). Sofort `ssrt=0` gepusht, sauberer Zustand wieder aktiv (GPU ~8.2 ms idle, Stream live).
- Naechster Ansatz falls weiterverfolgt: halbe Aufloesung (960x540) + 12-16 Schritte + Upsample, oder nur auf
  Boden-/Flaechenmaske; sonst als negativen Prototyp ablegen. Auf dem Geraet ist SSRT aus.

### 6721 (01.01. ~19:xx): WICHTIGE KORREKTUR + Struktur-/Mikrodetail-Pass (DLSS-5-Detail-Look) LÄUFT
- **Diagnose-Fehler aufgeklaert:** Seit dem Edit `detEdgeK` (6719f) fehlte in `px_o3d_tdet` die Deklaration `float lim = ...`
  → Metal-Lib kompilierte nicht mehr (`Documents/o3d_lib_error.txt`: "use of undeclared identifier 'lim'") → ALLE O3D-Pipes
  (inkl. tdet Detail, O3D-Warp, spaeter ssrt) waren nil! Deshalb: HF fiel von 0.05 auf 0.025, GPU 8 statt 12 ms, alle
  ssrt/struct-Tests bit-identisch. Die „SSRT zu teuer / 0-Byte-Screenshots"-Diagnose war FALSCH: 0-Byte kam von **E: voll**
  (7 MB frei, dvt screenshot schreibt lokal!), nicht von der GPU. Fix: `float lim = ...`; Lib meldet jetzt "OK" nach
  `Documents/o3d_lib_error.txt` (Code schreibt OK bei Erfolg). E:\pxplay\o3d\live\*.png geloescht (~1.1 GB frei).
- **Korrektur SSRT:** mit intakter Lib getestet: ssrt=0.3 live → GPU 14.9 ms (+2.8 ms), fps 30, kein Blockieren.
  Visuell noch nicht bewertet; auf dem Geraet aus (`ssrt=0`).
- **Neu 6721 `px_o3d_struct` (Struktur-/Mikrodetail-Pass nach dem TDet-Detail, vor Post):** 3 bilaterale Baender
  (1 px Mikro/Haut/Haare, 2.5 px Struktur/Stoff/Fasern, 6 px lokaler Ton), Halo-Deckel je Band ueber lokale Spanne,
  Aktivierungs-Gate gegen Rauschen in Flaechen, Luma-Ratio-Anwendung (kein Farbshift). Params `px.o3d.struct` (0..1),
  `structG1/G2/G3` (Default 1.0/0.8/0.35). Kein History/Ghosting (Single-Frame, deterministisch).
- **Messung (freeze, Stadt+Charaktere, 2732x1537):**
  - off: HF alle 0.0360 (Bauten 0.0615, Palmen 0.0482, Auto 0.0235, Strasse 0.0278, Himmel 0.0413)
  - struct=0.5: HF 0.0595 (**+65 %**), Diff mean 2.0, 7.7 % >6, 3.1 % >16, Halo-Proxy 3.9 %
  - struct=1.0: HF 0.0766 (**+113 %**), Diff mean 3.7, 13.8 % >6, 6.2 % >16, Halo 8.1 %
  - struct=1.0 G1=1.5/G2=1.1: HF 0.0877 (+143 %), Halo 10.7 % (zu viel)
  - 1:1-Crop Fassade (SALON/PIZZA): Schrift/Fenster/Flaechen deutlich knackiger, keine sichtbaren Halos; Vollbild
    (2 Charaktere + Strasse): Gesichter/Haare/Stoff/Strasse klar praesenter = DLSS-5-Detail-Look, kein Weichzeichnen.
- **GPU live struct=0.7:** 12.1 ms avg / 13.5 max, fps 30, gapMax 37–38 ms → ~+1 ms. Auf dem Geraet aktiv:
  `struct=0.7, structG1=1.0, structG2=0.8, structG3=0.35, detBand=1, detailAmt=1.5, detMax=0.04, detRngK=0.35,
  detMin=0.006, tempScaler=0, scalerMode=1, ssrt=0, twoLayer=0, mesh=0`, Rest sauber aus.
- Lehre: Bei „alle Varianten identisch" immer zuerst `o3d_lib_error.txt` + Plattenplatz pruefen; nicht als „GPU zu
  langsam" oder „Hit-Logik" fehldeuten.

### 6721b: Nutzer-Feedback struct=0.7 → „künstlicher, Kanten stark, vorher besser" → reverted
- struct=0.7 live bewertet: Bild wirkt künstlicher, Kanten zu stark; klasse Filter (Unsharp-artige Luma-Bänder) kann den
  DLSS-5-Look (neuronale Textur-/Mikrodetail-Rekonstruktion) nicht nachahmen, es betont nur Kanten/Kontrast.
  → `px.o3d.struct=0` (Default bleibt aus), `ssrt=0`; Zustand zurück auf vorher: `detBand=1, detailAmt=1.5, detMax=0.04,
  detRngK=0.35, detMin=0.006, Gate-Defaults`, GPU 10.8 ms, 30 fps. Kein weiteres Kanten-/Schärfe-Tuning mit dieser Art Filter.


### 6722 (01.01. ~21:xx): Eigenes Temporal-SR (px_o3d_tsr) implementiert — laeuft, bringt aber (noch) keinen Detailgewinn
- Neuer Kernel px_o3d_tsr (o3d.metal) + Host-Block vor dem Detail-Pass: Halton-Jitter, bikutische Abtastung,
  History-Pingpong (RGBA16F outW x outH), Reprojektion mit TDP-Flow (fl/vec2(259,196)), Jitter-Kompensation,
  Tiefen-Disocclusion (dC > dP + margin), Confidence-Gate, Cut-Gate, 5-Tap-Neighborhood-Clamp mit Gamma, Blend curt/hist.
  Params px.o3d.tsr, 	srAmt (0..0.95), 	srJit (0..0.8), 	srConfMin, 	srDepthMargin, 	srClamp. Default aus.
- Variante A (Sample aus 1080p-Eingang per Catmull-Rom): HF 0.0326 -> 0.0168 (-48 %) selbst bei tsrAmt=0 → MetalFX
  Spatial liefert viel mehr Schärfe als reines Cubic-Upscaling (nicht brauchbar).
- Variante B (MetalFX Spatial schreibt in _o3dTsrSpatial; TSR jittert/akkumuliert darauf und schreibt _texRcas):
  freeze A/B: off HF 0.0324; tsr Amt 0.7/Jit 0.45 -> HF 0.0276 (-14.7 %), Diff mean 0.80, 0.74 % >6;
  Amt 0.85/Jit 0.65 -> 0.0264 (-18.3 %). Live GPU 12.0-12.4 ms (+~1 ms), fps 30, gapMax 37-44 ms.
  → Laeuft technisch sauber, aber auf Standbild/gefrorenem Frame verliert es Schärfe (Akkumulation bereits
  gesharpt er Spatial-Frames bringt kein echtes Detail, verwischt minimal). Auf Bewegung/Kamerafahrt noch nicht
  belastbar geprueft (TDP-Flow nur 33x25-Bloecke -> Ghosting-Risiko). Auf dem Geraet wieder 	sr=0.
- Erkenntnis: Detailgewinn muss VOR/IM Spatial-Sampling entstehen (Subpixel-Phasen des 1080p-Eingangs mit scharfem
  Rekonstruktionsfilter + vertrauenswuerdige Motion), nicht durch Nach-Akkumulation des fertigen Spatial-Bilds.


### 6723: TSR mit Lanczos-2-Rekonstruktion (+ tsrSharp)
- Neuer Helper pxO3dLanczos2 (4-Tap, 4 Bilinear-Fetches) in o3d.metal; TSR sampelt 1080p-Eingang jitterbikubisch jetzt
  per Lanczos2 + zusaetzlicher Schaerfung curC + tsrSharp*(curC-bilinear). Params unveraendert + px.o3d.tsrSharp (0..2).
- Freeze A/B (2751x1537): off (MetalFX Spatial) HF 0.0313; TSR sharp=0.8 → 0.0183 (-42 %); sharp=1.4 → 0.0314 (+0.3 %,
  Diff mean 6.5, 27.8 % >6); sharp=2.0 → 0.0511 (+63 %, 33.3 % >6 — Overshoot/Ringing-Risiko). 1:1-Crop CAFE-Fassade:
  sharp=1.4 gleich scharf wie Spatial, sauber, kein sichtbares Ringing. Live GPU ~11.8 ms (+~0.6), 30 fps.
- Auf dem Geraet aktuell tsr=0 (noch kein Bewegungstest; History/Flow bei Bewegung + Ghosting noch offen).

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
- 6710 mit `px.o3d.mesh=0`: steady gpuAvg **22.6 ms, fps 30.1** (nach 1–2 min 19.7–20.9 ms / 30.0 fps);
  damit ist die „Zeitlupe" im gedrosselten Zustand weg. Mesh=0 ist der neue aktive Zustand auf dem Geraet.
- Frueher gemessene A/B-Deltas (steady, verrauscht ±1.5 ms): detailEn=0 ≈ −3 ms, cubic=0 ≈ −0.6–1.2 ms,
  aoNew=0 (alte AO) ≈ −1.5 ms.
- Phasen-Hinweis: `ph[5]`/`ph[6]` sind 0, weil die CBs zwischen dem Detail/RCAS-Pass und dem Store leer
  sind (alle Extras aus). Der HP-Map-Build (`px_detailmap`) + fused `px_rcas_detail` liegen im CB, der
  mit `dso5` committet wird; `dso5` kann 0.00 lesen (kein gueltiger Timestamp) — Kosten dieses Blocks
  daher ueber `A/B detailEn bzw. texDetailEdgeScale` oder Gesamt-gpuAvg messen.

## 4) Offene Punkte (Prioritaet)
1. **Full-Build 6711 ist deployed** (31.12. 23:38): GitHub-Run 53048983232 (sha 55b68ae4) → success; IPA
   `E:\pxplay\sr001\b6711\PlayNation-6711-signed.ipa` (zsign), `install_streaming`, Version **6711** auf dem
   Geraet, Stream laeuft. Params per echo-verifiziertem Push gesetzt (soft-Profil, `o3d.mesh=0`, `detailEn=1`,
   `freeze=0`, `perfPassSplit=0`). pxtime direkt danach: **gpuAvg 12.8–13.1 ms, gpuMax ~15 ms, fps 33–36**
   (Stream liefert hier ~34–36 fps), `o3d_lib_error.txt` leer. `stick.json`: Zentrum c ≈ (±1e-4, ry −0.005),
   `ready=true`. Shots: `shot_6711b.png` (Hot 6711b), `shot_6711_full.png` (Full Build).
   Der Full Build enthaelt den Linkszieh-Fix (Swift `3f8a411e`) + alle VideoDecoder-Aenderungen bis 55b68ae4;
   der kleine NaN-Guard `8bcd470a` (px_o3d_bg Fill-Sampling nur bei fillOn) ist gepusht, aber nicht im
   6711-IPA (naechster Full Build hat ihn; auf dem Geraet unkritisch, da getestet).
   → **Nutzer-Test**: links lenken/halten, dann `stick.json`/`px.sentAxes` pruefen (Ruhe → left_x 0, Zentrum
   bleibt stabil; restCount-Fenster 1.2 s in echter Neutralzone ±0.06).
2. **Thermik/fps**: mit `px.o3d.mesh=0` (6710) im gedrosselten Zustand bei 30 fps erledigt (s. §1b).
   Optional weitere Einsparungen (Reserve, falls noetig):
   - BG-Warp um Near-Mask-Kante ergaenzen (falls an bewegten Silhouetten mit mesh=0 Smear auffaellt;
     dann `px.o3d.mesh=1` als Rueckfall).
   - JFA/Pyramide (~3.9 ms): `fsFillMax` ist 32, Fill-Holes sind ~6–8 (960er) → Jumps {16,8,4,2,1} + fsFillMax ≤16
     wuerden 1–2 Passes sparen; Platte/Push-Pull nur bei Bedarf.
   - `px_o3d_lumblur` (7×7 = 49 Samples auf 480×270) und GTAO (17 Reads, 0.5MP) sind kleine Posten.
   - Detailmap (`px_detailmap`, 5 Taps auf 2732×1537) + `px_rcas_detail` koennten zusammengelegt werden.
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
