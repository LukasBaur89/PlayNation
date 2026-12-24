# IQ-AUDIT-010: Temporal-Kadenz- und Detailstabilitäts-Audit (CoreDevice-Displaystreams A/B/C)

Stand: 24.12.2026. Offline, read-only Auswertung von RTP/HEVC-Rohdaten. **6573 unverändert aktiv; kein Build, keine Installation, keine Swift-/Metal-/CoreML-Änderung, kein Training, keine Filter-/Optical-Flow-Experimente, keine neuen KI-Modelle.** Die gezielten Zusatzclips D–F wurden nach ChatGPT-Entscheidung **übersprungen**; es wurden **keine On-Screen-Controls aktiviert und keine Preferences geändert**. Alle Messwerte sind **`display_capture_domain`**: Sie beschreiben, was in der iPad-Displaystream-Aufnahme ankommt (inkl. Display-/HEVC-Capture-Kette ~5,2–5,3 Mbit/s), **nicht** den isolierten 6573-GPU-Output.

Artefakte: `out/quality_audit/iq010/{cadence_analysis,frame_duplicate_analysis,roi_detail_stability,temporal_flicker,motion_analysis,scene_comparison,go_no_go}.json`. Datengrundlage: depacketisierte `*_clean.hevc` + Original-`.rtp` (24-kHz-RTP-Uhr) der drei IQ-009-Clips A/B/C; MP4s nur zur Sichtkontrolle, nicht als Messquelle. MP4/HEVC wurden nicht neu skaliert, nicht interpoliert, kein Optical Flow als Ground Truth.

## 1. Material und Methode

| Clip | Szene | Frames / Dauer | RTP-fps | Aktive Fläche |
|---|---|---:|---:|---|
| A | Tag, Park/Palmen/Gras, gehende Kamera | 1186 / 19,94175 s | 59,423 | 2736×1539 |
| B | Tag, Stadtstraße, Verkehr + HUD „EINBRECHEN“ 7,54–16,32 s | 1186 / 19,94175 s | 59,423 | 2736×1539 |
| C | Tag, TIDEMARK-Architektur/Gehweg, nahezu statisch | 1193 / 19,95017 s | 59,749 | 2736×1539 |

- **Kadenz:** RTP-Timestamps (24 kHz) je Access Unit gegen tatsächliche Bilddifferenz; 342×192-Grausthumbs des aktiven Bilds klassifizieren Übergänge: **low <0,35 Codes** (Wiederholung/geringe Änderung), **mid 0,35–1,0**, **high >1,0** (klare neue Bildinformation). Zusätzlich volle Auflösung: mittlere absolute Grauwertdifferenz aufeinanderfolgender Frames (2736×1539).
- **ROIs (aufrechte aktive Koordinaten xyxy):** A `vegetation_grass` (1500,850,2600,1400), `vegetation_palms` (1300,80,2400,520), `path_distant` (0,500,900,760); B `road_surface` (1300,650,2650,1250), `building_facade` (850,0,2500,420), `vehicle_body` (0,560,900,1000), `hud_prompt` (260,1170,760,1320); C `building_facade` (0,80,1000,520), `vegetation_shrubs` (1700,330,2650,1050), `sidewalk_pavement` (100,950,1300,1500).
- **Detailmetriken pro Frame/ROI:** Gradient mean `0,5*(mean|dx|+mean|dy|)`; Laplacian `L=4c-oben-unten-links-rechts`, Detailenergie `mean(L²)`, `|L|` mean, Kantendichte `|L|>8`; `lap_change=mean|L_t−L_{t−1}|`; ROI-Framedifferenz `mean|r_t−r_{t−1}|`. Per-Frame-Reihen stehen in `roi_detail_stability.json`.
- **Pixel-Temporalität:** Subsample 2×2 pro ROI; Pixel-Temporal-Std über alle Frames, mittlere |Frame-Differenz| pro Pixel; Trennung niedrigste/höchste Temporal-Std-Quartile. Luma-Flicker: Hochpass = Frame-Luma minus zentriertem 11-Frame-Mittel.

## 2. A – Bildkadenz, Wiederholungen und RTP-Timing (`cadence_analysis.json`, `frame_duplicate_analysis.json`)

| Metrik | A | B | C |
|---|---:|---:|---:|
| Übergänge (Frames−1) | 1185 | 1185 | 1192 |
| low <0,35 Codes | **586 (49,45 %)** | **752 (63,46 %)** | **1122 (94,13 %)** |
| mid 0,35–1,0 | 2 (0,17 %) | 16 (1,35 %) | 58 (4,86 %) |
| high >1,0 Codes | **597 (50,38 %)** | **417 (35,19 %)** | **12 (1,01 %)** |
| Inhalts-Updates ≥0,35 / s | **30,04** | 21,71 | 3,51 |
| Klare Änderungen >1,0 / s | **29,94** | 20,91 | 0,60 |
| Unique-fps bei Schwelle 0,35 | **30,09** | 21,76 | 3,56 |
| Unique-fps bei Schwelle 0,15 | 34,60 | 27,68 | 18,35 |
| Even/Odd-Mittel der Diff-Codes | 4,456 / 6,876 | 2,513 / 3,203 | 0,209 / 0,031 |
| Autokorrelation Lag1 / Lag2 | **−0,814 / +0,971** | −0,307 / +0,957 | −0,361 / +0,985 |
| Dominante Periode | **2,01 Frames** | 2,00 Frames | 2,00 Frames |
| Alternation benachbarter Übergangsklassen | **98,9 %** | 71,4 % | 11,7 % |
| Runs low (Wiederholung): max Länge / Anzahl | 1 / 586 | 170 / 423 | 829 / 70 |

**Bildkadenz-Befund:**
- **A = ~30-fps-Inhalt in einem 59,42-fps-Stream.** 586 von 1185 Übergängen sind nahezu identische Wiederholungen (49,45 %), 597 klare neue Bilder; fast jede zweite Transition ist eine Wiederholung (Alternation 98,9 %, Periode 2,01 Frames). 30,09 unique fps bei Schwelle 0,35; 29,94 klare neue Bilder/s. Das ist kein 60-fps-Neudatengewinn.
- **B = gemischt.** Gesamt 63,46 % low/Repeat; die ersten 5 s verhalten sich wie A (49,2 % low, 50,5 % high), danach statischer (5–10 s 63,6 % low, 10–15 s 81,1 %, 15–20 s 59,9 %). Unique 21,76 fps im Mittel. Periode-2-Autokorrelation bleibt stark.
- **C = nahezu statisch.** 94,13 % low (<0,35 Codes), mittlere Framedifferenz 0,12 Codes; alle 12 >1,0-Übergänge liegen in den ersten 5 s, danach 99,3–100 % low; 829er-Run. Die 30-fps-Parität (Even/Odd 0,21 vs 0,03 Codes) ist sub-Code-Mikrofluktuation, keine nutzbare neue Detailinformation.

**RTP-Timestamps vs. Inhalt (separat geprüft):**

| Metrik | A | B | C |
|---|---:|---:|---:|
| RTP-Gap-Events >1,5× Median (>600 Ticks / >25 ms) | 8 | 8 | 4 |
| Fehlende nominale 60-Hz-Slots daraus (erstes Intervall + mid-clip) | **10** (3 + 7) | **10** (2 + 8) | **5** (2 + 3) |
| Anteil an ~1198 Nominalslots | 0,84 % | 0,84 % | 0,42 % |
| Zusätzliche 25-ms-Intervalle (600 Ticks, unter Gap-Schwelle) | 3 | 3 | 0 |
| Gap-Events auf high/mid/low-Übergängen | **7 / 0 / 1** | **7 / 0 / 1** | **0 / 1 / 3** |
| low-Übergänge mit normalem 400-Tick-Intervall | 99,66 % | 99,73 % | 99,73 % |
| high-Übergänge mit Gap-Intervall | 1,17 % | 1,68 % | 0,00 % |

- Keine RTP-Sequenzlücken; dekodierte Frames = RTP-AUs (1186/1186/1193), 0 Decoderfehler (vgl. IQ-009). Die Gap-Slots sind Capture-Clock-Skips, **kein** Paket-/AU-Verlust.
- **Capture-Jitter ≠ Wiederholungsmuster:** A/B/C haben 586/752/1122 low-Übergänge, aber nur 8/8/4 Timestamp-Gaps. In A/B liegen 7 von 8 Gaps auf high-Change-Übergängen (nicht auf Wiederholungen); C hat gar keine Gaps auf high-Übergängen. Die 25-ms-Intervalle sind selten (3/3/0). Die 2-Frame-Wiederholungen lassen sich damit **nicht** durch RTP-Timestamp-Jitter erklären.
- Bei A gibt es 13 direkt aufeinanderfolgende Change-Paare (CC; meist an Gap-/Phasenwechselstellen); ein scheinbarer 5er-Change-Run enthält 2 mid-Werte knapp über 0,35 (0,36–0,37), also keine 5 echten 60-fps-Neubilder. Bei B entstehen die langen low-Runs in statischen Passagen.

**Volle Auflösung (2736×1539) – Wiederholungsrest vs. neue Bilder:**

| Clip | Full-res-Diff low-Klasse mean / P95 / max (Codes) | Diff high-Klasse mean | Verhältnis low/high |
|---|---:|---:|---:|
| A | **0,119** / 0,451 / 0,695 | **16,708** | **0,0071** |
| B | **0,113** / 0,392 / 0,857 | **11,258** | **0,0100** |
| C | **0,189** / 0,489 / 0,667 | **1,366** | **0,1381** |

A/B-Wiederholungspaare sind auf Pixelebene nahezu identisch (≈0,11–0,12 Codes, 1/100 der Änderungsdifferenz); sie liefern keine neue Bildinformation. C ist so statisch, dass selbst die wenigen „high“-Ereignisse nur 1,37 Codes Differenz haben.

## 3. B – Räumliche Detailstabilität pro ROI (`roi_detail_stability.json`)

**Begriffspräzisierung (ChatGPT-Korrektur):** Die folgenden `lap_change`-/Gradienten-Änderungen sind **`motion_conditioned_detail_change`** – gemessene Änderung unter Kamera-/Objektbewegung und bei neuen Bildinhalten. Ein hohes high/low-Verhältnis zeigt, dass neue Frames das Bild ändern und Wiederholungen keine Details hinzufügen; es beweist **nicht**, dass stabile Details durch Bewegung instabil werden oder flackern. **`temporal_detail_instability`** (echter Detailverlust/-flimmern gleichbleibender Strukturen nach Bewegungsberücksichtigung) ist für die bewegten Szenen A/B **nicht nachgewiesen (`NOT_ESTABLISHED`)**. Statische C-Bereiche und HUD-Fixphasen liefern niedrige Restaktivität, beweisen aber nicht die Stabilität jedes lokalen Details.

| Clip / ROI | Gradient mean ± Std | Detailenergie mean(L²) ± Std | `lap_change` low → high (Verhältnis) | Pixel-Temporal-Std P50 |
|---|---:|---:|---:|---:|
| A `vegetation_grass` | 5,333 ± 0,625 | 114,47 ± 20,84 | 0,215 → 6,780 (31,5×) | 32,27 |
| A `vegetation_palms` | 3,892 ± 1,982 | 142,21 ± 74,19 | 0,153 → 5,156 (33,7×) | 63,09 |
| A `path_distant` | 4,981 ± 0,675 | 162,01 ± 44,46 | 0,228 → 6,314 (27,7×) | 42,63 |
| B `road_surface` | 2,179 ± 0,587 | 38,38 ± 18,38 | 0,107 → 2,585 (24,1×) | 29,76 |
| B `building_facade` | 5,029 ± 0,521 | 207,84 ± 57,65 | 0,218 → 6,230 (28,5×) | 35,02 |
| B `vehicle_body` | 1,999 ± 0,600 | 58,99 ± 25,28 | 0,116 → 2,708 (23,3×) | 36,84 |
| B `hud_prompt` | 2,912 ± 1,431 | 196,43 ± 194,16 | 0,113 → 3,544 (31,2×) | 42,09 |
| C `building_facade` | 2,886 ± 0,035 | 140,03 ± 5,86 | 0,092 → 0,245 (2,65×) | 1,16 |
| C `vegetation_shrubs` | 6,890 ± 0,098 | **484,58 ± 30,67** | 1,293 → 2,210 (1,71×) | 4,89 |
| C `sidewalk_pavement` | 1,138 ± 0,019 | 21,74 ± 1,31 | 0,218 → 0,211 (0,97×) | 0,91 |

- **Höchste Detailenergie:** C-Sträucher (484,6), B-Fassade (207,8), B-HUD-ROI (196,4), A-Pfad (162,0), A-Palmen (142,2), C-Fassade (140,0), A-Gras (114,5); niedriger: B-Fahrzeug (59,0), B-Straße (38,4), C-Gehweg (21,7). Die ROI-Werte sind szenen-/texturabhängig, keine Qualitätsrangfolge der GPU.
- **Wiederholungen vs. neue Bilder:** In allen bewegten A/B-ROIs ist `lap_change` auf high-Change-Frames 23–34× größer als auf low-Übergängen; Detailenergie selbst bleibt im Mittel ähnlich (z. B. A-Gras 114,4 vs 114,7; B-Fassade 178,5 vs 224,2; B-Straße 30,0 vs 42,9), d. h. neue Frames ändern die Feinstruktur, wiederholte Frames liefern praktisch keinen Detailzuwachs. In C ist `lap_change` durchweg klein (0,09–1,29 je nach ROI/Klasse); C-Sträucher haben trotz Statik die höchste räumliche Detailenergie, C-Gehweg die niedrigste.
- **Bewegungsempfindlichkeit (bewegungskonditioniert):** A-Palmen (Detailenergie Std 74,2; Gradient 3,89 ± 1,98) und A-Gras (Std 20,8) schwanken bei Kamerafahrt stark; B-Fassade (Std 57,7) und B-Straße (Std 18,4) ebenfalls während Bewegung; C-Fassade (Std 5,9) und C-Gehweg (Std 1,3) bleiben fast konstant. Diese Änderungen sind **motion_conditioned_detail_change**; ein Nachweis für **temporal_detail_instability** gleichbleibender Strukturen nach Bewegungskompensation liegt für A/B nicht vor. Per-Frame-Reihen aller ROIs in `roi_detail_stability.json` (`interpretation_guard`, `motion_conditioned_detail_change`, `temporal_detail_instability`).

## 4. C – Temporale Stabilität, Flicker, Kantenfluktuation (`temporal_flicker.json`)

| Clip | Globales Luma mean ± Std | Luma min–max | Hochpass 11f Std / P95 / max (Codes) | Mittlere Luma-Framedifferenz |
|---|---:|---:|---:|---:|
| A | 104,70 ± 9,14 | 93,58–129,38 | **0,136** / 0,281 / 0,720 | 0,132 |
| B | 98,77 ± 4,44 | 87,50–108,11 | **0,130** / 0,264 / 0,881 | 0,070 |
| C | 123,99 ± 0,40 | 122,40–124,67 | **0,013** / 0,028 / 0,116 | 0,0065 |

- **Kein nennenswertes Luma-Flickern:** Hochpass-Std 0,013–0,136 Codes (deutlich unter 1 Code), auch die mittleren Luma-Framedifferenzen sind klein (0,007–0,132). Helligkeitsschwankungen sind Szenen-/Bewegungsinhalt, kein periodisches Capture-Flackern.
- **Statische vs. bewegte Pixel:** In A/B haben praktisch alle ROI-Pixel hohe Temporal-Std (P50 29,8–63,1 Codes; Anteil <1 Code = 0 %), weil die Kamera fährt bzw. Objekte sich bewegen. In C: Fassade 38,7 % der Pixel <1 Code Temporal-Std (P50 1,16), Gehweg 55,1 % (P50 0,91), Sträucher 27,3 % (P50 4,89, bewegt durch feine Mikro-/Umgebungsänderung). Niedrigste Quartile in C: mittlere Pixel-Framedifferenz 0,0055–0,0118 Codes, höchste Quartile 0,14–1,52 Codes.
- **Kantenfluktuation (bewegungskonditioniert):** `lap_change` low-Klasse (Wiederholungen) liegt in A/B bei 0,11–0,23 Codes, high-Klasse bei 2,6–6,8 Codes; in C bei 0,09–1,29 (low) vs 0,21–2,38 (high). Wiederholte Frames erzeugen kaum Kantenfluktuation; neue Frames ändern Kanten deutlich – das ist erwartete Szenen-/Bewegungsänderung, kein Beweis für Detailinstabilität. Der C-Strauch-ROI hat mit 1,29 Codes low-Lap-Change die höchste residuale Mikrofluktuation der statischen Szene (feine Blattstruktur), C-Gehweg 0,22. In `temporal_flicker.json` sind `global_luma_flicker` (niedrig) und `local_detail_flicker_or_loss` (`NOT_ESTABLISHED` für A/B) getrennt ausgewiesen.
- **HUD-Stabilität (nur B, ROI `hud_prompt`):** In den Fixphasen mit stillem Prompt (8,0–11,5 s und 13,3–16,0 s): Gradient mean **4,25 ± 0,30** (P5/P95 3,86/4,64), `lap_change` mean **0,265** (P95 1,00), Luma mean 69,43 ± 1,62. Außerhalb des HUD (0,5–6,5 s und 17,2–19,5 s): Gradient 2,27 ± 1,21, `lap_change` 1,69 (P95 6,04), Luma 88,65 ± 46,58. Die ROI enthält Hintergrund; die Fixphasen zeigen dennoch niedrige Kantenfluktuation und stabile Lesbarkeit (IQ-009: 1:1 lesbar).

## 5. D – Bewegung, Detailverlust und Einordnung (`motion_analysis.json`, `scene_comparison.json`, `go_no_go.json`)

| Clip | Kamera-Shift 1080p-px/Frame mean/P95 | Kamera-Speed | Objekt-Residual mean | ROI-Framedifferenz low → high (Beispiel) | Cuts |
|---|---:|---:|---:|---:|---:|
| A | 2,06 / 11,09 | **122,7 px/s** | 3,29 Codes | Gras 0,128 → 18,57 (144,7×) | 0 |
| B | 2,46 / 10,98 | **146,3 px/s** | 1,74 Codes | Fassade 0,101 → 15,36 (151,8×) | 0 |
| C | 0,02 / 0,11 | **1,3 px/s** | 0,11 Codes | Sträucher 0,588 → 1,117 (1,90×) | 0 |

- **Bewegte Szenen (A/B):** Bei jedem echten neuen Frame ändern sich ROI-Detail und -Gradient stark; identische Wiederholungspaare ändern sich kaum (A/B low-ROI-Diff 0,06–0,13 Codes vs high 6,2–18,6 Codes). Die Detailenergie fällt über Bewegungssegmente teils ab (z. B. B-Straße low-Phase 42,9 vs high 30,0; C unverändert), d. h. Bewegungsunschärfe plus HEVC-Capture-Reduktion wirken in bewegten Frames, aber der dominante Effekt für „neue Information“ bleibt die 30-fps-Paarkadenz.
- **Statische Szene (C):** Sehr niedrige Bewegung (1,3 px/s), hohe Detailstabilität, hohe räumliche Detailenergie in Sträuchern/Fassade; keine Hinweise auf systematisches Flimmern oder Kantenflattern.
- **Kann der Displaystream die 30-fps-Wiederholung dem PS5-Decoder zuordnen?** **Nein.** Gemessen ist eindeutig: Der Stream liefert ~30 neue Bilder/s in A (und weniger in B/C) mit exakten Near-Repeats dazwischen. Ob die Paar-Wiederholung bereits aus dem PS5-Spiel/Decoder (z. B. 30-fps-Rendering in 60-Hz-Presentation) oder erst aus der iPad-Display-/Capture-Stufe entsteht, ist mit Displaystream allein **nicht** entscheidbar. Dafür fehlen Originalframes vor der iPad-Stufe (PS5-4K-USB, PC-Remote-Play-Capture oder Pre-MetalFX-Decoderframes). Die RTP-Timestamp-Gaps sind als Ursache ausgeschlossen (zu wenige, überwiegend auf Change-Frames, 0,4–0,8 % vs ~50 % Wiederholungen).

## 6. Antworten auf die drei Entscheidungsfragen

1. **Liefert die aktuelle Ausgabe tatsächlich neue Bildinformation mit ~60 fps?** **Nein.** Der Displaystream taktet nominell mit 59,42/59,42/59,75 fps, liefert aber in A nur **30,04 neue Inhalts-Updates/s** (30,09 unique fps; 49,45 % Wiederholungen; volle Auflösung: 0,119 vs 16,71 Codes), in B gemischt 21,7 Updates/s (erste 5 s wie A, danach statischer) und in C 3,5 Low-Change-Events/s (94,13 % low, nahezu statisch). RTP-Gaps (8/8/4 Events, 10/10/5 Slots) erklären das nicht.
2. **Welche Bildbereiche zeigen bewegungsbedingte Detailänderung – und ist echte zeitliche Detailinstabilität nachgewiesen?** **Motion-conditioned detail change** ist in den bewegten A/B-ROIs am größten: A-Palmen (Gradient 3,89 ± 1,98, Detailenergie 142,2 ± 74,2), A-Gras (114,5 ± 20,8), A-Pfad (162,0 ± 44,5); B-Fassade (207,8 ± 57,7), B-Straße (38,4 ± 18,4), B-HUD-ROI (196,4 ± 194,2; Fixphasen stabil: Gradient 4,25 ± 0,30, `lap_change` 0,265). Das ist erwartete Änderung durch Kamerafahrt/neue Frames und **kein** Nachweis von Detailverlust oder Flimmern bei gleichbleibender Struktur. **`temporal_detail_instability` ist für A/B `NOT_ESTABLISHED`.** Statisch C bleibt niedrig aktiv (Fassade Std 5,9, Gehweg 1,3; 38,7 %/55,1 % der Pixel <1 Code Temporal-Std); C-Sträucher tragen die höchste Detailenergie (484,6 ± 30,7) mit geringer Mikrofluktuation – das belegt Stabilität nur für diese statischen Bereiche, nicht für jedes lokale Detail. Wiederholungsframes liefern praktisch keinen neuen Detailzuwachs.
3. **Ist temporale KI-Rekonstruktion noch eine aussichtsreiche Entwicklungsrichtung?** **Nicht durch diese Daten gestützt; weiter gesperrt.** Etwa die Hälfte (A) bis fast alle (B/C) gelieferten Frames sind Near-Repeats mit vernachlässigbarer neuer Hochfrequenzinformation; ein 60-fps-Temporalmodell kann keine nie gelieferte Information rekonstruieren, und es gibt keine echte 60-fps-Ground-Truth. Zusammen mit IQ-003 (Temporal-Oracle/Flow: +0,08/+0,03 dB, HF-Reduktion <0,4 % → NO-GO) und IQ-004 (Spatial-SR NO-GO) bleibt Temporal-KI-Training **ohne Freigabe**.

## 7. Go/No-Go und Grenzen (`go_no_go.json`)

- **Abgeschlossen:** IQ-AUDIT-010 (`status=COMPLETE`), nur `display_capture_domain`-Forschungsreferenz; `display_capture_temporal_analysis_allowed=true`, `audit_complete=true`.
- **Weiter false:** `production_training_approved`, `model_training_approved`, `build_install_runtime_change_approved`, `new_capture_approved`, `hdr_quality_evaluation_allowed`, `ipad_pipeline_evaluation_allowed`, `sdr_proxy_sr_evaluation_allowed`, `hdr_proxy_sr_evaluation_allowed`.
- **Terminologie-Guard:** `motion_conditioned_detail_change` (gemessen) ≠ `temporal_detail_instability` (für A/B nicht nachgewiesen); Details in `go_no_go.json` (`terminology_correction`), `roi_detail_stability.json` (`interpretation_guard`) und `temporal_flicker.json`.
- **Grenzen:** 8-Bit-HEVC-Displaystream (5,2–5,3 Mbit/s), Farbmetadaten UNKNOWN (`HDR_UNVERIFIED`, `single_side=true`); Detail-/Fluktuationswerte enthalten Display- und Capture-Kompression; keine Zuordnung der 30-fps-Paare zum PS5-Decoder ohne Originalquelle; keine 4K-/HDR-/Pre-MetalFX-Referenz; **0 akzeptierte Paare**.
- **Projektstatus:** 6573 unverändert aktiv (HDR-linear-PQ + MetalFX Spatial + neutraler P010-Store); keine Builds/Installationen/Trainings; D–F übersprungen, keine Preferences/Controls geändert.
