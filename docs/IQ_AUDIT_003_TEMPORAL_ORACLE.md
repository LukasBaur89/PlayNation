# IQ-AUDIT-003: Temporal Oracle & Optical-Flow Reconstruction (offline)

Stand: 24.12.2026. Read-only/offline auf dem PC (WSL Ubuntu-A64, GTX 1060 6 GB); **keine App-/Runtime-/Build-Aenderung, 6573 unveraendert aktiv**. Ergebnisse: `out/quality_audit/iq003/temporal_oracle.json`, `out/quality_audit/iq003/temporal_flow.json`; Rohdaten `F:\a64data\iq003\temporal*.json`; Skripte `tools/IQAudit/iq003_temporal.py`, `iq003_temporal_refine.py`.

## 1. Fragestellung (ChatGPT-Freigabe IQ-AUDIT-003)

Bevor irgendein temporales KI-Modell (z. B. BasicVSR++-artig) trainiert wird, muss die **Temporal-Oracle-Messung** zeigen, ob ueberhaupt ein verwertbarer zeitlicher Informationsgewinn existiert:
- 9 LIVE-HDR-Clips, je 12 Frames bei 30 fps; bewertet werden die mittleren 8 Frames (t = 2..9), also 72 Frames.
- Eingang: degradiertes 1080p-Luma (4K -> 1080p Lanczos, x265 Main10 ~12,9 Mbit/s, 11,5-14,2 Mbit/s; Details `degradation_profile.json`).
- Ziel: Display-Referenz 2732x1537 (4K -> 2732x1537 Lanczos).
- Basis: Spatial-/Lanczos-3-Upscale des degradierten 1080p-Frames auf 2732x1537 (identisch zur Referenz-Pipeline; starke klassische Spatial-Basis). Bicubic/Bilinear nur als Zusatzreferenz.

## 2. Motion- und Fusionsdesign

- **Motion:** dichtes Block-Matching in 3 Stufen (1/4-Aufloesung ±6 px = ±24 px Vollaufloesung, 1/2-Aufloesung ±2 px, Vollaufloesung ±1 px; 4x4-Bloecke, SAD, 5x5 Glaettung). Flow (dy,dx) ist so definiert, dass `warp(src, flow) ≈ dst`.
- **Oracle-Flow:** Flow zwischen **sauberen** 1080p-Referenzframes (`clean[t]`, `clean[t+k]`) — die bestmoegliche, "bekannte" Bewegung; damit werden die **degradierten** Nachbarframes `dec[t+k]` in Frame t gewarpt. Fuer k=±2 per Flow-Komposition.
- **Flow-Variante (praktisch):** identischer Estimator, aber auf den **degradierten** Frames `dec` selbst (so wuerde es live laufen).
- **Fusion:** 5-Fenster (t-2..t+2), gewichteter Mittelwert im 1080p-Raum mit Reliabilitaet `w = exp(-(smooth5x5(|warped-center|)/sigma)^2)`; sigma 0.02 (17,5 Codes) und 0.04 (35 Codes) im Hauptlauf. Danach Lanczos-3-Upscale auf 2732x1537.
- **Konservative Verfeinerung:** zusaetzlich nur t±1, alpha-Cap 0,25/0,5, sigma 0,005/0,01/0,02 (sehr strenge Reliabilitaet), um zu pruefen, ob kleines, risikoarmes Blending einen kleinen Gewinn liefert.
- **Metriken:** PSNR/MAE gegen 2732x1537-Referenz; HF-Fehler (RMS > 0,5 cyc/1080p-Pixel) relativ zur Lanczos-Basis; Gradienten-Energie relativ zum Ziel; Halo-P95 (Ueberschwinger ueber lokales 7x7-Ziel-Min/Max); Flicker-Fehler gegen Ziel-Differenz aufeinanderfolgender Frames.

Flow-Warp-Fehler (MAE in Codes, 1080p) auf den degradierten Frames: Oracle-Flow vs. Flow aus degradierten Frames — nahezu identisch (Flow-Schaetzung auf `dec` passt sogar minimal besser zu `dec`); d. h. die Oracle-Bewegung ist nicht durch Flow-Fehler limitiert:

| Clip | warp(dec) mit Oracle-Flow | warp(dec) mit Dec-Flow | warp(clean) mit Oracle-Flow |
|---|---:|---:|---:|
| Bonfire | 33,7 | 32,3 | 33,7 |
| Chasing4 | 6,3 | 5,7 | 6,3 |
| CourtYard | 4,9 | 2,2 | 4,9 |
| Daylight1 | 6,2 | 5,7 | 6,2 |
| firework | 20,2 | 12,5 | 20,2 |
| Flowers | 3,9 | 3,4 | 3,9 |
| football1 | 3,4 | 1,6 | 3,4 |
| Furniture | 16,9 | 15,3 | 16,9 |
| Porsche | 2,9 | 2,1 | 2,9 |

## 3. Ergebnis Hauptlauf (5-Fenster, sigma 0.02/0.04)

Lanczos-Basis Mean PSNR: **42,643 dB**. Alle Zeitgewinne sind **negativ** (Ausnahme: firework +0,022 dB mit oracle sigma 0.02):

| Clip | Lanczos PSNR | Oracle σ0.02 Δ dB | Oracle σ0.04 Δ dB | Flow σ0.02 Δ dB | Flow σ0.04 Δ dB | Flicker Oracle Ratio | HF-Fehler Ratio Oracle σ0.04 / Lanczos |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bonfire | 45,872 | −1,427 | −4,465 | −1,464 | −4,465 | 1,745 | 0,991 |
| Chasing4 | 39,756 | −0,881 | −1,544 | −0,944 | −1,597 | 1,136 | 1,008 |
| CourtYard | 35,828 | −0,062 | −0,138 | −0,048 | −0,103 | 0,955 | 1,007 |
| Daylight1 | 46,862 | −1,853 | −3,897 | −2,096 | −4,046 | 1,431 | 0,909 |
| firework | 32,939 | +0,022 | −0,305 | −0,012 | −0,349 | 1,005 | 1,013 |
| Flowers | 44,585 | −0,596 | −1,101 | −0,952 | −1,399 | 1,000 | 0,993 |
| football1 | 44,472 | −0,418 | −0,620 | −0,374 | −0,535 | 1,009 | 1,003 |
| Furniture | 45,004 | −1,010 | −2,477 | −1,072 | −2,505 | 1,417 | 0,991 |
| Porsche | 48,471 | −1,605 | −2,289 | −1,652 | −2,299 | 1,128 | 1,039 |
| **Mean Δ** | | **−0,870** | **−1,871** | **−0,957** | **−1,922** | **1,203** (Oracle) / **1,223** (Flow) | 0,996 (Mean HF Ratio) |

- Gradienten-Energie der Fusion liegt im Mittel bei 0,668 (Oracle σ0.02) bzw. 0,651 (σ0.04) relativ zum Ziel (Lanczos ~0,74) → Fusion macht weicher, nicht detailreicher.
- Halo-P95 steigt bei σ0.04 (Mittel 0,55 vs. Lanczos ~0,12; Bonfire 3,0, Furniture 1,39) → zusaetzlich Ghosting/Ueberschwinger.
- Flow-Variante ist minimal schlechter als Oracle (Mittel −0,087 dB bei σ0.02, −0,051 dB bei σ0.04); Flicker Ratio 1,22 (schlechter als Basis). **Optical Flow approximiert das Oracle, aber das Oracle selbst ist bereits negativ.**

## 4. Konservative Verfeinerung (t±1, kleiner Alpha-Cap, strenge Reliabilitaet)

Hier wird nur wenig und nur bei sehr kleiner Warp-Differenz gemischt. Ergebnis: **alle 9 Clips werden leicht positiv, aber winzig** (beste Konfiguration pro Clip ist ein optimistischer Upper Bound, da sie auf denselben Testdaten gewaehlt wurde):

| Clip | Bester Oracle-Config | Oracle Δ dB | Bester Flow-Config | Flow Δ dB |
|---|---|---:|---|---:|
| Bonfire | oracle_s0.005_cap0.5 | +0,096 | flow_s0.005_cap0.5 | +0,062 |
| Chasing4 | oracle_s0.005_cap0.25 | +0,005 | flow_s0.005_cap0.25 | −0,003 |
| CourtYard | oracle_s0.01_cap0.5 | +0,019 | flow_s0.01_cap0.5 | +0,014 |
| Daylight1 | oracle_s0.01_cap0.25 | +0,111 | flow_s0.005_cap0.5 | +0,039 |
| firework | oracle_s0.02_cap0.25 | +0,062 | flow_s0.02_cap0.25 | +0,044 |
| Flowers | oracle_s0.01_cap0.5 | **+0,207** | flow_s0.005_cap0.5 | +0,067 |
| football1 | oracle_s0.005_cap0.25 | +0,026 | flow_s0.005_cap0.25 | +0,010 |
| Furniture | oracle_s0.005_cap0.5 | +0,102 | flow_s0.005_cap0.5 | +0,048 |
| Porsche | oracle_s0.005_cap0.25 | +0,091 | flow_s0.005_cap0.25 | +0,030 |
| **Mean / Max** | | **+0,080 / +0,207** | | **+0,034 / +0,067** |

- **Nur 1 von 9 Clips** (Flowers) erreicht mit dem besten Oracle eine Verbesserung ≥ +0,20 dB; der mittlere optimistische Oracle-Gewinn ist +0,080 dB, der praktische Flow-Gewinn +0,034 dB (Flow − Oracle im Mittel −0,045 dB).
- Feste, nicht pro Clip gewaehlte Konfigurationen: bester Oracle-Fixwert `oracle_s0.005_cap0.5` = **+0,065 dB** im Mittel (min +0,001, max +0,171), HF-Fehler-Ratio im Mittel 0,9963 (**−0,37 %**); bester Flow-Fixwert `flow_s0.005_cap0.25` = **+0,027 dB** (max +0,059).
- HF-Fehler sinkt selbst im besten Fixwert nur um **0,37 %** (Gate fordert ≥ 10 %); Halo/Flicker-Verbesserung nicht nachweisbar.

## 5. Interpretation (warum kein Oracle-Vorteil)

1. **Kein Subpixel-Dithering in der Quelle:** Die 30 fps sind echte zeitliche Abtastungen einer 4K-Quelle, die bereits per Lanczos auf 1080p bandbegrenzt wurde. Benachbarte Frames liefern keine komplementären Subpixel-Hochfrequenzproben, die die 1080p-Nyquist-Grenze ueberschreiten.
2. **Bewegung + Okklusion + Rauschen:** Bei 30 fps und realen Szenen (Feuer, Wasser, Blaetter, schnelle Kamera) dominiert Okklusion/Motion-Blur; selbst mit sauberem Oracle-Flow erzeugt Warping Geister/Weichheit. Wo Bewegung klein ist (Flowers, Porsche, Furniture, Daylight1), sind die Oracle-Gewinne am groessten, aber selbst dort nur +0,09 bis +0,21 dB — und Flow-basiert nur +0,03 bis +0,07 dB.
3. **Kompressionsartefakte sind nicht temporaer unkorreliert genug:** Die x265-Artefakte sind teils bewegt mit dem Inhalt (Blocking wandert mit), sodass Mittelung sie nicht zuverlaessig entfernt, sondern Details mitglättet.
4. **Die Information fuer die 1,42x-Detailrekonstruktion liegt räumlich, nicht zeitlich:** Der HF-Fehler der Lanczos-Basis (Mean 4,82 Codes RMS > 0,5 cyc/1080p-px) wird durch temporale Fusion nicht adressiert.

## 6. Entscheidung (Temporal-Branch)

- **Temporal-Oracle: NO-GO.** Der Oracle-Vorteil ist nicht "ausreichend groß": Mean best-per-clip +0,080 dB (optimistisch, in-sample Config-Wahl), fixe Konfiguration +0,065 dB, HF-Fehler-Reduktion < 0,4 %; praktischer Optical Flow +0,034 dB. Gefordertes Ziel war ≥ +0,20 dB Mean plus relevanter HF-Gewinn; nur 1/9 Clips erreicht +0,20 dB ueberhaupt.
- **Optical Flow: NO-GO** (liegt zwar nahe am Oracle, aber beide negativ/marginal).
- **Kein temporales KI-Training (BasicVSR++-artig) auf dieser Datenbasis.** Der Zweig entfaellt zunaechst, wie von ChatGPT vorgegeben ("Wenn der Temporal-Oracle keinen Vorteil zeigt, entfaellt dieser Zweig zunaechst").
- **6573 bleibt unveraendert aktiv; kein Build, keine Runtime-Aenderung.**

Crops 1:1 (Ziel | Lanczos | Oracle σ0.04 | Flow σ0.04), Frame 6: `F:\a64data\iq003\temporal_<Clip>_f6_crop.png`.
