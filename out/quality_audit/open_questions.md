# IQ-AUDIT-001 Open Questions

1. **Temporal-Daten:** Sind die ~30 unique/s tatsaechlich 30 unterschiedliche Spielinhalte (z.B. 30-fps-Spiel mit 60-fps-Duplikatstream)? Sind die 60 dekodierten Frames echte 60 unterschiedliche Bilder mit doppelt gerenderten/identischen Paaren? (uniqProc 29.98 vs decFps 60; Duplikat-Erkennung im Renderer). Klaerung fuer Temporal-Rekonstruktion entscheidend.
2. **Quellencodec/Encodersettings:** Welche realen PS5-Encoder-Parameter (x265-aehnlich? Bitrate-Kappe ~13 Mbps, GOP/B-Frames, Lookahead, SAO/Deblocking) erzeugen den Stream? Fuer synthetische Degradation noetig.
3. **4K-HDMI-Referenz:** Ist ein Capture-Rig (PS5 4K-HDR-HDMI + Remote-Play-Stream synchron) verfuegbar bzw. rechtlich/organisatorisch machbar? Ohne echte Paare bleibt Referenztraining limitiert.
4. **QHDR-Definition:** Was genau soll „QHDR" koennen (lokales Highlight-Management? Display-adaptives HDR? neuer Modus)? Bisher nur Begriff, keine Spezifikation.
5. **MetalFX Temporal auf M1/iPadOS 27:** Ist `MTLFXTemporalScaler` mit geschaetzten Motion-Vektoren/Depth auf M1 nutzbar und stabil (Latenz/Qualitaet)? Frueherer Code A63.0 existiert, wurde aber zugunsten Spatial verlassen – warum genau (Ghosting/Stabilitaet/Kosten)? Braucht Messung, kein Blind-Einsatz.
6. **NIS/SMAA/Deblock/TemporalDenoise/Looks:** Welche dieser Altpfade sind in 6573 wirklich compiled/erreichbar und welche sind Placebo/Tote Pfade? Offline-Reproduktion/Shader-Tests offen.
7. **AI-Modellinferenz M1:** Welche Latenz erreicht ein kleines ESPCN/RFDN-Restaurationsnetz auf ANE/GPU real (FP16, ggf. Tiling)? Alte 28k-CNN C=24 hatte 13,7 ms P50 – Zielgroesse fuer neues Modell?
8. **AI-Daten-/Trainingsbudget:** Welche Rechen-/Zeitressourcen (WSL 7,7 GB RAM/6 GB VRAM, D:/F: Platz) stehen fuer eine neue Trainingsrunde zur Verfuegung; welche Groesse/Dauer ist realistisch?
9. **Display-seitig:** EDR 3,9/16, bright 0,75, Reference Mode notEnabled – beeinflusst Systemmapping/Displayhelligkeit die Himmel-/Highlight-Wahrnehmung messbar? Nur mit echtem HDR-Capture/Messung klaerbar, nicht per Screenshot.
10. **ChatGPT-Freigabegrenzen:** Neues Training/Preview-Build braucht explizite Freigabe (kein blinder Trainingsstart, keine Shipping-Aenderung an 6573).
