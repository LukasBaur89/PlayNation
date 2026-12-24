# IQ-AUDIT-007 / EDGE-001: Forensik der Randabweichungen final16 ↔ P010

Stand: 24.12.2026. Offline, read-only; **keine App-Änderung, kein Build, keine Installation**; 6573 unverändert aktiv. Ergebnis: `out/quality_audit/iq007/edge_forensics.json`; Tool: `tools/quality_capture/edge_forensics.py`.

## Ergebnis

**EDGE-001 ist aufgelöst — kein Export-, Pitch-, Koordinaten- oder Vergleichsskript-Fehler, sondern eine beabsichtigte 12-Pixel-Randüberblendung im Shipping-Store-Kernel von 6573 (Patch 6449).** `final16.raw` ist der Dump **vor** dem Store; `shotY.raw`/`shotC.raw` sind der P010-Output **nach** dem Store. Unser anfängliches Vergleichsmodell in IQ-AUDIT-006 hatte diese Randüberblendung nicht modelliert und deshalb die Randspalten-Differenz fälschlich als offene Auffälligkeit gemeldet.

## 1. Geprüfte Artefakte und Layout

| Prüfung | Ergebnis |
|---|---|
| `final16.raw` Größe/Pitch | 33.592.672 B = 1537 × 21856; Pitch 21856 B = 2732 × 8 B/Px (exakt, kein Padding) |
| `shotY.raw` Größe/Pitch | 8.459.648 B = 1537 × 5504; Pitch 5504 B = 2752 Samples/Zeile; sichtbar 2732 + **20 Samples Zero-Padding rechts**; alle Padding-Werte 0 |
| `shotC.raw` Größe/Pitch | 4.232.576 B = 769 × 5504; Row 2752 Samples = 1366 Cb/Cr-Paare (2732 Samples) + 20 Zero-Padding; alle Padding-Werte 0 |
| Layout | Y linksbündig; Cb/Cr verschränkt (even=Cb, odd=Cr); alternative Offsets 1..20 Samples verschlechtern den Innenvergleich sofort |
| Globale Verschiebung | Shift 0: MAE 0,447 Codes; Shift ±1: 9,18; ±2: 14,65; ±10: 28,9; ±12: 31,0 → keine Verschiebung/Spiegelung |
| Ränder | Abweichung betrifft **nur** x=0..11 und x=2720..2731 (12 px links/rechts), 0,63 % der Pixel; Innenbereich x=16..2715: Y max 2,28 Codes (einfaches Modell) |

## 2. Ursache im Shipping-Code (6573, `VideoDecoder.m`, Patch 6449)

`px_store_p010_neutral` (und die mathematisch identischen Varianten `px_store_p010_neutral_luma`/`_chroma`):

```
if (ip.x >= 12u && ip.x <= size.x - 13u) { rgb = src.read(ip).rgb; }
else {
  int cx6449 = clamp((int)ip.x, 12, (int)size.x - 13);
  float xw6449 = 1.0;
  if (ip.x < 12u) xw6449 = (float)ip.x / 12.0;
  else if (ip.x > size.x - 13u) xw6449 = (float)(size.x - 1u - ip.x) / 12.0;
  rgb = mix(src.read(uint2(cx6449, ip.y)).rgb, src.read(ip).rgb, xw6449);
}
```

- Für **x≥12 und x≤2719** wird direkt gelesen.
- **Links (x=0..11):** `rgb = mix(src[12], src[x], x/12)` → x=0 ist reines `src[12]`, x=11 ist 11/12 `src[12]` + 1/12 `src[11]`.
- **Rechts (x=2720..2731):** `rgb = mix(src[2719], src[x], (2731-x)/12)` → x=2731 ist reines `src[2719]`, x=2720 ist 11/12 `src[2719]` + 1/12 `src[2720]`.
- **Chroma:** 2×2-Mittelung mit `p = (clamp(2x, 12, (W-1)-12), 2y)`; y bleibt ungeklammert, die vier Reads clampen auf [0,H-1] (unterste Zeile repliziert). Das erklärt die kleinen Chroma-Randabweichungen im einfachen Modell.

## 3. Reproduktion gegen die echten Dumps (GTA-6-Fotomodus-Frame)

Exaktes Store-Modell (inkl. 6449-Randblend, PQ-OETF, BT.2020-NCL, Luma-Floor, Chroma-2×2, Clamps) gegen `shotY`/`shotC`:

| Modell | Bereich | MAE | P95 | P99 | Max | >1 Code | >2 Codes |
|---|---|---:|---:|---:|---:|---:|---:|
| **Einfach (ohne Randblend, IQ-006)** | Y gesamt | 0,447 | 0,687 | 1,799 | 352,76 | — | 0,63 % |
| Einfach | Y Ränder x=0..11 & 2720..2731 | 12,700 | 70,694 | 163,919 | 352,76 | 50,9 % | 42,2 % |
| **Exakt (mit 6449)** | **Y gesamt** | **0,291** | **0,661** | **0,771** | **0,929** | **0,0 %** | **0,0 %** |
| **Exakt** | **Y Ränder (12 px)** | **0,288** | **0,667** | **0,799** | **0,914** | **0,0 %** | **0,0 %** |
| **Exakt** | **Cb gesamt** | **0,315** | **0,493** | **0,507** | **0,576** | 0,0 % | 0,0 % |
| **Exakt** | **Cr gesamt** | **0,350** | **0,494** | **0,501** | **0,542** | 0,0 % | 0,0 % |

Zusätzliche Einzelprüfung: `shotY[:,0]` vs. einfaches Modell `[:,12]` MAE ~0,3 Codes; `shotY[:,2731]` vs. Modell `[:,2719]` MAE ~0,26 Codes → bestätigt die Überblendung direkt. Mit dem exakten Modell verschwindet die Randauffälligkeit vollständig auf ≤1 Code (reine Quantisierungsdifferenz).

## 4. Bewertung

- **Kein Shipping-Fehler:** Die Randüberblendung ist absichtlicher Code (6449) im Store; sie betrifft nur die äußersten 12 horizontalen Pixelspalten des P010-Outputs und ist im zentralen Bild wirkungslos.
- **Kein Export-/Dump-/Pitch-Problem:** Größen, Pitches, Zero-Padding und Layout stimmen; `final16.raw` ist korrekt der Pre-Store-Dump (RGBA16F linear), `shotY/C` der Post-Store-P010-Output.
- **Vergleichsskript-Korrektur:** Das IQ-006-Vergleichsskript wurde nicht falsch ausgeführt, sondern nutzte ein vereinfachtes Store-Modell ohne Randblend; die korrekte Modellierung ist in `edge_forensics.py` dokumentiert. Die Aussage aus IQ-006 bleibt inhaltlich gültig (Innenbereich konsistent; Randspalten durch 6449 erklärt), der offene Punkt EDGE-001 ist damit **geschlossen**.
- **Keine App-Änderung erforderlich/angefragt**; 6573 bleibt unverändert aktiv.
