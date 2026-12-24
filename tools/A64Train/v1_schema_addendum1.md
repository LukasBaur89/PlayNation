# A64.7d Schema-Addendum 1 – Output-Shape und Maskenformel (Commit, keine stille Änderung)

Ergänzt `tools/A64Train/v1_data_profile.json` (v1.0-frozen) ohne dessen Werte zu ändern.

## Output-Schema
- Raw-Head: `[1,5,540,960]` float16:
  - Kanäle 0–3: **Delta-Logits** `delta`
  - Kanal 4: **eine gemeinsame Masken-Logit** `m`
- Effektive Korrektur (Training und Postprocessing):
  `correction = sigmoid(m) * (0.12 * tanh(delta))`  (4 Kanäle, low-res 960×540)
- Exportierte CoreML-Ausgabe (bestehendes `A64ResidualV1.forward`) ist mathematisch identisch:
  Kanäle 0–3 = `0.12 * tanh(delta)` (wertebeschränkt ±0,12), Kanal 4 = `sigmoid(m)` (0..1).
  Keine Architektur-/Gewichtsänderung, kein neues C.

## Loss
- Loss ausschließlich auf der **effektiven Korrektur** gegen das 4-Kanal-Target:
  `L = L1(correction, target_4ch)` (+ optionales Masken-Regularisierungsgewicht, im
  Smoke-Training 0,02·L1(mask,1); endgültige Loss-Gewichte erst mit Trainingsfreigabe).
- Target bleibt `clamp(Y'_ref − Y'_spatial, ±0,12)` → 1920×1080 bilinear → 2×2 Pixel-Unshuffle.

## Status
- Schema-Addendum-Commit; `v1_data_profile.json` bleibt unverändert.
- Kein Training, keine Shipping-Änderung, keine neuen großen Exporte.
