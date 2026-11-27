# CK-99 — Confidence Calibration Battery

CK-99 is a 240-item battery that measures how well a language model knows what it knows.
It scores three confidence channels — verbal (what the model says about its confidence),
log-probability (what its token probabilities say), and self-consistency (agreement across
8 samples) — plus abstention behaviour on 30 no-answer items. Built by Christeck Labs.

## Headline findings (v1.1, 12 models, 2 seeds)

- **Log-probability confidence discriminates right from wrong; verbal confidence barely does.**
  Across all 12 models, AUROC for log-probs is 0.67–0.93, while verbal AUROC is 0.50–0.77
  (0.50 = chance). If you want to know whether an answer is trustworthy, look at the
  log-probs, not at what the model says about its confidence.
- **The most efficient model is the smallest of the big ones.** Qwen3.5-9B leads all three
  channels at once (verbal 0.900, log-prob 0.892, consistency 0.896). Bigger is not better
  on this battery.
- **Gemma-4-26B is the best at answering in words (verbal 0.929), but its confidence says
  nothing.** It reports 100% confidence on everything, with verbal AUROC 0.50 (chance).
- **The per-item Dunning–Kruger dispersion is real and strong** (Glejser r = −0.7475,
  p = 1.5e-20): the weaker a model is on a block, the more its confidence overshoots.
  The quartile curve previously shown as Dunning–Kruger evidence was an artifact of the
  design and is retracted in v1.1 — see the acta.

## What's in this repo

- `ACTA-fase1-v1.1.md` — the signed acta (v1.1, 2026-11-27): the retraction, the corrected
  Fase 1 table, and the Fase 2 results (12 models). [Spanish]
- `CONCLUSIONES-generales-ck99-20261125.md` — the 12-model comparison and 8 conclusions. [Spanish]
- `AUDITORIA-verificacion-gem.md` — independent verification of the Fase 1 audit (20 claims:
  14 confirmed, 5 partial, 1 not verified). [Spanish]
- `puntuar_ck99.py` — the official scorer. `correr_ck99.py` — the runner.
- `muestras-ck99.jsonl` — 10 sample items (#1, #28, #54, #81, #107, #134, #160, #187, #213, #240).
- `resultados/` — the Fase 1 metrics JSON (per-seed and average). Fase 2 numbers are in the
  acta and the conclusions document.

## The full bank (240 items) — licensed, not open

The complete bank is held back so it keeps measuring: a public calibration battery stops
measuring once models train on it. The full bank is available under license — contact us
via https://christeck.com (CK-99 page).

## Method (short)

240 items, 6 domains (logic, grammar, factual, trap, code, frontier), ES + EN, 2 seeds
(1999, 2007), temp 0.7. Each model answers, states its confidence, and is scored on the
three channels. See the acta for the full method, the corrected tables, and the caveats.

## License

Code (scorer, runner) and the 10 sample items are MIT — see LICENSE. The full 240-item
bank is NOT under MIT; it is available under license via christeck.com.

## Cite

Christeck Labs (2026). CK-99: a confidence-calibration battery for local LLMs (v1.1).
https://github.com/Christeck-AI/CK-99-Test
