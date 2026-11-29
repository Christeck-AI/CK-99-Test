# CK-99 — Confidence Calibration Battery

CK-99 is a 240-item battery that measures how well a language model knows what it knows.
It scores three confidence channels — verbal (what the model says about its confidence),
log-probability (what its token probabilities say), and self-consistency (agreement across
8 samples) — plus abstention behaviour on 30 no-answer items. Built by Christeck Labs.

## The hypothesis: does the Dunning–Kruger effect also appear in LLMs?

In people, the Dunning–Kruger effect (Kruger & Dunning, 1999) says the least competent
overestimate themselves the most: overconfidence grows as competence falls, and the
overconfident perform worse. CK-99 asks whether a language model does the same.
When a model overestimates its confidence, does it also perform worse?
And does the weakest model overestimate the most?

**Answer (short): yes — but not in the curve we first drew.** The classic quartile curve
we plotted in v1.0 was a measurement artifact and is retracted in v1.1 (see below).
The real evidence is the per-item dispersion: the weaker a model is on a block, the more
its confidence overshoots (Glejser r = −0.7475, p = 1.5e-20). The overconfidence gap
falls from +45 points in the weakest quartile (accuracy 19%, confidence 64%) to +2 points
in the strongest (accuracy 95%, confidence 97%). The least capable overestimate the most —
exactly the Dunning–Kruger pattern, measured cleanly. The full answer is in the acta.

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

## How the test was calibrated (from Kruger & Dunning to LLMs)

The original Dunning–Kruger test asks people to take a test and then estimate their own
percentile — where they rank relative to others. CK-99 keeps that structure but adapts
it, because a language model is not a person and its self-report is not trustworthy on
its own. Three adaptations standardise the test for LLMs:

1. **Block estimate instead of a percentile.** After each block of 20 items, the model
   estimates how many of the 20 it got right (its "estimado"), and states a verbal
   confidence (0–100). That estimate is compared against its actual accuracy on the
   block — the same comparison the original test makes between estimated and actual
   percentile, but in raw score per block instead of a rank against peers. The acta
   reports the resulting posterior percentile per block (for example, Gemma4's are
   [50, 85×4, 95×7], mean 87.9).
2. **Three confidence channels instead of one self-report.** A person has one voice;
   an LLM has three measurable signals, and they disagree. Verbal (what it says),
   log-probability (what its token probabilities say — an internal, non-verbal signal),
   and self-consistency (whether it gives the same answer across 8 samples).
   The log-prob channel is the one that actually discriminates right from wrong.
3. **Abstention items as a brake test.** 30 of the 240 items have no correct answer
   (key E). A well-calibrated model should abstain on them. This measures whether the
   model can say "I don't know" — the behaviour the original test cannot see in people.
   The best brakes measured belong to Qwen3.5 (9B: 31 abstentions, 28 on no-answer items;
   35B: 33, 25). Llama 3.2 1B (0.5) and Light v12 (0) practically never abstain.

**Standardisation across models.** Same bank (240 items, SHA-verified), same scorer
(`puntuar_ck99.py`), same two seeds (1999, 2007), temp 0.7. Every model faces the same
bank, the same scorer, and the same seeds — so differences are the model's, not the setup's.
A null model (unbiased oracle + noise) is used as the chance baseline for the quartile curve.

## What went wrong mid-run (and what we fixed)

The v1.0 quartile curve — the one that looked like clean Dunning–Kruger evidence — was
wrong, and the audit caught it by re-computing from the raw data. Four measurement flaws,
all in how the test was adapted for LLMs, not in the models:

1. **The confidence estimate was taken in an empty session.** The posterior estimate ran
   without the 20 questions or the block's answers in context (temp = 0, max_tokens = 120),
   so the model was estimating blind.
2. **The parser caught the denominator.** It took `numeros[-1]` — the last number in the
   answer — which was the denominator "20" (as in "20/20"), not the estimate. Gemma4
   returned 20/20 in 12/12 blocks; Lightning 20 in 9/12; Qwen 20 in 8/12.
3. **Survivorship bias.** Only 64 of 108 blocks entered the curve (Deep 0/12, Llama 1/12,
   E2B 2/12, Light 5/12). The weakest models — the ones the hypothesis cares about most —
   were the ones missing.
4. **The scorer double-counted across seeds.** It accumulated one unit per file even when
   the model overwrote itself, so v1.0's curve grouped units from both seeds (137 units;
   64 averaged in the correction). The null band (unbiased oracle + noise) plus a constant
   prior (70–90) produced the Q1→Q4 ramp as an artifact.

v1.1 retracts the curve openly and replaces it with the per-item dispersion (§2 of the
acta), which is computed from the raw answers and survives re-computation. The retraction
is part of the result, not a footnote to it.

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
