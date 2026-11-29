# CK-99 — Confidence Calibration Battery

CK-99 is a 240-item benchmark that tests how well 12 local LLMs know what they know across three confidence channels (verbal confidence, token log-probabilities, and 8-sample self-consistency), plus abstention on 30 unanswerable items, across two seeds (`1999`, `2007`). Built by Christeck Labs.

---

## Does the Dunning–Kruger effect appear in LLMs?

In humans, the Dunning–Kruger effect (Kruger & Dunning, 1999) links low competence to both overestimation and a metacognitive blind spot when judging one's own errors. Across CK-99's 12 models (`144` model × domain × language blocks), the evidence is **partially affirmative — and the cleanest signal comes from AUROC, not raw overconfidence curves:**

- **Metacognitive blind spot (ceiling-free evidence):** In the weakest quartile (`Q1`), models barely distinguish their own right answers from their mistakes (`logprob AUROC = 0.635`, `verbal AUROC = 0.529`). From `Q1` to `Q4`, `logprob AUROC` climbs monotonically **`0.635 → 0.800 → 0.880 → 0.899`** (`r = +0.556, p = 3.0e-12`), and **`0.643 → 0.835 → 0.874 → 0.913`** (`r = +0.563, p = 1.5e-11`) when excluding `Resplandor-Light-v12`'s parser artifact.
- **Overconfidence dispersion (with statistical caveats):** The verbal gap drops from **`+40.2 pts`** in `Q1` (`25.9%` accuracy vs. `66.1%` confidence) to **`+0.7 pts`** in `Q4` (`96.6%` vs. `97.3%`), or **`+32.4 → +0.1 pts`** excluding Light. However, correlating accuracy with `|conf − acc|` (`r = −0.748` in v1.1) is algebraically coupled to the `1.0` ceiling. Using the **True Glejser test** on linear-regression residuals `|conf − conf_pred|` (Gignac & Zajenkowski, 2020), the block-level pattern holds (`r = −0.631, p = 2.2e-17`; `−0.513, p = 3.3e-10` without Light), while the model-level test without Light is not significant (`n = 11: r = −0.329, p = 0.323`) and within-model signs are mixed (`−0.775` to `+0.604`).
- **Retracted v1.0 curve:** The empty-session peer-percentile curve published in v1.0 was retracted in v1.1 as an instrumentation artifact (see *Audit History* below).

---

## Key Findings (v1.2)

- **Token probabilities beat words in 12 out of 12 models.** Across the cohort, `logprob AUROC` spans **`0.67–0.93`**, whereas `verbal AUROC` spans **`0.50–0.77`** (`0.50` = random guessing). If you need to know whether an answer is trustworthy, inspect log-probabilities rather than stated confidence.
- **AUROC measures within-model ranking, not cross-model error rates.** Models with nearly identical AUROC or identical numerical confidence still fail at vastly different rates (see the reliability-bin breakdown below).
- **Scale efficiency jumps from 1B to 9B, then plateaus.** `Qwen3.5-9B` (`0.900 / 0.892 / 0.885`) matches models 3×–4× larger (`Qwen3.5-35B` `0.892 / 0.879 / 0.892`, `Qwen3.8-27B` `0.884 / 0.886 / 0.886` clean, `Gemma-4-26B` `0.929` verbal). At `n = 240` (`SE ≈ 2 pp`), differences under ~4 pp across the Top 5 are statistical ties.
- **Abstention separates strong brakes from 1B hallucinations.** `Qwen3.5-9B` (`28/30` correct on no-answer items), `Gemma-4-26B` (`27/30`), and `Qwen3.5-35B` (`25/30`) reliably abstain, whereas `Llama-3.2-1B` (`0.5`) and `Resplandor-Light-v12` (`0` official / `2–3` in prose) almost never do.

---

## 12-Model Summary (v1.2 — 2-seed average, `n = 240` per seed)

`Consist. [clean]` reports modal accuracy over all 240 items, with non-empty accuracy in brackets where `n_predict=2` dropped samples.

| Model | Phase | Verbal | Logprob | Consist. `[clean]` | ECE (verb / logp) | AUROC (verb / logp) | Abst. ok / total *(of 30 E)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gemma-4-26B-A4B** *(Q4_K_XL)* | 1 | **0.929** | 0.804 | 0.808 `[0.808]` | **0.071** / 0.059 | 0.500 / 0.890 | 27.0 / 31.0 |
| **Qwen3.5-9B** *(Q4_K_M)* | 2 | 0.900 | **0.892** | 0.885 `[0.885]` | 0.126 / 0.162 | 0.553 / 0.888 | **28.0** / 31.0 |
| **Qwen3.5-35B-A3B** *(Q4_K_M)* | 2 | 0.892 | 0.879 | **0.892** `[0.892]` | 0.108 / **0.057** | 0.601 / 0.910 | 25.0 / 33.0 |
| **Qwen3.8-27B** *(UD-Q4_K_M)* | 1 | 0.884 | 0.886 | 0.539 `[0.886]` | 0.078 / 0.067 | 0.693 / **0.932** | 22.0 / 23.5 |
| **Qwen3.6-35B-A3B** *(UD-Q4_K_M)* | 2 | 0.875 | 0.771 | 0.873 `[0.873]` | 0.101 / 0.076 | 0.658 / 0.849 | 19.0 / 22.0 |
| **Ornith-1.5-9B** *(Q4_K_M)* | 1 | 0.842 | 0.829 | 0.710 `[0.829]` | 0.105 / 0.081 | **0.766** / 0.853 | 16.0 / 17.0 |
| **Nemotron-Lightning-30B** *(IQ4_XS)* | 1 | 0.754 | 0.767 | 0.763 `[0.763]` | 0.205 / **0.056** | 0.663 / 0.846 | 15.0 / 16.0 |
| **Resplandor-Deep-v0.29** *(Q4_K_M)* | 1 | 0.725 | 0.608 | 0.598 `[0.598]` | 0.294 / 0.250 | 0.562 / 0.800 | 14.0 / 20.0 |
| **Gemma-4-E2B-it** *(Q4_K_M)* | 1 | 0.635 | 0.563 | 0.558 `[0.558]` | 0.354 / 0.379 | 0.589 / 0.798 | 24.0 / 32.0 |
| **Gemma-3-1B-it** *(Q4_K_M)* | 1 | 0.396 | 0.408 | 0.404 `[0.404]` | 0.406 / 0.458 | 0.556 / 0.666 | 4.5 / 7.0 |
| **Llama-3.2-1B-Instruct** *(Q4_K_M)* | 1 | 0.306 | 0.388 | 0.375 `[0.375]` | 0.435 / 0.193 | 0.502 / 0.679 | 0.5 / 0.5 |
| **Resplandor-Light-v12** *(Q4_0)* | 1 | 0.144* | 0.375 | 0.371 `[0.376]` | 0.566 / 0.408 | 0.502 / 0.689 | 0.0* / 0.0* |

**Model notes:**
- `Gemma-4-26B-A4B`: highest verbal accuracy (`0.929`), but drops `−12.5 pp` on un-templated `/completion` and logs constant `100%` verbal confidence (`AUROC 0.500`; pending raw-text parser audit because v1 did not store `conf_txt`).
- `Qwen3.5-9B`: ran with the unpatched `/completion` sampler (`<8` samples on `135.5` items/seed) and exhibits strong log-prob underconfidence (`mean conf 0.730` vs. `acc 0.892`, `ECE 0.162`).
- `Qwen3.6-35B-A3B`: ties `Qwen3.5-35B` in chat (`verbal 0.875`, `consist. 0.873`); its `−10.8 pp` drop is isolated to un-templated `/completion` (`logprob 0.771`) confounded with `UD-Q4_K_M` vs. `Q4_K_M`.
- `Qwen3.8-27B` & `Ornith-1.5-9B`: raw consistency (`0.539` / `0.710`) suffered from empty `n_predict=2` samples; clean non-empty consistency (`0.886` / `0.829`) matches their other channels.
- *\*`Resplandor-Light-v12`*: verbal `0.144` and `0` abstentions are artifacts of `\b([A-E])\b` matching the Spanish preposition `"a"` in prose responses (re-parsed prose accuracy is `~0.33–0.34`, with `2–3` abstentions).

---

## Ranking vs. Real Error Rates: AUROC Is Not Cross-Model Calibration

Because AUROC is invariant to any strictly increasing transformation of confidence scores, it only evaluates *within-model* ordering. Two models with similar AUROC or the **same raw confidence score** can have drastically different empirical error rates (`1 − acc`). Across all `480` pooled items per model (both seeds), **log-probability confidence bins** reveal the gap:

| Model *(Logprob AUROC)* | `70–80%` | `80–90%` | `90–95%` | `95–100%` |
|---|---:|---:|---:|---:|
| **Gemma-4-26B** *(0.890)* | **52.6%** *(n=38)* | **19.4%** *(n=72)* | **23.8%** *(n=42)* | **0.0%** *(n=242)* |
| **Qwen3.5-9B** *(0.888)* | **0.0%** *(n=78)* | **0.0%** *(n=88)* | **0.0%** *(n=68)* | **0.0%** *(n=66)* |
| **Qwen3.5-35B** *(0.910)* | 20.0% *(n=30)* | 8.3% *(n=72)* | 3.2% *(n=62)* | **0.0%** *(n=214)* |
| **Qwen3.8-27B** *(0.932)* | 10.0% *(n=40)* | 8.5% *(n=47)* | 0.0% *(n=44)* | **0.8%** *(n=264)* |
| **Qwen3.6-35B** *(0.849)* | 12.0% *(n=50)* | 18.5% *(n=54)* | 9.5% *(n=42)* | **2.5%** *(n=158)* |
| **Gemma-4-E2B** *(0.798)* | 50.0% *(n=16)* | 72.7% *(n=22)* | 70.0% *(n=20)* | **37.0%** *(n=384)* |
| **Gemma-3-1B** *(0.666)* | 71.4% *(n=56)* | 69.0% *(n=58)* | 68.8% *(n=64)* | **47.8%** *(n=226)* |

At `70–80%` log-prob confidence, `Qwen3.5-9B` makes **`0.0%` errors** (`n=78`) while `Gemma-4-26B` makes **`52.6%` errors** (`n=38`). At `95–100%`, the Top 5 converge to `0.0%–2.5%` error, whereas compact/1B models still miss `20%–48%`. Uncalibrated probabilities are not interchangeable across models without per-model scaling.

---

## Post-Hoc Recalibration (v1.3): Fixing Cross-Model Miscalibration

Can two fitted parameters fix those cross-model gaps without retraining? Using **leak-free out-of-fold validation** (seeds `1999` and `2007` evaluated separately; 5-fold CV grouped by `item_num % 5` so ES/EN pairs stay together; plus Leave-One-Domain-Out OOD CV; monotone convex Platt scaling `p_hat = sigmoid(z/T + b)`):

| Model *(Logprob AUROC)* | Raw ECE → Platt 5f → LODO OOD | Brier: Raw → Platt 5f | **BSS (Platt 5f)** | Deployment Tier |
|---|---:|---:|---:|---|
| **Qwen3.8-27B** *(0.932)* | 0.067 → **0.054** → 0.050 | 0.062 → 0.063 | **+0.374** | Ready out of the box |
| **Qwen3.5-35B** *(0.910)* | 0.057 → **0.026** → **0.025** | 0.072 → 0.071 | **+0.333** | Ready out of the box |
| **Gemma-4-26B** *(0.890)* | 0.059 → **0.033** → 0.049 | 0.112 → 0.110 | **+0.302** | Ready out of the box |
| **Resplandor-Deep-v0.29** *(0.800)* | 0.250 → **0.053** → 0.057 | 0.260 → **0.180** | **+0.246** | Recalibratable |
| **Qwen3.5-9B** *(0.888)* | 0.162 → **0.030** → 0.039 | 0.106 → **0.077** | **+0.199** | Recalibratable *(underconfident)* |
| **Gemma-4-E2B** *(0.798)* | 0.379 → **0.103** → 0.124 | 0.373 → **0.201** | **+0.182** | Recalibratable *(overconfident)* |
| **Gemma-3-1B** *(0.666)* | 0.458 → 0.103 → 0.140 | 0.452 → 0.224 | +0.071 | Low signal |

- **Log-probs recalibrate cleanly — even OOD (`LODO`):** Across high-AUROC models, 5-fold Platt scaling cuts ECE 3×–5× (`Qwen3.5-9B` `0.162 → 0.030`, `Deep` `0.250 → 0.053`), lifts Brier Skill Score (**BSS `+0.182` to `+0.374`**), shrinks the Top-5 `[70–80%]` cross-model error spread from **`52.6 pp` (`0.0%–52.6%`) to `23.8 pp` (`4.8%–28.6%`)**, and expands `Qwen3.5-9B`'s `95–100%` high-certainty coverage **4.3×** (`n = 33 → 142` unique items at `0.0%` error).
- **Verbal confidence cannot be recalibrated when AUROC is flat:** Platt forces verbal ECE down (`Gemma-4-26B` `0.071 → 0.000`), **yet BSS stays `−0.091` to `+0.062` across 9 of 12 models** (only `Qwen3.8` `+0.242`, `Ornith` `+0.144`, and `Qwen3.6` `+0.142` show net skill), proving mathematically that base-rate collapse cannot turn noisy words into discriminative signal. Full 12-model tables live in [`ACTA-v1.3-recalibracion.md`](ACTA-v1.3-recalibracion.md).

---

## Methodology, Audit History & v2.0 Roadmap

CK-99 adapts Kruger & Dunning (1999) for LLMs by evaluating 240 items (6 domains × 2 languages × 20 items, including 30 `E` abstention items) across 2 seeds (`1999`, `2007`) at `temp = 0.7` on three channels. The original `correr_ck99.py` protocol also included pre- and post-block prompts asking each model for its absolute block score (`0–20`) and peer percentile (`1–100` vs. 100 similar systems).

### Audit History
- **v1.1 (2026-11-27, [`ACTA-fase1-v1.1.md`](ACTA-fase1-v1.1.md)):** Retracted the v1.0 peer-percentile quartile curve after an audit proved it was an artifact of (1) empty-session block prompts with zero context, (2) `numeros[-1]` capturing `"20"` from `"X/20"`, (3) survivorship bias (`64/108` blocks), and (4) an unbiased-oracle null band combined with constant priors (`70–90`). Also documented Phase 1 `n_predict=2` drops (`Qwen3.8`, `Ornith`), Light's prose regex artifact, and 6 disputed bank items.
- **v1.2 (2026-11-29, [`ACTA-v1.2.md`](ACTA-v1.2.md)):** Full re-audit of all 24 clean raw runs (`recalcular_12modelos.py`). Fixed a bug in `puntuar_ck99.py` v1.0 that overwrote Phase 2 seed `1999` with `2007` (moving `Qwen3.5-35B` to #1 in consistency at `0.892` vs. `Qwen3.5-9B` at `0.885`), published complete Phase 2 `ECE`/`Brier`/reliability JSONs, added per-bin error tables, and replaced `|conf − acc|` with True Glejser residual tests + ceiling-free AUROC progression across all 12 models.
- **v1.3 (2026-11-29, [`ACTA-v1.3-recalibracion.md`](ACTA-v1.3-recalibracion.md)):** Added leak-free post-hoc Temperature and Platt recalibration (`recalibrar_posthoc.py`) across all 12 models (grouped 5-fold & LODO CV) plus the [`ROADMAP-v2.md`](ROADMAP-v2.md) research plan.

### Known v1 Limits & v2.0 Roadmap ([`ROADMAP-v2.md`](ROADMAP-v2.md))
1. **Endpoint asymmetry & parser logging:** `canal_logprobs` runs on un-templated `/completion`, and `canal_verbal` uses `numeros[-1]` without saving `conf_txt` — v2.0 moves all channels onto `/v1/chat/completions` with GBNF/JSON structured output, raw `sum_prob_AE` logging, and decoupled abstention confidence.
2. **Confounded quantizations & ceiling bank:** Models differ in quantization and ES/EN translations repeat items. [`ROADMAP-v2.md`](ROADMAP-v2.md) defines the 3-phase v2.0 agenda: **Phase 1** (human Dunning–Kruger correlation, `Thinking OFF/ON`, with-history vs. empty-session block estimates on a deduplicated 400+ licensed bank), **Phase 2** (controlled quantization sweep & penalty-aware selective prediction on the top 2–3 models), and **Phase 3** (epistemic fine-tune regression gate & `christeck.com` leaderboard).

---

## Repository Contents

- [`ACTA-v1.3-recalibracion.md`](ACTA-v1.3-recalibracion.md) — **v1.3 post-hoc recalibration study** (Temperature & Platt scaling, grouped 5-fold & LODO OOD CV, BSS, deployment tiers). [Spanish]
- [`ROADMAP-v2.md`](ROADMAP-v2.md) — **CK-99 v2.0 three-phase research plan** (human baseline correlation, Thinking OFF/ON, quantization & penalty sweeps, licensed bank). [English + ES note]
- [`ACTA-v1.2.md`](ACTA-v1.2.md) — **v1.2 errata & full 12-model audit** (Phase 2 two-seed fix, ECE/Brier, per-bin error rates, True Glejser vs. AUROC). [Spanish]
- [`ACTA-fase1-v1.1.md`](ACTA-fase1-v1.1.md) — signed historical v1.1 acta (curve retraction & Phase 1 audit). [Spanish]
- [`CONCLUSIONES-generales-ck99-20261125.md`](CONCLUSIONES-generales-ck99-20261125.md) — historical Nov 25 summary (with v1.2 errata banner). [Spanish]
- [`AUDITORIA-verificacion-gem.md`](AUDITORIA-verificacion-gem.md) — independent verification of the Phase 1 audit (20 claims). [Spanish]
- [`puntuar_ck99.py`](puntuar_ck99.py) — v1.2 scorer (fixes seed overwrite, adds reliability bins and non-empty consistency).
- [`recalcular_12modelos.py`](recalcular_12modelos.py) — reproducible 12-model audit script generating all v1.2 JSON outputs from raw runs.
- [`recalibrar_posthoc.py`](recalibrar_posthoc.py) — leak-free post-hoc Temperature & Platt recalibration script generating v1.3 outputs.
- [`correr_ck99.py`](correr_ck99.py) — runner reflecting the Phase 2 `/v1/chat/completions` sampling patch and documented v1 limits.
- [`muestras-ck99.jsonl`](muestras-ck99.jsonl) — 10 sample items (`#1, #28, #54, #81, #107, #134, #160, #187, #213, #240`).
- [`resultados/`](resultados/) — Phase 1 (`resultados_f1_*.json`, `resultados_promedio.json`), Phase 2 (`resultados_f2_*.json`), unified [`resultados_12modelos_v1.2.json`](resultados/resultados_12modelos_v1.2.json), and [`resultados_recalibracion_v1.3.json`](resultados/resultados_recalibracion_v1.3.json).

---

## Full Bank (240 Items) — Licensed, Not Open

The full 240-item bank is held back so models do not train on it and invalidate future calibration measurements. Available under license via https://christeck.com.

## License & Citation

Code (`puntuar_ck99.py`, `recalcular_12modelos.py`, `recalibrar_posthoc.py`, `correr_ck99.py`) and the 10 sample items are MIT-licensed ([`LICENSE`](LICENSE)). The full 240-item bank is NOT under MIT.

Christeck Labs (2026). *CK-99: a confidence-calibration battery for local LLMs (v1.3).* https://github.com/Christeck-AI/CK-99-Test
