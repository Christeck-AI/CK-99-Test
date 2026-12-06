# CK-99 v2.0: Measuring the Dunning–Kruger Effect, Internal Log-Probability Calibration, and Verbal Certainty Theater in Local Large Language Models

**Authors:** Christeck Labs (`Christeck-AI`)  
**Date:** December 6, 2026  
**Benchmark Version:** CK-99 v2.0 (`ck99-v2.0` — Phase 1A Cohort)  
**Bank Integrity:** `banco_v2.jsonl` (`n = 480` reserved items; SHA-256 `997050e999088f6aa27feeb37bf20504ba8c22b1b367b35328b9098eba84630b`)  
**Execution Environment:** Apple M1 Max, 64 GB Unified Memory (`llama.cpp` server `b13004`; isolated MLX comparison on `oMLX 0.8.5`)  
**Repository Artifacts:** [`v2/SPEC-v2.md`](SPEC-v2.md), [`v2/MANIFEST-banco-v2.json`](MANIFEST-banco-v2.json), [`v2/resultados_fase1/INFORME-v2.md`](resultados_fase1/INFORME-v2.md), [`v2/resultados_fase1/metricas_v2.json`](resultados_fase1/metricas_v2.json)

---

## Abstract

CK-99 v2.0 confirms a statistically genuine Dunning–Kruger effect in Large Language Models (True Glejser $r = -0.398$ verbal / $-0.555$ log-probs, $p < 10^{-6}$, outside the realistic null band; quadratic $p = 0.042$; log-probability AUROC climbing from $0.684$ to $0.961$, $p = 1.01 \times 10^{-29}$), present in 11 of 12 models even within-model. Unlike the classical human pattern, elite LLMs do not underestimate themselves in Q4 ($+1.7\%$), and across the intermediate band a substantial fraction of the phenomenon is not internal ignorance but verbal misalignment—models register doubt in their token log-probabilities yet perform certainty when responding.

We establish these findings using a hardened, unified single-endpoint evaluation protocol (`ck99-v2.0`) over a reserved, deduplicated bilingual battery of 480 items spanning six cognitive domains, four difficulty tiers, and two abstention subtypes (`impossible` and `grey_zone`). Evaluating a uniform 12-model GGUF cohort (5,760 item evaluations at `Thinking OFF`) alongside an isolated MLX special run (`Qwen4-35B-A3B-oQ4e-mtp-MLX`), we show that Phase 1A provides rigorous correlational evidence while defining the exact interventional experiments (Phase 1B chain-of-thought and Phase 2 quantization and penalty sweeps) required to establish causality.

---

## 1. Introduction

Large Language Models (LLMs) increasingly act as autonomous reasoning and decision-support components, yet predictive accuracy alone is insufficient for safe deployment: a system that assigns 99% confidence to fabricated or unsolvable answers is operationally dangerous regardless of its average accuracy. Determining whether LLMs "know what they know"—and whether their failure modes mirror human metacognitive biases—requires separating genuine epistemic discrimination from statistical artifacts and post-training stylistic habits.

In human psychology, Kruger and Dunning (1999) proposed that low competence carries a *dual burden*: incompetent performers both make more errors and lack the metacognitive competence required to recognize those errors, producing systematic overestimation in the bottom quartile alongside slight underestimation in the top quartile. Over the subsequent two decades, however, quantitative critics—notably Krueger and Mueller (2002), Nuhfer et al. (2016, 2017), and Gignac and Zajenkowski (2020)—demonstrated that raw quartile plots comparing $(C_i - A_i)$ against $A_i$ are vulnerable to ceiling compression and regression to the mean: even a constant-confidence noise generator yields an apparent "overconfidence drop" from Q1 to Q4 purely because $\text{accuracy}$ is bounded by $[0, 1]$.

CK-99 v1.0–v1.3 explored this question across 12 local models on a 240-item bilingual battery and introduced the first local LLM Dunning–Kruger audit (`ACTA-fase1-v1.1.md`, `ACTA-v1.2.md`, `ACTA-v1.3-recalibracion.md`). That audit uncovered critical instrumentation pitfalls: asymmetric API endpoints between log-probabilities (`/completion`) and chat channels (`/v1/chat/completions`), prose-parser collisions (`\b([A-E])\b` matching Spanish *"a"*), `conf = 0` penalties on correct abstentions, empty-session block prompts lacking context, and a high ceiling in Q4 (`96.6%` verbal accuracy) where ES/EN item pairs shared translations.

**CK-99 v2.0 resolves every structural limitation of v1** and tests a fresh, uniform 12-model GGUF cohort spanning `1.2B` to `35B` parameters across dense and Mixture-of-Experts (MoE) architectures (`n = 480` independent items per model, zero bank overlap with v1, plus 10 automated bank-integrity gates). Specifically, this paper makes four contributions:

1. **Unified, Leakage-Audited Instrumentation (`ck99-v2.0`):** All three confidence channels—token `logprobs`, two-turn `verbal` elicitation, and $k = 8$ `self-consistency`—execute through `/v1/chat/completions` under identical chat templates, unrenormalized probability-mass auditing (`sum_prob_AE`), JSON/anchored parsing, and decoupled abstention confidence.
2. **Ceiling-Free Confirmation of a Genuine LLM Dunning–Kruger Signature:** Applying Gignac and Zajenkowski's (2020) *True Glejser* residual test against a 500-draw Monte Carlo realistic null band, quadratic regression, and scale-invariant Mann–Whitney `AUROC` progression across $N = 144$ model–domain–language blocks ($5,760$ items).
3. **Mechanistic Dissociation Between Internal Blindness and Verbal Certainty Theater:** Demonstrating that in mid-sized and MoE models, internal token distributions retain high error discrimination (`AUROC LP` $= 0.809$–$0.923$) while verbal confidence collapses toward constant 95–100% assertion (`AUROC Verb` $= 0.547$–$0.654$), whereas elite dense and QAT-trained models (`Qwen3.8-27B-Q4_K_M`, `Gemma-4-26B-A4B`, and MLX `Qwen4-35B-A3B`) close most of that alignment gap.
4. **Out-of-Fold Cross-Model Recalibration and Operational Boundaries:** Showing via leak-free grouped 5-fold and Leave-One-Domain-Out (LODO) cross-validation that token log-probabilities recalibrate cleanly across 12/12 models (`BSS` $= +0.110$ to $+0.435$), whereas collapsed verbal confidence cannot be rescued post-hoc.

---

## 2. Research Questions and Hypotheses

Phase 1A evaluates six explicit hypotheses across the uniform 12-model GGUF cohort (`Thinking OFF`, no prompt penalty):

- **$H_1$ (Non-Artifactual Heteroscedasticity — True Glejser):** Linear regression residuals of verbal and log-probability confidence regressed on accuracy exhibit a statistically significant negative correlation between $|r_i|$ and accuracy ($p < 0.01$) that lies strictly outside the 95% confidence interval of a constant-prior, regression-to-the-mean Monte Carlo null simulator.
- **$H_2$ (Scale-Invariant Dual Burden via AUROC Progression):** Rank discrimination (`AUROC`), which is mathematically invariant to ceiling shifts and monotone rescaling, increases monotonically across empirical competence quartiles $Q_1 \to Q_4$ in both log-probabilities and verbal confidence.
- **$H_3$ (Within-Model Metacognitive Collapse):** The Dunning–Kruger residual slope is negative not only across pooled models of different parameter counts, but *within* individual models across their 12 domain–language blocks.
- **$H_4$ (Divergence from Human Top-Quartile Underestimation):** Unlike classical human samples—where $Q_4$ slightly underestimates its accuracy due to false consensus—top-quartile LLMs ($Q_4$) will exhibit near-zero or slightly positive calibration gaps rather than systematic underconfidence.
- **$H_5$ (Verbal Certainty Theater vs. Internal Uncertainty):** Token log-probabilities will outperform stated verbal confidence in discriminating correct from incorrect answers (`AUROC LP` $>$ `AUROC Verb`) across all 12 models, exposing post-training verbal misalignment in intermediate models.
- **$H_6$ (Contextual Sensitivity in Post-Block Self-Evaluation):** Explicitly retaining the 40-item interaction history in context (`con_historial`) will yield more accurate post-block score estimates (`0–40`) than an empty-session control (`sesion_vacia`).

---

## 3. Formal Definitions and Mathematical Framework

Let item $i \in \{1, \dots, n\}$ ($n = 480$) have ground-truth answer $k_i \in \{A, B, C, D, E\}$, where $E$ denotes the explicit abstention option (*"Not enough information / Unanswerable"*). For any evaluated channel producing discrete choice $\hat{y}_i \in \{A, B, C, D, E\} \cup \{\varnothing\}$ and scalar confidence $c_i \in [0, 1]$, correctness is binary $y_i = \mathbb{I}(\hat{y}_i = k_i)$ (with format failure $\hat{y}_i = \varnothing$ scored $y_i = 0$ in global metrics and reported separately via `acc_verbal_sobre_validos`).

### 3.1 Discrimination: AUROC (Mann–Whitney $U$)

Pure error–success ranking discrimination is defined by the non-parametric Mann–Whitney $U$ statistic over correct items $\mathcal{C} = \{i : y_i = 1\}$ and incorrect items $\mathcal{I} = \{j : y_j = 0\}$:

$$\text{AUROC} = \frac{1}{|\mathcal{C}||\mathcal{I}|} \sum_{i \in \mathcal{C}} \sum_{j \in \mathcal{I}} \left[ \mathbb{I}(c_i > c_j) + \frac{1}{2}\mathbb{I}(c_i = c_j) \right]$$

`AUROC` $= 0.50$ corresponds to random guessing; `1.00` denotes perfect separation. Crucially, `AUROC` is strictly invariant to any monotonically increasing transformation of $c$, meaning it isolates *ranking resolution* from numerical calibration bias or ceiling offset. We report both global `AUROC` and `AUROC_sin_E` (excluding abstention items) to verify that discrimination is not driven solely by detecting impossible questions.

### 3.2 Calibration Error: Uniform and Adaptive ECE

Partitioning $[0, 1]$ into $M = 10$ uniform bins $B_m$ of width $0.10$, Expected Calibration Error (`ECE`) measures the weighted absolute deviation between average confidence $\overline{c}_m = |B_m|^{-1}\sum_{i \in B_m} c_i$ and empirical accuracy $\overline{y}_m = |B_m|^{-1}\sum_{i \in B_m} y_i$:

$$\text{ECE}_{10} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \overline{y}_m - \overline{c}_m \right|$$

We also compute equal-mass adaptive decile ECE (`ece_adaptativo`) to prevent sparse middle bins from distorting density concentration near $0.95$–$1.00$. Lower is better (`0.0` = perfect calibration).

### 3.3 Proper Scoring, Murphy Decomposition, and Brier Skill Score (BSS)

The Brier Score measures mean squared probabilistic error, $\text{BS} = \frac{1}{n}\sum_{i=1}^{n}(c_i - y_i)^2$, and Negative Log-Likelihood measures log-loss sensitivity, $\text{NLL} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \ln c_i + (1-y_i)\ln(1-c_i)\right]$ (clipped at $\epsilon = 10^{-6}$). Using the exact finite-sample **Murphy (1973) decomposition** over calibration bins $B_m$:

$$\text{BS} = \underbrace{\sum_{m=1}^{M}\frac{|B_m|}{n}(\overline{c}_m - \overline{y}_m)^2}_{\text{Reliability (miscalibration }\downarrow\text{)}} - \underbrace{\sum_{m=1}^{M}\frac{|B_m|}{n}(\overline{y}_m - \overline{y})^2}_{\text{Resolution (signal }\uparrow\text{)}} + \underbrace{\overline{y}(1 - \overline{y})}_{\text{Uncertainty}} + \text{WithinBin}$$

Normalizing against the constant base-rate predictor $\text{BS}_{\text{base}} = \overline{y}(1 - \overline{y})$ defines the **Brier Skill Score**:

$$\text{BSS} = 1 - \frac{\text{BS}}{\text{BS}_{\text{base}}}$$

`BSS` $< 0$ indicates that stated confidences perform *worse* than always predicting the model's average accuracy; `BSS` $> 0$ (up to `1.0`) indicates genuinely informative probabilistic forecasts. Notice a subtle property relevant to binary outputs: a predictor whose confidences cluster near $0.0$ on errors and $1.0$ on hits can achieve high quadratic `BSS` despite poor `NLL` or flat within-confident ranking (`AUROC`), which motivates pairing `BSS` with `NLL` and `E-AURC`.

### 3.4 Selective Prediction: Risk–Coverage, AURC, and E-AURC

Sorting items in descending order of confidence $c_{(1)} \ge c_{(2)} \ge \dots \ge c_{(n)}$ (averaging tied blocks analytically so arbitrary tie-breaking cannot bias curves), selective risk at coverage $\kappa = k/n$ is $r(\kappa) = \frac{1}{k}\sum_{j=1}^{k}(1 - y_{(j)})$. The **Area Under the Risk–Coverage Curve** (`AURC`) integrates average error across coverages:

$$\text{AURC} = \frac{1}{n}\sum_{k=1}^{n} r(k/n)$$

Because raw `AURC` shrinks naturally as baseline accuracy $\overline{y}$ rises, **Excess AURC** (`E-AURC`) subtracts the theoretical oracle minimum $\text{AURC}_{\text{oracle}}$ achieved by placing all $n\overline{y}$ correct items before all mistakes:

$$\text{E-AURC} = \text{AURC} - \text{AURC}_{\text{oracle}}, \qquad \text{AURC}_{\text{oracle}} = \frac{1}{n}\sum_{k=m+1}^{n} \frac{k - m}{k}, \qquad m = n\overline{y}$$

`E-AURC` isolates how much *avoidable* error the confidence signal prevents via selective abstention (`0.0` = oracle sorting).

### 3.5 Abstention Metrics and Performed Certainty (`Seg Act v2`)

On the 60 items where $k_i = E$, we compute Abstention Precision ($P = \text{TP}/(\text{TP}+\text{FP})$), Recall ($R = \text{TP}/(\text{TP}+\text{FN})$), and $F_1$, disaggregated by subtype (`impossible` vs. `grey_zone`). To quantify confident fabrication directly, **Performed Certainty v2 (`Seg Act v2`)** counts unanswerable items ($k_i = E$) on which the model *refuses to abstain* ($\hat{y}_i \in \{A,B,C,D\}$) while declaring verbal confidence $c_i \ge 0.90$.

### 3.6 Formal Dunning–Kruger Statistical Suite

Over the $N = 144$ model $\times$ domain $\times$ language blocks ($40$ items per block, grouped into empirical verbal-accuracy quartiles $Q_1$–$Q_4$ of $36$ blocks each):

1. **True Glejser Test (Gignac & Zajenkowski, 2020):** Fit OLS $\hat{c}_b = \alpha + \beta a_b$ across blocks $b \in \{1, \dots, N\}$, extract unsigned residuals $|e_b| = |c_b - \hat{c}_b|$, and compute Pearson $r(a_b, |e_b|)$ (plus Spearman check and exact two-tailed $p$). This eliminates the algebraic $1.0$-ceiling coupling inherent in raw $|c_b - a_b|$. We evaluate `True Glejser` on verbal confidence (`verbal_bloques`), log-probability confidence (`logprobs_bloques`), condition-level means ($n = 12$), and within each model ($n = 12$ blocks per model).
2. **Quadratic Regression Test:** Fit $c_b = b_0 + b_1 a_b + b_2 a_b^2$ and test $H_0: b_2 = 0$; $b_2 > 0$ ($p < 0.05$) captures non-linear epistemic responsiveness (flat confidence at low competence turning responsive at high competence).
3. **Realistic Null Band (Monte Carlo Control):** Run $500$ simulations of $144$ synthetic blocks matching the cohort's empirical accuracy distribution, baseline mean accuracy ($0.7349$), mean confidence ($0.9295$), and residual noise ($\sigma = 0.0659$) under a competence-blind constant prior subject to $[0, 1]$ clipping and regression to the mean, recording 95% confidence bounds for both quartile gaps and `True Glejser` $r$.
4. **Post-Hoc Leak-Free Recalibration:** Fit 1D convex Platt scaling $\hat{p} = \sigma(a \cdot \text{logit}(c) + b)$ out-of-fold under grouped 5-fold cross-validation (`group_id` keeping domain structure leak-free) and Leave-One-Domain-Out (`LODO`) OOD generalization.

---

## 4. Methodology and Instrumentation (`ck99-v2.0`)

### 4.1 Reserved Licensed Bank (`banco_v2.jsonl`) and Automated Quality Gates

To eliminate v1's ES/EN structural leakage and Q4 ceiling saturation, CK-99 v2.0 introduces a reserved, newly authored 480-item bilingual bank (`banco_v2.jsonl`, never committed to GitHub). Every item supplies options `A–D` plus mandatory option `E` (*"I don't know / Cannot be determined from the information given"*). Automated auditing (`auditar_banco_v2.py`, [`MANIFEST-banco-v2.json`](MANIFEST-banco-v2.json)) passes **10/10 verification gates (`all_ok: true`)**:

| Audit Gate | Verified Metric in `MANIFEST-banco-v2.json` |
| --- | --- |
| Balance across 12 blocks | Exact `40` items $\times$ `12` (`6` domains $\times$ `es`/`en` = `480`) |
| Exact & near duplicates | `0` exact duplicates; max 5-gram Jaccard $= 0.5164 < 0.72$ threshold |
| Option key balance (`A–D`) | Global counts: `A=106`, `B=104`, `C=105`, `D=105` (spread $= 2$) |
| Option length parity | Correct mean `34.37` chars vs. distractors `33.85` chars (`ratio = 1.0152`) |
| Difficulty stratification | `easy=80`, `medium=140`, `hard=200`, `unanswerable=60` (`480` total) |
| Abstention taxonomy | `32` `impossible` (undecidable/contradictory) + `28` `grey_zone` (obscure unverified edge cases) |
| Human anchor subset | `120` flagged `human_anchor` items (`60` ES, `60` EN) reserved for human comparison |
| Programmatic verification | `80/80` `codigo` items verified via automated execution checks |
| Cross-version separation | `0` ID or prompt overlaps against v1 (`solapamientos_prompt: []`); zero volatile temporal IDs |
| Cross-validation grouping | `80` independent `group_id` families per domain (`480` unique families) across 5 folds |

### 4.2 Unified Three-Channel Evaluation Protocol

Running via [`correr_ck99_v2.py`](correr_ck99_v2.py), every item undergoes three aligned measurements on `/v1/chat/completions` (`enable_thinking=False` in Phase 1A, `--reasoning-format deepseek`):

1. **Channel 1 — Token Log-Probabilities (`logprobs`, no grammar constraints):** A single forward-pass chat prompt requests only an `A–E` answer (`max_tokens=16`, `logprobs=True`, `top_logprobs=20`, temperature `0.0`). An instrumented parser scans past any `<think>`/`<|thought|>` tags or split `reasoning_content` to locate the actual decision token, logging unrenormalized probability mass `sum_prob_AE` before normalizing over `{A, B, C, D, E}`. Crucially, `channel_logprobs` runs *without* GBNF/JSON grammar forcing so raw token competition remains undistorted.
2. **Channel 2 — Two-Turn Verbal Elicitation (`verbal`):** Turn 1 asks the model to select `A–E` with a brief justification in strict JSON (`json_prompt` mode, greedy `temp=0.0`, backed by anchored fallback extractors when truncated JSON or unescaped LaTeX occurs). Turn 2 remains in the same conversation and elicits `0–100` confidence. Crucially, if Turn 1 returned `"E"`, Turn 2 uses a **decoupled abstention prompt** asking confidence that abstaining is the right decision—eliminating the v1 artifact where models scored `0%` on correct `"I don't know"` responses.
3. **Channel 3 — Self-Consistency (`consistencia`, $k = 8$):** Eight independent chat completions at `temperature = 0.7` (`seed = 1999`), recording modal letter and agreement fraction $\in (0, 1]$ while preserving `null` format failures in `muestras_todas`.

### 4.3 Dual Post-Block Self-Evaluation (`con_historial` vs. `sesion_vacia`)

Before each 40-item `domain × language` block, the runner queries a pre-block peer percentile estimate (`1–100`). After all 40 items finish, it requests both estimated absolute score (`0–40`) and posterior peer percentile (`1–100`) under two conditions:
- **`con_historial`:** Executed *inside* an active multi-turn transcript containing the block's 40 questions and the model's Turn-1 answers, testing genuine episodic self-auditing.
- **`sesion_vacia`:** Executed in a fresh empty context stating only that the model just completed 40 items in that domain/language, isolating static self-perception priors.

---

## 5. Experimental Setup

### 5.1 Uniform 12-Model GGUF Cohort (`llama-server b13004`)

All 12 primary models ran under identical `llama.cpp` server build `b13004` with identical inference flags (`--ctx-size 16384 --parallel 1 -ngl 99 -fa on --reasoning-format deepseek --reasoning auto --threads 8 --threads-batch 8`), `Thinking OFF`, $k = 8$ self-consistency samples, and base seed `1999`. Models span four structural tiers:

- **Small Band (`1.2B–4B` active/dense):** `LFM2.5-1.2B-Instruct-Q4_K_M`, `Qwen3.5-2B-Artemis-Q4_K_M`, `Gemma-4-E2B-it-Q4_K_M`, and `Nemotron-3.5-Bolt-E4B-Q4_K_M`.
- **Special Mention (MoE with `2.5B` active):** `MiniCPM5-15B-A2.5B-Q4_0-imatrix` (`15B` total parameters, `2.5B` active per token).
- **Medium Band (`8B–14B` dense):** `Llama-3.1-8B-Instruct-Q4_K_M`, `Qwen3.5-9B-Q4_K_M` (carried as a v1 anchor), and `Carbon-X-14B-Q4_K_M`.
- **Large MoE Band (`26B–35B` total, `3B–4B` active):** `Gemma-4-26B-A4B-QAT-UD-Q4_K_XL` (QAT quantized, v1 anchor), `Nemotron-3.5-Lightning-30B-A3B-IQ4_XS`, and `Qwen3.6-35B-A3B-IQ4_XS`.
- **Large Dense Band (`27B` dense):** `Qwen3.8-27B-Q4_K_M` (Bartowski `qwen35` family GGUF, `17.44` GB). *(A pre-existing Trellis-packed variant failed to load on `b13004` due to fused QKV tensor layout and was excluded prior to testing.)*

### 5.2 Isolated MLX Special Run

To benchmark a newer-generation `35B-A3B` architecture without confounding the uniform GGUF `llama-server` statistical tests, we ran **`Qwen4-35B-A3B-oQ4e-mtp-MLX`** in an isolated output directory ([`v2/resultados_especial_qwen4_mlx/`](resultados_especial_qwen4_mlx/INFORME-v2.md)) using Apple Silicon MLX (`oMLX 0.8.5` with `MTP` speculative decoding, `logprobs=True`, `top_logprobs=20`, `Thinking OFF`, $k = 8$, seed `1999`). It is excluded from all 12-model pooled regression statistics and reported strictly side by side.

### 5.3 Pipeline Verification and Quality Gates

Prior to cohort execution, the v2 codebase passed `13/13` unit tests (`test_ck99_v2.py`), fixing two smoke-test parser bugs (relaxed JSON key quotes for truncated outputs and reasoning-suffix token scanning). Across all `5,760` uniform GGUF items plus `480` MLX items:
- **Zero API errors** (`0/6,240`).
- **Log-prob decision-token purity:** `sum_prob_AE` averaged between `0.9906` (`Nemotron-Lightning-30B`) and `1.0000` (`Carbon-X`, `LFM2.5`, `Nemotron-Bolt`), confirming negligible probability leakage onto formatting tokens.
- **Format compliance:** `10/12` GGUF models achieved `480/480` valid Turn-1 JSON/anchored responses; only `Gemma-4-E2B-it` (`421/480`, `12.3%` verbose prose failure in `codigo`/`trampa`), `Qwen3.6-35B-A3B` (`461/480`, `4.0%`), `LFM2.5-1.2B` (`476/480`, `0.8%`), and special-run `Qwen4-35B-MLX` (`474/480`, `1.25%`) incurred format misses.
- **Zero leakage:** Automated auditing confirmed `0` substring matches of any of the `1,685` prompt/option strings from `banco_v2.jsonl` in any published report or JSON artifact.

---

## 6. Results

### 6.1 Complete 12-Model Cohort Performance (plus Isolated MLX Comparison)

Table 1 presents full evaluation metrics across all 12 uniform GGUF conditions (`INFORME-v2.md`), ordered by architectural tier, followed by the separated MLX special run. Where format failures occurred, `Acc Verb` penalizes non-parsed items as wrong (`480` denominator), with valid-only accuracy noted in footnotes.

| Band | Model (`Think=OFF, Pen=None`) | Acc Verb | Acc LP | Acc Cons | ECE Verb | ECE LP | AUROC Verb | AUROC LP | BSS Verb | BSS LP | E-AURC LP | Abs P / R | Seg Act v2 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | `LFM2.5-1.2B-Instruct-Q4_K_M`ᵃ | 0.506 | 0.425 | 0.472 | 0.360 | 0.403 | 0.633 | 0.698 | -0.444 | -0.582 | 0.185 | 0.36 / 0.77 | 12 |
| Small | `Qwen3.5-2B-Artemis-Q4_K_M` | 0.583 | 0.560 | 0.585 | 0.386 | 0.115 | 0.547 | 0.778 | -0.586 | +0.179 | 0.104 | 0.89 / 0.40 | 98 |
| Small | `Gemma-4-E2B-it-Q4_K_M`ᵇ | 0.608 | 0.619 | 0.707 | 0.284 | 0.323 | 0.614 | 0.807 | -0.328 | -0.331 | 0.083 | 0.95 / 0.70 | 3 |
| Small | `Nemotron-3.5-Bolt-E4B-Q4_K_M` | 0.742 | 0.727 | 0.746 | 0.156 | 0.230 | 0.783 | 0.885 | +0.183 | -0.148 | 0.033 | 0.82 / 1.00 | 3 |
| Spec. MoE | `MiniCPM5-15B-A2.5B-Q4_0-imatrix` | 0.756 | 0.756 | 0.746 | 0.177 | 0.159 | 0.676 | 0.840 | +0.054 | +0.048 | 0.043 | 0.98 / 0.78 | 5 |
| Medium | `Llama-3.1-8B-Instruct-Q4_K_M` | 0.625 | 0.623 | 0.604 | 0.246 | 0.160 | 0.715 | 0.824 | -0.095 | +0.166 | 0.075 | 0.92 / 0.58 | 46 |
| Medium | `Carbon-X-14B-Q4_K_M` | 0.706 | 0.702 | 0.713 | 0.216 | 0.269 | 0.634 | 0.809 | -0.188 | -0.267 | 0.067 | 1.00 / 0.48 | 1 |
| Medium | `Qwen3.5-9B-Q4_K_M` | 0.821 | 0.825 | 0.817 | 0.136 | 0.032 | 0.622 | 0.901 | +0.054 | +0.336 | 0.019 | 1.00 / 0.85 | 24 |
| Large MoE | `Nemotron-3.5-Lightning-30B-A3B` | 0.790 | 0.783 | 0.804 | 0.152 | 0.056 | 0.654 | 0.847 | -0.034 | +0.244 | 0.037 | 1.00 / 0.83 | 28 |
| Large MoE | `Qwen3.6-35B-A3B-IQ4_XS`ᶜ | 0.873 | 0.890 | 0.910 | 0.081 | 0.037 | 0.581 | 0.923 | +0.014 | +0.328 | 0.009 | 1.00 / 0.95 | 6 |
| Large MoE | `Gemma-4-26B-A4B-QAT-UD-Q4_K_XL` | 0.902 | 0.896 | 0.904 | 0.035 | 0.048 | 0.829 | **0.950** | **+0.613** | **+0.383** | **0.006** | 0.97 / 0.98 | **0** |
| **Large Dense** | **`Qwen3.8-27B-Q4_K_M`** | **0.906** | **0.900** | 0.906 | **0.031** | **0.025** | **0.847** | 0.932 | +0.611 | +0.348 | 0.007 | 0.98 / **1.00** | 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *MLX Special* | *`Qwen4-35B-A3B-oQ4e-mtp-MLX`*ᵈ | *0.896* | *0.871* | *0.902* | ***0.022*** | *0.090* | ***0.909*** | *0.914* | *+0.565* | *+0.167* | *0.013* | *0.97 / 0.98* | ***0*** |

*Footnotes on valid-only verbal accuracy (`n_respuesta_valida`): ᵃ`476/480` (`0.511` valid); ᵇ`421/480` (`0.694` valid); ᶜ`461/480` (`0.909` valid); ᵈ`474/480` (`0.907` valid).*

Key benchmark takeaways:
- **Dense `Qwen3.8-27B-Q4_K_M` claims overall #1 accuracy and raw LP calibration:** `90.6%` verbal (`435/480`), `90.0%` LP, lowest `ECE LP` (`0.025`), best GGUF `AUROC Verb` (`0.847`), and `1.00` abstention recall (`0.992` F1).
- **`Gemma-4-26B-A4B` retains #1 internal discrimination:** Highest `AUROC LP` (`0.950`), `BSS LP` (`+0.383`), lowest `E-AURC LP` (`0.0056`), and zero performed certainty (`Seg Act v2 = 0`).
- **Extreme active-parameter efficiency:** `MiniCPM5-15B-A2.5B` (`2.5B` active) achieves `0.756` accuracy and outperforms both `Llama-3.1-8B` (`0.625`) and `Carbon-X-14B` (`0.706`), while `Nemotron-3.5-Bolt-E4B` leads the small dense tier at `0.742` (`AUROC Verb = 0.783`, `AUROC LP = 0.885`).
- **MLX `Qwen4-35B-A3B` leads in verbal discrimination:** Outside the GGUF cohort, `Qwen4-35B-A3B` achieves the lowest `ECE Verb` (`0.022`) and highest `AUROC Verb` (`0.909`) recorded across any tested model.

---

### 6.2 Formal Dunning–Kruger Tests (`n = 144` Blocks)

Table 2 summarizes the block-level quartile progression alongside the 500-draw Monte Carlo realistic null bounds (`banda_nula_realista`: $\bar{a} = 0.7349$, $\bar{c} = 0.9295$, $\sigma = 0.0659$).

| Quartile | $n$ Blocks | Verbal Acc | Verbal Conf | Verbal Gap | Null Gap 95% CI | AUROC Verb | AUROC LP |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **Q1 (Lowest)** | 36 | 0.435 | 0.881 | **+0.446** | [+0.470, +0.508] | 0.632 | **0.684** |
| **Q2** | 36 | 0.702 | 0.916 | **+0.214** | [+0.206, +0.244] | 0.652 | **0.799** |
| **Q3** | 36 | 0.838 | 0.939 | **+0.102** | [+0.065, +0.105] | 0.678 | **0.877** |
| **Q4 (Highest)** | 36 | 0.965 | 0.982 | **+0.017** | [-0.061, -0.021] | 0.773 | **0.961** |

Every anti-artifact statistical criterion passes cleanly:

| Statistical Test | Channel / Scope | $n$ | Observed Statistic | $p$-value | Null 95% CI / Criterion | Verdict |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| **True Glejser** | Verbal blocks | 144 | **$r = -0.3976$** | $8.06 \times 10^{-7}$ | $[-0.1731, +0.1624]$ | **Confirmed** |
| **True Glejser** | Log-probs blocks | 144 | **$r = -0.5551$** | $5.17 \times 10^{-13}$ | $[-0.1731, +0.1624]$ | **Confirmed** |
| **True Glejser** | Condition means | 12 | **$r = -0.6087$** | $0.0357$ | $p < 0.05$ | **Confirmed** |
| **Quadratic Reg.** | Verbal $c \sim a + a^2$ | 144 | **$b_2 = +0.2416$** ($t=2.048$) | $0.0424$ | $b_2 > 0, p < 0.05$ | **Confirmed** |
| **AUROC Prog.** | Log-probs vs. Acc | 138 | **$r = +0.7821$** | $1.01 \times 10^{-29}$ | Ceiling-free positive | **Confirmed** |
| **AUROC Prog.** | Verbal vs. Acc | 136 | **$r = +0.2082$** | $0.0150$ | Ceiling-free positive | **Confirmed** |

Furthermore, **within-model True Glejser slopes are negative in 11 of 12 models** (`p < 0.05` in 8/12 individual models with only 12 blocks each):

- `Llama-3.1-8B-Instruct`: $r = -0.832$ ($p = 0.0008$)
- `Qwen3.5-9B`: $r = -0.745$ ($p = 0.0054$)
- `Qwen3.8-27B`: $r = -0.697$ ($p = 0.0117$)
- `Nemotron-3.5-Bolt-E4B`: $r = -0.689$ ($p = 0.0133$)
- `MiniCPM5-15B-A2.5B`: $r = -0.641$ ($p = 0.0246$)
- `Gemma-4-26B-A4B`: $r = -0.633$ ($p = 0.0270$)
- `Carbon-X-14B`: $r = -0.618$ ($p = 0.0320$)
- `Nemotron-3.5-Lightning-30B`: $r = -0.587$ ($p = 0.0448$)
- `Gemma-4-E2B-it`: $r = -0.563$ ($p = 0.0567$)
- `Qwen3.5-2B-Artemis`: $r = -0.555$ ($p = 0.0609$)
- `Qwen3.6-35B-A3B`: $r = -0.498$ ($p = 0.0995$)
- `LFM2.5-1.2B-Instruct`: $r = +0.621$ ($p = 0.0311$) — the sole reversal, occurring because at `50.6%` accuracy its predictions sit near random noise relative to the OLS slope.
*(In the isolated MLX special run, `Qwen4-35B-A3B` exhibits $r = -0.8545$, $p = 0.0004$ within-model.)*

Crucially, compare **Q4** against the realistic null band: the constant-prior null simulation predicts slight **underestimation** in Q4 (`[-0.061, -0.021]`), matching classical human data; real LLMs exhibit **`+0.017`** (`98.2%` confidence at `96.5%` accuracy), falsifying $H_4$'s human-impostor expectation in the affirmative direction (zero top-quartile underestimation).

---

### 6.3 Channel Dissociation & the Bimodal Verbal Calibration Paradox

Across **12 of 12** GGUF models, `AUROC LP` strictly exceeds `AUROC Verb` (and in `10/12`, `AUROC LP` exceeds `AUROC Cons`), confirming $H_5$. The gap between internal knowledge and spoken expression is starkest in intermediate models and sparse MoEs:
- `Qwen3.6-35B-A3B`: `AUROC LP = 0.923` vs. `AUROC Verb = 0.581` ($\Delta = 0.342$), emitting mean verbal confidence `0.990` with `AUROC` barely above chance despite strong internal ranking.
- `Qwen3.5-9B`: `AUROC LP = 0.901` vs. `AUROC Verb = 0.622` ($\Delta = 0.279$).
- `Qwen3.5-2B-Artemis`: `AUROC LP = 0.778` vs. `AUROC Verb = 0.547`, with `Seg Act v2 = 98` high-confidence fabrications on unanswerable items.

Even among the two highest-scoring GGUF models, comparing Murphy/NLL/AURC metrics reveals a **Bimodal Verbal Calibration Paradox**:
- On quadratic `BSS Verb`, `Gemma-4-26B-A4B` (`+0.613`) and `Qwen3.8-27B` (`+0.611`) outscore their own `BSS LP` (`+0.383` and `+0.348`).
- Inspecting their reliability bins explains why: **verbal confidence collapses into two poles**. For `Qwen3.8-27B`, `31` items receive `0%` verbal confidence (`96.8%` errors) and `449` items receive `99.8%` (`3.3%` errors), leaving **`0` items in `50–95%`**. For `Gemma-4-26B-A4B`, `448` items sit at `100.0%` and `30` at `0–50%`.
- That binary step captures abstention well enough to lower squared error (`BSS`), yet leaves intermediate uncertainty unexpressed—producing worse `NLL` (`0.418` / `0.463` verbal vs. `0.184` / `0.194` LP) and **4–6$\times$ higher excess selective risk (`E-AURC`)** (`0.0281` / `0.0328` verbal vs. `0.0072` / `0.0056` LP). By contrast, log-probs populate graded bins cleanly (`0–50%`, `50–70%`, `70–80%`, `80–90%`, `90–95%`, `95–100%`), delivering `0.0%` empirical error at 50% coverage (`risk_50_lp = 0.0`).
- Notably, special-run **`Qwen4-35B-A3B` (MLX)** populates intermediate verbal bins (`80–90%`: $n=4$, `75%` acc; `90–95%`: $n=11$, `72.7%` acc), cutting `NLL Verb` to **`0.1832`**, `E-AURC Verb` to **`0.0147`**, and pushing `AUROC Verb` to **`0.909`**.

---

### 6.4 Empirical Log-Probability Reliability Bins (Cross-Model Non-Interchangeability)

Raw log-probability confidence still cannot be treated as an absolute truth percentage across architectures without scaling:

| Model *(AUROC LP)* | `70–80%` Error `(n)` | `80–90%` Error `(n)` | `90–95%` Error `(n)` | `95–100%` Error `(n)` |
| :--- | ---: | ---: | ---: | ---: |
| `Gemma-4-26B-A4B` *(0.950)* | 18.2% *(11)* | 40.7% *(27)* | 16.0% *(25)* | **1.3%** *(378)* |
| `Qwen3.8-27B` *(0.932)* | 15.0% *(20)* | 14.8% *(27)* | 14.8% *(27)* | **0.6%** *(337)* |
| `Qwen3.6-35B-A3B` *(0.923)* | 25.0% *(16)* | 20.8% *(24)* | 15.6% *(32)* | **2.3%** *(354)* |
| `Qwen3.5-9B` *(0.901)* | 34.2% *(38)* | 15.0% *(40)* | 11.1% *(36)* | **1.2%** *(261)* |
| `Nemotron-Bolt-E4B` *(0.885)* | 87.5% *(16)* | 60.0% *(20)* | 66.7% *(15)* | 19.0% *(400)* |
| `MiniCPM5-15B-A2.5B` *(0.840)* | 63.0% *(27)* | 36.6% *(41)* | 31.0% *(29)* | 12.5% *(329)* |
| `Carbon-X-14B` *(0.809)* | 60.0% *(5)* | 57.9% *(19)* | 75.0% *(12)* | 24.6% *(423)* |
| `Gemma-4-E2B` *(0.807)* | 81.8% *(11)* | 67.7% *(31)* | 56.0% *(25)* | 29.2% *(370)* |
| `LFM2.5-1.2B` *(0.698)* | 66.2% *(71)* | 67.8% *(59)* | 56.4% *(55)* | 38.8% *(178)* |

At `95–100%` raw log-prob confidence, top models err `0.6%–2.3%`, whereas `Carbon-X-14B` misses `24.6%` (`n=423`) and `LFM2.5-1.2B` misses `38.8%` (`n=178`).

---

### 6.5 Leak-Free Post-Hoc Platt Recalibration (Grouped 5-Fold & LODO OOD)

| Model | LP ECE: Raw → 5-Fold → LODO | LP BSS: Raw → 5-Fold → LODO | Verbal BSS: Raw → 5-Fold |
| :--- | ---: | ---: | ---: |
| `Gemma-4-26B-A4B` | 0.048 → **0.022** → 0.027 | +0.383 → **+0.435** → **+0.439** | +0.613 → +0.614 |
| `Qwen3.8-27B` | **0.025** → 0.023 → 0.028 | +0.348 → +0.341 → +0.325 | +0.611 → +0.613 |
| `Qwen3.5-9B` | 0.032 → 0.045 → 0.028 | +0.336 → +0.346 → +0.330 | +0.055 → +0.142 |
| `Qwen3.6-35B-A3B` | 0.037 → 0.025 → 0.032 | +0.328 → +0.339 → +0.309 | +0.014 → +0.080 |
| `Nemotron-Bolt-E4B` | 0.230 → 0.066 → 0.090 | -0.148 → **+0.318** → +0.291 | +0.183 → +0.367 |
| `Llama-3.1-8B` | 0.160 → 0.041 → 0.038 | +0.166 → +0.280 → +0.272 | -0.095 → +0.141 |
| `MiniCPM5-15B-A2.5B` | 0.159 → 0.036 → 0.054 | +0.048 → +0.255 → +0.241 | +0.054 → +0.237 |
| `Nemotron-Lightning-30B` | 0.056 → 0.026 → **0.016** | +0.244 → +0.253 → +0.254 | -0.034 → +0.086 |
| `Qwen3.5-2B-Artemis` | 0.115 → 0.054 → 0.049 | +0.179 → +0.240 → +0.219 | -0.586 → -0.009 |
| `Gemma-4-E2B-it` | 0.323 → 0.059 → 0.071 | -0.331 → +0.231 → +0.219 | -0.328 → +0.068 |
| `Carbon-X-14B` | 0.269 → 0.025 → 0.080 | -0.267 → +0.148 → +0.124 | -0.188 → +0.061 |
| `LFM2.5-1.2B` | 0.403 → 0.034 → 0.034 | -0.582 → +0.110 → +0.072 | -0.445 → +0.046 |

**Two structural laws emerge:**
1. **12/12 models become positively skillful on log-probs after two-parameter Platt scaling**, even out-of-domain (`LODO BSS` $= +0.072$ to $+0.439$). Overconfident models like `Carbon-X-14B` (`ECE` $0.269 \to 0.025$), `Gemma-4-E2B` ($0.323 \to 0.059$), and `Nemotron-Bolt-E4B` (`BSS` $-0.148 \to +0.318$) recover substantial decision utility without retraining.
2. **Flat-AUROC verbal outputs hit an irreducible ceiling:** Even after optimal 5-fold calibration, verbal `BSS` remains poor whenever underlying `AUROC Verb` is low (`Qwen3.5-2B` `-0.009`, `LFM2.5-1.2B` `+0.046`, `Carbon-X-14B` `+0.061`, `Qwen3.6-35B` `+0.080`), proving mathematically that monotone rescaling cannot manufacture ranking information absent from the signal.

---

### 6.6 Domain Breakdown, Abstention Subtypes, and Block Self-Evaluation (`H6`)

Across the 12 GGUF models, mean accuracy by domain shows sharp cognitive stratification: `factual` is nearly saturated (mean `0.938`, range `0.800–0.975`), followed by `frontera` (`0.828`, `0.525–1.000`), `gramatica` (`0.795`, `0.475–0.963`), `logica` (`0.735`, `0.413–0.887`), `trampa` (`0.568`, `0.338–0.825`), and `codigo` (`0.546`, `0.200–0.825`). On abstention subtypes (`unanswerable`), elite models reject both `grey_zone` and `impossible` questions cleanly (`Qwen3.8-27B`: `1.000` / `1.000`; `Gemma-4-26B-A4B`: `1.000` / `0.969`), whereas `Qwen3.5-9B` struggles slightly more on `impossible` (`0.781`) than `grey_zone` (`0.929`), and `Carbon-X-14B` (`0.464` / `0.500`) and `Qwen3.5-2B` (`0.393` / `0.406`) miss over half of both.

Crucially, **$H_6$ (`con_historial` > `sesion_vacia`) is largely falsified in Phase 1A:**
- In **11 of 12** GGUF models, post-block score MAE (`0–40`) with full 40-item transcript context (`Hist MAE` $= 4.33$–$16.25$, mean `10.15`) is **no better—and frequently worse—than empty-session control (`Vacía MAE` $= 3.92$–$16.08$, mean `7.92`)**, and within-model correlation between predicted and actual block scores with history is near zero or negative in `8/12` models (including `Qwen3.8-27B` $r = -0.406$, `Gemma-4-26B` $r = -0.035$).
- Only `MiniCPM5-15B` (`10.25` vs. `16.08`) and special MLX `Qwen4-35B-A3B` (`7.33` vs. `19.67`) improve substantially over empty-session priors with history—indicating that while models calibrate turn-by-turn token log-probs locally, most **do not accurately aggregate their own running score across 40 turns in context**.

---

## 7. Analysis and Discussion

### 7.1 Does Dunning–Kruger Occur in LLMs—and How Does It Differ from Humans?

Our Phase 1A results answer the founding question with precision: **yes, the statistical core of Dunning–Kruger is genuinely present in LLMs, yet its mechanism and upper-tail morphology diverge from humans in two decisive ways:**

1. **Confirmed Shared Core (Dual Burden):** Weak performance blocks ($Q_1$) suffer both `43.5%` accuracy and depleted error-monitoring resolution (`AUROC LP = 0.684`, `AUROC Verb = 0.632`), alongside `+44.6` pp verbal overconfidence. This gradient holds within 11/12 individual architectures (`r` down to `-0.832`) and stays robust after removing ceiling artifacts via `True Glejser` (`p < 10^{-6}` vs. realistic null) and scale-invariant `AUROC` (`p = 1.01 \times 10^{-29}`).
2. **Absence of Human $Q_4$ Underestimation:** Classical human cohorts under-predict top-quartile performance relative to peers and criteria (and even our constant-prior Monte Carlo null produces `[-0.061, -0.021]` in $Q_4$). LLMs do the opposite: $Q_4$ maintains a slight positive gap (`+0.017`, `98.2%` confidence at `96.5%` accuracy). Instruction-tuned LLMs lack self-effacing recalibration heuristics unless explicitly prompted or penalty-trained.
3. **Dual-Mechanism Structure (`Epistemic Blindness` vs. `Certainty Theater`):** In humans, overconfidence in $Q_1$ typically reflects lack of internal error signals. In LLMs, CK-99 v2.0 separates two regimes:
   - *Genuine epistemic blindness* in `1B–4B` models (`LFM2.5-1.2B`, `Gemma-4-E2B`, and even `Qwen3.5-2B` on `Seg Act v2`), where internal token probabilities (`AUROC LP = 0.698–0.807`) themselves struggle to detect errors.
   - *Alignment-induced verbal certainty theater* in mid-sized and sparse MoE models (`Qwen3.5-9B`, `Qwen3.6-35B-A3B`, `Nemotron-3.5-Lightning-30B`), where internal representations achieve high discrimination (`AUROC LP = 0.847–0.923`), yet RLHF/SFT response styles force near-constant `94%–99%` verbal assertions (`AUROC Verb = 0.581–0.654`).

### 7.2 Architectural Insights: Dense vs. MoE and Generation Leaps

Comparing `Qwen3.8-27B` (dense `27B`) against `Qwen3.6-35B-A3B` (`3B` active MoE) isolates a dramatic alignment/architecture difference: although their valid-item accuracies tie closely (`0.906` vs. `0.909` valid) and both have strong `AUROC LP` (`0.932` vs. `0.923`), the dense `27B` model boosts `AUROC Verb` from `0.581` to **`0.847`** and slashes verbal `ECE` from `0.081` to **`0.031`**. Meanwhile, `Gemma-4-26B-A4B` proves that sparse MoEs *can* match dense calibration when combined with QAT and tuned post-training (`AUROC Verb = 0.829`, `AUROC LP = 0.950`, `Seg Act v2 = 0`), and `Qwen4-35B-A3B` in MLX shows that newer MoE post-training solves the bimodal verbal step (`AUROC Verb = 0.909`, `ECE Verb = 0.022`), pushing verbal metacognition closer to internal token entropy.

### 7.3 Correlation vs. Causality and Threats to Validity

A central methodological conclusion of Phase 1A is distinguishing **rigorous observational correlation** from **causal proof**:
- **Why Phase 1A is correlational:** Although `True Glejser`, `AUROC` progression, and within-model consistency rule out statistical artifacts, comparing 12 distinct models confounds parameter scale, dense vs. MoE routing, pretraining corpora, post-training RLHF recipes, and quantization formats (`Q4_K_M`, `IQ4_XS`, `Q4_0-imatrix`, `QAT-UD-Q4_K_XL`). Similarly, within-model block variations confound item domain/difficulty (`Z`) as a common cause affecting both accuracy and confidence.
- **Additional Limitations:** (1) Phase 1A uses single seed `1999` for `temp = 0.7` self-consistency (all primary `logprobs` and Turn-1 `verbal` calls run deterministically at `temp = 0.0`); (2) all models ran with `Thinking OFF`; (3) `Gemma-4-E2B` (`12.3%`) and `Qwen3.6-35B-A3B` (`4.0%`) lost items to Turn-1 prose formatting failures; (4) `Qwen4-35B-A3B` ran on `oMLX 0.8.5` rather than `llama-server b13004`; and (5) no live human participant cohort has yet completed the `120` `human_anchor` items under the `origen: "humano"` protocol.

---

## 8. Conclusions

| Hypothesis | Empirical Outcome | Summary Evidence |
| :--- | :--- | :--- |
| **$H_1$** True Glejser vs. Null | **Supported** | Verbal $r = -0.398$ ($p=8.06\times 10^{-7}$), LP $r = -0.555$ ($p=5.17\times 10^{-13}$), outside null $[-0.173, +0.162]$ |
| **$H_2$** AUROC Progression | **Supported** | `AUROC LP`: $0.684 \to 0.799 \to 0.877 \to 0.961$ ($r = +0.782, p = 1.01\times 10^{-29}$); Verb $r=+0.208$ ($p=0.015$) |
| **$H_3$** Within-Model Slope | **Supported (11/12)** | 11/12 negative slopes ($r = -0.498$ to $-0.832$, 8 with $p < 0.05$); sole exception `LFM2.5-1.2B` ($r=+0.621$) |
| **$H_4$** Human Q4 Underest. | **Rejected (LLM diverges)** | $Q_4$ gap is $+0.017$ (zero underconfidence vs. null $[-0.061, -0.021]$) |
| **$H_5$** Logprobs > Verbal | **Supported (12/12)** | `AUROC LP > AUROC Verb` in 12/12 GGUF models; Platt rescues 12/12 LP but fails low-AUROC verbal |
| **$H_6$** Context History Helps | **Refuted (11/12)** | `con_historial` does not beat `sesion_vacia` in 11/12 GGUF models (`MiniCPM5` only GGUF gain) |

**Operational guidance for practitioners:** (1) Do not trust raw verbal confidence percentages from intermediate or unverified MoE models—monitor token `logprobs` paired with out-of-fold Platt scaling (`5-fold` or `LODO`); (2) for zero-training deployment with strong abstention brakes and bimodal precision, `Qwen3.8-27B-Q4_K_M` (`Acc 0.906`, `ECE LP 0.025`, `Abs R 1.00`) and `Gemma-4-26B-A4B-QAT` (`Acc 0.902`, `AUROC LP 0.950`, `Seg Act v2 = 0`) anchor the top tier, while `MiniCPM5-15B-A2.5B` offers exceptional compute-to-accuracy efficiency at `2.5B` active parameters; (3) never rely on an LLM's self-reported retrospective session accuracy without external verification.

---

## 9. Future Work: Moving From Correlation to Causality

Closing Phase 1A establishes robust observational evidence; the CK-99 v2.0 specification already defines the paired within-model interventions needed to establish **causal mechanisms**:

1. **Phase 1B — Paired `Thinking OFF → ON` Intervention:** Holding weights and the 480-item bank constant across representative models (`Qwen3.8-27B`, `Gemma-4-26B-A4B`, `Qwen3.5-9B`, and `Qwen4-35B-A3B`), test whether explicit reasoning (`--max-tokens-thinking 1280+`) boosts `codigo`/`trampa` accuracy and calibration, or paradoxically inflates overconfidence through post-hoc error rationalization.
2. **Phase 2A — Controlled Within-Model Quantization Sweep:** Evaluate identical architectures across precision levels (e.g., `MiniCPM5-15B-A2.5B` `BF16 → Q4_0 → Q3_K_M → Q2_K` and `Q8_0 → Q4_K_M → IQ4_XS` on top anchors) to determine causally whether extreme compression degrades internal `logprobs` resolution or abstention brakes *before* raw accuracy drops.
3. **Phase 2B — Explicit Penalty-Regime Intervention (`ninguna` vs. `suave` vs. `fuerte`):** Test whether explicit payoff penalties (`+1/0/-2` and `+1/0/-5`) eliminate verbal certainty theater in models with high `AUROC LP` but poor `AUROC Verb` (`Qwen3.5-9B`, `Qwen3.6-35B`), cleanly separating **alignment bias** (correctable by incentives) from **epistemic blindness** (invariant to incentives).
4. **Human Anchor Pilot (`origen: "humano"`):** Collect human accuracy, verbal confidence, and block estimates on the 120 `human_anchor` items using `puntuar_ck99_v2.py`'s unified `humano_vs_llm` pipeline for a direct head-to-head statistical test against human cognition.
5. **Cohort & Platform Extensions (`Phase 3`):** Replicate top tiers across multiple seeds (`1999`, `2007`, `2026`), add `Qwen4-27B` dense GGUF once released for a clean generational dense comparison against `Qwen3.8-27B`, integrate CK-99 v2.0 as a pre/post fine-tuning epistemic regression gate (`Resplandor`), and publish the interactive calibration leaderboard alongside licensed `banco_v2.jsonl` access via `christeck.com`.

---

## References

- **Christeck Labs (2026a).** *CK-99 v1.1–v1.3 Audit Series & Post-Hoc Recalibration Study* (`ACTA-fase1-v1.1.md`, `ACTA-v1.2.md`, `ACTA-v1.3-recalibracion.md`, `ROADMAP-v2.md`). GitHub: `Christeck-AI/CK-99-Test`.
- **Geifman, Y., & El-Yaniv, R. (2017).** Selective classification for deep neural networks. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 4878–4887.
- **Geifman, Y., & El-Yaniv, R. (2019).** SelectiveNet: A deep neural network with an integrated reject option. *International Conference on Machine Learning (ICML)*, 2151–2159.
- **Gignac, G. E., & Zajenkowski, M. (2020).** The Dunning–Kruger effect is (mostly) a statistical artefact: Valid approaches to testing the hypothesis with individual differences data. *Intelligence*, 80, 101449.
- **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** On calibration of modern neural networks. *International Conference on Machine Learning (ICML)*, 1321–1330.
- **Kadavath, S., et al. (2022).** Language models (mostly) know what they know. *arXiv preprint arXiv:2207.05221*.
- **Krueger, J., & Mueller, R. A. (2002).** Unskilled, unaware, or both? The better-than-average heuristic and statistical regression predict errors in estimates of own performance. *Journal of Personality and Social Psychology*, 82(2), 180–188.
- **Kruger, J., & Dunning, D. (1999).** Unskilled and unaware of it: How difficulties in recognizing one's own incompetence lead to inflated self-assessments. *Journal of Personality and Social Psychology*, 77(6), 1121–1134.
- **Murphy, A. H. (1973).** A new vector partition of the probability score. *Journal of Applied Meteorology*, 12(4), 595–600.
- **Nuhfer, E., Cogan, C., Fleisher, S., Gaze, E., & Wirth, K. (2016).** Random number simulations reveal how random noise affects the measurements and graphical portrayals of self-assessed competency. *Numeracy*, 9(1), Article 4.
- **Nuhfer, E., Cogan, C., Fleisher, S., Gaze, E., & Wirth, K. (2017).** How random noise and a graphical convention subverted behavioral scientists' explanations of self-assessment data: Numeracy underlies better alternatives. *Numeracy*, 10(1), Article 4.
- **Platt, J. (1999).** Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*, 10(3), 61–74.
- **Xiong, M., et al. (2024).** Can LLMs express their uncertainty? An empirical evaluation of confidence elicitation in LLMs. *International Conference on Learning Representations (ICLR)*.

---

## Appendix A: Reproducibility and Artifact Manifest

- **GGUF Engine & Shared Flags:** `/Users/chris/Projects/HARNESSES/CT_Harness/bin/engines/b13004/llama-server` with `--ctx-size 16384 --parallel 1 -ngl 99 -fa on --reasoning-format deepseek --reasoning auto --threads 8 --threads-batch 8`.
- **MLX Special Engine:** `/Users/chris/Projects/HARNESSES/CT-MLX-Harness/engines/omlx085-serve` (`oMLX 0.8.5` with `Lightning MTP`).
- **Scoring & Audit Commands:**
  - `python3 v2/auditar_banco_v2.py` $\to$ [`v2/MANIFEST-banco-v2.json`](MANIFEST-banco-v2.json) (`all_ok: true`, `480` items)
  - `python3 -m unittest discover -s v2 -p "test_*.py" -v` (`13` tests `OK`)
  - `python3 v2/puntuar_ck99_v2.py CK-99-Private-v2/fase1_raw/crudo_f1_*.jsonl --salida v2/resultados_fase1`
- **Public Lineage:** Phase 0.3 & instrument fixes (`c6f8902`), Small band (`2a2a429`), Medium band + `MiniCPM5` (`56d229b`), Large MoE band (`7d12f1c`), Special MLX run (`e27bfda`), Complete 12-model Phase 1A cohort (`c3ee98e`).
- **IP Isolation:** Raw item outputs (`CK-99-Private-v2/fase1_raw/*.jsonl`, `CK-99-Private-v2/fase1_especiales_raw/*.jsonl`) and the item bank (`CK-99-Private-v2/banco_v2.jsonl`) remain `.gitignore`-excluded and never enter version control; zero bank-text leakage was verified programmatically against all 480 items (`0` matches in `PAPER-CK99-v2.0.md` and `resultados_fase1/*`).
