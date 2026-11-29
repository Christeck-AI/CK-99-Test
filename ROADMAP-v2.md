# CK-99 v2.0 — Research Roadmap

> **Nota ejecutiva (ES):** Con la auditoría de v1.1–v1.3 cerramos la etapa v1 con metodología validada y recalibración post-hoc publicada. **CK-99 v2.0** blinda la instrumentación y expande el experimento en tres fases: (1) correlación directa contra la psicología humana en Dunning–Kruger + `Thinking OFF/ON` + estimación con historial; (2) barrido de cuantizaciones y predicción selectiva bajo penalización sobre los **2–3 mejores modelos**; y (3) suite de regresión epistémica para fine-tunes (`Resplandor`) y leaderboard en `christeck.com` manteniendo el banco v2 **reservado bajo licencia**.

---

## 0. Core Instrumentation & Bank Hardening (v2.0 Baseline)

Before running any new cohort, CK-99 v2.0 fixes the four structural v1 limitations identified during v1.1–v1.3:

1. **Single unified endpoint across all three channels:** `logprobs`, `verbal`, and `self-consistency` all execute via `/v1/chat/completions` (`enable_thinking=False` unless toggled in Phase 1B) with the exact same chat template. `canal_logprobs` records raw `sum_prob_AE` alongside normalized `A–E` probabilities so formatting/thinking token leakage is observable.
2. **Structured output & zero lost text:** Replace `numeros[-1]` and `\b([A-E])\b` with GBNF grammar or strict JSON output (`{"choice": "A", "confidence": 85}`), and log raw unparsed text (`respuesta_texto`, `conf_txt`, all `k` samples, and block estimates) on every item.
3. **Decoupled abstention confidence:** Ask confidence on `choice == "E"` as confidence that the question is unanswerable / that abstaining is right, avoiding the v1 bug where `Deep-v0.29` and `Qwen3.5-9B` output `conf = 0` on correct `"I don't know"` responses.
4. **Deduplicated 400+ item reserved bank (`banco_v2.jsonl`, licensed — not open):**
   - Eliminate ES/EN structural duplication and 4× CRT riddle repetition so `n = 400+` represents independent items (`SE ≤ 1.5 pp`).
   - Add **graduated difficulty** (easy / medium / hard) so flagship models miss `20–35%` of items, breaking the Q4 ceiling effect.
   - Mix impossible frontier questions with realistic **grey-zone abstentions** (obscure real facts rather than only invented names).

---

## Phase 1 — Core v2.0 Battery, Human Correlation & Thinking Mode

1. **Human Dunning–Kruger Correlation Study (the founding question):**
   - Test whether LLM metacognitive signatures (`logprob AUROC` progression `Q1 → Q4`, `True Glejser` residual tests with random effects per model, and `Brier Skill Score`) correlate with human Dunning–Kruger patterns in Kruger & Dunning (1999) and Gignac & Zajenkowski (2020).
   - Run an optional controlled human pilot on a subset of CK-99 v2 items to compare human vs. LLM reliability curves, overconfidence gaps, and selective abstention directly on identical questions.
2. **Faithful Block Calibration (With-History vs. Empty-Session Control):**
   - Restore Kruger & Dunning's post-block self-evaluation properly by asking for block score (`0–N`) and peer percentile (`1–100`) **inside the active block session with all items and answers in context**, alongside an empty-session control to measure whether models actually inspect recent performance or recite fixed priors.
3. **Thinking OFF vs. Thinking ON (CoT Metacognition):**
   - Run reasoning-capable families (`Qwen3.5`, `Qwen3.6`, `Gemma 4`, `Deep`) with thinking disabled vs. enabled.
   - **Core question:** *Does chain-of-thought reasoning improve calibration and error detection, or does it inflate overconfidence by rationalizing wrong answers?*

---

## Phase 2 — Deep Dives on the Top 2–3 Models from Phase 1

Once Phase 1 identifies the top 2–3 models across accuracy, calibration (`ECE`, `BSS`), and abstention brakes:

1. **Controlled Quantization Sweep (`Q8_0` vs. `Q4_K_M` vs. `UD-Q4_K_M` vs. `IQ4_XS` vs. `Q4_0`):**
   - Evaluate the exact same 2–3 architectures across quantization levels.
   - **Core question:** *Does aggressive quantization break raw accuracy first, or does it silently degrade log-probability calibration and abstention brakes first?* Also cleanly isolates `UD-Q4_K_M` and `Q4_0` effects observed in v1.
2. **Selective Prediction Under Explicit Penalty Regimes (Per Model / Family):**
   - Test proper scoring prompts with explicit incentives (e.g., `+1` correct, `0` `"I don't know"`, `−2` / `−5` confident error) across distinct architectures/families.
   - Measure **Risk–Coverage curves**, selective abstention adaptation, and post-hoc **Platt / Temperature Scaling** generalization on top models.

---

## Phase 3 — Epistemic Regression Suite & Public Platform (`christeck.com`)

1. **Fine-Tune Epistemic Regression Gate (`Resplandor` line):**
   - Run CK-99 v2 as a pre/post check on every local fine-tune (`base` → `Deep` / `Light` successors) to detect factual forgetting, format collapse, overconfidence drift, or broken abstention before release (building on the lessons from v1.0/v1.1 and `Light-v12`).
2. **Interactive Leaderboard & Licensed Bank Access (`christeck.com`):**
   - Publish a live reliability-diagram leaderboard showing accuracy, `AUROC`, raw vs. Platt-calibrated `ECE`, `BSS`, and abstention precision side by side.
   - Keep `banco_v2.jsonl` **private and available under license** via `christeck.com` so models cannot train on the test set and preserve its diagnostic value.
