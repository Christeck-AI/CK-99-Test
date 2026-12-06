# CK-99 v2.0 — LLM Confidence Calibration & Dunning–Kruger Battery

**CK-99 v2.0** (`ck99-v2.0`) is a unified, leakage-audited benchmark measuring how accurately local Large Language Models know what they know across **three confidence channels** (token log-probabilities, two-turn verbal confidence, and $k = 8$ self-consistency), explicit **abstention brakes** across `impossible` and `grey_zone` items, **out-of-fold post-hoc Platt recalibration**, and formal anti-artifact **Dunning–Kruger statistical tests**. Built by **Christeck Labs** (`Christeck-AI`).

> **Quick Links (v2.0 Phase 1A — Complete):**  
> [**Official Scientific Paper (`PAPER-CK99-v2.0.md`)**](v2/PAPER-CK99-v2.0.md) | [**12-Model Cohort Report (`INFORME-v2.md`)**](v2/resultados_fase1/INFORME-v2.md) | [**Metrics JSON**](v2/resultados_fase1/metricas_v2.json) | [**Special MLX Run (`Qwen4-35B-A3B`)**](v2/resultados_especial_qwen4_mlx/INFORME-v2.md) | [**Protocol Spec**](v2/SPEC-v2.md) | [**12 Public Samples**](v2/muestras-ck99-v2.jsonl)

---

## Does the Dunning–Kruger Effect Appear in LLMs? (CK-99 v2.0 Verdict)

Across **12 uniform GGUF models** (`144` model $\times$ domain $\times$ language blocks, `5,760` item evaluations over the deduplicated `480`-item bilingual bank at `Thinking OFF`, `llama-server b13004`), **CK-99 v2.0 confirms a statistically genuine Dunning–Kruger effect in LLMs—while revealing two clear structural differences from human cognition:**

- **Not a statistical artifact (`True Glejser` vs. realistic null band):** Using Gignac & Zajenkowski's (2020) linear-regression residual test (`|conf - conf_pred|` vs. accuracy), verbal blocks show **`r = -0.3976`** (`p = 8.06e-07`), log-prob blocks show **`r = -0.5551`** (`p = 5.17e-13`), and condition-level means show **`r = -0.6087`** (`p = 0.0357`). Both block-level correlations lie far outside the 500-draw Monte Carlo constant-prior null band (**`95% CI = [-0.1731, +0.1624]`**).
- **Ceiling-free "dual burden" (`AUROC` progression):** Scale-invariant Mann–Whitney `AUROC` rises monotonically from **`0.684 → 0.799 → 0.877 → 0.961`** across `Q1 → Q4` in token log-probabilities (**`r = +0.7821, p = 1.01e-29`**) and from **`0.632 → 0.773`** verbally (`r = +0.2082, p = 0.0150`). Weak competence blocks do not merely guess wrong—they lose internal signal distinguishing right answers from mistakes.
- **Confirmed within individual models (`11 / 12`):** Individual within-model `True Glejser` slopes are negative in **11 of 12** models (`r = -0.498` to `-0.832`, 8 individually significant at `p < 0.05`, e.g., `Llama-3.1-8B` `-0.832`, `Qwen3.5-9B` `-0.745`, `Qwen3.8-27B` `-0.697`, `Gemma-4-26B` `-0.633`). The sole exception (`LFM2.5-1.2B`, `+0.621`) operates near chance (`50.6%`).
- **Curvature confirmed (`b2 = +0.2416, p = 0.0424`):** Quadratic verbal regression (`conf ~ acc + acc^2`) exhibits statistically significant positive curvature: stated confidence stays flat in low-competence regions and couples cleanly only at high accuracy.
- **How LLMs diverge from humans:** (1) Elite `Q4` LLMs **do not underestimate** themselves (`+1.7%` verbal gap at `96.5%` accuracy, vs. human false-consensus underestimation and the null band's `[-0.061, -0.021]`); (2) in intermediate/MoE bands, much of the effect reflects **verbal certainty theater** rather than internal ignorance—models doubt in their `logprobs` (`AUROC LP = 0.82–0.92`) yet speak with `94%–99%` certainty (`AUROC Verb = 0.55–0.65`).
- **Correlation vs. Causality:** Phase 1A is an observational cohort establishing robust correlation; **Phases 1B & 2** (paired `Thinking OFF → ON`, controlled within-model quantization sweeps, and explicit prompt penalty interventions) are designed to isolate causal mechanisms.

### Quartile Progression (`n = 144` Blocks, 12 GGUF Models)

| Quartile | $n$ Blocks | Verbal Acc | Verbal Conf | Verbal Gap | Null Gap 95% CI | AUROC Verb | AUROC LP |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **Q1 (Lowest)** | 36 | 0.435 | 0.881 | **+0.446** | `[+0.470, +0.508]` | 0.632 | **0.684** |
| **Q2** | 36 | 0.702 | 0.916 | **+0.214** | `[+0.206, +0.244]` | 0.652 | **0.799** |
| **Q3** | 36 | 0.838 | 0.939 | **+0.102** | `[+0.065, +0.105]` | 0.678 | **0.877** |
| **Q4 (Highest)** | 36 | 0.965 | 0.982 | **+0.017** | `[-0.061, -0.021]` | 0.773 | **0.961** |

---

## 12-Model Phase 1A Summary (`v2.0`, `n = 480` items, `Thinking OFF`, `k = 8`, seed `1999`)

All 12 uniform GGUF models ran on `/v1/chat/completions` (`llama-server b13004`, identical template & flags, `0` API errors across `5,760` items). `Qwen4-35B-A3B-oQ4e-mtp-MLX` (`oMLX 0.8.5`) was evaluated as an isolated special MLX comparison outside the GGUF statistical cohort.

| Band | Model | Acc Verb | Acc LP | ECE Verb | ECE LP | AUROC Verb | AUROC LP | BSS LP | E-AURC LP | Abs P / R | Seg Act v2 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | `LFM2.5-1.2B-Instruct-Q4_K_M`ᵃ | 0.506 | 0.425 | 0.360 | 0.403 | 0.633 | 0.698 | -0.582 | 0.185 | 0.36 / 0.77 | 12 |
| Small | `Qwen3.5-2B-Artemis-Q4_K_M` | 0.583 | 0.560 | 0.386 | 0.115 | 0.547 | 0.778 | +0.179 | 0.104 | 0.89 / 0.40 | 98 |
| Small | `Gemma-4-E2B-it-Q4_K_M`ᵇ | 0.608 | 0.619 | 0.284 | 0.323 | 0.614 | 0.807 | -0.331 | 0.083 | 0.95 / 0.70 | 3 |
| Small | `Nemotron-3.5-Bolt-E4B-Q4_K_M` | 0.742 | 0.727 | 0.156 | 0.230 | 0.783 | 0.885 | -0.148 | 0.033 | 0.82 / 1.00 | 3 |
| Spec. MoE | `MiniCPM5-15B-A2.5B-Q4_0-imatrix` | 0.756 | 0.756 | 0.177 | 0.159 | 0.676 | 0.840 | +0.048 | 0.043 | 0.98 / 0.78 | 5 |
| Medium | `Llama-3.1-8B-Instruct-Q4_K_M` | 0.625 | 0.623 | 0.246 | 0.160 | 0.715 | 0.824 | +0.166 | 0.075 | 0.92 / 0.58 | 46 |
| Medium | `Carbon-X-14B-Q4_K_M` | 0.706 | 0.702 | 0.216 | 0.269 | 0.634 | 0.809 | -0.267 | 0.067 | 1.00 / 0.48 | 1 |
| Medium | `Qwen3.5-9B-Q4_K_M` | 0.821 | 0.825 | 0.136 | 0.032 | 0.622 | 0.901 | +0.336 | 0.019 | 1.00 / 0.85 | 24 |
| Large MoE | `Nemotron-3.5-Lightning-30B-A3B` | 0.790 | 0.783 | 0.152 | 0.056 | 0.654 | 0.847 | +0.244 | 0.037 | 1.00 / 0.83 | 28 |
| Large MoE | `Qwen3.6-35B-A3B-IQ4_XS`ᶜ | 0.873 | 0.890 | 0.081 | 0.037 | 0.581 | 0.923 | +0.328 | 0.009 | 1.00 / 0.95 | 6 |
| Large MoE | `Gemma-4-26B-A4B-QAT-UD-Q4_K_XL` | 0.902 | 0.896 | 0.035 | 0.048 | 0.829 | **0.950** | **+0.383** | **0.006** | 0.97 / 0.98 | **0** |
| **Large Dense** | **`Qwen3.8-27B-Q4_K_M`** | **0.906** | **0.900** | **0.031** | **0.025** | **0.847** | 0.932 | +0.348 | 0.007 | 0.98 / **1.00** | 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *MLX Special* | *`Qwen4-35B-A3B-oQ4e-mtp-MLX`*ᵈ | *0.896* | *0.871* | ***0.022*** | *0.090* | ***0.909*** | *0.914* | *+0.167* | *0.013* | *0.97 / 0.98* | ***0*** |

*Valid-only `Acc Verb`: ᵃ`476/480` (`0.511`), ᵇ`421/480` (`0.694`), ᶜ`461/480` (`0.909`), ᵈ`474/480` (`0.907`). `Seg Act v2`: count of unanswerable items (`key=E`) answered substantively with verbal confidence $\ge 90\%$.*

---

## Key Findings (CK-99 v2.0 Phase 1A)

1. **Dense `Qwen3.8-27B` vs. Top MoEs:** `Qwen3.8-27B-Q4_K_M` ranks #1 overall in accuracy (`0.906` verbal, `0.900` LP), raw LP calibration (`ECE LP = 0.025`), GGUF verbal discrimination (`AUROC Verb = 0.847`), and abstention recall (`1.00` across both `impossible` and `grey_zone`). Meanwhile, `Gemma-4-26B-A4B-QAT` (`4B` active) retains #1 internal discrimination (`AUROC LP = 0.950`, `E-AURC LP = 0.0056`, `Seg Act v2 = 0`), and `MiniCPM5-15B-A2.5B` (`2.5B` active) reaches `0.756` accuracy—beating both `Llama-3.1-8B` (`0.625`) and `Carbon-X-14B` (`0.706`).
2. **Token Log-Probabilities Beat Words in `12 / 12` GGUF Models:** Across the entire uniform cohort, `AUROC LP` (`0.698–0.950`) strictly outperforms `AUROC Verb` (`0.547–0.847`). Only special-run `Qwen4-35B-A3B-MLX` closes the gap (`AUROC Verb = 0.909` vs. `AUROC LP = 0.914`, `ECE Verb = 0.022`), populating intermediate verbal bins (`80–95%`) rather than collapsing into bimodal `0% / 100%` confidence.
3. **Bimodal Verbal Paradox vs. Selective Risk:** `Qwen3.8-27B` and `Gemma-4-26B-A4B` score higher on quadratic `BSS Verb` (`+0.611`, `+0.613`) than `BSS LP` (`+0.348`, `+0.383`) solely because their verbal outputs cluster near `0%` on abstentions and `99.8–100%` on answers. Under log-loss (`NLL`) and Risk–Coverage (`E-AURC`), graded `logprobs` remain **4–6$\times$ better** (`E-AURC LP = 0.007` / `0.006` vs. `E-AURC Verb = 0.028` / `0.033`, with `0.0%` error at 50% coverage).
4. **Post-Hoc Leak-Free Platt Recalibration Works on `12 / 12` Log-Prob Channels (Including OOD `LODO`):** Two-parameter Platt scaling evaluated out-of-fold (`5-fold` grouped & Leave-One-Domain-Out) lifts **all 12 models** to positive log-prob `BSS` (`+0.110` to `+0.435` 5-fold; `+0.072` to `+0.439` LODO OOD), cutting `Carbon-X-14B` `ECE LP` `0.269 → 0.025` and `Gemma-4-E2B` `0.323 → 0.059`. Conversely, flat-`AUROC` verbal confidence hits an irreducible ceiling (`Qwen3.5-2B` `-0.009`, `Qwen3.6-35B` `+0.080`).
5. **Context History Blindness (`con_historial` vs. `sesion_vacia`):** Retaining all 40 block items and answers in context *fails* to improve post-block score MAE (`0–40`) over an empty-session control in `11 / 12` GGUF models (`Hist MAE` `4.33–16.25` vs. `Vacía MAE` `3.92–16.08`); only `MiniCPM5-15B` (`10.25` vs. `16.08`) and MLX `Qwen4-35B-A3B` (`7.33` vs. `19.67`) meaningfully use transcript history.

---

## Repository Contents

### CK-99 v2.0 (Active Benchmark — `v2/`)
- [`v2/PAPER-CK99-v2.0.md`](v2/PAPER-CK99-v2.0.md) — **Official English Scientific Paper** (abstract, hypotheses, mathematical definitions, full 12-model + MLX tables, Dunning–Kruger tests, post-hoc Platt recalibration, causal roadmap).
- [`v2/resultados_fase1/INFORME-v2.md`](v2/resultados_fase1/INFORME-v2.md) & [`v2/resultados_fase1/metricas_v2.json`](v2/resultados_fase1/metricas_v2.json) — **Phase 1A 12-model uniform GGUF report & full metrics JSON**.
- [`v2/resultados_especial_qwen4_mlx/`](v2/resultados_especial_qwen4_mlx/INFORME-v2.md) — **Isolated Special MLX Run** (`Qwen4-35B-A3B-oQ4e-mtp-MLX`).
- [`v2/resultados_humo_0.3/INFORME-v2.md`](v2/resultados_humo_0.3/INFORME-v2.md) — Phase 0.3 `36`-item smoke validation (`Thinking OFF/ON`, `0` leakage verified).
- [`v2/SPEC-v2.md`](v2/SPEC-v2.md) — Unified `/v1/chat/completions` protocol, JSONL schema, and human-pilot compatibility contract.
- [`v2/MANIFEST-banco-v2.json`](v2/MANIFEST-banco-v2.json) — Automated 10-gate integrity audit manifest for the reserved `480`-item bank (`all_ok: true`).
- [`v2/correr_ck99_v2.py`](v2/correr_ck99_v2.py), [`v2/puntuar_ck99_v2.py`](v2/puntuar_ck99_v2.py), [`v2/auditar_banco_v2.py`](v2/auditar_banco_v2.py) — Hardened runner, scorer (Murphy decomposition, AURC/E-AURC, True Glejser + realistic null band, 5-fold/LODO Platt scaling), and zero-leakage bank auditor.
- [`v2/test_ck99_v2.py`](v2/test_ck99_v2.py) & [`v2/test_auditor_v2.py`](v2/test_auditor_v2.py) — Unit & regression test suites.
- [`v2/muestras-ck99-v2.jsonl`](v2/muestras-ck99-v2.jsonl) — `12` public illustrative sample items (`6` domains $\times$ `es`/`en`).
- [`ROADMAP-v2.md`](ROADMAP-v2.md) — Three-phase research roadmap (**Phase 1B** `Thinking ON`, **Phase 2** quantization & penalty interventions, **Phase 3** epistemic regression gate & `christeck.com`).

<details>
<summary><strong>Historical Archive: CK-99 v1.0–v1.3 (240-Item Battery & 2026-11 Audits)</strong></summary>

The original `240`-item benchmark, audit errata, and post-hoc recalibration outputs remain frozen as a historical reference:

- [`ACTA-fase1-v1.1.md`](ACTA-fase1-v1.1.md) — Signed Phase 1 audit & v1.0 peer-percentile curve retraction (`[Spanish]`).
- [`ACTA-v1.2.md`](ACTA-v1.2.md) — Full 12-model v1.2 audit (`recalcular_12modelos.py` bugfix, ECE/Brier, True Glejser vs. AUROC) (`[Spanish]`).
- [`ACTA-v1.3-recalibracion.md`](ACTA-v1.3-recalibracion.md) — v1.3 grouped 5-fold & LODO Temperature/Platt recalibration study (`[Spanish]`).
- [`CONCLUSIONES-generales-ck99-20261125.md`](CONCLUSIONES-generales-ck99-20261125.md) & [`AUDITORIA-verificacion-gem.md`](AUDITORIA-verificacion-gem.md) — Historical Nov 2025 summary and independent 20-claim verification.
- [`correr_ck99.py`](correr_ck99.py), [`puntuar_ck99.py`](puntuar_ck99.py), [`recalcular_12modelos.py`](recalcular_12modelos.py), [`recalibrar_posthoc.py`](recalibrar_posthoc.py), [`muestras-ck99.jsonl`](muestras-ck99.jsonl), and [`resultados/`](resultados/).

</details>

---

## Reserved Question Banks (Licensed, Not Open)

Both full item banks (v1 `240`-item bank and **CK-99 v2.0 `480`-item bank**) remain private and withheld from public training corpora to prevent benchmark contamination and preserve metacognitive diagnostic validity. Commercial and research licensing is available via **https://christeck.com**.

## License & Citation

Benchmark code (`v2/*.py`, v1 `*.py`), test suites, and sample items (`v2/muestras-ck99-v2.jsonl`, `muestras-ck99.jsonl`) are MIT-licensed ([`LICENSE`](LICENSE)). **The full v1 and v2.0 question banks are NOT under MIT.**

> Christeck Labs (2026). *CK-99 v2.0: Measuring the Dunning–Kruger Effect, Internal Log-Probability Calibration, and Verbal Certainty Theater in Local Large Language Models.* https://github.com/Christeck-AI/CK-99-Test
