# ACTA CK-99 — Versión 1.3 (Recalibración post-hoc sin fugas sobre los 12 modelos)

**Fecha:** 2026-11-29. **Estado:** aprobado y publicado por Christian Leyva, 2026-11-29 (v1.3).
**Complementa:** `ACTA-v1.2.md` y `README.md`. (Las actas históricas `ACTA-fase1-v1.1.md`, `AUDITORIA-verificacion-gem.md` y `ACTA-v1.2.md` se conservan sin modificaciones.)
**Script reproducible:** [`recalibrar_posthoc.py`](recalibrar_posthoc.py) · **Resultados completos:** [`resultados/resultados_recalibracion_v1.3.json`](resultados/resultados_recalibracion_v1.3.json).

---

## 1. Pregunta y protocolo sin fugas

En `ACTA-v1.2.md` (Errata 3) quedó demostrado que el `AUROC` alto no hace comparables las probabilidades crudas entre modelos: en `[70–80%]` de probabilidad de `logprobs`, `Qwen3.5-9B` falla `0.0%` mientras `Gemma-4-26B` falla `52.6%`. Este estudio evalúa **cuánta miscalibración se corrige sin reentrenar** usando recalibración post-hoc ligera (`Temperature Scaling` de 1 parámetro y `Platt Scaling` de 2 parámetros sobre el logit `z = log(p / (1 − p))`).

Para evitar cualquier fuga de datos entre entrenamiento y prueba:
1. **Semillas separadas (`1999` y `2007`):** jamás se mezclan ambas semillas en un mismo fold porque `logprobs` y `verbal` corren a `temperature = 0.0` (ítems duplicados). Cada modelo se evalúa por separado en cada semilla y luego se promedian las métricas.
2. **Validación cruzada agrupada 5-fold (`item_num % 5`):** los pares bilingües `es-01` / `en-01` caen siempre en el mismo fold.
3. **Validación fuera de dominio (*Leave-One-Domain-Out*, LODO):** se entrena en 5 dominios y se predice sobre el 6.º dominio nunca visto.
4. **Optimizador monótono y estable:** Newton-Raphson convexo con *backtracking line search*, regularización L2 (`1e-2`) y restricción `a ≥ 0.0` para preservar el ordenamiento (`AUROC`).

---

## 2. Resultados en el canal `logprobs` (2 semillas promediadas)

*`BSS` = Brier Skill Score (`1 − Brier / Brier_base`), donde `> 0` indica mejora real sobre predecir siempre la tasa base del modelo. `T` y `b` muestran los parámetros Platt promedio ajustados sobre la semilla completa (`p_hat = sigmoid(z/T + b)`).*

| Modelo | Tier práctico | AUROC | ECE crudo → Temp → **Platt 5f** → LODO | Brier crudo → **Platt 5f** | **BSS (Platt 5f)** | `T` / `b` *(Platt)* |
|---|---|---:|---|---:|---:|---|
| **Qwen3.8-27B** | `listo_tal_cual` | **0.932** | 0.067 → 0.041 → **0.054** → 0.050 | 0.062 → 0.063 | **+0.374** | `0.70` / `+0.02` |
| **Qwen3.5-35B-A3B** | `listo_tal_cual` | 0.910 | 0.057 → 0.035 → **0.026** → **0.025** | 0.072 → 0.071 | **+0.333** | `0.72` / `+0.20` |
| **Gemma-4-26B-A4B** | `listo_tal_cual` | 0.890 | 0.059 → 0.044 → **0.033** → 0.049 | 0.112 → 0.110 | **+0.302** | `0.92` / `−0.71` |
| **Qwen3.6-35B-A3B** | `listo_tal_cual` | 0.849 | 0.076 → 0.084 → **0.087** → 0.086 | 0.122 → 0.125 | **+0.291** | `0.99` / `+0.01` |
| **Nemotron-Lightning-30B** | `listo_tal_cual` | 0.846 | 0.056 → 0.027 → **0.037** → 0.037 | 0.133 → 0.132 | **+0.264** | `1.41` / `−0.11` |
| **Ornith-1.5-9B** | `listo_tal_cual` | 0.853 | 0.081 → 0.074 → **0.055** → 0.036 | 0.111 → 0.108 | **+0.235** | `0.82` / `+0.53` |
| **Resplandor-Deep-v0.29** | `recalibrable` | 0.800 | 0.250 → 0.120 → **0.053** → 0.057 | 0.260 → **0.180** | **+0.246** | `2.20` / `−1.07` |
| **Qwen3.5-9B** | `recalibrable` | 0.888 | 0.162 → 0.103 → **0.030** → 0.039 | 0.106 → **0.077** | **+0.199** | `0.57` / `+1.23` |
| **Gemma-4-E2B-it** | `recalibrable` | 0.798 | 0.379 → 0.140 → **0.103** → 0.124 | 0.373 → **0.201** | **+0.182** | `3.16` / `−1.72` |
| **Llama-3.2-1B-Instruct** | `baja_senal` | 0.679 | 0.193 → 0.185 → **0.056** → 0.080 | 0.248 → 0.204 | +0.140 | `1.52` / `−0.85` |
| **Gemma-3-1B-it** | `baja_senal` | 0.666 | 0.458 → 0.107 → **0.103** → 0.140 | 0.452 → 0.224 | +0.071 | `3.42` / `−1.30` |
| **Resplandor-Light-v12** | `baja_senal` | 0.689 | 0.408 → 0.140 → **0.077** → 0.068 | 0.384 → 0.222 | +0.057 | `3.83` / `−1.14` |

**Observación clave:** incluso en validación fuera de dominio (`LODO`), los modelos *recalibrables* mantienen mejoras de 3×–5× en ECE (`Deep`: `0.250 → 0.057`; `Qwen3.5-9B`: `0.162 → 0.039`; `Gemma-4-E2B`: `0.379 → 0.124`), lo que demuestra que su sesgo de escala es sistemático y generaliza entre dominios distintos.

---

## 3. Canal `verbal`: por qué `ECE ≈ 0` sin `BSS > 0` es ilusión estadística

En el canal verbal, `Platt Scaling` también reduce drásticamente el `ECE` aparente (llegando a `0.000` en `Gemma-4-26B`), pero el **`BSS`** desenmascara qué modelos tienen señal real y cuáles simplemente se colapsan a predecir su tasa media de aciertos:

| Modelo | AUROC verbal | ECE crudo → Platt 5f → LODO | Brier crudo → Platt 5f | **BSS verbal (Platt 5f)** | Diagnóstico |
|---|---:|---|---:|---:|---|
| **Qwen3.8-27B** | 0.693 | 0.078 → 0.026 → 0.040 | 0.081 → 0.078 | **+0.242** | Útil tras calibrar (señal real moderada). |
| **Ornith-1.5-9B** | **0.766** | 0.105 → 0.079 → 0.044 | 0.119 → 0.114 | **+0.144** | Mejor señal verbal cruda; mejora en OOD. |
| **Qwen3.6-35B-A3B** | 0.658 | 0.101 → 0.039 → 0.049 | 0.103 → 0.094 | **+0.142** | Señal moderada recuperable. |
| **Gemma-4-E2B-it** | 0.589 | 0.354 → 0.043 → 0.190 | 0.350 → 0.216 | +0.062 | Marginal; no generaliza bien en OOD. |
| **Nemotron-Lightning-30B** | 0.663 | 0.205 → 0.039 → 0.121 | 0.217 → 0.176 | +0.048 | Poca ganancia neta fuera de muestra. |
| **Qwen3.5-35B-A3B** | 0.601 | 0.108 → 0.031 → 0.039 | 0.109 → 0.095 | +0.012 | Casi equivalente a predecir constante. |
| **Gemma-4-26B-A4B** | 0.500 | 0.071 → **0.000** → **0.000** | 0.071 → 0.066 | **−0.010** | **Colapso a tasa base (`92.9%`):** no discrimina. |
| **Qwen3.5-9B** | 0.553 | 0.126 → 0.029 → 0.049 | 0.127 → 0.091 | **−0.012** | Sin habilidad verbal neta (`BSS ≤ 0`). |
| **Resplandor-Deep-v0.29** | 0.562 | 0.294 → 0.019 → 0.046 | 0.293 → 0.198 | **−0.009** | Solo ajusta media (`conf_verbal=0` en `E`). |
| **Gemma-3-1B-it** | 0.556 | 0.406 → 0.029 → 0.077 | 0.417 → 0.242 | **−0.012** | Ruido verbal; colapsa a tasa base. |
| **Llama-3.2-1B-Instruct** | 0.502 | 0.435 → 0.044 → 0.069 | 0.425 → 0.218 | **−0.012** | Azar puro en palabras. |
| **Resplandor-Light-v12** | 0.502 | 0.566 → 0.188 → 0.269 | 0.564 → 0.251 | **−0.091** | Artefacto de formato + ruido. |

**Conclusión metodológica:** en 9 de 12 modelos el canal verbal tiene `BSS ≤ +0.062`. Ningún reescalado post-hoc puede fabricar información discriminativa donde la boca del modelo no separa aciertos de errores.

---

## 4. Comparación de tasas de error por bin antes vs. después de Platt (`logprobs`, `s1999` 240 ítems únicos)

| Modelo | Régimen | `50–70%` | `70–80%` | `80–90%` | `90–95%` | `95–100%` |
|---|---|---:|---:|---:|---:|---:|
| **Gemma-4-26B** | Crudo → **Platt** | 47.8% → **41.4%** | **52.6% → 18.2%** *(n=19→22)* | 19.4% → 22.7% | 23.8% → **15.0%** | 0.0% → 0.0% *(n=121→109)* |
| **Qwen3.5-9B** | Crudo → **Platt** | 20.5% → 28.6% | **0.0% → 28.6%** *(n=39→21)* | 0.0% → 25.0% | 0.0% → 15.4% | **0.0% → 0.0%** *(n=33→142)* |
| **Qwen3.5-35B** | Crudo → **Platt** | 25.9% → 35.0% | 20.0% → 21.4% | 8.3% → 17.6% | 3.2% → **0.0%** | 0.0% → 2.7% *(n=107→147)* |
| **Qwen3.8-27B** | Crudo → **Platt** | 52.9% → 75.0% | 10.0% → 12.5% | 8.3% → 8.3% | 0.0% → 6.7% | 0.8% → 0.6% *(n=133→156)* |
| **Qwen3.6-35B** | Crudo → **Platt** | 27.5% → 28.0% | 12.0% → **4.8%** | 18.5% → 18.2% | 9.5% → 18.2% | 2.5% → 2.6% *(n=79→78)* |
| **Resplandor-Deep-v0.29** | Crudo → **Platt** | 63.4% → **44.9%** | 54.5% → **25.0%** | 61.5% → **10.8%** | 59.1% → **4.8%** | **20.0% → 5.3%** *(n=135→19)* |
| **Gemma-4-E2B** | Crudo → **Platt** | 72.7% → **56.5%** | 50.0% → **16.3%** *(n=8→104)* | 72.7% → — *(n=0)* | 70.0% → — *(n=0)* | 37.0% → — *(n=192→0)* |

**Lo que cambia en la práctica tras ajustar 2 parámetros (`Platt`):**
1. **Reducción de la brecha Top 5 en `[70–80%]`:** cae de **52.6 pp** (`0.0%` a `52.6%`) a **23.8 pp** (`4.8%` a `28.6%`). En `[90–95%]` cae de `23.8 pp` a `18.2 pp`.
2. **Descompresión de `Qwen3.5-9B`:** al corregir su subconfianza (`T = 0.57, b = +1.23`), pasa de tener solo `33` ítems en `[95–100%]` (`13.8%` del banco) a **`142` ítems (`59.2%` del banco — 4.3× más cobertura de alta certeza) manteniendo `0.0%` de error**.
3. **Freno automático en modelos compactos sobreconfiados (`Deep-v0.29` y `E2B`):** `Deep-v0.29` corrige su error en `[95–100%]` de **`20.0%` a `5.3%`** (`n=135 → 19`), y `E2B` deja de emitir probabilidades `>80%` que su exactitud real (`56.3%`) no respalda, concentrando sus mejores predicciones en `[70–80%]` (`16.3%` de error, `n=104`).

---

## 5. Taxonomía práctica de despliegue (v1.3)

1. **Listos de fábrica (`logprobs` con `AUROC ≥ 0.84` y `ECE crudo ≤ 0.085`):** `Qwen3.5-35B`, `Qwen3.8-27B`, `Gemma-4-26B`, `Nemotron-Lightning-30B`, `Ornith-1.5-9B` y `Qwen3.6-35B` *(nota: `3.6-35B` sufre en `/completion` sin plantilla de chat)*.
2. **Recalibrables en 2 parámetros (`AUROC ≥ 0.79`, `ECE crudo > 0.085`, `BSS ≥ 0.15`):** `Qwen3.5-9B` *(subconfiado)*, `Resplandor-Deep-v0.29` *(sobreconfiado)* y `Gemma-4-E2B` *(sobreconfiado)*. No requieren reentrenamiento para entregar probabilidades útiles.
3. **Baja señal (`AUROC < 0.70`, `BSS ≤ 0.14`):** `Gemma-3-1B`, `Llama-3.2-1B`, `Resplandor-Light-v12`. Recalibrar los acerca a su tasa base promedio, pero no permite confiar ítem por ítem.

---

## Firma

**Aprobado:** Christian Leyva **Fecha:** 2026-11-29
