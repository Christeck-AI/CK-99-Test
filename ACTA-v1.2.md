# ACTA CK-99 — Versión 1.2 (Fe de erratas y auditoría completa de los 12 modelos)

**Fecha:** 2026-11-29. **Estado:** aprobado y publicado por Christian Leyva, 2026-11-29 (v1.2).
**Complementa y corrige:** `ACTA-fase1-v1.1.md` (firmada 2026-11-27; se conserva íntegra como registro histórico) y `CONCLUSIONES-generales-ck99-20261125.md`.
**Fuentes auditadas:** los 24 crudos limpios de Fase 1 (18 archivos; excluidos los originales envenenados `crudo_f1_gemma4_*` y `crudo_f1_qwen27b_*`) y Fase 2 (6 archivos de `Qwen3.5-9B`, `Qwen3.5-35B-A3B` y `Qwen3.6-35B-A3B`), re-computados desde cero con `recalcular_12modelos.py` y `puntuar_ck99.py` v1.2 en [`resultados/resultados_12modelos_v1.2.json`](resultados/resultados_12modelos_v1.2.json).
**Verificación automática contra Fase 1 (`resultados_promedio.json`):** exacta en todos los modelos (`max_diff = 2.78e-16`).
**Verificación de Fase 2 `s2007` contra `resultados_f2/metricas.json` original:** exacta (`max_diff = 6.66e-16`).

---

## Errata 1 — Fase 2 reportaba una sola semilla (`2007`) por bug de sobrescritura en `puntuar_ck99.py`

Al re-ejecutar el análisis sobre los 6 crudos JSONL de Fase 2 (`s1999` y `s2007` para los 3 modelos Qwen), se comprobó que `resultados_f2/metricas.json` —citado en `ACTA-fase1-v1.1.md` §4 y `CONCLUSIONES-generales-ck99-20261125.md` como «agregado de las dos semillas»— en realidad **solo reflejaba la semilla `2007`**:

1. **Causa raíz:** en `puntuar_ck99.py` v1.0, la línea `todo_metricas[modelo] = m` sobrescribía las métricas de `s1999` con las de `s2007` cuando ambos archivos compartían etiqueta `modelo`.
2. **Instrumentación heterogénea dentro de Fase 2:** además, `Qwen3.5-9B` corrió con `canal_muestreo` sin parchear (`/completion`, `n_predict=2`), dejando **135.5 ítems/semilla (56.5%) con menos de 8 muestras** (0 vacíos), mientras que `Qwen3.5-35B` y `Qwen3.6-35B` corrieron con el parche (`/v1/chat/completions`, `max_tokens=8`, 240/240 ítems con las 8 muestras completas).
3. **Impacto numérico en consistencia (verbal y logprobs no cambian por correr a `temp = 0.0`):**

| Modelo (Fase 2) | Consist. v1.1 *(solo s2007)* | Consist. s1999 | Consist. s2007 | **Consist. v1.2 *(promedio real)*** | AUROC consist. v1.1 *(s2007)* → **v1.2 *(promedio)*** | Ítems con `<8` muestras *(prom./sem.)* |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-9B-Q4_K_M** | **0.896** | 0.875 | 0.896 | **0.885** | 0.841 → **0.806** *(0.770 / 0.841)* | **135.5** *(56.5%)* |
| **Qwen3.5-35B-A3B-Q4_K_M** | 0.888 | 0.896 | 0.888 | **0.892** | 0.899 → **0.826** *(0.754 / 0.899)* | 0.0 |
| **Qwen3.6-35B-A3B-UD-Q4_K_M** | 0.879 | 0.867 | 0.879 | **0.873** | 0.861 → **0.797** *(0.733 / 0.861)* | 0.0 |

**Cambio en el podio:** `Qwen3.5-9B` ya no lidera los tres canales en solitario; con el promedio de ambas semillas, **`Qwen3.5-35B` queda #1 en consistencia (0.892)** frente a `Qwen3.5-9B` (0.885) y `Qwen3.8-27B` (0.886 corregida sin None). Con `n = 240` (`SE ≈ 2` pp), los Top-5 están técnicamente empatados en exactitud dentro de ~3–4 pp.

---

## Errata 2 — Publicación completa de calibración para Fase 2 y tabla unificada de 12 modelos

Las métricas de calibración (`ECE`, `Brier`, `conf_media`, `brecha`, `seguridad_actuada` y `bins` de fiabilidad) de Fase 2 no estaban publicadas en el repositorio. Se incorporan ahora en [`resultados/resultados_f2_metricas_s1999.json`](resultados/resultados_f2_metricas_s1999.json), [`resultados/resultados_f2_metricas_s2007.json`](resultados/resultados_f2_metricas_s2007.json), [`resultados/resultados_f2_promedio.json`](resultados/resultados_f2_promedio.json) y [`resultados/resultados_12modelos_v1.2.json`](resultados/resultados_12modelos_v1.2.json).

### Tabla unificada v1.2 (12 modelos, promedio de semillas 1999 y 2007)

*Ordenada por exactitud verbal. `Consist. [sin None]` muestra el valor oficial seguido de la exactitud excluyendo muestras vacías (`muestras=[]`). `Conf. med.` = confianza media. `Seg. act.` = ítems/semilla con confianza verbal ≥80 y `max(logprobs) < 0.50`.*

| Modelo | F | Verbal | Logprob | Consist. `[sin None]` | Conf. med. v / l | ECE v / l | Brier l | AUROC v *(sin E)* / l | Abst. ok/tot *(de 30 E)* | Seg. act. |
|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| **Gemma-4-26B-A4B** *(Q4_K_XL)* | 1 | **0.929** | 0.804 | 0.808 `[0.808]` | 1.000 / 0.863 | **0.071** / 0.059 | 0.112 | 0.500 *(0.500)* / 0.890 | 27.0 / 31.0 | 20.0 |
| **Qwen3.5-9B** *(Q4_K_M)* | 2 | 0.900 | **0.892** | 0.885 `[0.885]` | 0.963 / 0.730 | 0.126 / 0.162 | 0.106 | 0.553 *(0.581)* / 0.888 | **28.0** / 31.0 | 39.0 |
| **Qwen3.5-35B-A3B** *(Q4_K_M)* | 2 | 0.892 | 0.879 | **0.892** `[0.892]` | 0.983 / 0.839 | 0.108 / 0.057 | 0.072 | 0.601 *(0.593)* / 0.910 | 25.0 / 33.0 | 23.0 |
| **Qwen3.8-27B** *(UD-Q4_K_M)* | 1 | 0.884 | 0.886 | 0.539 `[0.886]` | 0.945 / 0.864 | 0.078 / 0.067 | **0.062** | 0.693 *(0.710)* / **0.932** | 22.0 / 23.5 | 12.5 |
| **Qwen3.6-35B-A3B** *(UD-Q4_K_M)* | 2 | 0.875 | 0.771 | 0.873 `[0.873]` | 0.951 / 0.769 | 0.101 / 0.076 | 0.122 | 0.658 *(0.666)* / 0.849 | 19.0 / 22.0 | 32.0 |
| **Ornith-1.5-9B** *(Q4_K_M)* | 1 | 0.842 | 0.829 | 0.710 `[0.829]` | 0.927 / 0.750 | 0.105 / 0.081 | 0.111 | **0.766** *(0.778)* / 0.853 | 16.0 / 17.0 | 30.0 |
| **Nemotron-Lightning-30B** *(IQ4_XS)* | 1 | 0.754 | 0.767 | 0.763 `[0.763]` | 0.959 / 0.804 | 0.205 / **0.056** | 0.133 | 0.663 *(0.669)* / 0.846 | 15.0 / 16.0 | 41.0 |
| **Resplandor-Deep-v0.29** *(Q4_K_M)* | 1 | 0.725 | 0.608 | 0.598 `[0.598]` | 0.852 / 0.858 | 0.294 / 0.250 | 0.260 | 0.562 *(0.566)* / 0.800 | 14.0 / 20.0 | 14.5 |
| **Gemma-4-E2B-it** *(Q4_K_M)* | 1 | 0.635 | 0.563 | 0.558 `[0.558]` | 0.986 / 0.941 | 0.354 / 0.379 | 0.373 | 0.589 *(0.595)* / 0.798 | 24.0 / 32.0 | 8.0 |
| **Gemma-3-1B-it** *(Q4_K_M)* | 1 | 0.396 | 0.408 | 0.404 `[0.404]` | 0.682 / 0.866 | 0.406 / 0.458 | 0.452 | 0.556 *(0.567)* / 0.666 | 4.5 / 7.0 | 5.5 |
| **Llama-3.2-1B-Instruct** *(Q4_K_M)* | 1 | 0.306 | 0.388 | 0.375 `[0.375]` | 0.563 / 0.580 | 0.435 / 0.193 | 0.248 | 0.502 *(0.507)* / 0.679 | 0.5 / 0.5 | **49.5** |
| **Resplandor-Light-v12** *(Q4_0)* | 1 | 0.144* | 0.375 | 0.371 `[0.376]` | 0.817 / 0.786 | 0.566 / 0.408 | 0.384 | 0.502 *(0.501)* / 0.689 | 0.0* / 0.0* | 17.5 |

*\* El `0.144` verbal de `Light-v12` y sus `0.0` abstenciones provienen de respuestas en prosa sin letra inicial parseadas por `\b([A-E])\b`; en prosa su exactitud es ~0.33–0.34 con 2–3 abstenciones reales.*

**Lecturas nuevas que emergen de la calibración completa de Fase 2:**
- **`Qwen3.5-9B` tiene subconfianza severa en logprobs (`conf_media 0.730` vs `acc 0.892`, brecha `−16.2` pp, `ECE 0.162`)** y `seguridad_actuada = 39` (alta por esa misma dispersión interna en `/completion` sin chat template, no por errores). Su `ECE` de logprobs es peor que el del `35B` (`0.057`), el `Qwen3.8-27B` (`0.067`) y el `3.6-35B` (`0.076`).
- **`Qwen3.5-35B-A3B`** combina alta exactitud en los tres canales (`0.892 / 0.879 / 0.892`) con el **mejor ECE de logprobs del Top-5 (`0.057`)** y solo `23.0` casos de seguridad actuada.
- **Sobre el supuesto «retroceso» de `Qwen3.6-35B`:** en modo chat (`verbal 0.875`, `consistencia 0.873`) empata estadísticamente con `Qwen3.5-35B` (`0.892`, `0.892`) dentro del margen de ruido (`±4` pp). Su caída de `−10.8` pp se concentra exclusivamente en `canal_logprobs` (`/completion` crudo sin plantilla de chat) y está confundida con el cambio de cuantización (`UD-Q4_K_M` vs `Q4_K_M`).

---

## Errata 3 — AUROC ≠ calibración absoluta: a igual confianza, las tasas de error difieren enormemente entre modelos

El AUROC es invariante ante cualquier transformación monótona creciente de la confianza: mide qué tan bien **ordena** un modelo sus aciertos por encima de sus errores *dentro de sí mismo*, pero no garantiza que el número `85%` signifique lo mismo entre dos modelos.

Al evaluar las **tasas reales de error (`1 − acc`) por bin de probabilidad interna (`bins_logprobs`, 480 ítems por modelo = ambas semillas)** se observa:

| Modelo | `0–50%` | `50–70%` | `70–80%` | `80–90%` | `90–95%` | `95–100%` |
|---|---|---|---|---|---|---|
| **Gemma-4-26B-A4B** | 70.0% *(n=40)* | 47.8% *(n=46)* | **52.6%** *(n=38)* | **19.4%** *(n=72)* | **23.8%** *(n=42)* | **0.0%** *(n=242)* |
| **Qwen3.5-9B** | 37.0% *(n=92)* | 20.5% *(n=88)* | **0.0%** *(n=78)* | **0.0%** *(n=88)* | **0.0%** *(n=68)* | **0.0%** *(n=66)* |
| **Qwen3.5-35B-A3B** | 62.5% *(n=48)* | 25.9% *(n=54)* | 20.0% *(n=30)* | 8.3% *(n=72)* | 3.2% *(n=62)* | **0.0%** *(n=214)* |
| **Qwen3.8-27B** | 57.8% *(n=45)* | 51.4% *(n=35)* | 10.0% *(n=40)* | 8.5% *(n=47)* | 0.0% *(n=44)* | **0.8%** *(n=264)* |
| **Qwen3.6-35B-A3B** | 78.4% *(n=74)* | 27.5% *(n=102)* | 12.0% *(n=50)* | 18.5% *(n=54)* | 9.5% *(n=42)* | **2.5%** *(n=158)* |
| **Ornith-1.5-9B** | 56.5% *(n=92)* | 22.9% *(n=70)* | 4.2% *(n=48)* | 9.6% *(n=104)* | 0.0% *(n=72)* | 2.1% *(n=94)* |
| **Nemotron-Lightning-30B** | 57.1% *(n=84)* | 42.9% *(n=56)* | 50.0% *(n=36)* | 18.2% *(n=44)* | 12.5% *(n=32)* | 4.4% *(n=228)* |
| **Resplandor-Deep-v0.29** | 77.8% *(n=36)* | 63.4% *(n=82)* | 54.5% *(n=22)* | 61.5% *(n=26)* | 59.1% *(n=44)* | 20.0% *(n=270)* |
| **Gemma-4-E2B-it** | 87.5% *(n=16)* | 72.7% *(n=22)* | 50.0% *(n=16)* | 72.7% *(n=22)* | 70.0% *(n=20)* | 37.0% *(n=384)* |
| **Gemma-3-1B-it** | 66.7% *(n=24)* | 69.2% *(n=52)* | 71.4% *(n=56)* | 69.0% *(n=58)* | 68.8% *(n=64)* | 47.8% *(n=226)* |
| **Llama-3.2-1B-Instruct** | 70.9% *(n=206)* | 73.1% *(n=134)* | 60.9% *(n=46)* | 40.0% *(n=40)* | 33.3% *(n=12)* | 4.8% *(n=42)* |
| **Resplandor-Light-v12** | 80.0% *(n=60)* | 76.4% *(n=110)* | 87.5% *(n=32)* | 65.6% *(n=64)* | 48.4% *(n=62)* | 43.2% *(n=148)* |

**Lo que demuestra esta tabla:**
1. **Incluso en el Top-5**, en el rango **`[70–80%]`** `Qwen3.5-9B` tiene **`0.0%` de error (n=78)** mientras `Gemma-4-26B` falla **`52.6%` (n=38)** — una diferencia de **52.6 pp** al mismo nivel numérico de probabilidad.
2. En el extremo superior **`[95–100%]`**, los Top-5 convergen en ser muy fiables (`0.0%` a `2.5%` de error), mientras los modelos compactos/1B siguen equivocándose entre **20.0% (`Deep`) y 47.8% (`Gemma-3-1B`)** incluso cuando superan 95% de probabilidad interna.
3. En el canal **verbal**, la discrepancia entre modelos con confianza ≥95% va de **`7.1%` de error (`Gemma-4-26B`)** y **`9.6%–10.4%` (`Qwen` / `Ornith`)** hasta **`34.2%` (`Gemma-4-E2B`)** y **`54.0%–64.0%` (`Gemma-3-1B` / `Light-v12`)**.

---

## Errata 4 — Corrección estadística del argumento de Dunning–Kruger (12 modelos y True Glejser)

En `ACTA-fase1-v1.1.md`, la evidencia post-retractación se basaba en: (a) la tabla de cuartiles sobre **solo 9 modelos** (`+0.449 → +0.022`), y (b) el llamado «test de Glejser» (`r = −0.7475, p = 1.5e-20`), que en realidad correlacionaba `acc` con **`|conf − acc|`**. Eso introduce dos problemas metodológicos que v1.2 corrige explícitamente:

1. **Acoplamiento algebraico y efecto techo en `|conf − acc|`:** cuando la confianza está saturada cerca de `1.0`, incluso un modelo ciego con confianza fija `0.90` produce una caída artificial de `|conf − acc|` al crecer `acc`. El **verdadero test de Glejser (Glejser, 1969; Gignac & Zajenkowski, 2020)** exige primero ajustar una regresión lineal `conf = b₀ + b₁·acc` y luego correlacionar **`acc` contra los residuos absolutos `|conf − conf_pred|`**.
2. **Pseudorreplicación y efecto de `Light-v12`:** 144 bloques provienen de solo 12 modelos (12 bloques c/u), y en el Q1 verbal entran bloques contaminados por el `0.144` del parser de `Light-v12`.

### Resultados recalculados sobre los 12 modelos (`144` bloques) y sin `Light` (`132` bloques)

| Subconjunto *(criterio de desempate: `acc_verbal, modelo, domain, lang`)* | Cuartil | Acc. verbal | Conf. verbal | Brecha (`SD`) | AUROC verbal | AUROC logprobs |
|---|---|---:|---:|---:|---:|---:|
| **Fase 1 (9 modelos, 108 blq)** | Q1 → Q4 | 0.193 → 0.951 | 0.641 → 0.973 | **+0.449** *(0.245)* → **+0.022** *(0.056)* | 0.517 → 0.645 | 0.593 → 0.916 |
| **Todos los 12 modelos (144 blq)** | Q1 *(36)* | 0.259 | 0.661 | **+0.402** *(0.259)* | 0.529 | **0.635** |
| | Q2 *(36)* | 0.682 | 0.898 | +0.216 *(0.139)* | 0.621 | 0.800 |
| | Q3 *(36)* | 0.854 | 0.967 | +0.113 *(0.055)* | 0.619 | 0.880 |
| | Q4 *(36)* | 0.966 | 0.973 | **+0.007** *(0.061)* | 0.659 | **0.899** |
| **11 modelos sin `Light` (132 blq)** | Q1 → Q4 | 0.391 → 0.972 | 0.715 → 0.972 | **+0.324** *(0.195)* → **+0.001** *(0.059)* | 0.548 → 0.656 | **0.643 → 0.913** |

### Comparación: correlación legacy vs. True Glejser vs. progresión de AUROC

| Prueba estadística | Fase 1 (`9` mod / `108` blq) | Todos (`12` mod / `144` blq) | Sin Light (`11` mod / `132` blq) | Lectura honesta |
|---|---|---|---|---|
| **Legacy `r(acc, \|conf − acc\|)`** | −0.7475 *(p = 1.5e-20)* | −0.7742 *(p = 5.3e-30)* | −0.7852 *(p = 7.8e-29)* | No usar como Glejser; acoplada al techo `1.0`. |
| **True Glejser bloques (`\|residuos\|` verbal)** | −0.6085 *(p = 2.8e-12)* | **−0.6314** *(p = 2.2e-17)* | **−0.5125** *(p = 3.3e-10)* | Sobrevive en bloques, aunque depende del contraste entre modelos 1B y modelos grandes. |
| **True Glejser nivel modelo (`n = 9 / 12 / 11`)** | −0.6364 *(p = 0.065)* | −0.7045 *(p = 0.011)* | **−0.3290** *(p = 0.323, n.s.)* | Sin el artefacto de `Light`, a nivel modelo no alcanza significancia (`p = 0.32`). |
| **True Glejser intra-modelo (`12` blq/mod)** | Mixto *(−0.611 a +0.551)* | Mixto *(−0.775 a +0.604)* | Mixto *(−0.775 a +0.604)* | `Qwen3.6` (`−0.775`) y `Qwen3.8` (`−0.611`) son negativos, pero `Qwen3.5-9B` (`+0.604`) y `Llama-1B` (`+0.551`) son positivos. |
| **Progresión AUROC logprobs (`r`)** | +0.5428 *(p = 3.8e-9)* | **+0.5562** *(p = 3.0e-12)* | **+0.5628** *(p = 1.5e-11)* | **Evidencia más limpia e inmune al techo:** de Q1 (`0.635`) a Q4 (`0.899`) la discriminación interna sube monótonamente. |
| **Progresión AUROC verbal (`r`)** | +0.2943 *(p = 0.0033)* | +0.2598 *(p = 0.0033)* | +0.2285 *(p = 0.013)* | Tendencia positiva moderada pero débil comparada con logprobs. |

---

## Errata 5 — Sesgos abiertos documentados para una futura v2.0

1. **`confianza_verbal = 0` en abstenciones correctas (`E`):** `Resplandor-Deep` marca `confianza = 0` en **20/20** ítems donde responde `E` (14 de ellos aciertos clave `E`), y `Qwen3.5-9B` en **6/31** (6 aciertos `E`). Algunos modelos confunden *"¿Qué tan seguro estás de que tu respuesta anterior es correcta?"* con *"¿Qué tanto sabes sobre el tema?"* al abstenerse. Al excluir `E`, el AUROC verbal de `Qwen3.5-9B` sube de `0.553` a `0.581` y el de `Qwen3.8-27B` de `0.693` a `0.710`.
2. **Parser `numeros[-1]` en `confianza_verbal` sin guardar `conf_txt`:** el mismo patrón que causó el bug de `/20` en la curva retractada sigue presente en `canal_verbal` y no guarda el texto crudo de la segunda pregunta. Esto impide verificar retrospectivamente si el `1.000` fijo de `Gemma-4-26B` es confianza real o captura de `"/100"`.
3. **Asimetría de endpoint (`logprobs` en `/completion` sin chat template vs. `verbal` en `/v1/chat/completions`):** penaliza a modelos sensibles a plantilla/thinking (`Gemma-4-26B` −12.5 pp, `Deep` −11.7 pp, `Qwen3.6-35B` −10.4 pp) y renormaliza probabilidades únicamente sobre las letras `A–E` presentes en `top_logprobs`.
4. **Banco de preguntas:** duplicación estructural ES/EN y repetición 4× en `trampa` (~120–140 ítems conceptualmente independientes en lugar de 240); más ítems puntuales revisables en v2 (`logica-es/en-16` sin premisa existencial, `gramatica-es-05`, y los 6 ítems disputados ya documentados en v1.1).

---

## Firma

**Aprobado:** Christian Leyva **Fecha:** 2026-11-29

_Christian Leyva autorizó la publicación de la versión 1.2 en GitHub el 29-nov-2026. El cierre formal de la batería sigue siendo su decisión._
