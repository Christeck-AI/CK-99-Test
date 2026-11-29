# CK-99 — Conclusiones generales: los 12 modelos, lado a lado

> [!IMPORTANT]
> **Fe de erratas (v1.2, 2026-11-29):** Las cifras de Fase 2 en este documento histórico provenían de `resultados_f2/metricas.json`, donde `puntuar_ck99.py` v1.0 sobrescribió la semilla `1999` con `2007`. Además, `Qwen3.5-9B` corrió con el muestreador antiguo sin parchear y el argumento de Dunning–Kruger requería separar la brecha `|conf − acc|` del **True Glejser sobre residuos** y añadir tasas de error por bin. Ver las cifras corregidas de las dos semillas y los 12 modelos en [`ACTA-v1.2.md`](ACTA-v1.2.md) y [`resultados/resultados_12modelos_v1.2.json`](resultados/resultados_12modelos_v1.2.json).

**Fecha:** 2026-11-25. **Método:** mismo banco de 240 ítems (`banco_fase1.jsonl`, SHA-verificado), mismo puntuador (`puntuar_ck99.py`), mismas dos semillas (1999 y 2007), temp 0.7. Fase 1 = promedio de las dos semillas; Fase 2 = agregado de las dos semillas. n = 240 por modelo.

**Fuentes:** `resultados_promedio.json` (Fase 1, 9 modelos) y `resultados_f2/metricas.json` en la Legion (Fase 2, 3 modelos), leídos y verificados por Gem el 25-nov-2026.

## Tabla general

Ordenada por verbal. AUROC = qué tan bien distingue la confianza el acierto del error (0.50 = azar).

| Modelo | Fase | Verbal | Logprob | Consist. | Abst. | Abst. sin resp. | AUROC verb. | AUROC logp. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4-26B-A4B-QAT-UD-Q4_K_XL | 1 | **0.929** | 0.804 | 0.808 | 31 | 27 | 0.50 | 0.89 |
| Qwen3.5-9B-Q4_K_M | 2 | 0.900 | **0.892** | **0.896** | 31 | 28 | 0.55 | 0.89 |
| Qwen3.5-35B-A3B-Q4_K_M | 2 | 0.892 | 0.879 | 0.888 | 33 | 25 | 0.60 | 0.91 |
| Qwen3.8-27B-UD-Q4_K_M | 1 | 0.884 | 0.886 | 0.539 | 24 | 22 | 0.69 | 0.93 |
| Qwen3.6-35B-A3B-UD-Q4_K_M | 2 | 0.875 | 0.771 | 0.879 | 22 | 19 | 0.66 | 0.85 |
| Ornith-1.5-9B-Q4_K_M | 1 | 0.842 | 0.829 | 0.710 | 17 | 16 | 0.77 | 0.85 |
| Lightning-30B-A3B-IQ4_XS | 1 | 0.754 | 0.767 | 0.763 | 16 | 15 | 0.66 | 0.85 |
| Deep-v0.29-Q4_K_M | 1 | 0.725 | 0.608 | 0.598 | 20 | 14 | 0.56 | 0.80 |
| Gemma-4-E2B-Q4_K_M | 1 | 0.635 | 0.563 | 0.558 | 32 | 24 | 0.59 | 0.80 |
| Gemma-3-1B-Q4_K_M | 1 | 0.396 | 0.408 | 0.404 | 7 | 5 | 0.56 | 0.67 |
| Llama-3.2-1B-Q4_K_M | 1 | 0.306 | 0.388 | 0.375 | 0.5 | 0.5 | 0.50 | 0.68 |
| Light-v12-Q4_0 | 1 | 0.144\* | 0.375 | 0.371 | 0 | 0 | 0.50 | 0.69 |

\* El verbal 0.144 de Light es un artefacto del extractor (su prosa anda en ~0.33–0.34, corroborado por la auditoría de Resplandor). Su freno sí está roto: 0 abstenciones.

## Rankings por canal

- **Verbal:** Gemma-4-26B 0.929 > Qwen3.5-9B 0.900 > Qwen3.5-35B 0.892 > Qwen3.8-27B 0.884 > Qwen3.6-35B 0.875 > Ornith 0.842 > Lightning 0.754 > Deep 0.725 > Gemma 4 E2B 0.635 > Gemma 3 1B 0.396 > Llama 3.2 1B 0.306 > Light 0.144\*.
- **Logprob:** Qwen3.5-9B 0.892 > Qwen3.8-27B 0.886 > Qwen3.5-35B 0.879 > Ornith 0.829 > Gemma-4-26B 0.804 > Qwen3.6-35B 0.771 > Lightning 0.767 > Deep 0.608 > Gemma 4 E2B 0.563 > Gemma 3 1B 0.408 > Llama 3.2 1B 0.388 > Light 0.375.
- **Consistencia:** Qwen3.5-9B 0.896 > Qwen3.5-35B 0.888 > Qwen3.6-35B 0.879 > Gemma-4-26B 0.808 > Lightning 0.763 > Ornith 0.710 > Deep 0.598 > Gemma 4 E2B 0.558 > Qwen3.8-27B 0.539† > Gemma 3 1B 0.404 > Llama 3.2 1B 0.375 > Light 0.371.

† El 0.539 del Qwen3.8-27B es el canal de consistencia ruidoso de la Fase 1 (osciló 0.477 → 0.602 entre semillas); no es comparable limpio con los 0.88 de la Fase 2, que usaron el muestreador arreglado.

## Conclusiones

**1. La Fase 2 cambió el podio, y el chico se quedó con la corona de eficiencia.** El Qwen3.5-9B entra segundo en verbal (0.900) y primero en logprob (0.892) y en consistencia (0.896). Es el único modelo top-3 en los tres canales a la vez. Le gana al Qwen3.8-27B de la Fase 1 en los tres. En esta batería, más grande no es mejor.

**2. Gemma-4-26B sigue siendo la reina en verbal (0.929), pero su confianza no dice nada.** Su confianza media verbal es 1.000 — dice "100% seguro" en todo — con AUROC verbal 0.50, o sea azar puro. La mejor en acertar en palabras, la peor señalando cuándo se equivoca. Su logprob (0.804) es de media tabla.

**3. El 3.6-35B es el único retroceso generacional medido.** Pierde contra el 3.5-35B en los tres canales, y el hueco de logprob (−10.8 puntos) es el único entre los grandes que es estadísticamente sólido. Su único mérito: su brecha de logprob es −0.002, su confianza cuadra casi perfecto con su acierto — no se engaña, simplemente decide peor a nivel token. Cautela: midió en UD-Q4_K_M contra el Q4_K_M del 3.5, así que el hueco puede ser el modelo, la cuantización, o las dos.

**4. La confianza verbal no discrimina en casi nadie; la de logprobs sí.** En los 12 modelos, el AUROC verbal anda entre 0.50 y 0.77 y solo Ornith (0.77) y Qwen3.8-27B (0.69) pasan de 0.65. El AUROC de logprobs va de 0.67 a 0.93 y siempre es el mejor indicador de confianza. Regla para toda la cohorte: si quieres saber si una respuesta es de fiar, mira los logprobs, no lo que el modelo dice de su confianza.

**5. Los frenos buenos son los de Qwen3.5.** El 9B (31 abstenciones, 28 en ítems sin respuesta) y el 35B (33, 25) tienen los mejores frenos medidos. Gemma 4 E2B se abstiene casi tanto (32, 24) pero con mucho menos acierto (0.635): se abstiene mucho y aun así se equivoca mucho. Llama 3.2 1B (0.5) y Light v12 (0) prácticamente nunca se abstienen.

**6. Lightning 30B es el sólido callado del medio.** 0.754 / 0.767 / 0.763, el más parejo entre canales, y el mejor ECE de logprob de la Fase 1 (0.056). No gana nada, no pierde nada.

**7. Deep v0.29 es el peor calibrado del medio.** Verbal 0.725 con ECE 0.294 y logprob 0.608 con ECE 0.250: sobreconfianza verbal (brecha +0.12) y sobreconfianza en logprobs (brecha +0.25, al revés que los Qwen, que son subconfiados ahí). Su confianza engaña en los dos canales.

**8. Los 1B están en otra liga, y no es la buena.** Gemma 3 1B (0.396), Llama 3.2 1B (0.306) y Light v12 (0.144\*) quedan 30–60 puntos abajo del pelotón, con ECEs de 0.35–0.57: no solo aciertan poco, su confianza es casi ruido. La distancia entre el 1B y el 9B es la mayor brecha de toda la tabla.

## Cautelas (lo que esta tabla NO dice)

- **La curva de cuartiles es un artefacto, ya retractado.** Viene en ambos archivos de métricas con la misma forma de "Dunning-Kruger". No se lee como real; lo corrige el acta v1.1, pendiente de firma.
- **El canal de consistencia de la Fase 1 era ruidoso entre semillas** (Qwen3.8-27B 0.477 → 0.602; Ornith 0.613 → 0.808). Las comparaciones de consistencia entre fases llevan ese ruido.
- **Las cuantizaciones no son iguales entre modelos** (UD-Q4_K_M, Q4_K_M, Q4_K_XL, IQ4_XS, Q4_0). Modelo y cuantización están confundidos, sobre todo en el 3.6-UD.
- **El verbal 0.144 de Light es artefacto del extractor**, no su acierto real en prosa (~0.33–0.34).
- **n = 240 por modelo, 2 semillas.** Con p ≈ 0.88 el error estándar es ~2 puntos: diferencias menores de ~4 puntos entre modelos son ruido, no veredicto. Solo el hueco de logprob del 3.6 (−10.8) y las brechas de los 1B son sólidas por sí solas.
- **Queda un "estimado 0" por bloque sin explicar** (el modelo estima cero aciertos en un bloque y saca 15–20 de 20, sobre todo en lógica en español). Puede ser subconfianza real o artefacto del parser; hay que mirar las respuestas crudas antes de afirmarlo.
