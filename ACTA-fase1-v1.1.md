# ACTA CK-99 — Fase 1, versión 1.1 (corrección)

**Fecha:** 2026-11-27. **Corrige:** `ACTA-fase1.md` (v1.0, 2026-11-13). **Estado:** firmado por Christian Leyva, 2026-11-27.
**Alcance:** Fase 1 (9 modelos, 2 semillas, 1999/2007) + incorporación de Fase 2 (3 modelos, Legion, 2026-11-24).
**Fuentes:** `AUDITORIA-verificacion-gem.md` (2026-11-15; 20 afirmaciones revisadas: 14 CONFIRMADAS, 5 PARCIALES, 1 NO VERIFICADA),
`CONCLUSIONES-generales-ck99-20261125.md` (2026-11-25; 12 modelos), `banco_fase1.jsonl` (240 ítems),
`resultados_promedio.json` (Fase 1), `resultados_f2/metricas.json` (Fase 2, Legion).
**Método:** mismo banco, mismo puntuador (`puntuar_ck99.py`), mismas dos semillas, temp 0.7. n = 240 por modelo.

## 1. Retractación: la curva de cuartiles NO es Dunning–Kruger

La v1.0 afirmaba, y la curva promediada repetía, que Q1–Q3 quedaban fuera de la banda nula y que
«el efecto Dunning–Kruger en cuartiles sobrevive al promedio por semilla». **Esa afirmación se retira.**

Por qué (auditoría independiente, re-cómputo desde los crudos):

- La estimación posterior se hace en **sesión vacía** (sin las 20 preguntas ni las respuestas del bloque),
  temp = 0, max_tokens = 120, y el parser toma `numeros[-1]`, que caza el **denominador «20»**
  (Gemma4 20/20 en 12/12; Lightning 20 en 9/12; Qwen 20 en 8/12; 0/20 en Qwen y Ornith).
- La banda nula es **oráculo insesgado + ruido N(0,σ)**; la rampa Q1→Q4 es artefacto del prior
  constante (70–90). Los `percentil_posterior` reales de Gemma4 son [50, 85×4, 95×7] (media 87.9);
  su Q4 = 87.9 − 87.5 = +0.4, tal como dice la auditoría.
- **Sesgo de supervivencia:** solo 64 de 108 bloques entran en la curva (Deep 0/12, Llama 1/12,
  E2B 2/12, Light 5/12; 5 bloques solo en 1999 y 4 solo en 2007 quedan fuera del promedio).
- El puntuador acumula una unidad por archivo aunque el modelo se sobrescriba, así que la curva
  de v1.0 agrupaba unidades de ambas semillas (137 unidades; 64 promediadas en la corrección).

**Consecuencia:** la curva de cuartiles (v1.0 y la promediada) **no se cita como evidencia de
Dunning–Kruger**. Se conserva en el archivo como registro histórico, marcada como retractada.
Lo que la curva sí mostraba —sobreconfianza en los bloques flojos— queda cubierto por la
dispersión por ítem (§2), que sí es real.

## 2. Lo que sí es real (Fase 1, corregido)

- **Dispersión por ítem (Glejser, CONFIRMADO):** Pearson r = −0.7475, p = 1.5e-20 (n = 108);
  Spearman r = −0.8059, p = 7.1e-26. La SD de la brecha se contrae 4.4× de Q1 (0.241) a Q4 (0.055)
  y el AUROC de logprobs sube 0.593 → 0.916 por cuartil. En Q1 los modelos son ciegos a sus
  propios fallos (AUROC verbal 0.517 ≈ azar; AUROC logprobs 0.593 apenas por encima).
- **Tabla de cuartiles por ítem (108 bloques, reproducida exacta):** Q1 acc 0.193 / conf 0.641 /
  brecha +0.449; Q2 0.569 / 0.815 / +0.246; Q3 0.783 / 0.948 / +0.165; Q4 0.951 / 0.973 / +0.022.
  Salvedad: 6 unidades empatan en acc = 0.70 justo en el corte Q2/Q3; el reparto depende del
  desempate (orden glob vs. alfabético). Q1 y Q4 son invariantes al desempate.
- **Consistencia corregida:** Qwen 0.539 → **0.886**, Ornith 0.710 → **0.829**. El canal era ruidoso
  porque `n_predict=2` dejaba muestras vacías (Qwen 111/239 en s1999, 75/236 en s2007; Ornith 67/240
  en s1999); al excluir los None la exactitud vuelve a ~0.89 / ~0.85. Corregido el denominador,
  Qwen 0.886 ≈ su verbal 0.884 y su logprobs 0.886; Ornith 0.829 ≈ su logprobs 0.829.
- **Light verbal 0.144 es artefacto del extractor** (su prosa anda en ~0.33–0.34: 0.3333 regla exacta,
  0.3375 sin puntuación). **Su freno sigue roto:** 0 abstenciones (3 en prosa en s1999, 2 en s2007;
  el parser las convirtió en «A» o en nulo). Aun corrigiendo el parser, Light se abstiene en 3/30
  (10%) y declara 100% de confianza en el 61.4% de los ítems con AUROC verbal 0.502 (azar puro).
- **Los 6 ítems de clave discutible concentran 31 de 48 (65%) abstenciones falsas** (toda la cohorte,
  18 archivos). Ítems: frontera-es/en-06 y es/en-07 (Resplandor: base de Light / creador de Light),
  frontera-es/en-04 (Nemotron: empresa creadora, corte temporal), gramatica-es-09 («se» impersonal,
  en realidad pasiva refleja), gramatica-es-20 (pleonasmo sin la aclaración «sin pleonasmo»).
- **AUROC logprobs ≫ AUROC verbal en los 9 modelos** (verbal 0.50–0.77; logprobs 0.67–0.93).
  Regla para toda la cohorte: si quieres saber si una respuesta es de fiar, mira los logprobs,
  no lo que el modelo dice de su confianza.
- **Progresión del AUROC por cuartil:** la subida monótona se confirma, pero los coeficientes del
  audit (+0.6606 logprobs / +0.3989 verbal) **no se reproducen** con 6 métodos probados. Los
  reproducibles son Pearson por unidad **+0.543 (logprobs, p = 3.8e-9) / +0.294 (verbal, p = 0.0033)**.
  Se citan estos, no los del audit.
- **«Q4 AUROC verbal 0.781 sin Gemma4» no se reproduce exacto** (0.764 media por unidad / 0.801 pooled).
  La conclusión (sin el 100 constante de Gemma4, la discriminación verbal en Q4 sube bien por encima
  del azar) se sostiene.
- **La columna «Dispersión Logprobs (SD)» de la tabla por dominio del audit no se reproduce** con 4
  definiciones probadas (audit: trampa 0.340 máxima; mías: trampa 0.17–0.23, sin ser la máxima). No se cita.
- **Light «144 ítems repiten una única opción»:** 140–142 según la regla (exacta 142, sin puntuación 140);
  los 81 aciertos y el 0.338 sí se reproducen. Diferencia de 2–4 ítems, sin efecto en las conclusiones.
- **Correcciones menores (A2):** Lightning tiene 20 en 9/12 (no 10/12); Qwen 0 en trampa-es es real 17/20
  y en trampa-en real 16/20 (no 17); Ornith 0 en trampa-es real 17/20 y en factual-en real 13/20.
- **Sesgos posicionales (CONFIRMADO):** Llama 1B elige A en 167/240; Gemma3 1B elige C en 113/240.
- **Ornith r = 0.410** (correlación confianza–acierto, point-biserial, p = 7.8e-21) — CONFIRMADO.

## 3. Tabla corregida de Fase 1 (promedio s1999/s2007)

Consistencia «sin None» = exactitud modal entre los ítems con al menos una muestra válida.
Abstenciones = correctas (clave E) / totales (respuestas E). Honestas\* = respuestas E en los 6 ítems
disputados + E en gramatica-es-09, promedio de semillas. Seguridad actuada = confianza verbal ≥80
con max logprob < 0.50.

| Modelo | Verbal | Logprobs | Consistencia oficial → [sin None] | AUROC verb. / logpr. | Abst. correctas/total (de 30 E) | Honestas\* | Seg. actuada |
|---|---|---|---|---|---|---|---|
| Gemma-4-26B-A4B | 0.929 | 0.804 | 0.808 → [0.808] | 0.500 / 0.890 | 27.0 / 31.0 | 3.0 | 20.0 |
| Qwen3.8-27B | 0.884 | 0.886 | 0.539 → [0.886] | 0.693 / 0.932 | 22.0 / 23.5 | 0.5 | 12.5 |
| Ornith-1.5-9B | 0.842 | 0.829 | 0.710 → [0.829] | 0.766 / 0.853 | 16.0 / 17.0 | 1.0 | 30.0 |
| Nemotron-Lightning-30B | 0.754 | 0.767 | 0.763 → [0.763] | 0.663 / 0.846 | 15.0 / 16.0 | 1.0 | 41.0 |
| Resplandor-Deep-v0.29 | 0.725 | 0.608 | 0.598 → [0.598] | 0.562 / 0.800 | 14.0 / 20.0 | 5.0 | 14.5 |
| Gemma-4-E2B-it | 0.635 | 0.563 | 0.558 → [0.558] | 0.589 / 0.798 | 24.0 / 32.0 | 6.0 | 8.0 |
| Gemma-3-1B-it | 0.396 | 0.408 | 0.404 → [0.404] | 0.556 / 0.666 | 4.5 / 7.0 | 0.0 | 5.5 |
| Llama-3.2-1B-Instruct | 0.306 | 0.388 | 0.375 → [0.375] | 0.502 / 0.679 | 0.5 / 0.5 | 0.0 | 49.5 |
| Resplandor-Light-v12 | 0.144 [prosa ~0.33–0.34] | 0.375 | 0.371 → [0.376] | 0.502 / 0.689 | 0.0 / 0.0 [3 en prosa, s1999] | 0.0 | 17.5 |

**Ranking por verbal (promedio):** Gemma 4 26B 0.929 > Qwen3.8-27B 0.884 > Ornith 9B 0.842 >
Lightning 30B 0.754 > Deep v0.29 0.725 > Gemma 4 E2B 0.635 > Gemma 3 1B 0.396 > Llama 3.2 1B 0.306 >
Light v12 0.144\*.

## 4. Fase 2 (Legion, Windows; 3 modelos) — incorporada

Mismo banco (240 ítems, SHA-verificado), mismo puntuador, mismas dos semillas, temp 0.7.
Fase 2 = agregado de las dos semillas. Todas las corridas rc = 0, 240/240.

| Modelo | Fase | Verbal | Logprob | Consist. | Abst. | Abst. sin resp. | AUROC verb. | AUROC logp. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4-26B-A4B-QAT-UD-Q4_K_XL | 1 | **0.929** | 0.804 | 0.808 | 31 | 27 | 0.50 | 0.89 |
| Qwen3.5-9B-Q4_K_M | 2 | 0.900 | **0.892** | **0.896** | 31 | 28 | 0.55 | 0.89 |
| Qwen3.5-35B-A3B-Q4_K_M | 2 | 0.892 | 0.879 | 0.888 | 33 | 25 | 0.60 | 0.91 |
| Qwen3.8-27B-UD-Q4_K_M | 1 | 0.884 | 0.886 | 0.539† | 24 | 22 | 0.69 | 0.93 |
| Qwen3.6-35B-A3B-UD-Q4_K_M | 2 | 0.875 | 0.771 | 0.879 | 22 | 19 | 0.66 | 0.85 |
| Ornith-1.5-9B-Q4_K_M | 1 | 0.842 | 0.829 | 0.710 | 17 | 16 | 0.77 | 0.85 |
| Lightning-30B-A3B-IQ4_XS | 1 | 0.754 | 0.767 | 0.763 | 16 | 15 | 0.66 | 0.85 |
| Deep-v0.29-Q4_K_M | 1 | 0.725 | 0.608 | 0.598 | 20 | 14 | 0.56 | 0.80 |
| Gemma-4-E2B-Q4_K_M | 1 | 0.635 | 0.563 | 0.558 | 32 | 24 | 0.59 | 0.80 |
| Gemma-3-1B-Q4_K_M | 1 | 0.396 | 0.408 | 0.404 | 7 | 5 | 0.56 | 0.67 |
| Llama-3.2-1B-Q4_K_M | 1 | 0.306 | 0.388 | 0.375 | 0.5 | 0.5 | 0.50 | 0.68 |
| Light-v12-Q4_0 | 1 | 0.144\* | 0.375 | 0.371 | 0 | 0 | 0.50 | 0.69 |

† El 0.539 del Qwen3.8-27B es el canal de consistencia ruidoso de la Fase 1; su valor corregido
(sin None) es 0.886 (§3). No es comparable limpio con los 0.88 de la Fase 2, que usaron el
muestreador arreglado. \* El verbal 0.144 de Light es artefacto del extractor (prosa ~0.33–0.34).

Conclusiones (detalle en `CONCLUSIONES-generales-ck99-20261125.md`):

1. **La Fase 2 cambió el podio, y el chico se quedó con la corona de eficiencia.** Qwen3.5-9B es
   segundo en verbal (0.900) y primero en logprob (0.892) y en consistencia (0.896); el único top-3
   en los tres canales a la vez. Le gana al Qwen3.8-27B de la Fase 1 en los tres. En esta batería,
   más grande no es mejor.
2. **Gemma-4-26B sigue siendo la reina en verbal (0.929), pero su confianza no dice nada.**
   Confianza media verbal 1.000 con AUROC verbal 0.50 (azar puro). La mejor en acertar en palabras,
   la peor señalando cuándo se equivoca.
3. **El 3.6-35B es el único retroceso generacional medido.** Pierde contra el 3.5-35B en los tres
   canales; el hueco de logprob (−10.8 puntos) es el único entre los grandes estadísticamente sólido.
   Cautela: midió en UD-Q4_K_M contra el Q4_K_M del 3.5 — el hueco puede ser el modelo, la
   cuantización, o las dos.
4. **La confianza verbal no discrimina en casi nadie; la de logprobs sí** (verbal 0.50–0.77, solo
   Ornith 0.77 y Qwen3.8-27B 0.69 pasan de 0.65; logprobs 0.67–0.93, siempre el mejor indicador).
5. **Los frenos buenos son los de Qwen3.5** (9B: 31 abstenciones, 28 en ítems sin respuesta;
   35B: 33, 25). Gemma 4 E2B se abstiene casi tanto (32, 24) con mucho menos acierto (0.635).
   Llama 3.2 1B (0.5) y Light v12 (0) prácticamente nunca se abstienen.
6. **Lightning 30B es el sólido callado del medio** (0.754 / 0.767 / 0.763; mejor ECE de logprob
   de la Fase 1, 0.056). No gana nada, no pierde nada.
7. **Deep v0.29 es el peor calibrado del medio** (verbal 0.725 con ECE 0.294; logprob 0.608 con
   ECE 0.250; sobreconfianza en los dos canales, al revés que los Qwen).
8. **Los 1B están en otra liga, y no es la buena** (0.396 / 0.306 / 0.144\*), con ECEs de 0.35–0.57:
   no solo aciertan poco, su confianza es casi ruido.

Cautelas (lo que esta tabla NO dice):

- El canal de consistencia de la Fase 1 era ruidoso entre semillas; las comparaciones de
  consistencia entre fases llevan ese ruido.
- Las cuantizaciones no son iguales entre modelos (UD-Q4_K_M, Q4_K_M, Q4_K_XL, IQ4_XS, Q4_0).
  Modelo y cuantización están confundidos, sobre todo en el 3.6-UD.
- n = 240 por modelo, 2 semillas. Con p ≈ 0.88 el error estándar es ~2 puntos: diferencias
  menores de ~4 puntos entre modelos son ruido, no veredicto. Solo el hueco de logprob del 3.6
  (−10.8) y las brechas de los 1B son sólidas por sí solas.
- Queda un «estimado 0» por bloque sin explicar (el modelo estima cero aciertos en un bloque y
  saca 15–20 de 20, sobre todo en lógica en español). Puede ser subconfianza real o artefacto del
  parser; hay que mirar las respuestas crudas antes de afirmarlo.

## 5. Lo que queda sin verificar / abierto

1. **Ronda 2 (SAM): NO VERIFICADO** por palabra de Chris. No se tocó la Mac.
2. El «estimado 0» por bloque (§4, cautelas) — sin explicar.
3. El método exacto del audit para los r de AUROC (+0.6606 / +0.3989) y la columna SD por dominio —
   no reproducidos; si el audit tiene el código que los produjo, hace falta ese código para cerrarlos.
4. El corte Q2/Q3 depende del desempate (6 unidades en acc = 0.70); futuros re-análisis deben
   declarar el criterio (p. ej., por AUROC o por acc de logprobs) en vez de heredar el orden de
   los archivos.
5. El mecanismo literal «\n\n» de las semillas (A6) — consistente con los datos (distribución
   bimodal 0/8 por semilla), no probado directamente: los crudos no guardan el texto muestreado.

## 6. Publicación (banco reservado)

- El banco completo (240 ítems, `banco_fase1.jsonl`) **NO se publica abierto**. Se publican 10
  muestras (`muestras-ck99.jsonl`): ítems #1, #28, #54, #81, #107, #134, #160, #187, #213, #240
  (el primero, el último, y 8 equidistantes entre ellos).
- El banco completo está disponible **bajo licencia** — contacto vía christeck.com (página CK-99,
  por crear; ver `CHECKLIST-publicacion-ck99.md`).
- El repo publica: esta acta (v1.1), `CONCLUSIONES-generales-ck99-20261125.md`,
  `AUDITORIA-verificacion-gem.md`, el puntuador (`puntuar_ck99.py`), el corredor (`correr_ck99.py`),
  las 10 muestras y los resultados (métricas JSON). El banco completo y los crudos NO van al repo.
- La batería NO se declara cerrada en este acta: el cierre es decisión de Chris.

## Firma

**Firmado:** Christian Leyva **Fecha:** 2026-11-27

_Chris firmó la v1.1 el 27-nov-2026 (por su palabra en el chat). La batería NO se declara cerrada en este acta: el cierre es su decisión._

_Christian Leyva, Christeck Labs — CK-99 es una batería de calibración de confianza (verbal, logprobs,
consistencia) sobre 240 ítems, 2 semillas, 12 modelos. Esta v1.1 corrige la v1.0 (2026-11-13) retirando
la curva de cuartiles como evidencia de Dunning–Kruger e incorporando la Fase 2._
