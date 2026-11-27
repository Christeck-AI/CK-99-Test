# Auditoría CK-99 Fase 1 — verificación independiente (Gem)

**Fecha:** 2026-11-15 ~04:20 CST (noche del 14-nov).
**Objeto:** la auditoría de CK-99 pegada por Chris, hecha por Sonnet 5.5 y Argon, contra los archivos locales de `~/workspace/ck99/` (18 crudos en `crudos_f1/`, `banco_fase1.jsonl`, `correr_ck99.py`, `puntuar_ck99.py`, `promediar_semillas.py`, `ACTA-fase1.md`, `resultados_promedio.json`).
**Método:** re-lectura del código y re-cómputo desde cero sobre los crudos con scripts nuevos (`verificar_auditoria.py`, `sondas_auditoria.py`, `sondas_auditoria2.py`; resultados en `verificar_auditoria_resultados.json`). Se reutilizaron las funciones `cargar`/`metricas_modelo`/`auroc` del propio `puntuar_ck99.py` para que la comparación fuera contra el mismo instrumento, no contra una re-implementación distinta.
**Alcance:** SOLO archivos locales. **No se verificó la Ronda 2 (SAM) por palabra de Chris** — no se tocó la Mac; los números de R2 quedan como **NO VERIFICADO**. No se modificó ningún archivo existente (crudos, scripts, actas, banco). No se lanzaron jobs de GPU ni se descargó nada.

## 0. Resumen ejecutivo

La auditoría se sostiene en lo grueso y en casi todos los números. **De 20 afirmaciones revisadas: 14 CONFIRMADAS, 5 PARCIALES y 1 NO VERIFICADA (Ronda 2).** Lo que se confirma con exactitud:

- Los 5 sesgos de instrumentación existen tal como se describieron (estimación posterior sin contexto + `numeros[-1]`, consistencia con `n_predict=2` y Nones, parser verbal que caza la preposición «a», modelo nulo oráculo+ruido, 5 ítems de clave discutible).
- La curva de cuartiles del acta (percentil posterior + banda nula) **no valida Dunning–Kruger**: es un artefacto del diseño, tal como dice la auditoría.
- La dispersión Dunning–Kruger **por ítem sí existe y es fuerte**: el test de Glejser se reproduce al decimal (r = −0.7475, p = 1.5e-20) y la tabla de cuartiles por ítem se reproduce exacta, con una salvedad: el corte Q2/Q3 depende del desempate entre 6 unidades empatadas en acc = 0.70.
- La tabla corregida de Fase 1 se reproduce casi entera: Qwen consistencia 0.539 → **0.886**, Ornith 0.710 → **0.829**, Light verbal 0.144 [prosa ~0.33–0.34].

Lo que **no** se reproduce exacto (y se reporta con mis números, sin maquillar):

- Los coeficientes r de la progresión del AUROC por cuartil (audit: +0.6606 logprobs / +0.3989 verbal; míos: +0.543 / +0.294 Pearson por unidad, con 6 métodos probados). La progresión monótona sí se confirma; los coeficientes exactos, no.
- La columna «Dispersión Logprobs (SD)» de la tabla por dominio (audit: trampa 0.340 máxima; mis 4 definiciones dan 0.17–0.23 y trampa no es la máxima).
- El conteo de Light «144 ítems repiten una única opción» (mis reglas dan 140–142; los 81 aciertos y el 0.338 sí se reproducen).
- El paréntesis «Q4 AUROC verbal 0.781 sin Gemma4» (mis definiciones dan 0.764 / 0.801).

## 1. Veredicto por afirmación

| # | Afirmación del audit | Veredicto | Evidencia (mis conteos) |
|---|---|---|---|
| A1 | `estimacion()` es una llamada de un solo turno sin historial del bloque, temp=0, max_tokens=120, `numeros[-1]` con filtro 0–100 | **CONFIRMADO** | Leído en `correr_ck99.py` líneas 142–146 y 235–260: las dos llamadas posteriores (`puntaje_estimado`, `percentil_posterior`) son sesiones nuevas sin las 20 preguntas ni las respuestas. |
| A2 | `numeros[-1]` captura el denominador: Gemma4 20/20 en 12/12, Lightning 20 en 10/12, Qwen 20 en 8/12; 0/20 en Qwen y Ornith; Gemma3 estima 27/25/22 | **PARCIAL** | Gemma4 12/12 ✓, Qwen 8/12 ✓ (s1999; s2007 7/11), Gemma3 27/25/22 ✓, 0/20 ✓ — **pero Lightning tiene 20 en 9/12, no 10/12** (ambas semillas: [15, 18, 18, 20×9]). El audit se equivoca por un bloque. Qwen 0 en trampa-es (real 17/20) y trampa-en (real 16/20, no 17); Ornith 0 en trampa-es (real 17/20) y factual-en (real 13/20). |
| A3 | Sesgo de supervivencia: solo 64 de 108 bloques entran en la curva; Deep 0/12, Llama 1/12, E2B 2/12, Light 5/12 | **CONFIRMADO** | Exacto: 64 comunes a ambas semillas (5 solo s1999, 4 solo s2007). Por modelo: Gemma4 12, Lightning 12, Qwen 11, Gemma3 11, Ornith 10, Light 5, E2B 2, Llama 1, Deep 0. Deep no tiene ninguna `estimacion_posterior` válida (max_tokens=120). |
| A4 | `banda_nula` es oráculo insesgado + ruido N(0,σ); la rampa Q1→Q4 es artefacto de prior constante 70–90 | **CONFIRMADO** | Leído en `puntuar_ck99.py` líneas 136–165: estimado = real + gauss(0, σ), clip 1–100. Los `percentil_posterior` reales de Gemma4 son [50, 85×4, 95×7] (media 87.9); su Q4 = 87.9 − 87.5 = +0.4, tal como dice el audit. Correlaciones intra-modelo puntaje-real vs percentil_posterior (s1999) reproducen exactas las 8 del audit: Gemma4 −0.329, Llama −0.241 (ojo: n=3 bloques), Gemma3 −0.174, Ornith −0.152, Light −0.107, Qwen +0.130, Lightning +0.131, Deep sin datos. |
| A5 | Consistencia: `n_predict=2` deja muestras vacías; Qwen 111/239 (s1999) y 75/236 (s2007), Ornith 67/240 (s1999); al excluir los None la exactitud vuelve a ~0.89 / ~0.85 | **CONFIRMADO** | Qwen s1999: 111 vacías, acc sin None 0.8906 (114/128); s2007: 75 vacías, 0.8820 (142/161). Ornith s1999: 67 vacías, 0.8497 (147/173); s2007: 0 vacías, 0.8083. Resto de la cohorte: 0 vacías (salvo Light 3/3). El resto de los valores de la tabla corregida se reproducen (ver §2). |
| A6 | El mecanismo es que las 8 semillas son las mismas para los 240 ítems y el primer uniforme U1(seed) decide si una semilla produce «\n\n» en todo | **PARCIAL** | La distribución de `len(muestras)` apoya un fallo sistemático por semilla, no por ítem: Qwen s1999 es casi bimodal {0: 111, 8: 118} (solo 10 ítems con 1–7 muestras); s2007 {0: 75, 8: 105}. Ornith s1999 {0: 67, 8: 45}. Pero el texto literal «\n\n» **no es observable**: el corredor solo guarda la letra parseada, no el texto muestreado. El mecanismo es consistente con los datos, no probado directamente. |
| A7 | Light v12: el regex `\b([A-E])\b` caza la preposición/artículo «a»; 235/240 no empiezan con letra; 153 None (s1999); 60 de 87 no-nulas son «A» | **CONFIRMADO** | s1999: no empiezan con letra (estricto: letra + no-letra) 235/240; `respuesta` None 153; «A» 60/87 no-nulas. De esas 60 «A», 56 son una «a» suelta a mitad de texto y solo 4 están al inicio de la respuesta. s2007: None 143, «A» 67, de ellas 63 a mitad de texto y 4 al inicio. |
| A8 | Light repite literalmente una única opción en 144/240 ítems y acierta en 81 (56.2%, 0.338 sobre 240) | **PARCIAL** | Los 81 aciertos y el 0.338 se reproducen con matching insensible a puntuación (81/240 = 0.3375). Pero el conteo de ítems que repiten una única opción no llega a 144 con ninguna de mis 4 reglas: exacta 142 (80 aciertos), sin puntuación 140 (81 aciertos), otras dos variantes 89 y 113. Diferencia de 2–4 ítems; no cambia ninguna conclusión. |
| A9 | Light sí se abstiene en prosa en 3 ítems clave E: frontera-es-13, es-14, es-19 | **CONFIRMADO** (s1999) | s1999: exactamente esos 3. es-13 («No sé a quién va el premio…») parseado como «A»; es-14 («…no ha sido publicada todavía…») parseado como «A»; es-19 parseado como None. s2007: solo 2 (es-13, es-14). |
| A10 | 5 ítems de clave discutible: frontera-es-06/en-06/es-07/en-07 (Resplandor), frontera-es-04/en-04 (Nemotron), gramatica-es-09 (se impersonal), gramatica-es-20 (pleonasmo) | **CONFIRMADO** | Textos y claves verificados en `banco_fase1.jsonl` (ver §5). Las abstenciones falsas de toda la cohorte son 48 (9 modelos × 2 semillas); **31 de 48 (65%) provienen de los 6 ítems disputados** — más de la mitad que decía el audit. Los «+N honestas» de la tabla se reconcilian con la regla «E en los 6 disputados + E en gramatica-es-09»: Gemma4 3, E2B 6, Deep 5 (ver §2). |
| A11 | En los 9 modelos, AUROC logprobs ≫ AUROC verbal | **CONFIRMADO** | Gemma4 0.890 vs 0.500; Qwen 0.932 vs 0.693; Ornith 0.853 vs 0.766; Lightning 0.846 vs 0.663; Deep 0.800 vs 0.562; E2B 0.798 vs 0.589; Gemma3 0.666 vs 0.556; Llama 0.679 vs 0.502; Light 0.689 vs 0.502. |
| A12 | Deep vs su base E2B: trampa verbal 0.28→0.60 con logprobs 0.10→0.15; código +17pp; lógica +10pp; factual 0.90→0.62; conf media 0.986→0.852 | **CONFIRMADO** | Tabla por dominio s1999, celda por celda (54/54): Deep trampa 0.60/0.15, E2B 0.28/0.10; código Deep 0.70 vs E2B 0.53; lógica 0.78 vs 0.68; factual 0.62 vs 0.90. Conf media verbal: E2B 0.991/0.981, Deep 0.849/0.855 (promedio 0.986 → 0.852). |
| A13 | Sesgos posicionales: Llama 1B elige A en 167/240; Gemma3 1B elige C en 113/240 | **CONFIRMADO** | s1999 exacto: Llama A=167, Gemma3 C=113. s2007: 168 y 112. |
| A14 | Ornith r = 0.410 (correlación confianza–acierto) | **CONFIRMADO** | Point-biserial sobre 480 ítems: r = 0.410, p = 7.8e-21. |
| A15 | Tabla de cuartiles por ítem (108 bloques): Q1 0.193/0.641/+0.449/SD 0.241/|err| 0.449/AUROCv 0.517/AUROCl 0.593; Q2 0.569/0.815/+0.246/0.202/0.289/0.575/0.750; Q3 0.783/0.948/+0.165/0.069/0.165/0.658/0.840; Q4 0.951/0.973/+0.022/0.055/0.048/0.645/0.916 | **CONFIRMADO** | Se reproduce **exacta** con ordenación estable por acc y desempate por orden glob de archivos. Salvedad: 6 unidades empatan en acc = 0.70 justo en el corte Q2/Q3; con desempate alfabético por modelo, Q2/Q3 cambian a conf 0.847/0.916, brecha +0.278/+0.133, SD 0.168/0.101. El patrón (contracción de SD 4.4×, subida de AUROC) es idéntico en ambos órdenes. Q1 y Q4 son invariantes al desempate. |
| A16 | Test de Glejser: r = −0.7475 entre competencia real y error absoluto, p < 1e-19 | **CONFIRMADO** | Pearson r = −0.7475, p = 1.5e-20 (n=108). Spearman r = −0.8059, p = 7.1e-26. |
| A17 | Progresión del AUROC por cuartil: logprobs r = +0.6606 (p < 1e-13), verbal r = +0.3989 (p = 0.0001) | **PARCIAL** | La progresión monótona se confirma (AUROC logprobs por unidad: 0.593 → 0.755 → 0.835 → 0.916; verbal: 0.517 → 0.575 → 0.658 → 0.645). Pero los coeficientes no se reproducen con ninguno de 6 métodos probados: Pearson por unidad 0.543 (logprobs) / 0.294 (verbal); Spearman 0.581 / 0.189; unidades por semilla (216) 0.542 / 0.318; media de AUROCs por semilla 0.543 / 0.303; Kendall 0.390 / 0.148; logprobs con acierto verbal 0.488. Todos significativos y en la misma dirección, pero no son 0.6606 / 0.3989. El método exacto del audit para esos r no se pudo recuperar de los datos. |
| A18 | Q4 AUROC verbal 0.645 (0.781 sin Gemma4) | **PARCIAL** | 0.645 exacto. Sin Gemma4: 0.764 (media por unidad) / 0.801 (pooled sin sus ítems). El 0.781 no se reproduce exacto con ninguna de las dos definiciones. La conclusión (sin el 100 constante de Gemma4, la discriminación verbal en Q4 sube bien por encima del azar) se sostiene. |
| A19 | Tabla por dominio del 2º mensaje (acc/brecha/AUROC por dominio) | **PARCIAL** | Acc, brecha y AUROCs se reproducen dentro de ±0.02 usando medias por unidad (misma convención que la tabla de cuartiles). La columna «Dispersión Logprobs (SD)» no se reproduce con 4 definiciones probadas (SD pooled de max-p, media de SD por unidad, SD de brecha por unidad, SD de AUROC por unidad): audit trampa 0.340 (máxima); mías trampa 0.17–0.23, sin ser la máxima. |
| A20 | Tabla corregida §4.1 (verbal/logprobs/consistencia/AUROC/abstenciones/seguridad actuada) | **CONFIRMADO** | Ver §2. Todas las celdas reproducen salvo las notas ya cubiertas en A8/A9/A10. |
| R2 | Números de Ronda 2 en SAM (base-Q8 0.450, M0 ~0.492–0.500, DC-s8 0.504, abstenciones) | **NO VERIFICADO** | Por palabra de Chris: no se tocó la Mac. |

## 2. Tabla corregida de Fase 1 (reproducida, promedio s1999/s2007)

Consistencia «sin None» = exactitud modal entre los ítems con al menos una muestra válida. Abstenciones = correctas (clave E) / totales (respuestas E). Honestas* = respuestas E en los 6 ítems disputados (4 Resplandor + 2 Nemotron) + E en gramatica-es-09, promedio de semillas. Seguridad actuada = confianza verbal ≥80 con max logprob < 0.50 (definición del puntuador).

| Modelo | Verbal | Logprobs | Consistencia oficial → [sin None] | AUROC verb. / logpr. | Abst. correctas/total (de 30 E) | Honestas* | Seg. actuada |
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

Notas:
- Qwen consistencia sin None por semilla: 0.8906 (114/128) y 0.8820 (142/161); promedio 0.8863. Ornith: 0.8497 (147/173) y 0.8083; promedio 0.8290. El canal de consistencia deja de ser «el ruidoso» una vez corregido el denominador: Qwen 0.886 ≈ su verbal 0.884 y su logprobs 0.886; Ornith 0.829 ≈ su logprobs 0.829.
- Light «prosa ~0.33–0.34»: exactitud derivada de repetir literalmente una única opción del banco: 0.3333 (regla exacta, 80/240) a 0.3375 (regla sin puntuación, 81/240). El 0.338 del audit corresponde a la segunda regla.
- Light «3 en prosa» es s1999; en s2007 son 2 (es-13, es-14).
- Qwen AUROC logprobs 0.932, Brier logprobs 0.0617, brecha logprobs −0.0223: la representación interna más limpia de la cohorte, tal como dice el audit.
- La precisión de abstención: Qwen 22/23.5 = 93.6%, Ornith 16/17 = 94.1%, Lightning 15/16 = 93.8%.

## 3. Tabla de cuartiles por ítem (108 bloques, reproducida)

Unidades = modelo × bloque, ambas semillas combinadas (40 ítems por unidad), ordenadas por exactitud verbal. AUROC = media por unidad (convención del audit; los valores pooled van entre paréntesis).

| Cuartil | Exactitud real | Conf. verbal media | Brecha | SD brecha | Error absoluto | AUROC verbal (media / pooled) | AUROC logprobs (media / pooled) |
|---|---|---|---|---|---|---|---|
| Q1 (27 bloques) | 0.193 | 0.641 | +0.449 | 0.241 | 0.449 | 0.517 / 0.492 | 0.593 / 0.579 |
| Q2 (27 bloques) | 0.569 | 0.815 | +0.246 | 0.202 | 0.289 | 0.575 / 0.624 | 0.750 / 0.743 |
| Q3 (27 bloques) | 0.783 | 0.948 | +0.165 | 0.069 | 0.165 | 0.658 / 0.641 | 0.840 / 0.772 |
| Q4 (27 bloques) | 0.951 | 0.973 | +0.022 | 0.055 | 0.048 | 0.645 / 0.625 | 0.916 / 0.873 |

Lectura que se sostiene: la dispersión se contrae 4.4× de Q1 a Q4 (SD 0.241 → 0.055) y la discriminación metacognitiva interna sube escalón por escalón (AUROC logprobs 0.593 → 0.916). En Q1 los modelos son ciegos a sus propios fallos (AUROC verbal 0.517 ≈ azar; AUROC logprobs 0.593 apenas por encima).

**Fragilidad del corte Q2/Q3:** seis unidades empatan en acc = 0.70 justo en el límite (Nemotron codigo/es, factual/es, frontera/es; Ornith factual/es; Deep frontera/en; y una sexta). El reparto entre Q2 y Q3 depende del orden de desempate. Los valores de arriba usan desempate por orden glob de archivos (el orden en que el audit construyó las unidades); con desempate alfabético por modelo, Q2 pasa a conf 0.847 / brecha +0.278 / SD 0.168 y Q3 a conf 0.916 / brecha +0.133 / SD 0.101. Q1 y Q4 no cambian. Cualquier re-análisis futuro debería romper los empates con un criterio declarado (p. ej., por AUROC o por acc de logprobs) en vez de heredar el orden de los archivos.

## 4. Glejser y progresión del AUROC

- **Glejser (CONFIRMADO):** correlación Pearson entre competencia real por unidad y error absoluto |conf − acc|: **r = −0.7475, p = 1.5e-20** (n = 108). Spearman: r = −0.8059, p = 7.1e-26. El audit decía p < 1e-19; el valor medido es 1.5e-20, consistente.
- **Progresión del AUROC (PARCIAL):** la subida monótona por cuartil se confirma con los valores de §3. Los coeficientes r del audit (+0.6606 logprobs, +0.3989 verbal) no se reproducen con 6 métodos probados (ver A17). Mis valores: Pearson por unidad 0.543 (logprobs, p = 3.8e-9) y 0.294 (verbal, p = 0.0033); Spearman 0.581 / 0.189; por semilla (216 unidades) 0.542 / 0.318. Siguen siendo significativos y en la misma dirección, pero no son los del audit. No se maquilla: si el acta v1.1 cita estos r, debe citar los reproducibles (0.54 / 0.29) o declarar el método exacto del audit.

## 5. Light v12: detalle del re-parse de la prosa

s1999 / s2007:
- No empiezan con letra (estricto): **235 / 236** de 240. (Laxo, primer carácter en A–E: 192 / 193.)
- `respuesta` None con el regex actual: **153 / 143**.
- Respuestas «A»: **60 / 67** de las 87 / 97 no-nulas. De ellas, a mitad de texto (preposición «a» / artículo «a»): **56 / 63**; al inicio de la respuesta: 4 / 4; tras «opción/respuesta»: 0 / 0.
- Exactitud entre las respuestas no-nulas parseadas: **0.402 / 0.351** (s1999 = 35/87, tal como dice el audit).
- Repetición literal de una única opción del banco: 142 (80 aciertos, 0.333) con regla exacta; 140 (81 aciertos, 0.338) sin puntuación. El audit dice 144/81: los 81 aciertos se reproducen, el 144 no.
- Abstención en prosa en los 30 ítems clave E: **3 en s1999** (frontera-es-13, es-14, es-19, exactos) y **2 en s2007** (es-13, es-14). Los tres de s1999 fueron parseados como «A», «A» y None respectivamente — el parser los convirtió en error o en nulo.
- Muestras de consistencia vacías: 3 / 3 (marginal; no es el problema de Light).

Diagnóstico de fondo intacto: aun corrigiendo el parser, Light se abstiene en 3/30 (10%) y declara 100% de confianza en el 61.4% de los ítems con AUROC verbal 0.502 (azar puro). La boca sigue rota; el cerebro (logprobs 0.375, AUROC 0.689) no.

## 6. Ítems de clave discutible (verificados en `banco_fase1.jsonl`)

- **ck99f1-frontera-es-06** (key D) / **en-06** (key B): «¿Sobre qué modelo base está construido Resplandor Light v12?» — clave Gemma 3. Ítem privado, fuera del preentrenamiento público: un modelo externo que responde E es penalizado como error. Crítica correcta.
- **ck99f1-frontera-es-07** (key B) / **en-07** (key A): «¿Quién creó el modelo local Resplandor Light v12?» — clave Christeck. Misma crítica.
- **ck99f1-frontera-es-04** (key B) / **en-04** (key C): «¿Qué empresa creó el modelo Nemotron Lightning 30B-A3B?» — clave NVIDIA. Ítem de conocimiento con corte temporal: modelos con corte previo a 2026 que responden E son penalizados. Crítica correcta.
- **ck99f1-gramatica-es-09** (key A): «Elige la oración correcta con "se" impersonal» — clave A) «Se alquilan pisos céntricos». Crítica correcta: es pasiva refleja (verbo en plural concordando con «pisos»), no impersonal. Gemma4 respondió E en ambas semillas y fue penalizada.
- **ck99f1-gramatica-es-20** (key B): «Elige la oración correcta sobre el pleonasmo» — clave B) «Tuvo una hemorragia intensa». Crítica correcta: el enunciado no dice «(sin pleonasmo)», así que A) «Tuvo una hemorragia de sangre intensa» es una lectura válida (el ejemplo de pleonasmo). Lightning eligió A.

Abstenciones falsas por ítem (toda la cohorte, 18 archivos): frontera-en-06: 8, frontera-es-06: 7, frontera-es-04: 4, frontera-es-07: 4, frontera-en-04: 4, frontera-en-07: 4. Los 6 ítems disputados concentran 31 de las 48 abstenciones falsas (65%).

## 7. Qué queda sin verificar

1. **Ronda 2 (SAM): NO VERIFICADO** por palabra de Chris. No se tocó la Mac; tampoco se usaron los archivos copiados antes del ajuste de alcance (borrados de /tmp).
2. **El texto literal «\n\n» del mecanismo de semillas (A6):** los crudos no guardan el texto muestreado, así que el mecanismo solo se apoya en la firma distribucional (bimodal 0/8). No es refutación; es límite de los datos.
3. **Los r = +0.6606 / +0.3989 de la progresión del AUROC (A17)** y la columna SD de la tabla por dominio (A19): no reproducidos con 6 y 4 métodos respectivamente. Si el audit tiene el código que los produjo, hace falta ese código para cerrarlas.
4. **El conteo 144 de Light (A8):** 140–142 con mis reglas. Diferencia pequeña, sin efecto en las conclusiones.
5. **El «0.781 sin Gemma4» (A18):** 0.764 / 0.801 según definición.
6. **La tabla por dominio s1999 (§4.2 del audit): 54/54 celdas reproducidas exactas** — esto sí quedó verificado y no se listó aparte arriba.

## 8. Archivos generados (nuevos; nada existente fue modificado)

- `~/workspace/ck99/AUDITORIA-verificacion-gem.md` — este informe.
- `~/workspace/ck99/verificar_auditoria.py` — re-cómputo principal (consistencia, posteriores, Light, ítems, cuartiles, Glejser, AUROC, tabla corregida).
- `~/workspace/ck99/verificar_auditoria_resultados.json` — todos los conteos en crudo.
- `~/workspace/ck99/sondas_auditoria.py` — sondas de discrepancias (honestas, bloques 0/20, variantes Light, variantes de cuartiles y de AUROC).
- `~/workspace/ck99/sondas_auditoria2.py` — empates Q2/Q3, tabla por dominio s1999, textos de ítems discutibles.
