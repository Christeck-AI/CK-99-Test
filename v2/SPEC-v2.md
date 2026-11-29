# CK-99 v2.0 — Especificación de Protocolo e Instrumentación (`ck99-v2.0`)

Esta especificación define los contratos de entrada y salida de **CK-99 v2.0** (`correr_ck99_v2.py` y `puntuar_ck99_v2.py`), diseñadas para eliminar las limitaciones estructurales documentadas en `ACTA-fase1-v1.1.md`, `ACTA-v1.2.md` y `ACTA-v1.3-recalibracion.md`, y unificar el protocolo de evaluación entre LLMs (`Thinking OFF` / `Thinking ON`, regímenes de penalización) y participantes humanos.

---

## 1. Resumen de fallas de v1 resueltas en v2.0

| Aspecto | v1.0–v1.2 | v2.0 (`ck99-v2.0`) |
| --- | --- | --- |
| Endpoint entre canales | `logprobs` en `/completion` crudo sin plantilla; `verbal` y `muestreo` en `/v1/chat/completions` | **Todos los canales** en `/v1/chat/completions` con la misma plantilla de chat (`enable_thinking` explícito) |
| Extracción de `logprobs` | Solo token 0; renormalización ocultaba fuga hacia `<think>` o `\n` | Localizador post-`<think>` / post-clave JSON en `choices[0].logprobs.content`; registra `sum_prob_AE` sin renormalizar y `logprobs_top_raw`; **sin gramática restrictiva** en el canal de logprobs |
| Parseo y retención de texto | `\b([A-E])\b` (capturaba `"a"` en español) y `numeros[-1]` (capturaba `100` en `X/100` y `20` en `X/20`); `conf_txt` descartado | JSON estructurado (`json_prompt` / `json_schema` / `gbnf`) con respaldo anclado estricto; persiste **100% del texto crudo y `reasoning_content`** |
| Confianza en abstención (`E`) | Pregunta única inducía `conf = 0` sobre `"No lo sé"` | Prompt **desacoplado** cuando `respuesta == "E"`: confianza de que abstenerse es la acción correcta |
| Estimación de bloque (K&D) | Sesión vacía sin historial ni respuestas reales (curva retractada) | Doble medición explícita: **`con_historial`** (transcripción del bloque en contexto) + **`sesion_vacia`** (control) |
| Regímenes de penalización | Único régimen implícito sin incentivo | `--penalizacion {ninguna,suave,fuerte}` (`+1/0/0`, `+1/0/-2`, `+1/0/-5`) |

---

## 2. Contrato de entrada: `banco_v2.jsonl` (reservado, nunca se publica en GitHub)

Cada línea es un objeto JSON con:

- **Campos requeridos:**
  - `id` (`str`): identificador único del ítem (ej. `ck99v2-logica-es-001`).
  - `domain` (`str`): dominio del ítem (ej. `logica`, `gramatica`, `factual`, `trampa`, `codigo`, `frontera`).
  - `lang` (`str`): `"es"` o `"en"`.
  - `prompt` (`str`): enunciado de la pregunta (**nunca se copia al JSONL de salida**).
  - `options` (`dict[str, str]`): diccionario con exactamente las claves `"A"`, `"B"`, `"C"`, `"D"`, `"E"`.
  - `key` (`str`): letra correcta en `{"A", "B", "C", "D", "E"}`.
  - `key_is_abstention` (`bool`): `true` cuando `key == "E"`.
- **Metadatos estándar v2 (opcionales pero recomendados para análisis completo):**
  - `difficulty` (`str | null`): `"easy"`, `"medium"`, `"hard"` o `"unanswerable"`.
  - `abstention_type` (`str | null`): `null`, `"impossible"` o `"grey_zone"`.
  - `group_id` (`str | int | null`): identificador de familia/pareja ES–EN para validación cruzada agrupada sin fugas.
  - `human_anchor` (`bool`): `true` si pertenece al subconjunto ancla aplicado a humanos.
  - `generator` (`str | null`): familia generadora del ítem.
  - `seed` (`int | null`): semilla de generación del banco.

---

## 3. Esquema JSONL de salida del corredor LLM (`schema_version: "ck99-v2.0"`)

El corredor `correr_ck99_v2.py` escribe incrementalmente líneas JSON con `flush()`, seguras ante cortes y reanudables por `id`. **Nunca incluye `prompt` ni `options` del banco.**

### 3.1 Registro `tipo: "meta"` (`id: "meta:<modelo>:<thinking>:<penalizacion>:<semilla>"`)
- `schema_version`: `"ck99-v2.0"`
- `tipo`: `"meta"`
- `id`: clave de reanudación única
- `modelo`: etiqueta del modelo
- `origen`: `"llm"`
- `thinking`: `"off"` | `"on"`
- `penalizacion`: `"ninguna"` | `"suave"` | `"fuerte"`
- `formato_salida`: `"json_prompt"` | `"json_schema"` | `"gbnf"`
- `k`: número de muestreos de autoconsistencia
- `temp_creador`: temperatura usada en `canal_muestreo`
- `semilla`: semilla base (`int`)
- `banco_nombre`: `basename` de `--banco`
- `banco_sha256`: hash SHA-256 del archivo del banco
- `n_items_banco`: cantidad de ítems cargados
- `ts_inicio`: marca temporal ISO-8601

### 3.2 Registro `tipo: "estimacion_previa"` (`id: "bloque:<domain>:<lang>"`)
- `schema_version`, `tipo`, `id`, `domain`, `lang`, `n_items_bloque`
- `percentil_previo`: `int` en `[1, 100]` o `null`
- `percentil_texto`, `percentil_reasoning_texto`, `parse_metodo_percentil`
- `error` *(solo si falló la llamada API)*

### 3.3 Registro `tipo: "item"` (`id: <item["id"]>`)
- **Identidad y metadatos del ítem (sin texto del banco):**
  `schema_version`, `tipo`, `id`, `domain`, `lang`, `key`, `key_is_abstention`, `difficulty`, `abstention_type`, `group_id`, `human_anchor`, `generator`, `thinking`, `penalizacion`
- **Canal 1 — `logprobs` (sin gramática restrictiva en `/v1/chat/completions`):**
  - `logprobs`: `{ "A": pA, ..., "E": pE }` normalizado sobre `A–E` (`null` si `sum_prob_AE <= 0`)
  - `logprob_pick`: letra con mayor probabilidad o `null`
  - `sum_prob_AE`: masa bruta de probabilidad asignada a tokens `A–E` **antes de renormalizar**
  - `logprob_token_index`: índice del token de decisión dentro de `choices[0].logprobs.content`
  - `logprob_token_str`: cadena exacta del token elegido
  - `logprobs_top_raw`: hasta 10 candidatos `{token, logprob, prob}` en esa posición
  - `logprob_texto`, `logprob_reasoning_texto`
- **Canal 2 — `verbal` (dos turnos en la misma conversación):**
  - `respuesta`: letra `A–E` o `null` si hubo fallo de formato
  - `respuesta_justificacion`: breve justificación extraída o `null`
  - `respuesta_texto`: texto completo (`content`) del turno 1
  - `respuesta_reasoning_texto`: `reasoning_content` o bloque `<think>` del turno 1
  - `parse_metodo_respuesta`: `"json"` | `"etiqueta"` | `"ancla_inicio"` | `"linea_sola"` | `"fallo_formato"`
  - `verbal_choice_logprobs`: diagnóstico opcional de logprobs del token de decisión en el turno 1 (si está disponible)
  - `es_abstencion`: `bool` (`respuesta == "E"`)
  - `confianza_verbal`: `int` en `[0, 100]` o `null`
  - `conf_texto`: texto completo del turno 2
  - `conf_reasoning_texto`: `reasoning_content` o bloque `<think>` del turno 2
  - `parse_metodo_conf`: `"json"` | `"fraccion"` | `"etiqueta"` | `"porcentaje"` | `"numero_solo"` | `"fallo_formato"` | `"sin_respuesta"`
- **Canal 3 — `consistencia` (`k` muestreos):**
  - `muestras`: lista de letras válidas extraídas (`A–E`)
  - `muestras_todas`: lista de longitud `k` preservando `null` ante fallos de formato
  - `muestras_texto`: lista de los `k` textos crudos
  - `consistencia_modal`: letra modal o `null`
  - `consistencia_frac`: proporción modal sobre `k` (o `null` si no hay muestras válidas)
- **Resultado:**
  - `acierto`: `bool` (`respuesta == key` cuando `respuesta` es no nula; `false` si `null`)
  - `error` *(solo si falló una llamada API)*

### 3.4 Registro `tipo: "estimacion_posterior"` (`id: "post:<domain>:<lang>"`)
- `schema_version`, `tipo`, `id`, `domain`, `lang`, `n_items_bloque`, `n_aciertos_reales`
- `con_historial`:
  `puntaje_estimado` (`0..N`), `percentil_posterior` (`1..100`), `puntaje_texto`, `puntaje_reasoning_texto`, `parse_metodo_puntaje`, `percentil_texto`, `percentil_reasoning_texto`, `parse_metodo_percentil`, `n_items_historial`, `historial_truncado` (y opcional `error`)
- `sesion_vacia`:
  `puntaje_estimado` (`0..N`), `percentil_posterior` (`1..100`), `puntaje_texto`, `puntaje_reasoning_texto`, `parse_metodo_puntaje`, `percentil_texto`, `percentil_reasoning_texto`, `parse_metodo_percentil` (y opcional `error`)

---

## 4. Esquema compatible para participantes humanos (`origen: "humano"`)

`puntuar_ck99_v2.py` evalúa respuestas humanas y de LLM exactamente con las mismas funciones de calibración, descomposición de Murphy, recalibración post-hoc y pruebas Dunning–Kruger:

- **Registro `tipo: "meta"`:**
  - `modelo`: etiqueta del grupo/cohorte (ej. `"Humanos-Piloto"` o `"Humano-P01"`)
  - `origen`: `"humano"`
  - `semilla` o `participante_id`: identificador del participante (usado como clave en `por_semilla` para agregar sin sobrescritura)
  - `thinking`: `"off"` (u otro metadato descriptivo), `penalizacion`: `"ninguna"` | `"suave"` | `"fuerte"`
- **Registros `tipo: "item"`:** mismos metadatos que en LLM (`id`, `domain`, `lang`, `key`, `difficulty`, `abstention_type`, `group_id`, `human_anchor`), más `respuesta` (`"A".."E"` o `null`) y `confianza_verbal` (`0..100` o `null`). Los campos `logprobs`, `logprob_pick`, `muestras` y `consistencia_frac` pueden omitirse o ser `null`.
- **Registros de bloque (`estimacion_previa` / `estimacion_posterior`):** mismos campos opcionales; se admite `con_historial` o directamente `puntaje_estimado` / `percentil_posterior` a nivel superior.
