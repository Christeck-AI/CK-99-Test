# CK-99 v2.0 — LinkedIn Post & Visual Pack

Todos los números están verificados directamente contra [`INFORME-v2.md`](../resultados_fase1/INFORME-v2.md), [`metricas_v2.json`](../resultados_fase1/metricas_v2.json), [`INFORME-v2.md (Especial MLX)`](../resultados_especial_qwen4_mlx/INFORME-v2.md) y [`PAPER-CK99-v2.0.md`](../PAPER-CK99-v2.0.md).

---

## Opción 1 — Post Principal en Español (Listo para copiar y pegar)

**¿Los LLMs también sufren el efecto Dunning–Kruger? Acabamos de publicar CK-99 v2.0 y la respuesta estadística es SÍ — pero con un giro fascinante frente a los humanos.**

Tras auditar los artefactos estadísticos de la v1 (el efecto techo y las regresiones a la media que históricamente han engañado a tantos estudios), construimos **CK-99 v2.0**: un banco privado de **480 ítems nuevos** en 6 dominios (lógica, gramática, factual, trampa, código y frontera, ES/EN), un solo endpoint `/v1/chat/completions` unificado y 3 canales simultáneos: confianza verbal, log-probabilidades sin restricciones y autoconsistencia ($k=8$).

Evaluamos una cohorte uniforme de **12 modelos GGUF locales** (`1.2B` a `35B`, `5,760` evaluaciones con `Thinking OFF`), más una corrida especial en **MLX** (`Qwen4-35B-A3B`).

**Lo que queda comprobado (4 de 4 pruebas anti-artefacto):**
1️⃣ **Es real, no ruido estadístico:** El test *True Glejser* sobre residuos da `r = -0.398` verbal (`p = 8.1e-7`) y `r = -0.555` en log-probs (`p = 5.2e-13`), completamente fuera de nuestra banda nula Monte Carlo (`IC95 [-0.17, +0.16]`), con curvatura cuadrática significativa (`p = 0.042`).
2️⃣ **La "doble carga" libre de efecto techo:** En el cuartil más débil (`Q1`, `43.5%` de exactitud), los modelos declaran `88.1%` de confianza (**+44.6 pp** de brecha) y casi no distinguen sus aciertos de sus errores (`AUROC LP = 0.684`). En `Q4` (`96.5%`), esa brújula interna sube monotónicamente a **`0.961`** (`r = +0.782, p = 1.0e-29`).
3️⃣ **Ocurre incluso dentro de cada modelo (11/12):** Incluso modelos de élite caen en sesgo Dunning–Kruger dentro de los bloques donde son más débiles (`Llama-3.1-8B` `-0.83`, `Qwen3.5-9B` `-0.74`, `Qwen3.8-27B` `-0.70`, `Gemma-4-26B` `-0.63`).

**Dos diferencias clave frente a los humanos:**
🔹 **En Q4 no hay "síndrome del impostor":** Los humanos expertos suelen subestimarse ligeramente; los LLMs de élite no (`+1.7 pp`, cero subestimación).
🔹 **"Teatro de certeza verbal":** En modelos medianos y varios MoE, el modelo **sí sabe por dentro que duda** (`AUROC LP = 0.81–0.92`), pero **actúa certeza al responder** (`AUROC Verb = 0.55–0.65`). Caso extremo: `Qwen3.6-35B-A3B` (`0.923` interno vs `0.581` verbal).

**Los ganadores de la Fase 1A:**
🏆 **Exactitud y calibración LP:** `Qwen3.8-27B-Q4_K_M` denso (**90.6%**, `ECE LP = 0.025`, `100%` recall en abstención).
🧭 **Mejor brújula interna:** `Gemma-4-26B-A4B-QAT` (**90.2%**, `AUROC LP = 0.950`, `0` respuestas seguras falsas en ítems imposibles).
⚡ **Eficiencia extrema:** `MiniCPM5-15B-A2.5B` (**75.6%** activando solo `2.5B` parámetros), superando a `Llama-3.1-8B` (`62.5%`) y `Carbon-X-14B` (`70.6%`).
🍎 **Mención especial MLX (`oMLX 0.8.5`):** `Qwen4-35B-A3B-oQ4e-mtp` logra **89.6%** y la mejor alineación verbal medida hasta ahora (**`AUROC Verb = 0.909`**, **`ECE Verb = 0.022`**).

**Nota de rigor científico (Correlación vs. Causalidad):**
La Fase 1A demuestra **correlación rigurosa**, aún no causalidad. Para demostrar causalidad, las siguientes fases intervienen sobre el *mismo modelo*: **Fase 1B** (`Thinking OFF → ON` pareado), **Fase 2** (cuantización escalonada + penalización explícita en prompt para separar ignorancia real vs. teatro verbal) y **piloto humano** sobre 120 ítems ancla.

Además, comprobamos que **Platt scaling** fuera de muestra (`5-fold` y `LODO OOD`) rescata los log-probs de **12/12 modelos** (`BSS > 0`), pero no puede salvar señales verbales planas.

📄 Paper oficial completo (`PAPER-CK99-v2.0.md`), código, métricas JSON y release `v2.0.0` (MIT):
👉 https://github.com/Christeck-AI/CK-99-Test
👉 Release: https://github.com/Christeck-AI/CK-99-Test/releases/tag/v2.0.0

*(El banco privado de 480 ítems permanece reservado bajo licencia vía christeck.com para evitar contaminación de entrenamiento).*

#LLM #AIResearch #Metacognition #DunningKruger #Calibration #LocalAI #MachineLearning #OpenSource #ChristeckLabs

---

## Opción 2 — English Companion Post (Ready to paste)

**Do LLMs actually exhibit the Dunning–Kruger effect? CK-99 v2.0 confirms it statistically—while revealing a critical divergence from human cognition.**

After auditing v1 artifacts (ceiling compression and regression to the mean), we built **CK-99 v2.0**: a freshly authored, leakage-audited **480-item bilingual battery** across 6 cognitive domains, evaluated over a unified `/v1/chat/completions` endpoint across three simultaneous channels (verbal confidence, unconstrained token log-probabilities, and $k=8$ self-consistency).

Across **12 uniform local GGUF models** (`1.2B` to `35B`, `5,760` evaluations, `Thinking OFF`) plus an isolated **MLX** special run (`Qwen4-35B-A3B`):

- **Genuine Dunning–Kruger (4/4 anti-artifact checks):** True Glejser residual correlation reaches `r = -0.398` verbal (`p = 8.1e-7`) and `r = -0.555` log-probs (`p = 5.2e-13`), far outside our 500-run Monte Carlo null band (`[-0.17, +0.16]`), with significant quadratic curvature (`p = 0.042`).
- **Ceiling-free dual burden:** Bottom-quartile blocks (`Q1`, `43.5%` acc) report `88.1%` verbal confidence (`+44.6 pp` gap) and weak error discrimination (`log-prob AUROC = 0.684`). By `Q4` (`96.5%`), `log-prob AUROC` climbs monotonically to **`0.961`** (`r = +0.782, p = 1.0e-29`).
- **Within-model persistence (11/12):** Even top models lose calibration on their weaker blocks (`Qwen3.8-27B` `r = -0.70`, `Gemma-4-26B` `r = -0.63`, `Llama-3.1-8B` `r = -0.83`).
- **Two key differences vs. humans:**
  1. **No Q4 underestimation:** Elite LLMs do not show human-like top-quartile modesty (`+1.7 pp` gap vs. null `[-6.1, -2.1 pp]`).
  2. **Verbal certainty theater:** Intermediate and MoE models often *know internally* when they are guessing (`log-prob AUROC = 0.81–0.92`) yet speak with `94–99%` certainty (`verbal AUROC = 0.55–0.65`).
- **Top Cohort Leaders:** `Qwen3.8-27B` dense (**90.6%** Acc, `0.025` LP ECE, `1.00` abstention recall), `Gemma-4-26B-A4B` (**90.2%** Acc, **`0.950`** LP AUROC, `0` confident fabrications), `MiniCPM5-15B-A2.5B` (**75.6%** with `2.5B` active), and special MLX run `Qwen4-35B-A3B` (**89.6%** Acc, **`0.909`** verbal AUROC).
- **Correlation vs. Causality:** Phase 1A proves rigorous correlation; Phases 1B (`Thinking ON`), Phase 2 (quantization & penalty interventions), and a 120-item human anchor pilot isolate causal mechanisms. Meanwhile, out-of-fold Platt scaling rescues **12/12** models on log-probs (`BSS > 0`).

Full English paper (`v2/PAPER-CK99-v2.0.md`), code, and `v2.0.0` Release (MIT):
👉 https://github.com/Christeck-AI/CK-99-Test
👉 https://github.com/Christeck-AI/CK-99-Test/releases/tag/v2.0.0

#LLM #Calibration #DunningKruger #AIResearch #LocalAI #MachineLearning #OpenSource

---

## Guía de Assets Visuales en `v2/linkedin_pack/`

### Opción A — Post en Movimiento (Video MP4 o GIF animado)
LinkedIn reproduce automáticamente videos cortos MP4 en bucle (mayor nitidez en feed) o GIFs en comentarios/artículos:
- **MP4 optimizado (`~292 KB`, 12.8s, 3 escenas):** `ck99_v2_linkedin_anim.mp4`
- **GIF animado (`~700 KB`, 12.8s, 3 escenas):** `ck99_v2_linkedin_anim.gif`

### Opción B — Carrusel de 4 Gráficas Explicativas (o collage de 4 imágenes en el post)
1. **`01_dunning_kruger_cuartiles.png`** — Cuartiles `Q1 → Q4`: brecha `+44.6 → +1.7 pp` (sin subestimación en `Q4`) + progresión `AUROC LP 0.684 → 0.961` y pruebas anti-artefacto.
2. **`02_teatro_de_certeza_canales.png`** — *Teatro de certeza verbal*: `AUROC Verbal` vs. `AUROC Log-Probs` en los 12 modelos GGUF (`12/12` ganan en LP) + mención especial MLX (`Qwen4-35B-A3B` alineado en `0.909 / 0.914`).
3. **`03_frontera_12modelos_y_mlx.png`** — Frontera de exactitud global (`%`) vs. brújula interna (`AUROC LP`) destacando `Qwen3.8-27B` (`90.6%`), `Gemma-4-26B` (`90.2%`, `0.950`), `Qwen4-35B MLX*` (`89.6%`) y `MiniCPM5-15B-A2.5B` (`75.6%`).
4. **`04_within_model_y_platt.png`** — Persistencia intra-modelo (*True Glejser* negativo en `11/12`) y rescate de calibración log-probs por *Platt Scaling* (`12/12` pasan a `BSS > 0`).
