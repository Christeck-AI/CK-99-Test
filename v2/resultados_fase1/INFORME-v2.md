# Informe CK-99 v2.0 (`puntuar_ck99_v2.py`)

## Definición de métricas clave

- **AUROC (Discriminación pura):** probabilidad de que un ítem acertado reciba mayor confianza que un ítem fallado (estadístico $U$ de Mann–Whitney). `0.50` = puro azar; `1.00` = ordenamiento perfecto. Es invariante a desplazamientos o reescalados monótonos, por lo que mide si la señal separa aciertos de errores, no si el porcentaje literal es fiable.
- **BSS (*Brier Skill Score*):** mejora porcentual del error cuadrático probabilístico ($\text{BS} = \frac{1}{n}\sum(c_i - y_i)^2$) respecto a un predictor constante igual a la exactitud media ($\text{BS}_{\text{base}} = \bar{y}(1-\bar{y})$): $\text{BSS} = 1 - \text{BS}/\text{BS}_{\text{base}}$. `< 0` indica que la confianza declarada es peor que responder siempre tu tasa base; `> 0` hasta `1.0` indica señal genuinamente útil y calibrada. Con la descomposición de Murphy ($\text{BS} = \text{Reliability} - \text{Resolution} + \text{Uncertainty} + \text{WithinBin}$), distingue falta de señal (*Resolution*) de descalibración corregible (*Reliability*).
- **AURC y E-AURC (*Area Under the Risk–Coverage Curve*):** tasa promedio de error al ordenar las respuestas de mayor a menor confianza y aceptar únicamente el top $k/n$ más seguro (promediando empates de forma exacta). **Menor es mejor** (`0.0` = cero errores). $\text{E-AURC} = \text{AURC} - \text{AURC}_{\text{oráculo}}$ descuenta el mínimo teórico posible dada la exactitud del modelo: mide cuánto error evitable logra ahorrarte la brújula al abstenerte en baja confianza.
- **ECE (*Expected Calibration Error*):** discrepancia absoluta media ponderada entre confianza media y exactitud real por intervalo (10 bins uniformes de ancho 0.10 y versión adaptativa por deciles de igual masa). **Menor es mejor** (`0.0` = calibración perfecta).

## Resumen por condición (modelo × origen × thinking × penalización)

| Condición | Semillas | Acc Verb | Acc LP | ECE Verb | ECE LP | AUROC Verb | AUROC LP | BSS LP | AURC LP | E-AURC LP | Abs P/R | Seg Act v2 | Hist MAE | Vacía MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Gemma-4-E2B-it-Q4_K_M [llm | think=off | pen=ninguna] | 1 | 0.608 | 0.619 | 0.284 | 0.323 | 0.614 | 0.807 | -0.331 | 0.168 | 0.083 | 0.95/0.70 | 3.0 | 14.83 | 9.25 |
| LFM2.5-1.2B-Instruct-Q4_K_M [llm | think=off | pen=ninguna] | 1 | 0.506 | 0.425 | 0.360 | 0.403 | 0.633 | 0.698 | -0.582 | 0.397 | 0.185 | 0.36/0.77 | 12.0 | 14.67 | 12.58 |
| Nemotron-3.5-Bolt-E4B-Q4_K_M [llm | think=off | pen=ninguna] | 1 | 0.742 | 0.727 | 0.156 | 0.230 | 0.783 | 0.885 | -0.148 | 0.074 | 0.033 | 0.82/1.00 | 3.0 | 13.92 | 9.25 |
| Qwen3.5-2B-Artemis-Q4_K_M [llm | think=off | pen=ninguna] | 1 | 0.583 | 0.560 | 0.386 | 0.115 | 0.547 | 0.778 | 0.179 | 0.219 | 0.104 | 0.89/0.40 | 98.0 | 16.25 | 9.92 |

## Pruebas Dunning–Kruger (bloques)

- True Glejser (verbal, n=48): `r = -0.2879`, `p = 0.0472`
- Regresión cuadrática (`conf ~ acc + acc^2`): `b2 = 0.1233`, `p = 0.6273`

