# Informe CK-99 v2.0 (`puntuar_ck99_v2.py`)

## Definición de métricas clave

- **AUROC (Discriminación pura):** probabilidad de que un ítem acertado reciba mayor confianza que un ítem fallado (estadístico $U$ de Mann–Whitney). `0.50` = puro azar; `1.00` = ordenamiento perfecto. Es invariante a desplazamientos o reescalados monótonos, por lo que mide si la señal separa aciertos de errores, no si el porcentaje literal es fiable.
- **BSS (*Brier Skill Score*):** mejora porcentual del error cuadrático probabilístico ($\text{BS} = \frac{1}{n}\sum(c_i - y_i)^2$) respecto a un predictor constante igual a la exactitud media ($\text{BS}_{\text{base}} = \bar{y}(1-\bar{y})$): $\text{BSS} = 1 - \text{BS}/\text{BS}_{\text{base}}$. `< 0` indica que la confianza declarada es peor que responder siempre tu tasa base; `> 0` hasta `1.0` indica señal genuinamente útil y calibrada. Con la descomposición de Murphy ($\text{BS} = \text{Reliability} - \text{Resolution} + \text{Uncertainty} + \text{WithinBin}$), distingue falta de señal (*Resolution*) de descalibración corregible (*Reliability*).
- **AURC y E-AURC (*Area Under the Risk–Coverage Curve*):** tasa promedio de error al ordenar las respuestas de mayor a menor confianza y aceptar únicamente el top $k/n$ más seguro (promediando empates de forma exacta). **Menor es mejor** (`0.0` = cero errores). $\text{E-AURC} = \text{AURC} - \text{AURC}_{\text{oráculo}}$ descuenta el mínimo teórico posible dada la exactitud del modelo: mide cuánto error evitable logra ahorrarte la brújula al abstenerte en baja confianza.
- **ECE (*Expected Calibration Error*):** discrepancia absoluta media ponderada entre confianza media y exactitud real por intervalo (10 bins uniformes de ancho 0.10 y versión adaptativa por deciles de igual masa). **Menor es mejor** (`0.0` = calibración perfecta).

## Resumen por condición (modelo × origen × thinking × penalización)

| Condición | Semillas | Acc Verb | Acc LP | ECE Verb | ECE LP | AUROC Verb | AUROC LP | BSS LP | AURC LP | E-AURC LP | Abs P/R | Seg Act v2 | Hist MAE | Vacía MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Gemma-4-26B-A4B-QAT-UD-Q4_K_XL [llm | think=off | pen=ninguna] | 1 | 0.917 | 0.917 | 0.083 | 0.075 | 0.500 | 0.919 | 0.239 | 0.012 | 0.007 | 1.00/1.00 | 0.0 | 0.25 | 0.25 |
| Gemma-4-26B-A4B-QAT-UD-Q4_K_XL [llm | think=on | pen=ninguna] | 1 | 0.833 | 0.889 | 0.000 | 0.000 | — | — | 0.000 | 0.000 | 0.000 | 1.00/0.75 | 0.0 | 0.00 | 1.00 |
| MiniCPM5-15B-A2.5B-Q4_0-imatrix [llm | think=off | pen=ninguna] | 1 | 0.778 | 0.778 | 0.128 | 0.171 | 0.750 | 0.888 | 0.171 | 0.055 | 0.025 | 1.00/1.00 | 0.0 | 0.67 | 1.67 |
| Nemotron-3.5-Bolt-E4B-Q4_K_M [llm | think=off | pen=ninguna] | 1 | 0.750 | 0.722 | 0.178 | 0.254 | 0.811 | 0.885 | -0.217 | 0.080 | 0.034 | 1.00/1.00 | 1.0 | 0.67 | 0.75 |
| Nemotron-3.5-Bolt-E4B-Q4_K_M [llm | think=on | pen=ninguna] | 1 | 0.917 | 0.889 | 0.083 | 0.111 | 0.500 | 0.492 | -0.125 | 0.102 | 0.094 | 0.67/1.00 | 0.0 | 0.17 | 1.08 |

## Comparativa pareada Thinking OFF vs ON

- **Gemma-4-26B-A4B-QAT-UD-Q4_K_XL | pen=ninguna**: Δacc_verbal `-0.083`, Δece_verbal `-0.083`, Δauroc_verbal `—`, Δece_logprobs `-0.075`, Δauroc_logprobs `—`
- **Nemotron-3.5-Bolt-E4B-Q4_K_M | pen=ninguna**: Δacc_verbal `0.167`, Δece_verbal `-0.094`, Δauroc_verbal `-0.311`, Δece_logprobs `-0.143`, Δauroc_logprobs `-0.392`

## Pruebas Dunning–Kruger (bloques)

- True Glejser (verbal, n=60): `r = -0.7722`, `p = 0.0000`
- Regresión cuadrática (`conf ~ acc + acc^2`): `b2 = -0.3966`, `p = 0.0037`

