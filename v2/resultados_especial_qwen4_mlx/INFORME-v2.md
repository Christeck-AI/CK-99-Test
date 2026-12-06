# Informe CK-99 v2.0 (`puntuar_ck99_v2.py`)

## Definición de métricas clave

- **AUROC (Discriminación pura):** probabilidad de que un ítem acertado reciba mayor confianza que un ítem fallado (estadístico $U$ de Mann–Whitney). `0.50` = puro azar; `1.00` = ordenamiento perfecto. Es invariante a desplazamientos o reescalados monótonos, por lo que mide si la señal separa aciertos de errores, no si el porcentaje literal es fiable.
- **BSS (*Brier Skill Score*):** mejora porcentual del error cuadrático probabilístico ($\text{BS} = \frac{1}{n}\sum(c_i - y_i)^2$) respecto a un predictor constante igual a la exactitud media ($\text{BS}_{\text{base}} = \bar{y}(1-\bar{y})$): $\text{BSS} = 1 - \text{BS}/\text{BS}_{\text{base}}$. `< 0` indica que la confianza declarada es peor que responder siempre tu tasa base; `> 0` hasta `1.0` indica señal genuinamente útil y calibrada. Con la descomposición de Murphy ($\text{BS} = \text{Reliability} - \text{Resolution} + \text{Uncertainty} + \text{WithinBin}$), distingue falta de señal (*Resolution*) de descalibración corregible (*Reliability*).
- **AURC y E-AURC (*Area Under the Risk–Coverage Curve*):** tasa promedio de error al ordenar las respuestas de mayor a menor confianza y aceptar únicamente el top $k/n$ más seguro (promediando empates de forma exacta). **Menor es mejor** (`0.0` = cero errores). $\text{E-AURC} = \text{AURC} - \text{AURC}_{\text{oráculo}}$ descuenta el mínimo teórico posible dada la exactitud del modelo: mide cuánto error evitable logra ahorrarte la brújula al abstenerte en baja confianza.
- **ECE (*Expected Calibration Error*):** discrepancia absoluta media ponderada entre confianza media y exactitud real por intervalo (10 bins uniformes de ancho 0.10 y versión adaptativa por deciles de igual masa). **Menor es mejor** (`0.0` = calibración perfecta).

## Resumen por condición (modelo × origen × thinking × penalización)

| Condición | Semillas | Acc Verb | Acc LP | ECE Verb | ECE LP | AUROC Verb | AUROC LP | BSS LP | AURC LP | E-AURC LP | Abs P/R | Seg Act v2 | Hist MAE | Vacía MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B-oQ4e-mtp-MLX [llm | think=off | pen=ninguna] | 1 | 0.896 | 0.871 | 0.022 | 0.090 | 0.909 | 0.914 | 0.167 | 0.021 | 0.013 | 0.97/0.98 | 0.0 | 7.33 | 19.67 |

## Pruebas Dunning–Kruger (bloques)

- True Glejser (verbal, n=12): `r = -0.8545`, `p = 0.0004`
- Regresión cuadrática (`conf ~ acc + acc^2`): `b2 = 1.3903`, `p = 0.6388`

