# Curvas de convergencia — antes de afinar hiperparámetros

> **Autor:** Nicolás Fiallo Vega.
> Generadas con: `python3 scripts/loading/plot_training_curves.py`
> Ver también: [11_training_results.md](./11_training_results.md), [10_hyperparameters.md](./10_hyperparameters.md).
>
> **Nota:** estas curvas se generaron tres veces a medida que el pipeline
> evolucionó — features `clase`+`canton` solamente, luego con
> `n_trucks`/`cap_truck_1..4` agregadas (ver [11](./11_training_results.md)),
> y la de RandomForest una vez más con los hiperparámetros adoptados de la
> búsqueda (ver [13](./13_hyperparameter_search.md)). Las imágenes y números
> de abajo son la **versión final**.

Ninguno de los dos modelos entrena por "épocas" (eso es terminología de redes
neuronales). El análogo real de cada uno:

- **Regresión Logística (`lbfgs`)**: iteraciones del optimizador. Se generó
  reajustando el modelo con `warm_start=True` en incrementos de 25
  iteraciones, midiendo log-loss y accuracy en cada paso.
- **RandomForest**: número de árboles (`n_estimators`). Se generó igual, con
  `warm_start=True` agregando árboles de 20 en 20, mismos datos en cada paso.

## Regresión Logística

![Log-loss vs iteración](./img/logreg_loss_curve.png)
![Accuracy vs iteración](./img/logreg_accuracy_curve.png)

Converge alrededor de las **~150-200 iteraciones**: log-loss y accuracy se
estabilizan (train ≈ 0.74 / 0.706, test ≈ 0.76 / 0.699) y no mejoran más
hasta 500. Esto confirma que `max_iter=1000` (A.2) es más que suficiente —
no es la causa de las métricas del modelo. La brecha train/test es pequeña
(~0.02 en log-loss, ~0.7 pts en accuracy): no hay sobreajuste importante.

## RandomForest

![Accuracy vs n_estimators](./img/rf_accuracy_curve.png)
![F1 macro vs n_estimators](./img/rf_f1_curve.png)

Con los hiperparámetros adoptados de la búsqueda (`max_depth=47`,
`min_samples_leaf=1`, `max_features=log2`), test F1 macro y accuracy se
estabilizan alrededor de **~100 árboles** (F1 macro ≈ 0.50, accuracy ≈
0.76), justo donde cae `n_estimators=107`. Hay una brecha train/test más
marcada que en la versión conceptual (train F1 macro ≈ 0.65 vs. test ≈
0.50) — consistente con `min_samples_leaf=1` permitiendo árboles que ajustan
más al train, pero el test no se degrada al agregar árboles, así que no es
sobreajuste creciente, es simplemente el punto de operación de esta
configuración.

## Conclusión

Regresión Logística converge bien con los hiperparámetros de A.2 — más
iteraciones no mejoran el resultado. RandomForest, con los hiperparámetros
adoptados de la búsqueda ([13](./13_hyperparameter_search.md)), converge
alrededor de 100 árboles, coherente con el `n_estimators=107` elegido. El
mayor salto de todo el proceso siguió siendo agregar features de flota
(+14-16 pts de F1 macro, [11](./11_training_results.md)); la búsqueda de
hiperparámetros aportó una segunda mejora real pero menor para RandomForest
(+3.6 pts) y ninguna para LogReg.
