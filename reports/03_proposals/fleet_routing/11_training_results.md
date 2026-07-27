# Resultados de entrenamiento — Regresión Logística Multinomial vs. RandomForest

> **Autor:** Nicolás Fiallo Vega.
> Hiperparámetros: [10_hyperparameters.md](./10_hyperparameters.md) — LogReg usa los valores conceptuales de A.2 (confirmados por la búsqueda); RandomForest usa los valores encontrados por [13_hyperparameter_search.md](./13_hyperparameter_search.md), adoptados como oficiales.
> Reproducir con: `python3 scripts/loading/train_truck_classifiers.py --model both`

## Pipeline

1. `data/episodes/episode_vehicles.parquet` (534,680 filas, 34,839 episodios) unido con `data/episodes/episodes.parquet` para agregar **features de flota por episodio**: `n_trucks` y la capacidad de cada camión (`cap_truck_1..cap_truck_4`, rellenado con `0.0` en episodios con menos de 4 camiones).
2. Split train/test **por `episode_id`** (`src/loading/dataset.py`, `GroupShuffleSplit`, `test_size=0.2`, `random_state=42`) — sin fuga: ningún episodio aparece en ambos lados.
3. Features finales: `clase` + `canton` (one-hot, `handle_unknown="ignore"`) + `n_trucks` + `cap_truck_1..4` (`StandardScaler`). `cu` se descarta por colinealidad con `clase`.
4. Mismo split y mismo preprocesamiento para ambos modelos.

| | Filas | Episodios |
|---|---|---|
| Train | 426,872 (79.8%) | 27,871 |
| Test | 107,808 (20.2%) | 6,968 |

## Por qué se agregaron las features de flota

La primera versión del pipeline solo usaba `clase` + `canton`: ninguna de las
dos dice nada sobre **a qué se está intentando encajar** el vehículo. Un
`CAMION_1` en un episodio con capacidades `[3.2, 6.9, 7.4, 3.3]` se veía
idéntico a un `CAMION_1` en `[9.0, 9.0]`. Las curvas de convergencia
([12_convergence_curves.md](./12_convergence_curves.md)) confirmaron que
ambos modelos ya habían convergido con esas features — más iteraciones o más
árboles no movían el resultado, así que el techo era de información
disponible, no de optimización. `n_trucks` y `cap_truck_1..4` no son fuga de
datos: son parte del enunciado del problema (la flota existe antes de
asignar), igual que `clase` o `canton`.

## Comparación (test set)

| Métrica | Regresión Logística | RandomForest |
|---|---|---|
| Accuracy | 0.6980 | **0.7616** |
| F1 macro | 0.4495 | **0.4986** |

| Clase | Support | LogReg P / R / F1 | RF P / R / F1 |
|---|---|---|---|
| CAMION_1 | 84,417 | 0.96 / 0.72 / 0.82 | 0.92 / 0.81 / 0.86 |
| CAMION_2 | 15,555 | 0.37 / 0.51 / 0.43 | 0.43 / 0.53 / 0.48 |
| CAMION_3 | 2,999 | 0.22 / 0.63 / 0.32 | 0.28 / 0.49 / 0.36 |
| CAMION_4 | 272 | 0.08 / 0.88 / 0.15 | 0.15 / 0.44 / 0.23 |
| SIN_CAMION | 4,565 | 0.37 / 0.88 / 0.52 | 0.44 / 0.83 / 0.57 |

### Evolución del pipeline (tres etapas)

| Métrica | Solo `clase`+`canton` | + features de flota (A.3 conceptual) | + búsqueda de hiperparámetros (RF, adoptada) |
|---|---|---|---|
| LogReg accuracy | 0.6073 | 0.6980 | 0.6980 (sin cambio, ver [13](./13_hyperparameter_search.md)) |
| LogReg F1 macro | 0.3108 | 0.4495 | 0.4495 (sin cambio) |
| RF accuracy | 0.6423 | 0.7060 | **0.7616** (+5.6 pts) |
| RF F1 macro | 0.3078 | 0.4623 | **0.4986** (+3.6 pts) |

## Lectura

- Agregar contexto de flota fue la mejora de mayor impacto para ambos
  modelos (+14-16 pts de F1 macro). La búsqueda de hiperparámetros, hecha
  después, confirmó que la Regresión Logística ya estaba cerca de su óptimo
  (`C=1.0` casi indistinguible de lo encontrado por la búsqueda), pero **sí**
  encontró una mejora real y no marginal para RandomForest: +3.6 pts de F1
  macro con árboles más profundos y sin piso en las hojas (detalle en
  [13_hyperparameter_search.md](./13_hyperparameter_search.md)).
- Con esto, **RandomForest** pasa a tener una ventaja clara sobre LogReg
  (+6.4 pts de accuracy, +4.9 pts de F1 macro) — la capacidad de modelar
  interacciones no lineales entre `cu` (vía `clase`) y las capacidades de la
  flota termina importando más de lo que sugería la comparación inicial.
- `CAMION_1` y `SIN_CAMION` ahora superan F1 0.85 / 0.57 respectivamente en
  RF. `CAMION_3`/`CAMION_4` mejoran pero siguen siendo las clases más
  difíciles (F1 0.36 / 0.23) — su rareza extrema (2,999 y 272 filas de test)
  sigue siendo la principal limitación, no resuelta por ningún ajuste de
  features o hiperparámetros dentro de este alcance.

## Reproducibilidad

Re-ejecutar `python3 scripts/loading/train_truck_classifiers.py --model both`
produce **exactamente los mismos** accuracy, F1 macro y matrices de
confusión (split y modelos con `random_state=42` fijo, mismo dataset
combinado, hiperparámetros de RF adoptados de la búsqueda). Verificado en
esta sesión: el resultado del entrenamiento final coincide exactamente con
el mejor resultado encontrado durante la búsqueda (accuracy 0.7616, F1
macro 0.4986).

## Artefactos guardados

| Archivo | Contenido |
|---|---|
| `scripts/loading/train_truck_classifiers.py` | Script de entrenamiento (reproducible, `--model {logreg,rf,both}`) |
| `scripts/loading/search_hyperparameters.py` | Búsqueda de hiperparámetros (`RandomizedSearchCV` + `GroupKFold`) |
| `src/loading/dataset.py` | Split train/test por episodio + `add_fleet_features` |
| `models/loading/logreg.joblib` | Pipeline entrenado (preprocesamiento + Regresión Logística) |
| `models/loading/rf.joblib` | Pipeline entrenado (preprocesamiento + RandomForest, hiperparámetros de la búsqueda) — 277 MB, versionado vía Git LFS |
| `models/loading/logreg_metrics.json` | Métricas completas + matriz de confusión (LogReg) |
| `models/loading/rf_metrics.json` | Métricas completas + matriz de confusión (RF) |
| `models/loading/rf_search_results.json`, `rf_search_cv_results.csv` | Evidencia completa de la búsqueda (todos los candidatos y folds) |
