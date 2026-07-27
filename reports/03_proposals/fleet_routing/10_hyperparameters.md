# Hiperparámetros — Regresión Logística Multinomial y RandomForest

> **Autor:** Nicolás Fiallo Vega.
> Reproducir el dataset con: `python3 scripts/build_scenarios.py` (ver [09_scenarios_coverage.md](./09_scenarios_coverage.md)).

## Dataset de entrenamiento

Tabla: `data/episodes/episode_vehicles.parquet` (una fila por vehículo por episodio).

| | |
|---|---|
| Filas totales | 534,680 |
| Episodios | 34,839 (labeler exacto, 100% óptimo — sin etiquetas ruidosas por timeout) |
| Features | `clase` (4 categorías, one-hot) + `canton` (194 valores, one-hot) → ~198 columnas tras encoding. `cu` se descarta: es función determinista 1:1 de `clase` (`config/vehicle_classes.yaml`), colineal al 100% |
| Target | `truck` — multiclase: `CAMION_1`, `CAMION_2`, `CAMION_3`, `CAMION_4`, `SIN_CAMION` |
| Distribución del target | CAMION_1 78.96% · CAMION_2 13.89% · SIN_CAMION 4.24% · CAMION_3 2.66% · CAMION_4 0.25% (1,354 filas) |
| Ratio N / features | ≈ 2,700:1 |

**Nota sobre el desbalance:** la dominancia de `CAMION_1` no es solo un efecto de negocio — la flota sintética de camiones se genera en orden aleatorio por episodio y el labeler exacto (búsqueda exhaustiva, `src/loading/labeler.py`) favorece por construcción el índice de camión más bajo en empates. `CAMION_1` no significa "camión de mayor capacidad", significa "primer camión generado en esa flota". Esto justifica el uso de `class_weight` balanceado en ambos modelos.

Versión de scikit-learn usada: **1.9.0**.

---

## Regresión Logística Multinomial

| Hiperparámetro | Valor | Justificación |
|---|---|---|
| `solver` | `lbfgs` | Default recomendado por scikit-learn para uso general; la dimensión tras one-hot (~198 columnas) es moderada y no requiere `sag`/`saga`, pensados para N mucho mayor. |
| Estrategia multinomial | Automática (no existe `multi_class` en 1.9) | Con 5 clases y `solver` distinto de `liblinear`, scikit-learn optimiza la pérdida multinomial completa por defecto. |
| `l1_ratio` | `0.0` | Equivale al antiguo `penalty='l2'` (parámetro deprecado desde la 1.8). No se necesita L1: el espacio de features ya es reducido y sin redundancia una vez descartado `cu`. |
| `C` | `1.0` | El ratio N/features (~2,700:1) es muy holgado; no hace falta regularización agresiva para controlar sobreajuste. |
| `class_weight` | `balanced` | El desbalance del target es fuerte (78.96% vs. 0.25%); sin este ajuste el modelo tiende a ignorar `SIN_CAMION`, la clase de mayor interés de negocio (vehículos diferidos). |
| `max_iter` | `1000` | Con ~198 variables dummy y clases desbalanceadas, el valor por defecto (100) suele no alcanzar convergencia sin warning. |
| `random_state` | `42` | No afecta a `lbfgs` (determinístico), se fija por higiene y reproducibilidad. |

---

## RandomForest

> Valores actualizados tras búsqueda empírica (`RandomizedSearchCV` +
> `GroupKFold`, ver [13_hyperparameter_search.md](./13_hyperparameter_search.md)).
> La versión conceptual original (`n_estimators=300`, `max_depth=30`,
> `min_samples_leaf=5`, `max_features=sqrt`) queda documentada ahí como
> punto de partida: fue una elección defendible con el razonamiento
> disponible en ese momento, pero la búsqueda encontró una configuración
> con +3.6 pts de F1 macro sobre el mismo test set, así que se adopta como
> valor final.

| Hiperparámetro | Valor | Justificación |
|---|---|---|
| `n_estimators` | `107` | Encontrado por `RandomizedSearchCV` (`GroupKFold`, 5 folds, `scoring=f1_macro`). Las curvas de convergencia ya mostraban que el F1 macro se estabiliza mucho antes de 300 árboles, así que un valor más chico no sorprende — reduce tiempo de entrenamiento sin costo de métrica. |
| `max_depth` | `47` | Encontrado por la búsqueda; sustancialmente mayor que la elección conceptual (30). Con las features de flota (`n_trucks`, `cap_truck_1..4`) agregadas, hay splits numéricos finos (comparar capacidad restante vs. CU del vehículo) que un árbol menos profundo no llega a resolver. |
| `min_samples_leaf` | `1` | Encontrado por la búsqueda; sin piso mínimo por hoja. En principio esto favorece sobreajuste, pero la mejora se sostiene en el **test set** (no solo en CV), así que es una ganancia real y no ruido — ver discusión en 13_hyperparameter_search.md. |
| `max_features` | `log2` | Encontrado por la búsqueda; más restrictivo que `sqrt` (menos features candidatas por split → árboles más decorrelacionados entre sí, típicamente ayuda en ensambles grandes con muchas dummies de alta cardinalidad como `canton`). |
| `class_weight` | `balanced_subsample` | Sin cambios: con `bootstrap=True` (default), recalcula los pesos por la submuestra bootstrap de cada árbol en vez de una sola vez sobre todo el dataset — más preciso dado que `CAMION_4` es tan rara que su proporción varía entre submuestras. No se incluyó en el espacio de búsqueda: ya estaba justificado conceptualmente y no se quiso re-discutir el manejo de desbalance en la misma búsqueda que afina magnitudes. |
| `random_state` | `42` | Sin cambios: reproducibilidad y comparación directa contra la Regresión Logística (mismo split). |
| `n_jobs` | `-1` | Sin cambios: usa los núcleos disponibles de la máquina; no es un hiperparámetro del modelo sino de cómputo. |

**Nota práctica:** con `max_depth=47` y `min_samples_leaf=1` los árboles son
mucho más grandes que con los valores conceptuales — el artefacto entrenado
(`models/loading/rf.joblib`) pesa 277 MB (antes 7 MB), versionado vía Git
LFS (`.gitattributes`).
