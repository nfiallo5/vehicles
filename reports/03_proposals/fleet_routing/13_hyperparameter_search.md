# Búsqueda de hiperparámetros (RandomizedSearchCV + GroupKFold)

> **Autor:** Nicolás Fiallo Vega.
> Reproducir con: `python3 scripts/loading/search_hyperparameters.py --model both`
> Ver también: [10_hyperparameters.md](./10_hyperparameters.md) (elección conceptual), [11_training_results.md](./11_training_results.md) (features de flota), [12_convergence_curves.md](./12_convergence_curves.md) (convergencia).

## Metodología

Complemento **empírico** a la elección conceptual de A.2/A.3: en vez de
razonar el valor de cada hiperparámetro, se prueban varias combinaciones y
se elige la que mejor rinde en datos de validación.

- **`RandomizedSearchCV`**: muestrea N combinaciones al azar del espacio de
  búsqueda (más barato que `GridSearchCV` exhaustivo, con calidad
  comparable).
- **`cv=GroupKFold(n_splits=5)`**, agrupado por `episode_id`: un `KFold`
  normal reintroduciría la fuga entre episodios que se resolvió en B.1
  (vehículos del mismo episodio repartidos entre el fold de "entrenamiento"
  y el de "validación" de un candidato).
- **`scoring='f1_macro'`**: la métrica que realmente importa dado el
  desbalance del target (igual que en B.2/B.3/11).
- El **test set** (el mismo split de B.1) queda completamente al margen de
  la búsqueda — solo se usa una vez, al final, para reportar la cifra
  comparable con B.2/B.3/11.
- `class_weight` se deja **fijo** (`balanced` / `balanced_subsample`): la
  búsqueda refina magnitudes (`C`, `max_depth`, etc.), no vuelve a discutir
  la decisión de manejo de desbalance ya justificada en A.2/A.3.

## Regresión Logística

Espacio de búsqueda: `C ~ loguniform(1e-3, 1e2)` (único grado de libertad
real; `solver`, `l1_ratio`, `max_iter`, `class_weight` ya fijados por A.2 y
confirmados por [12_convergence_curves.md](./12_convergence_curves.md)).
25 candidatos × 5 folds = 125 fits, 215s.

| | A.2 (conceptual) | Búsqueda |
|---|---|---|
| `C` | 1.0 | **14.53** |
| CV f1_macro | — | 0.4528 |
| Test accuracy | 0.6980 | 0.6972 |
| Test f1_macro | 0.4495 | 0.4489 |

**Lectura:** la búsqueda encontró un `C` muy distinto (14.5 vs. 1.0) pero el
resultado en test es **prácticamente idéntico** (diferencia de 0.0006 en F1
macro, dentro del ruido). Confirma lo anticipado: `C=1.0` ya estaba en la
zona plana de la curva de regularización — el modelo tiene tanto margen
(ratio N/features favorable) que el valor exacto de `C` casi no importa.
Se mantiene `C=1.0` en el reporte final por ser la elección justificada
conceptualmente y por simplicidad, dado que la búsqueda no aporta mejora
real.

## RandomForest

Espacio de búsqueda: `n_estimators ~ randint(50,250)`, `max_depth ~
randint(10,50)`, `min_samples_leaf ~ randint(1,20)`, `max_features ∈
{sqrt, log2, 0.5, None}`. 12 candidatos × 5 folds = 60 fits, **94 min**
(algunas combinaciones con `max_depth` alto + `max_features=None` tardaron
>30 min por fold — bosques sin límite de features consideran las ~205
columnas en cada split, mucho más caro que `sqrt`/`log2`).

| | A.3 (conceptual) | Búsqueda |
|---|---|---|
| `n_estimators` | 300 | **107** |
| `max_depth` | 30 | **47** |
| `min_samples_leaf` | 5 | **1** |
| `max_features` | `sqrt` | **`log2`** |
| CV f1_macro | — | 0.5009 |
| Test accuracy | 0.7060 | **0.7616** |
| Test f1_macro | 0.4623 | **0.4986** |

**Lectura:** a diferencia de la Regresión Logística, acá la búsqueda **sí
encontró una mejora real**: +5.6 pts de accuracy, +3.6 pts de F1 macro.
Contradice la expectativa de "ganancia marginal" que se había planteado
antes de correrla — vale decirlo explícitamente en el reporte, es parte de
hacer el proceso honesto. La combinación ganadora es notablemente distinta
de la elección conceptual de A.3: árboles **más profundos** (47 vs. 30) y
**sin piso en las hojas** (`min_samples_leaf=1` vs. 5) — con las features de
flota ya agregadas, hay splits numéricos finos que vale la pena resolver con
precisión (p.ej. "la capacidad restante es 0.3 CU mayor que este vehículo"),
algo que un límite de profundidad/hojas más conservador no dejaba explotar.
`min_samples_leaf=1` sí implica más riesgo de sobreajuste en principio, pero
la ganancia se sostiene en el **test set** (no es un artefacto de CV), así
que es una mejora legítima, no ruido.

## Conclusión

Resultado mixto y honesto: en **Regresión Logística** la búsqueda confirmó
que la elección conceptual de A.2 ya estaba cerca del óptimo (diferencia
despreciable). En **RandomForest**, en cambio, sí valió la pena — una
mejora de +3.6 pts de F1 macro que **no** se explica por lo que ya sabíamos
(convergencia, features de flota), sino por una combinación de
profundidad/hojas que la intuición de A.3 no habría encontrado sola. Esto no
invalida el razonamiento de A.3 (era una elección conservadora y defendible
con los datos que existían en ese momento) — muestra el valor complementario
de combinar justificación conceptual con validación empírica.

**Decisión:** se adopta la configuración encontrada por la búsqueda como el
RandomForest oficial del reporte. `10_hyperparameters.md` (A.3) y
`11_training_results.md` (B.3/B.4) se actualizaron para reflejarla;
`models/loading/rf.joblib` se reentrenó con estos valores en un solo `fit`
(sin CV) y reprodujo exactamente el resultado de la búsqueda (accuracy
0.7616, F1 macro 0.4986) — confirma que no era un artefacto de la validación
cruzada. LogReg mantiene los valores conceptuales de A.2 (`C=1.0`), ya que la
búsqueda no encontró mejora real.

**Nota práctica:** con `max_depth=47` y `min_samples_leaf=1`, `rf.joblib`
pesa 277 MB (antes 7 MB) — se agregó a Git LFS (`.gitattributes`) para poder
versionarlo.

Resultados completos y `cv_results_` de ambas búsquedas guardados en
`models/loading/{logreg,rf}_search_results.json` y `*_search_cv_results.csv`.
