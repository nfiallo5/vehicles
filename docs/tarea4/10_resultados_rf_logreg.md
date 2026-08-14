# Resultados: RandomForest y regresión logística multinomial

> Autor: Nicolás Fiallo · 13 de agosto de 2026
> Para: el equipo (Juan Francisco Fernández Ramos, Víctor Borbor)
> Cubre VI-B (Regresión logística multinomial) y VI-C (Random Forest), hoy vacías en el
> reporte. Contexto de diseño en
> [`09_labeler_y_diseno_rf_logreg.md`](09_labeler_y_diseno_rf_logreg.md) — léanlo primero,
> explica por qué estos dos modelos usan una formulación distinta a la de los otros tres.

---

## 1. Qué se construyó

- `src/modeling/flat_features.py` — aplana los tensores canónicos de `src/modeling/features.py`
  a una fila fija por vehículo (28 columnas: vehículo(6) ⊕ contexto(10) ⊕ flota rellenada a
  4 camiones(12)). No reimplementa nada del maestro ni de la canonicalización, sólo cambia
  la forma en que se presentan al clasificador.
- `scripts/train_classical.py` — pipeline completo: carga → partición temporal → features
  planas → búsqueda de hiperparámetros con Optuna (tracking anidado en MLflow) → reentrena
  el mejor trial → decodifica con `src/modeling/capacity_decoder.py` y reporta las mismas
  métricas de dominio que usan los demás modelos (`src/modeling/metrics.py`) → artefactos en
  `artifacts/rf/` y `artifacts/logreg/`.

Ambos archivos reutilizan la maquinaria existente de `src/modeling/` (dataset, features,
canonicalización, decodificador, métricas) — no hay una segunda implementación de nada de
eso para estos dos modelos.

## 2. Cómo se obtuvieron las métricas

1. **Dataset**: regenerado desde cero esta semana con `scripts/build_vehicle_features.py`
   (todos los años) + `scripts/build_scenarios.py` (sin límite) — 34.839 episodios,
   idéntico al conteo ya documentado, confirmando que la semilla por episodio reproduce el
   mismo dataset en cualquier máquina.
2. **Partición**: temporal, la misma que usa el MLP (`split_by_time`) — **train 2018-2024
   (29.278 episodios / 444.051 filas), val 2025 (4.030 / 66.399), test 2026 (1.531 /
   24.230)**. `assert_no_episode_leakage()` verificado. 0 episodios descartados por
   no-óptimos.
3. **Evaluación de dominio**: las probabilidades del modelo (`predict_proba`, ya en el
   índice canónico `0..4`) se recortan por episodio a `1+n_trucks` columnas y se pasan por
   `capacity_decoder.decode_episode()`, exactamente como hacen el MLP y las GBTs. La
   política de decodificador (`model` / `count` / `respect_defer`) se elige por validación,
   minimizando la brecha de vehículos cargados — para ambos modelos ganó `count`.

## 3. Búsqueda de hiperparámetros

Optuna (`TPESampler`, semilla fija), 100 intentos por modelo, objetivo = F1 macro de
validación (no accuracy cruda, por el desbalance de clases). Cada intento se loguea como
run anidado de MLflow bajo un run padre que además guarda las métricas de dominio finales
y el modelo (`mlflow.sklearn.log_model`). Tracking en `sqlite:///mlflow.db` en la raíz del
repo (**ver §5.4 sobre por qué esto es un supuesto a resolver, no el mismo store que usan
los otros tres modelos**).

**Espacio de búsqueda:**

| | RandomForest | Regresión logística |
|---|---|---|
| Buscado | `n_estimators` [100,800], `max_depth` [4,30], `min_samples_split` [2,20], `min_samples_leaf` [1,10], `max_features` {sqrt, log2, None} | `solver` {lbfgs, saga}, `C` [1e-4,1e2] log-uniforme, `l1_ratio` [0,1] (sólo si `saga`), `class_weight` {balanced, None} |
| Fijo | `class_weight="balanced"` (desbalance documentado en `05_hallazgos_para_el_equipo.md` §5) | `max_iter=2000` |

**Mejores hiperparámetros encontrados:**

- RF: `n_estimators=350, max_depth=23, min_samples_split=6, min_samples_leaf=4, max_features=None` (F1 macro val = 0.8253)
- LogReg: `solver=lbfgs, C=95.37, class_weight=None` (F1 macro val = 0.8135)

**Tiempo real de búsqueda** (local, 12 hilos, no en Colab — ver §5.7):

- RF: 100 intentos en **12.290 s (~3h 25min)**. Cada intento usa `n_jobs=-1` internamente
  (un solo árbol a la vez satura los 12 hilos), así que la búsqueda de Optuna corrió
  secuencial (`--n-jobs 1`).
- LogReg: 100 intentos en **2.627 s (~44 min)**, con `--n-jobs 8` de Optuna y
  `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1` para evitar que cada fit
  intentara usar todos los núcleos por su cuenta (sobre-suscripción). Medido en un
  experimento de control antes de lanzar la corrida completa: 4 intentos con esta
  configuración tardaron 39.3 s, frente a ~220 s estimados en secuencial (~5.6x). También
  verifiqué que el logging anidado de MLflow no se corrompe entre hilos concurrentes (17/17
  runs correctos en un experimento de control, sin mezcla de parámetros/métricas entre
  trials).

## 4. Métricas obtenidas (partición de prueba, 2026 — nunca vista en entrenamiento)

| Métrica | RandomForest | Regresión logística | Techo teórico (test, cota B)† |
|---|---|---|---|
| Violación de capacidad | **0.0000** | **0.0000** | — |
| Brecha de vehículos cargados (media) | 0.0281 | 0.0281 | — |
| Exactitud cruda (post-decodificación) | 0.8485 | 0.8301 | 0.8659 |
| F1 macro | 0.8112 | 0.7953 | — |
| Concordancia por clase | 0.9155 | 0.8976 | — |
| Episodios idénticos al maestro | 71.00% | 69.69% | — |

† Cota B = "pipeline con decodificador", de `scripts/label_ceiling.py` — la cota superior
exacta de exactitud cruda alcanzable por cualquier modelo con estas entradas, calculada en
forma cerrada sin entrenar nada (dos vehículos de la misma clase en el mismo episodio
tienen features idénticas, así que ningún modelo puede distinguir cuál de ellos concreto
diferir). No depende de la arquitectura del modelo.

Cifras de train y val (mismas columnas) están en `artifacts/{rf,logreg}/training_report.json`.

**Cero violaciones de capacidad en las tres particiones, para ambos modelos** — el
decodificador garantiza factibilidad sin importar qué tan mal calibradas estén las
probabilidades del clasificador de base.

## 5. Supuestos y limitaciones importantes

**5.1 — La comparación con XGBoost/LightGBM/Transformer NO es válida todavía.**
Es la más importante de todas. `docs/index.md` reporta 81.0% (XGBoost), 80.9% (LightGBM) y
82.1% (Transformer) de "per-vehicle acc (decoded)", medidos sobre un
`GroupShuffleSplit(test_size=0.2, random_state=42)` agrupado por episodio — **no** la
partición temporal 2018-24/2025/2026. Esto es exactamente la divergencia que Juan ya
documentó en
[`08_comparabilidad_cinco_modelos.md`](08_comparabilidad_cinco_modelos.md) y que, a la
fecha de este documento, sigue sin resolverse del lado de `fleet_loading`. Mis cifras de
RF/LogReg (84.85% / 83.01%) sí usan la partición temporal honesta, con 2026 completamente
fuera del entrenamiento. **No se puede concluir que RF/LogReg superen a los otros tres
modelos** hasta que las cinco mediciones usen la misma partición — mencioné esto de forma
informal en el chat de esta sesión antes de revisar `08_`; lo corrijo aquí formalmente. La
tabla comparable de la §VII sigue pendiente por las mismas tres razones que Juan ya listó
(partición, métricas, etiqueta), independientemente de lo que yo entregue.

**5.2 — `max_trucks` fijo en 4, sin prueba de extrapolación.**
Consecuencia directa de la decisión de diseño en
[`09_labeler_y_diseno_rf_logreg.md`](09_labeler_y_diseno_rf_logreg.md) §4. A diferencia de
MLP/XGBoost/LightGBM/Transformer (probados con 5-10 camiones en `docs/index.md`), RF y
LogReg no se evaluaron en ese escenario — la formulación multiclase fija no generaliza ahí
por construcción, no fue una omisión.

**5.3 — `class_weight` del mejor LogReg es `None`, no `balanced`, pese al desbalance
documentado (~4.26% diferidos en train).** Se buscó como hiperparámetro (no se fijó) y
`None` ganó por F1 macro de validación. Es contraintuitivo frente a la recomendación
general de `05_hallazgos_para_el_equipo.md` §5 y vale la pena que el equipo lo discuta —
no lo forcé a `balanced` porque el propio Optuna, con datos reales, encontró que no
ayudaba para este modelo en particular.

**5.4 — El tracking de MLflow quedó en un store separado.** Mis corridas están en
`sqlite:///mlflow.db` en la raíz del repo; los otros tres modelos usan
`fleet_loading/mlflow.db`. La consolidación de los cinco modelos en una sola tabla sigue
figurando como "sin dueño" en `05_hallazgos_para_el_equipo.md` §7 — esto lo agrava un poco
más, hay que decidir cómo se reconcilian los dos stores.

**5.5 — Un bug de scikit-learn 1.8+ que encontré y corregí en el camino.** El parámetro
`penalty` de `LogisticRegression` está deprecado desde la versión 1.8 a favor de
`l1_ratio`; en `scikit-learn 1.9` (lo que resuelve nuestro pin `>=1.5,<2`), pasar
`penalty="l1"` con el `l1_ratio` en su valor por defecto (0.0) produce un
`UserWarning: Inconsistent values` y **no aplica L1 de verdad** — lo detecté al correr el
primer smoke test. `scripts/train_classical.py` ya usa `l1_ratio` directamente, verificado
sin warnings y con la rama L1/elastic-net funcionando (varía de verdad entre intentos).
Si algún otro modelo del grupo usa `LogisticRegression` en algún punto, vale la pena
revisar si tiene el mismo problema.

**5.6 — Optuna no es reanudable entre sesiones.** El `study` vive en memoria, no en disco
(`optuna.create_study()` sin `storage=`). Si se corta a mitad de una búsqueda larga, se
pierde el progreso del estudio (los trials ya completados sí quedan logueados en MLflow,
pero no se puede retomar el `study` desde ahí sin volver a correr los mismos trials). No
fue un problema esta vez porque corrió local sin interrupciones, pero si el equipo corre
búsquedas más largas conviene agregar `storage="sqlite:///optuna_studies.db"` antes de
lanzar.

**5.7 — Se evaluó Google Colab y se descartó para esta corrida.** La comparación de
hardware (12 hilos / 15 GB local vs. 2 vCPUs / ~12.7 GB del free tier de Colab) mostró que
la máquina local es más rápida para este workload — CPU puro, sin beneficio de GPU. La
búsqueda completa (100+100 intentos) corrió local por esa razón, no porque Colab no
funcionara.

## 6. Reproducir

```bash
uv sync   # o: pip install scikit-learn optuna mlflow pyarrow pandas pyyaml
uv run python scripts/build_vehicle_features.py
uv run python scripts/build_scenarios.py
uv run python scripts/train_classical.py --model rf --n-trials 100
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run python scripts/train_classical.py --model logreg --n-trials 100 --n-jobs 8
MLFLOW_TRACKING_URI=sqlite:///mlflow.db mlflow ui
```
