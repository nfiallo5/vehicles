# El labeler: comportamiento y por qué determina el diseño de RF y regresión logística multinomial

> Autor: Nicolás Fiallo · 13 de agosto de 2026
> Para: el equipo (Juan Francisco Fernández Ramos, Víctor Borbor)
> **No modifica `src/loading/labeler.py` ni `src/loading/scenarios.py`.** Este documento
> explica el comportamiento ya existente del maestro (incluida la corrección de orden de
> flota que el equipo acordó el 6 de agosto, ver
> [`06_canonicalizacion_y_etiquetado.md`](06_canonicalizacion_y_etiquetado.md)) y cómo
> ese comportamiento obligó a una decisión de diseño distinta para mis dos modelos
> (VI-B Regresión logística multinomial, VI-C Random Forest) frente a los otros tres.

---

## 1. Qué hace el labeler

`src/loading/labeler.py` es un **maestro exacto** (no una heurística) para el problema de
carga: dado un manifiesto de vehículos y una flota de camiones, resuelve por programación
dinámica exhaustiva la asignación óptima, en orden de prioridad estricto:

1. maximizar el número de vehículos cargados,
2. como desempate, maximizar la CU (capacidad de unidad) aprovechada.

Puntos de su comportamiento que importan para lo que sigue:

- **Exactitud numérica real.** Usa `fractions.Fraction` y escala a enteros por el LCM de
  los denominadores presentes, en vez de redondear a decimales fijos — evita errores
  silenciosos de capacidad (`labeler.py:26-34`).
- **Reduce el espacio de búsqueda sin perder optimalidad.** Agrupa vehículos por `clase`
  (misma CU ⇒ intercambiables para el óptimo) y resuelve una DP sobre tuplas de conteos
  por clase, no sobre permutaciones de vehículos individuales (`labeler.py:36-49`).
- **Presupuesto de tiempo con bandera `optimal`.** Si se agota el tiempo, devuelve la mejor
  solución encontrada pero la marca `optimal=False`, para que se pueda descartar
  (`src/modeling/dataset.py::drop_non_optimal`). Sobre el dataset completo regenerado esta
  semana, **0 de 34.839 episodios** salieron no-óptimos — todas las etiquetas usadas para
  entrenar son verdad exacta, no aproximaciones.
- **Arbitrariedad controlada, no ausente.** Dentro de una clase, qué vehículo concreto
  queda cargado es intercambiable para el óptimo — se resuelve con un `random.shuffle`
  sembrado por episodio (`labeler.py:107-115`, `224-229`). Es reproducible, no ruido real
  del proceso de negocio.
- **Reproducibilidad total.** `src/loading/scenarios.py::episode_seed` deriva la semilla
  de cada episodio de un hash MD5 estable de `(iso_year, iso_week, canton)` — nunca
  `hash()` de Python, que se aleatoriza por proceso. Mismo episodio ⇒ mismo dataset
  siempre, en cualquier máquina. Lo verifiqué regenerando el dataset completo desde cero:
  salieron exactamente los mismos 34.839 episodios / 55.076 grupos / 20.237 bajo el piso
  que ya estaban documentados.

---

## 2. Por qué ese comportamiento es bueno para entrenar (en general)

- **Es un maestro de calidad garantizada**, no una heurística aproximada: el aprendizaje
  por imitación hereda esa garantía siempre que el episodio se resolvió antes del límite
  de tiempo (y aquí siempre se resolvió).
- **El objetivo jerárquico del maestro coincide con el objetivo real del negocio** (Sec. I
  del proyecto): el modelo aprende a imitar una política que ya optimiza lo que le importa
  al operador, no un proxy.
- **La reproducibilidad por semilla permite particiones estables y depuración.** Cualquiera
  del equipo puede regenerar el mismo dataset byte a byte, lo cual verifiqué de forma
  independiente esta semana.
- **El filtrado de no-óptimos evita entrenar contra ruido de aproximación** — irrelevante en
  la práctica aquí (0 episodios), pero el mecanismo existe y está integrado en
  `src/modeling/dataset.py`.

---

## 3. El hallazgo del equipo sobre el orden de la flota (contexto, no crédito mío)

Documentado en detalle por Juan en
[`06_canonicalizacion_y_etiquetado.md`](06_canonicalizacion_y_etiquetado.md) y resumido en
[`05_hallazgos_para_el_equipo.md`](05_hallazgos_para_el_equipo.md) §2: `generate_fleet()`
producía las capacidades en orden aleatorio, y como la DP del maestro llena los camiones
por índice, `CAMION_1` no significaba "el camión grande" sino "el que salió primero del
generador aleatorio" — una etiqueta que ningún modelo podía aprender porque esa
información no está en sus entradas. El equipo acordó el 6 de agosto ordenar la flota por
capacidad antes de etiquetar (una línea en `scenarios.py`) y canonicalizar la etiqueta en
consecuencia (`src/modeling/canonicalization.py`). Yo no toqué ese código: lo doy por
aplicado y trabajo sobre el dataset ya regenerado con el orden corregido.

---

## 4. La consecuencia para mis dos modelos

Los otros tres modelos del grupo (MLP, XGBoost, LightGBM — más el modelo de atención) usan
una representación **pairwise**: una fila por `(vehículo, camión)`, con el eje de camiones
dejado dinámico (`None`), de forma que el mismo modelo acepta cualquier número de camiones
en inferencia. Esa es la solución al requisito del profesor de que ningún modelo tenga un
slot `CAMION_4` fijo (`fleet_loading/.../pairwise.py:1-9`).

**RandomForest y regresión logística multinomial no aceptan eso.** Son clasificadores de
`K` clases fijas por diseño de scikit-learn: reciben `X` de ancho constante y predicen un
único índice entre `0..K-1`. No hay forma de darles un eje de camiones dinámico sin dejar
de ser, en sentido estricto, "regresión logística multinomial" — que por definición es un
softmax sobre un conjunto fijo de clases.

Con el equipo decidimos (ver hilo de esta semana) usar la formulación **multiclase fija**:
una fila por vehículo, la flota rellenada a `max_trucks=4` (el tope real del dataset,
`N_TRUCKS_RANGE=(1,4)` en `scenarios.py`), target = índice canónico
`0..4` (`0=SIN_CAMION`, `1..4` el camión por capacidad descendente). Implementado en
`src/modeling/flat_features.py`, documentado ahí mismo con el razonamiento completo.

**Consecuencia aceptada, no un descuido:** a diferencia de los otros tres modelos, RF y
LogReg **no generalizan a flotas de más de 4 camiones** — el código lanza `ValueError` en
vez de fallar en silencio si se les pide. No es un problema en este dataset (ningún
episodio de entrenamiento, validación o prueba excede 4 camiones), pero si el equipo
decide correr el mismo escenario de extrapolación (5-10 camiones) que se usó para los
otros modelos (`docs/index.md`, sección "Extrapolation results"), estos dos modelos
quedarían fuera de esa comparación por diseño, no por un bug.
