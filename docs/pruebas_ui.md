# Pruebas de la interfaz web

Guion para probar a mano la interfaz de `web/`: qué levantar, en qué orden, qué
hacer y —lo que hace útil a una guía de pruebas— **qué debe verse exactamente**
en cada paso.

Se prueba a mano porque hoy no hay pruebas de extremo a extremo. Lo automatizado
cubre las dos mitades por separado: `just web-check` compila la interfaz
(oxlint + `tsc -b` + build de Vite), y `tests/api/test_examples.py` verifica el
viaje de ida y vuelta de los manifiestos de ejemplo contra el API. Nadie
comprueba automáticamente que un clic en «Obtener Distribución» acabe pintando
una tabla; eso es lo que cubre este documento.

La interfaz **no funciona sola**: es un cliente del servicio de distribución
([API](api.md)). El dev server de Vite proxya `/api` a `http://127.0.0.1:8000`,
así que toda prueba empieza levantando las dos piezas.

## 1. Antes de empezar

| Requisito | Para qué | Cómo comprobarlo |
|---|---|---|
| `uv` y Python 3.12 | El API | `uv --version` |
| Node.js 22+ | El dev server de Vite | `node -v` |
| Dependencias de `web/` | La interfaz | `ls web/node_modules` (si falta: `just setup` o `cd web && npm install`) |
| `data/features/vehicles_in_scope.parquet` | Los **casos de ejemplo**: se construyen con vehículos reales del SRI | `ls -la data/features/vehicles_in_scope.parquet` (si falta: `just features`, que necesita `git lfs pull`) |
| Artefacto del modelo a servir | `POST /api/distribute` | ver la tabla siguiente |

Qué artefacto hace falta según el modelo que se quiera probar:

| `FLEET_LOADING_MODEL` | Artefacto | ¿Viene en el clon? |
|---|---|---|
| `xgboost` (por defecto), `lightgbm`, `attention` | `artifacts/fleet_loading/<modelo>/` | Sí |
| `mlp` | `artifacts/mlp/` | Sí |
| `logreg` | `artifacts/logreg/model.joblib` | Sí |
| `rf` | `artifacts/rf/model.joblib` | **No** (está en `.gitignore` por tamaño). Genéralo con `just refit-rf` antes de probarlo, o el API responderá `503` |

## 2. Arranque: dos terminales

```bash
just api      # terminal 1: el servicio en http://127.0.0.1:8000
just web-dev  # terminal 2: la interfaz en http://127.0.0.1:5173
```

Sin `just` instalado, es exactamente lo mismo:

```bash
uv run --extra gbt --extra attention -m uvicorn src.api.main:app --port 8000
cd web && npm run dev
```

El primer arranque del API sincroniza los extras (`gbt`, `attention`) y puede
tardar unos minutos; los siguientes son inmediatos. Para probar otro modelo se
reinicia el API con la variable puesta —se lee **sólo al arrancar**—:

```bash
FLEET_LOADING_MODEL=mlp just api
```

Antes de tocar la interfaz, confirma que las dos piezas se ven entre sí. Esta
petición atraviesa el proxy de Vite, así que responde únicamente si **ambas**
están arriba:

```bash
curl http://127.0.0.1:5173/api/health
# {"status":"ok","model":"xgboost"}
```

Abre <http://127.0.0.1:5173> en el navegador. La interfaz tiene dos rutas: `/`
(manifiesto) y `/distribution` (plan).

## 3. Recorrido de humo (dos minutos)

Si sólo hay tiempo para una prueba, es esta:

1. En `/`, la insignia bajo el título dice **Modelo: XGBoost** (o el que hayas
   fijado), no «Servidor no disponible».
2. Pulsa **Profesor (18 vehículos)** en «Casos de ejemplo». La flota pasa a
   2 camiones de 6.0 y la tabla se llena con 18 vehículos, todos **Aceptado**.
3. Pulsa **Obtener Distribución**. La app navega a `/distribution`.
4. Se ven las cuatro tarjetas del resumen, dos secciones `camion-1` y
   `camion-2` con 6 vehículos cada una, y una sección **Sin Camión** con 6.
5. **Descargar CSV** guarda `distribucion.csv` con 18 filas más la cabecera.

Si esos cinco pasos pasan, el circuito completo —validación, inferencia,
decodificación, render y exportación— está sano.

## 4. Casos de prueba

Los identificadores (`UI-01`…) son para poder referenciar un fallo sin
describirlo entero. La casilla de cada uno está en el
[checklist final](#8-checklist-de-entrega).

### A. Estado del servicio

#### UI-01 · Insignia del modelo activo

**Pasos.** Abre `/` con el API arriba.
**Esperado.** Bajo el subtítulo aparece «Consultando modelo…» un instante y
luego `Modelo: <nombre>`, con el nombre presentable (XGBoost, LightGBM,
Transformer, MLP (Keras), Random Forest, Regresión logística). Debe coincidir
con lo que devuelve `curl http://127.0.0.1:8000/api/health`.

#### UI-02 · API caído

**Pasos.** Detén el API (Ctrl-C en la terminal 1) y recarga `/`.
**Esperado.** La insignia dice **Servidor no disponible** con un punto rojo. Al
pulsar **Obtener Distribución** (o al subir un manifiesto) aparece el mensaje
«No se pudo conectar con el servidor. Verifica que esté en ejecución.» en rojo,
y la app **no** se rompe ni se queda colgada en «Distribuyendo…». Vuelve a
levantar el API antes de continuar.

### B. Casos de ejemplo

Los tres botones de «Casos de ejemplo» cargan un caso **completo** del API: los
vehículos reales del SRI y la flota que va con ellos, juntos. Es la vía rápida
para probar sin fabricar CSV.

#### UI-03 · Caso del profesor (18 vehículos)

**Pasos.** Pulsa **Profesor (18 vehículos)**.
**Esperado.** El botón muestra «Cargando…» mientras trabaja. Al terminar: la
flota es `Camión 1 / Camión 2`, capacidad 6.0 cada uno, resumen «2 camiones ·
capacidad total 12.0»; la tabla trae 18 filas (12 `AUTOMOVIL` de 1.0 CU y 6
`JEEP` de 1.1), todas **Aceptado**. Al distribuir: 12 vehículos cargados
(6 + 6) y **6 sin camión** — la flota no da para más, y eso es el resultado
correcto, no un fallo.

#### UI-04 · Caso escalado (25 vehículos)

**Pasos.** Pulsa **Profesor-escalado (25)**.
**Esperado.** Flota de 3 camiones (6.0, 7.0, 7.0), 25 vehículos aceptados. El
plan reparte sin exceder ninguna capacidad: la suma de CU de cada sección es
menor o igual a la capacidad que declara su encabezado.

#### UI-05 · Caso real del SRI (caso de estrés)

**Pasos.** Pulsa **Caso real (episodio SRI)** y espera. Luego distribuye.
**Esperado.** Se cargan **2.734 vehículos** (todos los matriculados en el
cantón 21701 durante la semana 9 de 2026) y una flota de **407 camiones**. La
lista de camiones se pliega a un resumen con el enlace «Ver lista completa»,
porque por encima de 10 camiones taparía la tabla. La distribución tarda unos
segundos y devuelve del orden de 2.500 vehículos cargados y ~230 sin camión.

Referencia medida el 2026-08-17 con XGBoost, en una máquina y una corrida —
sirve para el orden de magnitud, no como umbral de aceptación:

| Paso | Tiempo |
|---|---|
| Descarga del CSV del caso | ~0,9 s |
| Validación del manifiesto (`POST /api/manifest`) | ~8 ms |
| Distribución (`POST /api/distribute`) | ~4,7 s |

La tabla de vehículos no pagina ni virtualiza: 2.734 filas hacen una página muy
larga y el navegador tarda en pintarla. Es el comportamiento actual, no un
fallo.

### C. Manifiesto propio y validación

#### UI-06 · Subir un CSV

**Pasos.** **Subir Manifiesto** → arrastra un `.csv` a la zona punteada (o
**Busca en archivos**) → **Continuar**.
**Esperado.** El borde de la zona se resalta al arrastrar; el archivo elegido
aparece con su nombre y una `X` para quitarlo; el botón dice «Validando…»
mientras trabaja y el diálogo se cierra solo al terminar. La tabla se llena con
el estado por vehículo.

Detalle importante: el manifiesto se valida contra **la flota que hay en ese
momento** en el editor. Si cambias la flota después, los estados de la tabla no
se recalculan; vuelve a subir el archivo para revalidar.

#### UI-07 · Sólo se aceptan `.csv`

**Pasos.** Arrastra un `.txt` o un `.png` a la zona de carga.
**Esperado.** El archivo se ignora en silencio: no aparece la tarjeta con su
nombre y tamaño, y **Continuar** sigue deshabilitado. El aviso «Sólo soporta
archivos .csv» está bajo la zona de carga.

#### UI-08 · CSV ilegible o vacío

**Pasos.** Sube `laboratorio/sin_columnas.csv` y luego `laboratorio/vacio.csv`
(§5).
**Esperado.** El diálogo **no** se cierra y muestra en rojo el mensaje del API:
«El CSV no tiene las columnas requeridas: …» y «El manifiesto está vacío»,
respectivamente.

#### UI-09 · Los cinco motivos de rechazo

**Pasos.** Sube `laboratorio/rechazos.csv` (§5) con la flota `6,6`.
**Esperado.** La columna **Estado** muestra una insignia gris por fila con el
motivo entre paréntesis:

| Fila | Estado esperado |
|---|---|
| `V1` (primera aparición) | Aceptado |
| `V1` (repetida) | Rechazado (Identificador duplicado) |
| identificador `-` | Rechazado (Sin Datos) |
| clase `-` | Rechazado (Sin Datos) |
| `cu` `-` o `0` | Rechazado (Sin Almacenamiento) |
| cantón `-` | Rechazado (Sin Cantón) |
| `cu` mayor que el camión más grande | Rechazado (Supera la capacidad máxima) |

El guion `-` es el que dispara «Sin Datos» y «Sin Cantón». Una celda **vacía**
no sirve para reproducir esos dos casos: el lector de CSV la convierte en el
texto `nan` y la fila se acepta. Es una limitación conocida del parser
(`src/api/validation.py`), y por eso los CSV de laboratorio usan `-`.

#### UI-10 · Separador coma

**Pasos.** Sube `laboratorio/coma.csv` (§5), con cabeceras separadas por comas.
**Esperado.** Se acepta igual que el punto y coma: dos vehículos, ambos
**Aceptado**. El API detecta el separador.

#### UI-11 · Limpiar y botón deshabilitado

**Pasos.** Con la tabla llena, pulsa **Limpiar**. Después pon la flota en `0.5`
y sube `laboratorio/coma.csv`: ningún vehículo cabe, así que ninguno se acepta.
**Esperado.** «Limpiar» vacía la tabla (aparece «No hay vehículos cargados…») y
**deja la flota como estaba**. Con cero aceptados, **Obtener Distribución**
está deshabilitado: la app no envía peticiones vacías al API.

### D. Editor de flota

#### UI-12 · Presets y edición por texto

**Pasos.** Pulsa la insignia `Profesor (6,6)` y luego `Profesor-escalado
(6,7,7)`. Después escribe `4, 5.5, 9` en el campo de capacidades y pulsa
**Aplicar flota** (o Enter).
**Esperado.** La lista de camiones y el resumen «N camiones · capacidad total
X» se actualizan en cada caso. Las capacidades admiten decimales.

#### UI-13 · Flota inválida

**Pasos.** Escribe `abc` (o `6, -2`, o deja el campo vacío) y pulsa **Aplicar
flota**.
**Esperado.** Mensaje en rojo: «Escribe capacidades separadas por coma, todas
mayores a 0 (p. ej. 6,6).» La flota anterior **no** se pierde. El mensaje
desaparece al volver a escribir.

#### UI-14 · Agregar y eliminar camiones

**Pasos.** Escribe `8` en «Capacidad del nuevo camión» y pulsa **Agregar
camión** (o Enter). Luego elimina un camión con su `X`.
**Esperado.** El camión se añade al final y el total sube; al eliminar, la
numeración se recompone (`Camión 1..N`) y el total baja. Con la caja vacía, el
botón está deshabilitado.

Nota: el campo de texto de capacidades **no** se reescribe al cargar un caso de
ejemplo ni al agregar o eliminar camiones — puede quedar mostrando la flota
anterior mientras la lista y el total ya son los nuevos. La flota real es la de
la lista; el campo es sólo una entrada. Es cosmético y conocido.

### E. Plan de distribución

#### UI-15 · Resumen del plan

**Pasos.** Distribuye cualquier caso y mira las cuatro tarjetas superiores.
**Esperado.**

| Tarjeta | Qué debe decir |
|---|---|
| **Modelo** | El mismo nombre que la insignia de `/` |
| **Tiempo del modelo** | Milisegundos del servidor, con el tiempo por vehículo debajo |
| **Ida y vuelta** | Igual o mayor que el anterior (incluye red y serialización) |
| **Vehículos asignados** | `cargados de enviados`, y «En N camiones» |

Debajo aparece el aviso de que la **primera** distribución tras arrancar el
servidor incluye el calentamiento del modelo. Compruébalo: repite la misma
distribución y el «Tiempo del modelo» de la segunda debe bajar. Para comparar
modelos entre sí, usa siempre una repetición posterior.

#### UI-16 · Secciones por camión y diferidos

**Pasos.** Revisa las secciones del plan.
**Esperado.** Una sección por camión, titulada con el identificador del API
(`camion-1`, `camion-2`, …) y «(Capacidad Máxima: X Unidades de
Almacenamiento)». Los vehículos que no cupieron van al final, bajo **Sin
Camión**, con el recuento entre paréntesis; si todos caben, esa sección no
aparece. **Ninguna sección puede sumar más CU que su capacidad**: es la
propiedad que el decodificador garantiza y la que hay que mirar primero si algo
huele raro.

#### UI-17 · Eliminar un camión de la vista

**Pasos.** Pulsa la `X` de un camión del plan.
**Esperado.** La sección desaparece y la tarjeta «Vehículos asignados» baja. El
plan **no** se recalcula: los vehículos de ese camión no pasan a «Sin Camión»,
simplemente dejan de mostrarse (y de exportarse). Es una edición de la vista,
para descartar un camión no disponible; para replanificar, vuelve al manifiesto.

#### UI-18 · Descargar el CSV del plan

**Pasos.** Pulsa **Descargar CSV**.
**Esperado.** Se descarga `distribucion.csv`, punto y coma, con cabecera
`identificador;clase;cu;canton;camion`. La columna `camion` trae `camion-N` o
`SIN CAMION`. Es el mismo formato del input más una columna, así que el archivo
se puede volver a subir a la app (la columna extra se ignora).

#### UI-19 · Entrar a `/distribution` sin plan

**Pasos.** Navega directo a <http://127.0.0.1:5173/distribution>, o recarga la
página del plan con F5.
**Esperado.** Estado vacío: «Aún no hay un plan. Obtén la distribución desde el
manifiesto» y un botón que vuelve a `/`. El plan viaja en el estado de
navegación, no en el servidor, así que recargar lo pierde: es lo esperado.

#### UI-20 · Volver al manifiesto

**Pasos.** Pulsa **Volver al manifiesto**.
**Esperado.** Vuelve a `/` con la tabla vacía y la flota otra vez en la de por
defecto (`6, 6`): la página se remonta y pierde su estado. Hay que volver a
cargar el caso para distribuir de nuevo.

### F. Límites del modelo

#### UI-21 · Modelo de ancho fijo con flota grande

**Pasos.** Reinicia el API con `FLEET_LOADING_MODEL=logreg just api` (o `rf`, si
generaste su artefacto). Carga el caso del profesor, añade camiones hasta tener
**más de 4** y distribuye.
**Esperado.** Con 4 camiones o menos, el plan sale normal. Con 5 o más, la
franja roja del manifiesto muestra el mensaje del API: «El modelo 'logreg' es de
ancho fijo: soporta hasta 4 camiones y la flota tiene 6. Usa un modelo pairwise
(xgboost, lightgbm, attention o mlp) para esta flota.» La app se queda en `/`,
sin navegar a un plan inválido.

#### UI-22 · Los seis modelos responden

**Pasos.** Repite el recorrido de humo (§3) reiniciando el API con cada valor de
`FLEET_LOADING_MODEL`: `xgboost`, `lightgbm`, `attention`, `mlp`, `logreg` y
—si generaste el artefacto— `rf`.
**Esperado.** En los seis, la insignia refleja el modelo y el plan respeta las
capacidades. Los tiempos difieren (y el transformer arranca lento en la primera
petición); las asignaciones pueden diferir entre modelos: son modelos distintos,
no una regresión.

## 5. CSV de laboratorio

Los archivos que piden UI-08, UI-09 y UI-10. Créalos de una vez:

```bash
mkdir -p laboratorio

cat > laboratorio/rechazos.csv <<'CSV'
identificador;clase;cu;canton
V1;AUTOMOVIL;1.0;21701
V1;JEEP;1.1;21701
-;AUTOMOVIL;1.0;21701
V2;-;1.0;21701
V3;AUTOMOVIL;-;21701
V4;AUTOMOVIL;1.0;-
V5;CAMION;9.9;21701
CSV

cat > laboratorio/coma.csv <<'CSV'
identificador,clase,cu,canton
A1,AUTOMOVIL,1.0,21701
A2,JEEP,1.1,21701
CSV

cat > laboratorio/sin_columnas.csv <<'CSV'
placa;color
ABC-123;rojo
CSV

: > laboratorio/vacio.csv
```

Para un manifiesto propio más grande, el API sirve los reales:

```bash
curl -s http://127.0.0.1:8000/api/manifests/profesor.csv > laboratorio/profesor.csv
curl -s "http://127.0.0.1:8000/api/manifests/real-episode.csv?iso_year=2026&iso_week=9&canton=21701" \
    > laboratorio/real.csv
```

`laboratorio/` **no** está en `.gitignore`: créalo fuera del repositorio (o
bórralo al terminar) para no acabar commiteando manifiestos de prueba.

## 6. Diagnóstico de fallos frecuentes

| Síntoma | Causa probable | Arreglo |
|---|---|---|
| Insignia «Servidor no disponible» | El API no está arriba, o está en otro puerto | `just api`; el proxy de Vite apunta fijo a `localhost:8000` (`web/vite.config.ts`) |
| `503` al distribuir | El artefacto del modelo no existe (típico con `rf`) | `just refit-rf`, o sirve otro modelo |
| `422` «es de ancho fijo…» | `rf`/`logreg` con más de 4 camiones | Usa un modelo pairwise (ver UI-21) |
| Los botones de «Casos de ejemplo» fallan | Falta `data/features/vehicles_in_scope.parquet` | `git lfs pull && just features` |
| La primera distribución tarda muchísimo | Calentamiento del modelo (hasta ~0,8 s en el transformer) | Repite la petición; usa la segunda para medir |
| `EADDRINUSE` al arrancar | El 8000 o el 5173 ya están ocupados | Cierra el proceso anterior (`lsof -i :8000`) |
| La interfaz no compila / faltan módulos | `web/node_modules` sin instalar | `cd web && npm install` (o `just setup`) |

## 7. Qué cubre lo automatizado

Antes de dar por buena una sesión de pruebas manuales, pasa las puertas que sí
están automatizadas:

```bash
just web-check   # oxlint + tsc -b + build de producción de la interfaz
just test        # las pruebas de Python, incluidas las del API
just check       # todo lo que verifica CI
```

`just web-check` prueba que la interfaz **compila**, no que funcione: no hay
pruebas de componentes ni de extremo a extremo. `tests/api/test_examples.py`
cubre el viaje de ida y vuelta de los manifiestos de ejemplo (CSV →
`parse_csv` → `POST /api/distribute`) con el `TestClient` de FastAPI, que es la
mitad de servidor del recorrido de humo. La mitad de navegador —render, estado,
navegación, descarga— es la que cubre este documento a mano.

## 8. Checklist de entrega

- [ ] UI-01 Insignia del modelo activo
- [ ] UI-02 API caído: aviso y mensajes de error
- [ ] UI-03 Caso del profesor (18 vehículos, 12 cargados, 6 sin camión)
- [ ] UI-04 Caso escalado (25 vehículos, flota 6/7/7)
- [ ] UI-05 Caso real del SRI (2.734 vehículos, 407 camiones)
- [ ] UI-06 Subida de un CSV propio
- [ ] UI-07 Sólo `.csv`
- [ ] UI-08 CSV ilegible y CSV vacío
- [ ] UI-09 Los cinco motivos de rechazo
- [ ] UI-10 Separador coma
- [ ] UI-11 Limpiar y botón deshabilitado sin aceptados
- [ ] UI-12 Presets y edición de la flota
- [ ] UI-13 Flota inválida
- [ ] UI-14 Agregar y eliminar camiones
- [ ] UI-15 Resumen del plan (modelo, tiempos, recuento)
- [ ] UI-16 Secciones por camión y «Sin Camión», sin exceder capacidad
- [ ] UI-17 Eliminar un camión de la vista
- [ ] UI-18 Descarga del CSV del plan
- [ ] UI-19 `/distribution` sin plan
- [ ] UI-20 Volver al manifiesto
- [ ] UI-21 Ancho fijo con flota grande (`logreg`/`rf`)
- [ ] UI-22 Los seis modelos responden
