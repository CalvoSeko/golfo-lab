# Buscar mecanismos de copia sin volver a entrenar

La [búsqueda](search.py) combina dos predictores que comparten el mismo Transformer congelado. Lean selecciona tasas de cambio que limitan la pérdida adicional. Una comparación emparejada decide si conviene repetir el experimento en otro checkpoint.

En la primera ejecución, el BPB ponderado pasó de 1,66922 a 1,66004 en 1.024 documentos de validación. La mezcla sin cambios llegó a 1,66157. El resultado corresponde a la semilla 202, paso 256 y 32.768.000 tokens de entrenamiento. El examen oficial sigue reservado.

## Qué se reutiliza

Antes de añadir una familia, revisa los artículos, las implementaciones y las pruebas disponibles. Documenta qué se puede reutilizar, qué falta por demostrar y qué control separa el efecto del mecanismo del de sus parámetros.

- La [caché neuronal de Grave et al.](https://arxiv.org/abs/1612.04426) relaciona el contexto anterior con la distribución del siguiente token. Aquí se reutilizan el puntero causal, la puerta y la reserva de [CopiaLM](modeling_copia.py).
- El [algoritmo Fixed Share](https://arxiv.org/pdf/0802.2015#page=25) reparte la probabilidad entre expertos a lo largo del texto. La [cota por intervalo de Adamskiy et al., teorema 4](https://jmlr.org/papers/volume17/13-533/13-533.pdf#page=9) motiva la garantía para ventanas solapadas.
- [Dynamax](https://github.com/probml/dynamax/blob/main/dynamax/hidden_markov_model/inference.py#L103-L144) distingue los pesos antes y después de observar cada token. Para dos estados basta una recurrencia escalar en NumPy. [UAI-Lean](https://github.com/Izzy-Elizzy/uai-lean/blob/main/UAI/UniversalPrior/Mixtures.lean#L96-L112) acota una predicción. [Mezcla.lean](Mezcla.lean) ya relaciona la evidencia acumulada con el producto de probabilidades.
- Se reutilizan las [ventanas de lm-eval, el muestreo y el BPB](panel.py) y el [bootstrap emparejado](study_report.py) del estudio de copia.

## Qué se demuestra

P es copy64. Q modifica los pesos de copia antes de normalizar. Si el prefijo termina en «A B» y antes apareció «A B C», la regla elegida multiplica por 16 el peso de esa posición de «C». Si solo coincide «B», lo multiplica por 4. La máscara causal sigue vigente. La reserva participa en la normalización.

Cada ventana empieza con pesos iguales. Sean p y q las probabilidades del token observado, w el peso de P antes de verlo y h la probabilidad de pasar al otro experto. Primero se puntúa el token. Después se actualiza el peso para la predicción siguiente.

~~~text
predicción = w p + (1 − w) q
posterior  = w p / predicción
nuevo w    = h + (1 − 2h) posterior
~~~

El contexto solapado actualiza los pesos. Solo los objetivos nuevos suman pérdida. Cada ventana vuelve a empezar sin estado heredado. El control estático usa h = 0 y también actualiza el posterior. Su garantía de un bit desde un inicio equiprobable puede perderse al puntuar solo el sufijo.

[Buscar.rollingBound](Buscar.lean) cubre cualquier prefijo observado y un sufijo de hasta 1.000 predicciones. La probabilidad de la mezcla en ese sufijo es al menos la de cada experto fijo multiplicada por h(1−h)ⁿ. Para h = 1/d, Lean comprueba la condición suficiente 4096(d−1)¹⁰⁰⁰ ≥ d¹⁰⁰¹. Pasan los denominadores 512, 1024 y 2048 de los ocho propuestos.

El factor 4096 equivale a **12 bits adicionales como máximo por sufijo** frente al mejor de sus dos expertos fijos. Es una garantía en racionales positivos. La conversión a bits usa log₂(4096) = 12. La prueba no verifica el redondeo de PyTorch, la normalización del modelo ni una mejora de BPB. Los [tests del filtro](../../tests/test_adaptive.py) y los [tests de reproducción](../../tests/test_search.py) comprueban por separado la implementación numérica.

## Repetir la búsqueda

Desde la raíz, usa Python 3.12 con el [entorno del proyecto](../../README.md#setup), una GPU NVIDIA con BF16 y Lean 4.37.1 disponible como ejecutable lean. Basta la biblioteca estándar de Lean. El checkpoint del [estudio](estudio.md) debe incluir pesos, tokenizador, configuración, métricas y resultados de desarrollo. Si falta el panel de confirmación, el buscador reconstruye sus identificadores para excluir solapamientos. Solo se admite copy64 sin bonificación previa y entrenado en un prefijo anterior a desarrollo.

~~~bash
python -m experimentos.copia.study run --stage checkpoint --steps 256 --seeds 202 --salida resultados/copia/base
ck=resultados/copia/base/copy64-s202/step-0256
out=resultados/copia/proof-search-01
python -m experimentos.copia.search --checkpoint "$ck" --out "$out" --micro 2
python -m experimentos.copia.check_search --checkpoint "$ck" --out "$out"
python -m experimentos.copia.search_report "$out"
python -m unittest discover -s tests -v
~~~

Para reproducir el protocolo en otro entorno, elige una carpeta nueva. El buscador compila las pruebas, comprueba los axiomas e identifica los ficheros por SHA-256. Guarda una pasada del modelo por lote como ocho escalares por posición, sin texto ni identificadores de tokens. Al repetir el comando comprueba el protocolo y las cachés. La verificación independiente vuelve a ejecutar algunos lotes de desarrollo con el vocabulario completo.

| Fase | Filas del primer Parquet, fin excluido | Decisión |
|---|---|---|
| Desarrollo | 100.000–120.000 | Elegir el menor BPB ponderado de 27 mezclas y el mejor control sencillo entre 18 alternativas. Desempatar por nombre. |
| Validación | 400.000–440.000 | Puntuar la mezcla fijada y los controles. Remuestrear 10.000 veces los mismos documentos por lengua y fuente. |

El plan se guarda antes de extraer las probabilidades. La selección queda fijada antes de evaluar la validación. Para avanzar, el extremo superior del intervalo del 95 % de la diferencia de BPB debe quedar bajo cero frente a copy64 y frente al mejor control sencillo. Para atribuir una mejora al cambio de experto, contrasta también con la mezcla estática de la misma regla. Los intervalos miden variación entre documentos en un checkpoint.

Consulta el informe en report.md y los registros en proof.json, plan.json, selection.json y result.json dentro de la carpeta de salida. El redondeo y la forma de los lotes pueden producir pequeñas diferencias frente al estudio anterior.

## Usar el filtro o ampliar la búsqueda

[adaptive_log_probs](adaptive.py) produce log-probabilidades para todo el vocabulario a partir del prefijo visible. Admite ventanas independientes y relleno EOS a la derecha. Solo el filtro se reinicia en EOS dentro de una fila. El Transformer conserva su atención original.

~~~python
import json
from pathlib import Path
from experimentos.copia.adaptive import adaptive_log_probs

choice = json.loads(Path("resultados/copia/proof-search-01/selection.json").read_text())
log_probs = adaptive_log_probs(model.eval(), input_ids, **choice["params"])
~~~

Para añadir reglas compatibles con los ocho escalares, amplía RULES en [mechanisms.py](mechanisms.py) y contrasta sus probabilidades con la salida completa. Un nuevo filtro requiere su propia prueba, el correspondiente criterio de admisión y una prueba de causalidad. Si una nueva decisión usa los resultados de esta validación, reserva otro tramo para confirmarla. Mantén intactos los datos y el orden del entrenamiento oficial.
