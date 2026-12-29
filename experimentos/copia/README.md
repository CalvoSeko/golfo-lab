# Copia causal en Minigolfo

Este piloto añade a GPT-NeoX una cabeza de copia de 64 dimensiones. Mide cuánto cambia la pérdida al cerrar la puerta de copia con los mismos pesos y el mismo prefijo. La comparación con un modelo entrenado sin copia requiere otra ejecución independiente.

Para ensayar reglas de copia y mezclas causales en un checkpoint congelado, consulta la [búsqueda con Lean](busqueda.md). El buscador comprueba una cota de pérdida antes de comparar las reglas en documentos de entrenamiento reservados.

Para entrenar los controles sin cabeza de copia, conservar el calendario completo y comparar semillas, usa el [estudio emparejado](estudio.md). Las órdenes de esta página reproducen los pilotos históricos con calendario corto. La [revisión de herramientas](reutilizacion.md) explica qué se reutiliza.

## Repetir la prueba

Desde la raíz, con el [entorno del proyecto](../../README.md#setup) y una GPU NVIDIA con BF16, elige una carpeta nueva.

```bash
python -m unittest discover -s tests -p test_copia.py -v
python -m experimentos.copia.pilot --pasos 40 --microbatch 4 --salida resultados/copia/prueba
python -m experimentos.copia.report resultados/copia/prueba
```

La prueba usa la semilla 101, el lote global de 128, el tokenizador oficial y los hiperparámetros del [entrenador de referencia](../../baseline/train.py). El modelo usa la implementación GPT-NeoX de Transformers con las mismas dimensiones y escala de inicialización residual. Los pesos iniciales pueden diferir de los del GPT de referencia. Los 40 pasos tienen su propio calendario de aprendizaje, con un paso de calentamiento por defecto. La prueba es independiente del entrenamiento completo.

Se leen en orden las primeras 5.120 filas de entrenamiento y las 1.024 siguientes de la misma revisión para medir el efecto final sin actualizar pesos. Cada fila aporta 1.000 predicciones. Se conservan el orden y las proporciones naturales de las lenguas. El piloto nunca abre el examen oficial.

## Variante de atención estrecha

`--estrecha` reduce de 64 a 32 las dimensiones de las consultas y las claves de cada cabeza en los bloques 9–12. Los valores conservan sus 64 dimensiones. Los doce MLP pasan de 3.072 a 3.200 unidades. La puerta y el mecanismo de copia no cambian.

| Cambio | Parámetros |
|---|---:|
| Modelo de copia | 97.738.048 |
| Consultas y claves en cuatro bloques | −2.362.368 |
| MLP en doce bloques | +2.360.832 |
| Variante | 97.736.512 |

El piloto reproduce la inicialización del control con la misma semilla, sin cargar pesos entrenados. Copia los parámetros comunes y conserva las coordenadas pares de cada mitad de Q y K, junto con sus frecuencias RoPE. Solo las 128 unidades adicionales de cada MLP necesitan pesos nuevos. La atención estrecha usa el factor 1/√32 y conserva la máscara causal.

Para comparar con el control creado en la sección anterior, desde la raíz del repositorio:

```bash
python -m unittest discover -s tests -p test_estrecha.py -v
python -m experimentos.copia.pilot --estrecha --pasos 40 --microbatch 4 --salida resultados/copia/estrecha
python -m experimentos.copia.report resultados/copia/estrecha
python -m experimentos.copia.compare resultados/copia/prueba resultados/copia/estrecha
```

La comparación comprueba que las filas y la receta coinciden, recarga los dos modelos finales y reproduce el primer microbatch de diagnóstico. Después puntúa las filas 6.144–7.167 (índices desde cero) con los pesos congelados. Este segundo tramo permite contrastar los resultados en datos que no guiaron la elección de la arquitectura. Los resultados se guardan en la carpeta de la variante.

En `comparison.md`, una diferencia negativa en bits por token favorece la variante. Se remuestrean pares de filas en 5.000 réplicas. El intervalo refleja la variación entre filas de este tramo y no cuantifica la variación entre semillas.

## Probar cada cambio por separado

Conserva el control y la variante combinada anteriores. Repite el piloto con un solo cambio cada vez. Las cuatro ejecuciones comparten los pesos iniciales de las dimensiones comunes. Los dos modelos con MLP de 3.200 también comparten la inicialización de las 128 unidades adicionales.

| Opción | Q/K en capas 9–12 | MLP | Parámetros |
|---|---:|---:|---:|
| Sin opciones de arquitectura | 64 | 3.072 | 97.738.048 |
| `--qk32` | 32 | 3.072 | 95.375.680 |
| `--mlp3200` | 64 | 3.200 | 100.098.880 |
| `--qk32 --mlp3200` o `--estrecha` | 32 | 3.200 | 97.736.512 |

```bash
python -m experimentos.copia.pilot --qk32 --salida resultados/copia/qk
python -m experimentos.copia.pilot --mlp3200 --salida resultados/copia/mlp
python -m experimentos.copia.report resultados/copia/qk
python -m experimentos.copia.report resultados/copia/mlp
python -m experimentos.copia.ablation resultados/copia/prueba resultados/copia/qk resultados/copia/mlp resultados/copia/estrecha --salida resultados/copia/ablacion
```

`ablation.md` informa del cambio de pérdida en bits por token frente al control. Compara los cuatro modelos en las mismas filas 6.144–7.167 y contrasta el resultado en las filas 5.120–6.143. La interacción es el cambio combinado menos la suma de los cambios individuales. Se calcula por fila antes de remuestrear. Los resultados detallados se guardan en `ablation.json` y `rows.csv`.

Los pilotos tienen el mismo número de tokens y distinto coste. Con el cálculo provisional de abajo, el MLP ancho por sí solo superaría el presupuesto al entrenar con 499.968.000 tokens. En lotes completos de 128.000 predicciones cabrían como máximo 499.072.000 con esa estimación.

## Estabilidad del MLP de 3.200

Se usan como controles `prueba` y `mlp` de las secciones anteriores. Ambos pilotos nuevos conservan las 64 dimensiones de Q/K y cambian una sola cosa respecto al MLP de 3.200.

- `--warmup 8` eleva la tasa de aprendizaje linealmente desde 0,000075 hasta 0,0006 en ocho actualizaciones. El coseno empieza en el paso 9 y termina en 0,00006 en el paso 40. Se conserva la inicialización del MLP ancho.
- `--cero-salida-extra` mantiene el calentamiento de un paso. En cada capa se ponen a cero solo las últimas 128 columnas de la proyección de salida del MLP. Las entradas nuevas conservan sus pesos aleatorios. Así se reproduce la función inicial del control de 3.072 unidades. Las columnas nuevas reciben gradiente en el primer paso y sus entradas, en el segundo.

```bash
python -m experimentos.copia.pilot --mlp3200 --warmup 8 --salida resultados/copia/calentar
python -m experimentos.copia.pilot --mlp3200 --cero-salida-extra --salida resultados/copia/cero
python -m experimentos.copia.stability resultados/copia/prueba resultados/copia/mlp resultados/copia/calentar resultados/copia/cero --salida resultados/copia/estabilidad
```

El informe `stability.md` mide el mayor aumento de pérdida entre lotes consecutivos de toda la trayectoria, la pérdida en el paso 6 y las oscilaciones del peso efectivo de la copia. Cada lote se mide antes de actualizar los pesos. Para comparar la calidad final se vuelven a cargar los cuatro modelos, se comprueba el primer microlote de diagnóstico y se puntúan las filas 6.144–7.167. Las filas 5.120–6.143 aportan una segunda comparación. Las diferencias entre lotes también reflejan cambios en los textos. Los intervalos entre filas no miden la variación entre semillas.

## Mecanismo

Se sigue la [ecuación 7 de Godey y Artzi](https://arxiv.org/pdf/2610.19247#page=3). En cada posición, dos proyecciones de 768 a 64 dimensiones producen consultas y claves. La copia solo puede seleccionar tokens visibles de la misma fila desde el último EOS, incluido el token de entrada actual. Se excluyen el relleno y el propio EOS. El Transformer mantiene la atención causal normal del baseline.

Una puerta escalar compite con los 16.384 logits sin ampliar el tokenizador. La atención de copia tiene una clave adicional de reserva que devuelve su masa al vocabulario. Con puerta `a`, masa de reserva `s` y atención `w` normalizada junto con la reserva, la distribución final es

```text
p(y) = (1 − a(1 − s)) p_vocab(y) + a Σ w[j]  para j visibles con token[j] = y
```

Se suman todas las apariciones del token. Las dos vías reciben gradientes de la pérdida de predicción. Para ahorrar memoria, durante el entrenamiento se calcula la masa de copia solo para el objetivo. La salida de Hugging Face entrega logaritmos de probabilidades para todo el vocabulario. Los tests comprueban que coinciden ambas rutas.

## Resultados

- `ck_010`, `ck_025`, `ck_050`, `ck_075` y `ck_100` contienen los pesos, el tokenizador y el código de Hugging Face. Para cargarlos localmente, revisa el código y usa `trust_remote_code=True` y `local_files_only=True`. El modelo necesita el prefijo completo con `use_cache=False`. Estos checkpoints de diagnóstico no incluyen el optimizador para reanudar.
- `log.jsonl` registra cada lote antes de actualizar los pesos. `resumen.json` contiene la proyección de cómputo, el pico de VRAM y las métricas finales.
- `probe.csv` guarda una fila de medidas por bloque de diagnóstico sin texto ni tokens. `report.md` y `paired.json` resumen el efecto por lengua y fuente.

El ahorro es `log₂(p(y) / p_vocab(y))` en bits por token. Un valor positivo favorece la copia. Las contribuciones de repeticiones y primeras apariciones usan el total de tokens como denominador común. La columna de primeras apariciones incluye EOS. Los intervalos remuestrean filas completas de forma emparejada. No representan la variación entre semillas ni la puntuación BPB del examen.

## Coste

Los 99.136 parámetros adicionales corresponden a dos proyecciones, la puerta y la reserva. Se usa `6ND` para el modelo denso y se suman `6 × D × 1.001 × 64` para los productos consulta-clave y sus gradientes. La matriz se calcula entera antes de aplicar la máscara. El informe separa este subtotal de los costes de las demás operaciones. La [regla para arquitecturas no convencionales](https://github.com/CalvoSeko/parametro-golfo/blob/6a94f48ee5052eb5c86fb9a5d94b329c6516415d/README.md#pendiente) sigue pendiente de confirmación.
