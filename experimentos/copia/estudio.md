# Comparar la copia y el ancho de Q/K

Para perfilar la GPU o seleccionar un candidato con tres semillas nuevas, consulta
[rendimiento y selección](rendimiento.md).

El estudio cruza dos factores con los mismos pesos iniciales compartidos por semilla. Cada modelo usa 12 bloques, 12 cabezas y valores de dimensión 64. La cabeza de copia, cuando existe, tiene dimensión 64 independiente de la atención del Transformer.

| Variante | Q/K en bloques 9–12 | Cabeza de copia | MLP |
|---|---:|---|---:|
| `plain64` | 64 | Ausente | 3.072 |
| `copy64` | 64 | Presente | 3.072 |
| `plain32` | 32 | Ausente | 3.072 |
| `copy32` | 32 | Presente | 3.072 |

Se elimina la cabeza antes de crear el optimizador en los controles. La pérdida de vocabulario de un modelo entrenado con copia responde a otra pregunta. `plain64` es un control de la misma implementación de Hugging Face que los demás modelos. La referencia oficial procede del [entrenador del concurso](../../baseline/train.py).

## Preparar y comprobar

Desde la raíz, usa el [entorno del proyecto](../../README.md#setup). Los comandos de entrenamiento usan una GPU NVIDIA con BF16. El plan usa tensores sin almacenamiento y no descarga datos ni entrena. Las ejecuciones son locales. El primer acceso al Parquet puede descargar el primer fichero de la revisión fijada. Para trabajar desde caché se puede definir `HF_HUB_OFFLINE=1`.

```bash
python -m unittest discover -s tests -p test_study.py -v
python -m experimentos.copia.study plan --stage screen
python -m experimentos.copia.study run --stage smoke --steps 2 --salida resultados/copia/verificacion
```

La última orden comprueba el circuito completo con dos actualizaciones por variante y dos documentos por celda. La salida de esta comprobación solo sirve para verificar la implementación.

## Diseñar el estudio

| Etapa | Pasos de referencia | Semillas | Igualación | Evaluación |
|---|---:|---|---|---|
| `checkpoint` | 256 | 202 | Una sola variante, copy64 | Desarrollo al final |
| `smoke` | 12 | 101 | Tokens | 16 documentos de prueba |
| `screen` | 128 | 101 | Tokens | 512 documentos de desarrollo |
| `confirm` | 256 | 101, 202, 303 | FLOPs estimados | Desarrollo y 1.024 documentos reservados al final |

```bash
python -m experimentos.copia.study run --stage screen --salida resultados/copia/factorial
python -m experimentos.copia.study plan --stage confirm --arms copy64 copy32 --control copy64
python -m experimentos.copia.study run --stage confirm --arms copy64 copy32 --control copy64 --salida resultados/copia/confirmar
```

Selecciona los finalistas y fija la comparación antes de mirar el panel de confirmación. El ejemplo de dos variantes mide el efecto de estrechar Q/K dentro de los modelos con copia. Para confirmar la interacción completa, conserva los cuatro modelos. Para estudiar MLP de 3.200 unidades también están disponibles `wide_zero64` y `wide_zero32`, ambos con copia y las 128 columnas extra de salida inicializadas a cero.

- `--arms` selecciona las variantes y `--control` indica la referencia registrada en el plan. `--seeds` recibe enteros separados por espacios. Se repite la cuadrícula en serie. Cada pareja vuelve a empezar desde la misma semilla.
- `--steps` corta el entrenamiento tras un máximo de 512 actualizaciones de referencia. El calendario usa siempre `lr_at(i, 3906)`, con 78 pasos de calentamiento. En las comparaciones de arquitectura se mantiene la misma receta. `--microbatch` vale 4 por defecto y debe dividir el lote de 128.
- `--match tokens` usa el mismo prefijo en cada variante. `--match flops` usa el coste estimado de los pasos del control como techo y redondea hacia abajo a lotes completos. El margen es inferior a un lote. Se usa `6ND` más los productos de la cabeza de copia y sus gradientes. El coste de la atención estándar, las operaciones auxiliares, el optimizador y la evaluación quedan fuera del subtotal. Esta estimación depende de la [regla pendiente](https://github.com/CalvoSeko/parametro-golfo/blob/6a94f48ee5052eb5c86fb9a5d94b329c6516415d/README.md#pendiente).
- El plan fija versiones, huellas del código y del tokenizador, datos, configuración, dispositivo y documentos elegidos. Repite el comando con la misma salida para continuar desde el último checkpoint guardado. Un cambio de plan requiere otra carpeta. La etapa `checkpoint` guarda solo el último modelo para experimentar con [mezclas](busqueda.md). En las demás etapas el programa conserva los modelos completos de Hugging Face en los cortes del 10, 25, 50, 75 y 100 % del piloto. Los cortes que coinciden en pruebas muy cortas se guardan una vez.
- Reserva unos 2 GB por variante y semilla para cinco checkpoints de tamaño completo, además del espacio temporal para reanudar. Las pruebas de desarrollo son independientes de una participación oficial.

## Paneles y puntuación

Se toma el mismo Parquet fijado por el proyecto. El entrenamiento conserva el orden original. El límite de pasos impide que el prefijo alcance las filas de las muestras. Los rangos candidatos, con extremo final excluido, son 80.000–90.000, 100.000–120.000 y 300.000–340.000 respectivamente. Solo se abre el panel reservado al ejecutar `confirm`. La separación se garantiza para estos pilotos. Un entrenamiento completo consumiría también esas filas.

[El constructor fijado](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/blob/afaac338583a34e7437504a26f2bfb12f7424285/build.py) intercala varios flujos y solapa un token entre bloques consecutivos del mismo flujo. [panel.py](panel.py) recupera la etiqueta de nivel, verifica los solapamientos, retira los fragmentos de borde y elige documentos completos a intervalos regulares dentro de cada lengua y fuente. Verifica la recodificación y rechaza duplicados exactos en los paneles cargados. El manifiesto registra los identificadores, tamaños y espacios largos sin copiar los textos.

Se usan las ventanas de lm-eval, prefijo EOS 1, contexto 1.000 y solo los objetivos nuevos de cada ventana. Se excluyen el prefijo, el EOS terminal y el relleno. Por lengua se dividen los bits totales entre los bytes UTF-8 totales. Se aplican después los pesos oficiales 0,4/0,2/0,2/0,2. Web y wiki tienen el mismo número de documentos por lengua y sus contribuciones en bytes pueden variar. Los resultados incluyen las dos fuentes por separado y la sensibilidad al excluir documentos con al menos un 10 % de bytes en tokens de 32 espacios o más. El examen oficial queda fuera del estudio.

## Leer los resultados

- `report.md` y `comparison.json` comparan el BPB final por semilla. Los intervalos remuestrean documentos en parejas dentro de cada lengua y fuente, 2.000 veces. La incertidumbre entre entrenamientos se examina por separado mediante las diferencias de cada semilla. Un valor negativo favorece la variante. La interacción resta el efecto de activar la copia con Q/K de 64 al efecto de activarla con Q/K de 32.
- `curves.csv` permite comparar a lo largo del entrenamiento por tokens y cómputo. En cada carpeta, `log.jsonl` registra pérdidas, peso de copia, norma previa al recorte, recorte aplicado, velocidad, tiempo y memoria por actualización. El tiempo de entrenamiento excluye validación y escritura.
- Cada `step-*/metrics.json` incluye pérdida por distancia a la aparición previa, pérdida en tokens nuevos, entropía de atención por cabeza, magnitud residual y varianza del MLP. Se observan hasta 256 tokens del documento más largo de cada celda de desarrollo o de prueba. La calibración de repetición usa la masa predictiva completa de los tokens ya vistos. La puerta solo mide la contribución de la vía de copia. Los archivos por documento permiten comprobar el agregado.

Para explorar las curvas localmente, instala TensorBoard en el mismo entorno si hace falta. Se puede regenerar el informe sin volver a entrenar.

```bash
python -m experimentos.copia.study_report resultados/copia/factorial --tensorboard
python -m tensorboard.main --logdir resultados/copia/factorial/events --host 127.0.0.1
```

Consulta también la [revisión de herramientas](reutilizacion.md) y los [pilotos originales](README.md).
