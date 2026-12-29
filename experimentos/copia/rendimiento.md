# Rendimiento de copy64 y selección de un candidato

Ejecuta cada combinación en un proceso nuevo desde la raíz. Usa el mismo ordenador, el mismo controlador y una sola GPU sin otros entrenamientos. El perfil actual y la prueba de velocidad usan el prefijo del Parquet oficial, sin abrir el examen.

## Comparar Windows con WSL2

Crea un entorno en cada sistema según la [guía de instalación](../../README.md#setup). En WSL2 se usa el [controlador de Windows](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) y un entorno Python independiente en Ubuntu. Para compilar en Linux necesitas un compilador C++ y Triton compatible con PyTorch. Usa la misma versión de PyTorch en los dos sistemas.

Ejecuta estos comandos desde PowerShell con el entorno de Windows activado. El primer acceso puede descargar el fichero de entrenamiento. El segundo comando guarda los pesos iniciales para reutilizarlos en las demás pruebas.

~~~powershell
$env:OMP_NUM_THREADS = "4"
python -m experimentos.copia.profile_train --out resultados/copia/perfil.json
python -m experimentos.copia.benchmark --backend efficient --causal --save-init resultados/copia/inicio.safetensors --out resultados/copia/windows.json
~~~

Con una instalación compatible de [Triton para Windows](https://github.com/triton-lang/triton-windows), añade otra ejecución con el mismo archivo inicial.

~~~powershell
$env:TORCHINDUCTOR_COMPILE_THREADS = "1"
python -m experimentos.copia.benchmark --backend efficient --causal --compile --init resultados/copia/inicio.safetensors --out resultados/copia/windows-compile.json
~~~

Desde la raíz del proyecto en Ubuntu, activa el entorno Linux. Usa la misma inicialización. Repite la prueba con cada motor compatible y con o sin compilación. Da a cada combinación su propio nombre de salida. Para medir el arranque en frío, asigna directorios vacíos distintos a TORCHINDUCTOR_CACHE_DIR y TRITON_CACHE_DIR en cada ejecución.

~~~bash
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=1
python -m experimentos.copia.benchmark --backend flash --causal --compile --init resultados/copia/inicio.safetensors --out resultados/copia/linux-flash-compile.json
~~~

## Qué mide la prueba

- Primero se perfilan las fases con eventos CUDA y los operadores de un microlote aparte. En el ensayo de velocidad se miden seis actualizaciones de 128.000 objetivos, con microlotes de cuatro filas. Se separan las dos primeras y se divide 512.000 por el tiempo de las cuatro restantes. La primera incluye la creación de la función compilada y el primer paso del optimizador. Se excluyen importaciones, carga, validación y escritura de checkpoints.
- El entrenador llama a `token_losses`. Se [compila esa función](https://docs.pytorch.org/docs/2.14/generated/torch.compile.html) con grafo completo y formas fijas. El optimizador AdamW fusionado y la evaluación siguen fuera de la compilación. Se comparan las huellas SHA-256 de los pesos de partida y del prefijo, además de las pérdidas de cada paso.
- El modo `--causal` usa [la interfaz de Transformers](https://huggingface.co/docs/transformers/v4.57.3/en/attention_interface) para delegar la máscara triangular en SDPA. Solo vale para el entrenamiento denso con posiciones consecutivas y sin relleno. La máscara de copia por documento permanece intacta. La ruta habitual de evaluación se restaura antes de guardar o puntuar. Con la máscara explícita de Transformers, FlashAttention rechaza esta entrada.
- Se fuerza [un solo motor SDPA](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html) por ensayo. Comprueba en la traza los 12 operadores de ida y los 12 de vuelta. La potencia es una muestra por segundo de la GPU completa. La VRAM es el pico de memoria asignada por PyTorch. La temperatura y el límite de potencia del portátil pueden cambiar durante las pruebas.

## Cribado y confirmación

```bash
python -m experimentos.copia.overnight --out resultados/copia/noche --compile --flash --screen-steps 128 --confirm-steps 256
```

El comando fija el protocolo antes de entrenar. Repetirlo con la misma salida reanuda el último corte disponible. Usa `--flash` únicamente si el entorno lo admite. En el estudio se permite la ruta eficiente para las capas donde Q/K tiene dimensión 32 y V tiene dimensión 64. La prueba de velocidad siempre obliga a usar un único motor.

La semilla 101 compara el modelo de copia original, los dos controles sin copia, la copia con Q/K de 32, el MLP ancho con salidas adicionales a cero y tres cambios independientes.

- `induction64` multiplica por 16 el peso sin normalizar de B tras haber visto A B … A.
- `phrase64` mantiene esa regla y multiplica de nuevo por 16 si también coincide el token anterior. En A B C … A B, C recibe un factor total de 256. La reserva queda intacta y se excluyen posiciones futuras y otros documentos.
- `detach64` corta el gradiente de la puerta hacia el normalizador del vocabulario. Los valores de la puerta en la primera pasada son idénticos.

Se escoge la alternativa con menor BPB ponderado al final del [panel de desarrollo](estudio.md). Se guarda la decisión antes de evaluar sobre el panel reservado. Las semillas 202, 303 y 404 vuelven a entrenar la pareja desde cero bajo un mismo límite estimado de FLOPs. La regla de promoción exige tres victorias y un límite superior inferior a cero en el intervalo del 95 % para la diferencia alternativa menos control. Se promedian las pérdidas por documento entre las tres semillas y se remuestrean documentos emparejados dentro de cada lengua y fuente 10.000 veces. El intervalo no mide la incertidumbre entre nuevas semillas.

El límite de confirmación se fija antes de empezar. Equivale al coste estimado de 256 actualizaciones de `phrase64` en el ejemplo. Sus dos bonificaciones añaden menos del 0,001 % de operaciones de coma flotante al control. Así, las variantes de copia del mismo tamaño reciben los mismos lotes completos. El cómputo de los demás modelos se redondea hacia abajo al lote completo que quepa en ese mismo límite.

El piloto compacto conserva métricas en los cinco cortes y un estado temporal de reanudación. Los dos modelos finales de la semilla 202 incluyen pesos, tokenizador y optimizador. La elección de esa semilla se hace antes de ver los resultados. El programa normal de [estudios](estudio.md) sigue conservando los cinco checkpoints completos. Ningún piloto es una entrega oficial.
