# Tokenizador 16k del baseline

Es el que usé para el baseline de minigolfo de 100M.

## Cómo se entrenó

- BPE ByteLevel de `tokenizers` 0.23.3, sin prefijo de espacio y sin normalización.
- 16.384 entradas, con `<bos>` = 0 y `<eos>` = 1. Ninguno se añade solo al codificar y no hay token de padding.
- 200 MB de texto de entrenamiento, 70 % castellano y 10 % catalán, gallego y euskera.
- En cada lengua, 80 % [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (rev `af9c1333`, ODC-BY) y 20 % [FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki) (rev `8bd13e72`, CC BY-SA 4.0 y GFDL).
- Sin código ni matemáticas.

SHA-256 de `tokenizer.json`

```
05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55
```

## Bytes por token en FLORES-200 dev (más es mejor)

| ES | CA | GL | EU | Pesos 0,4/0,2 |
|---:|---:|---:|---:|---:|
| 4,347 | 3,452 | 4,014 | 3,567 | 3,946 |

## A tener en cuenta

El texto tiene que ir en NFC. En NFD, `información` pasa de 2 a 5 tokens.
