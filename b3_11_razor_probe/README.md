# B3.11 · RAZOR frente a REAP en la poda de expertos 48/256 de Qwen4-35B-A3B

**Estado: 🟡 resultados parciales.** La pasada principal (40 capas) está medida en
[`artifacts/razor_summary.md`](artifacts/razor_summary.md). Faltan los brazos que separan la tabla PLE de la poda
de expertos (`ple_arms.py`), así que todavía no hay conclusiones cerradas.

Pregunta: ¿elegir los 48 expertos con RAZOR (RCS-Refill, [arXiv 2609.30465](https://huggingface.co/papers/2609.30465))
en vez de con REAP sumado (lo que usa `b3_4_qwen4_9b_surgery`) mejoraría el 9B, y cuánto pesa la tabla PLE compactada?

Todo corre en CPU, sin GPU ni entrenamiento. El tronco del 35B se descarga capa a capa y no se guarda.

## Uso

```bash
./run.sh --smoke-test                 # offline, segundos: la puntuación dispersa contra una referencia densa
WORK=/ruta/con/10GB ./run.sh          # datos + 40 capas (reanudable) + resumen
```

Requisitos: `torch` (CPU), `transformers` ≥ 5.26, `tiktoken`, `pyarrow`, `requests`, `numpy`; unos 8 GB de RAM libre
y unos 125 GB de descarga. En 4 núcleos tarda unas 3 horas.

| Fichero | Qué hace |
| :--- | :--- |
| `data.py` | Calibración (128×512 tokens), textos de evaluación, filas PLE y tablas compactas publicadas |
| `run.py` | Pasada por las 40 capas: puntúa los expertos y propaga cada variante de extremo a extremo |
| `scoring.py` | REAP, RCS-LOO y RAZOR calculados solo sobre los expertos enrutados |
| `analyze.py` | Tablas y diferencias pareadas a partir de `artifacts/razor_probe.json` |
| `validate.py` | Contraste con `transformers` y con el colector oficial de [RAZOR](https://github.com/nick7nlp/Razor) en la capa 0 |
| `smoke.py` | Prueba de código sin descargas (no mide nada) |
| `ple_arms.py` | 256 expertos con la tabla PLE compactada o sin ella, y la selección recalibrada con la tabla publicada |
| `check_fp32.py` | Pasada del 35B en FP32 para contrastar token a token con `b3_4` (`artifacts/fp32_check.json`) |

El criterio principal y las preguntas excluidas están fijados en la cabecera de `analyze.py` antes de ver resultados.
