# B3.11 · ¿RAZOR habría salvado el 9B? Selección de expertos 48/256 en Qwen4-35B-A3B

**Estado: ✅ medido. Cambiar REAP por RAZOR no compensa en este caso.**

Pregunta: elegir los 48 expertos con RAZOR (RCS-Refill, [arXiv 2609.30465](https://huggingface.co/papers/2609.30465))
en vez de con REAP sumado (lo que usa [`b3_4_qwen4_9b_surgery`](../b3_4_qwen4_9b_surgery/README.md)), ¿mejoraría el 9B?
¿Y cuánto de lo perdido se debe a la tabla PLE y cuánto a la poda de expertos?

Todo se midió en CPU, sin GPU, sin entrenar y sin guardar el 35B en disco (se descarga capa a capa). Cifras completas en
[`artifacts/razor_summary.md`](artifacts/razor_summary.md).

## Respuesta

1. **Cambiar a RAZOR no compensa.** Con la misma calibración es peor que el REAP sumado en prosa y en preguntas de datos, y
   mejor en código (y en razonamiento, con solo 2 fragmentos). Frente a tu `v2` tal cual, acierta lo mismo en datos (10 frente
   a 9), empeora en prosa y mejora en código.
2. **Con todos los expertos, compactar la PLE cuesta poco** (los aciertos bajan de 76 a 68). Lo que hunde la memoria factual es
   bajar a 48 expertos, y los dos efectos se acumulan: a 48, compactar quita además la mitad de los aciertos que quedaban.
3. **Ninguna de las reglas probadas arregla un 9B de 48 expertos sin entrenar.** Lo que más cambia el resultado es el número
   de expertos.

## Cómo se midió

| Conjunto | Tamaño | Uso |
| :--- | :--- | :--- |
| Calibración | 128 × 512 tokens (EN, ES, código, razonamiento, chat) | puntuar expertos |
| Held-out | 16 × 256 tokens, los de `b3_4` | evaluar |
| OOD | 24 × 256 tokens (EN, ES, código), el de `b3_4/artifacts/ood` | evaluar; nunca se usó para elegir nada |
| Factuales | 97 preguntas cortas ES/EN ([`factual_probes.json`](artifacts/factual_probes.json): 100, menos 3 de continuación rota o ambigua) | acierto exacto de la continuación |

Contraste con lo medido antes: `v2` da PPL 20,78 aquí y 20,77 en `b3_4`; `v3`, 10,30 y 10,30. El 35B en FP32 entre capas
reproduce tus PPL por fragmento a menos de un 0,5 % (diferencia por token: mediana 3·10⁻⁵, p99 0,21;
[`fp32_check.json`](artifacts/fp32_check.json)). Las cifras de las tablas guardan activaciones en BF16, igual para todas las
variantes. La puntuación coincide con el colector oficial de
[RAZOR](https://github.com/nick7nlp/Razor) en la capa 0 (`validate.py`).

## RAZOR frente a REAP (PLE exacta, sin entrenar)

KL = divergencia respecto al 35B (menor es mejor). PPL: menor es mejor.

| Expertos · regla | PPL held-out | PPL OOD | KL OOD | Factuales (35B: 76) |
| :--- | ---: | ---: | ---: | ---: |
| 48 · REAP sumado | 26,35 | 18,18 | 1,461 | 24 |
| 48 · **RAZOR** | 33,96 | 27,75 | 1,904 | 10 |
| 48 · RAZOR sumado (el que publica ManniX) | 26,31 | 18,35 | 1,464 | 23 |
| 48 · REAP-RMS (la referencia del artículo) | 34,91 | 29,99 | 1,974 | 12 |
| 48 · voraz (mira la salida del 35B en cada capa) | 24,97 | 19,00 | 1,489 | 27 |
| 48 · al azar | 58,78 | — | — | 9 |
| 128 · REAP sumado | 10,80 | 7,83 | 0,459 | 72 |
| 128 · RAZOR | 10,87 | 8,64 | 0,631 | 56 |
| 192 · REAP sumado | 7,87 | — | — | 79 |
| 192 · RAZOR | 8,07 | — | — | 81 |

Criterio principal, fijado antes de ver resultados: KL en OOD, `razor48 − reapsum48` = **+0,44** (IC 95 % +0,17 a +0,70);
RAZOR solo gana en 6 de 24 fragmentos. En factuales que el 35B acierta: 4 solo RAZOR, 15 solo REAP (McNemar p = 0,019).

El signo depende del dominio:

| PPL en OOD | Inglés | Español | Código |
| :--- | ---: | ---: | ---: |
| 35B | 12,07 | 9,90 | 2,13 |
| 48 · REAP sumado | 42,68 | 24,03 | 5,85 |
| 48 · RAZOR | 104,33 | 50,01 | 4,10 |

Lo que separa las reglas es **sumar o promediar**. Sumar premia a los expertos muy usados (prosa); promediar protege a los
especialistas (código). El «relleno» que distingue a RAZOR apenas cambia nada: RAZOR y REAP-RMS comparten 46 de 48 expertos, y
RAZOR sumado y REAP sumado, otros 46.

## Tabla PLE frente a expertos

| Expertos · tabla PLE | PPL held-out | PPL OOD | KL OOD | Factuales |
| :--- | ---: | ---: | ---: | ---: |
| 35B (256 · exacta) | 7,40 | 6,34 | 0 | 76 |
| 256 · compactada (303 MB) | 9,07 | 8,34 | 0,499 | 68 |
| 256 · tabla base 600k por cabeza (9,6 M filas, 2,3 GiB) | 8,83 | 8,18 | 0,471 | 68 |
| 256 · **sin PLE** | 50,92 | 50,09 | 2,482 | 36 |
| 128 · exacta | 10,80 | 7,83 | 0,459 | 72 |
| 128 · compactada | 13,20 | 10,15 | 0,807 | 60 |
| 48 · `v3` con healing, tabla entrenada (tu 9B) | 16,15 | 14,58 | 1,311 | 15 |
| 48 · `v3` con healing, exacta | 13,72 | 12,23 | 1,130 | 27 |
| 48 · `v2` sin healing, compactada | 34,06 | 32,99 | 2,071 | 2 |
| 48 · REAP de esta calibración, compactada | 35,26 | 26,53 | 1,852 | 12 |

- La PLE es el **36 %** del checkpoint del 35B (40,96 de 113,65 GB), no el 50 %. No se eliminó: se compactó 135 veces.
- Con los 256 expertos, compactarla baja los aciertos de **76 a 68**; quitar los vectores de n-gramas, a **36**.
- Bajar a 48 expertos cuesta mucho más: con la tabla compactada de `v2` se pasa de 68 a 12. Tu `v3`, con su propia tabla
  entrenada en el healing, acierta 15.
- La fila de 600k se rellenó con un corpus de 3 M tokens. Que apenas mejore **no** demuestra que agrandar la tabla no sirva:
  `b3_5` midió una ganancia clara con una base de 1,5 M (KL 0,237 → 0,157).
- Con 128 expertos sin entrenar y la tabla de `v2` se acierta más que con tu `v3` (60 frente a 15) y hay menos KL en OOD (0,81
  frente a 1,31). `v3` sigue por delante en `base8` (10,30 frente a 10,97) y en las trazas de razonamiento (PPL *think* 2,17
  frente a 6,26), pero esa ventaja es la que `b3_4` atribuye a adaptación a OpenR1: sin los 2 fragmentos *think*, `base8` es
  17,31 en `v3` y 13,24 con 128 expertos.

## Tamaño y coste

Estimación `Q4_K_M` con los bits por peso de tu 9B publicado (4,99), contando la PLE compactada:

| Expertos | 48 | 96 | 128 | 192 | 256 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GiB | 5,2 | 8,8 | 11,1 | 15,8 | 20,5 |

- **Explorar RAZOR:** 0 €. Ya está hecho aquí (unas 3 h de 4 núcleos y ~84 GB de descarga en la pasada principal).
- **Publicar un 9B con otra selección:** cortar es gratis, pero el healing de `v3` (≈ 4,6 €) está entrenado sobre la selección de
  `v2` y habría que repetirlo. Sin healing, una selección nueva queda por detrás de `v3` (KL OOD 1,85 frente a 1,31).

## Reparación sin entrenar (ajuste en forma cerrada)

Recalcular por mínimos cuadrados (ridge) la salida de los 48 expertos conservados, para imitar la mezcla del 35B, reduce el
error local de la capa entre un **6 % y un 10 %** (capas 4, 16 y 28, held-out, [`refit_test.json`](artifacts/refit_test.json)).
Es una prueba local con las entradas del 35B. No se propagó al modelo completo, así que no se sabe cuánto recupera en PPL; una
mejora local de ese tamaño no permite esperar un rescate. Difiere del ridge de
[`b3_5`](../b3_5_qwen4_ladder/README.md), que ajustaba un escalar por experto.

## Límites

- **Todo es con texto dado (*teacher forcing*), no generación.** En `b3_5`, `K=144` sin entrenar tenía KL 0,27 y aun así dio 0 %
  en HumanEval y MBPP. Las cifras de 128 expertos **no demuestran que sea usable**.
- **Una sola calibración por regla.** Tu `v2` y el `reapsum48` de aquí son la misma regla con otro texto y difieren en 0,23 de KL
  en OOD (y el orden se invierte en código y razonamiento). Diferencias menores entre reglas no están establecidas; la de RAZOR
  es el doble. Los intervalos remuestrean fragmentos y preguntas, no calibraciones.
- Las 97 preguntas son continuaciones cortas, muchas de nombres propios. No son un benchmark de conocimiento.
- La calibración no es RazorCal y no se ejecutó la tubería oficial completa.
- El «voraz» es una heurística capa a capa, no una cota superior.

## Sobre la afirmación de que los 256 expertos son ortogonales

Medido en las 40 capas sobre los 256: el coseno máximo medio entre pesos de dos expertos es 0,003, y entre sus salidas,
0,079. Casi no hay expertos redundantes entre sí. Eso encaja con que conservar 48 pierda tanto, aunque por sí solo no demuestra
que un experto sea imprescindible.

## Reproducir

```bash
./run.sh --smoke-test                  # offline: prueba del código, no mide nada
WORK=/ruta/con/15GB ./run.sh           # datos, 40 capas (reanudable) y resumen
python ple_arms.py --work "$WORK"      # brazos de la tabla PLE (~40 min)
python analyze.py                      # vuelve a generar el resumen con esos brazos
python check_fp32.py --work "$WORK"    # contraste con b3_4 (~10 min)
python run.py --work "$WORK" --snap-layers 4 16 28    # solo en una pasada nueva
python refit_test.py --work "$WORK"    # reparación en forma cerrada (~25 min)
```

Requisitos: `torch` (CPU), `transformers` ≥ 5.26, `tiktoken`, `pyarrow`, `requests`, `numpy`; unos 8 GB de RAM libre.

| Fichero | Qué hace |
| :--- | :--- |
| `data.py` | Calibración, textos de evaluación, filas PLE y tablas compactas publicadas |
| `run.py` | Pasada por las 40 capas: puntúa expertos y propaga cada variante |
| `scoring.py` | REAP, RCS-LOO y RAZOR sobre los expertos enrutados |
| `analyze.py` | Tablas y diferencias pareadas |
| `ple_arms.py` | 256 expertos con la tabla compactada o sin ella; 48 y 128 con la tabla publicada |
| `check_fp32.py` | 35B en FP32 para contrastar token a token con `b3_4` |
| `refit.py`, `refit_test.py` | Reparación ridge de las salidas de los expertos |
| `validate.py` | Contraste con `transformers` y con el colector oficial de RAZOR |
| `smoke.py` | Prueba de código sin descargas |
