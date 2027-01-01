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
4. **Con 128 expertos y sin entrenar, el modelo entiende y contesta, pero escribe sucio**, en español y en inglés
   ([prueba de generación](#generacion-real-el-de-128-genera-algo-coherente)): acierta 56 de 97 datos (tu `v3`, 16), pero con
   la misma clase de tabla sus respuestas valen tal cual menos veces que las de `v3` (3 · 4 · 5 frente a 5 · 5 · 9 de 16; no
   es una diferencia firme) y ocupa el doble (10,9 GiB).
5. **La tabla PLE original del 35B, leída desde disco, mejora los datos sin entrenar**, también en tu `v3` publicado (de 16 a
   25). Con 128 expertos llega a 69 de 97 y a 35 de 41 en código. Esas cifras son con la tabla en `Q8_0` (20,3 GiB de disco);
   en `Q4_0` (10,7 GiB) solo se midieron datos y batería, y solo con el de 128 (72 y 12). No se ha probado en tu portátil.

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

## Generación real: ¿el de 128 genera algo coherente?

**Entiende y contesta, pero escribe sucio.** En código funciona. En español sus respuestas suelen ir al tema, pero a menudo
con `**` sin cerrar, LaTeX roto o palabras que no existen («Júpito»). En inglés también se rompe (8 de 16 con la tabla
compacta, 4 con la completa). No se hunde como el `K=144` de `b3_5`.

El GGUF de 128 expertos (REAP sumado, tabla compactada de `v2`, **sin healing**) se montó con el convertidor de `llama.cpp`
(`b12973`, el de `b3_4`) leyendo las piezas desde Hugging Face, sin guardar checkpoints (46 GB descargados, unos 30 min con la
cuantización), y se cuantizó a `Q4_K_M`: **10,9 GiB**. Se comparó con el `Qwen4-9B-v3-Q4_K_M.gguf` publicado, en la misma
máquina de 4 núcleos ([`gen_summary.json`](artifacts/gen_summary.json)). Cada modelo se probó además con la
[tabla PLE original del 35B](#la-tabla-ple-original-leida-desde-disco).

| Modelo · tabla PLE | Batería de `b3_4` (12) | Datos (97) | HumanEval estricto (41) | HumanEval, aceptando la cerca suelta |
| :--- | ---: | ---: | ---: | ---: |
| 35B (respuestas guardadas por `b3_5`, FP8)¹ | — | — | 38 | 38 |
| 48 · `v3` con healing · compacta (tu 9B) | 10 | 16 | 24 | 28 |
| 48 · `v3` con healing · completa en disco | 10 | 25 | 23 | 25 |
| 128 · sin healing · compacta | 12 | 56 | 32 | 32 |
| 128 · sin healing · completa en disco | 12 | **69** | **35** | 35 |
| `K=144` de `b3_5` (sus respuestas) | — | — | 0 | 0 |

¹ Uno de sus 3 fallos es del corrector (`HumanEval/32`: no conserva la función auxiliar del enunciado); serían 39.

- **Datos:** 128 contra `v3`, los dos con tabla compacta: 56 contra 16 (43 solo los acierta el de 128; 3 solo `v3`). La
  generación concuerda con la medición con texto dado (mismo veredicto en 90 a 96 de las 97 preguntas, según el modelo).
- **Código, sin tabla completa:** 32 contra 24 con el corrector de `b3_5` tal cual (McNemar p = 0,04), pero `v3` a menudo
  escribe el código sin abrir el bloque ```` ``` ```` y el corrector lo cuenta como error de sintaxis. Aceptándolo, 32 contra 28
  (p = 0,29): **no hay ventaja firme**. Con la tabla completa en los dos, 35 contra 25 (p = 0,01).
- **Batería:** `v3` repite aquí su resultado publicado (mismo veredicto en las 12), así que el montaje es comparable.
- Velocidad del de 128 aquí: unos 7 tokens/s.

### Peticiones en español e inglés, corregidas a ciegas

16 peticiones corrientes (cuentas, datos, explicaciones, un correo, un cuento), en español y en inglés, en *greedy*; las
españolas también con el muestreo por defecto del GGUF (temperatura 1,0, una semilla). Hubo dos correcciones independientes
de las 192 respuestas por agentes de IA (cada una repartida entre dos), sin saber qué modelo escribió cada una. Son una
segunda opinión, no personas; coincidieron en el 98 % de los veredictos de «usable»
([`gen_judged.json`](artifacts/gen_judged.json)). Cuenta lo que dieron **los dos**, sobre 16.

- *Rota*: defecto visible (repetición degenerada, palabras inexistentes o deformadas, mezcla de idiomas, markdown roto como
  `**` sin cerrar). Cortarse en el límite de tokens no cuenta.
- *Tarea bien*: cumplida sin errores de hecho, de cuenta o de lógica que importen.
- *Usable*: la aceptaría un usuario normal tal cual.

| Modelo · tabla PLE | Tarea bien (ES · ES muestreo · EN) | Respuesta rota | Usable tal cual |
| :--- | :---: | :---: | :---: |
| `v3` · compacta (tu 9B) | 6 · 7 · 9 | 2 · 3 · 1 | 5 · 5 · 9 |
| `v3` · completa | 7 · 5 · 9 | 1 · 4 · 0 | 6 · 2 · 9 |
| 128 · compacta | 8 · 8 · 8 | 11 · 11 · 8 | 3 · 4 · 5 |
| 128 · completa | **11 · 11 · 11** | 5 · 10 · 4 | 8 · 3 · 9 |

- El de 128 con la tabla completa hace bien la tarea en 11 de 16 en las tres condiciones (`v3`, entre 5 y 9). Con 16
  peticiones no es una diferencia firme: la p pareada más baja es 0,03, sin corregir por las muchas comparaciones.
- Falla por contenido y por forma: además de las 5 en que no cumple bien la tarea, la forma estropea otras 3 (*greedy*), 8
  (temperatura 1,0) y 2 (inglés), y quedan usables 8, 3 y 9.
- En español tiene dos descarrilamientos completos: «el más grande es Japón» (le preguntaban por un planeta) repetido hasta el
  límite, y una respuesta sobre TCP y UDP que acaba en líneas de asteriscos.
- Parte de lo roto es solo formato (`**` sin cerrar, LaTeX a medias) y parte son palabras. No se ha probado si pedirle texto
  plano o bajar la temperatura a un valor intermedio lo arregla.
- `v3` se rompe menos, pero falla datos con seguridad en el tono: a temperatura 1,0 y con la tabla completa atribuyó el Quijote
  a un tal «Luis Cervín».
- En las comparaciones pareadas de «usable» ninguna baja de p = 0,1.
- Ninguna de las cuatro variantes sirve tal cual en español: la mejor da 8 usables de 16.

### La tabla PLE original, leída desde disco

`llama.cpp` puede tomar la tabla de n-gramas de un GGUF aparte (`--ple`) y leer del disco solo las filas que usa, sin cargarla
en RAM. Así se recupera la tabla de 20.480 millones de parámetros que `v2` compactó, sin entrenar y sin tocar los expertos.

| Tabla en disco | Tamaño | Datos, 128 expertos (97) | Batería (12) |
| :--- | ---: | ---: | ---: |
| `Q8_0` | 20,3 GiB | 69 | 12 |
| `Q4_0` | **10,7 GiB** | 72 | 12 |

- **Sirve también para tu `v3` publicado:** de 16 a 25 datos (9 ganados, 0 perdidos, p = 0,004). No mejora su código (23 frente a
  24) ni, que se vea, sus respuestas (a temperatura 1,0, 2 usables de 16 frente a 5).
- Con 128 expertos: de 56 a 69 datos (14 ganados, 1 perdido, p = 0,001) y de 32 a 35 en código (no firme, p = 0,45).
- Con `Q4_0` solo se midieron datos y batería, y solo con el de 128. Todo lo de `v3`, el código y las peticiones, con `Q8_0`.
- **Antes de usar `--ple` hay que reescribir las constantes de hash del GGUF** con [`ple_swap.py`](ple_swap.py), porque
  `llama.cpp` las toma del modelo principal. Sin ese paso carga sin ningún error y lee filas equivocadas. El GGUF reescrito ya
  no carga sin `--ple`; `--restore` lo deshace (el `v3` publicado queda idéntico byte a byte, mismo SHA-256).
- **Coste:** 0 €. Hay que descargar 41 GB (no hace falta guardarlos) y hacen falta unos 31 GiB libres durante la conversión
  (`Q8_0` y después `Q4_0`). No se ha probado en el portátil ni con la GTX 1050.

## Reparación sin entrenar (ajuste en forma cerrada)

Recalcular por mínimos cuadrados (ridge) la salida de los 48 expertos conservados, para imitar la mezcla del 35B, reduce el
error local de la capa entre un **6 % y un 10 %** (capas 4, 16 y 28, held-out, [`refit_test.json`](artifacts/refit_test.json)).
Es una prueba local con las entradas del 35B. No se propagó al modelo completo, así que no se sabe cuánto recupera en PPL; una
mejora local de ese tamaño no permite esperar un rescate. Difiere del ridge de
[`b3_5`](../b3_5_qwen4_ladder/README.md), que ajustaba un escalar por experto.

## Límites

- **Las tablas de KL y PPL son con texto dado (*teacher forcing*).** La generación solo se probó con 128 expertos y con `v3`, y
  no detecta todo: en `b3_5`, `K=144` tenía KL 0,27 y en preguntas tipo test perdía entre 1 y 2 puntos (MedMCQA, MMLU-ProX) o
  9,5 (HEAD-QA), pero dio 0 % en HumanEval y MBPP.
- La prueba de generación son 41 problemas de código, 97 datos y 16 peticiones, corregidas por agentes de IA. No se probó en el
  portátil: un modelo de 10,9 GiB va justo en 16 GB de RAM, y la velocidad con la tabla en un disco lento no está medida.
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
export WORK=/ruta/de/trabajo   # 15 GB bastan para el sondeo; los GGUF de generación y PLE piden unos 70 GB más

./run.sh --smoke-test          # offline: prueba del código, no mide nada
./run.sh                       # datos, 40 capas (reanudable) y resumen
python ple_arms.py --work "$WORK"      # brazos de la tabla PLE (~40 min)
python analyze.py                      # vuelve a generar el resumen con esos brazos
python check_fp32.py --work "$WORK"    # contraste con b3_4 (~10 min)
python refit_test.py --work "$WORK"    # reparación en forma cerrada (~25 min); ver la nota
```

`refit_test.py` necesita las activaciones que solo se guardan en una pasada nueva: en lugar de `./run.sh`, ejecuta
`python data.py --work "$WORK"`, `python run.py --work "$WORK" --snap-layers 4 16 28` y `python analyze.py`.

### Generación

`llama.cpp` `b12973` compilado aparte, 13 GB de RAM. `gen_eval.py` y `gen_langs.py` reanudan desde `artifacts/`: para volver a
medir, mueve antes `artifacts/gen_*.json` a otra carpeta (si no, no generan nada). El orden importa.

```bash
BIN=/ruta/llama.cpp/build/bin
V3=/ruta/Qwen4-9B-v3-Q4_K_M.gguf
M128="$WORK/qwen4-128-Q4_K_M.gguf"
HE=/ruta/HumanEval.jsonl.gz            # de github.com/openai/human-eval
export PYTHONPATH=/ruta/llama.cpp/gguf-py

# 1. Montar el de 128 (46 GB de descarga)
python build_gguf.py --llama /ruta/llama.cpp --work "$WORK" --out "$WORK/qwen4-128-q8_0.gguf"
$BIN/llama-quantize --allow-requantize "$WORK/qwen4-128-q8_0.gguf" "$M128" Q4_K_M

# 2. Con la tabla compacta de cada modelo (GGUF sin reescribir)
python gen_eval.py  --bin $BIN --model "$M128" --tag reapsum128 --work "$WORK" --he-step 4 --humaneval $HE
python gen_eval.py  --bin $BIN --model "$V3"   --tag v3         --work "$WORK" --he-step 4 --humaneval $HE
python gen_langs.py --bin $BIN --model "$M128" --tag reapsum128 --logs "$WORK/logs"
python gen_langs.py --bin $BIN --model "$V3"   --tag v3         --logs "$WORK/logs"

# 3. Tabla PLE completa del 35B (41 GB de descarga) y constantes de hash
python build_ple.py --llama /ruta/llama.cpp --out "$WORK/ple-35b-q8_0.gguf"
python ple_swap.py --model "$M128" --ple "$WORK/ple-35b-q8_0.gguf" --in-place
python ple_swap.py --model "$V3"   --ple "$WORK/ple-35b-q8_0.gguf" --in-place

# 4. Lo mismo que el paso 2, añadiendo a cada orden --ple "$WORK/ple-35b-q8_0.gguf"
#    y con --tag reapsum128_plefull y --tag v3_plefull

# 5. Tabla a la mitad (solo datos y batería del de 128)
$BIN/llama-quantize --allow-requantize --tensor-type per_layer_token_embd=q4_0 \
    "$WORK/ple-35b-q8_0.gguf" "$WORK/ple-35b-q4_0.gguf" Q4_0
python gen_eval.py --bin $BIN --model "$M128" --ple "$WORK/ple-35b-q4_0.gguf" --tag reapsum128_plefull_q4 \
    --work "$WORK" --sections battery,probes

# 6. Corrección a ciegas y tablas
python gen_judge.py blind --out "$WORK/judge"      # petición y respuesta, sin el modelo
#    verdicts.json lo escriben los dos correctores (paso manual; criterios en gen_judge.py)
python gen_judge.py score "$WORK/judge/verdicts.json"
python gen_report.py --humaneval $HE

# Para usar la tabla (solo con un GGUF pasado antes por ple_swap.py)
$BIN/llama-server -m "$V3" --ple "$WORK/ple-35b-q8_0.gguf"
```

Ningún GGUF se guarda en el repositorio; se reconstruyen con esos pasos.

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
| `build_gguf.py` | Monta el GGUF podado leyendo las piezas desde Hugging Face |
| `gen_eval.py`, `gen_report.py` | Generación real (batería, datos, libres, HumanEval) y sus tablas |
| `build_ple.py`, `ple_swap.py` | Tabla PLE completa como GGUF aparte, y constantes de hash del modelo que la usa |
| `gen_langs.py`, `gen_judge.py` | Peticiones ES/EN y su corrección a ciegas |
