# B3.11 · E0a: mecanismo de la norma del estado en los híbridos GDN/GDP (CPU FP32, 0 €)

Continuación del cierre de la [Fase 1 de atención lineal](../artifacts/power_retention_gdp/README.md). En `gdp_v2`, $\|S\|_F$
crece con el relleno repetitivo del passkey (`570 → 1304` de 2K a 32K, solo en `d = 0.0`) y no con el de NIAH. E0a pregunta
**por qué**, sin medir exactitud: qué mecanismo (M1–M5) es compatible con ese crecimiento y si el redondeo BF16 del núcleo
pierde más información cuando la norma es alta (S). Con eso se fijan los brazos del experimento de pago E0b.

Diseño, hipótesis y umbrales: [`PREREGISTRATION_E0a.md`](PREREGISTRATION_E0a.md). **No se genera ningún dato real antes de
congelarlo con el tag `e0a-prereg`**; `run.sh --run` y `--analyze` lo comprueban.

| Fichero | Qué hace |
| :-- | :-- |
| `e0a_math.py` | RNE a BF16 por bits, $\|A_t\|_2$ exacta (QR en $\mathrm{span}(k_1,k_2)$), recurrencia delta por bloques en FP32 o con los puntos de redondeo de `fla-core 0.6.1`, acumuladores por cabeza |
| `fetch_natural.py` | Descarga la partición `test` de WikiText-103 en una revisión fija y construye el texto del relleno N |
| `e0a_tasks.py` | Prompts de passkey con relleno R (periódico) o N (texto natural), clave en `d = 0.0` |
| `e0a_run.py` | Carga los checkpoints de HF en CPU FP32, envuelve `gdp_forward`/`gdn_forward`, mide por tramos de 512 y escribe JSONL reanudable |
| `e0a_analyze.py` | Análisis congelado (M1–M5, S, brazos de E0b), solo `numpy` |
| `e0a_analyze_guarded.py` | El mismo análisis sin las cabezas con norma 0 tras el redondeo de E0a, con sensibilidad (desviación en `DEVIATIONS.md`) |
| `e0a32_analyze.py` | Análisis congelado de E0a-32K (H1, H1b, H2, control C), solo `numpy` |
| `e0c_analyze.py` | Análisis congelado de E0c (control C' a media profundidad, generalidad H1g, daño H3), solo `numpy` |
| `run.sh` | `--smoke-test` · E0a: `--validate` `--run` `--analyze` `--analyze-guarded` · E0a-32K: `--validate32` `--run32` `--analyze32` · E0c: `--validatec` `--runc` `--analyzec` |

## Orden de trabajo

```bash
./run.sh --smoke-test                       # pruebas offline (sintéticas), < 30 s
python fetch_natural.py --out D:/e0a/wikitext103_test.txt   # texto del relleno N (fuera del repo)
./run.sh --validate --natural-text D:/e0a/wikitext103_test.txt   # §4 -> artifacts/e0a_validity.json
# rellenar STATE.md (SHA-256, revisiones de HF, pip freeze), commit y: git tag e0a-prereg
./run.sh --run --natural-text D:/e0a/wikitext103_test.txt [--margins-bf16]
./run.sh --analyze                          # -> artifacts/e0a_verdict.json
```

- **Entorno:** Python 3.10+, `torch` (vale la versión CPU), `transformers` 5.x, `numpy`, `huggingface_hub`. No hace falta
  `fla` ni Triton: `run.sh` fija `RETENTION_GDP_BACKEND=pytorch` y `RETENTION_GDN_BACKEND=pytorch`, y `e0a_run.py` registra
  un módulo `fla` vacío solo para pasar la comprobación de imports de `transformers` (si algo lo usara, fallaría). En
  Windows, `HF_HOME`, `TMP` y `TEMP` en `D:`.
- **Tokenizador:** los checkpoints no lo traen; se usa el de `Qwen/Qwen3-0.6B-Base` (`--tokenizer`).
- **Revisión fija:** `trust_remote_code` ejecuta el código del repo de HF. Para congelar, pasa la ruta local del *snapshot*
  (`--ckpt-gdn`, `--ckpt-gdp-v2`) y anota su commit en `STATE.md`.
- **Checkpoints:** por defecto `gdn` en un commit fijo y `gdp_v1`/`gdp_v2` en los tags `v1`/`v2` del repo de v2 (formato
  `repo@revisión`; también vale una ruta local). `v1` es la versión que falla a 32K: es el control positivo.
- **Licencia de WikiText:** la ficha de `Salesforce/wikitext` declara `cc-by-sa-3.0` y `gfdl` en sus metadatos y enlaza
  CC BY-SA 4.0 en el texto; el origen es Wikipedia (Merity et al., 2016, arXiv:1609.07843). Aquí solo se lee en local: el
  repo no guarda el texto ni fragmentos (los artefactos son normas y márgenes) y se cita la fuente, así que no hay material
  adaptado que redistribuir. Si algún día se publican los prompts, irían con atribución y bajo CC BY-SA.
- **La GTX 1050 no se usa:** los pesos exactos en FP32 no caben en 2 GB y los INT4 de los benchmarks de 2 GB confundirían la
  medición.

## Estado y resultados

✅ **E0a, E0a-32K y E0c completados; línea de mecanismo cerrada** (CPU FP32, 0 €, Windows con 4 hilos; E0a 18 pasadas de 24K, E0a-32K 30 pasadas de 32K en
5 h 17 min). Veredictos: [`artifacts/e0a_verdict.json`](artifacts/e0a_verdict.json) (análisis guardado, `robust: true`) y
[`artifacts/e0a32/e0a32_verdict.json`](artifacts/e0a32/e0a32_verdict.json). Ambos se recalcularon desde los JSONL en otra
máquina con el mismo resultado (E0a con diferencias de `1e-16` por BLAS; E0a-32K idéntico).

**E0a (semillas 0–2, ≤ 24K): ningún mecanismo pre-registrado en la cabeza típica.**

| Hipótesis | Resultado |
| :-- | :-- |
| M1 transición expansiva | ❌ $\max_t\|A_t\|_2 = 1{,}000001$ con las claves reales: nunca expande |
| M2–M5 (mal condicionamiento, $\alpha \to 1$, escala de $v$, $\beta \approx 2$) | ❌ en `gdp_v1` y `gdp_v2`; R/N de la cabeza mediana `1,02` en `gdp_v2` |
| S (BF16 pierde más con norma alta) | ❌ y al revés: en `gdp_v2` el error relativo baja con la norma (Spearman `−0,67`) |
| Control positivo `gdp_v1` | sin señal hasta 24K |

El registro redondeaba la norma a 5 decimales absolutos y 16 cabezas quedaron en 0: el análisis las excluye y es robusto
(`DEVIATIONS.md`). Un descriptivo no pre-registrado, el máximo por capa con relleno R frente a N, dio `1,17` en `gdp_v2`
frente a `0,42` (`gdn`) y `0,39` (`gdp_v1`): esa fue la hipótesis de E0a-32K.

**E0a-32K (semillas 3–7, 16K/24K/32K, pre-registro propio):**

| Regla | Resultado |
| :-- | :-- |
| **H1** (32K): $\mathrm{LN}_{\max}$ R/N de `gdp_v2` > 1 en 5/5 semillas y ≥ 2× los otros | ✅ `1,69–2,07` (mediana `1,83`) frente a `0,72` (`gdn`) y `0,68` (`gdp_v1`): **`2,55×`** |
| H1 réplica (24K) y 16K | ✅ `2,25×` y `2,22×` |
| **H1b** concentración | ✅ la cabeza mediana sigue en `1,02`; el máximo con R cae siempre en la **capa 25** de `gdp_v2` |
| **H2** crecimiento 24K → 32K | ❌ `gdp_v2` `1,115`, pero `gdn` crece más (`1,24`) |
| **C** control positivo (margen R de `gdp_v1` cae ≥ 1 nat) | ❌ cae `0,19` nat; `gdp_v1` acierta el primer token 5/5 a 32K con R y con N |

- **Lectura:** con relleno repetitivo, `gdp_v2` acumula en una sola capa (la 25) una norma de estado que supera a la del
  texto natural; `gdn` y `gdp_v1` hacen lo contrario. Es robusto frente a 5 textos naturales distintos. **No** hay pruebas
  de que perjudique: `gdp_v2` acierta 5/5 a 32K en las dos condiciones (su margen R es el más bajo, `−3,5` frente a
  `−2,5` y `−1,7`, solo descriptivo). Quien falla aquí a 32K es `gdn` con texto natural (2/5).
- **Limitaciones:** (1) **el relleno R es una única frase periódica**: las «semillas» solo cambian la clave y las cinco
  secuencias R son casi idénticas (variación entre semillas `0,2–0,5 %` frente a `8–13 %` en N). La réplica es real en N,
  pero el lado R es un solo texto, y no se ha probado otra repetición. (2) La clave solo está en `d = 0.0`, y el control
  positivo no falla en este montaje: el fallo de `gdp_v1` en las tandas (passkey `20 %`, NIAH `13 %` a 32K) no se reproduce,
  así que el vínculo entre esta huella y los fallos de las tandas queda sin establecer. (3) La correlación exploratoria entre
  norma y margen en `gdp_v2` (Spearman `−0,67`, 15 celdas) se confunde con la longitud: el margen cae con la longitud en
  todos los modelos.

**E0c (semillas 8–9, 32K, aguja en `d = 0.25` y `0.5`, rellenos R1/R2/R3/N, 16 prompts emparejados por modelo):**

| Regla | Resultado |
| :-- | :-- |
| **C'** control positivo (`gdp_v1` − `gdn` ≤ −1 nat y por debajo en ≥ 12/16) | ❌ mediana `+0,60` nat; `gdp_v1` por debajo en 6/16 |
| **H1g** huella con otras repeticiones (≥ 2 de 3 textos) | ✅ R1 `3,07×`, R2 `2,82×`; R3 ❌ (`1,03×`: `gdp_v1` también sube, en la capa 17) |
| Localización (descriptivo) | la capa 25 es el máximo en **12/12** celdas R de `gdp_v2`, con los tres textos |
| **H3** daño (`gdp_v2` − `gdn` con R ≤ −1 nat y ≥ 1 nat peor que con N) | ❌ `−0,86` con R frente a `+1,64` con N |

- **Por qué C' no puede decidir:** el montaje tiene suelo y techo. Con texto natural a media profundidad **ningún**
  modelo encuentra la clave (0/4 cada uno, márgenes de `−3` a `−13`) y con R1 y R2 aciertan los tres (4/4). Solo R3
  discrimina, y ahí `gdp_v1` es el peor (0/4, mediana `−7,4` frente a `−3,7` en `gdn`), justo donde tiene su propio pico
  de norma en la capa 17. Es el patrón del control, pero en un solo texto y visto después: exploratorio. La plantilla
  reconstruida no reproduce la tarea de las tandas, donde `gdn` acertaba `73 %` a 32K.
- **Decisión (pre-registrada):** sin C', **se cierra la línea de mecanismo**. Queda establecido que la huella de `gdp_v2`
  es real, general entre frases periódicas y siempre en la capa 25, y que no se ha podido asociar a ningún daño. E0b no se
  lanza para el mecanismo.

## Cómo se ejecutó E0a-32K (CPU, 0 €)

Pre-registro: [`PREREGISTRATION_E0a32.md`](PREREGISTRATION_E0a32.md). Contrasta con semillas nuevas (3–7) y a 32K la huella
descriptiva de E0a (en `gdp_v2` el máximo por capa de $\|S\|$ con relleno repetitivo supera al del natural) y comprueba si
el control positivo `gdp_v1` falla a 32K. El runner registra ahora la norma en cifras significativas y el margen en cada
longitud.

```bash
# congelar: commit + git tag e0a32-prereg; luego
./run.sh --validate32 --natural-text D:/e0a/wikitext103_test.txt
./run.sh --run32      --natural-text D:/e0a/wikitext103_test.txt     # ≈ 5–7 h
./run.sh --analyze32                                               # -> artifacts/e0a32/e0a32_verdict.json
```

## Cómo se ejecutó E0c (CPU, 0 €)

Pre-registro: [`PREREGISTRATION_E0c.md`](PREREGISTRATION_E0c.md) (tag `e0c-prereg`). 48 pasadas de 32K en `8 h 20 min`.

```bash
./run.sh --validatec --natural-text D:/e0a/wikitext103_test.txt
./run.sh --runc      --natural-text D:/e0a/wikitext103_test.txt
./run.sh --analyzec                                             # -> artifacts/e0c/e0c_verdict.json
```
