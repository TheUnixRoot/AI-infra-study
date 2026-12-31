# Pre-registro E0a-32K · ¿Huella de norma concentrada en `gdp_v2` y fallo visible del control a 32K? (CPU FP32, 0 €)

- **Estado:** borrador para congelar. Se congela con un commit y el tag `e0a32-prereg` **antes** de medir. `run.sh --validate32`,
  `--run32` y `--analyze32` se niegan sin el tag o si los ficheros congelados difieren de él.
- **Ficheros congelados** (carpeta `b3_11_e0a_state_mechanism/`): este documento, `e0a32_analyze.py`, `e0a_run.py`,
  `e0a_math.py`, `e0a_tasks.py` y `fetch_natural.py`; y `tests/test_b3_11_e0a32_analyze.py` y `tests/test_b3_11_e0a32_runner.py`.
  Sus SHA-256 (del blob de git, en LF) van a `STATE_E0a32.md`.
- **Desviaciones:** en `DEVIATIONS.md`, con la etiqueta `E0a-32K`, fecha, motivo y si se decidieron antes o después de ver
  datos.

## 0. De dónde sale y qué no se puede reutilizar

Este pre-registro se escribe **después** de ver E0a (semillas 0, 1 y 2, hasta 24K; `artifacts/e0a_verdict.json`). E0a
descartó M1 (la transición nunca expande: $\max\|A_t\|_2 = 1{,}000001$), S y M2–M5 en la cabeza mediana, y su control
positivo `gdp_v1` no mostró nada hasta 24K. En un estadístico **descriptivo, no pre-registrado** apareció una huella: el
máximo por capa de $\|S\|$ a 24K, cociente relleno repetitivo / natural, fue `0,42` en `gdn`, `0,39` en `gdp_v1` y `1,17`
en `gdp_v2`, mientras la cabeza mediana de `gdp_v2` daba `1,02`. Esa huella es la **hipótesis** de E0a-32K, no un
resultado: por eso se contrasta con **semillas nuevas (3 a 7)** y se extiende a 32K, donde `gdp_v1` sí falla en las tandas.

## 1. Qué decide E0a-32K (y qué no)

1. **H1:** ¿la huella de `gdp_v2` (máximo por capa con R por encima de N, y muy por encima del de los otros dos modelos)
   se confirma a 32K con semillas nuevas? A 24K se informa como replicación con la misma regla.
2. **H1b:** si H1 se cumple, ¿está concentrada en pocas cabezas (la cabeza mediana no se mueve)?
3. **H2:** ¿ese máximo sigue creciendo de 24K a 32K en `gdp_v2` más que en `gdn`?
4. **C (control positivo):** ¿el margen de respuesta de `gdp_v1` con relleno R cae de 24K a 32K, como su colapso en las tandas?

No mide exactitud (n = 5 por celda) ni causalidad: la intervención sobre la norma es un brazo de E0b.

## 2. Modelos

Los mismos checkpoints y revisiones de E0a (`STATE.md`): `gdn` en `ec4d2b6c`, `gdp_v1` en el tag `v1` (`8f627e5f`) y
`gdp_v2` en el tag `v2` (`97ffa232`) del repo de v2. CPU FP32 con los pesos BF16 publicados subidos a FP32, backends
`pytorch`, mismo tokenizador (`Qwen/Qwen3-0.6B-Base`).

## 3. Entradas

- Mismos generadores que E0a (`e0a_tasks.py`): R = frase periódica; N = tramo de WikiText-103 `test`
  (`Salesforce/wikitext@b08601e0`, texto con SHA-256 `3dbe1b6a…`, `fetch_natural.py`). Clave en `d = 0.0`.
- **Semillas 3, 4, 5, 6 y 7** (5 por celda), disjuntas de las de E0a. R y N de la misma semilla comparten clave.
- **Longitudes 16K, 24K y 32K**, como prefijos de la secuencia de 32K (mismo contexto, misma clave).
- Celdas: 3 modelos × 2 rellenos × 5 semillas = 30 pasadas de 32K.

## 4. Validez previa (si falla algo, no se analiza)

1. `./run.sh --validate32 --natural-text <txt>` con el runner congelado: las mismas pruebas que la §4 de E0a (tramos de 64 y
   token a token frente a una pasada `< 1e-3`, repetición FP32 frente al estado `< 1e-4`, `beta_scale` 2,0 / 1,5) en
   `artifacts/e0a32/e0a_validity.json`. `--run32` se niega sin `ok = true`.
2. El analizador devuelve `INVALID_INPUT` si falta alguna celda o algún margen, si el conjunto de cabezas cambia entre
   celdas de un modelo o si hay un valor no finito.

## 5. Mediciones

- `norm_trace`: $\|S_h\|_F$ por cabeza en cada frontera de 512 tokens, **redondeado a 7 cifras significativas** (E0a usaba
  5 decimales absolutos y dejaba en 0 normas `< 5e-6`; ver `DEVIATIONS.md`).
- **Norma de capa exacta** en cada frontera: $\sqrt{\sum_h \|S_h\|_F^2}$ (las cabezas comparten rejilla). Su valor «tardío»
  es la mediana del último 25 % de fronteras, y $\mathrm{LN}_{\max}$ es el máximo sobre las 21 capas lineales. Es la versión
  exacta del descriptivo de E0a, que sumaba los máximos de cada cabeza.
- **Margen** (suma de log-probs de la clave con *teacher forcing*, FP32) a **16K, 24K y 32K**. A 16K y 24K se calcula sobre
  una **copia** de la caché, para que la pregunta no altere el estado de la pasada principal (test
  `test_intermediate_margin_matches_fresh_prefix_and_feeds_analyzer`). También el acierto del primer token.
- `max_A2`, `cos12_median`, `alpha_mean`, `v_norm_mean` y `frac_beta_gt_1_9` se siguen registrando (solo descriptivos).
- **Sin** repetición BF16 (`delta_bf16`): S quedó descartado en E0a y la repetición cuesta tiempo.

## 6. Hipótesis y reglas de decisión (`e0a32_analyze.py`)

Para cada semilla $s$: $\rho_{m,L,s} = \mathrm{LN}_{\max}(m, R, L, s) / \mathrm{LN}_{\max}(m, N, L, s)$.

| Id | Regla (todas a la vez) | Por qué |
| :-- | :-- | :-- |
| **H1** (32K) | $\rho_{v2,32K,s} > 1$ en **las 5 semillas** (signo, $p = 1/32$) **y** $\mathrm{med}_s\,\rho_{v2} \ge 2 \times \max(\mathrm{med}\,\rho_{gdn}, \mathrm{med}\,\rho_{v1})$ | En E0a fue `2,8×`; el umbral de `2×` deja margen a la regresión a la media |
| H1 réplica (24K) | la misma regla a 24K | replica la huella de E0a con semillas nuevas |
| **H1b** | H1 **y** la mediana sobre semillas de la mediana por cabeza de R/N en `gdp_v2` a 32K `< 1,10` | el efecto está en pocas cabezas, no en la típica |
| **H2** | mediana de $\mathrm{LN}_{\max}(R)$ 32K/24K en `gdp_v2` $\ge 1{,}10$ **y** mayor que la de `gdn` | crecimiento que no comparte la referencia |
| **C** | mediana de la caída del margen R de `gdp_v1` de 24K a 32K $\le -1$ nat **y** al menos $0{,}5$ nat peor que la de `gdn` | el control positivo falla donde debe |

Exploratorios (se informan, no deciden): E1, Spearman dentro de `gdp_v2` con R entre $\mathrm{LN}_{\max}$ y el margen en
las 15 celdas (semilla × longitud, no independientes); E2, en qué capa cae $\mathrm{LN}_{\max}$ a 32K por modelo y relleno;
aciertos del primer token y márgenes medianos por celda; cabezas con norma 0 excluidas de H1b (se cuentan).

## 7. Interpretación conjunta y brazos de E0b (automático, `E0b_arms`)

| Resultado | Lectura | Brazos de E0b |
| :-- | :-- | :-- |
| H1 y C | la huella de `gdp_v2` es real a 32K y el montaje ve el fallo de `gdp_v1` | exactitud `n = 200` a 32K **+** intervención: tope de norma (p99 de N) en las capas de E2 de `gdp_v2`, midiendo margen y acierto |
| H1 sin C | huella real, pero el montaje no reproduce el fallo de `gdp_v1` con la clave en `d = 0.0` | lo mismo, con la intervención marcada como exploratoria |
| sin H1 | la huella de E0a no se confirma con semillas nuevas | solo exactitud `n = 200` a 32K (el brazo fijo de E0a) |

## 8. Formato de datos

`artifacts/e0a32/e0a_heads.jsonl` con el esquema de la §8 de E0a (más cifras significativas) y
`artifacts/e0a32/e0a_margins.jsonl` con `{"model", "filler", "seq", "length", "precision": "fp32", "margin",
"first_token_hit"}`. Veredicto: `./run.sh --analyze32` → `artifacts/e0a32/e0a32_verdict.json`.

## 9. Coste y tiempo (CPU, 0 €)

E0a midió 411 s (`gdn`), 567 s (`gdp_v1`) y 540 s (`gdp_v2`) por secuencia de 24K, con la repetición BF16. A 32K las
capas lineales crecen de forma lineal y las 7 de softmax algo más, y aquí no hay repetición BF16: **≈ 9–14 min por
secuencia, ≈ 5–7 h** para las 30. La primera secuencia de cada modelo fija la cifra real en `STATE_E0a32.md`.

## 10. Límites

- n = 5 semillas por celda. H1 se apoya en un test de signo (todas las semillas) y en un cociente de medianas; no hay
  potencia para efectos pequeños.
- R y N son textos distintos: el cociente compara rellenos, no aísla la repetición de otras propiedades del texto.
- Solo `d = 0.0`. En la forense de `gdp_v1` los fallos se vieron sobre todo en `d = 0.25` y `0.5`, así que C puede no
  cumplirse aunque el fallo de `gdp_v1` sea real. Por eso «H1 sin C» tiene su propia fila.
- El umbral `2×` y la elección de $\mathrm{LN}_{\max}$ se fijaron conociendo E0a (semillas 0–2); la protección es que E0a-32K
  usa semillas nuevas y una longitud nueva.
- Nada sobre exactitud, ni sobre la causalidad de la norma: eso es E0b.
