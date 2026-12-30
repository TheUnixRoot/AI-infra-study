# Pre-registro E0a · Mecanismo de la norma del estado en híbridos GDN/GDP (CPU FP32, 0 €)

- **Estado:** borrador para congelar. Lab `B3.11` de `AI-infra-study`. Se congela con un commit y el tag `e0a-prereg`
  **antes** de generar cualquier dato real; `run.sh --run` y `--analyze` se niegan sin el tag o si los ficheros congelados
  difieren de él.
- **Ficheros congelados** (carpeta `b3_11_e0a_state_mechanism/`):
  - este documento;
  - `e0a_analyze.py`, con los umbrales en las constantes de cabecera;
  - `e0a_math.py`, `e0a_tasks.py`, `e0a_run.py` y `fetch_natural.py` (medición y entradas);
  - `tests/test_b3_11_e0a_analyze.py` y `tests/test_b3_11_e0a_math.py`.

  Sus SHA-256, el commit de cada checkpoint en HF y `pip freeze` se anotan en `STATE.md`.
- **Desviaciones:** solo en `DEVIATIONS.md`, con fecha, motivo y si se decidieron antes o después de ver datos.

## 1. Qué decide E0a (y qué no)

E0a **no mide exactitud** y no decide si `gdp_v2` pierde contra `gdn`: con n ≤ 3 por celda no hay potencia para eso, y lo hará E0b
a 32K con n = 200 emparejado. E0a decide tres cosas:

1. ¿Se reproduce en local (≤ 24K) el crecimiento de $\|S\|_F$ con relleno repetitivo?
2. ¿Qué mecanismo es compatible con él (M1–M5)?
3. ¿El redondeo BF16 del estado pierde más información cuando la norma es alta (S)?

Con eso se fijan los brazos de E0b. Los brazos que no tengan apoyo no se pagan.

## 2. Modelos

Los dos publicados se cargan de Hugging Face con `trust_remote_code` (el código del repo, no el de este lab). La revisión
(commit de HF) y el SHA-256 de cada `safetensors` van a `STATE.md`.

| Id | Checkpoint | Papel |
| :-- | :-- | :-- |
| `gdn` | `Theunixroot/Qwen3-0.6B-Base-GatedDeltaNet-Hybrid-3to1@ec4d2b6c` | referencia (sin $k_2$) |
| `gdp_v1` | `Theunixroot/Qwen3-0.6B-Base-GatedDeltaProduct-Hybrid-3to1-v2@v1` (tag `v1` → `f27da259`; `tanda3a`, $\beta \le 2$) | **control positivo**: es la versión que falla a 32K (5/30 frente a 21/30 de `gdn`, Fisher p = 0,0001) |
| `gdp_v2` | mismo repo `@v2` (tag `v2` → `b0fe6cfe`; $\beta \le 1{,}5$) | objeto de estudio: la corrección (19/30) |

`gdp_v1` es el control positivo **porque** falla: si los instrumentos no ven nada en `v1`, tampoco se puede creer un nulo en
`v2`. Cada checkpoint se carga con el código de su propia revisión (`code_revision`); `--validate` comprueba la
`beta_scale` efectiva (2,0 en `v1`, 1,5 en `v2`) para que no se crucen. `v1` → `v2` cambió tres cosas a la vez (escala de
$\beta$, LR de `b_proj` y dtype de la caché), así que el rescate por sí solo no dice cuál de las tres arregló el fallo.

**Cómputo: CPU FP32 con los pesos BF16 publicados subidos a FP32** (exactos), `RETENTION_GDP_BACKEND=pytorch` y
`RETENTION_GDN_BACKEND=pytorch` (ruta por bloques en PyTorch puro, sin `fla` ni Triton). No se usa la GTX 1050: con los pesos
exactos (≈ 2,4 GB en FP32) no cabe en 2 GB y los benchmarks de 2 GB usaban INT4 g128, que confundiría la medición. Precedente:
la forense de `v1` a 32K ya se hizo en CPU FP32 (`forensics_32k_v1.json`).

## 3. Entradas

- **Desviación declarada:** el generador de las tandas (`eval_suite.py`) no está publicado. `e0a_tasks.py` reconstruye la
  plantilla estándar de passkey (Mohtashami y Jaggi, 2023, arXiv:2305.16300) con clave de 5 cifras, el formato que muestran
  los artefactos. Por eso los márgenes de E0a no se comparan con los aciertos de las tandas.
- **Relleno R (repetitivo):** frase periódica de la plantilla, con la clave en `d = 0.0`.
- **Relleno N (natural):** un tramo de la partición `test` de WikiText-103 *raw* (`Salesforce/wikitext@b08601e0`,
  `wikitext-103-raw-v1/test-00000-of-00001.parquet`, SHA-256 `5f1bea06…`), elegido por semilla, con la clave en `d = 0.0`.
  `fetch_natural.py` lo descarga, comprueba el SHA-256 y deshace los separadores ` @-@ `, ` @,@ ` y ` @.@ `. Licencia
  CC BY-SA (ver README); el texto no se versiona.
- **Prefijos:** 4K y 16K se leen como prefijos de la secuencia de 24K (mismo contexto, misma clave); solo la de 24K lleva
  pregunta y respuesta.
- **Longitudes:** 4K, 16K y 24K (se mantienen aunque en CPU no haya OOM, para que E0b use la misma rejilla).
  - El mecanismo M2 depende del **número de repeticiones**, no de la longitud: 4K de relleno ya son cientos de periodos.
  - Las tres longitudes separan una meseta (M2) de un crecimiento sostenido (M3).
- **Secuencias:** 3 por celda (modelo × relleno × longitud). Semillas de clave 0, 1 y 2. La unidad estadística del análisis de
  mecanismo es la **cabeza**, no la secuencia; las secuencias solo promedian ruido.

## 4. Validez previa (si falla algo, no se analiza)

`./run.sh --validate` escribe `artifacts/e0a_validity.json`; `./run.sh --run` se niega si no tiene `ok = true`.

1. **Paridad de implementación**, por modelo, en 1024 tokens:
   - logits por tramos de 64 con caché frente a una sola pasada: `max_abs_diff < 1e-3`;
   - logits token a token (camino de decodificación, primeros 96 tokens) frente a una sola pasada: `max_abs_diff < 1e-3`;
   - la repetición FP32 de `e0a_math.delta_chunk` con las entradas capturadas reproduce el estado del modelo en todas las
     capas lineales: error relativo `< 1e-4` (valida que los *hooks* ven las entradas reales).
2. **PPL a 1K:** se registra, pero **no** se compara con las tandas: su conjunto de eval no está publicado (desviación
   declarada). Solo se exige que sea finita.
3. **Ningún NaN ni Inf.** El analizador devuelve `INVALID_INPUT` si falta alguna celda.
4. Los *hooks* en modo medición no cambian las salidas (`max_abs_diff == 0`, test `test_hooks_do_not_change_logits`).

## 5. Mediciones (todas en FP32; formato del registro en §8)

Por modelo × relleno × longitud × secuencia × capa recurrente × cabeza:

| Campo | Definición |
| :-- | :-- |
| `norm_trace` | $\|S\|_F$ en **cada frontera de tramo de 512 tokens** (la misma rejilla se usará en E0b). Las pruebas de meseta y R/N usan la **mediana del último 25 % de la traza** (`late_norm`); el máximo solo se informa: el máximo de más muestras crece aunque el proceso sea estacionario (sesgo de valor extremo) |
| `max_A2` | $\max_t \|A_t\|_2$ calculada analíticamente con las $k_j$, $\beta_j$ y $\alpha_t$ **reales** (restricción al plano $\mathrm{span}(k_1,k_2)$ vía QR de $[k_1\,k_2]$, más $\alpha_t$ en el complemento) |
| `cos12_median` | mediana sobre tokens de $\lvert\cos(k_1,k_2)\rvert$ (solo GDP) |
| `alpha_mean`, `v_norm_mean` | medias sobre tokens de $\alpha_t$ y $\|v_t\|$ |
| `frac_beta_gt_1_9` | fracción de tokens con algún $\beta_j > 1{,}9$ (M5) |
| `delta_bf16` | solo a 24K: $\|S^{\mathrm{bf16}}-S^{\mathrm{fp32}}\|_F/\|S^{\mathrm{fp32}}\|_F$ al final, por **repetición local** de la recurrencia de esa capa con **las mismas entradas FP32** (aísla la capa de los cambios aguas arriba) |

Además, a 24K, el **margen de respuesta** de cada modelo, relleno y precisión (`fp32` o `bf16emu`): la suma de log-probs de los
tokens de la clave con *teacher forcing*. En `bf16emu` la recurrencia BF16 emulada **sustituye** a la real en todas las capas
lineales (pasada aparte, `--margins-bf16`). Es solo descriptivo: con 3 secuencias no se contrasta.

**Emulación de BF16** (Pascal no tiene BF16 nativo y aquí no hay `fla`):
- redondeo **al par más cercano** (RNE), no truncamiento: `S.to(torch.bfloat16).to(torch.float32)` o el truco de bits equivalente;
- se aplica **en los mismos puntos donde redondea el camino de las tandas en H100**, leídos en el código publicado:
  - *Entradas* (`modeling_brumby.py` del repo `v2`, L678–682): con `proj_dtype == bf16`, `q`, `k`, `v` y $\beta$ pasan a BF16
    tras normalizar `q` y `k` en FP32; $\log\alpha$ sigue en FP32.
  - *Núcleo* (`fla-core 0.6.1`, `ops/gated_delta_product/chunk_fwd_h.py`): el estado se acumula en
    FP32 dentro y entre bloques de 64 (L77, L187); para la lectura delta $v - w\,S$ el estado se lee en BF16 (L150) y
    `v_new` se guarda en BF16 (L184); el `h` por bloque que leen las salidas se guarda en `k.dtype` = BF16 (L131, L241);
    `w` y `u` de la forma WY se guardan en BF16. El estado final sale en FP32 (L242).
  - *Caché entre llamadas:* `v2` guarda el estado en FP32 (`state_dtype=torch.float32`,
    `check_gdp_kernel_v2_hybrid.json`: `cache_state_dtype torch.float32`). `v1` (pre-v2) lo guardaba en BF16 (según la
    documentación de las tandas; su código no está publicado). En la medición de E0a la caché es siempre FP32: `delta_bf16`
    emula el núcleo, no la caché de `v1`.

  *Punto de redondeo verificado:* **entradas `k`, `v`, $\beta$ en BF16 + lectura del estado en BF16 por bloque de 64 + `w`, `u`,
  `v_new` en BF16, con acumulación FP32** (`e0a_math.delta_chunk(bf16=True)`). La repetición por bloques se valida contra el
  oráculo token a token en FP64 (`test_delta_chunk_fp32_equals_reference`).
- Con RNE, una escritura se pierde entera si es menor que media ulp, entre el 0,2 % y el 0,39 % del valor de la entrada.

## 6. Hipótesis y reglas de decisión (implementadas en `e0a_analyze.py`)

Análisis principal, por modelo GDP: regresión entre cabezas de

$$y = \log\frac{\max\|S\|_{R,24K}}{\max\|S\|_{N,24K}}$$

sobre las variables estandarizadas $\log(1/\sin\theta_R)$, $\log(1/(1-\bar\alpha_R))$, $\log\|v\|_R$ y $\mathrm{frac}(\beta>1{,}9)$, con
IC 95 % por bootstrap de cabezas (2000 remuestreos, semilla 0) y la Spearman de cada variable. «Apoyo de la variable *j*»
significa: límite inferior del IC > 0 **y** Spearman ≥ 0,40.

| Id | Hipótesis | Se considera apoyada si |
| :-- | :-- | :-- |
| **A** | La anomalía de norma se reproduce a ≤ 24K | mediana del cociente R/N en `gdp_v2` ≥ 1,5 **y** ≥ 1,25 veces la de `gdn` |
| **M1** | Transición expansiva (claves no unitarias) | ≥ 5 % de las cabezas con `max_A2` > 1,001 |
| **M2** | Mal condicionamiento bajo repetición | cociente R/N ≥ 1,5, **meseta** (mediana de la norma a 24K entre la de 16K ≤ 1,10) y apoyo de $\log(1/\sin\theta)$ |
| **M3** | Puerta $\alpha\to1$ sin olvido | crecimiento (≥ 1,20 entre 16K y 24K) y apoyo de $\log(1/(1-\bar\alpha))$ |
| **M4** | Escala de $v$ | apoyo de $\log\|v\|$ |
| **M5** | $\beta\approx2$: autovalor ≈ −1, marginalmente estable (solo debería salir en `v1`) | mediana de la fracción con $\beta>1{,}9$ ≥ 0,10 y apoyo de esa variable |
| **S** | El redondeo BF16 pierde más con norma alta | mediana de las diferencias $\delta_R-\delta_N$ por cabeza con IC 95 % > 0 **y** Spearman($\delta_R$, norma R) ≥ 0,40 |

Las hipótesis no son excluyentes: se reportan todas.

**Lectura obligatoria del control positivo:** si `gdp_v1` apoya M5 y no M2, su colapso **no** valida la cadena «condicionamiento →
norma → BF16». Solo valida el banco de medida y, en su caso, S.

## 7. Qué pasa a E0b (decisión automática, en `E0b_arms`)

| Resultado de E0a | Brazos de E0b (H100, n = 200 emparejado a 32K, R y N) |
| :-- | :-- |
| Siempre | Exactitud con estado FP32: `gdn`, `gdp_v1`, `gdp_v2` |
| S apoyada en v1 o v2 | Estado BF16 nativo frente a FP32 en los tres modelos |
| M2 apoyada en v1 o v2 | Límite de norma al p99 con relleno N y repetición con $k_2$ ortogonalizada (v1, v2) |
| M1 apoyada | Auditar la normalización de las claves en el código **antes** de E0b (posible bug) |
| A no apoyada | E0b mide solo exactitud y registra la norma; `delta-micro-lab` sigue congelado |

**Condiciones que E0b debe pre-registrar** (fuera del alcance de E0a, se anotan para no olvidarlas):
- **McNemar exacto** sobre los pares discordantes (mismos prompts para los tres modelos), no Fisher.
- **Equivalencia TOST con margen ±7 pp.** «No significativo» no equivale a «`gdp_v2` no pierde»: para cerrar la anomalía hace
  falta un IC 90 % dentro de ±7 pp.
- **Holm** sobre las comparaciones principales.
- La misma rejilla de norma de 512 tokens.
- El mismo punto de redondeo BF16 que en la tanda real.
- Tope de gasto 3 €, preflight y OK explícito del PI (`LECCIONES_GPU_DE_PAGO.md`).

## 8. Formato de datos

- **`e0a_heads.jsonl`:** una línea por modelo × relleno × longitud × secuencia × capa × cabeza:

  ```json
  {"model": "gdp_v2", "filler": "R", "length": 24576, "seq": 0, "layer": 4, "head": 7,
   "norm_trace": [12.1, 30.5, ...], "max_A2": 0.9998, "cos12_median": 0.93,
   "alpha_mean": 0.987, "v_norm_mean": 3.2, "frac_beta_gt_1_9": 0.0, "delta_bf16": 0.011}
  ```

  `cos12_median` vale `null` en `gdn`. `delta_bf16` vale `null` en las longitudes distintas de 24K.
- **`e0a_margins.jsonl`:** `{"model", "filler", "seq", "precision": "fp32"|"bf16emu", "margin", "first_token_hit"}`.

Para analizar:

```bash
./run.sh --analyze   # = python e0a_analyze.py --heads artifacts/e0a_heads.jsonl --margins artifacts/e0a_margins.jsonl --out artifacts/e0a_verdict.json
```

## 9. Coste y tiempo (CPU, 0 €)

Gracias a los prefijos, cada secuencia es **una** pasada de 24K: 3 modelos × 2 rellenos × 3 secuencias = 18 pasadas, más la
repetición BF16 local de cada capa. La forense de `v1` midió 888 s de prefill a 32K en CPU FP32; a 24K serían unos 11 min por
pasada, **≈ 3,5–4,5 h** con los *hooks*, más ≈ 3,5 h si se añade `--margins-bf16`. La primera secuencia fija la cifra real
(`STATE.md`). El runner escribe cada secuencia completa con `fsync` y se reanuda saltando las hechas.

## 10. Lo que E0a no puede concluir

- Nada sobre la exactitud a 32K.
- Nada sobre la causalidad de la norma: eso lo da la intervención de E0b.
- Nada sobre la PPL de `gdp_100_v2`. Esa diferencia (−2,92) viene de 8 secuencias held-out y una semilla por brazo, con más
  parámetros (+9,9 %; el informe anterior decía +7,4 %, y hay que conciliarlo). Su test directo es un `gdn_100` con los mismos
  parámetros a 0,6B, y mejor con una segunda semilla de `gdn` para medir el ruido. Eso es gasto aparte, después de E0b.
