# Pre-registro E0a · Mecanismo de la norma del estado en híbridos GDN/GDP (GTX 1050, 0 €)

- **Estado:** borrador para congelar. Se congela con un commit y un tag `e0a-prereg` en el repo donde se ejecute
  (`power-retention-sm61` o `delta-micro-lab`), **antes** de generar cualquier dato.
- **Ficheros congelados:**
  - este documento;
  - `e0a_analyze.py`, con los umbrales en las constantes de cabecera;
  - `test_e0a_analyze.py`.

  Sus SHA-256 se anotan en `STATE.md`.
- **Desviaciones:** solo en `DEVIATIONS.md`, con fecha, motivo y si se decidieron antes o después de ver datos.

## 1. Qué decide E0a (y qué no)

E0a **no mide exactitud** y no decide si `gdp_v2` pierde contra `gdn`: con n ≤ 3 por celda no hay potencia para eso, y lo hará E0b
a 32K con n = 200 emparejado. E0a decide tres cosas:

1. ¿Se reproduce en local (≤ 24K) el crecimiento de $\|S\|_F$ con relleno repetitivo?
2. ¿Qué mecanismo es compatible con él (M1–M5)?
3. ¿El redondeo BF16 del estado pierde más información cuando la norma es alta (S)?

Con eso se fijan los brazos de E0b. Los brazos que no tengan apoyo no se pagan.

## 2. Modelos

Checkpoints de `tanda3b/tanda3c`. La ruta y el SHA-256 de cada `safetensors` van a `STATE.md`.

| Id | Checkpoint | Papel |
| :-- | :-- | :-- |
| `gdn` | `gdn_hybrid_3_1` | referencia (sin $k_2$) |
| `gdp_v1` | `gdp_hybrid_3to1` ($\beta \le 2$) | **control positivo**: su colapso a 32K es real (5/30 frente a 21/30 de `gdn`, Fisher p = 0,0001) |
| `gdp_v2` | `gdp_hybrid_3to1_v2` ($\beta \le 1{,}5$) | objeto de estudio |

## 3. Entradas

- **Relleno R (repetitivo):** el **mismo generador** del passkey de las tandas (semilla 7), con la clave en `d = 0.0`.
- **Relleno N (natural):** el *haystack* del generador NIAH (semilla 11), con la misma clave en `d = 0.0`.
- **Longitudes:** 4K, 16K y 24K. La de 24K queda por debajo del OOM de unos 27,6K.
  - El mecanismo M2 depende del **número de repeticiones**, no de la longitud: 4K de relleno ya son cientos de periodos.
  - Las tres longitudes separan una meseta (M2) de un crecimiento sostenido (M3).
- **Secuencias:** 3 por celda (modelo × relleno × longitud). Semillas de clave 0, 1 y 2. La unidad estadística del análisis de
  mecanismo es la **cabeza**, no la secuencia; las secuencias solo promedian ruido.

## 4. Validez previa (si falla algo, no se analiza)

1. `nvidia-smi`: sin otros procesos por encima de 300 MiB. VRAM pico por debajo del límite de la tarjeta.
2. **Paridad de implementación local:**
   - en un prompt de 512 tokens, la implementación por tramos coincide con la recurrencia token a token, con logits a
     `max_abs_diff < 1e-3`;
   - la PPL de eval a 1K coincide con la registrada en las tandas (±2 %).
3. **Ningún NaN ni Inf.** El analizador devuelve `INVALID_INPUT` si falta alguna celda.

## 5. Mediciones (todas en FP32; formato del registro en §8)

Por modelo × relleno × longitud × secuencia × capa recurrente × cabeza:

| Campo | Definición |
| :-- | :-- |
| `norm_trace` | $\|S\|_F$ en **cada frontera de tramo de 512 tokens** (la misma rejilla se usará en E0b). Es el «máximo en fronteras», no el máximo exacto |
| `max_A2` | $\max_t \|A_t\|_2$ calculada analíticamente con las $k_j$, $\beta_j$ y $\alpha_t$ **reales** (restricción al plano $\mathrm{span}(k_1,k_2)$ vía QR de $[k_1\,k_2]$, más $\alpha_t$ en el complemento) |
| `cos12_median` | mediana sobre tokens de $\lvert\cos(k_1,k_2)\rvert$ (solo GDP) |
| `alpha_mean`, `v_norm_mean` | medias sobre tokens de $\alpha_t$ y $\|v_t\|$ |
| `frac_beta_gt_1_9` | fracción de tokens con algún $\beta_j > 1{,}9$ (M5) |
| `delta_bf16` | solo a 24K: $\|S^{\mathrm{bf16}}-S^{\mathrm{fp32}}\|_F/\|S^{\mathrm{fp32}}\|_F$ al final, por **repetición local** de la recurrencia de esa capa con **las mismas entradas FP32** (aísla la capa de los cambios aguas arriba) |

Además, a 24K, el **margen de respuesta** de cada modelo, relleno y precisión (`fp32` o `bf16emu`): la suma de log-probs de los
4 dígitos correctos con *teacher forcing*. Es solo descriptivo: con 3 secuencias no se contrasta.

**Emulación de BF16** (Pascal no tiene BF16 nativo y aquí no hay `fla`):
- redondeo **al par más cercano** (RNE), no truncamiento: `S.to(torch.bfloat16).to(torch.float32)` o el truco de bits equivalente;
- se aplica al estado **en el mismo punto donde lo redondea el kernel real de la tanda**. Antes de congelar, se lee el código de
  `tanda3a/3b` y se anota aquí cuál es: estado entre tramos de 64, estado por token o entradas.

  *Punto de redondeo verificado:* `____` (rellenar antes de congelar).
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
- **`e0a_margins.jsonl`:** `{"model", "filler", "seq", "precision": "fp32"|"bf16emu", "margin"}`.

Para analizar:

```bash
python e0a_analyze.py --heads artifacts/e0a_heads.jsonl --margins artifacts/e0a_margins.jsonl --out artifacts/e0a_verdict.json
```

## 9. Coste y tiempo (GTX 1050, prefill de unos 395 tok/s)

| Pasada | Contenido | Tiempo |
| :-- | :-- | :-- |
| FP32 | 3 modelos × 2 rellenos × 3 secuencias × (4K + 16K + 24K) | ≈ 1,4 h |
| Margen BF16 emulado | 3 × 2 × 3 a 24K | ≈ 0,8 h |
| Total con *hooks* | | **≈ 2,5–3 h, 0 €** |

Más rápido no lo hay: 10–15 secuencias a 16K y 24K son unas 2,6 h solo de FP32.

## 10. Lo que E0a no puede concluir

- Nada sobre la exactitud a 32K.
- Nada sobre la causalidad de la norma: eso lo da la intervención de E0b.
- Nada sobre la PPL de `gdp_100_v2`. Esa diferencia (−2,92) viene de 8 secuencias held-out y una semilla por brazo, con más
  parámetros (+9,9 %; el informe anterior decía +7,4 %, y hay que conciliarlo). Su test directo es un `gdn_100` con los mismos
  parámetros a 0,6B, y mejor con una segunda semilla de `gdn` para medir el ruido. Eso es gasto aparte, después de E0b.
