# `delta-micro-lab` · crítica del prompt v1 y prompt maestro v2

Estado: **propuesta, sin ejecutar.** Ningún número de este documento es una medición nueva. Las cifras de Qwen3-0.6B
(441–450, 1304, cos 0,92–0,96, 73,3 / 66,7 / 53,3 %) vienen del prompt v1 y de `power-retention-sm61`; no se han
vuelto a comprobar aquí. Las referencias marcadas con *(verificar)* hay que leerlas antes de citarlas (AGENTS.md §5.8).

---

## Parte A · Qué cambia y por qué

### A1. La hipótesis del v1 está mal planteada: los Householders no pueden amplificar el estado

Con $\|k\|_2 = 1$ y $\beta \in [0, 2]$, cada factor $H = I - \beta k k^\top$ es simétrico y sus autovalores están en $[-1, 1]$,
así que $\|H\|_2 = 1$. Por tanto $\|H_1 H_2\|_2 \le 1$ **aunque el producto no sea normal**, y con la puerta $\alpha \le 1$ toda la
transición cumple $\|A_t\|_2 \le \alpha_t \le 1$. El paper de DeltaProduct usa este mismo argumento para su estabilidad
([arXiv:2502.10297](https://arxiv.org/abs/2502.10297)). Entonces «el producto no normal de GDP crece de forma resonante» no puede explicar
un pico de 1304, salvo que la implementación real **no** normalice las claves.

Mecanismos que sí son posibles, y que el v2 obliga a separar antes de proponer arreglos:

| Id | Mecanismo | Predicción que lo identifica |
| :-- | :-- | :-- |
| **M1** | Claves no unitarias en la implementación real ($\beta\|k\|^2 > 2$) | $\max_t \|A_t\|_2 > 1$ medido sobre tensores reales |
| **M2** | **Mal condicionamiento bajo repetición:** si el mismo token se repite (periodo 12), la regla delta itera hasta la solución de mínimos cuadrados de $k_1^\top S = v_1,\ k_2^\top S = v_2$, y su norma escala con $1/\sin\angle(k_1, k_2)$ | La meseta de $\|S\|_F$ escala con $1/\sqrt{1-\cos^2}$ y aparece **solo** si hay repetición |
| **M3** | Puerta $\alpha \to 1$: el término de escritura se acumula sin olvido | La norma depende de $1/(1-\bar\alpha)$, no de $\cos(k_1, k_2)$ |
| **M4** | Escala de $v$ | La norma escala con $\|v\|$; desaparece al normalizar $v$ |

Coincidencia sugerente, **no prueba**: con $\cos \in [0{,}92;\ 0{,}96]$ se obtiene $1/\sin \in [2{,}55;\ 3{,}57]$, y el cociente observado es
$1304 / 445 \approx 2{,}93$. M2 explicaría también por qué el texto natural (sin repeticiones exactas) no dispara la norma.
Si M2 es el mecanismo, el ingrediente activo de `givens_delta` es la **ortogonalización de Gram-Schmidt**, no la rotación.
Por eso el v2 añade la ablación `gdp_v2_ortho`.

### A2. El Gate 1 del v1 no discrimina nada

Con pesos aleatorios y $\alpha \in [0{,}90;\ 0{,}98]$, cualquier capa (incluidas `gdp_v1` y `gdp_v2`) satura en unos 100 pasos con
$\|S\| \le \|B\|_{\max}/(1-\alpha) \le 50\,\|B\|_{\max}$, así que $\text{norm}_{10k}/\text{norm}_{1k} \approx 1$ para todas: pasan las 6.
Además, el cociente premia a una capa que satura alto y rápido. En el v2 el Gate 1 es un barrido de física con **control positivo**:
si `gdp_v2` no reproduce el crecimiento en el banco de pruebas, el banco no sirve y la campaña se para.

### A3. Falta comprobar que el modelo de juguete reproduce la anomalía

La anomalía se midió en un **híbrido 3:1** (atención + GDP) destilado de Qwen3-0.6B, a 32K. Un modelo de 1,5M entrenado desde cero con
`L=128` puede no mostrarla. Si `gdp_v2` no pierde contra `gdn` en el juguete, ganarle a `gdp_v2` allí no dice nada sobre Qwen.
El v2 añade un **Stage 0 de reproducción** y el veredicto `TOY_INVALID`.

### A4. Estadística: los umbrales de 2 pp están por debajo del ruido

Con 3 semillas, la desviación entre semillas a esta escala suele estar en varios pp, y además está el error binomial del conjunto de test.
Un margen de no inferioridad de 2 pp sin intervalo de confianza decide al azar. El v2 fija:

- un **endpoint primario** (passkey a 4×, `d=0.0`),
- conjuntos de test de al menos 2000 ejemplos por celda,
- 5 semillas en Stage 1,
- comparaciones pareadas por semilla con IC 95 % por bootstrap,
- reglas definidas sobre el IC, no sobre medias,
- y el veredicto `INCONCLUSIVE`.

### A5. El criterio de norma es tautológico para dos candidatos

- `homeo_gdp` acota $\|S\|_F \le R_h$ por construcción, así que siempre pasa la condición del 50 %.
- `surprise_gdp` cambia dos cosas a la vez: `RMSNorm(v)` y la puerta de sorpresa. Normalizar $v$ ya baja la norma (M4).

En el v2 la norma es una métrica **diagnóstica**, el éxito se decide por exactitud y `RMSNorm(v)` se aplica a **todas** las variantes o a
ninguna.

### A6. Errores en la especificación de `givens_delta`

- $R_t^\top R_t = I$ solo se cumple si $\|u_2\| = 1$. Con $r \sim \varepsilon$ se tiene $\|u_2\| = r/(r+\varepsilon) < 1$. El test debe separar
  el régimen no degenerado (tolerancia $10^{-5}$) del degenerado (solo $\|A_t\|_2 \le 1$ y gradientes finitos).
- Los autovalores $\alpha e^{\pm i\theta}$ son los de $\alpha R_t$, no los de $A_t$ completa (las escrituras los cambian).
- La puerta $\eta$ solo multiplica a $\theta$, así que **la segunda escritura** $\beta_2 u_2 (v_2 - p_2)$ sigue activa cuando $u_2$ es ruido
  normalizado. En ese caso $\partial u_2/\partial k_2 \sim 1/r$ y el gradiente puede explotar. Hay que usar $\eta\,\beta_2$ y probar
  la norma del gradiente, no solo la ausencia de NaN en el forward.
- **Predicción a registrar:** el bloque rotación + escrituras con $\beta \in (0, 1)$ tiene $\det > 0$, así que una sola capa no produce
  reflexiones. Grazzi et al. ([arXiv:2411.12537](https://arxiv.org/abs/2411.12537)) muestran que las RNN lineales con autovalores
  solo en $[0, 1]$ no resuelven paridad, y que los autovalores complejos sirven para contar módulo 3. Una rotación $\theta = \pi$ da
  autovalores $-1$, así que paridad es alcanzable, pero las permutaciones impares de $S_3/S_4$ en una capa no lo son. Hay que registrar
  la predicción y separar la tarea en `parity`, `S3`, `S4` y `registers` para poder diagnosticarla.

### A7. Novedad y capacidad de escalar

- Las rotaciones dependientes de la entrada en el estado ya existen: Mamba-3 usa un estado complejo equivalente a un RoPE dependiente de
  los datos ([arXiv:2603.15569](https://arxiv.org/abs/2603.15569), ICLR 2026). Hace falta un `NOVELTY.md` antes de llamar «propio» a
  `givens_delta`.
- `PROMOTE_TO_0.6B_H100` exige una forma entrenable a escala:
  - `givens_delta` es lineal en $S$ y $A_t = \alpha_t(I + U_t M_t U_t^\top)$ con $U_t \in \mathbb{R}^{K\times 2}$, así que admite chunks
    (estilo WY/DeltaProduct).
  - `homeo_gdp` y `surprise_gdp` son **no lineales en $S$**: secuenciales, sin kernel por chunks. El v2 exige una variante aproximada a
    nivel de chunk (sorpresa calculada con $S$ al inicio del chunk) y medir cuánto se pierde con ella.

### A8. Presupuesto y proceso

- Unos 45–90 s por ejecución de 1,5M con recurrencia en bucle Python en FP32 son muy pocos pasos para aprender tres tareas a la vez.
  Lo previsible es que todo quede cerca del azar y salga un `KILL` falso. El v2 exige **suelos de aprendizaje** a 1× (los controles
  deben aprender) y presupuesta horas reales: una noche, no 2 h.
- MQAR del v1 sube `K` de 8 a 16 al alargar. Eso confunde extrapolación de longitud con capacidad. En el v2, `K` queda fijo por longitud
  y hay un barrido de capacidad aparte.
- `state_tracking` en el v1 evalúa a 24/48/64. En el v2 pasa a 24/48/96 para mantener el 1×/2×/4×.
- Separación **train / val (LR) / test (gates)** explícita.
- **Rama no `main`**, `PREREGISTRATION.md` congelado con *tag* y hash, desviaciones en `DEVIATIONS.md` en vez de prohibirlas (si se
  prohíben, el agente las hará en silencio). El evaluador de gates se escribe y se prueba **antes** de tener datos.
- `gdp_v1` ya se sabe patológico: queda solo como control positivo de física y su sitio en el entrenamiento lo ocupa `gdp_v2_ortho`.

---

## Parte B · Prompt maestro v2 (autocontenido)

> Copiar desde aquí hasta el final.

# PROMPT MAESTRO v2 · `delta-micro-lab`
## Micro-laboratorio de 0 € en GTX 1050: ¿por qué crece $\|S_t\|_F$ de GDP bajo relleno repetitivo y qué arreglo mínimo lo corrige?

Eres un ingeniero de investigación especializado en RNN lineales (DeltaNet, Gated DeltaNet, DeltaProduct, operadores ortogonales) y en
metodología experimental. Vas a construir y ejecutar de forma autónoma un micro-laboratorio en `D:\APPS\delta-micro-lab`: aislado, 100 %
local, 0 €. Puedes leer `D:\APPS\power-retention-sm61` pero **no escribir en él**.

El usuario es el **Investigador Principal (PI)**. No lee scripts ni logs: tu trabajo es ejecutar la ciencia con honestidad, pasar los
oráculos y entregar un paquete de decisión de 1 página (`PI_DECISION_REPORT.md` + `report.html` autocontenido con SVG).

### 0. Reglas duras

1. **Hardware:** GTX 1050, 2 GB, Pascal `sm_61`. PyTorch con wheel `cu126` (las builds más nuevas pueden haber quitado Pascal: compruébalo
   en H0).
   - Antes de usar CUDA, `nvidia-smi`. Si otro proceso ocupa más de 300 MiB, no lo mates: espera o trabaja en CPU.
   - Techo de VRAM: **1400 MiB**, medido con `torch.cuda.max_memory_allocated` y con `nvidia-smi`.
   - **Solo FP32.** Prohibidos `bfloat16`, `autocast`, Triton, `fla` y `torch.compile`.
2. **Disco:** `TEMP`, `TMP`, `TMPDIR`, `HF_HOME`, `TORCH_HOME` y artefactos dentro de `D:\APPS\delta-micro-lab\.cache` o `artifacts\`.
   Nunca en `C:`.
3. **Git:**
   - `git init -b main` con un commit vacío.
   - Todo el trabajo va en la rama **`exp/campaign-01`**. `main` no recibe commits durante la campaña.
   - Commits convencionales y atómicos por hito. Sin remoto y sin push.
4. **Pre-registro:**
   - `PREREGISTRATION.md` y `src/deltalab/gates.py` (el evaluador de gates) se congelan en H0 con el tag `prereg-v1`. Su SHA-256 queda en
     `STATE.md` y en el informe final.
   - No se modifican después. Si una restricción real obliga a desviarse (VRAM, tiempo), se anota en `DEVIATIONS.md`: fecha, qué cambia,
     por qué, y si se decidió antes o después de ver métricas de test. El informe lista todas las desviaciones.
5. **Honestidad:**
   - Toda cifra del informe sale de un JSON de `artifacts/` generado por una ejecución real.
   - Si nada vence a los controles, el veredicto es `KILL` con cifras crudas. Un descarte limpio es un resultado válido.
6. **Gasto:** ningún veredicto lanza nada en cloud. `PROMOTE_TO_0.6B_H100` es una recomendación. Cualquier ejecución de pago sigue la
   disciplina de `LECCIONES_GPU_DE_PAGO.md`: preflight y OK explícito del PI.
7. **Reproducibilidad:**
   - Semillas fijas, `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
   - Versiones de torch, CUDA y driver en cada JSON.
8. **Fuentes:** antes de fijar una afirmación teórica, lee el paper y cítalo con arXiv ID en `NOVELTY.md`. Lectura mínima:
   - Gated DeltaNet ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464)) *(verificar)*
   - DeltaProduct ([arXiv:2502.10297](https://arxiv.org/abs/2502.10297))
   - Autovalores negativos ([arXiv:2411.12537](https://arxiv.org/abs/2411.12537))
   - Mamba-3 ([arXiv:2603.15569](https://arxiv.org/abs/2603.15569))
   - Zoology / MQAR ([arXiv:2312.04927](https://arxiv.org/abs/2312.04927)) *(verificar)*

   Un contenido generado por IA no cuenta como fuente.

### 1. Anomalía de partida y pregunta

**Medido en `Qwen3-0.6B gdp_hybrid_3to1_v2`** ($n_h = 2$, `beta_scale = 1.5`); cifras heredadas, sin re-medir:

| Caso | $\max\|S_t\|_F$ | Resultado |
| :-- | :-- | :-- |
| NIAH 32K, texto natural | 441–450 | GDP v2 gana a GDN: 73,3 % frente a 66,7 % |
| Passkey 32K `d=0.0`, relleno repetitivo | 1304, con $\cos(k_1, k_2) \approx 0{,}92$–$0{,}96$ | GDP v2 pierde: 53,3 % frente a 73,3 % |

**Hecho de partida:** con claves unitarias y $\beta \in [0, 2]$, $\|A_t\|_2 \le \alpha_t \le 1$ (DeltaProduct, §estabilidad). La
transición no puede amplificar, así que el crecimiento sale del término de escritura y de cómo condiciona el sistema de claves.

**Pregunta en dos partes:**
- **(Q1, mecanismo):** ¿cuál de M1–M4 (tabla de abajo) explica el crecimiento de la norma?
- **(Q2, arreglo):** ¿el arreglo mínimo que ataca ese mecanismo mejora passkey bajo repetición a 4× sin perder MQAR ni state-tracking,
  y la ventaja se mantiene al triplicar parámetros?

| Id | Mecanismo | Predicción |
| :-- | :-- | :-- |
| M1 | Claves no unitarias en la implementación real | $\max_t\|A_t\|_2 > 1$ en tensores reales |
| M2 | Mal condicionamiento bajo repetición (mínimos cuadrados con claves casi colineales) | La meseta de $\|S\|_F$ escala con $1/\sqrt{1-\cos^2(k_1,k_2)}$, solo con repetición |
| M3 | Puerta $\alpha \to 1$ sin olvido | La norma escala con $1/(1-\bar\alpha)$, independiente de $\cos$ |
| M4 | Escala de $v$ | La norma escala con $\|v\|$; desaparece con `RMSNorm(v)` |

### 2. Arquitecturas (iso-parámetros ±3 %, iso-estado en bytes)

**Esqueleto común:**
- `V = 128` con *weight tying*, `RMSNorm`, MLP SwiGLU, 4 capas, `H = 4` cabezas.
- Estado `[B, H, K, V]` idéntico en bytes en todas las variantes.
- Claves L2-normalizadas.
- `RMSNorm(v)` aplicado **a todas** las variantes por igual.
- Se ajusta `d_ff` para quedar dentro de ±3 % de parámetros. Conteos exactos y FLOPs por token en `params_table.json`.

Dos *backbones*:
- **`pure`**: 4 capas recurrentes.
- **`hybrid`**: patrón `[R, R, R, A]`, con atención causal completa y RoPE, igual que el 3:1 real.

El Stage 0 decide cuál se usa en la campaña.

| Id | Rol | Definición |
| :-- | :-- | :-- |
| `gdn` | control estable | Gated DeltaNet, $n_h = 1$, $\beta \in (0, 1)$, $\alpha = e^{g} \in (0, 1)$ |
| `gdp_v1` | control positivo **solo en física** (Gate 1) | Gated DeltaProduct, $n_h = 2$, $\beta_j = 2\sigma(\cdot)$ |
| `gdp_v2` | control actual | Gated DeltaProduct, $n_h = 2$, $\beta_j = 1{,}5\,\sigma(\cdot)$ |
| `gdp_v2_ortho` | **ablación clave** | `gdp_v2`, pero $k_2$ se ortogonaliza contra $k_1$ (Gram-Schmidt, con la puerta $\eta$ de abajo); sin rotación |
| `givens_delta` | candidato A | Abajo |
| `homeo_gdp` | candidato B | `gdp_v2`, seguido de $S \leftarrow S/\sqrt{1+(\|S\|_F/R_h)^2}$ con $R_h = \mathrm{softplus}(\rho_h) + 1$ |
| `surprise_gdp` | candidato C | `gdp_v2` con $\tilde\beta_{t,j} = \beta_{t,j}\tanh(\gamma_h e_{t,j})$, donde $e_{t,j} = \|v_{t,j} - \hat k_{t,j}^\top S\|_2 / (\|v_{t,j}\|_2 + \varepsilon)$ |

**`givens_delta`** (estado $S \in \mathbb{R}^{K\times V}$):

$$u_1 = \tfrac{k_1}{\|k_1\|+\varepsilon},\quad k_{2\perp} = k_2 - (k_2^\top u_1)u_1,\quad r = \|k_{2\perp}\|,\quad u_2 = \tfrac{k_{2\perp}}{r+\varepsilon},\quad \eta = \tfrac{r^2}{r^2+10^{-4}}$$

$$\theta_t = \pi\tanh(\mathrm{theta\_proj}(x_t))\,\eta,\qquad a_i = u_i^\top S_{t-1}$$

$$S_{\mathrm{rot}} = \alpha_t\big(S_{t-1} + (c-1)(u_1a_1 + u_2a_2) + s(u_2a_1 - u_1a_2)\big)$$

$$p_1 = \alpha_t(c\,a_1 - s\,a_2),\qquad p_2 = \alpha_t(s\,a_1 + c\,a_2)$$

$$S_t = S_{\mathrm{rot}} + \beta_1 u_1(v_1 - p_1) + \eta\,\beta_2\,u_2(v_2 - p_2)$$

- $\beta_i \in (0, 1)$. La segunda escritura **también** va multiplicada por $\eta$.
- `theta_proj` se inicializa a 0, así que al empezar `givens_delta` coincide con `gdp_v2_ortho` con $\beta \in (0, 1)$.
- Esta transición es lineal en $S$: $A_t = \alpha_t(I + U_tM_tU_t^\top)$, con $U_t \in \mathbb{R}^{K\times2}$ y $M_t \in \mathbb{R}^{2\times2}$.

**Variantes por chunks:** para `homeo_gdp` y `surprise_gdp` implementa también `*_chunk64`, que calcula la norma o la sorpresa con el
$S$ del inicio de cada chunk de 64. Es la única forma que podría escalar con kernels por chunks. Se evalúa en Stage 1.

### 3. Tareas (deterministas por semilla; train / val / test disjuntos por contenido)

Longitudes de entrenamiento y evaluación:

| Tarea | Entrenamiento | Evaluación (1× / 2× / 4×) | Sondas |
| :-- | :-- | :-- | :-- |
| `periodic_passkey` | 128 | 128 / 256 / 512 | 1024 (8×) |
| `mqar` | 128 | 128 / 256 / 512 | — |
| `state_tracking` | 24 pasos | 24 / 48 / 96 | — |

1. **`periodic_passkey`:**
   - Clave de 4 dígitos en las profundidades `d ∈ {0.0, 0.5, 0.9}`, rodeada de una frase periódica (`P = 12`) que rellena hasta `L`.
     La pregunta va al final.
   - Variante de control `random_filler`: el mismo relleno sin periodicidad. Separa el efecto de la repetición del efecto de la longitud.
   - Conjuntos de claves disjuntos entre train y test.
2. **`mqar`:**
   - `K = 8` pares fijos en todas las longitudes, intercalados con relleno Zipf no periódico, y luego consultas.
   - Barrido de capacidad aparte a 1×: `K ∈ {4, 8, 16, 32}`.
3. **`state_tracking`:** cuatro subtareas reportadas por separado y en media:
   - `parity`,
   - `S3`,
   - `S4`,
   - `registers` (4 registros con intercambios y asignaciones).

**Tamaños:** test de al menos 2000 ejemplos por celda (tarea × longitud × profundidad); val de 500.

**Oráculos (`tests/test_tasks.py`):**
- 0 solapamiento entre splits.
- Longitudes exactas.
- Un oráculo perfecto saca 100 %.
- El azar coincide con el valor teórico (±1 SE).

### 4. Métricas

- **Endpoint primario (pre-registrado):** exactitud de `periodic_passkey` a 4×, `d = 0.0`.
- **Secundarios:**
  - passkey en las demás celdas,
  - `mqar` a 1×/2×/4×,
  - media de `state_tracking` a 1×/2×/4× y cada subtarea.
- **Diagnóstico de estado** por capa y cabeza:
  - $\max_t\|S_t\|_F$, $\|S_T\|_F$ y $\|S\|_F/\sqrt{KV}$;
  - error de recuperación $\|k^\top S - v\|$ sobre los pares escritos;
  - número de condición de $[k_1, k_2]$.
  - Se reporta la mediana y el máximo entre cabezas. La norma **no decide gates de éxito**, solo diagnostica.
- **Estadística:**
  - diferencias pareadas por semilla frente a cada control;
  - IC 95 % por bootstrap (10 000 remuestreos sobre semillas × ejemplos);
  - corrección de Holm sobre los candidatos en el endpoint primario.

### 5. Gates y decisiones (se implementan en `gates.py` y se prueban con datos sintéticos en H0)

**Gate 0 · Validez del banco** (Stage 0). En el *backbone* elegido deben cumplirse las tres condiciones:
1. **Suelo de aprendizaje.** A 1×:
   - `gdn` y `gdp_v2` sacan al menos 90 % en passkey,
   - al menos 80 % en `mqar`,
   - y por encima del azar más 3 SE en cada subtarea de `state_tracking`.
2. **Reproducción de la norma.** `gdp_v2` tiene una $\max\|S\|_F$ a 4× bajo `periodic_passkey` al menos 1,5 veces la de `gdn` y al menos
   1,5 veces la suya propia bajo `random_filler`.
3. **Reproducción del daño.** `gdp_v2` queda por debajo de `gdn` en el endpoint primario, con el IC 95 % por debajo de 0.

Reglas de elección:
- Se prueba primero `pure`. Si falla, se prueba `hybrid`.
- Si los dos fallan, el veredicto es **`TOY_INVALID`** y se salta a H5 con el diagnóstico. Antes, se prueba una sola vez el presupuesto
  ×2, anotado como desviación prevista en el pre-registro.

**Gate 1 · Física en frío** (sin entrenar, por capa). Barrido con secuencia periódica `P = 12` de 10 000 pasos:
- $\cos(k_1, k_2) \in \{0;\ 0{,}5;\ 0{,}8;\ 0{,}9;\ 0{,}95;\ 0{,}99\}$
- $\bar\alpha \in \{0{,}9;\ 0{,}99;\ 0{,}999;\ 1{,}0\}$
- `beta_scale` $\in \{1;\ 1{,}5;\ 2\}$
- `random_filler` como control

Condiciones:
- **Control positivo:** `gdp_v1` y `gdp_v2` deben mostrar una meseta creciente con $\cos$ con repetición, y no sin ella. Si no la
  muestran, el banco de física no reproduce M2: se anota y se sigue sin Gate 1 discriminante.
- **Un candidato pasa** si, en la celda $\cos = 0{,}95$, $\bar\alpha = 0{,}999$:
  - su meseta es como mucho 1,25 veces la de `gdn`,
  - no tiene ningún NaN ni Inf,
  - y $\max_t\|A_t\|_2 \le 1 + 10^{-4}$.
- **Análisis de mecanismo:** ajusta la meseta de `gdp_v2` frente a $1/\sqrt{1-\cos^2}$ (M2), frente a $1/(1-\bar\alpha)$ (M3) y frente a
  $\|v\|$ (M4). Reporta $R^2$ y la pendiente.
- **Opcional H1b · repetición sobre tensores reales:** si existen los checkpoints de `tanda3b` en `power-retention-sm61` (solo lectura):
  1. captura en CPU $k$, $v$, $\beta$ y $\alpha$ de las capas GDP en un passkey repetitivo de unos 4K *tokens*;
  2. mide $\max\|A_t\|_2$ (M1);
  3. reproduce la recurrencia con cada regla (`gdp_v2`, `gdp_v2_ortho`, `givens_delta`, `homeo`, `surprise`) **sin reentrenar** y
     compara las normas.

  Mide la dinámica, no la exactitud.

**Gate 2 · Stage 1** (1,5M, 5 semillas con el mejor LR de cada arquitectura). Un candidato $c$ avanza si cumple las dos condiciones:
1. **Superioridad.** En el endpoint primario $\Delta(c - \texttt{gdp\_v2}) \ge +5$ pp, con el límite inferior del IC 95 % (tras Holm)
   por encima de 0.
2. **No inferioridad.** En la media de `mqar` 1×–4× y en la media de `state_tracking` 1×–4×, el límite inferior del IC 95 % de
   $\Delta(c - \max(\texttt{gdn}, \texttt{gdp\_v2}))$ queda por encima de −2 pp.

Para `homeo_gdp` y `surprise_gdp`, se evalúa también su variante `*_chunk64` con las mismas reglas.

Si ningún candidato pasa, Stage 2 se ejecuta igual con el mejor candidato por endpoint primario más `gdn` y `gdp_v2`, y se marca
`GATE_2_FAILED_DIAGNOSTIC_ONLY`.

**Lectura de la ablación** (se reporta siempre). Si `gdp_v2_ortho` está dentro de ±2 pp de `givens_delta` en el endpoint primario
(IC incluido), la rotación no aporta y el arreglo mínimo es la ortogonalización.

**Gate 3 · Stage 2** (unos 4,5M, mismos *tokens* vistos, 3 semillas). Sea $\Delta_s$ la ventaja del ganador sobre el mejor control en el
endpoint primario a la escala $s$. Pasa si se cumplen las dos condiciones:
- $\Delta_{4.5M} \ge 0{,}75\,\Delta_{1.5M}$,
- y el IC 95 % de $\Delta_{4.5M}$ excluye 0.

Dos puntos no forman una ley de escala: es un control de signo, y el informe lo dice así.

**Veredicto final.** Se aplica la primera fila que se cumpla:

| Orden | Condición | Veredicto |
| :-- | :-- | :-- |
| 1 | Falla el Gate 0 | `TOY_INVALID` |
| 2 | Los IC del endpoint primario tienen anchura > 10 pp en Stage 1 | `INCONCLUSIVE` (se recomiendan más semillas o más test) |
| 3 | Un candidato pasa los Gates 2 y 3 y tiene forma por chunks validada | `PROMOTE_TO_0.6B_H100` |
| 4 | Un candidato gana en el endpoint primario pero falla la no inferioridad, o pasa el Gate 2 y falla el 3 | `ITERATE_HYPOTHESIS` |
| 5 | Ninguno de los anteriores | `KILL` |

### 6. Hitos

**H0 · Pre-registro y sonda**
1. Crea:
   - el repositorio y la rama `exp/campaign-01`;
   - `pyproject.toml`;
   - `src/deltalab/{layers,model,tasks,train,physics,gates,report}.py` y `tests/`.
2. Escribe `PREREGISTRATION.md`:
   - pregunta, mecanismos M1–M4 y sus predicciones;
   - **predicciones por candidato**, por ejemplo: «`givens_delta` no mejora `S4` frente a `gdp_v2` (por $\det > 0$)»;
   - gates, endpoint primario, tamaños, semillas, grilla de LR, presupuesto y reglas de desviación previstas.
3. Implementa `gates.py` y su test con resultados sintéticos que ejercitan cada rama del veredicto.
4. Haz el commit y el tag `prereg-v1`.
5. En `STATE.md`: hardware real (`nvidia-smi`, RAM, espacio libre en `D:`, versiones) y los SHA-256 de `PREREGISTRATION.md` y `gates.py`.

**H1 · Capas, oráculos y física**
1. Para cada capa:
   - una implementación secuencial de referencia;
   - una versión por chunks, solo donde exista una forma exacta (`gdn`, `gdp_*`, `givens_delta`).
2. Escribe `tests/test_physics_and_math.py`:
   - causalidad: `future_grad_leak == 0.0`;
   - paridad entre chunks y referencia, y entre prefill y decode: `max_abs_diff < 1e-4`;
   - iso-parámetros ±3 % e iso-estado en bytes;
   - `givens_delta`, régimen no degenerado ($r > 10^{-2}$): $\|R^\top R - I\|_\infty < 10^{-5}$ y autovalores de $\alpha R$ iguales a
     $\alpha e^{\pm i\theta}$;
   - `givens_delta`, todo régimen, incluido $k_2 = k_1$ y $k_2 = k_1 + 10^{-7}\xi$: $\|A_t\|_2 \le 1{,}0001$, gradientes finitos y
     $\|\nabla\| \le 10^3$;
   - $u_1 \perp u_2$ y que las dos escrituras no interfieren cuando $\eta = 1$.
3. Ejecuta Gate 1 → `artifacts/gate1_physics.json` (más H1b → `artifacts/replay_real.json` si aplica).

**H2 · Tareas y calibración**
1. Implementa `tasks.py` y sus tests.
2. Haz un *smoke run* de 50 pasos por arquitectura y *backbone*. Mide la VRAM pico y los segundos por paso.
3. **Presupuesto honesto.** Elige los pasos por ejecución para que los controles puedan alcanzar el suelo del Gate 0. Una ejecución
   corta de prueba con `gdn` no cuenta para ningún gate.
4. Escribe en `STATE.md` las horas totales estimadas. Si pasan de 10 h, reduce primero la grilla de LR (a 2 valores) y nunca las
   semillas ni el tamaño de test. Anótalo en `DEVIATIONS.md`.

**H3 · Stage 0 y Stage 1**
1. Stage 0:
   - `gdn` y `gdp_v2` × 2 semillas en `pure` y, si hace falta, en `hybrid`;
   - aplica el Gate 0 → `artifacts/stage0_validity.json`. Si falla, ve a H5.
2. 3A · LR:
   - `{1e-3, 3e-3, 6e-3}` × 1 semilla por arquitectura;
   - warmup + coseno, `wd = 0.05`, `clip = 1.0`;
   - se elige el LR por **pérdida de val** multitarea. El test no se toca.
3. 3B:
   - 6 arquitecturas de entrenamiento (`gdn`, `gdp_v2`, `gdp_v2_ortho`, `givens_delta`, `homeo_gdp`, `surprise_gdp`) más las variantes
     `*_chunk64`;
   - 5 semillas;
   - evaluación completa → `artifacts/stage1_results.json`.
4. Aplica el Gate 2 con `gates.py` sin modificarlo.

**H4 · Stage 2**
1. Escala a unos 4,5M (ganador o mejor candidato, `gdn` y `gdp_v2`) con el mismo protocolo de iso-parámetros y de *tokens* vistos.
   Usa `micro_batch` y `grad_accum` si hace falta para no pasar de 1400 MiB.
2. Corre 3 semillas → `artifacts/stage2_scaling.json`.
3. Aplica el Gate 3.

**H5 · Paquete para el PI**
1. `PI_DECISION_REPORT.md` (1 página, se lee en 3 minutos):
   - **Línea 1:** veredicto.
   - **Línea 2:** el mecanismo más compatible con los datos (M1–M4), con su evidencia en una frase.
   - Tabla de Gates 0–3: PASS o FAIL, cifra, IC y umbral.
   - Tabla de Stage 1 (media ± desviación, IC de Δ).
   - Tabla de Stage 2 con su Δ de escala.
   - Lectura de la ablación `gdp_v2_ortho` frente a `givens_delta`.
   - Predicciones pre-registradas: cumplidas o no.
   - Desviaciones.
   - Siguiente paso concreto, incluido si merece la pena portar algo a `power-retention-sm61` y con qué coste estimado.
2. `report.html` autocontenido (sin CDN, SVG puro):
   - meseta de $\|S\|_F$ frente a $\cos(k_1, k_2)$ y frente a $\bar\alpha$ (Gate 1);
   - $\max\|S\|_F$ frente a longitud (1×–8×) con relleno periódico y aleatorio;
   - passkey 4× frente a `mqar` 4× frente a `state_tracking` (Pareto, con barras de IC);
   - Δ de 1,5M a 4,5M.
3. Cierre:
   - `pytest -q` completo;
   - actualiza `STATE.md`;
   - crea `DONE.flag`;
   - commit `H5: campaign-01 complete, PI decision package` en `exp/campaign-01`.
   - **No hagas merge a `main`**: lo decide el PI.

Encadena H0 → H5 sin pedir confirmaciones, salvo que una regla dura lo impida. Al terminar, entrega únicamente el contenido de
`PI_DECISION_REPORT.md`.
