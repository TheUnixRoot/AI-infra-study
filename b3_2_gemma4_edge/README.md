# B3.2e · Gemma 4 E2B ternario (PTQ Hadamard + GPTQ, receta N3A-1.5): resultado negativo documentado

> **Estado: línea de investigación cerrada con resultado negativo.** El pipeline funciona de extremo a extremo y está verificado, pero el modelo `PQ2_0` resultante **no alcanza una calidad utilizable** (`KLD 1,106`, `SameTop 56,7 %`) frente al `Q4_0` oficial de Google (`KLD 0,059`, `SameTop 88,0 %`). Todas las cifras de esta página proceden de ejecuciones reales (JSON en [`artifacts/kld_eval_gemma4_e2b_n3a15.json`](artifacts/kld_eval_gemma4_e2b_n3a15.json) y [`../artifacts/b3_2_results.json`](../artifacts/b3_2_results.json)). Los modelos de ~20 GiB no se versionan.
>
> Nomenclatura: la carpeta se llama `b3_2_*` por orden de creación. No tiene relación con la práctica `B3.2` (FP8 vs AWQ) del Curso 1. En el Curso 3 corresponde al módulo **`E3`** (portabilidad a `Gemma 4 E2B`).

## 1. Qué se quería demostrar

Trasladar a `Gemma 4 E2B` el pipeline de B3.1b (Hadamard por bloques + GPTQ ternario + empaquetado `PQ2_0`, group 128) **sin entrenamiento** (PTQ puro), conservando en mayor precisión lo que Gemma 4 hace distinto de Qwen: *Per-Layer Embeddings* (PLE), KV compartido, QK-Norm, pre/post-norm y `final_logit_softcapping = 30`. Hipótesis `H3` del Curso 3: un `Gemma-4-E2B` ternario de `< 1 GB` útil en una GTX 1050 y en un móvil.

## 2. Resultado en una tabla

32 chunks de `wikitext-2-raw` (`wiki.test.raw`), contexto 512, `llama-perplexity` del build PrismML `43f31f4`, referencia = `gemma-4-E2B-it-qat.F16.gguf`. Ambos candidatos con `-ngl 99` en la GTX 1050.

| Modelo | Fichero | PPL | KLD medio | KLD p99 | SameTop | VRAM extra medida |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| F16 original (QAT) | 8,64 GiB | **38,28** | n/a | n/a | n/a | n/a |
| **N3A-1.5 `PQ2_0`** (este trabajo) | **2,62 GiB** | 71,09 | 1,106 | 6,53 | 56,7 % | ~1,46 GiB |
| `Q4_0` oficial de Google | 3,12 GiB | 40,84 | 0,059 | 0,48 | 88,0 % | ~1,72 GiB |

![Calidad: N3A-1.5 en Gemma 4 vs Q4_0 y vs Qwen3.5-2B](../artifacts/b3_2_quality.png)

- Frente al F16, N3A-1.5 pierde un **+86 % de PPL** y acierta el token top en 57 % de las posiciones. `Q4_0` pierde un `+6,7 %`.
- **No es específico de Gemma ni un bug del pipeline:** con la misma receta en `Qwen3.5-2B` (B3.1b) se obtuvo `KLD 1,38` / `SameTop 47 %` (`PPL 53,12` sobre un F16 de `13,41`). Gemma sale relativamente algo mejor. El hueco hasta `Bonsai 2` (`KLD 0,52`) lo cierra el post-entrenamiento QAT, que este curso no cubre.
- **El empaquetado a `PQ2_0` no es la causa:** con 16 chunks, el F16 N3A-1.5 *antes* de empaquetar da `KLD 1,2246` / `SameTop 53,41 %` y el `PQ2_0` `KLD 1,2366` / `53,31 %` (+1 %). La pérdida está en la cuantización a ternario.

![Empaquetado: el paso a PQ2_0 solo añade ~1 %](../artifacts/b3_2_packing_check.png)

## 3. Qué es N3A-1.5 (receta implementada en `gptq_gemma4.py`)

Es N3A-2 de B3.1b **sin** `--actorder`/`--static-groups` (la rotación Hadamard ya aplana la diagonal de $H$, así que permutar columnas y congelar escalas perjudica las últimas columnas de cada bloque) y **con** la optimización de escalas:

1. **Rotación Hadamard** por bloques ($B=512$) con signos $s\in\{\pm1\}^K$ compartidos por ancho de entrada, solo en `DECODER_LINEAR`: $W_{rot}=(W\,\mathrm{diag}(s))\,H_B$.
2. **Calibración mixta** de 256 chunks × 512 tokens (60 % prosa/código, 40 % chat/`<|think|>`/tool-calls), verificando que `2, 1, 98, 100, 101, 105, 106` (y los de herramientas) tokenizan como un único ID especial.
3. **Precisión mixta:** `token_embd`, `per_layer_token_embd`, `inp_gate`, `proj` y normas quedan sin rotar ni ternarizar (Q6_K/F32). El modo compacto (`--ternarize-embd`) **no se implementó**.
4. **Propagación secuencial** con dos trayectorias ($X_{fp}$ limpia y $X_q$ cuantizada) y **proyección asimétrica ridge** $W_{tgt}=W\,(H_{qq}+\lambda I)^{-1}(H_{qf}+\lambda I)$, $\lambda=0{,}08\cdot\mathrm{mean}(\mathrm{diag}\,H_{qq})$.
5. **GPTQ en orden lineal** por bloques físicos de 128 columnas. Escala por fila $d=\alpha^\*\,d_{TWN}$ con $\alpha^\*\in[0{,}72;\,1{,}20]$ que minimiza $\sum_j H_{jj}(w_j-q_j)^2$ sobre el bloque ya compensado; proyección a $\{-d,0,+d\}$ y propagación con la inversa de Cholesky.
6. **Refinado global Gauss-Seidel** de las escalas fp16 (3 pasadas) con los códigos fijos, minimizando $\mathrm{tr}\big((W^\*-\hat W)\,H\,(W^\*-\hat W)^\top\big)$.

**Conmutadores por metadatos GGUF** (nada se asume por defecto; pensados para portar a 31B): `has_ple` (`embedding_length_per_layer_input > 0`), `num_kv_shared_layers` (`shared_kv_layers`; las capas sin `attn_k/v` leen el KV de la capa 13 si son SWA o de la 14 si son globales), rama `k_eq_v` (V = K cruda cuando no hay `attn_v.weight`) y `--hessian-device cpu|cuda`. La rama `k_eq_v` está escrita pero **no se ejercitó** (E2B no tiene capas así).

## 4. Anatomía de Gemma 4 E2B y presupuesto de memoria

35 capas, `n_embd 1536`, 8 cabezas / 1 KV, `head_dim 256` (SWA 512, base 1e4) y `512` (cada 5.ª capa, global, base 1e6 con `rope_freqs`), **20 de 35 capas con KV compartido** (donantes 13 y 14), FFN 6144 (capas 0–14) y 12288 (15–34), PLE de 256 por capa. Detalle por tensor en [`gemma4_anatomy.json`](gemma4_anatomy.json).

![Composición del fichero y VRAM medida](../artifacts/b3_2_footprint.png)

`per_layer_token_embd.weight` (1.838 MiB en Q6_K) lleva `TENSOR_READ_LAZY` en `gemma4.cpp` y vive en RAM del host (lookup O(1) por token). Lo que cuenta para los 2 GiB de la GTX 1050 es el decoder (465 MiB) + `token_embd` (315 MiB) + PLE `inp_gate`/`proj` (48 MiB), unos **829 MiB de pesos**. La VRAM extra medida con `nvidia-smi` (~1,46 GiB con contexto 512) incluye KV y buffers de cómputo.

## 5. Verificaciones que sí salieron bien (el pipeline es correcto)

| Gate | Resultado | Artefacto |
| :--- | :--- | :--- |
| **Identidad F16** (original vs F16 con Hadamard plegado, 8 chunks) | `KLD 4e-6`, `SameTop 99,90 %` (umbrales `< 1e-3`, `> 99,5 %`) | [`identity_gate_gemma4_e2b_qat.json`](artifacts/identity_gate_gemma4_e2b_qat.json) |
| **Paridad del forward Python vs `llama.cpp`**, 96 tokens | coseno mín. `0,99990`, top-1 `100 %` | [`parity_gate_gemma4_e2b.json`](artifacts/parity_gate_gemma4_e2b.json) |
| **Paridad con 640 tokens** (ejercita la ventana SWA de 512) | coseno mín. `0,99990`, top-1 `100 %` | [`parity_gate_gemma4_e2b_640.json`](artifacts/parity_gate_gemma4_e2b_640.json) |
| **Verificación del GGUF cuantizado** (`--verify-output`) | signos idénticos a los del solver, 205 tensores ternarios g128, 336 intactos, 45,4 % de ceros | [`b3_2_results.json`](../artifacts/b3_2_results.json) |
| **Guardia PQ2_0** (`pq2_guard.py`) | 205 `PQ2_0`; `token_embd`, `per_layer_token_embd` y 70 proyecciones PLE en `Q6_K`; **0 fugas** de `PQ2_0` | idem |
| **Donantes KV** | `rel_diff(K_q, K_fp)` = `0,125` (capa 13) y `0,174` (capa 14): las capas 15–34 se calibran contra el contexto cuantizado | [`b3_2_layer_trace.json`](../artifacts/b3_2_layer_trace.json) |

**Corrida GPTQ completa:** 35 capas, 256×512 tokens, Hessianos en CPU (8 hilos) y *forward* en la GTX 1050: ~258 s por capa en las capas 0–14 y ~675 s en las 15–34 (FFN de 12288), ~4,8 h en total contando el reinicio con `--resume`. `rel_err = ‖X_q−X_fp‖²/‖X_fp‖²` sube hasta `0,27` en la capa 11 y termina en `0,017`; **esa métrica no predijo la calidad real** (la KLD medida en `llama.cpp` es la que manda).

![Deriva por capa y tiempo por capa](../artifacts/b3_2_layer_trace.png)

## 6. Lecciones técnicas (trampas encontradas)

1. **`-ngl 0` no impide el uso de la GPU.** `ggml` descarga operaciones de batch con pesos F16 en host a la GPU y la GTX 1050 hace OOM (`CUDA error: out of memory`). Para medir en CPU hay que ocultar la GPU: `CUDA_VISIBLE_DEVICES=-1`.
2. **Los binarios del build PrismML enlazan `libggml-cuda.so`**, que necesita `libcuda` incluso para tokenizar o cuantizar: en contenedor hace falta `--gpus all` (con `CUDA_VISIBLE_DEVICES=-1` si solo se quiere CPU).
3. **El PPL del modo KLD de la referencia sale ~2 % por debajo del real** (37,48 frente a 38,28 en esta medición), porque se calcula desde logits guardados comprimidos. Explica la discrepancia de `+3 %` de PPL que se vio en el gate de identidad pese a `KLD 4e-6` (`54,2` frente a `55,8`). Hipótesis bien respaldada, no aislada: comparar siempre contra el PPL real del F16.
4. **Id de tipo ≠ id de ftype:** `PQ2_0` es `ftype 141` en `llama-quantize` pero **tipo de tensor `142`** (`PTQ1_0 = 143`, `PQ1_0 = 144`). El *assert* con `GGUFReader` debe comparar tipos de tensor.
5. **`llama-quantize` aplastaría el PLE sin guarda:** `inp_gate`, `proj` y `per_layer_token_embd` caerían a `PQ2_0` sin rotar. Se fija con `--tensor-type` explícito (regex sobre `^token_embd\.weight$`, `^per_layer_token_embd\.weight$`, `\.inp_gate\.weight$`, `\.proj\.weight$`) y se audita después. `per_layer_model_proj` ya lo excluye `llama-quant.cpp`.
6. **Hay que reproducir el forward antes del GPTQ largo:** con 20 capas de KV compartido, PLE y softcap, un forward Python que difiera de `gemma4.cpp` daría Hessianos erróneos *sin lanzar error*. El gate de paridad (coseno `> 0,999`) lo evita.
7. **Disco:** un F16 de E2B ocupa 8,6 GiB y cada intermedio otro tanto; con `D:` de ~36 GiB hay que procesar un único origen cada vez y borrar intermedios tras empaquetar. `C:` casi lleno tumba hasta los ficheros temporales de las herramientas: redirige `HF_HOME`, `TMP`, `TEMP` y `TMPDIR` a `D:`.
8. **Las rutas de `-I` de Python no incluyen el directorio actual:** para importar módulos propios con `python -I` hay que añadir la ruta explícitamente.

## 7. Por qué se cierra esta línea

- La cuantización ternaria **sin entrenamiento** (PTQ) alcanza un techo de calidad claro (`KLD ≈ 1`), igual en Qwen y en Gemma. Lo que queda por debajo de `KLD ≈ 0,5` (`Bonsai 2`) requiere **post-entrenamiento QAT** sobre pesos latentes con destilación, que está fuera del alcance de 2 GiB de VRAM y de este curso (módulo `E6` opcional, Colab/Kaggle `T4`).
- Un `Q4_0` oficial cabe igualmente en la GTX 1050 (`~1,72 GiB` medidos) con `KLD 0,059`. El ternario PTQ ahorra ~0,5 GiB de fichero a cambio de perder la mayor parte de la calidad.
- **No se ejecutó `E4B`:** la condición era "poca pérdida" en `E2B`, y no se cumplió. Habría costado ~9 h de CPU y ~16 GiB de descarga para un resultado previsiblemente del mismo orden.
- Un resultado negativo bien medido es información: delimita dónde acaba el PTQ y dónde empieza el QAT.

**Si se retomara:** (a) QAT/destilación sobre los pesos latentes (`E6`), (b) bits mixtos (p. ej. `Q2_K`/`IQ2` en capas sensibles en lugar de ternario puro), (c) validar con `GSM8K`/`IFEval` solo si el KLD baja de `~0,3`. Sin una de estas tres, repetir N3A con otro `ridge`/`damp` no cambiará el orden de magnitud.

## 8. Qué hay en esta carpeta

| Fichero | Función |
| :--- | :--- |
| `download_gemma4.py` | Descarga controlada (solo en `D:`, con comprobación de disco) de los GGUF de `E2B`/`E4B` |
| `inspect_gemma4.py`, `gemma4_anatomy.json` | Anatomía de tensores y presupuesto VRAM vs RAM host |
| `audit_runtime.py`, `runtime_audit.json` | Auditoría de qué soporta cada build `llama.cpp` (`gemma4`, `prism.hadamard.*`, `PQ2_0`) |
| `build_calib_gemma4.py`, `dump_tokens_gemma4.cpp` | Calibración 60/40 con verificación de IDs especiales |
| `apply_hadamard_gemma4.py`, `gguf_io.py` | Plegado Hadamard por bloques y E/S GGUF (admite `replace_rot`) |
| `identity_gate.py` | Gate de identidad F16 |
| `gemma4_ref.py`, `dump_logits_gemma4.cpp`, `parity_gate.py` | Forward PyTorch espejo de `gemma4.cpp` y gate de paridad contra `llama.cpp` |
| `gptq_gemma4.py` | Pipeline N3A-1.5 (con `--resume`, `--verify-output`, `--self-test`) |
| `pq2_guard.py` | Empaquetado `PQ2_0` con `--tensor-type` explícito y *assert* de capas |
| `kld_eval.py` | KLD/SameTop/PPL de varios candidatos y VRAM real |
| `plot_results.py` | Consolida los JSON y genera las gráficas de `../artifacts/b3_2_*.png` |

## 9. Reproducir (resumen)

Requiere la venv de la raíz, la imagen Docker `ai-infra-study:llama-cuda12.6` y el build PrismML de B3.1b. Todo temporal va a `D:` (`HF_HOME`, `TMP`, `TEMP`, `TMPDIR`).

```bash
python b3_2_gemma4_edge/download_gemma4.py --model-tag gemma4_e2b --source-type qat      # solo E2B QAT F16
python b3_2_gemma4_edge/build_calib_gemma4.py --model-path <F16.gguf> --n-chunks 256 --seq-len 512
python b3_2_gemma4_edge/apply_hadamard_gemma4.py -i <F16.gguf> -o <F16-hadamard.gguf>
python b3_2_gemma4_edge/identity_gate.py --base <F16.gguf> --rotated <F16-hadamard.gguf>  # KLD < 1e-3
python b3_2_gemma4_edge/parity_gate.py --model <F16.gguf> --n-tokens 640                  # coseno > 0.999
python b3_2_gemma4_edge/gptq_gemma4.py -i <F16.gguf> -o <F16-N3A15.gguf> --calib-chunks 256 --resume  # ~5 h
python b3_2_gemma4_edge/pq2_guard.py quantize -i <F16-N3A15.gguf> -o <N3A15-PQ2_0.gguf>
python b3_2_gemma4_edge/kld_eval.py --base <F16.gguf> --cand n3a15=<PQ2_0.gguf>:99 --chunks 32 --out <res.json>
python b3_2_gemma4_edge/plot_results.py
```

## 10. Fuentes

- Grafo de referencia: `src/models/gemma4.cpp` y `src/llama-quant.cpp` del fork PrismML de `llama.cpp` (`43f31f4`, ver [`runtime_audit.json`](runtime_audit.json)): reglas de KV compartido (`llama-model.cpp`), `TENSOR_READ_LAZY` del PLE, exclusión de `per_layer_model_proj`.
- Checkpoints: `prithivMLmods/gemma-4-E2B-it-qat-GGUF` (F16 limpio, sin los tensores K/V muertos de las capas compartidas) y `google/gemma-4-E2B-it-qat-q4_0-gguf` (referencia `Q4_0`), en Hugging Face.
- Metodología y cifras de contraste de `Qwen3.5-2B` / `Bonsai 2`: [`../b3_1_hadamard_bonsai/README.md`](../b3_1_hadamard_bonsai/README.md) y [`../INFORME_RESULTADOS.md`](../INFORME_RESULTADOS.md) (sección 8).
