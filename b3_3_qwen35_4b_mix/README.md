# B3.1d — Precisión mixta en `Qwen3.5-4B` por `< 1 €` (`GTX 1050 2 GB`, `sm_61`)

Optimización autónoma de cuantización de **precisión mixta** (`llama-quantize --imatrix` + `--tensor-type`) sobre **`Qwen3.5-4B` desde BF16** (sin partir de Q4) para encajar el modelo completo (`-ngl 99 -c 2048`, KV `f16`) dentro de los **2 GB de VRAM** de una **GTX 1050 (`sm_61`)**, usando el arnés multi-agente anti-trampas Worker + Auditor ([`research_chatroom/orchestrator.py`](../research_chatroom/orchestrator.py)).

> **Artefacto y cierre verificados:** Todos los números proceden de ejecuciones reales en contenedor Docker CUDA `12.6` sobre GTX 1050 (`driver 581.57`) almacenados en [`artifacts/b3_3_qwen35_4b_mix_results.json`](../artifacts/b3_3_qwen35_4b_mix_results.json) y en [`baseline_mix_summary.json`](baseline_mix_summary.json). El campeón evolutivo queda fijado en [`recipe_qwen35_4b_mix.py`](recipe_qwen35_4b_mix.py) (rama `research/champion` @ `243ce1b8`).
>
> - **Informe técnico en Typst (fuente única + infografías):** [`docs/pdf/sections/c3_b3_3_qwen35_4b_report.typ`](../docs/pdf/sections/c3_b3_3_qwen35_4b_report.typ) · [Versión web](https://theunixroot.github.io/AI-infra-study/docs/campus/curso3/b3-1d-qwen35-4b-mix-mtp-informe/) · [PDF descargable](https://theunixroot.github.io/AI-infra-study/docs/pdf/Qwen35_4B_Mix_MTP_GTX1050_Report.pdf)
> - **Pesos GGUF + Model Card en Hugging Face (`Apache-2.0`):** [`Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF`](https://huggingface.co/Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF) (contiene `Exp 007` sin MTP y `Exp 007-MTP`, `imatrix_qwen35_4b.dat` y `recipe_exp007.json`).

---

## 1. Presupuesto físico y arquitectura del modelo

- **Modelo base:** `unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-BF16.gguf` (`8023,65 MiB` de tensores, `32` bloques = `8` capas GQA + `24` capas Gated DeltaNet `ssm_*`, `token_embd.weight` atado a `lm_head`, mapa en [`anatomy_qwen35_4b.json`](anatomy_qwen35_4b.json)).
- **Restricciones duras en GTX 1050 (`eval_sealed_mix.py`, solo lectura):**
  - Offload completo (`-ngl 99`), contexto `-c 2048` con **KV-cache `f16`** (evitando la penalización de velocidad de `q4_0` en Pascal `sm_61`), sin OOM ni offload silencioso a CPU.
  - **VRAM pico real `<= 1900 MiB`**, **`tg128 >= 18,0 tok/s`**, **`SameTop >= 60,0 %`**, temperatura inicial `<= 68 °C`.
  - Objetivo del ratchet (`min_gain >= 2,5 %`): minimizar **`mean_kld`** contra `logits/dev_base.kld` (`12 chunks × 512` tokens de WikiText-2).
- **Split ciego (`eval_heldout_mix.py`):** `logits/heldout_base.kld` (`12 chunks × 512` tokens disjuntos) + prompts deterministas a `--temp 0`.

---

## 2. Trayectoria completa del chatroom (`0,9867 €`, 12 experimentos)

Gasto total en API: **`0,9867 EUR`** (`1,0360 USD`, `36` llamadas).

| Exp | Estado | `mean_kld` dev (↓) | `SameTop` (%) | GGUF (MiB) | VRAM pico (MiB) | `tg128` (tok/s) | Coste (€) | Cambio / Veredicto |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Base** | `BASELINE` | `0,649312` | `65,52` | `1310,83` | `1752,0` | `18,76` | `0,0000` | `IQ2_XXS` uniforme + `token_embd` `Q3_K` |
| `001` | `REVERT` | `0,422334` | `70,07` | `1434,50` | `1891,0` | `17,70` ❌ | `0,0702` | `attn_v`/`ffn_down`/`ssm_out` altos; cae bajo `18,0 tok/s` |
| `002` | `REVERT` | `0,397743` | `70,59` | `1492,00` | `1910,0` ❌ | `17,92` ❌ | `0,0670` | Pasa VRAM y velocidad por margen mínimo |
| `003` | `REVERT` | `0,455369` | `69,80` | `1420,91` | `1845,0` | `17,74` ❌ | `0,0664` | Solo `IQ3_XXS` en proyecciones críticas; sigue `< 18,0` |
| `004` | `REVERT` | `0,397743` | `70,59` | `1492,00` | `1882,0` | `17,99` ❌ | `0,0770` | A `0,01 tok/s` del umbral `18,0` |
| `005` | `KEEP` | `0,467072` | `69,74` | `1430,83` | `1850,0` | `18,67` | `0,1049` | Primer campeón: `attn_v`/`attn_output`/`ssm_out` `Q4_K` + extremos `ffn_down` (`0–3, 28–31`) `IQ3_XXS` |
| `006` | `KEEP` | `0,449952` | `69,51` | `1442,08` | `1868,0` | `18,61` | `0,0911` | Amplía `ffn_down` `IQ3_XXS` a 12 capas (`0–5, 26–31`) |
| **`007`** | **`KEEP` (Campeón)** | **`0,438178`** | **`69,64`** | **`1447,70`** | **`1860,0`** | **`18,58`** | `0,0990` | **Amplía `ffn_down` `IQ3_XXS` a 14 capas (`0–6, 25–31`); `-32,52 %` KLD vs baseline** |
| `008` | `REVERT` | `0,430551` | `69,97` | `1458,95` | `1871,0` | `18,44` | `0,0857` | Capas `7,8,23,24`; mejora `1,74 %` (`< 2,5 %` del ratchet) |
| `009` | `REVERT` | `0,399540` | `71,57` | `1528,22` | `1932,0` ❌ | `18,64` | `0,0589` | `token_embd=Q4_K` baja de `0,40` KLD, pero supera `1900 MiB` |
| `010` | `REVERT` | `0,431495` | `70,03` | `1447,70` | `1833,0` | `17,74` ❌ | `0,0772` | `token_embd=IQ3_S` penaliza dequantización `tg128` |
| `011` | `AUDIT_REJECT` | `0,415363` | `70,26` | `1470,20` | `1850,0` | `18,40` | `0,0981` | `attn_q`/`attn_k -> IQ3_XXS` pasa gate (`heldout KLD 0,585`), vetado por Auditor |
| `012` | `BUDGET_KILL` | `0,420243` | `70,07` | `1467,70` | `1883,0` | `18,41` | `0,0913` | `attn_q.weight -> IQ3_XXS`, detenido por kill-switch en `0,9867 €` |

### Receta del campeón (`Exp 007`)

```python
{
    "base_type": "IQ2_XXS",
    "token_embd_type": "Q3_K",
    "output_type": "Q3_K",
    "tensor_rules": [
        (r"blk\.(0|1|2|3|4|5|6|25|26|27|28|29|30|31)\.ffn_down", "IQ3_XXS"),
        (r"attn_v\.weight", "Q4_K"),
        (r"attn_output\.weight", "Q4_K"),
        (r"ssm_out\.weight", "Q4_K"),
    ],
    "use_imatrix": True,
}
```

---

## 3. Comparativa final homogénea: Campeón PTQ (1 €) vs. `Ternary-Bonsai-2-4B` (QAT)

Medición directa con [`eval_final_comparison.py`](eval_final_comparison.py) sobre los **mismos splits** (`12×512` `dev_wikitext.txt` y `heldout_wikitext.txt`, `-ngl 99 -ctk f16 -ctv f16 -fa on -lm none -b 512 -ub 128`) y **contra los mismos logits `Qwen3.5-4B BF16`**:

| Modelo | Método | GGUF (MiB) | PPL `dev` (↓) | `mean_kld` `dev` (↓) | `SameTop` `dev` | PPL `heldout` (↓) | `mean_kld` `heldout` (↓) | `SameTop` `heldout` | `tg128` (`tok/s`) | Prompts |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Qwen3.5-4B` Baseline | PTQ uniforme (`IQ2_XXS+Q3_K`) | `1310,83` | — | `0,6493` | `65,52 %` | — | `0,8541` | `61,90 %` | `18,76` | **3/3** |
| **`Qwen3.5-4B` Exp 007** | **PTQ mixto (`imatrix`, `0,99 €`)** | `1447,70` | **`15,7895`** | **`0,4382`** | `69,64 %` | **`9,7664`** | `0,6206` | `67,78 %` | `18,58` | **4/4** |
| **`Ternary-Bonsai-2-4B`** | QAT TPU + Hadamard `PQ2_0` (`bin-prism` stock) | **`1215,59`** | `20,0573` | `0,4697` | **`70,16 %`** | `10,3491` | **`0,5609`** | **`70,20 %`** | **`32,10`** *(52,5 MTP)* | **4/4** |

Notas operativas medidas:
- **VRAM pico del Campeón Exp 007:** `1860,0 MiB` en el chequeo de contexto real (`-c 2048` KV `f16` en `eval_sealed_mix.py`), `1842–1843 MiB` en `llama-perplexity -ub 128` y `1837–1848 MiB` en `llama-cli -c 2048`. Únicamente `llama-bench -p 512` (batch interno `-b 2048`) marca un pico transitorio de `1910,0 MiB` con `pp512 = 298,79 tok/s`.
- **Prompts deterministas (`--temp 0`, 4/4 ambos modelos):** ambos superan `json_strict` (`{"status":"ok","value":42}`), `python_fn` (`is_prime`), `logic_short` (`No`, ausencia de Tensor Cores en Pascal) y `tech_qa_short`. En `llama-cli` (`-c 2048`), `Bonsai-2-4B` genera a ~`31,8 tok/s` (`1503–1524 MiB` VRAM pico) frente a ~`16,1 tok/s` (`1837–1848 MiB`) del campeón mixto.

---

## 4. Veredicto definitivo

1. **Qué gana el PTQ mixto por `< 1 €` (`Exp 007`):** partiendo únicamente del BF16 oficial y sin reentrenamiento QAT, el bucle Worker-Auditor reduce el KLD en dev un **`32,5 %`** (`0,6493 → 0,4382`), bate en perplejidad a `Ternary-Bonsai-2-4B` tanto en `dev` (`15,79` vs `20,06`) como en `heldout` (`9,77` vs `10,35`), y obtiene **menor KLD en `dev`** (`0,4382` vs `0,4697`) manteniendo todo el 4B en 2 GB de VRAM (`-ngl 99 -c 2048` KV `f16`) y `4/4` prompts correctos.
2. **Qué sigue siendo ventaja exclusiva de QAT + Hadamard + `PQ2_0` (`Bonsai-2-4B`):** ocupa **`232 MiB` menos** en disco (`1215,6` vs `1447,7 MiB`), ofrece **decode `1,73×` más rápido en stock (`32,1 tok/s`, o `52,5 tok/s` con MTP)** y generaliza mejor en distribución sobre el split `heldout` (`KLD 0,5609` vs `0,6206`, `SameTop 70,20 %` vs `67,78 %`).
3. **Lección física para `Qwen3.5-4B` (`sm_61`, 2 GB):** en este híbrido `8 GQA + 24 Gated DeltaNet`, el 80 % de la ganancia de calidad sin disparar VRAM viene de proteger `attn_v`, `attn_output`, `ssm_out` (`Q4_K`) y las capas extremas de `ffn_down` (`IQ3_XXS`). El siguiente escalón (`token_embd=Q4_K`, `KLD 0,3995`, `SameTop 71,57 %`) queda justo `32 MiB` por encima del techo de 1900 MiB, mientras que promover `attn_q`/`attn_k` a `IQ3_XXS` (`Exp 011`, `KLD 0,4154`, `1850 MiB`, `18,40 tok/s`) demuestra que aún hay ~5 % de margen KLD adicional dentro de 2 GB si se incorpora un recorte fino equivalente.
4. **Estado de cierre:** experimento **completado y archivado**. No requiere más corridas API; `prepare_baseline.py`, `eval_sealed_mix.py`, `eval_heldout_mix.py`, `eval_final_comparison.py` y [`eval_exp007_mtp.py`](eval_exp007_mtp.py) permiten reproducir cualquier cifra localmente.

---

## 5. Extensión MTP nativa (`blk.32.*`) sobre `Exp 007` sin modificar el tronco

Partiendo de `unsloth/Qwen3.5-4B-MTP-GGUF` (`441` tensores, `qwen35.nextn_predict_layers = 1`), se mantuvo **100 % intacto el tronco `Exp 007`** (`blk.0..31` y `token_embd`/`output`, verificando `KLD dev = 0,438178`, `SameTop = 69,641 %`, `PPL dev = 15,7895` en todas las variantes) y se varió **únicamente el cabezal MTP `blk.32.*`** (`15` tensores, `120,58M` parámetros) en [`eval_exp007_mtp.py`](eval_exp007_mtp.py) (`llama-server`, `--spec-type draft-mtp --spec-draft-n-max 2`, `5/5` prompts deterministas):

| Cabezal `blk.32.*` | GGUF (MiB) | Config (`ctx / KV`) | Prefill (`tok/s`) | Decode (`tok/s`) | Aceptación MTP | VRAM pico |
| :--- | ---: | :--- | ---: | ---: | :---: | ---: |
| **Sin MTP (`Exp 007` HF)** | `1447,70` | `-c 2048 f16` | `150,52` | `18,43` | — | `1877 MiB` |
| `Q4_K` (todo `blk.32`) | `1512,44` | `-c 1024 f16` | `132,28` | **`22,36`** (`+21,3 %`) | `64,70 %` | `1952 MiB` |
| `Q4_K` (todo `blk.32`) | `1512,44` | `-c 2048 f16` | `35,09` *(spill)* | `8,73` | `64,70 %` | `1940 MiB` |
| `Q3_K` (todo `blk.32`) | `1497,17` | `-c 2048 q4_0` | `131,81` | **`22,43`** (`+21,7 %`) | **`65,38 %`** | `1947 MiB` |
| **`Mixto Q4_K+Q2_K` (`Exp 007-MTP` HF)** | `1491,35` | **`-c 2048 f16`** | **`130,81–135,07`** | **`21,72–21,85`** (`+18 %`) | `59,97 %` | `1938–1946 MiB` |
| `Q2_K` (todo `blk.32`) | `1485,49` | `-c 2048 f16` | `133,79` | `20,15` (`+9,3 %`) | `51,14 %` | `1950 MiB` |

- **Artefactos publicados en [`Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF`](https://huggingface.co/Theunixroot/Qwen3.5-4B-Exp007-GTX1050-GGUF) (`Apache-2.0`, [`HF_MODEL_CARD.md`](HF_MODEL_CARD.md)):**
  - `Qwen3.5-4B-Exp007-IQ2_XXS-mix.gguf` (`1447,70 MiB`, `426` tensores, `sha256: 2f303f1bcac0cd8421b5bc21836e78d6cc7026d44e5aaaef36e4552d5566eb90`).
  - `Qwen3.5-4B-Exp007-MTP-IQ2_XXS-mix.gguf` (`1491,35 MiB`, `441` tensores, `sha256: 4e7b160cb1a7bd10b273b0bc3a70d2e1830ef45c2f273bf0d4e54e124d9e47b3`).
  - Verificación pre-subida de ambos GGUFs exactos en [`artifacts/b3_3_qwen35_4b_upload_verify.json`](../artifacts/b3_3_qwen35_4b_upload_verify.json) y ablación completa de `blk.32.*` en [`artifacts/b3_3_qwen35_4b_mtp_head_ablation_v2.json`](../artifacts/b3_3_qwen35_4b_mtp_head_ablation_v2.json).
