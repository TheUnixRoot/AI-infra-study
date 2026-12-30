# Artefactos consolidados · Atención lineal en `Qwen3-0.6B-Base` (`PR` vs `GDN` vs `GDP`, cerrado)

Carpeta ligera (`~220 KB`, sin pesos `.safetensors` ni código duplicado) que respalda el informe técnico cerrado
[`c3_power_retention_fase1.typ`](../../docs/pdf/sections/c3_power_retention_fase1.typ) y la sección 18 de
[`INFORME_RESULTADOS.md`](../../INFORME_RESULTADOS.md).

## Publicación en Hugging Face (pesos BF16 + código + `metrics/` completos, Apache-2.0)

- **Colección (6 modelos):** [`Theunixroot/power-retention-vs-gated-deltanet-qwen3-06b`](https://huggingface.co/collections/Theunixroot/power-retention-vs-gated-deltanet-qwen3-06b-6b2386083ebb56856eb8ebea)
- **Fase 1 (100 % lineal, 28/28):**
  - [`Qwen3-0.6B-Base-PowerRetention-100`](https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-PowerRetention-100)
  - [`Qwen3-0.6B-Base-GatedDeltaNet-100`](https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-GatedDeltaNet-100)
  - [`Qwen3-0.6B-Base-GatedDeltaProduct-100-v2`](https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-GatedDeltaProduct-100-v2)
- **Fases 2–3 (híbridos 3:1, 21 lineales + 7 softmax en `[3,7,11,15,19,23,27]`):**
  - [`Qwen3-0.6B-Base-PowerRetention-Hybrid-3to1`](https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-PowerRetention-Hybrid-3to1)
  - [`Qwen3-0.6B-Base-GatedDeltaNet-Hybrid-3to1`](https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-GatedDeltaNet-Hybrid-3to1)
  - [`Qwen3-0.6B-Base-GatedDeltaProduct-Hybrid-3to1-v2`](https://huggingface.co/Theunixroot/Qwen3-0.6B-Base-GatedDeltaProduct-Hybrid-3to1-v2)

## Contenido de esta carpeta

| Fichero | Contenido |
| :--- | :--- |
| `fase1_comparativa.json` | Tabla consolidada de las 8 configuraciones (`base`, PR, GDN, GDP v1/v2), `state_tracking_v1`, paridad Windows nativo y bloque `cost_eur_gdp` |
| `comparativa_gdp.md` | Tabla Markdown generada automáticamente desde `fase1_comparativa.json` |
| `forensics_32k_v1.json` | Autopsia causal `32K` en CPU FP32 de `gdp_hybrid_3to1` v1 (`tanda3a`, `beta_scale=2.0`) |
| `check_gdp_kernel_v2_{hybrid,full}.json` | Verificación `fla-core 0.6.1` `route_a` + sonda de caché `torch.float32` en H100 |
| `nsys_gdp_{hybrid_3to1,100}_v2_kern_sum.csv` | Sumarios de kernels CUDA `nsys` a `32K` + 16 pasos de *decode* |
| `bench_edge_2gb_gdp_v1_gdph31.json` | Benchmark GTX 1050 (2 GB, Windows nativo) de `gdp_hybrid_3to1` v1 |
| `bench_edge_2gb_gdp_v2_{gdph31,gdp28}.json` | Benchmarks GTX 1050 (2 GB, Windows nativo) de `gdp_hybrid_3to1_v2` y `gdp_100_v2` |
| `bench_edge_2gb_gdn_win_{gdnh31,gdn28}.json` | Baselines GTX 1050 en Windows nativo para `gdn_hybrid_3_1` y `gdn_100` (paridad frente a Docker/WSL2) |

*Procedencia:* el código experimental de conversión y el fork `sm_61` de `retention` vivieron en un repositorio local auxiliar (`power-retention-sm61`, sin remoto GitHub); los `.py` ejecutables de cada variante están publicados junto a sus pesos y `metrics/` en Hugging Face.
