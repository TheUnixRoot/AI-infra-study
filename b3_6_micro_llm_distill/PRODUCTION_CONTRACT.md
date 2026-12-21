# Contrato investigación → producción (B3.6)

Este repositorio es de **investigación**: produce pesos, adaptadores y mediciones. **No sirve tráfico.** Lo que sirve en producción vive en
`topology-moe-gateway` (privado), y la fuente de verdad de *qué modelo y qué proveedor atiende cada tier* es allí
`docs/SERVING_MATRIX.md`. Esta página fija qué consume producción de aquí, para que ambas partes no se vuelvan a pisar.

Estado a **2026-12-19**. Si algo de lo siguiente cambia en producción, se actualiza primero la matriz del gateway y después esta página.

## 1. Qué consume producción

| Pieza | Valor | Origen de la cifra |
|---|---|---|
| Modelo base | `Qwen/Qwen3.5-4B` (`Apache-2.0`), FP8 online (`--quantization fp8`) | `README.md` §1 |
| Adaptadores activos | **`2/8`**: `lora_finanzas_sft`, `lora_ciencia` (`r=32`, `attn+GDN+MLP`). `NUTRICION` y el resto de dominios van en `base` | `README.md` §3, `artifacts/b4_gating_decision.json` |
| GPU y escala | `1× L4`, `$0,74/h`, `scaledown_window=90`, `max_containers=1`, `--max-loras 4`, `max_model_len=8192` | `README.md` §1, `serving/_common.py` del gateway |
| Pesos en Modal | Volume `qwen4-ladder`: `/vol/b3_6/models/Qwen3.5-4B` y `/vol/b3_6/loras/<adaptador>` | `serving/_common.py` del gateway |
| App y secreto | App `qwen4-vllm`, Modal Secret `qwen4-gateway` (`GATEWAY_SECRET`) | `serving/modal_vllm.py` del gateway |
| Arranque en frío | `20,54 s` de media con GPU Snapshot en la sonda aislada (3 LoRAs, `1,12 s` server-side); `14,21 s` hasta el primer token en el *smoke test* de producción (2 LoRAs) | `artifacts/snapshot_probe_b1.json`, `artifacts/prod_smoke_b1.json` |
| Calidad | `macro_qa` `66,452 %` (6 suites, `2.195` ítems), a `−2,20 pp` del profesor `Qwen4-35B-A3B` | `README.md` §2, `STAGE3_FINAL_VERDICT.md` (histórico) |

## 1.b Contexto largo (B3.9, 2026-12-20)

- **Producción consume:**
  - la ventana de 262.144 tokens;
  - KV fp8;
  - los flags del planificador (`--max-num-batched-tokens 4352 --long-prefill-token-threshold 2176 --prefix-cache-retention-interval 2176 --prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint`, `--gpu-memory-utilization 0.87`);
  - dos ficheros de vLLM parcheados: `b3_9_long_context/patches/triton_attn/flashinfer.py` y `patches/gdn_ckpt/scheduler.py`, commit d399b45, con `VLLM_SM89_FP8KV_PREFILL_FA2=1` y `VLLM_GDN_CKPT_INTERVAL=-1`.
- **Evidencia:** `b3_9_long_context/artifacts/probe_final_262k.json` (G4-262K: base pasa; LoRA a +29/+49 ms del SLO, aceptado por el operador) y `probe_3i.json` / `probe_ab_80k.json` (paridad y test de GPU del parche).
- **No garantiza** la calidad de los LoRA por encima de ~8k tokens, que no se ha medido.

## 2. Qué **no** garantiza esta investigación (deuda abierta)

- **SLOs:** no hay TTFT, latencia entre tokens ni *goodput* medidos bajo carga interactiva. Los `646 tok/s` de la tabla de rendimiento son un benchmark por lotes
  (`1.091 s`, `248.450` tokens), **no** capacidad de producción.
- **Ventana de contexto:** `8.192` tokens (límite seguro `6.656`). Ningún agente (system prompt de ~8.000 tokens) cabe en este servidor.
- **Integridad de adaptadores:** el hash (`sha256`) de cada LoRA desplegado no está registrado. Pendiente: calcularlo en el Volume y anotarlo aquí.
- **VRAM:** no hay alerta ni acción automática al acercarse al 92 % de VRAM.
- El detalle y la hoja de ruta de estas deudas están en `docs/SERVING_MATRIX.md` del gateway (TD-1 a TD-5).

## 3. Reglas de la frontera

1. **Las cifras fluyen en un solo sentido:** de `artifacts/` de este repo hacia producción. El gateway no copia a mano números de aquí: los cita con su fichero.
2. **Un informe de fase es una foto.** `STAGE*_VERDICT.md` describe lo medido en su fecha; si producción cambia (p. ej. `3/8` → `2/8`), el informe lleva un banner de "histórico" en
   lugar de reescribirse, y la cifra vigente vive en este contrato.
3. **Dos ledgers de Modal, un solo crédito:** `infra/modal-train/ledger.jsonl` (B3.5, `$2,85` reales) y `b3_6_micro_llm_distill/ledger_b.jsonl` (B3.6, `$8,18` acumulados incluido el
   despliegue). El gasto del mes se concilia sumando ambos contra el panel (`$11,03` en diciembre, bajo el tope operativo de `$28` del crédito Starter de `$30`).
4. **Nada de este repo se despliega con un `git push`.** El despliegue se hace desde `topology-moe-gateway/serving/` y con OK explícito.

- 2026-12-21 (B3.9 Fase 4b, G4-LORA-LONG): exactitud de recuperación a 262k: base 0,90, finanzas 0,75, ciencia 0,80; 1,00 en todos hasta 128k. El operador mantiene los LoRA en toda la ventana, sin enrutado por longitud.
