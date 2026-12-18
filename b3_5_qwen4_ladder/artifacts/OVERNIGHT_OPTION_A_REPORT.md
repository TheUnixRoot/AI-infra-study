# Informe Matutino — Opción A: Cirugía MoE 2.ª Generación (Zero-Shot, sin `heal_1c`)

**Fecha:** 2026-12-18  
**Modelo base:** `Qwen4-35B-A3B` (40 capas, 256 expertos/capa, top-8) con PLE compacta fija Ganadora (`B_c = 1,500,000`, `τ = 1`).  
**Reglas cumplidas:** Sin `heal_1c`, sin H100/H200, sin `git push` ni subida a Hugging Face, sin escritura en `C:`, artefactos cerrados de `0`/`1a`/`1b` (`measurements.json` y `gate_verdicts.json`) intactos (`mtime 2026-12-17T18:14:56`), temporales `.tmp/option_a` eliminados.

---

## 1. Resumen Ejecutivo y Decisión del Gate Autónomo (Fase 2)

* **Veredicto Fase 2 (Modal):** **`NO GO`** — **0 jobs de pago lanzados (`$0.00` gastados esta noche)**.
  * **Criterio 1 (`KL_codificacion <= 0.85 * KL_codificacion_1b = 0.31268`):** mejor candidato `K=144` (`1b_optA_v2`) obtuvo **`0.31688`** (**−13,86%** respecto a `1b = 0.36786`; faltaron **0,00420** = 1,14 pp para cruzar el umbral del −15%). **NO CUMPLE**.
  * **Criterio 2 (`KL_all <= 0.255`):** `1b_optA_v2` obtuvo **`0.27431`** (frente a `1b = 0.27399`). **NO CUMPLE**.
* **Tests y verificación local:** `option_a_surgery.py --selftest` + 49/49 tests en verde (`tests.test_b3_5_option_a`, `tests.test_b3_5_ladder`, `tests.test_modal_train`). El test preexistente `test_build_layer_fp32_matches_b3_4_build_layer` de `tests.test_b3_5_b3_4_params` falla de forma previa a esta misión (BF16 vs FP32 en `ladder_eval.py`, archivo no tocado).
* **Gasto Modal acumulado diciembre (`ledger.jsonl`):** **`$2.85`** en 14 entradas (`+$0.00` esta noche) · saldo efectivo libre **`$25.15`** bajo tope de workspace `$28.00` (`$27.15` de `$30.00` de créditos).
* **Espacio libre en `D:`:** **`52.03 GiB`** (`>= 40 GiB` requerido).

---

## 2. Tabla Comparativa Completa en CPU (0 EUR)

Evaluado sobre el hold-out estricto `eval_ids.npy` (`32 × 256 = 8.192` tokens, 8 dominios bilingües ES/EN).

| Peldaño / Variante | `K` | `KL_all` | `KL_cod` (`ES` / `EN`) | `PPL_all` | `PPL_cod` | `top-1` (%) | Capas `V3` fusionadas |
|---|---:|---:|---:|---:|---:|---:|---|
| **`0` (35B Teacher exacto)** | 256 | 0.00000 | 0.00000 | 6.5904 | 6.0586 | 100.00% | — |
| **`1a` (PLE `B_c=1.5M, τ=1`)** | 256 | 0.15724 | 0.22323 (`0.36229` / `0.08417`) | 6.7995 | 6.5860 | 86.63% | — |
| **`1b` (`C5` estático, `α=0.15`)** | 144 | 0.27399 | 0.36786 (`0.48995` / `0.24577`) | 7.1978 | 7.5589 | 82.93% | — |
| **`V1` (`1b_optA_v1`: max-pool + cuota 12 + top-8 bb)** | 144 | 0.28232 | 0.33550 (`0.48949` / `0.18150`) | 7.1938 | 7.1313 | 82.28% | — |
| **`V2` (`1b_optA_v2`: cascada L00→L39 + Ridge local)** | 144 | **0.27431** | **0.31688** (`0.47669` / **`0.15707`**) | **7.0374** | **6.8953** | 82.88% | — |
| **`V3` (`1b_optA_v3`: cascada + HC-SMoE + auto-gate)** | 144 | 0.27431 | 0.31688 (`0.47669` / `0.15707`) | 7.0374 | 6.8953 | 82.88% | **0/40 (0.0%)** |
| **`1b_k96` (`C5` estático, referencia previa)** | 96 | 0.54029 | 0.74303 (`0.92027` / `0.56579`) | 8.7376 | 10.2449 | 75.70% | — |
| **`K=96 COD` (`1b_optA_k96_cod`, V2 solo COD+15% bb)** | 96 | 0.87975 | 0.46046 (`0.64859` / `0.27234`) | 11.4459 | 7.3484 | 69.52% | — (`V2`) |

### Desglose de KL por los 8 dominios

| Variante | `CIENCIA` | `CODIF.` | `DEPORTE` | `ESCRIT.` | `FINANZAS` | `LEGAL` | `LONGEV.` | `NUTRIC.` | `OOD no-COD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1a` (PLE 256)** | 0.14049 | 0.22323 | 0.13827 | 0.19398 | 0.08660 | 0.16586 | 0.15765 | 0.15187 | — |
| **`1b` (`C5` K=144)** | 0.31256 | 0.36786 | 0.20511 | 0.42334 | 0.19034 | 0.25110 | 0.21718 | 0.22441 | — |
| **`V1` (K=144)** | 0.29212 | 0.33550 | 0.24959 | 0.42192 | 0.20688 | 0.27178 | 0.25177 | 0.22897 | 0.27472 |
| **`V2` / `V3` (K=144)** | **0.26787** | **0.31688** | 0.21707 | 0.45107 | **0.18850** | 0.29091 | 0.23135 | 0.23086 | **0.26823** |
| **`1b_k96` (`C5` K=96)** | 0.68467 | 0.74303 | 0.38751 | 0.89565 | 0.36819 | 0.38471 | 0.48293 | 0.37559 | — |
| **`K=96 COD` (V2)** | 1.10286 | 0.46046 | 1.00357 | 0.82698 | 0.58351 | 0.46771 | 1.23865 | 1.35425 | 0.93965 |

---

## 3. Diagnóstico Técnico Capa a Capa

1. **V1 (cobertura sin dilución 1/8):** El cambio de promedio uniforme a `max-pool + cuota=12 + protección top-8 backbone` mejoró inmediatamente `KL_cod` de `0.36786 -> 0.33550` (**−8,80%**) y `PPL_cod` de `7.5589 -> 7.1313`, aunque penalizó ligeramente dominios con mayor dispersión (`DEPORTE`, `LEGAL`, `LONGEVIDAD`), elevando `KL_all` de `0.27399 -> 0.28232`.
2. **V2 (cascada secuencial 48.128 tokens + Ridge + parche de router):**
   * Ridge estuvo **activo en 40/40 capas**, reduciendo el MSE en validación interna entre **1,03% y 7,41%** (mediana **2,63%**, escalas `s_e` en `[0.6123, 1.2466]`).
   * El parche multiplicativo ligero sobre filas del router (`try_gate_row_patch`) no mejoró la validación estricta en ninguna capa (`0/40`), preservando intactas las fronteras de enrutamiento originales.
   * Aunque en `L00–L03` la selección REAP sobre 48.128 tokens partió levemente por detrás en similitud coseno frente a `V1` (135.168 tokens), desde **`L05` hasta `L39`** la cascada secuencial + Ridge remontó y superó consistentemente a `V1` (`cos_final`: `0.91559` vs `0.91022`), bajando `PPL_all` de `7.1978` (`1b`) a **`7.0374`**, `PPL_cod` de `7.5589` a **`6.8953`**, `CODIFICACION.en` a **`0.15707` (−36,1% vs `1b`)** y `KL_cod` a **`0.31688` (−13,86% vs `1b`)**.
3. **V3 (HC-SMoE con alineación SwiGLU + auto-gate):**
   * Sobre los 256 tokens estratificados de sonda por capa, la similitud coseno máxima entre los 112 expertos descartados y los 144 supervivientes fue muy baja: rango **`[0.0294, 0.5157]`**, mediana **`0.0689`** (`mean_max_cos` entre `0.0099` y `0.0483`).
   * Ningún par superó `cos_thresh = 0.70`, activando el **fallback seguro a `V2` en 40/40 capas (`0.0%`)** e impidiendo inyectar ruido de fusión en pesos SwiGLU ortogonales.
4. **Sonda especialista puro `K=96 CODIFICACION`:**
   * Dedicar `K=96` exclusivamente a `CODIFICACION + 15.2% backbone` recortó un **−38,0%** el `KL_cod` respecto al `1b_k96` multi-dominio (`0.74303 -> 0.46046`) e incluso redujo `PPL_cod` a `7.3484` frente a `7.5589` (`1b_k144`), pero quedó muy lejos de `V2 K=144` (`0.31688`) y colapsó los dominios OOD (`KL_ood = 0.93965`, `PPL_all = 11.4459`).

---

## 4. Artefactos Generados y Presupuesto Final

* Implementación y tests: [`option_a_surgery.py`](../scripts/option_a_surgery.py), [`surgery_plan.py`](../ladder/surgery_plan.py), [`test_b3_5_option_a.py`](../../tests/test_b3_5_option_a.py), soporte `--surgery-plan` en [`cpu_surgery.py`](../../infra/modal-train/cpu_surgery.py) y `--suites` en [`gen_eval.py`](../../infra/modal-train/gen_eval.py).
* Resultados y planes compactos conservados (~135 KB):
  * `b3_5_qwen4_ladder/artifacts/ladder_eval_optA_v123.json`
  * `b3_5_qwen4_ladder/artifacts/ladder_eval_optA_k96_cod.json`
  * `b3_5_qwen4_ladder/artifacts/option_a_report.json`
  * `b3_5_qwen4_ladder/data/option_a/{keep_optA_v1_k144.json, plan_optA_v2_k144.*, plan_optA_v3_k144.*, plan_optA_k96_cod.*}`
* Templates Modal sin lanzar (`status: "template"`): `cpu_surgery_optA.json`, `gen_eval_optA.json`.
* Modal `ledger.jsonl`: **14 entradas**, total real diciembre **`$2.85`** (`+$0.00` hoy), **`$25.15`** disponibles sobre tope `$28.00`.

---

## 5. Veredicto Claro: ¿Rescata la Cirugía 2.ª Gen el Código Zero-Shot?

**No.** El experimento falsó las hipótesis más optimistas de forma limpia y cuantitativa:
1. La dilución 1/8 y el error de cascada **eran reales** (`V2` mejora `KL_cod` en −13,86%, `COD.en` en −36,1% y baja `PPL_cod` de 7,56 a 6,90 sin un solo paso de gradiente), pero no explican la brecha completa respecto al teacher/PLE (`1a`: `KL_cod = 0.22323`, `COD.es = 0.36229`). Nótese además que **`CODIFICACION.es` sigue estancado en `0.47669`** (frente a `0.48995` en `1b`), donde `1b` ya fallaba sintaxis y cierre `</think>`.
2. Los 256 expertos de `Qwen4-35B-A3B` muestran una **ortogonalidad estructural muy alta** (mediana de `max_cos = 0.0689`), descartando que la fusión pareada tipo HC-SMoE pueda absorber la masa de los 112 expertos eliminados a `K=144`.
3. Incluso dedicando 96 expertos exclusivamente a código (`K=96 COD`), `KL_cod = 0.46046` empeora frente a `K=144` (`0.31688`), demostrando que la programación y la sintaxis bilingüe requieren una **cola larga de más de 96–144 expertos por capa**.

**Recomendación práctica:** No gastar presupuesto Modal en validar este `20B` en zero-shot. Si se mantiene el peldaño `20B` (`K=144`), partir del plan mejorado **`plan_optA_v2_k144.npz`** (mejor base que `1b` en código y PPL global) e invertir directamente en **`heal_1c`**; o bien evaluar un `K` mayor / pivotar la arquitectura objetivo hacia **micro-LLMs entrenados desde un peldaño menos agresivo (`1a` o `K >= 192`)**.
