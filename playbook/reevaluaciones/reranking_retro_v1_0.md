# Reevaluación retroactiva de los experimentos publicados · `rubric_version` v1.0 · `annex_version` A1

Fecha: 2026-12-21. Modo retro (§8): sin reejecutar, con las medidas existentes. Todas las clases llevan la etiqueta **(retro)**. El grado de uso (P/E/R/Z) no se toca; está en [`grados_de_uso.md`](grados_de_uso.md).
**Propuesta para revisión del dueño:** la clase la emite quien decide la rúbrica. Cada fila indica la confianza y qué dato la cambiaría.

## Resumen

| Artefacto | Clase (retro) | Confianza | Motivo principal |
| :-- | :-: | :-: | :-- |
| Qwen3.5-4B + LoRAs (b3_6) | **C** | media | Gana en coste por LoRA y calidad de dominio; falta la comparación a iso-VRAM |
| Qwen3.5-2B-KLQAT-PQ2_0 | **D** | media | Mejora clara sobre el PTQ sin entrenar, pero por detrás de Ternary-Bonsai-2-2B a igual tamaño |
| Gemma-4-E2B-KLQAT-PQ2_0 | **D** | media | Resultado negativo diagnosticado; el Q4_0 oficial es mucho mejor |
| Qwen4-9B-A3B (v3) | **D** | baja | Poda 256→48 expertos: coherente, pero capacidad al nivel del azar en GPQA |
| Qwen3.5-4B-KLQAT-PQ2_0 | **D** | media | Referencia Q8_0, validada ahora: Q8_0 frente a BF16 da KLD 0,002 |
| Qwen3.5-4B Exp007 (b3_3) | **B** | media | Medido con controles superados: KLD 0,440 frente a 0,534 del punto oficial más cercano (2 MiB mayor) |
| Qwen3-0.6B-Base · PR y GDN (4 modelos) | **G** | media | No se ejecutó el control previo de §3 |
| Gemma 4 26B-A4B podado (b3_8) | **G** | alta | El profesor midió PPL 9686: es el caso que motiva §3 |

Una sola clase B (Exp007), ninguna A y ninguna etiqueta B+. El control del 4B se midió el mismo día: [`control_4b_unsloth.md`](control_4b_unsloth.md).

## Por qué hay tantos G

La regla del modo retro es: **G solo si falta el control (§3) o una REF medida en el mismo harness**. Los controles (b) y (c) no existían cuando se hicieron estos experimentos. Se han medido hoy solo para la familia Qwen3.5-2B en el binario `bin-prism` ([`baseline_qwen35_2b_unsloth.md`](baseline_qwen35_2b_unsloth.md): (b) 0,07 %, (c) KLD 0,00099), por eso los casos del 2B sí son evaluables. Para el 4B se midió después ([`control_4b_unsloth.md`](control_4b_unsloth.md)); para el 0,6B sigue sin medirse.

## Casos

### Qwen3.5-4B + LoRAs (b3_6) · C

- **Evidencia:** veredicto final en [`STAGE3_FINAL_VERDICT.md`](../../b3_6_micro_llm_distill/STAGE3_FINAL_VERDICT.md): FINANZAS 54,67 % en FinQA frente a 15,33 % de `Qwen3.5-4B` virgen (techo `Qwen4-35B` 46,67 %), comparación pareada (McNemar) y coste medido en 1× L4. Contrato de producción en `PRODUCTION_CONTRACT.md`.
- **Por qué C:** gana en el caso de uso declarado (multi-LoRA por dominio en una L4) y hay coste de servir medido (§1).
- **Falta:** comparación a iso-VRAM total con la mejor alternativa con KV cuantizado (§5, clase C); control previo del arnés de tareas. La configuración que sirve hoy es `2/8` LoRAs, no la `3/8` del veredicto.

### Qwen3.5-2B-KLQAT-PQ2_0 · D

- **Evidencia:** 493,3 MiB, PPL 23,2 y KLD ≈ 0,79 frente a la F16 (32 chunks, GTX 1050, `43f31f4`); el PTQ sin entrenar daba PPL 40,6 y KLD 1,29. `Ternary-Bonsai-2-2B` (mismo tamaño): PPL 20,1 y KLD 0,52.
- **Por qué D:** no es A (el Q4_K_M de unsloth tiene KLD 0,0236) ni B+ (la RC a igual tamaño es mejor). Resultado negativo con causa documentada en la ficha: los últimos 127 pasos no mejoraron la métrica.
- **Falta:** el punto oficial más pequeño del 2B (`UD-IQ2_XXS`, ~0,7 GiB) no está medido, así que el caso es `fuera de rango`. Heldout declarado y número de variantes.

### Gemma-4-E2B-KLQAT-PQ2_0 · D

- **Evidencia:** 2,62 GiB, KLD 0,807 frente al Q4_0 oficial de Google (3,12 GiB, KLD 0,059, SameTop 88,0 %). REF: F16 comunitaria del checkpoint QAT de Google; la puerta de identidad pasó (KLD 4e-6, SameTop 99,90 %). Entrenamiento parado por meseta en el paso 300 de 400.
- **Por qué D:** tiene menos VRAM que el Q4_0 oficial, pero calidad mucho peor, así que no es A ni B. La línea PTQ previa está cerrada con resultado negativo y causa documentada (`b3_2_gemma4_edge/README.md`).
- **Falta:** control (c) de Gemma (Q8_0 frente a REF).

### Qwen4-9B-A3B (v3) · D (confianza baja)

- **Evidencia:** poda de `Qwen4-35B-A3B` de 256 a 48 expertos y healing de nivel 1; PPL 2,17× la del profesor; `Q4_K_M` de 5,2 GiB; supera la puerta de coherencia (10/12 correctas, 0 bucles). GPQA Diamond 29,29 % frente a 86,9 % del profesor, casi al nivel del azar.
- **Por qué D:** la causa está diagnosticada (auditoría forense de GPQA en la ficha) y no supera ninguna frontera ni tiene caso C. D exige además hipótesis predeclarada y control superado, y **no he comprobado ninguna de las dos**.
- **Falta:** el control previo no consta (el arnés es capa a capa en fp32, propio). Las cuantizaciones del profesor `Qwen4-35B-A3B` no están medidas, así que el caso no se puede situar frente a la FQ. Confianza baja por estas razones.

### Qwen3.5-4B-KLQAT-PQ2_0 · D (confianza media)

- **Evidencia:** 1,07 GiB, KLD 0,807 (el PTQ sin entrenar daba 1,436) frente a `Ternary-Bonsai-2-4B` (1,19 GiB, KLD 0,506). La ficha declara que la referencia es el `Q8_0`, porque el F16 (8,4 GiB) no cabía en la RAM del portátil.
- **Por qué D:** ya no es G: el control (c) del 4B da KLD 0,00206 para Q8_0 frente a BF16 ([`control_4b_unsloth.md`](control_4b_unsloth.md)), tres órdenes de magnitud por debajo de 0,807, así que medir contra Q8_0 es equivalente a medir contra BF16 a esta escala. No supera a la RC a igual tamaño y la causa está diagnosticada en la ficha.
- **Falta:** el control se midió en llama.cpp oficial y el candidato en el fork PrismML (otro binario): no hay prueba de identidad entre ambos. Confianza media por eso.

### Qwen3.5-4B Exp007 (b3_3) · B (confianza media)

- **Evidencia:** [`control_4b_unsloth.md`](control_4b_unsloth.md): controles (b) y (c) superados; Exp007 (1448 MiB) KLD 0,4402 ± 0,0097 (IC95) y SameTop 68,7 % frente a UD-IQ2_XXS oficial (1450 MiB) KLD 0,5340 ± 0,0112 y 67,2 %. Diferencia pareada ΔKLD = −0,0938, IC95 [−0,1047, −0,0831]; ΔSameTop = +1,47 pp, IC95 [+0,79, +2,14] (`kld_blocks.py`). Cae también por debajo del Q2_K_XL (1851 MiB) en tamaño, aunque pierde en calidad.
- **Por qué B:** punto nuevo de la frontera: ocupa menos que cualquier punto oficial y mejora al más cercano con el IC95 completo. No es A: el punto de calidad ≥ Q4 (Q4_0, 2464 MiB) está muy por delante (KLD 0,040). Sin B+: no se midió `Ternary-Bonsai-2-4B` en este arnés (necesita el fork).
- **Falta:** (1) no hay punto oficial ≤ 1448 MiB (solo los ternarios bajan de ahí): la comparación es con el más cercano por arriba, 2 MiB mayor; el dueño confirma que esa es la lectura buscada; (2) tamaño en disco, no VRAM (el dueño indica que suelen ir asociados; no medido); (3) un único corpus (WikiText-2, inglés).

### Qwen3-0.6B-Base · Power Retention y Gated DeltaNet (cuatro modelos) · G

- **Evidencia:** [`c3_power_retention_fase1.typ`](../../docs/pdf/sections/c3_power_retention_fase1.typ): el híbrido GDN 3:1 recupera el 93 % de passkey (73 % a 32K) con el decode más rápido a 128K; los modelos 100 % de estado fijo no recuperan contexto largo. REF: el base en el mismo arnés propio.
- **Por qué G:** no se ejecutó el control de §3. La clase provisional era C, pero C exige además la comparación a iso-VRAM con KV cuantizado o ventana deslizante, que no se midió.
- **Cambiaría con:** el control en ese arnés y la tarea de recuperación del Anexo A (RULER v1 a 4K y 32K), con el caso de uso declarado antes. Alcance: solo 0,6B.

### Gemma 4 26B-A4B podado (b3_8) · G

- **Evidencia:** el profesor sin podar midió PPL 9686 (esperado 15–30) en H100, y los planes podados puntuaron mejor que él. `K37` verificado en `llama.cpp`: PPL 26226 frente a 27,08 del `E4B` Q4_0.
- **Por qué G:** control (b) fallido. Es el caso real que cita §3. Línea cerrada.

## Pendiente

1. **Medir VRAM** de Exp007 y UD-IQ2_XXS para cerrar la limitación de tamaño en disco de la clase B.
2. **Identidad entre el fork PrismML y llama.cpp oficial** en el 4B, para firmar el D del 4B KLQAT con confianza alta.
3. **Punto oficial más pequeño del 2B** (`UD-IQ2_XXS`): resuelve el `fuera de rango` del 2B KLQAT.
4. **Control del 0,6B** y comparación a iso-VRAM para los casos C y G restantes.
