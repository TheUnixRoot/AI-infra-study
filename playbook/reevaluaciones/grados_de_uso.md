# Grados de uso de los artefactos existentes (rúbrica §5.1)

Estado fechado. Cada cambio de grado se añade como línea nueva con su fecha; no se reescriben las anteriores.
La **clase** (§5) es provisional hasta congelar la rúbrica y completar los datos de cada caso (ver §8 de `RUBRICA.md`); aquí solo se recogen los grados que ha decidido el dueño.

| Artefacto | Grado | Fecha | Clase (retro, provisional) | Nota |
| :-- | :-: | :-- | :-- | :-- |
| Qwen3.5-4B + LoRAs (b3_6, en producción) | **P** | 2026-12-20 | C | Contrato en `b3_6_micro_llm_distill/PRODUCTION_CONTRACT.md` |
| Qwen3.5-4B Exp007 (b3_3) | **E** | 2026-12-20 | B o G | Falta un Q4 oficial de Qwen3.5-4B medido en el mismo harness |
| Qwen3-0.6B-Base · Power Retention y Gated DeltaNet (100 % e híbridos 3:1) | **R** | 2026-12-20 | C | Alcance: solo 0,6B; no se extrapola a escalas mayores |
| Qwen4-9B-A3B (b3_4) | **R** | 2026-12-20 | D | Línea sin entrenamiento cerrada (`COHERENT: false`) |
| Gemma-4-E2B-KLQAT-PQ2_0 (b3_2) | **R** | 2026-12-20 | D | Decidido R (antes se planteó Z); publicado en HF, sin cambios en su ficha |
