# Programa OFFLINE (0 € de GPU de pago) de los modelos restantes

Decisión del usuario (2026-12-07): preparar **todo lo que no necesita GPU de pago** para los modelos que quedan, con la API de Anthropic como **validador** de lo que escribe el manager.

## Roles

| Rol | Quién | Qué hace |
| :-- | :-- | :-- |
| **Manager** | Claude Code (esta sesión) | Escribe y **ejecuta** los scripts en local; decide; verifica cada incidencia del validador contra el código/salida antes de actuar |
| **Validadores** | API de Anthropic (`research_chatroom/api_validator.py`, Sonnet) | Solo LECTURA y sin herramientas: reciben scripts + salidas de una fase y devuelven un veredicto JSON. **Pueden equivocarse**: su veredicto es una segunda opinión, no una prueba |
| **Senior** | Subagente **Opus** (uno a la vez) | Se levanta solo si el chequeo de salud (cada 2 h) da WARN/FAIL: diagnostica, corrige y verifica |

## Presupuesto

- **Tope fijo de la sesión: 40 € de API en total** (`room_state/session_budget.json`). Los 15,77 € ya gastados por W1 (9,10) y W2 (6,67) cuentan dentro; quedan ~23 € antes del corte duro (97 %). Una revisión de un fichero pequeño cuesta ≈ 0,04 €.
- Los subagentes Opus de Claude Code no se miden en este ledger (van por el plan del usuario).
- **0 € de GPU de pago** en este programa. Cualquier `run.ps1 -Up` sigue exigiendo preflight + OK explícito del usuario.

## Reglas de seguridad (heredadas)

`C:` prohibido (<2 GiB libres) · todo en `D:` con `PYTHONUTF8=1` · un contenedor CUDA a la vez y **nunca solapado con un trabajo de mucha RAM** (historial de pantallazos azules con Docker) · no tocar `Qwen4-9B` (v1), `Exp 007` ni `b3_6_prelude_prune_n3a1/` · sin `git push` · sin imprimir claves · sin resultados simulados.

## Protocolo de una fase

1. El manager escribe los scripts y los ejecuta en local. 2. Guarda las salidas en ficheros. 3. `api_validator.py --phase <id> --files ... --outputs ... --rubric ...`. 4. El manager verifica las incidencias (blocker/major) contra el código; corrige y, si lo corregido es sustancial, vuelve a validar (máx. 2 rondas por fase). 5. Se anota el resultado en `room_state/offline_program_state.json`. 6. Commit local.

## Temporizador

Cada 2 h (`trig_01BeCmmYhWpjJk3Xn4dCqATR`): `health_check.py` comprueba API (llamada mínima), ledger, disco, Docker, servidores de Scaleway y validaciones recientes. OK → informe breve. WARN/FAIL → **un** subagente Opus con la misión de diagnosticar, arreglar y verificar (sin GPU de pago, sin superar 40 €, sin borrar artefactos protegidos).

## Presupuesto de disco (D: libre ≈ 55 GiB; ≈ 66 GiB tras limpiar mis ficheros de verificación)

| Fase | Descargas / ficheros grandes | Pico estimado |
| :-- | :-- | --: |
| A · Qwen3.5-4B | F16 7,85 (ya hecho en HF: `titan0115/Qwen3.5-4B`) + estudiante N3A-1 F16 7,85 + `PQ2_0` ~1,1 + logits base 32 chunks ~3,8 | ≈ 21 GiB |
| B · Gemma 4 E2B | F16 8,6 (QAT GGUF de Google) + estudiante F16 8,6 + `PQ2_0` ~2,6 + logits | ≈ 25 GiB |
| C · Gemma 4 E4B (solo puerta física) | F16 ~15 + 2-3 variantes `PQ2_0`/`Q4_0` (3-4 GiB c/u) | ≈ 28 GiB |
| D · Gemma-4-26B-A4B MoE | **streaming**: nunca se guarda el original (48 GiB); salida BF16 ~17 GiB + estadísticas | ≈ 20 GiB |

Se ejecutan **en serie** y, al cerrar cada una, se liberan los F16 regenerables (los del bucle de entrenamiento se conservan hasta que se haya entrenado).

## Fases

### A · Qwen3.5-4B N3A-1 `PQ2_0` frente a `Ternary-Bonsai-2-4B` (código ya existente; sobre todo ejecución)
Gates (a 0 €): (1) F16 descargado y SHA registrado; (2) calibración 4B con los 4 tokens especiales; (3) orden de cabezas V (`tiled`/`grouped`) decidido con `--verify-fp16` frente a los logits base (puerta de A1 pendiente); (4) GPTQ N3A-1 4B (GTX 1050, **horas**) → `PQ2_0`; (5) medición en el mismo arnés que el 2B (32 chunks, `tg128`, duelo) contra `Ternary-Bonsai-2-4B` (ya en disco); (6) VRAM pico en la GTX 1050 ≤ 1,90 GiB a `-c 2048` (estimado 2,01 a `-ub 512`: probar `-ub 128/256`, KV `q8_0`); (7) paquete listo para KL-QAT 4B (`--embd-mode scales`, el 4B no cabe en 80 GiB con el embedding completo): `DATA/` reutilizable (mismo tokenizador 248k).

### B · Gemma 4 E2B: ternario `N3A-1.5` → KL-QAT (código NUEVO)
Reutiliza `b3_2_gemma4_edge/` (`gemma4_ref.py`, `gptq_gemma4.py`, gates de paridad) y el motor KL-QAT validado. Trabajo nuevo: forward **diferenciable** de Gemma 4 (PLE, 20 de 35 capas con KV compartido, QK-Norm, pre/post-norm, softcap), STE exacto a `PQ2_0` sobre las proyecciones del decoder (PLE y `token_embd` en `Q6_K`), exportador de cero fuga, Gate 0 y estimación de VRAM. Gate: paridad del forward diferenciable con `llama.cpp` (coseno > 0,999) antes de cualquier otra cosa.

### C · Gemma 4 E4B (condicional a B + puerta física a 0 €)
Solo la puerta: qué configuración cabe entera con `-ngl 99` en 2 GB (`token_embd` en `PQ2_0` o `Q4_0`, KV `q4_0` con Hadamard). Sin esa puerta no se prepara el entrenamiento.

### D · Gemma-4-26B-A4B MoE: poda + healing (código NUEVO, en streaming)
Corte parametrizable (32 expertos ≈ 7,5B texto, o 40 ≈ 9,0B). Reglas heredadas de Qwen4: selección por hits top-8 / REAP (nunca por masa softmax), router y normas intactos, encoder de visión fuera del GGUF de texto, evaluación capa a capa en CPU sin cargar el modelo entero. Antes de escribir código: leer la configuración y el modelo de `transformers` de Gemma 4 y fijar en un documento los nombres de tensores y las dimensiones reales.

## Honestidad sobre el alcance

Esto son **varios días de trabajo**, no 3-4 horas. En las primeras horas el objetivo realista es: infraestructura (hecha), plan validado, **Fase A hasta la GPTQ en marcha** y el diseño de B y D revisado. B y D son código nuevo y no se darán por hechas sin sus gates. Cada fase deja un estado en `room_state/offline_program_state.json` para que el temporizador y el usuario sepan en qué punto está.

## Comparación entre familias (reglas del usuario)

No se comparan PPL/KLD brutos entre tokenizadores distintos (248k Qwen vs 262k Gemma): el arnés cruzado mide siempre **bits por byte** sobre el mismo texto, una batería fija (`--temp 0`) y la huella real en la GTX 1050 (VRAM pico, RAM de PLE, `tg128`).
