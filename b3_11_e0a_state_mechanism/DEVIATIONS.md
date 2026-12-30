# Desviaciones de E0a

Formato: fecha · qué cambia respecto a `PREREGISTRATION_E0a.md` · motivo · ¿antes o después de ver datos reales?

- **2026-12-30** · Ejecución de `run.sh --run` **sin `--margins-bf16`** (solo se registra el margen FP32 en `e0a_margins.jsonl`, omitiendo la pasada descriptiva adicional `bf16emu`) · Seguir la invocación indicada en el plan (`./run.sh --run --natural-text <wikitext103_test.txt>`) y evitar duplicar ~3–4+ h adicionales de CPU; la §5 define `bf16emu` únicamente como dato descriptivo y ninguna regla de decisión (`A`, `M1–M5`, `S`) depende de él (`S` usa `delta_bf16`, que **sí** se mide en todas las secuencias a 24K) · **Antes** de ver ningún dato real (anotado mientras `task-2214` ejecutaba `gdn`, sin inspeccionar JSONL parciales).
