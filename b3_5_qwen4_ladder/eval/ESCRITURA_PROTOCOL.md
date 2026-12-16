# Protocolo de evaluación de ESCRITURA (cambio 8)

ESCRITURA no tiene un benchmark con respuesta única. Para que la escalera de 8 dominios esté completa, se mide así:

1. **Prompts fijos:** [`escritura_prompts.jsonl`](escritura_prompts.jsonl), 48 en total (24 ES + 24 EN), en estas categorías:
   narrativa, poesía con métrica, textos funcionales, argumentación, divulgación, reescritura, resumen, estilo, guion, humor y edición.
   - No se cambian una vez preregistrados.
   - Nunca entran en `lora_train_escritura`; `build_8domain_splits.py` los recibe como hold-out forzado.
2. **Generación:** carril generativo de la §2 (vLLM, FP8, imagen fijada), temperatura 0,7, `top_p` 0,95, semilla fija, `max_tokens` 512, plantilla de chat de Qwen4 sin `<think>`.
3. **Juez ciego pareado:**
   - Para cada prompt se comparan las salidas del peldaño A y del peldaño B en **los dos órdenes** (A/B y B/A), sin etiquetas de modelo.
   - Juez: `@cf/openai/gpt-oss-120b`, en el tramo gratuito de Workers AI, de otra familia que Qwen.
   - Rúbrica: cumplimiento de la consigna (longitud, forma, métrica), calidad del idioma, coherencia y originalidad.
   - Veredicto por par: A, B o empate. Si los dos órdenes no coinciden, el par cuenta como empate.
4. **Métricas automáticas** (`ladder/text_metrics.py`): `distinct-1`, `distinct-2` y la tasa de repetición de 4-gramas (para detectar bucles).
5. **Estadística:** tasa de victorias de A con IC95 por bootstrap sobre los 48 prompts. Entra en `macro_qa_d` de `escritura`
   como (victorias + 0,5·empates) / 48, en puntos.
