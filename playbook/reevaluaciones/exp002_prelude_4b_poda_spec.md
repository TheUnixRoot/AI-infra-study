# Exp002 · Poda del modelo denso prelude-base 9B a ~4B en BF16 · ESPECIFICACIÓN (borrador, no lanzado)

`rubric_version` v1.0 · `annex_version` A1 (+ enmiendas A2 que se piden abajo). Fecha: 2026-12-21. Ninguna fase de pago se ejecuta sin OK explícito y sin preflight. Sustituye al antiguo borrador de NemoChonk, cancelado ([`exp_nemochonk_NO_SE_HARA.md`](exp_nemochonk_NO_SE_HARA.md)).

## 0. Punto de partida (todo medido o leído de la config real)

- **Profesor:** `openeurollm/prelude-base`, revisión `39a614cf71b5`, Qwen3 denso: 36 capas, hidden 4096, FFN 12288, 32 cabezas, 8 KV, `head_dim` 128, vocabulario 262145, **`token_embd` y `output` sin atar** (1,07 B cada uno).
- **REF ya validada (S1a de exp-prelude):** BF16 GGUF y `base.kld` (64 × 512 de `wiki.test`) en el Volume `qwen4-ladder`, PPL 6,56, control cruzado HF/llama.cpp al 0,19 %, paridad de tokenizador 0/301 741. **El profesor no hay que volver a validarlo** (lección de Gemma: validar antes de podar; aquí ya está hecho).
- **Frontera propia del 9B** (publicada en `Theunixroot/prelude-base-GGUF`): p. ej. IQ2_XXS 2813 MiB KLD 0,398; IQ2_M 3392 MiB 0,187; Q4_K_M 5391 MiB 0,020.

**Cuentas de parámetros** (de la config; capa = 192,9 M: atención 41,9 + FFN 151,0; embeddings+output = 2,147 B):

| Brazo | Vocabulario | Capas | Total | BF16 |
| :-- | --: | --: | --: | --: |
| A · solo profundidad | 262 145 (completo) | 10 de 36 | 4,08 B | ~7,6 GiB |
| B · profundidad + vocabulario | 65 536 (25 %) | 18 de 36 | 4,01 B | ~7,5 GiB |
| (referencia) 9B | 262 145 | 36 | 9,10 B | 16,9 GiB |

**El «4B» es decisivo:** con el vocabulario completo, **más de la mitad del presupuesto son embeddings** y el decoder se queda en 10 capas (28 % de la profundidad). Podar el vocabulario libera 1,6 B parámetros y deja 18 capas, pero cambia el arnés (ver §5).

## 1. Lecciones que se incorporan

| Lección | Origen | Aplicación aquí |
| :-- | :-- | :-- |
| La poda sin entrenar suele fallar; hace falta *healing* | Qwen4-9B v1/v2 (3,0× PPL) frente a v3 con healing (1,49×) | H1: el alumno sin curar **falla**; se diseña el *healing* con KL desde el principio |
| Los proxies offline no predicen PPL (retención top-k, coseno) | Qwen4 | Las capas/cabezas a quitar se eligen **midiendo ΔKLD con la red real**, no por un proxy |
| El corpus manda | Qwen v1→v2 (−46 %) | Corpus de healing y de calibración multidominio y multilingüe, con división OOD declarada antes |
| Cualquier aviso de la herramienta invalida la medida | prelude S1b (`inconsistent vocabulary`) | Guardas `vocab_inconsistent()` y paridad de ids; si cambia el vocabulario, se declara y se regenera `base.kld` |
| Persistir los entregables, borrar solo al final con OK | prelude (4 cuantizaciones borradas) | Todo checkpoint intermedio y final se persiste en el Volume |
| Las GPU de Modal son interrumpibles | AGENTS §5.10 | El healing guarda checkpoints y pasa una prueba de reanudación en local |
| Gates deterministas, sin veredictos de LLM | Qwen4 | Veredicto calculado por código |
| Medir antes de teorizar | prelude | Se lee el log antes de interpretar números absurdos |

## 2. Fase S0 (gratis: CPU local y lecturas por HTTP-Range, sin GPU)

- **S0.1 Contabilidad:** reproducir por Range las formas de los tensores del profesor y confirmar la tabla de §0 (capa a capa, sin descargar pesos).
- **S0.2 Cobertura del vocabulario:** tokenizar corpus abiertos (EN, ES, FR, DE, ZH, código) y medir qué fracción de los 262 145 tokens cubre el 99 % y el 99,9 % de los tokens de cada idioma. Decide si el brazo B es viable y con qué tamaño de vocabulario.
- **S0.3 Ortogonalidad / redundancia (petición del dueño):** por capa, solapamiento entre las direcciones que cada capa añade al residual y entre cabezas y neuronas de FFN: coseno por pares frente a la línea base aleatoria ≈ 1/√*d*, y rango efectivo. **Regla declarada antes de medir:** si la redundancia entre capas contiguas está en ≤ 3× el azar, se declaran *no redundantes*, y se espera daño alto al quitarlas y por tanto *healing* largo. **Salvedad:** son proxies de pesos y, por la lección de Qwen, **no eligen qué capas se quitan**; solo fijan la prior.
- **S0.4 Cálculo del coste de *healing*:** tokens/s esperados de alumno 4B + profesor 9B en H100, para fijar el tope antes de gastar. Una estimación, no un resultado.
- **Salida:** informe con tamaños, cobertura, ortogonalidad y recomendación de brazo (A, B o ambos). Coste: 0 €.

## 3. Fases de pago (cada una con preflight, tope y OK)

El ledger de diciembre está en ~22,3 de 25 $, **así que las fases de pago se programan para enero 2027** (crédito nuevo) salvo OK expreso.

| Fase | Contenido | Puerta de salida (por código) |
| :-- | :-- | :-- |
| **S1 Sensibilidad real** | ΔKLD al quitar cada capa (36 variantes con `llama-quantize --prune-layers` sobre el BF16 o Q8_0) y combinaciones de las mejores; L4 | Ranking por KLD pareado; se elige el conjunto de capas **por la red real** |
| **S2 Cirugía** | Construir el alumno BF16 (A y/o B) desde las capas elegidas, con identidad comprobada | G1: con 36 capas y vocabulario completo reproduce **exactamente** la REF (PPL y KLD = 0); el alumno carga y genera; `inconsistent vocabulary` = 0 |
| **S3 Medida sin curar** | KLD, SameTop y PPL frente a REF, por idioma, más la batería de coherencia | Se anota (H1 espera fallo) |
| **S4 *Healing* KL** | Destilación con el profesor 9B sobre un corpus multilingüe; checkpoints en el Volume; reanudación probada en local | Tope de coste declarado antes; solo con OK aparte |
| **S5 Medida final y publicación** | Mismo arnés que S3, VRAM a 4K y 32K, y derivados cuantizados (ver §4) | Clase A-G por el dueño; HF solo con OK |

## 4. Qué compara la rúbrica, y por qué importa la cuantización

El entregable pedido es **BF16 (~7,5 GiB)**. Pero la rúbrica compara a **igual VRAM** con la frontera del 9B, y ahí el BF16 sale mal parado: el 9B en Q5_K/Q6_K (~6-7 GiB, KLD < 0,01) lo domina con casi seguridad. **Predeclaración honesta: el 4B BF16 por sí solo se clasificará D/E frente a esa FQ.**
Donde sí puede ganar es **cuantizado**: un 4B curado en ~2,4-3 GiB tiene que batir al **9B IQ1/IQ2 de la misma VRAM** (IQ2_XXS 2813 MiB, KLD 0,398). Esa es la hipótesis que sí vale la pena probar, y enlaza con la petición de entrar en 1,5 GB de VRAM local (un 4B con vocabulario podado a ~1,2 GiB en IQ2 sí cabe, cosa que el 9B no puede). Por eso S5 incluye derivados cuantizados con la misma imatrix.

## 5. Hipótesis predeclaradas

- **H1:** el alumno sin curar (A y B) **no** pasa la puerta de coherencia (PPL ≤ 2,5× REF, batería ≥ 7/12).
- **H2:** con *healing* de ≥ N tokens (N a fijar en S0.4) el brazo B llega a PPL ≤ 2,5× REF; el brazo A (10 capas) probablemente no.
- **H3:** B cuantizado a ≤ 3 GiB bate al 9B IQ2_XXS (KLD 0,398) a igual o menor VRAM. Si se cumple, es un B de verdad; si no, se cierra la línea.
- **H4 (S0.3):** las capas son poco redundantes entre sí (ortogonales), lo que anticipa *healing* largo.

## 6. Desviaciones y enmiendas que se piden

- **A2-a (solo brazo B):** el brazo con vocabulario podado cambia el espacio de tokens: hay que regenerar `base.kld` y medir la REF restringida a los tokens conservados (renormalizando), y escribir un envoltorio de tokenizador. Hay que decidir la regla **antes** de medir.
- **Estructura (profundidad frente a anchura):** el plan poda solo por profundidad y vocabulario. Podar anchura (FFN/cabezas) se probaría en otro experimento. Que la poda de anchura retenga más calidad a igual tamaño es una hipótesis que cito sin haberla verificado aquí (Minitron, arXiv 2407.14679).
- Solo se mide en los idiomas del corpus declarado; WikiText-2 (inglés) se mantiene como arnés común con la frontera publicada.

## 7. Decisiones que necesito del dueño

1. **¿Qué es «4B»?** Total con embeddings (brazo A, 10 capas, vocabulario completo) o con el vocabulario podado (brazo B, 18 capas)? Recomiendo **B como brazo principal** y A como control barato; B exige la enmienda A2-a.
2. **¿Se cuantizan los derivados (§4)?** Sin ellos la clase esperada es D/E frente al 9B cuantizado.
3. **Fondos:** ¿enero con crédito Modal o Scaleway en euros? ¿Tope del *healing*?
4. **Idiomas del corpus** de healing y de evaluación (propongo EN, ES, FR, DE, ZH y código).
5. ¿Interpreto bien «ortogonales» (S0.3) como redundancia entre capas, cabezas y neuronas?
