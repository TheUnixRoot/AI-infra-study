# [CANCELADO · NO SE HARÁ] Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview): poda de expertos

> **Estado: cancelado por decisión del dueño (2026-12-21).** No se ejecuta ninguna fase. Se conserva como registro de lo que se verificó del modelo y de las lecciones incorporadas; **ya no es Exp002** (ese número pasa a [`exp002_prelude_4b_poda_spec.md`](exp002_prelude_4b_poda_spec.md)).

## Especificación original (borrador)

`rubric_version` v1.0 · `annex_version` A1 (+ las enmiendas A2 que se piden abajo). Fecha: 2026-12-21. Nada de pago se ejecuta sin OK explícito y sin preflight.

## 0. Hechos verificados (HF, 2026-12-21) y correcciones al planteamiento

| Dato | Valor | Fuente |
| :-- | :-- | :-- |
| Modelo | `mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95,2 B totales / 6,7 B activos | ficha |
| Arquitectura | 72 capas, dim 3072, **512 expertos por capa, top-10**, 1 experto compartido, `expert_hidden_dim` 4096, `expert_latent_dim` 768, enrutado sigmoide normalizado con *bias* de balanceo, `routed_scale` 3,16 | `params.json` |
| Extras que no son del decoder básico | atención dispersa DSA (indexador, KV FP8), MTP (1 capa, profundidad 3), codificador de visión (30 capas) | `params.json` |
| Pesos | 4 shards `consolidated-*.safetensors`, 59,0 GiB, expertos en **MXFP4** (QAT, `experts_fake_quant`) | API HF |
| Licencia | MIT modificada: permite derivados y su redistribución; exige licencia comercial si se ofrece como servicio (*Model as a Service*) o si los ingresos superan 1.000 M$ | `LICENSE.md` |
| GGUF oficiales | `ggml-org/...-GGUF` (19-dic): MXFP4 49,7 GiB, Q2_K 41,2 GiB, mmproj Q8_0 1,7 GiB. Comunidad: `antirez/mistral-5-nano-gguf` (Q8_0-IQ2_XXS-Q2_K 33,8 GiB, etc.) | API HF |

**Correcciones a lo que se dio por supuesto:**
1. *«Cuando el soporte de llama.cpp se estabilice en unos días»*: **ya hay GGUF oficiales de `ggml-org` desde el 19-dic.** Lo que no está verificado es que la arquitectura completa (DSA, expertos en latente, MTP) esté soportada de forma estable; se comprueba en S0 y no se asume.
2. *«Repetir el pelotazo de ~7.000 interacciones»*: no hay ninguna métrica así en el repo. El dato público medido de `Theunixroot/Qwen4-9B-A3B` son **12.927 descargas en 30 días y 2 likes**. La tracción no es un objetivo de este experimento, que se juzga solo por la rúbrica.
3. *«Receta estrella»*: lo que funcionó en Qwen4-9B-A3B fue el **cirugía por HTTP-Range** (bit-exacta, sin bajar los 114 GB), **no la poda sin entrenamiento**: v1 y v2 salieron incoherentes (v2 = 3,0× la PPL del profesor) y solo el *healing* de Nivel 1 lo dejó coherente (10,30 frente a 6,92 del profesor, 1,49×). Aquí se asume desde el principio que **la poda sin entrenamiento probablemente falla** y se diseña con eso.
4. Podar a **64 expertos** (12,5 %) es más agresivo que cualquier cosa ya probada (Qwen 48/256 = 18,75 %; Gemma 37/128 = 29 %), con top-10 sobre 64 (el 15,6 % de los expertos activos frente al 2 % original). Se declara explorador y condicionado a que 128 pase.

## 1. Lecciones que se incorporan (de Gemma 26B, Qwen4-9B y prelude)

| Lección | Origen | Qué la hace obligatoria aquí |
| :-- | :-- | :-- |
| El profesor se valida **antes** de podar | Gemma: PPL 9686 por un *forward* roto invalidó la Tanda 0 entera | Puerta G0: REF propia contra el GGUF oficial de `ggml-org` y control cruzado de PPL, antes de cualquier gasto de cirugía |
| Los proxies offline no predicen PPL | Qwen: retención top-8 y coseno mejoraban mientras el PPL empeoraba | El criterio de selección se elige con **la red real** (KLD frente a REF en un dev), nunca por un proxy |
| El corpus de calibración manda | Qwen v1 → v2: −46 % de PPL solo cambiando el corpus | Corpus **multilingüe y multidominio** (el modelo cubre ~50 idiomas); el inglés solo sesgaría la poda |
| Hay que comprobar fuera de distribución | Qwen §8.4 | División OOD declarada antes, con idiomas por separado |
| Un aviso de la herramienta es un fallo de la medición | prelude S1b: `inconsistent vocabulary` invalidó 13 medidas | Las guardas `vocab_inconsistent()` y la paridad de tokens existen ya en `b5_prelude.py`; se reutilizan |
| Paridad de tokenizador | prelude: `add_space_prefix` | Paridad de ids contra el tokenizador HF (`tekken.json`) con 0 discrepancias antes de medir |
| Lo que el usuario dice que se publica se persiste y se borra solo al final | prelude: borré 4 cuantizaciones | Todo entregable se persiste en el Volume al generarse |
| Gates deterministas, sin veredictos de LLM | Qwen4 | Veredicto calculado por código sobre JSON |
| Medir antes de teorizar | prelude: culpé al RoPE sin leer el log | Se lee el log antes de interpretar números absurdos |

## 2. Fase S0 (gratis: cabeceras por HTTP-Range, sin GPU, sin descargar pesos)

Objetivo: decidir con datos si podar, fusionar o ninguna, antes de gastar.

- **S0.1 Inventario por Range:** leer el índice (4,9 MiB) y las cabeceras de los 4 shards para fijar nombres, formas y bytes por tensor, y calcular **cuánto del modelo son expertos** y el tamaño de cada nivel de poda (K = 128, 64) con y sin visión y MTP. *Esto da el VRAM objetivo con números, no con estimaciones.*
- **S0.2 Ortogonalidad de los expertos (petición del dueño):** para una muestra de capas (p. ej. 6 repartidas), leer por Range los expertos, desempaquetar MXFP4 y medir por capa y por matriz (`gate`, `up`, `down`):
  - coseno por pares entre expertos, distribución del **máximo coseno hacia el vecino más cercano** y del coseno medio;
  - rango efectivo del apilado de expertos;
  - línea base aleatoria: para vectores independientes de dimensión *d* el coseno esperado es ≈ 1/√*d*.
  - **Regla declarada antes de medir (propuesta):** si la mediana del máximo-coseno al vecino está dentro de ~3× la línea base aleatoria, los expertos se declaran **ortogonales**: no hay redundancia que fusionar, podar quita capacidad única, se descarta la fusión y se **espera daño alto** (el *healing* se da por necesario). Si hay un cúmulo claro de pares con coseno alto, se abre la rama «fusionar o podar por cúmulos».
  - **Salvedad de método:** el coseno de pesos es un proxy débil (Qwen: el coseno a los vectores exactos subía mientras el PPL empeoraba). **S0.2 informa de la prior y del riesgo, no elige el criterio de selección**, que se decide con la red real en S2.
  - Limitación declarada: la ortogonalidad de pesos no implica ortogonalidad funcional; la funcional (co-activación del *router*) solo se obtiene con la red en S1.
- **S0.3 Soporte real en llama.cpp:** leer los metadatos de los GGUF oficiales (`general.architecture`, `expert_count`, claves DSA/MTP) y las incidencias abiertas del soporte; resultado: *soportado / parcial / no*, con evidencia. Si es parcial, se anota qué partes se descartan (visión, MTP) y se declara como desviación.
- **S0.4 Licencia y publicación:** ya leída (arriba). Los derivados se pueden publicar con atribución; no se ofrece como servicio.
- **S0.5 Tokenizador:** paridad de ids `tekken.json` frente a llama.cpp en un texto multilingüe (0 discrepancias o se detiene).
- **Salida de S0:** un informe con tamaños, ortogonalidad y soporte, y la recomendación K (128 / 64 / no podar). Coste: 0 €.

## 3. Fases de pago (cada una con preflight, tope declarado y OK)

El ledger de diciembre lleva ~22,3 de 25 $; **las fases de pago no caben en diciembre y se programan para enero 2027** (nuevo crédito), salvo OK expreso.

| Fase | Contenido | Puerta de salida (calculada por código) |
| :-- | :-- | :-- |
| **S1 Profesor válido** | Convertir a GGUF MXFP4 **propio** desde `consolidated-*` (sin pasar por BF16: serían ~190 GiB), solo texto; PPL y KLD de control frente al GGUF oficial `ggml-org` | G0: PPL propia frente a la oficial ≤ 1 %; paridad de ids = 0; control (b) PPL ≤ 1 %; sin `inconsistent vocabulary`; *base.kld* generado |
| **S2 Estadísticas y selección** | `llama-imatrix` multilingüe (cuentas por experto y capa); criterios candidatos: `count`, `count` equilibrado por idioma/dominio, y un tercero a decidir en S0; evaluar cada uno **con la red real** | Elegir por KLD en dev, con IC pareado; no por retención top-k |
| **S3 Cirugía por Range (K = 128)** | Cortar el eje de expertos y las filas del *router* (y del *bias*) sobre los bytes MXFP4 sin recuantizar: **bit-exacta**; metadatos `expert_count` y `expert_used_count` | G1: con K = 512 (identidad) reproduce el PPL de REF **exactamente**; los tensores cortados son idénticos byte a byte a la fuente; carga y genera |
| **S4 Medida sin entrenamiento** | KLD, SameTop, PPL y VRAM a 4K y 32K frente a REF, por idioma, más la batería de comprobaciones de coherencia | Veredicto de coherencia al estilo Qwen (PPL ≤ 2,5× REF, batería ≥ 7/12, bucles ≤ 2) |
| **S5 *Healing* (solo con OK aparte)** | Nivel 1 como Qwen4 (~8 % de parámetros entrenables: *routers*, normas, LoRA); diseño y tope de coste propios, calculados en S1 con el tok/s real | Reanudación probada en local tras matar el proceso (§5.10) |
| **S6 K = 64** | Solo si K = 128 pasó S4 o S5 | Idéntica |

## 4. Hipótesis predeclaradas

- **H1:** K = 128 sin entrenar **no** pasa la puerta de coherencia (prior alto por Qwen v1/v2). Si pasa, es una sorpresa que se anota.
- **H2:** K = 128 con *healing* de Nivel 1 llega a PPL ≤ 2,5× REF.
- **H3 (S0.2):** los expertos son ortogonales (sin redundancia fusionable). Si resulta falsa, se abre la rama de fusión.

## 5. Clasificación (rúbrica §5)

- **REF:** GGUF MXFP4 propio, el formato nativo de los pesos. **No es BF16** (la rúbrica pide BF16): el equivalente sería de ~190 GiB y la cuantización nativa ya es la del modelo. Se pide una **enmienda A2** que lo declare, que se acepte antes de S1.
- **FQ:** los GGUF oficiales (`ggml-org` MXFP4 y Q2_K), medidos en el mismo arnés. `antirez/*` y cualquier otro de terceros solo cuenta como **RC**.
- **Fuera de rango:** las FQ oficiales más pequeñas son de 41 GiB; un modelo podado a ~15-25 GiB queda por debajo de todas, así que (§5) se compara con el punto más pequeño y se anota `fuera de rango`. Se informa de la clase con esa salvedad, sin vender B.
- **VRAM:** la métrica de la rúbrica es la residente a cada contexto (4K y 32K); se declara qué queda fuera (visión, MTP) y el *offload*, si lo hay.

## 6. Desviaciones ya declaradas

Solo texto (sin visión ni MTP); REF nativa MXFP4 en lugar de BF16; Preview (los pesos pueden cambiar: se fija la revisión por SHA256 antes de S1); medida multilingüe con corpus abierto de otro origen que WikiText.

## 7. Decisiones que necesito del dueño

1. ¿Aceptas la REF nativa MXFP4 (enmienda A2) y la exclusión de visión y MTP?
2. ¿Interpreto bien «ortogonales» como ortogonalidad de pesos de los expertos en S0.2 (más la funcional en S1)?
3. ¿Los fondos van a enero (crédito Modal) o a Scaleway en euros? ¿Tope del *healing*?
4. ¿Corpus multilingüe: qué idiomas mínimos (propongo EN, ES, FR, DE, ZH, código)?
5. ¿Hace falta el chat room (API de Anthropic)? Propongo **no** en S0-S4 (gates por código); si se usa, con tope declarado.
