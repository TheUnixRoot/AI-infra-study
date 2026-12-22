# Exp002 · prelude-base 9B → ~4B en BF16 por **fusión** (y poda como control) · ESPECIFICACIÓN (borrador, no lanzado)

`rubric_version` v1.0 · `annex_version` A1 (+ enmiendas A2 de §7). Fecha: 2026-12-22. Ninguna fase de pago se ejecuta sin OK explícito y sin preflight. El antiguo borrador de NemoChonk está cancelado ([`exp_nemochonk_NO_SE_HARA.md`](exp_nemochonk_NO_SE_HARA.md)).

## 0. Decisiones del dueño (2026-12-22)

1. **B (vocabulario podado) es el objetivo; A (vocabulario completo) es el control.**
2. Sí, se cuantizan los derivados del alumno.
3. *Healing*: **tope 20 € en Scaleway, antes del 30 de diciembre**.
4. Idiomas: EN, ES, FR, DE, ZH y código.
5. **«Si podas un experto no puedes recuperarlo; tienes que fusionarlos.»** La operación principal es la **fusión**; podar queda como control. Interpretación para un modelo denso: los «expertos» son las unidades redundantes (neuronas de FFN, cabezas de atención, canales del residual, capas).

## 1. Punto de partida

- **Profesor:** `openeurollm/prelude-base`, revisión `39a614cf71b5`, Qwen3 denso: 36 capas, hidden 4096, FFN 12288, 32 cabezas, 8 KV, `head_dim` 128, vocabulario 262145, `token_embd` y `output` **sin atar** (1,07 B cada uno). Total 9,09 B.
- **REF validada** (S1a de exp-prelude): BF16 GGUF y `base.kld` (64 × 512 de `wiki.test`) en el Volume `qwen4-ladder`, PPL 6,56.
- **Trabajo previo que se reutiliza:** [`b3_6_prelude_prune_n3a1`](../../b3_6_prelude_prune_n3a1/) ya diseñó poda (estilo Minitron: canales, neuronas y cabezas) de este modelo a 2B y 4B, con scripts de poda en dos pasadas, datos, *healing* y evaluación, y 30 pruebas offline. **Nunca se ejecutó sobre pesos reales.** Sus 4B (candidatos A y B del *blueprint*) mantienen el vocabulario completo y **atan** el embedding, con lo que no hace falta quitar capas en exceso.

## 2. Brazos (iso-parámetros, ~4,0 B; cuentas comprobadas con la fórmula del blueprint)

| Brazo | Capas | d / FFN | Cabezas Q/KV | Vocabulario | Total | BF16 |
| :-- | --: | :-- | :-- | --: | --: | --: |
| **B (objetivo)** | 36 | 3072 / 9216 | 24/4 | 65 536 (atado) | 4,05 B | 7,55 GiB |
| **A (control)** | 30 | 3072 / 9216 | 24/4 | 262 145 (atado) | 4,01 B | 7,48 GiB |

Misma cantidad de parámetros; lo que cambia es **cómo se gastan**: B mete en cuerpo (36 capas) lo que A gasta en filas de vocabulario. El tamaño exacto del vocabulario de B lo fija S0.2 (con 96 k serían 4,15 B). A usa **262 145 filas sin relleno** (el blueprint proponía 262 272) para que el arnés de llama.cpp sea idéntico al de la REF: con vocabularios distintos la medida es inválida (incidente S1b).

## 3. Fusionar en vez de podar

**Regla:** fusionar solo tiene sentido si las unidades son **redundantes** (no ortogonales); con unidades ortogonales, fusionarlas destruye información como podarlas. Por eso la ortogonalidad es S0.3 y decide, **por clase de unidad**, el operador que entra en S1:

| Unidad | Fusión candidata | Control (poda) |
| :-- | :-- | :-- |
| Neuronas SwiGLU (12288 → 9216) | agrupar por similitud de filas de `gate`/`up` y columnas de `down`; media ponderada en las filas, suma en las columnas | top-k por contribución (blueprint b.2) |
| Cabezas Q (32 → 24) | fusionar cabezas similares dentro de su grupo KV | grupos KV enteros (blueprint b.3) |
| Canales del residual (4096 → 3072) | rotar a una base ortogonal y truncar lo de menor varianza (idea tipo SliceGPT, arXiv 2401.15024, **sin verificar aquí**) | ranking global de canales (blueprint b.1) |
| Capas (36 → 30, solo brazo A) | promediar capas contiguas similares | quitar la de menor ΔKLD |

**Salvedad:** la similitud de pesos es un proxy. En Qwen el coseno mejoraba mientras el PPL empeoraba. La fusión y la poda se comparan **en la red real al mismo tamaño** (S1) y gana la de menor KLD.

## 4. Fases

| Fase | Contenido | Dónde y cuándo | Puerta (por código) |
| :-- | :-- | :-- | :-- |
| **S0** (0 €) | S0.1 contabilidad; S0.2 cobertura del vocabulario por idioma (99 % y 99,9 % de los tokens) y tamaño para B; S0.3 **ortogonalidad** por clase de unidad (coseno máximo al vecino frente a ≈ 1/√*d*, rango efectivo), leyendo pesos por HTTP-Range capa a capa; S0.4 coste | local, 22-23 dic | Regla declarada: mediana del máximo coseno ≤ 3× el azar ⇒ clase **ortogonal** (la fusión no se espera que ayude) |
| **S1** | Fusión frente a poda al mismo tamaño, KLD sin entrenar en el arnés de llama.cpp | Modal L4 con lo que queda de diciembre (~2,7 $), 23-25 dic | Operador elegido por KLD pareado |
| **S2** | Construir los alumnos A y B (BF16); tokenizador de B | local (CPU), 25-26 dic | Identidad: con las 36 capas y todo el vocabulario reproduce la REF (KLD = 0); 30 pruebas offline en verde |
| **S3** | KLD, SameTop, PPL, VRAM sin entrenar, por idioma | 26 dic | Se anota |
| **S4** | *Healing* KL con el 9B como profesor | **Scaleway H100, ≤ 20 €**, 27-29 dic | Sonda de tok/s antes de comprometer; checkpoints; reanudación probada; disciplina de §5.9 (destruir primero tras un fallo) |
| **S5** | Medida final, derivados cuantizados con imatrix, VRAM a 4K y 32K | 29-30 dic | Clase A-G por el dueño; HF solo con OK |

## 5. Presupuesto de *healing*: lo que 20 € compran

Tarifa H100 2,8665 €/h; modelo de rendimiento de `HEAL_BUDGET.md` (**supuesto, no medido**). Con ~18 € de cómputo (~6,3 h):

| MFU supuesto | tok/s | tokens en total |
| --: | --: | --: |
| 15 % | 3 554 | ~80 M |
| 25 % | 5 923 | ~134 M |

Repartidos entre A y B son **~40-70 M por brazo**, por debajo del primer peldaño de la escalera de `HEAL_BUDGET.md` (0,1 B: «señal y abortar») y muy por debajo de lo que citan las recetas públicas de poda y destilación (1e8-1e10, no medido aquí). **20 € no dan un modelo competitivo; dan una curva de recuperación** y dicen si B se cura mejor que A.

## 6. Hipótesis predeclaradas

- **H1:** sin curar, ningún alumno pasa la puerta de coherencia (PPL ≤ 2,5× REF).
- **H2:** al mismo tamaño, la fusión da menor KLD que la poda en las clases de unidades **no** ortogonales, y no mejora en las ortogonales.
- **H3:** con los mismos tokens de *healing*, B (36 capas, vocabulario podado) queda con menor KLD que A.
- **H4:** con 20 € el alumno **no** bate al 9B IQ2_XXS (KLD 0,398 a 2813 MiB) a igual VRAM. Se espera H4 cierta; si fallara, sería un resultado fuerte.
- **H5 (S0.3):** la mayoría de las clases de unidades son casi ortogonales.

## 7. Enmiendas y desviaciones

- **A2-a (brazo B):** vocabulario podado. La KLD se mide sobre los tokens conservados, renormalizando la REF, y hay que regenerar `base.kld`; los tokens fuera del conjunto se vuelven a tokenizar con subunidades conservadas. Regla fijada antes de medir.
- El embedding del alumno va **atado** (el del profesor no lo está).
- Sin medida de calidad fuera de los idiomas del corpus. WikiText-2 (inglés) se mantiene como arnés común con la frontera publicada del 9B.
- Los supuestos de rendimiento y VRAM del *healing* se sustituyen por la sonda real antes de gastar.

## 8. Lecciones que se aplican

Profesor validado antes de tocar nada (Gemma); selección con la red real, no con proxies (Qwen); corpus multilingüe (Qwen); un aviso de la herramienta invalida la medida (prelude S1b); persistir todo entregable y borrar solo al final con OK (prelude); gates por código; leer el log antes de teorizar.

## 9. Abierto

1. Reparto del *healing*: ¿A y B a partes iguales (propuesta: mismos tokens por brazo) o todo a B?
2. Si S0.2 dice que 65 k tokens no cubren ZH o código, ¿se sube a 96 k?
3. Riesgo de calendario: la disponibilidad de H100 en Scaleway ha sido escasa; si no hay antes del 30, ¿se pasa a enero con crédito Modal?
