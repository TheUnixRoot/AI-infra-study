# Exp002 · prelude-base 9B → ~4B en BF16 por **fusión** (y poda como control) · **CERRADO: `DISCARD`** (2026-12-22)

> Cerrado por el dueño sin lanzar S4. Veredicto, cifras y limitaciones en la [autopsia](exp002_prelude_4b_autopsia.md). Este documento se conserva como especificación; el §11 (gate de pago) **ya no está vigente**.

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
- **Trabajo previo que se reutiliza:** [`b3_6_prelude_prune_n3a1`](../../b3_6_prelude_prune_n3a1/PRUNING_BLUEPRINT.md) ya diseñó poda (estilo Minitron: canales, neuronas y cabezas) de este modelo a 2B y 4B, con scripts de poda en dos pasadas, datos, *healing* y evaluación, y 30 pruebas offline. **Nunca se ejecutó sobre pesos reales.** Sus 4B (candidatos A y B del *blueprint*) mantienen el vocabulario completo y **atan** el embedding, con lo que no hace falta quitar capas en exceso.

## 2. Brazos (iso-parámetros, ~4,1 B; cuentas comprobadas con la fórmula del blueprint)

| Brazo | Capas | d / FFN | Cabezas Q/KV | Vocabulario | Total | BF16 |
| :-- | --: | :-- | :-- | --: | --: | --: |
| **B (objetivo)** | 36 | 3072 / 8704 | 24/8 | 98 304 (atado) | 4.10 B | 7.63 GiB |
| **A (control)** | 30 | 3072 / 9216 | 24/8 | 262 145 (atado) | 4.11 B | 7.65 GiB |

Misma cantidad de parámetros (0,3 % de diferencia); cambia **cómo se gastan**: B conserva las 36 capas a cambio de vocabulario. A usa 262 145 filas sin relleno para que el arnés sea idéntico al de la REF (incidente S1b).

**Enmienda 2026-12-22 (antes de medir activaciones):**
- **98 304 tokens** (no 65 536): elegido **después** de ver S0.2 (alargamiento de secuencias ≤ 1 % en EN/ES/FR/DE/ZH y 2,2 % en código, frente a hasta 4,8 % con 65 536). Es una elección informada por datos y se declara así.
- **24/8 en lugar de 24/4** (el blueprint): con 8 cabezas KV no hay que fusionar KV; se quita exactamente una cabeza Q por grupo. Cuesta ~3 M de parámetros más por capa, por eso B baja el FFN a 8704.
- **S1 se ejecuta en local (GTX 1050)** capa a capa, no en Modal: coste 0 €. El primer gate de pago pasa a ser S4.
- El tokenizador de `prelude` tiene ~101 caracteres CJK: el chino entra casi entero como bytes. Se mide, pero no es un idioma que el profesor domine.

## 3. Fusionar en vez de podar

**Regla:** fusionar solo ayuda si las unidades son **redundantes** (no ortogonales). En S1 se miden **los dos** operadores en todas las clases (así H2 es comprobable); S0.3 es la predicción previa.

| Unidad | Fusión candidata | Control (poda) |
| :-- | :-- | :-- |
| Neuronas SwiGLU (12288 → 9216) | agrupar por similitud de filas de `gate`/`up` y columnas de `down`; media ponderada en las filas, suma en las columnas | top-k por contribución (blueprint b.2) |
| Cabezas Q (32 → 24) | fusionar cabezas similares dentro de su grupo KV | grupos KV enteros (blueprint b.3) |
| Canales del residual (4096 → 3072) | rotar a una base ortogonal y truncar lo de menor varianza (idea tipo SliceGPT, arXiv 2401.15024, **sin verificar aquí**) | ranking global de canales (blueprint b.1) |
| Capas (36 → 30, solo brazo A) | promediar capas contiguas similares | quitar la de menor ΔKLD |

**Definición de S0.3 (corregida antes de medir).** La regla anterior («coseno máximo al vecino ≤ 3 × 1/√d») era errónea: con 12 288 vecinos hasta vectores aleatorios la superan. Se sustituye por el **error real de fusionar**: para cada unidad `b`, ρ_b = fracción de la energía de su activación que **no** explican sus compañeras conservadas (mínimos cuadrados sobre activaciones del profesor en calibración; neuronas: 8 compañeras de máxima correlación; cabezas: las 3 de su grupo KV). Se informa la mediana de ρ sobre las unidades que hay que eliminar:
- ρ ≤ 0,5 → clase **fusionable**;
- ρ ≥ 0,9 → clase **ortogonal** (fusionar no debería ayudar);
- entre medias → **intermedia**.
Los canales del residual se informan como fracción de varianza que retienen las 3072 primeras componentes. El coseno de pesos queda como descriptivo, con línea base aleatoria del mismo tamaño.

**Salvedad:** ρ es un criterio local por capa; los errores se acumulan entre capas. La fusión y la poda se comparan **en la red real al mismo tamaño** (S1) y gana la de menor KLD.

## 4. Fases

| Fase | Contenido | Dónde y cuándo | Puerta (por código) |
| :-- | :-- | :-- | :-- |
| **S0** (0 €) | S0.1 contabilidad; S0.2 cobertura del vocabulario por idioma (99 % y 99,9 % de los tokens) y tamaño para B; S0.3 **ortogonalidad** por clase de unidad (coseno máximo al vecino frente a ≈ 1/√*d*, rango efectivo), leyendo pesos por HTTP-Range capa a capa; S0.4 coste | local, 22-23 dic | Regla declarada: mediana del máximo coseno ≤ 3× el azar ⇒ clase **ortogonal** (la fusión no se espera que ayude) |
| **S1** | Fusión frente a poda al mismo tamaño, KLD sin entrenar; capas, atado de embeddings y vocabulario | **local, GTX 1050, capa a capa (0 €)**, 22-23 dic | G0: la identidad reproduce la PPL de HF (6,8532, 8 chunks) al ≤ 1 %. Operador elegido por KLD pareado |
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
2. (Resuelto) Vocabulario de B: 98 304.
3. Riesgo de calendario: la disponibilidad de H100 en Scaleway ha sido escasa; si no hay antes del 30, ¿se pasa a enero con crédito Modal?

## 10. Resultados S0-S3 (medidos el 2026-12-22, GTX 1050, 0 €)

Evidencia en [`b3_10_prelude_merge/artifacts/`](../../b3_10_prelude_merge/artifacts/g0.json). **Arnés:** G0 pasa (PPL 6,8410 frente a 6,8532 de HF y 6,8404 de llama.cpp sobre los mismos 8 bloques). Evaluación: 24 bloques de 512 tokens (3 por idioma y 6 de WikiText-2), 255 posiciones puntuadas por bloque; las cifras por idioma salen de solo 3 bloques.

**S0.2 (vocabulario).** Con 98 304 tokens las secuencias se alargan ≤ 1,0 % en EN/ES/FR/DE/ZH y 2,2 % en código, y conservan el 99,2 % de la masa de probabilidad del profesor.

**S0.3 (redundancia, ρ mediana de fusionar):** neuronas FFN 0,94 (**ortogonales**), cabezas Q 0,45 (**fusionables**), PCA retiene 95,5 % de la varianza del residual frente a 89,7 % de la máscara.

**S1 (una operación cada vez, KL frente al profesor, sin entrenar):**

| Operación | Poda | Fusión | Fusión − poda, IC95 pareado |
| :-- | --: | --: | :-- |
| Cabezas 32→24 | 0,195 | 0,081 | −0,113 [−0,126, −0,100] |
| Canales 4096→3072 | 2,17 | 0,84 | −1,33 [−1,48, −1,18] |
| Neuronas 12288→9216 | 0,276 | 0,260 | −0,016 [−0,026, −0,006] |
| Las tres | 2,54 | 1,25 | −1,29 [−1,45, −1,13] |

**Atar el embedding destruye el modelo** (KL 11,4 y 20,6, PPL de 10⁵-10⁹). El profesor usa matrices distintas y no se pueden compartir sin entrenar.

**Enmienda tras S1:** ambos brazos van **sin atar** y con las mismas anchuras (d 3072, FFN 9216, 24/8). B: 98 304 tokens y **32 capas** (quita 12, 13, 15 y 16). A: 262 145 tokens y **23 capas** (quita 13). Ambos ~4,13 B.

**S3 (alumnos completos sin entrenar):**

| Alumno | KL | SameTop | PPL (profesor 5,89) |
| :-- | --: | --: | --: |
| **B + fusión** | **1,62** | 47,5 % | 28,6 |
| B + poda | 2,73 | 31,4 % | 86 |
| A + fusión | 4,60 | 14,2 % | 562 |
| A + poda | 5,94 | 7,5 % | 2209 |

**S2:** alumno B materializado (4 127 403 008 parámetros, 7,7 GiB) y verificado a escala real contra la emulación (KL 0,0002; mismo token más probable en el 99,2 %). Las capas se eligieron por su ΔKL individual; promediar capas contiguas **no se probó** (S0.3: aportaciones casi ortogonales).

**Hipótesis:** H1 confirmada (ningún alumno sin curar es coherente: B 4,9× la PPL del profesor). H2: confirmada en cabezas y canales; en las neuronas ortogonales la fusión también gana, por poco, en contra de lo predicho. H5: cierta para neuronas y capas, falsa para cabezas. H3 y H4 pendientes de S4.

**Corrección de §5:** llamar insuficientes a 80-134 M tokens fue demasiado pesimista: el *healing* de Qwen4-9B pasó de 3,0× a 1,49× la PPL del profesor con del orden de 13-24 M ([B3.4, §8](../../b3_4_qwen4_9b_surgery/README.md)), aunque entrenaba solo el 7,9 % de los parámetros y partía de una poda menos agresiva. No es extrapolable sin medir.

## 11. Primer gate de pago (S4), pendiente de OK

| Paso | Qué | Peor caso |
| :-- | :-- | --: |
| `-Stage` | proyecto y bucket, subir 8,25 GiB (sin GPU) | céntimos de almacenamiento |
| Tanda 0 (`exp002_t0`) | gate0, bajar profesor, sondas de tok/s y VRAM | 2,15 € |
| Tanda 1 (`exp002_t1`) | *healing* de B, checkpoints y estado completo en el bucket | 15,77 € |

Total ≤ 17,92 € de los 20 €. *Preflight* de la tanda 0 en verde. La tanda 1 se reajusta con lo que mida la tanda 0 y repite su *preflight*. **No medido:** la VRAM real (estimada ~50 GiB más activaciones) ni los tok/s.

**Propuesta:** gastar todo el *healing* en B. A (KL 4,60 sin entrenar, por quitar 13 capas) queda como control medido sin curar; curarlo con la mitad del presupuesto dejaría a los dos brazos sin señal.

