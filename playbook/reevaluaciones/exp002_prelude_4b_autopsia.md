# Exp002 · Prelude-4B (brazos A, B y C): autopsia · `rubric_version` v1.0 · `annex_version` A1

Fecha de cierre: 2026-12-22. Especificación: [`exp002_prelude_4b_poda_spec.md`](exp002_prelude_4b_poda_spec.md). Código y evidencia: [`b3_10_prelude_merge/`](../../b3_10_prelude_merge/README.md).

## Veredicto

| Campo | Valor |
| :-- | :-- |
| **Decisión del dueño** | **`DISCARD`**: se cierra Prelude-4B (A, B, C) como resultado negativo, sin *healing* |
| **Clase según §5** | **G · No evaluable**: faltan medidas obligatorias (VRAM a 4K y 32K, §1.1) |
| **Grado de uso (§5.1)** | **Z**: no se publica ningún modelo; sí los datos y esta autopsia |
| Gasto | 0 € y 0 $ (GTX 1050 local); en Scaleway no se creó ningún recurso |
| Cabe en 2 GiB (GTX 1050) | no (C32 en Q4_K_M, estimado 2546 MiB solo de fichero) |

**Por qué G y no D.** La evidencia es negativa y está diagnosticada en parte, pero la clase D exige control superado y medidas obligatorias. Para emitir D harían falta: VRAM a 4K y 32K, los alumnos medidos con llama.cpp y el IC95 pareado frente a la frontera (§4). Nada de eso se ha hecho.

## Hallazgo principal

**La cota superior de la hipótesis de los picos casi no movió la KL: 1,62 → 1,59.** Sustituir en el alumno B el **estado entero** de los tokens con activación masiva por el del profesor (proyectado a la base PCA del alumno, en las capas 3 y 19) recupera el pico al 100 % y apenas cambia la salida. El colapso de B no se debe a las activaciones masivas.

## Tabla 1 · Inyección de picos en B (24 bloques; PPL del profesor 5,89)

Criterio declarado antes: PASS si KL ≤ 0,81, PPL ≤ 14,7 y pico a ±20 % en las capas 4–11; FAIL si KL > 1,30.

| Variante de B | KL | SameTop | PPL | Pico capa 3 | Pico capa 19 | Resultado |
| :-- | --: | --: | --: | --: | --: | :-- |
| Sin inyectar | 1,617 | 47,5 % | 28,63 | 0,18 | 0,24 | referencia |
| Inyección en la dirección del pico (`Q^T` del delta) | 2,254 | 39,9 % | 53,88 | 1,00 | 1,00 | **FAIL** |
| Cota superior: estado entero de los tokens *sink* | 1,585 | 48,1 % | 27,83 | 1,00 | 1,00 | no mejora |

«Pico» = valor del alumno dividido por el del profesor, con signo, en los canales 299 (capa 3) y 1533/3420 (capa 19). Tokens inyectados: 48 en la capa 3 y 51 en la 19, de 12288.

## Tabla 2 · Variante C: `d_model` = 4096, FFN 6144, cabezas 24/8, neuronas de pico protegidas

Protegidas (ni se eliminan ni reciben columnas fusionadas): 4479 (capa 3), 1866 y 6714 (capa 19). C32 quita las capas 12, 13, 15 y 16; C30, además, la 6 y la 10.

| Variante | Parámetros | KL (24 bl.) | PPL (24 bl.) | KL (`wiki` 64) | PPL (`wiki` 64; prof. 6,56) | SameTop (`wiki`) | Pico c3 / c19 (24 bl.) |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| C32, vocabulario 98304 | 4,30 B | 1,168 | 18,19 | 1,571 | 31,77 | 47,6 % | 0,34 / 0,31 |
| C30, vocabulario 98304 | 4,08 B | 1,464 | 24,15 | 1,816 | 40,74 | 43,3 % | 0,34 / 0,16 |
| C32, vocabulario 65536 | 4,03 B | 1,149 | — | 1,545 | — | — | — |
| C30, vocabulario 65536 | 3,81 B | 1,438 | — | 1,786 | — | — | — |

Las filas de 65536 son la KL renormalizada sobre esos tokens, **sin el coste de retokenizar**. Los picos tampoco sobreviven en C, sin PCA y con las neuronas protegidas.

## Tabla 3 · Frontera: C frente al Prelude-9B cuantizado (`wiki.test`, 64 bloques)

| Modelo | Tamaño | KL | SameTop | PPL |
| :-- | --: | --: | --: | --: |
| 9B IQ1_S | 2456 MiB | **1,059** | 56,5 % | 19,09 |
| C32 en Q4_K_M | **2546 MiB (estimado)** | no medida; en BF16 1,571 | en BF16 47,6 % | en BF16 31,77 |
| 9B IQ1_M | 2590 MiB | 0,687 | 64,6 % | 13,15 |
| 9B IQ2_XXS | 2813 MiB | 0,398 | 72,6 % | 9,74 |

C32 es peor **antes de cuantizarse** que el 9B IQ1_S, que ocupa menos. C30 (estimado 2417 MiB) queda por debajo del punto más pequeño (`fuera de rango`) y también es peor (1,816 frente a 1,059).

## El punto sano: B solo con capas y vocabulario

Quitando las capas 12, 13, 15 y 16 y recortando el vocabulario a 98304, **sin tocar anchuras**: **~6,98 B, KL 0,199**, PPL 6,97 (1,18× la del profesor), SameTop 80,3 % (24 bloques). La KL restringida al vocabulario conservado es 0,198. Es una emulación: no está materializado ni medido en `wiki` 64, y no se conoce su VRAM.

El brazo A solo con capas (quitando 13) da KL 4,262 y PPL 413; completo, KL 4,596 y PPL 562.

## Diagnóstico: qué rompe el modelo

Una operación cada vez, sobre las 36 capas (KL, 24 bloques):

| Operación | Fusión | Poda |
| :-- | --: | --: |
| Residual 4096→3072 (PCA / máscara) | 0,840 | 2,173 |
| FFN 12288→9216 | 0,260 | 0,276 |
| Cabezas Q 32→24 | 0,081 | 0,195 |

- El mayor coste individual es el recorte del residual. Llegar a 4 B exige recortar anchura o muchas capas, y ambas cosas cuestan.
- Fusionar es mejor que podar en todas las clases, pero no lo bastante.
- Atar el embedding destruye el modelo (KL 11,4 y 20,6).
- **No se ha identificado** qué mecanismo concreto hace perder los picos; como se ve arriba, no es lo que colapsa la salida.

**Sobre las activaciones masivas del profesor** (`artifacts/sinks.json`, 12 bloques): nacen en la capa 3 (canal 299, signo variable, posición 0 y saltos de línea) y en la capa 19 (canales 1533 y 3420, casi constantes). Sustituir las de la capa 19 por su media no cambia la salida (KL 0,00003); ponerlas a cero da KL 0,14 (capa 19) y 0,42 (capa 3).

## Hipótesis predeclaradas

| Hipótesis | Estado |
| :-- | :-- |
| H1: sin curar, ningún alumno es coherente | confirmada |
| H2: fusionar gana a podar en unidades no ortogonales | confirmada; en FFN (ortogonales) también gana, por poco |
| H3: con los mismos tokens de *healing*, B queda mejor que A | **no probada** |
| H4: con 20 € el alumno no bate al 9B IQ2_XXS | **no probada** (sin *healing*) |
| H5: la mayoría de las clases de unidades son casi ortogonales | cierta en FFN y capas, falsa en cabezas |

## Limitaciones

- **Todo está medido sin entrenar.** No se sabe cuánto recuperaría un *healing*.
- El tamaño Q4_K_M de C es **estimado** con los bits por parámetro del 9B (4,975); C no se materializó ni se cuantizó.
- La comparación es **solo de KL, SameTop y PPL** en `wiki.test` y en un conjunto multilingüe pequeño (3 bloques por idioma). **No se midió velocidad de *prefill* ni de generación, ni *tool calling*, ni calidad de texto.**
- Los alumnos se midieron en un arnés propio capa a capa (fp32), no en llama.cpp. El arnés reproduce la PPL del profesor (6,8410 frente a 6,8404 de llama.cpp en 8 bloques).
- Sin IC95 pareado en la comparación con la frontera.
- El ajuste cerrado sin gradientes quedó **incompleto** (se cayó en la capa 30 de 32, causa desconocida) y no aporta ninguna cifra de calidad.
- Variantes probadas: 11 de una operación, 36 saltos de capa, 6 alumnos completos, 4 de inyección y C.

## Lecciones reutilizables

- Los tokens con activación masiva **dominan cualquier regresión sobre estados ocultos** (92 % del error en 8 tokens). Hay que informar el error por token, no agregado.
- Al fusionar neuronas, las de pico **no deben ser compañeras**: en B recibían columnas de unas 200 neuronas cada una.
- Un recorte que conserva la KL en capas y vocabulario (0,199) puede romperse entero por la anchura: conviene medir cada operación por separado antes de diseñar el alumno.
