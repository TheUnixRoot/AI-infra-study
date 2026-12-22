# B3.10 · Router «System 0»: especificación previa

Congelada **antes** de entrenar o medir ningún candidato (2026-12-22). Un cambio se añade abajo como enmienda fechada; lo escrito no se edita.
Sin gasto (ni Modal ni GPU): todo corre en CPU.

## Pregunta

1. ¿Puede un modelo local, que quepa en un Worker, sustituir a la heurística de palabras clave del gateway cuando el embedding
   no responde?
2. ¿Aporta algo el ternario frente a INT8 y FP32 a esta escala?

No se busca sustituir al router con embeddings: es el techo, no el rival.

## Datos

Viven en el repo privado del gateway y **no se copian aquí**; los scripts reciben su ruta (`--gateway`). Aquí solo entran métricas agregadas.

| Conjunto | Tamaño | Uso |
| :-- | :-- | :-- |
| Entrenamiento | 314 prompts, 96 familias | ajuste e hiperparámetros (GroupKFold por familia) |
| Reservadas (**principal**) | 230 prompts, 48 familias | una evaluación por candidato |
| Held-out del gateway | 48 prompts | secundario |

Ambos conjuntos de prueba ya se usaron para medir el router de producción; ningún candidato de aquí se ha ajustado con ellos.

## Candidatos (todos los que se probarán)

| Id | Modelo |
| :-- | :-- |
| REF | heurística de palabras clave (código de producción, ejecutado tal cual) |
| A | TF-IDF (carácter 3-5 + palabra 1-2) + regresión logística: suelo de calidad |
| B | n-gramas de carácter con hash (3-5) + regresión logística |
| C-fp32 / C-int8 / C-ter | familia C: hash → tabla `B×d` → capa oculta `d` → 8 clases. INT8 es cuantización posterior; ternario se entrena con STE |
| D-* | B y C-fp32 / C-ter con las 8 señales de palabras clave como entradas extra |
| E | embeddings estáticos multilingües: **pendiente** de poder descargar pesos; si no, no se ejecuta |

Rejilla de la familia C: `B ∈ {4096, 16384}`, `d ∈ {32, 64}`, decaimiento `∈ {1e-4, 1e-2}`; 200 épocas, Adam `lr = 0,01`.
La configuración se elige con FP32 por GroupKFold en entrenamiento y la comparten las tres precisiones. 5 semillas (0-4), se promedia.

## Umbrales

| Puerta | Regla |
| :-- | :-- |
| G1 calidad | top-1 en reservadas ≥ REF + 10 puntos, y límite inferior del IC95 pareado (bootstrap de familias) > 0 |
| G2 latencia | p99 ≤ 2 ms por prompt en V8 (Node 22, un hilo), incluida la extracción de rasgos |
| G3 tamaño | pesos ≤ 1 MiB tras gzip |
| G4 ternario | C-ter − C-fp32 ≥ −1 punto **y** ocupa menos que C-int8 tras gzip |

La latencia medida es la de este contenedor, no la del hardware de Workers.

## Enmiendas

**2026-12-22, tras la primera ejecución.**

- Detalles que la especificación no fijaba: en ternario, la tabla y la capa oculta son ternarias; la cabeza de 8 clases y los
  sesgos quedan en FP32 (y cuentan en el tamaño). Las señales de palabras clave entran como `log1p`.
- Añadido **exploratorio**: `diag_ternary.py`, para explicar por qué el ternario supera a FP32.
- Recomendar `D-C-ter` en vez de `C-ter` usa el held-out, que era secundario: es una elección **posterior a los resultados**.
