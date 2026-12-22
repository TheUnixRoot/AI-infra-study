# B3.10 · Router «System 0» en CPU

**Conclusión:** un modelo local de **83 KiB** y menos de **1 ms** mejora claramente a la heurística de palabras clave como
respaldo cuando el embedding no responde. **No sustituye** al router con embeddings, que sigue muy por delante.

Especificación escrita antes de medir: [`SPEC.md`](SPEC.md). Sin gasto: CPU, sin Modal ni GPU.

## Calidad (top-1 de dominio, 8 clases)

`Δ` = diferencia pareada con la heurística, IC95 por bootstrap de familias. 5 semillas en la familia C.
Cifras de [`artifacts/quality.json`](artifacts/quality.json).

| Modelo | Reservadas (230, **principal**) | Δ [IC95] | Held-out (48) | gzip |
| :-- | --: | --: | --: | --: |
| Heurística de palabras clave (referencia) | 44,8 | | 83,3 | |
| A · TF-IDF + logística | 73,9 | +29,1 [+16,1, +42,5] | 64,6 | sin medir |
| B · n-gramas con hash, lineal | 61,7 | +17,0 [+2,7, +30,9] | 47,9 | sin medir |
| D-B · B + palabras clave | 57,0 | +12,2 [+3,9, +21,3] | 83,3 | sin medir |
| C-fp32 | 60,4 | +15,7 [+2,4, +29,2] | 48,3 | 1944 KiB |
| C-int8 | 60,6 | +15,8 [+2,6, +29,3] | 47,9 | 211 KiB |
| C-ter | 68,7 | +23,9 [+11,2, +36,8] | 57,1 | 84 KiB |
| D-C-fp32 | 65,7 | +20,9 [+11,9, +30,6] | 83,3 | 1945 KiB |
| D-C-int8 | 66,0 | +21,2 [+12,3, +30,9] | 82,9 | 219 KiB |
| **D-C-ter** (C-ter + palabras clave) | **69,2** | **+24,4 [+14,7, +34,9]** | **87,5** | **83 KiB** |
| Router de producción (techo) | 85,7 | +40,9 [+29,4, +52,6] | 95,8 | |

## Latencia en V8 ([`artifacts/latency.json`](artifacts/latency.json))

Familia C, Node 22, un hilo, con la extracción de rasgos: p99 de `0,21-0,26 ms` sobre los prompts del estudio y `0,69-0,93 ms`
con el texto más largo posible (1500 caracteres). La inferencia en JavaScript coincide con la de Python en todos los prompts.
No incluye el cálculo de las señales de palabras clave (lo hace ya el gateway) ni está medida en el hardware de Workers.

## Puertas

| Puerta | C-int8 | C-ter | D-C-int8 | D-C-ter |
| :-- | :--: | :--: | :--: | :--: |
| G1 calidad (≥ +10 y límite inferior > 0) | pasa | pasa | pasa | pasa |
| G2 p99 ≤ 2 ms | pasa | pasa | pasa | pasa |
| G3 ≤ 1 MiB gzip | pasa | pasa | pasa | pasa |
| G4 ternario no inferior y menor que INT8 | | pasa | | pasa |

Las puertas se declararon solo sobre las reservadas. En el held-out, los modelos **sin** palabras clave quedan muy por debajo de
la heurística: `C-ter` pasa las puertas pero no lo desplegaría. `D-C-ter` aguanta en los dos conjuntos (elección posterior a los
resultados).

## Sobre el ternario

El ternario supera a FP32 (`C`: +8,3 puntos [+4,5, +12,1]; `D-C`: +3,6 [−0,0, +7,1]). **No es una ventaja general demostrada:**
todos los modelos aciertan el 100 % en entrenamiento, así que están sobreajustados con 314 ejemplos, y el umbral ternario
probablemente actúa como regularizador. Se descartó que fuera ruido de celdas no entrenadas
([`artifacts/diag_ternary.json`](artifacts/diag_ternary.json)). Lo que sí se sostiene: aquí no pierde calidad y ocupa
unas 2,5 veces menos que INT8.

## Límites

- Entrenamiento y pruebas son prompts **sintéticos, cortos** (máximo 537 caracteres) y en español.
- Los dos conjuntos de prueba discrepan mucho (la heurística da 44,8 y 83,3): con 48 familias cada uno, un solo conjunto engaña.
- Candidato E (embeddings estáticos) sin ejecutar: no se pudieron descargar pesos.

## Siguiente paso

Held-out de prompts **reales** (OASST2, Apache-2.0), etiquetado a ciegas: [`heldout/PROTOCOL.md`](heldout/PROTOCOL.md).

## Reproducir

Los datos están en el repo privado del gateway; aquí no hay prompts ni pesos.

```bash
GATEWAY=/ruta/al/gateway ./run.sh --smoke-test
GATEWAY=/ruta/al/gateway ./run.sh
python diag_ternary.py --gateway /ruta/al/gateway
```
