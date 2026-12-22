# B3.10 · Router «System 0» en CPU

> **Cerrado el 2026-12-22: descartado.** No se despliega ni se sigue explorando.

**Pregunta:** ¿puede un modelo local, que quepa en un Worker y decida en menos de 2 ms de CPU, sustituir o respaldar al router
con embeddings? ¿Aporta algo que sea ternario?

**Conclusión** (prompts reales en español, etiquetados por IA y **sin revisión humana**):

1. **No sustituye** al router con embeddings: 71,1 % frente a 79,3 % (−8,2 puntos, IC95 [−14,3, −2,3]).
2. **Como respaldo sí mejora** a la heurística de palabras clave (71,1 % frente a 46,9 %), **pero solo destilando** el router
   de producción. Entrenado únicamente con prompts sintéticos no la mejora (50,7 %, +3,8 [−4,2, +11,8]).
3. **Lo que importa son los datos, no el modelo.** Destilados, el MLP ternario, FP32, INT8 y los lineales quedan empatados
   (71-73 %). El ternario no aporta nada que no dé un modelo lineal de tamaño parecido.

Sin gasto: CPU, sin Modal ni GPU; los embeddings del maestro, dentro de la cuota gratuita de Workers AI.
Especificación escrita antes de cada fase: [`SPEC.md`](SPEC.md).

## Fase 2 · Prompts reales y destilación

320 primeros mensajes en español de OASST2 (Apache-2.0), etiquetados a ciegas antes de ejecutar ningún router
([`heldout/PROTOCOL.md`](heldout/PROTOCOL.md)). 164 caen en alguno de los 8 dominios. Cifras de
[`artifacts/phase2.json`](artifacts/phase2.json).

| Modelo | Top-1 real (164) | Frente a palabras clave [IC95] | Reservadas sintéticas |
| :-- | --: | --: | --: |
| Heurística de palabras clave | 46,9 | | 44,8 |
| Router de producción (embeddings) | 79,3 | +32,3 [+24,4, +40,2] | 85,7 |
| C-ter, solo sintéticos | 26,7 | −20,2 [−29,8, −10,7] | 68,7 |
| D-C-ter, solo sintéticos | 50,7 | +3,8 [−4,2, +11,8] | 69,2 |
| D-C-ter + 250 reales | 60,6 | +13,7 [+7,4, +20,0] | 65,5 |
| D-C-ter + 500 | 69,9 | +22,9 [+16,0, +30,0] | 63,6 |
| D-C-ter + 1000 | 72,6 | +25,6 [+18,7, +32,6] | 63,2 |
| **D-C-ter + 3910** | **71,1** | **+24,1 [+17,2, +31,1]** | **62,2** |

- **G5 (destilar mejora ≥ 5 puntos en real): pasa**, +20,4 [+12,9, +27,9].
- **G6 (sin perder más de 2 puntos en las sintéticas): no pasa**, −7,0 [−14,0, −0,3]. El modelo destilado aprende la
  distribución real y olvida parte de la sintética.
- La mejora se estanca hacia los 1000 ejemplos.

Exploratorio, decidido tras ver lo anterior ([`artifacts/phase2_explore.json`](artifacts/phase2_explore.json)):

| Destilado con los 3910 | Top-1 real | Reservadas | Pesos gzip |
| :-- | --: | --: | --: |
| D-B · n-gramas con hash + palabras clave, lineal INT8 | 73,2 | 60,0 | 86 KiB |
| D-C-fp32 | 71,6 | 62,4 | 1919 KiB |
| A · TF-IDF, lineal INT8 (necesita vocabulario) | 71,3 | 68,7 | 294 KiB (sin el vocabulario) |
| D-C-int8 | 71,3 | 62,4 | 282 KiB |
| D-C-ter | 71,1 | 62,2 | 94 KiB |

Las filas INT8 se miden ya cuantizadas. Las diferencias entre D-C-ter y FP32, INT8 y los dos lineales no son distinguibles de
cero. **Si hubiera que desplegar uno, sería el lineal con hash** (su latencia no se midió; hace menos cálculo que la familia C).

## Qué dice de producción

- En prompts reales el router de producción baja a 79,3 % (85,7 en las sintéticas reservadas).
- **La mitad de los prompts (156 de 320) no es de ninguno de los 8 dominios**, y el router no tiene forma de decirlo: el margen
  entre los dos primeros separa mal esos casos (AUROC 0,73).
- La heurística de palabras clave no encuentra ninguna señal en el 72 % de los prompts reales.
- Enrutar el texto sin normalizar, que parecía ganar +1,7 puntos, **no se confirma** (−1,8 [−4,9, +0,6]).

OASST2 no es el tráfico del gateway: son indicios, no medidas de producción.

## Fase 1 · Solo sintéticos

Con las 48 familias reservadas sintéticas, `D-C-ter` (83 KiB) daba 69,2 % frente a 44,8 % de la heurística, y con eso se
concluyó que ya la mejoraba. **La fase 2 lo desmiente para prompts reales.** Tabla completa en
[`artifacts/quality.json`](artifacts/quality.json) (puertas G1-G4: las pasaban C-ter y D-C-ter en las reservadas).

El ternario superaba allí a FP32 (+8,3 puntos en `C`) con todos los modelos al 100 % en entrenamiento: el umbral ternario
actuaba como regularizador ([`artifacts/diag_ternary.json`](artifacts/diag_ternary.json)). Con 4224 ejemplos la ventaja
desaparece (−0,5 [−2,6, +1,6]).

## Latencia en V8 ([`artifacts/latency.json`](artifacts/latency.json))

Familia C (la misma arquitectura destilada), Node 22, un hilo, con la extracción de rasgos: p99 de 0,21-0,26 ms sobre los
prompts sintéticos y 0,69-0,93 ms con 1500 caracteres. JavaScript y Python coinciden en todos los prompts. No incluye las
señales de palabras clave (el gateway ya las calcula) ni está medida en el hardware de Workers.

## Límites

- Las etiquetas reales las puso un modelo de IA. La exploración se cerró sin la revisión humana de 40 elementos que pedía el protocolo; la hoja queda en
  [`heldout/revision_humana.csv`](heldout/revision_humana.csv) y `python heldout/review.py score`.
- `DEPORTE` no tiene ningún ejemplo real; `LEGAL`, `LONGEVIDAD`, `NUTRICION` y `FINANZAS` tienen entre 2 y 7.
- El maestro no tiene clase «ninguno»: los prompts fuera de dominio del pool entran forzados en uno de los 8.
- Un solo pool y una sola semilla para las submuestras. Candidato E (embeddings estáticos) sin ejecutar.

## Reproducir

El entrenamiento sintético, el léxico y el router están en el repo privado del gateway; aquí no hay prompts privados ni pesos.

```bash
GATEWAY=/ruta/al/gateway ./run.sh                              # fase 1
python -I pool_oasst2.py oasst2.jsonl.gz heldout/sample.jsonl pool.jsonl
# en el gateway, con LH_SET=oasst-test (sample.jsonl) y LH_SET=oasst-pool (pool.jsonl):
#   linear-heads-prod.ts external <jsonl> · keywords · embed-linear-heads.py · linear-heads-prod.ts prod
python phase2.py --gateway /ruta/al/gateway
python phase2_explore.py --gateway /ruta/al/gateway
```
