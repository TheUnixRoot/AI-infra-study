# Rúbrica de evaluación de experimentos · v1.0 (congelada 2026-12-21)

> **Estado: congelada.** Esta versión **no se edita**: un cambio es una versión nueva con entrada en el registro del final.
> El cuerpo contiene principios, ejes, el árbol de decisión y reglas de forma. Los **parámetros** (umbrales, tamaños de bloque, corpus, ventanas) viven en el
> [Anexo A](RUBRICA_ANEXO_A.md), versionado aparte (`annex_version` A1). Todo veredicto lleva `rubric_version` y `annex_version`.

## 0. Principios

1. Un experimento se juzga por **ejes y por clase**, no por un número. "Mejor" es siempre "mejor en qué eje, frente a qué referencia".
2. La referencia es **la mejor alternativa existente a igual memoria**, no solo el modelo original.
3. Se **declara antes de ejecutar**: caso de uso, eje de victoria, referencias y variantes que se van a probar. Nada se elige tras ver resultados.
4. Cifras solo de ejecuciones reales, con harness validado (§3). Lo que no se puede evaluar es *no evaluable*, no fallo.
5. La rúbrica se aplica también a resultados antiguos, sin reejecutar (§8).
6. Notación: coma decimal y **sin separador de miles** (9686, no 9.686). Unidades en GiB/MiB (binarias), nunca GB.

## 1. Ejes

| Eje | Magnitud | Medición |
| :-- | :-- | :-- |
| **Memoria** | **VRAM residente** en el dispositivo según el allocator del runtime (no `nvidia-smi`): pesos + estado/KV + buffers, a cada contexto declarado | Pico medido. Se declara el *offload* (p. ej. PLE o expertos en CPU); no se comparan configuraciones con offload distinto. En CPU, la RAM del host cuenta como VRAM |
| **Estado** | Crecimiento del estado con la longitud T: constante, lineal (KV de atención softmax) o el orden declarado (p. ej. constante en T con tamaño polinómico en la dimensión, Power Retention) | Medido a los contextos de §1.1 |
| **Calidad** | Fidelidad a la referencia (§2) | KLD y SameTop si hay logits comparables (mismo tokenizador); si no, suite de tareas (Anexo A). PPL solo en bits por byte |
| **Calidad a memoria fija** | Calidad dentro de un presupuesto de VRAM total (pesos + estado a contexto C) | Una curva por contexto |
| **Coste de servir** | $/Mtok, coste por LoRA, cold start | Ledgers y `PRODUCTION_CONTRACT.md`. Solo cuenta como victoria en la clase C |
| **Implementación (diagnóstico)** | tok/s como % del techo teórico (ancho de banda / bytes leídos por token) | **Nunca es criterio de éxito.** Un % bajo indica oportunidad de kernel, no defecto del modelo |

### 1.1 Contextos

Obligatorios **4K y 32K**. Si el modelo promete, se extiende a 64K y 128K en cloud. Cada informe incluye la columna *cabe en 2 GiB de VRAM (GTX 1050): sí/no*.
Cada contexto define su **propia frontera** (§2). Para modelos de estado acotado, la KLD se mide además por tramos de posición (0–4K, 16–32K) y se exige una tarea de recuperación (Anexo A).

## 2. Referencias

- **Referencia de calidad (REF):** la máxima precisión publicada oficialmente del modelo base (BF16, F16 QAT, FP8…), o del *teacher* si la arquitectura difiere.
- **Frontera de cuantizaciones oficiales (FQ):** puntos (VRAM, calidad) de las cuantizaciones oficiales del modelo base (o, si no existen, de las fuentes que admita el Anexo A), **medidos en el mismo harness**. Es una **función escalón**:
  `FQ(v)` = la mejor calidad entre las cuantizaciones oficiales con VRAM ≤ v. No se interpola (una cuantización intermedia que no existe no es una alternativa real).
  Por debajo del punto oficial más pequeño, `FQ(v)` es la calidad de ese punto. Si solo hay un punto oficial, la frontera solo tiene ese punto (el Anexo A define cuantizaciones propias de respaldo).
- **Referencia de comunidad (RC):** modelo existente más cercano en parámetros y en VRAM (ventana en el Anexo A), reevaluado en el mismo harness. Si no hay ninguno dentro de la ventana, `RC = n/a` y se informa el más cercano.
- **Cada (modelo, formato) es un punto.** Un modelo podado que luego se cuantiza es un punto nuevo.
- **Harness distinto:** admitido solo si el modelo base pasa una *puerta de identidad* entre ambos (Anexo A) y los logits los puntúa el mismo evaluador.

## 3. Control previo

Antes de medir el candidato: (a) la puerta de identidad, si hay más de un harness; (b) el base reproduce su PPL (bits por byte) dentro de la tolerancia del Anexo A frente a una
referencia independiente (`llama-perplexity` sobre el mismo texto), y (c) Q8_0 oficial frente a REF por debajo de la tolerancia del Anexo A.
Si falla, el experimento es *no evaluable* y se anota el incidente. (Caso real: profesor de Gemma 26B con PPL 9686, esperado 15–30: harness roto.)

## 4. Estadística y anti-trampas

- **IC95 sobre la diferencia pareada** candidato − referencia, por bootstrap con remuestreo por **bloques de tokens** (tamaño y número mínimo en el Anexo A). No se exige que los IC individuales no se solapen.
- **El veredicto se emite solo sobre un split heldout** no usado para seleccionar, calibrar ni entrenar. Se declara el número de variantes probadas.
- **Antes de lanzar** se compromete (commit) el hash del `spec` y de los corpus. Calibración (imatrix/GPTQ), entrenamiento y evaluación son **disjuntos** (0 ventanas compartidas, Anexo A).
- **Contaminación:** se audita la suite de tareas frente a los datos de entrenamiento del candidato.
- **Bandera automática:** un candidato que bate a la referencia en PPL en cualquier dominio se marca para auditoría (sugiere fuga o artefacto), no se celebra.

## 5. Árbol de decisión

Se aplica en este orden; **la primera clase cuya condición se cumple es la clase base**:

| # | Clase | Condición |
| :-- | :-- | :-- |
| 1 | **G · No evaluable** | Falta el control (§3), la REF medida en el mismo harness o una medida obligatoria. En modo retro (§8), solo si falta el control o la REF |
| 2 | **F · Positivo falso** | Una auditoría o repetición (semilla distinta y segundo corpus) no reproduce la mejora. Retirar si se publicó |
| 3 | **A · Dominante** | Existe un punto oficial P con calidad ≥ Q4 (Q4 o mejor) tal que el candidato tiene **menos VRAM** que P y calidad no peor que P: límite superior del IC95 de ΔKLD(cand − P) ≤ δ y límite inferior de ΔSameTop ≥ −δ′ |
| 4 | **B · Nuevo punto de la frontera** | No es A, y el candidato tiene calidad **mejor que `FQ(VRAM del candidato)`** con el IC95 completo por debajo |
| 5 | **C · Especializado** | No es A ni B, pero gana en el caso de uso **declarado antes** (§6) y no es E a **iso-VRAM total** (pesos + estado) en el contexto declarado frente a la mejor alternativa con KV cuantizado o ventana deslizante |
| 6 | **D · Negativo útil** | No es A, B ni C; hipótesis predeclarada, control superado, causa diagnosticada y documentada |
| 7 | **E · Fallido** | El resto: sobre o por debajo de la frontera sin hallazgo explicado |

**Etiquetas** (no son clases): **B+** = supera a RC (IC95 de la diferencia pareada) a VRAM igual o menor; se anota aunque el modelo no sea utilizable. **(retro)** = ver §8.
Si no existe `FQ` por debajo del tamaño del candidato (menos VRAM que cualquier cuantización oficial), el candidato se compara contra el punto más pequeño y se anota `fuera de rango`.

### 5.1 Grado de uso (eje independiente de la clase)

Cada **artefacto** lleva además un grado de uso con **siglas**, que no sustituye ni modifica la clase del §5 (que describe el tipo de resultado) y se escribe siempre al lado de ella (p. ej. `C · P`):

| Sigla | Nombre | Definición operativa |
| :-- | :-- | :-- |
| **P** | Production | Se sirve en producción con un contrato escrito (`PRODUCTION_CONTRACT.md`: modelo base, adaptadores, parámetros, medidas de arranque) y un coste de servir medido |
| **E** | Enthusiast | Una persona con el hardware declarado lo ejecuta de forma reproducible con el artefacto publicado y sus límites documentados, pero sin contrato ni garantía de servicio |
| **R** | Research | El valor está en la evidencia y el método; el artefacto no es utilizable tal cual (incoherente, incompleto o sin curación) |
| **Z** | Desech | El artefacto se descarta y no se publica como utilizable; los datos y el postmortem pueden publicarse como clase D |

El grado es un **estado fechado** del artefacto: puede cambiar con el tiempo (p. ej. de E a P al ponerlo en producción) y cada cambio se anota con su fecha. La clase, en cambio, se emite con una versión de la rúbrica y no se reescribe (§9).

## 6. Clase C: casos de uso admitidos

Se declaran en el `spec` antes de lanzar, con eje de victoria, referencia y umbral. Ejemplos: estado acotado en contexto largo (estado constante en T frente a KV lineal en T),
calidad a iso-VRAM con contexto largo, coste por LoRA activo. Un caso de uso no declarado no puede reclamar C. Con estado acotado es obligatoria la tarea de recuperación a largo plazo.

### 6.1 Tipo de experimento: mejora o reimplementación

El `spec` declara `tipo: mejora | reimplementación`.

- **Reimplementación:** se sigue el método publicado por un tercero (fuente oficial enlazada), se ejecuta con los recursos propios y **se intenta batir su resultado**, no copiarlo. El `spec` añade:
  1. la **fuente** del método y el resultado que se intenta batir (su modelo publicado es la RC, §2, si existe);
  2. la lista de **desviaciones** respecto al original (modelo base, escala, datos, hardware, presupuesto), con su motivo;
  3. el **alcance**: el veredicto vale únicamente para el tamaño y la configuración medidos, **no se extrapola a escalas mayores**.
- El veredicto usa el mismo árbol de decisión (§5). La etiqueta **B+** es la que dice si se ha batido al original a VRAM igual o menor.
- Una reimplementación que no iguala al original, bien medida y con la causa documentada (por ejemplo, modelo base mucho más pequeño o menos presupuesto), es D, no E.

## 7. Artefacto publicable

Modelo base y herramientas con revisión fijada; `spec` completo y comando de reproducción; `metrics.json` crudo con control e IC; comparación con FQ y RC;
model card con **lo que empeora**, licencia heredada y coste de reproducirlo. Los D se publican igual que los positivos.

## 8. Reevaluación retroactiva

Los resultados anteriores se reclasifican **sin reejecutar**, con las medidas existentes. La clase lleva la etiqueta **(retro)**, la lista de requisitos ausentes (contexto 4K/32K, FQ propia, split heldout…) y las fuentes.
Solo es G si falta el control (§3) o una REF en el mismo harness. Una reevaluación se escribe aparte (`playbook/reevaluaciones/`) y **nunca modifica el documento original**.

## 9. Inmutabilidad

`v1.0` se congela tras la aprobación. Las correcciones son versiones nuevas; un veredicto ya emitido no se cambia, se añade uno nuevo con la versión más reciente.

## Registro de cambios

- `v1.0` (2026-12-21): congelada. Único ajuste respecto a `rc4`: la FQ admite las fuentes de respaldo del Anexo A cuando no hay cuantizaciones oficiales (§2).
- `v1.0-rc4`: grado de uso P/E/R/Z como eje independiente (§5.1).
- `v1.0-rc3`: tipo de experimento (§6.1): mejora o reimplementación, con fuente, desviaciones y alcance.
- `v1.0-rc2`: tras revisión externa: árbol de decisión ordenado, frontera escalón, modo retro, anti-trampas, anexo de parámetros.
- `v1.0-rc1`: primer borrador.
