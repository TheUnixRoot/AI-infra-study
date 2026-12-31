# Pre-registro E0c · Control positivo a media profundidad y generalidad de la huella de `gdp_v2` (CPU FP32, 0 €)

- **Estado:** borrador para congelar. Se congela con un commit y el tag `e0c-prereg` **antes** de medir. `run.sh --validatec`,
  `--runc` y `--analyzec` se niegan sin el tag o si los ficheros congelados difieren de él.
- **Ficheros congelados** (carpeta `b3_11_e0a_state_mechanism/`): este documento, `e0c_analyze.py`, `e0a32_analyze.py`
  (E0c importa de él `layer_max`), `e0a_run.py`, `e0a_math.py`, `e0a_tasks.py` y `fetch_natural.py`; y `tests/test_b3_11_e0c.py`.
  Sus SHA-256 (blob de git, LF) van a `STATE_E0c.md`.
- **Desviaciones:** en `DEVIATIONS.md` con la etiqueta `E0c`.

## 0. De dónde sale

E0a-32K (semillas 3–7) confirmó una huella: con relleno repetitivo, `gdp_v2` concentra en la capa 25 una norma de estado
mayor que con texto natural (máximo por capa R/N `1,83` frente a `0,72` en `gdn` y `0,68` en `gdp_v1`). Dejó tres huecos:

1. **El control positivo no falló.** `gdp_v1` acertó 5/5 a 32K con la clave en `d = 0.0`. En las tandas falla a 32K
   (passkey `20 %`, NIAH `13 %`), y la forense CPU FP32 de `gdp_v1` vio sus fallos en `d = 0.25` y `0.5`.
2. **Un solo texto repetitivo.** Las cinco secuencias R eran la misma frase periódica con otra clave.
3. **Sin daño medible.** `gdp_v2` acertó 5/5; su margen R fue el más bajo, pero solo como descriptivo.

E0c ataca los tres a la vez, a 32K, sin tocar nada de lo ya medido.

## 1. Qué decide E0c

- **C' (control positivo):** con la aguja en `d = 0.25` y `0.5`, ¿pierde `gdp_v1` margen frente a `gdn` con los mismos
  prompts? Si no, el montaje no reproduce el fallo de `gdp_v1` y la línea de mecanismo se cierra.
- **H1g (generalidad):** ¿la huella de `gdp_v2` aparece con otras frases periódicas, no solo con la de E0a?
- **H3 (daño):** ¿`gdp_v2` pierde margen frente a `gdn` con relleno repetitivo más que con natural?

No mide exactitud con potencia (16 prompts por modelo): eso es E0b.

## 2. Modelos

Los de `STATE.md`, sin cambios: `gdn` en `ec4d2b6c`, `gdp_v1` en el tag `v1` y `gdp_v2` en el tag `v2`. CPU FP32, backends
`pytorch`, tokenizador `Qwen/Qwen3-0.6B-Base`.

## 3. Entradas

- `e0a_tasks.build_depth` (nuevo; `build` no cambia): INTRO + relleno[:pos] + aguja + relleno[pos:], con exactamente 32.768
  tokens y pos = round(d · |relleno|). Comprobado con el tokenizador real: la aguja empieza en el token 8.208 (`d = 0.25`)
  y 16.386 (`d = 0.5`).
- **Rellenos:**
  - `R1`: la frase periódica de E0a (periodo de 25 tokens);
  - `R2`: «The cat sat on the mat…» (21 tokens);
  - `R3`: «Rivers run to the sea…» (33 tokens).

  Ninguno contiene cifras. `N` es un tramo de WikiText-103 `test` (el mismo fichero, SHA-256 `3dbe1b6a…`) elegido por semilla.
- **Profundidades** `0.25` y `0.5`. **Semillas** `8` y `9` (nuevas; la semilla fija la clave y, en N, el tramo de texto).
- Prompt = (relleno, profundidad, semilla): 4 × 2 × 2 = **16 por modelo**, y los mismos 16 para los tres modelos, que así
  quedan emparejados. En total, 48 pasadas de 32K.

## 4. Validez previa

1. `./run.sh --validatec --natural-text <txt>` con el runner congelado: las mismas pruebas de la §4 de E0a, en
   `artifacts/e0c/e0a_validity.json`. `--runc` se niega sin `ok = true`.
2. El analizador devuelve `INVALID_INPUT` si falta alguna celda o algún margen, si cambia el conjunto de cabezas o si hay
   un valor no finito.

## 5. Mediciones

Por pasada: `norm_trace` por cabeza cada 512 tokens (7 cifras significativas), y de ahí $\mathrm{LN}_{\max}$ (máximo sobre las
capas lineales de la mediana del último 25 % de la norma exacta de la capa, como en E0a-32K) con la capa donde cae. Además,
el **margen** a 32K (suma de log-probs de la clave con *teacher forcing*, FP32) y el acierto del primer token. Sin
repetición BF16 y sin márgenes intermedios: con la aguja en medio no hay prefijos válidos.

## 6. Hipótesis y reglas de decisión (`e0c_analyze.py`)

| Id | Regla | Por qué |
| :-- | :-- | :-- |
| **C'** | en los 16 prompts emparejados, mediana de (margen `gdp_v1` − margen `gdn`) $\le -1$ nat **y** `gdp_v1` por debajo de `gdn` en $\ge 12$ de 16 (signo unilateral, $p = 0{,}038$) | el control falla donde la forense lo vio fallar |
| **H1g** | para cada texto $r \in \{R1, R2, R3\}$: los 4 cocientes $\mathrm{LN}_{\max}(v2, r)/\mathrm{LN}_{\max}(v2, N)$ (mismo $d$ y semilla) $> 1$ **y** su mediana $\ge 2\times$ la mayor de las de `gdn` y `gdp_v1`; H1g si se cumple en **al menos 2 de los 3** textos | la huella de E0a-32K no es propia de una frase; `2×` como allí |
| **H3** | mediana de (margen `gdp_v2` − margen `gdn`) en los 12 prompts R $\le -1$ nat **y** al menos 1 nat peor que la misma mediana en los 4 prompts N | `gdp_v2` sufre con la repetición, no en general |

Descriptivos (no deciden): la capa del máximo por modelo y relleno (se espera la 25 en $\ge 9$ de las 12 celdas R de
`gdp_v2`); aciertos del primer token por modelo, relleno y profundidad; márgenes y normas medianas; C' por profundidad.

## 7. Interpretación y brazos de E0b (automático: `E0b_arms`, `reading`)

| Resultado | Lectura | Brazos de E0b |
| :-- | :-- | :-- |
| C', H1g y H3 | el montaje ve el fallo de `gdp_v1`, la huella de `gdp_v2` es general y va con pérdida de margen | exactitud `n = 200` + `β ≤ 1` en `gdp_v1` + tope de norma en la capa 25 de `gdp_v2` (confirmatorio) |
| C' sin H1g o sin H3 | el control falla, pero la huella de `gdp_v2` no explica ningún daño | exactitud + `β ≤ 1` en `gdp_v1` (+ tope exploratorio si H1g) |
| sin C' | el montaje no reproduce el fallo de `gdp_v1` ni a media profundidad | **cerrar la línea de mecanismo**; E0b solo si interesa la exactitud `gdp_v2` frente a `gdn` |

El brazo `β ≤ 1` en `gdp_v1` viene de la forense (recortar $\beta \le 1$ rescató `d = 0.25/0.5`, `+2,83` y `+2,86` logits):
con C' es una intervención con efecto conocido que valida E0b.

## 8. Formato y órdenes

`artifacts/e0c/e0a_heads.jsonl` y `artifacts/e0c/e0a_margins.jsonl`, con el esquema de E0a-32K más el campo `depth`.

```bash
./run.sh --validatec --natural-text D:/e0a/wikitext103_test.txt
./run.sh --runc      --natural-text D:/e0a/wikitext103_test.txt   # 48 pasadas de 32K
./run.sh --analyzec                                             # -> artifacts/e0c/e0c_verdict.json
```

## 9. Coste y tiempo (CPU, 0 €)

E0a-32K midió 552–665 s por pasada de 32K (con márgenes a 16K y 24K; aquí no los hay): **≈ 8–9 h** para las 48 pasadas,
reanudables. La primera pasada de cada modelo fija la cifra real en `STATE_E0c.md`.

## 10. Límites

- 16 prompts por modelo y 2 semillas: C' y H3 solo ven efectos grandes (≥ 1 nat). Un efecto real pero pequeño quedaría
  sin detectar.
- La plantilla de passkey es la reconstruida (el generador de las tandas no está publicado). Si C' no se cumple, puede ser
  porque esta plantilla no reproduce el fallo de las tandas, no porque `gdp_v1` no falle.
- Cada texto R sigue siendo un único texto (2 profundidades × 2 claves). La generalidad se mide con 3 textos, no con una
  muestra de textos.
- Los umbrales se fijan conociendo E0a y E0a-32K. La protección es que los prompts (profundidades, textos R2/R3, semillas 8–9)
  son nuevos.
