# B3.11 · E0a: mecanismo de la norma del estado en los híbridos GDN/GDP (CPU FP32, 0 €)

Continuación del cierre de la [Fase 1 de atención lineal](../artifacts/power_retention_gdp/README.md). En `gdp_v2`, $\|S\|_F$
crece con el relleno repetitivo del passkey (`570 → 1304` de 2K a 32K, solo en `d = 0.0`) y no con el de NIAH. E0a pregunta
**por qué**, sin medir exactitud: qué mecanismo (M1–M5) es compatible con ese crecimiento y si el redondeo BF16 del núcleo
pierde más información cuando la norma es alta (S). Con eso se fijan los brazos del experimento de pago E0b.

Diseño, hipótesis y umbrales: [`PREREGISTRATION_E0a.md`](PREREGISTRATION_E0a.md). **No se genera ningún dato real antes de
congelarlo con el tag `e0a-prereg`**; `run.sh --run` y `--analyze` lo comprueban.

| Fichero | Qué hace |
| :-- | :-- |
| `e0a_math.py` | RNE a BF16 por bits, $\|A_t\|_2$ exacta (QR en $\mathrm{span}(k_1,k_2)$), recurrencia delta por bloques en FP32 o con los puntos de redondeo de `fla-core 0.6.1`, acumuladores por cabeza |
| `fetch_natural.py` | Descarga la partición `test` de WikiText-103 en una revisión fija y construye el texto del relleno N |
| `e0a_tasks.py` | Prompts de passkey con relleno R (periódico) o N (texto natural), clave en `d = 0.0` |
| `e0a_run.py` | Carga los checkpoints de HF en CPU FP32, envuelve `gdp_forward`/`gdn_forward`, mide por tramos de 512 y escribe JSONL reanudable |
| `e0a_analyze.py` | Análisis congelado (M1–M5, S, brazos de E0b), solo `numpy` |
| `e0a_analyze_guarded.py` | El mismo análisis sin las cabezas con norma 0 tras el redondeo de E0a, con sensibilidad (desviación en `DEVIATIONS.md`) |
| `e0a32_analyze.py` | Análisis congelado de E0a-32K (H1, H1b, H2, control C), solo `numpy` |
| `run.sh` | `--smoke-test` · E0a: `--validate` `--run` `--analyze` `--analyze-guarded` · E0a-32K: `--validate32` `--run32` `--analyze32` |

## Orden de trabajo

```bash
./run.sh --smoke-test                       # pruebas offline (sintéticas), < 30 s
python fetch_natural.py --out D:/e0a/wikitext103_test.txt   # texto del relleno N (fuera del repo)
./run.sh --validate --natural-text D:/e0a/wikitext103_test.txt   # §4 -> artifacts/e0a_validity.json
# rellenar STATE.md (SHA-256, revisiones de HF, pip freeze), commit y: git tag e0a-prereg
./run.sh --run --natural-text D:/e0a/wikitext103_test.txt [--margins-bf16]
./run.sh --analyze                          # -> artifacts/e0a_verdict.json
```

- **Entorno:** Python 3.10+, `torch` (vale la versión CPU), `transformers` 5.x, `numpy`, `huggingface_hub`. No hace falta
  `fla` ni Triton: `run.sh` fija `RETENTION_GDP_BACKEND=pytorch` y `RETENTION_GDN_BACKEND=pytorch`, y `e0a_run.py` registra
  un módulo `fla` vacío solo para pasar la comprobación de imports de `transformers` (si algo lo usara, fallaría). En
  Windows, `HF_HOME`, `TMP` y `TEMP` en `D:`.
- **Tokenizador:** los checkpoints no lo traen; se usa el de `Qwen/Qwen3-0.6B-Base` (`--tokenizer`).
- **Revisión fija:** `trust_remote_code` ejecuta el código del repo de HF. Para congelar, pasa la ruta local del *snapshot*
  (`--ckpt-gdn`, `--ckpt-gdp-v2`) y anota su commit en `STATE.md`.
- **Checkpoints:** por defecto `gdn` en un commit fijo y `gdp_v1`/`gdp_v2` en los tags `v1`/`v2` del repo de v2 (formato
  `repo@revisión`; también vale una ruta local). `v1` es la versión que falla a 32K: es el control positivo.
- **Licencia de WikiText:** la ficha de `Salesforce/wikitext` declara `cc-by-sa-3.0` y `gfdl` en sus metadatos y enlaza
  CC BY-SA 4.0 en el texto; el origen es Wikipedia (Merity et al., 2016, arXiv:1609.07843). Aquí solo se lee en local: el
  repo no guarda el texto ni fragmentos (los artefactos son normas y márgenes) y se cita la fuente, así que no hay material
  adaptado que redistribuir. Si algún día se publican los prompts, irían con atribución y bajo CC BY-SA.
- **La GTX 1050 no se usa:** los pesos exactos en FP32 no caben en 2 GB y los INT4 de los benchmarks de 2 GB confundirían la
  medición.

## Estado

🟡 Preparado, sin datos. Las pruebas de `--smoke-test` usan datos sintéticos y no son resultados.

Prueba de ingeniería (2026-12-30, contenedor CPU de 4 núcleos, `torch 2.16.0+cpu`, `transformers 5.27.1`, relleno R,
1024 tokens; **no** es el `e0a_validity.json` oficial, que se genera en la máquina de la medición):

Relleno N (WikiText-103 `test`):

| Modelo | `beta_scale` | tramos de 64 vs una pasada | token a token vs una pasada | repetición FP32 vs estado | PPL 1K |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `gdp_v1` | `2,0` | `4,8e-5` | `2,9e-5` | `4,1e-7` | `28,78` |
| `gdp_v2` | `1,5` | `3,6e-5` | `3,1e-5` | `2,0e-7` | `26,05` |
| `gdn` | — | `3,3e-5` | `3,4e-5` | `2,6e-7` | `27,61` |

La PPL no se compara con las tandas (otro texto), pero sigue su orden: `27,84 / 26,36 / 27,05` en su eval a 1K.

La tubería completa (`--run` a 2K con `--margins-bf16`) escribió registros finitos con el esquema de la §8 y se borró sin
analizar.

## E0a-32K (siguiente paso, CPU, 0 €)

Pre-registro: [`PREREGISTRATION_E0a32.md`](PREREGISTRATION_E0a32.md). Contrasta con semillas nuevas (3–7) y a 32K la huella
descriptiva de E0a (en `gdp_v2` el máximo por capa de $\|S\|$ con relleno repetitivo supera al del natural) y comprueba si
el control positivo `gdp_v1` falla a 32K. El runner registra ahora la norma en cifras significativas y el margen en cada
longitud.

```bash
# congelar: commit + git tag e0a32-prereg; luego
./run.sh --validate32 --natural-text D:/e0a/wikitext103_test.txt
./run.sh --run32      --natural-text D:/e0a/wikitext103_test.txt     # ≈ 5–7 h
./run.sh --analyze32                                               # -> artifacts/e0a32/e0a32_verdict.json
```

