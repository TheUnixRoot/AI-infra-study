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
| `e0a_tasks.py` | Prompts de passkey con relleno R (periódico) o N (texto natural), clave en `d = 0.0` |
| `e0a_run.py` | Carga los checkpoints de HF en CPU FP32, envuelve `gdp_forward`/`gdn_forward`, mide por tramos de 512 y escribe JSONL reanudable |
| `e0a_analyze.py` | Análisis congelado (M1–M5, S, brazos de E0b), solo `numpy` |
| `run.sh` | `--smoke-test` · `--validate` · `--run` · `--analyze` |

## Orden de trabajo

```bash
./run.sh --smoke-test                       # pruebas offline (sintéticas), < 30 s
./run.sh --validate --natural-text <txt>    # §4: paridad con los checkpoints reales -> artifacts/e0a_validity.json
# rellenar STATE.md (SHA-256, revisiones de HF, pip freeze), commit y: git tag e0a-prereg
./run.sh --run --natural-text <txt> --ckpt-gdp-v1 <ruta local de tanda3a> [--margins-bf16]
./run.sh --analyze                          # -> artifacts/e0a_verdict.json
```

- **Entorno:** Python 3.10+, `torch` (vale la versión CPU), `transformers` 5.x, `numpy`, `huggingface_hub`. No hace falta
  `fla` ni Triton: `run.sh` fija `RETENTION_GDP_BACKEND=pytorch` y `RETENTION_GDN_BACKEND=pytorch`, y `e0a_run.py` registra
  un módulo `fla` vacío solo para pasar la comprobación de imports de `transformers` (si algo lo usara, fallaría). En
  Windows, `HF_HOME`, `TMP` y `TEMP` en `D:`.
- **Tokenizador:** los checkpoints no lo traen; se usa el de `Qwen/Qwen3-0.6B-Base` (`--tokenizer`).
- **Revisión fija:** `trust_remote_code` ejecuta el código del repo de HF. Para congelar, pasa la ruta local del *snapshot*
  (`--ckpt-gdn`, `--ckpt-gdp-v2`) y anota su commit en `STATE.md`.
- **`gdp_v1` no está en Hugging Face:** sin `--ckpt-gdp-v1` E0a pierde su control positivo (ver §2 del pre-registro).
- **La GTX 1050 no se usa:** los pesos exactos en FP32 no caben en 2 GB y los INT4 de los benchmarks de 2 GB confundirían la
  medición.

## Estado

🟡 Preparado, sin datos. Las pruebas de `--smoke-test` usan datos sintéticos y no son resultados.

Prueba de ingeniería (2026-12-30, contenedor CPU de 4 núcleos, `torch 2.16.0+cpu`, `transformers 5.27.1`, relleno R,
1024 tokens; **no** es el `e0a_validity.json` oficial, que se genera en la máquina de la medición):

| Modelo | tramos de 64 vs una pasada | token a token vs una pasada | repetición FP32 vs estado del modelo |
| :-- | :-- | :-- | :-- |
| `gdp_v2` | `3,6e-5` | `3,8e-5` | `1,9e-7` |
| `gdn` | `6,0e-5` | `4,0e-5` | `2,1e-7` |

La tubería completa (`--run` a 2K con `--margins-bf16`) escribió registros finitos con el esquema de la §8 y se borró sin
analizar.
