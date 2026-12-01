# B4.4 · `nccl-tests`: algbw, busbw y P2P en una VM multi-GPU

Kit de **1 comando** para la unidad **B4.4** del Curso 1 (asignatura **A4 · Inferencia y entrenamiento distribuidos** del
[Plan de Estudios](https://theunixroot.github.io/AI-infra-study/docs/temario/04-plan-de-estudios-master/)). Teoría: [Bloque 4](https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/) y la
ficha de repaso [02 · Paralelismo distribuido y NCCL](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl/).

Mide con [`NVIDIA/nccl-tests`](https://github.com/NVIDIA/nccl-tests) (tag fijado `v2.22.0`) las colectivas `AllReduce`, `AllGather` y
`AllToAll` en todas las GPUs de **un nodo**, con el transporte **P2P activado y desactivado** (`NCCL_P2P_DISABLE`), y genera tablas,
un informe y una gráfica de `busbw` frente a tamaño de mensaje para tu portfolio.

| Modo | Dónde | Coste | Qué hace |
| :--- | :--- | :---: | :--- |
| `[PREP]` `./run.sh --smoke-test` | portátil, sin GPU | 0 € | plan de ejecución + tests del parser (< 1 s) |
| `[CLD]` `./run.sh` | VM con ≥ 2 GPUs | ver abajo | topología, build, matriz P2P on/off, parseo e informe |

## Antes de alquilar

1. `./run.sh --smoke-test` en verde y este README leído (hipótesis escritas: ¿cuánto esperas de `busbw` con NVLink y sin P2P?).
2. Elige la máquina según lo que quieras ver:
   - **2–8× H100/H200 SXM (HGX)**: GPUs unidas por NVLink/NVSwitch. Verás la diferencia enorme entre P2P por NVLink y P2P desactivado.
   - **2× GPU PCIe** (p. ej. L40S): P2P por PCIe (si la plataforma lo permite) frente a memoria compartida del host.
3. Coste = nº de GPUs × precio por GPU-hora × horas. *Ilustrativo* con el precio de lista que recoge la
   [guía 06](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers/) (H100 on-demand 4,50 USD/GPU-h, consultado el 29-nov-2026):
   2 GPUs × 1 h ≈ 9 USD; en *preemptible* bastante menos. Consulta la [página de precios](https://nebius.com/prices) el día que alquiles.

## En la VM (≈ 1 h)

```bash
sudo shutdown -h +90                       # SIEMPRE lo primero (AGENTS.md): auto-apagado de seguridad
git clone https://github.com/TheUnixRoot/AI-infra-study && cd AI-infra-study/b4_4_nccl_tests
./run.sh                                   # o: MAXB=4G NGPU=8 ./run.sh
scp -r <vm>:AI-infra-study/b4_4_nccl_tests/artifacts ./    # desde tu PC; después DESTRUYE la instancia
```

Requisitos en la imagen: driver NVIDIA, CUDA Toolkit (`nvcc`, `CUDA_HOME`), NCCL con cabeceras (`libnccl2` + `libnccl-dev`,
[guía de instalación de NCCL](https://docs.nvidia.com/deeplearning/nccl/install-guide/index.html)), `git`, `make` y Python 3
(`matplotlib` opcional para la gráfica). Las imágenes de ML de los proveedores suelen traerlo todo.

## Qué genera (`artifacts/`)

| Fichero | Contenido |
| :--- | :--- |
| `topo.txt`, `gpus.csv`, `nvlink.txt` | `nvidia-smi topo -m`, inventario de GPUs y estado de NVLink |
| `raw/<test>_p2p<1\|0>.log` | salida completa de cada ejecución con `NCCL_DEBUG=INFO` |
| `transports.txt` | resumen de las líneas `... via ...` del log (qué transporte eligió NCCL en cada canal) |
| `nccl_results.csv` / `.json` | una fila por tamaño y modo (*out-of-place* / *in-place*) |
| `nccl_report.md`, `nccl_busbw.png` | busbw máximo por test y P2P on/off, ratio y comprobaciones |

## Cómo leerlo (lo que te preguntarán)

- **`algbw = S / t`** (tamaño / tiempo) y **`busbw = algbw × factor`**, con el factor de cada colectiva según
  [`doc/PERFORMANCE.md`](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md): AllReduce $2(n-1)/n$; ReduceScatter,
  AllGather y AllToAll $(n-1)/n$; Broadcast y Reduce 1. `busbw` es comparable con el ancho de banda del enlace y no depende de $n$:
  por eso es la métrica para comparar topologías. El parser comprueba que tus datos cumplen esa relación.
- **Curva frente a tamaño**: con mensajes pequeños manda la **latencia** (busbw bajo); a partir de unos MB se llega a la meseta, limitada
  por el **ancho de banda** del enlace. En entrenamiento real importan los tamaños de los *buckets* de gradientes.
- **`NCCL_P2P_DISABLE=1`** desactiva el transporte P2P (acceso directo entre GPUs por NVLink o PCIe) y NCCL pasa por memoria
  compartida del host ([variables de entorno de NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)). Con NVLink la caída
  es de un orden de magnitud; en PCIe depende de la topología (`topo.txt`: `NV#`, `PIX`, `PXB`, `PHB`, `SYS`).
- **`NCCL_DEBUG=INFO`**: comprueba en `transports.txt` qué transporte eligió NCCL (P2P, SHM, NET…) y cuántos canales.
- **`#wrong` ≠ 0** en cualquier fila invalida la ejecución (error de datos: hardware o driver). Es parte de un *acceptance test* (B5.2).

## Resultados

Esta carpeta solo contiene el kit y el `artifacts/b4_4_smoke.json` del *smoke test* local. Los resultados de una ejecución real
se añadirán aquí y a [`INFORME_RESULTADOS.md`](../INFORME_RESULTADOS.md) cuando se ejecute en cloud. **No hay cifras simuladas.**
