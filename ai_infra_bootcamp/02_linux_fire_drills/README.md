# Fire drills de Linux y redes (troubleshooting en vivo)

Ocho averías **reales** en contenedores Docker para practicar la ronda de consola de una entrevista de SRE / AI Infra:
te dan un síntoma, entras en la máquina, diagnosticas con las herramientas del sistema y lo arreglas **de raíz**.
Forma parte del **Módulo 0 · Nivelación (M0.1)** y del **Practicum (P2)** del [Plan de Estudios](https://theunixroot.github.io/AI-infra-study/docs/temario/04-plan-de-estudios-master/);
la chuleta de comandos por síntoma está en la [guía 05](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/05_linux_networking_sre_cheatsheet/).

!!! warning "Reglas"
    - **Sin IA.** Solo `man`, la documentación oficial y tu cabeza. Cronometra 20–30 min por escenario.
    - **Habla en voz alta** mientras depuras (como en la entrevista): hipótesis → comando → qué esperas ver → qué ves.
    - El `check` solo te dice qué **síntoma** sigue presente, nunca la causa. Las pistas y soluciones están en
      `99_solutions_locked/linux/` (no abrir antes de intentarlo).
    - "Arreglado" significa **causa raíz**: subir límites de memoria, de ficheros o de hilos no cuenta.

## Escenarios

| # | Escenario | Síntoma del ticket | Herramientas clave |
| :-: | :--- | :--- | :--- |
| 01 | [El worker que se reinicia sin decir nada](drill_01_oom_cgroup/SCENARIO.md) | contador que vuelve a 0, jobs perdidos | cgroups v2, códigos de salida |
| 02 | [La API que muere tras unos cientos de peticiones](drill_02_fd_exhaustion/SCENARIO.md) | 500 y después timeouts | `/proc/<pid>`, `lsof`, límites |
| 03 | [El backend está sano, pero la app no llega](drill_03_dns_and_routing/SCENARIO.md) | 502 `backend unreachable` | `getent`, `dig`, `ss`, `curl -v` |
| 04 | [Colgado al 100 % de CPU](drill_04_cpu_contention_strace/SCENARIO.md) | `/report` nunca responde | `top -H`, `strace`, `py-spy` |
| 05 | [No space left on device… con el disco vacío](drill_05_disk_inodes_full/SCENARIO.md) | 507 en las subidas | `df`, `find`, `/proc/mounts` |
| 06 | [Zombis y paradas de 10 s](drill_06_zombie_and_signals/SCENARIO.md) | `<defunct>` y `docker stop` lento | `ps`, `/proc/1/status`, señales |
| 07 | [502/504 intermitentes detrás de nginx](drill_07_nginx_502_504/SCENARIO.md) | errores solo bajo carga | logs de nginx, `ss -ltn`, `nstat` |
| 08 | [Se cuelga bajo carga al 0 % de CPU](drill_08_python_gil_deadlock/SCENARIO.md) | `/api/*` colgada, `/health` OK | `py-spy dump`, `faulthandler` |

## Cómo se usa

Requisitos: Docker con `docker compose` v2, `bash` (Linux, macOS, WSL2 o Git Bash) y Python 3.8+ en el host (para los `check`).

```bash
cd ai_infra_bootcamp/02_linux_fire_drills
./drill.sh build          # una vez: imagen base común (~250 MB) con strace, ss, lsof, dig, tcpdump, nginx, py-spy…
./drill.sh list
./drill.sh start 01       # levanta el escenario y muestra el ticket
./drill.sh shell 01       # entra en el contenedor (en el 03 y el 07: ./drill.sh shell 07 proxy | backend)
./drill.sh reload 01      # tras editar el código en /opt/app: reinicia solo el proceso del servicio
./drill.sh restart 01     # recrea el contenedor conservando tus cambios (necesario en el 06)
./drill.sh check 01       # ¿arreglado?
./drill.sh reset 01       # vuelve a empezar (borra tus cambios)
```

Cada escenario se copia a `.work/drill_NN_*/` (fuera de Git): ahí y en `/opt/app` dentro del contenedor puedes editar lo que
quieras. `reset` lo deja como nuevo para repetirlo días después (repetición espaciada).

!!! note "Disco"
    Docker Desktop guarda imágenes y contenedores en el disco de sistema (en Windows, `C:`). La imagen base ocupa ~250 MB y los
    contenedores apenas escriben. Si vas justo de espacio, mueve el disco de Docker a otra unidad (*Settings → Resources → Advanced →
    Disk image location*) antes de `./drill.sh build`.

## Estado de verificación

Auditados con `99_solutions_locked/linux/verify_all.sh` (para cada drill: el estado roto **falla** el `check` y el arreglo de
referencia lo **pasa**) en Docker Desktop (Windows, backend WSL2): drills 01–06 y 08 ✅. El **07** (nginx) está **pendiente de
verificar en ejecución** porque necesita la imagen base, que no se pudo construir por falta de espacio en el disco de Docker.
