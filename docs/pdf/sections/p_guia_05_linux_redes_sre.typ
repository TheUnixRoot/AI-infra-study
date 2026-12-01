#import "../theme.typ": *

= 05 · Linux y redes: chuleta SRE para consola en vivo

*Cómo usar esta guía.* 6 micro-lecturas de ≈15 min (≈90 min). Es una chuleta para la *ronda de troubleshooting en vivo*
("te doy una shell, el servicio va lento: adelante"). Está organizada por *síntoma → comandos → qué mirar*. Primero el
*método USE* y los *primeros 5 minutos*; luego CPU, memoria, disco/ficheros y red. Las flags y valores por defecto salen de
las _man pages_ y de la documentación del kernel enlazadas (consultadas el 2026-11-29); los umbrales son orientativos. Regla de
oro en la entrevista: *narra lo que buscas antes de teclear* y descarta recursos uno a uno.

== Micro-lectura 1 · Método USE y los primeros 5 minutos (≈15 min)

=== Método USE

Para *cada recurso* (CPU, memoria, disco, red, controladores…) mira #strong[U]tilización (tiempo ocupado), #strong[S]aturación (trabajo
encolado que no puede atender) y #strong[E]rrores (#link("https://www.brendangregg.com/usemethod.html")[Gregg, USE Method]). Errores y
saturación son los más fáciles de interpretar; descartar un recurso también es información.

#styled-table(
  columns: (0.6fr, 1.0fr, 1.5fr),
  headers: ([Recurso], [Utilización], [Saturación]),
  rows: (
    ([CPU], [`mpstat` us+sy], [`vmstat` r > nº CPUs]),
    ([Memoria], [`free -m`], [si/so, PSI, OOM]),
    ([Disco], [`iostat` %util], [aqu-sz, await]),
    ([Red], [`sar -n DEV`], [drops, retrans]),
  ),
)

Comandos por recurso para Linux: #link("https://www.brendangregg.com/USEmethod/use-linux.html")[USE Linux checklist]\.

=== Los 10 comandos del primer minuto (Netflix)

Lista literal de _Linux Performance Analysis in 60,000 Milliseconds_
(#link("https://www.brendangregg.com/Articles/Netflix_Linux_Perf_Analysis_60s.pdf")[PDF en brendangregg.com]):

```bash
uptime              # load 1/5/15 min: ¿sube o baja?
dmesg | tail        # OOM, errores de disco/red, XID
vmstat 1            # r, si/so, us/sy/id/wa/st
mpstat -P ALL 1     # ¿una CPU al 100 %?
pidstat 1           # qué procesos consumen CPU
iostat -xz 1        # await, aqu-sz, %util
free -m             # memoria disponible y caché
sar -n DEV 1        # throughput por interfaz
sar -n TCP,ETCP 1   # active/s, passive/s, retrans/s
top                 # visión general
```

Claves de lectura (mismo artículo): la _load average_ en Linux incluye procesos en *I/O ininterrumpible*, así que sola no
distingue CPU de disco; en `vmstat`, *`r` mayor que el nº de CPUs = saturación de CPU* y *`si`/`so` distintos de cero = te
has quedado sin memoria*; `st` es tiempo robado por el hipervisor.

=== Mis "primeros 5 minutos" (extensión práctica)

```text
 min 0-1  10 comandos de arriba
 min 1-2  dmesg -T | tail -50 ; journalctl -p err -b
          (OOM, I/O errors, NVRM Xid, conntrack)
 min 2-3  df -h ; df -i     (espacio e inodos)
          ss -s ; ss -tanp state close-wait
 min 3-4  servicio: logs, health endpoint, deploy
          reciente, límites del cgroup
 min 4-5  hipótesis + siguiente herramienta
          (perf / strace / tcpdump / iostat)
```

`dmesg -T` imprime marcas de tiempo legibles (pueden ser inexactas tras suspender) y `dmesg --level=err,warn` filtra por
severidad (#link("https://man7.org/linux/man-pages/man1/dmesg.1.html")[dmesg(1)]); `df -i` muestra inodos (#link("https://man7.org/linux/man-pages/man1/df.1.html")[df(1)]).

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b1-arquitectura-cuda/")[B1.3 · Profiling real con `nsys` y antipatrones]
(Curso 1) · #link("https://theunixroot.github.io/AI-infra-study/docs/temario/00-master-playbook/")[B1.3 del Playbook: `nsys` y Linux `perf`] (sección 2).

=== Autoevaluación

#pregunta([Explica el método USE con un ejemplo de disco.])[
  Para cada recurso: utilización, saturación y errores. Disco: utilización con `%util` de `iostat -x`, saturación con
  `aqu-sz` (cola) y `await` (tiempo que sufre la app), errores en `dmesg` (I/O error) o SMART. Si los tres están bien,
  descartas el disco y pasas al siguiente recurso.
]
#pregunta([La load average es 30 en una máquina de 16 CPUs. ¿Está saturada la CPU?])[
  No necesariamente: en Linux la load incluye procesos en I/O ininterrumpible (estado D). Miro `vmstat 1`: si `r` > 16 es
  CPU; si `r` es bajo y `b`/`wa` altos, es I/O. `mpstat -P ALL 1` dice si es una sola CPU caliente.
]
#pregunta([¿Qué 10 comandos lanzas en el primer minuto?])[
  `uptime`, `dmesg | tail`, `vmstat 1`, `mpstat -P ALL 1`, `pidstat 1`, `iostat -xz 1`, `free -m`, `sar -n DEV 1`,
  `sar -n TCP,ETCP 1` y `top`. Cubren carga, errores del kernel, CPU, memoria, disco y red, y orientan el siguiente paso.
]
#pregunta([`vmstat` muestra `si` y `so` distintos de cero. ¿Qué concluyes?])[
  Hay swapping activo: la máquina se ha quedado sin memoria y el rendimiento se desploma. Busco qué proceso crece
  (`pidstat -r`, `top` ordenado por memoria), límites de cgroup y presión de memoria (PSI).
]

== Micro-lectura 2 · Síntoma: CPU alta o proceso "colgado" (≈15 min)

=== CPU alta

```bash
mpstat -P ALL 1          # ¿todas o una CPU? usr vs sys
pidstat -u 1             # proceso culpable
pidstat -t -p PID 1      # hilo culpable
perf top -F 49           # funciones calientes en vivo
perf record -F 99 -p PID -g -- sleep 10
perf report --stdio      # informe de texto
```

One-liners de #link("https://www.brendangregg.com/perf.html")[perf (Gregg)]\. Flame graph:
`perf record -F 99 -a -g -- sleep 60`, luego `perf script | ./stackcollapse-perf.pl > out.perf-folded` y
`./flamegraph.pl out.perf-folded > perf.svg` (#link("https://www.brendangregg.com/FlameGraphs/cpuflamegraphs.html")[CPU Flame Graphs]).

Qué mirar: *`sy` alto* → muchas syscalls, _context switches_, _locks_ o red; *`us` alto* → código de usuario (flame graph);
*`st` alto* → vecino ruidoso en la VM; *una sola CPU al 100 %* → cuello de un hilo o IRQs mal repartidas.

=== Proceso que no responde

Estado en `ps`/`top` (#link("https://man7.org/linux/man-pages/man5/proc.5.html")[proc(5)]): *R* ejecutando, *S* durmiendo,
*D* espera ininterrumpible (casi siempre I/O o NFS/FS colgado), *Z* zombie, *T* parado/trazado.

```bash
strace -f -tt -T -p PID      # qué syscall bloquea
strace -c -f -p PID          # resumen llamadas/errores
strace -e trace=%network -p PID
cat /proc/PID/stack          # pila de kernel (root)
cat /proc/PID/wchan          # dónde duerme
```

Flags de #link("https://man7.org/linux/man-pages/man1/strace.1.html")[strace(1)]: `-f` sigue hijos/hilos, `-p` se adjunta a un PID,
`-tt` marca de tiempo, `-T` tiempo dentro de cada syscall, `-c` resumen de tiempos/llamadas/errores, `-e trace=%network` (o
`%file`, `%desc`) filtra por clase, `-y` traduce descriptores a rutas. Ojo: `strace` *ralentiza mucho* el proceso trazado;
en producción, sesiones cortas.

Patrones: `futex(...)` eterno → _lock_/deadlock; `read`/`recvfrom` bloqueado → espera a un peer (red o disco); `connect` que
tarda → DNS, ruta o SYN sin respuesta; avalancha de `EAGAIN` → _busy-polling_.

*Dónde se profundiza:* #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b1-arquitectura-cuda/")[B1.3 · `nsys`, NVTX y antipatrones CPU-GPU]\.

=== Autoevaluación

#pregunta([Un proceso consume 100 % de CPU. ¿Cómo encuentras la función culpable sin reiniciarlo?])[
  `pidstat -t -p PID 1` para el hilo, luego `perf record -F 99 -p PID -g -- sleep 10` y `perf report --stdio`, o un
  flame graph con `stackcollapse-perf.pl` y `flamegraph.pl`. Sin símbolos, ver al menos librerías y syscalls; si es `sy`,
  `strace -c` para ver qué syscalls dominan.
]
#pregunta([Un proceso está en estado D y no muere con `kill -9`. ¿Por qué?])[
  Está en espera ininterrumpible dentro del kernel (típicamente I/O a un disco o FS de red colgado); la señal se entrega
  al volver a modo usuario. Miro `/proc/PID/stack` y `wchan`, `dmesg` por errores de I/O o NFS y el dispositivo con
  `iostat`. La solución está en el recurso, no en el proceso.
]
#pregunta([¿Qué te dice `strace -c`? ¿Riesgos de usar strace en producción?])[
  Un resumen por syscall: número de llamadas, errores y tiempo. Útil para ver si el proceso está en `futex`, `epoll_wait`,
  `read`… El riesgo es el sobrecoste: ptrace detiene el proceso en cada syscall y puede multiplicar la latencia; usarlo
  poco tiempo o preferir `perf`/eBPF.
]
#pregunta([`mpstat` muestra `%sys` del 60 %. ¿Hipótesis?])[
  Mucho tiempo en kernel: tormenta de syscalls (logs síncronos, polling), contención de locks, manejo de red (softirq) o
  reclaim de memoria. `pidstat` para el proceso, `strace -c` para las syscalls, `perf top` para funciones del kernel.
]

== Micro-lectura 3 · Síntoma: memoria, OOM killer y cgroups v2 (≈15 min)

=== ¿Quién mató a mi proceso?

```bash
dmesg -T | grep -i -E "out of memory|oom"
journalctl -k | grep -i oom
cat /proc/PID/oom_score /proc/PID/oom_score_adj
cat /proc/pressure/memory     # PSI global
```

- *`oom_score_adj`* va de *-1000 a +1000* y se suma a la puntuación de "badness"; *-1000 desactiva* el OOM kill para ese
  proceso (#link("https://docs.kernel.org/filesystems/proc.html")[proc filesystem]).
- En contenedores, un proceso muerto por SIGKILL sale con *137 = 128 + 9* (Bash usa 128+N para señales fatales,
  #link("https://www.gnu.org/software/bash/manual/html_node/Exit-Status.html")[Bash Exit Status]); Kubernetes lo reporta como
  `OOMKilled` (#link("https://kubernetes.io/docs/tasks/configure-pod-container/assign-memory-resource/")[Assign Memory Resources]).

=== cgroups v2: los ficheros que importan

Fuente: #link("https://docs.kernel.org/admin-guide/cgroup-v2.html")[Control Group v2]\.

#styled-table(
  columns: (0.6fr, 1.4fr),
  headers: ([Fichero], [Para qué]),
  rows: (
    ([`memory.max`], [límite duro: OOM en el cgroup]),
    ([`memory.high`], [throttle + reclaim, sin OOM]),
    ([`memory.events`], [contadores `high`, `max`, `oom`, `oom_kill`]),
    ([`memory.pressure`], [PSI del cgroup]),
    ([`cpu.max`], [cuota "MAX PERIOD" (defecto `max 100000`)]),
    ([`cpu.stat`], [`nr_throttled`, `throttled_usec`]),
  ),
)

- Superar `memory.max` sin poder reclamar invoca el *OOM killer dentro del cgroup*; `memory.high` *nunca* invoca al OOM
  killer: estrangula y fuerza reclaim.
- *CPU throttling*: un contenedor con `cpu.max` bajo puede tener latencias altas con la máquina ociosa; `nr_throttled` y
  `throttled_usec` en `cpu.stat` lo delatan.

```bash
CG=/sys/fs/cgroup/<ruta-del-pod>
cat CG/memory.max CG/memory.events
cat CG/cpu.max CG/cpu.stat
# (sustituye CG por la ruta real; cat /proc/PID/cgroup)
```

=== PSI (Pressure Stall Information)

`/proc/pressure/{cpu,memory,io}`: línea *`some`* = % de tiempo en que _al menos una_ tarea está bloqueada por el recurso;
*`full`* = % en que _todas_ las tareas no ociosas lo están a la vez (thrashing), con medias de 10, 60 y 300 s
(#link("https://docs.kernel.org/accounting/psi.html")[PSI]). Es la señal de *saturación* de memoria e I/O del método USE.

*Dónde se profundiza:* el temario no tiene una unidad propia de cgroups/OOM (esta guía es la referencia); el riesgo de OOM entre cargas que comparten GPU aparece en #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b5-cluster-benchmarking/")[B5.4 · MIG vs time-slicing]\.

=== Autoevaluación

#pregunta([Un pod sale con código 137. ¿Qué ha pasado y cómo lo confirmas?])[
  137 = 128 + 9: lo mató un SIGKILL, típicamente el OOM killer al superar `memory.max` del cgroup (límite del contenedor).
  Confirmo con `kubectl describe pod` (`OOMKilled`), `memory.events` (`oom_kill`) y `dmesg` del nodo.
]
#pregunta([Diferencia entre `memory.high` y `memory.max`.])[
  `memory.high` es un umbral de estrangulamiento: el cgroup se ralentiza y se le fuerza a reclamar memoria, pero nunca
  invoca al OOM killer. `memory.max` es el límite duro: si no se puede reclamar, OOM killer dentro del cgroup.
]
#pregunta([La app va lenta, la CPU del nodo está al 30 % y el contenedor tiene `cpu.max` bajo. ¿Qué miras?])[
  Throttling de CFS: `cpu.stat` del cgroup (`nr_throttled`, `throttled_usec`). Si crecen, el contenedor agota su cuota en
  cada periodo y espera aunque el nodo esté ocioso. Subir el límite o ajustar hilos/paralelismo.
]
#pregunta([¿Cómo proteges un proceso crítico del OOM killer y qué riesgo tiene?])[
  `oom_score_adj` negativo (hasta -1000, que lo excluye). Riesgo: el kernel matará otros procesos, o si es el que crece, el
  sistema puede quedarse sin memoria sin válvula. Mejor límites correctos y `memory.high` como alerta temprana.
]
#pregunta([¿Qué aporta PSI frente a `free -m`?])[
  `free` da cantidades; PSI mide el *impacto*: qué porcentaje del tiempo hay tareas paradas por falta de memoria (o I/O,
  CPU). `some` alto indica contención; `full` alto, thrashing.
]

== Micro-lectura 4 · Síntoma: disco lleno, I/O lento o "Too many open files" (≈15 min)

=== I/O lento

`iostat -xz 1` (#link("https://man7.org/linux/man-pages/man1/iostat.1.html")[iostat(1)]):

- `r_await` / `w_await`: ms medios por petición *incluida la cola* (lo que sufre la app).
- `aqu-sz`: longitud media de la cola (antes `avgqu-sz`).
- `%util`: % de tiempo con I/O en curso. Cerca de 100 % indica saturación *solo en dispositivos serie*; en RAID y SSD modernos
  que atienden en paralelo *no refleja su límite*.

=== Disco "lleno"

```bash
df -h          # espacio
df -i          # inodos (millones de ficheros pequeños)
du -xh --max-depth=1 /var | sort -h | tail
lsof +L1       # ficheros borrados pero aún abiertos
```

Un fichero borrado con `unlink` *sigue existiendo mientras algún proceso lo tenga abierto*
(#link("https://man7.org/linux/man-pages/man2/unlink.2.html")[unlink(2)]): `df` dice lleno y `du` no lo encuentra. `lsof +L1` lista
ficheros abiertos con _link count_ \< 1 (#link("https://man7.org/linux/man-pages/man8/lsof.8.html")[lsof(8)]). Arreglo: reiniciar o
señalizar al proceso para que reabra el log (o truncar vía `/proc/PID/fd/N`).

=== "Too many open files"

```text
 límite        dónde                 error
 por proceso   ulimit -n             EMFILE
               (RLIMIT_NOFILE)
 techo por     fs.nr_open            no subir
 proceso       (defecto 1048576)     el hard limit
 sistema       fs.file-max           "VFS: file-max
               /proc/sys/fs/file-nr   limit reached"
```

- `RLIMIT_NOFILE` es uno más que el máximo descriptor; superarlo da *EMFILE*; el _hard limit_ no puede subir por encima de
  `/proc/sys/fs/nr_open` (#link("https://man7.org/linux/man-pages/man2/getrlimit.2.html")[getrlimit(2)]).
- `fs.file-max` es el máximo de _file handles_ del kernel; `file-nr` da asignados, libres (0 desde 2.6) y máximo; al superarlo
  el kernel imprime `VFS: file-max limit <n> reached`; `nr_open` por defecto 1.048.576 (#link("https://docs.kernel.org/admin-guide/sysctl/fs.html")[fs sysctl]).

```bash
ls /proc/PID/fd | wc -l          # fds abiertos
grep "open files" /proc/PID/limits
cat /proc/sys/fs/file-nr
```

Causa típica: *fuga de descriptores* (sockets sin cerrar, ver `CLOSE_WAIT` en la micro-lectura 6). Subir el límite compra
tiempo; arreglar la fuga es la solución.

*Dónde se profundiza:* el método por síntoma solo está en esta guía; para el lado GPU de un nodo lento, la
#web-link("ai_infra_bootcamp/00_study_guides_mobile/03_gpu_reliability_xid_dcgm.md")[guía 03]\.

=== Autoevaluación

#pregunta([`df -h` dice 100 % pero `du` solo suma la mitad. ¿Qué pasa?])[
  Ficheros borrados que siguen abiertos (típico: logs rotados sin reabrir). El espacio no se libera hasta que el último
  proceso cierre el fichero. `lsof +L1` los muestra; reinicio o señal al proceso para reabrir, o truncar vía
  `/proc/PID/fd/N`.
]
#pregunta([El disco tiene espacio libre pero no puedes crear ficheros. ¿Por qué?])[
  Inodos agotados: `df -i` al 100 %. Pasa con millones de ficheros pequeños (cachés, colas, sesiones). Localizar el
  directorio culpable y borrar o reorganizar.
]
#pregunta([`%util` del NVMe al 100 %. ¿Está saturado?])[
  No necesariamente: `%util` solo indica tiempo con alguna I/O en curso; en SSD/NVMe que atienden en paralelo no refleja el
  límite (lo dice la man page de iostat). Miro `r_await`/`w_await` y `aqu-sz`, y comparo IOPS/throughput con la capacidad
  del dispositivo.
]
#pregunta([Una app da `EMFILE`. ¿Qué compruebas y en qué orden?])[
  `/proc/PID/limits` (Max open files) y `ls /proc/PID/fd | wc -l`: si está en el límite, ¿es carga real o fuga? (`ss`
  por estados, `lsof -p PID` por tipo). Luego `file-nr` frente a `file-max` para descartar el límite global. Subir
  `ulimit -n`/`LimitNOFILE` es un parche si hay fuga.
]

== Micro-lectura 5 · Síntoma: no conecta, DNS o rutas (≈15 min)

=== Escalera de conectividad

```text
 1 ¿interfaz arriba y sin errores?  ip -s link
 2 ¿ruta correcta?                  ip route get IP
 3 ¿vecino L2 resuelto?             ip neigh
 4 ¿DNS?                            dig nombre
 5 ¿puerto alcanzable?              nc -vz host port
 6 ¿qué viaja por el cable?         tcpdump
```

- `ip route get ADDRESS` muestra la ruta que usaría el kernel para ese destino (interfaz, gateway, origen)
  (#link("https://man7.org/linux/man-pages/man8/ip-route.8.html")[ip-route(8)]); `ip -s link` añade contadores de errores y drops
  (#link("https://man7.org/linux/man-pages/man8/ip.8.html")[ip(8)]).
- `dig @servidor nombre tipo`, `+short` para respuesta mínima, `+trace` para seguir la delegación desde la raíz, `+tcp` para
  forzar TCP (#link("https://bind9.readthedocs.io/en/latest/manpages.html")[BIND 9 manpages]). Compara con `/etc/resolv.conf` y el
  resolver que usa la app.

=== tcpdump sin ahogarte

```bash
tcpdump -i any -nn port 53            # DNS
tcpdump -i eth0 -nn host 10.0.0.5 and port 443
tcpdump -i any -nn -c 200 -w cap.pcap # a fichero
tcpdump -nn 'tcp[tcpflags] & tcp-rst != 0'
```

`-i any` captura en todas las interfaces (pseudo-interfaz, no promiscua); `-n` no resuelve nombres (`-nn` tampoco puertos);
`-c` limita paquetes; `-w` escribe a fichero (#link("https://www.tcpdump.org/manpages/tcpdump.1.html")[tcpdump(1)]; sintaxis de
filtros en #link("https://www.tcpdump.org/manpages/pcap-filter.7.html")[pcap-filter(7)]). Usa siempre `-n`: resolver nombres genera
más DNS y confunde el diagnóstico.

Lectura rápida: *SYN sin SYN-ACK* → firewall, ruta o host caído; *SYN → RST* → puerto cerrado; *retransmisiones* → pérdida
o congestión (`sar -n ETCP 1`, `nstat`); *DNS lento* → timeouts y reintentos del resolver.

*Dónde se profundiza:* el temario no cubre DNS/rutas de host (esta guía es la referencia); la red del clúster GPU está en #link("https://theunixroot.github.io/AI-infra-study/docs/campus/curso1/b4-paralelismo-moe-nccl/")[B4.4 · NVLink / InfiniBand / RoCEv2]\.

=== Autoevaluación

#pregunta([Un pod no puede conectar con un servicio. ¿Cómo lo aíslas por capas?])[
  DNS (`dig` desde el pod y contra el resolver del clúster), ruta (`ip route get`), conectividad al puerto (`nc -vz`),
  y `tcpdump` en origen y destino para ver si el SYN sale, llega y si vuelve SYN-ACK o RST. Por último, políticas de
  red/firewall y el estado de los endpoints del servicio.
]
#pregunta([`dig` responde rápido pero la app tarda 5 s en conectar. ¿Hipótesis?])[
  La app usa otro resolver o búsqueda (`search`/`ndots` en `resolv.conf`) que prueba sufijos y espera timeouts, o
  intenta IPv6 (AAAA) primero sin conectividad. `strace -e trace=%network` y `tcpdump port 53` lo muestran.
]
#pregunta([¿Por qué `tcpdump -n`?])[
  Sin `-n`, tcpdump resuelve cada IP haciendo DNS: añade latencia, tráfico extra que contamina la captura y puede colgarse
  si el DNS es justo el problema.
]
#pregunta([¿Qué te dice `ip route get 10.1.2.3`?])[
  La ruta concreta que usará el kernel: interfaz de salida, gateway e IP de origen. Detecta rutas más específicas
  inesperadas, políticas de enrutado o la interfaz equivocada (p. ej. la de gestión en vez de la de datos).
]

== Micro-lectura 6 · Síntoma: sockets, TIME\_WAIT/CLOSE\_WAIT y conntrack (≈15 min)

=== `ss` en 6 líneas

```bash
ss -s                          # resumen por estados
ss -tanp                       # TCP, todos, proceso
ss -tlnp                       # quién escucha
ss -tan state time-wait | wc -l
ss -tanp state close-wait
ss -ti dst 10.0.0.5            # rtt, cwnd, retrans
```

Opciones y filtros de estado de #link("https://man7.org/linux/man-pages/man8/ss.8.html")[ss(8)] (`established`, `time-wait`,
`close-wait`…; `-i` información interna de TCP, `-p` proceso, `-K` mata sockets).

=== TIME\_WAIT vs CLOSE\_WAIT

```text
 cliente (cierra primero)       servidor
 FIN_WAIT_1 --FIN-->            CLOSE_WAIT  <- app
 FIN_WAIT_2 <--ACK--              debe close()
            <--FIN--            LAST_ACK
 TIME_WAIT  --ACK-->            CLOSED
 (2*MSL; Linux 60 s)
```

- *TIME\_WAIT* lo tiene quien *cierra primero*; dura 2·MSL (#link("https://www.rfc-editor.org/rfc/rfc9293")[RFC 9293]), en Linux
  `TCP_TIMEWAIT_LEN = 60*HZ` (60 s) (#link("https://github.com/torvalds/linux/blob/master/include/net/tcp.h")[include/net/tcp.h]).
  Muchos TIME\_WAIT en un cliente que abre conexiones cortas pueden *agotar puertos efímeros* (`connect` devuelve
  `EADDRNOTAVAIL`, #link("https://man7.org/linux/man-pages/man2/connect.2.html")[connect(2)]) (`ip_local_port_range`, por defecto
  32768–60999). Arreglo de verdad: *keep-alive / pooling*. `tcp_tw_reuse` (defecto 2 = solo loopback) "no debería cambiarse
  sin consejo de expertos"; y `tcp_max_tw_buckets` *no* se debe bajar artificialmente (#link("https://docs.kernel.org/networking/ip-sysctl.html")[ip-sysctl]).
- *Trampa clásica*: `tcp_fin_timeout` *no* acorta TIME\_WAIT; es el tiempo que un socket *huérfano* pasa en *FIN\_WAIT\_2*
  (defecto 60 s) (ip-sysctl).
- *CLOSE\_WAIT* acumulándose = el peer cerró y *tu aplicación no llama a `close()`*: es un bug de la app (fuga de sockets),
  que acaba en `EMFILE`. No se arregla con sysctl.

=== Cola de `listen()` y desbordes

El `backlog` de `listen()` se recorta en silencio a `net.core.somaxconn` (#link("https://man7.org/linux/man-pages/man2/listen.2.html")[listen(2)]),
que por defecto vale *4096* (128 antes de Linux 5.4) (ip-sysctl). Si la app no hace `accept()` a tiempo, la cola se llena: el
kernel descarta SYN y suma *`TcpExtListenOverflows`*; `TcpExtListenDrops` cuenta todos los descartes en LISTEN
(#link("https://docs.kernel.org/networking/snmp_counter.html")[SNMP counters]). Míralos con `nstat -az | grep -i listen`
(#link("https://man7.org/linux/man-pages/man8/nstat.8.html")[nstat(8)]).

=== conntrack lleno

En nodos con NAT/iptables (Kubernetes, gateways) cada flujo ocupa una entrada de conntrack. `nf_conntrack_count` (solo lectura)
frente a `nf_conntrack_max` (por defecto igual a `nf_conntrack_buckets`) (#link("https://docs.kernel.org/networking/nf_conntrack-sysctl.html")[nf\_conntrack sysctl]):

```bash
sysctl net.netfilter.nf_conntrack_count \
       net.netfilter.nf_conntrack_max
dmesg -T | grep -i conntrack
conntrack -L | head      # listar flujos
```

(`conntrack -L` lista flujos y `-E` muestra eventos, #link("https://conntrack-tools.netfilter.org/manual.html")[conntrack-tools]\.) Si
`count` toca `max`, se descartan paquetes de conexiones *nuevas* mientras las existentes funcionan: síntoma de "fallos
intermitentes al conectar" bajo carga.

*Dónde se profundiza:* esta chuleta es la referencia; para latencias de red en entrenamiento (RoCE/IB), la
#web-link("ai_infra_bootcamp/00_study_guides_mobile/02_distributed_and_nccl.md")[guía 02]\.

=== Autoevaluación

#pregunta([Tienes 30.000 sockets en TIME\_WAIT. ¿Es un problema? ¿Qué haces?])[
  Depende: TIME\_WAIT es normal en quien cierra primero (dura 60 s en Linux). Es problema si agota puertos efímeros hacia un
  mismo destino (`connect` falla con EADDRNOTAVAIL, según connect(2)). Solución: conexiones persistentes (keep-alive, pooling) y, si procede,
  ampliar `ip_local_port_range`. No tocar `tcp_fin_timeout` (afecta a FIN\_WAIT\_2) ni bajar `tcp_max_tw_buckets`.
]
#pregunta([Cientos de sockets en CLOSE\_WAIT en tu servicio. ¿Causa?])[
  El extremo remoto cerró y tu proceso no ha llamado a `close()`: fuga de sockets en la app (falta de cierre en rutas de
  error, pools mal gestionados). Acaba en EMFILE. Se diagnostica con `ss -tanp state close-wait` y se arregla en el código.
]
#pregunta([Clientes ven 'connection refused/timeouts' intermitentes en picos, pero el servicio está sano. ¿Qué miras?])[
  Cola de `listen()` desbordada (`nstat -az | grep -i listen`: `TcpExtListenOverflows`) y `somaxconn`/backlog de la app;
  conntrack lleno en el nodo o gateway (`nf_conntrack_count` vs `max`, `dmesg`); y agotamiento de puertos efímeros en
  el cliente.
]
#pregunta([¿Para qué sirve `tcp_fin_timeout`?])[
  Para el tiempo que un socket huérfano permanece en FIN\_WAIT\_2 antes de abortarse (60 s por defecto). Es un error común
  creer que acorta TIME\_WAIT, que en Linux es fijo (`TCP_TIMEWAIT_LEN`, 60 s).
]
#pregunta([¿Por qué conntrack afecta a Kubernetes en particular?])[
  kube-proxy con iptables y el NAT de Services/pods registran cada flujo en conntrack. Con muchas conexiones cortas (p. ej.
  DNS por UDP o microservicios sin keep-alive) la tabla se llena y se descartan conexiones nuevas. Vigilar
  `nf_conntrack_count/max` y reducir conexiones efímeras.
]

== Fuentes

- Brendan Gregg: #link("https://www.brendangregg.com/usemethod.html")[USE Method], #link("https://www.brendangregg.com/USEmethod/use-linux.html")[USE Linux checklist], #link("https://www.brendangregg.com/perf.html")[perf examples], #link("https://www.brendangregg.com/FlameGraphs/cpuflamegraphs.html")[CPU Flame Graphs], #link("https://www.brendangregg.com/Articles/Netflix_Linux_Perf_Analysis_60s.pdf")[Netflix, _Linux Performance Analysis in 60,000 Milliseconds_ (PDF)]
- man7.org: #link("https://man7.org/linux/man-pages/man1/strace.1.html")[strace(1)], #link("https://man7.org/linux/man-pages/man8/ss.8.html")[ss(8)], #link("https://man7.org/linux/man-pages/man8/ip.8.html")[ip(8)], #link("https://man7.org/linux/man-pages/man8/ip-route.8.html")[ip-route(8)], #link("https://man7.org/linux/man-pages/man1/iostat.1.html")[iostat(1)], #link("https://man7.org/linux/man-pages/man1/dmesg.1.html")[dmesg(1)], #link("https://man7.org/linux/man-pages/man1/df.1.html")[df(1)], #link("https://man7.org/linux/man-pages/man8/lsof.8.html")[lsof(8)], #link("https://man7.org/linux/man-pages/man8/nstat.8.html")[nstat(8)], #link("https://man7.org/linux/man-pages/man5/proc.5.html")[proc(5)], #link("https://man7.org/linux/man-pages/man2/getrlimit.2.html")[getrlimit(2)], #link("https://man7.org/linux/man-pages/man2/listen.2.html")[listen(2)], #link("https://man7.org/linux/man-pages/man2/connect.2.html")[connect(2)], #link("https://man7.org/linux/man-pages/man2/unlink.2.html")[unlink(2)]
- tcpdump: #link("https://www.tcpdump.org/manpages/tcpdump.1.html")[tcpdump(1)], #link("https://www.tcpdump.org/manpages/pcap-filter.7.html")[pcap-filter(7)] · BIND 9: #link("https://bind9.readthedocs.io/en/latest/manpages.html")[dig]
- Kernel docs: #link("https://docs.kernel.org/admin-guide/cgroup-v2.html")[cgroup v2], #link("https://docs.kernel.org/accounting/psi.html")[PSI], #link("https://docs.kernel.org/filesystems/proc.html")[proc filesystem], #link("https://docs.kernel.org/admin-guide/sysctl/fs.html")[fs sysctl], #link("https://docs.kernel.org/networking/ip-sysctl.html")[ip-sysctl], #link("https://docs.kernel.org/networking/nf_conntrack-sysctl.html")[nf\_conntrack sysctl], #link("https://docs.kernel.org/networking/snmp_counter.html")[SNMP counters], #link("https://github.com/torvalds/linux/blob/master/include/net/tcp.h")[include/net/tcp.h]
- #link("https://www.rfc-editor.org/rfc/rfc9293")[RFC 9293 (TCP)] · #link("https://conntrack-tools.netfilter.org/manual.html")[conntrack-tools manual] · #link("https://www.gnu.org/software/bash/manual/html_node/Exit-Status.html")[Bash Exit Status] · Kubernetes, #link("https://kubernetes.io/docs/tasks/configure-pod-container/assign-memory-resource/")[Assign Memory Resources]
