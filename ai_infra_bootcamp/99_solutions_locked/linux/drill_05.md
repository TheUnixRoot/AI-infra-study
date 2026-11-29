# Drill 05 · «No space left on device»… con el disco casi vacío

## Hint 1
Un sistema de ficheros tiene **dos** recursos que se pueden agotar, y `df -h` solo te enseña uno. ¿Cuál es el otro y qué opción de
`df` lo muestra?

## Hint 2
`df -i /var/spool/uploads` → `IUse%` cerca del 100 %. Busca qué directorio tiene millones (aquí, miles) de ficheros pequeños
(`find /var/spool/uploads -xdev -type f | cut -d/ -f1-5 | sort | uniq -c`) y pregúntate por qué no se borran: hay una limpieza por TTL
en el código… ¿mira el directorio correcto?

## Solución
**Diagnóstico:**
```bash
df -h /var/spool/uploads        # 13 % usado
df -i /var/spool/uploads        # 97-100 % de inodos usados   <- ENOSPC por inodos
find /var/spool/uploads -xdev -type f | cut -d/ -f1-5 | sort | uniq -c   # casi todo en sessions/
grep mount /proc/mounts | grep uploads   # tmpfs ... nr_inodes=2048
grep CLEANUP /opt/app/app.env    # CLEANUP_DIR=/var/spool/upload/sessions   (falta la "s")
```
El limpiador hace `os.listdir(CLEANUP_DIR)`, recibe `FileNotFoundError` y lo **silencia** ("todavía no hay sesiones"): nunca borra nada.

**Causa raíz:** la ruta de limpieza tiene una errata; las sesiones (1 fichero de unos bytes cada una) se acumulan hasta agotar los
**inodos** del volumen aunque los bytes estén libres.

**Mitigación:** borrar sesiones caducadas (`find .../sessions -type f -mmin +1 -delete`). **Arreglo permanente**
(`fixes/drill_05/app/app.env`): corregir `CLEANUP_DIR`. Y además: **no tragarse errores** de configuración (fallar al arrancar si el
directorio no existe), y alertar por inodos (`node_filesystem_files_free` en node_exporter), no solo por bytes.

**La otra causa clásica** ("disco lleno" pero `du` no suma lo que dice `df`): un fichero **borrado pero aún abierto** por un proceso
(típico de logrotate sin `copytruncate` o sin señal al proceso). Se ve con `lsof +L1` o `ls -l /proc/*/fd | grep deleted`; se libera
reiniciando/señalizando al proceso o truncando vía `/proc/<pid>/fd/<n>`.

**En la entrevista:** bytes vs inodos, `df` vs `du`, y "un error silenciado convierte un fallo de configuración en un incidente".
Fuentes: [`df(1)`](https://man7.org/linux/man-pages/man1/df.1.html), [tmpfs (`nr_inodes`)](https://docs.kernel.org/filesystems/tmpfs.html),
[`lsof(8)`](https://man7.org/linux/man-pages/man8/lsof.8.html).
