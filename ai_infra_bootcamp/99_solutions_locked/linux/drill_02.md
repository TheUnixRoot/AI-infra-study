# Drill 02 · La API que muere tras unos cientos de peticiones

## Hint 1
"Funciona tras reiniciar y falla tras N peticiones" huele a un recurso que se **acumula** por petición. ¿Qué recursos del sistema
operativo tiene un proceso y dónde puedes contar cuántos tiene abiertos ahora mismo y cuál es su límite?

## Hint 2
`ls /proc/<pid>/fd | wc -l` frente a `grep 'open files' /proc/<pid>/limits`. El cuerpo de los 500 dice
`[Errno 24] Too many open files` (`EMFILE`, límite **por proceso**; no confundir con `ENFILE`, errno 23, límite global `fs.file-max`).
`ls -l /proc/<pid>/fd` o `lsof -p <pid>` te dicen **qué** fichero se repite.

## Solución
**Diagnóstico:**
```bash
pid=$(cat /run/drill-app.pid)
grep 'open files' /proc/$pid/limits            # 128 128
ls /proc/$pid/fd | wc -l                       # crece con cada petición hasta 128
ls -l /proc/$pid/fd | awk '{print $NF}' | sort | uniq -c | sort -rn | head   # cientos de /var/log/drill/audit.log
curl -s localhost:8080/api/item/1              # {"error": "[Errno 24] Too many open files ..."}
```
Cuando se agotan los descriptores, también falla `accept()`: el bucle de `socketserver` registra el error y sigue, pero las conexiones
nuevas se quedan en la cola de `listen` → los clientes ven **timeouts**, no errores.

**Causa raíz:** `audit()` abre `audit.log` en cada petición y guarda el objeto en `_pending_audit` para cerrarlo en `flush_audit()`…
que **nadie llama**. Al mantener la referencia, ni el recolector de basura lo cierra.

**Mitigación vs arreglo:** subir `ulimit -n` (o `LimitNOFILE` en systemd) o añadir réplicas solo retrasa el fallo. Arreglo
(`fixes/drill_02/app/server.py`): `with open(...)` para cerrar siempre (o un único logger compartido con lock).

**Detección temprana:** métrica de descriptores por proceso (`process_open_fds` / `process_max_fds` del cliente de Prometheus) con
alerta al 80 %; en nodos, `node_filefd_allocated`. Una prueba de carga de unos minutos lo habría mostrado antes de producción.

**En la entrevista:** distingue EMFILE (por proceso) de ENFILE (sistema), soft vs hard limit, y por qué "reiniciar lo arregla"
es la pista de una fuga. Fuentes: [`getrlimit(2)`](https://man7.org/linux/man-pages/man2/getrlimit.2.html) (`RLIMIT_NOFILE`),
[`errno(3)`](https://man7.org/linux/man-pages/man3/errno.3.html), [`proc(5)`](https://man7.org/linux/man-pages/man5/proc.5.html).
