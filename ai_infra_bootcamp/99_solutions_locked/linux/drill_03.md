# Drill 03 · «El backend está sano, pero la app no llega»

## Hint 1
Recorre la cadena por capas y no saltes ninguna: **resolución del nombre → conectividad IP → puerto → aplicación**. Haz cada prueba
desde el contenedor que falla, no desde el que funciona. Y fíjate en la pista del ticket: "lo arreglaron a mano y volvió".

## Hint 2
`getent hosts inventory.internal` usa el mismo camino que la aplicación (NSS + `/etc/resolv.conf`); `dig @127.0.0.11 inventory.internal`
pregunta directamente al DNS embebido de Docker. Si uno falla y el otro no, el problema es el *resolver* configurado. Después,
`curl -v http://inventory.internal:<puerto>/health` y `ss -ltn` **en el backend** para ver en qué puerto escucha de verdad.

## Solución
**Diagnóstico:**
```bash
cat /etc/resolv.conf                       # nameserver 10.255.255.1  (¡no es el DNS de Docker!)
getent hosts inventory.internal || echo FALLA
dig +short @127.0.0.11 inventory.internal  # 172.x.y.z  -> el nombre existe
cat /opt/app/bootstrap.sh                  # copia resolv.conf.tmpl en cada arranque
grep BACKEND /opt/app/app.env              # BACKEND_PORT=8081
# en el backend: ./drill.sh shell 03 backend ; ss -ltn  -> LISTEN 0.0.0.0:8080
curl -v http://inventory.internal:8081/health   # Connection refused
```
**Causas raíz (dos):**
1. La plantilla corporativa de `resolv.conf` apunta a un DNS inexistente; en una red de usuario de Docker, el resolver debe ser el DNS
   embebido `127.0.0.11`, que es el que conoce los alias de servicio. El script de bootstrap la reaplica **en cada arranque**: por eso el
   arreglo manual de `/etc/resolv.conf` "volvía a romperse".
2. `BACKEND_PORT=8081`, pero el backend escucha en `8080`.

**Arreglo permanente** (`fixes/drill_03/app/`): corregir la **fuente** (la plantilla y `app.env`), no el fichero generado. En la vida
real: PR al repo de configuración y revisar por qué el cambio llegó a producción sin un *smoke test* de resolución.

**En la entrevista:** el método por capas (DNS → IP/ruta → puerto → TLS → aplicación), "arreglar la fuente de verdad, no el artefacto
generado", y qué herramientas usarías en cada capa (`getent`, `dig`, `ip route get`, `nc -vz`, `ss`, `curl -v`).
Fuentes: [`resolv.conf(5)`](https://man7.org/linux/man-pages/man5/resolv.conf.5.html),
[Docker · DNS en redes definidas por el usuario](https://docs.docker.com/engine/network/#dns-services),
[`ss(8)`](https://man7.org/linux/man-pages/man8/ss.8.html).
