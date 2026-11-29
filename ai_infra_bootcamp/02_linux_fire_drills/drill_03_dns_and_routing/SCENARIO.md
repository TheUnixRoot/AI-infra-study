# 03 · «El backend está sano, pero la app no llega»

**Ticket (on-call, P1):** «Tras el despliegue de esta mañana, `storefront` devuelve **502 `backend unreachable`** en `/health`. El equipo de `inventory` jura que su servicio está bien (su healthcheck interno da OK).
Alguien ya "lo arregló a mano" una vez y volvió a fallar al reiniciar.»

- `storefront`: `http://127.0.0.1:18103/health` · contenedor `drill03-app` (`./drill.sh shell 03`), código y configuración en `/opt/app`.
- `inventory` (backend): contenedor `drill03-backend` (`./drill.sh shell 03 backend`), conocido en la red como `inventory.internal`.
- Recarga de `storefront`: `./drill.sh reload 03` (relanza su script de arranque completo).
- Tiempo objetivo: **20 min**. Sin IA. Documentación permitida: `man` (resolv.conf, getent, dig, ss, curl) y docs de Docker.

## Qué se considera arreglado

1. `/health` de `storefront` responde **200 en menos de 1 s** con los datos del backend (10 de 10 veces).
2. El arreglo **sobrevive a un reinicio** del contenedor de `storefront`.
3. No se ha modificado el backend.

## Para el post-mortem

¿Qué orden de comprobaciones seguiste (resolución → conectividad → puerto → aplicación)? ¿Qué te hizo sospechar que había más de una causa?
