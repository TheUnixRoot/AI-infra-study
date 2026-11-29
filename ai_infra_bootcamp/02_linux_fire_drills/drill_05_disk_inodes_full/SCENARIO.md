# 05 · «No space left on device»… con el disco casi vacío

**Ticket (on-call, P1):** «`uploads` rechaza las subidas con **507 `No space left on device`**. Hemos mirado `df -h` y el volumen
`/var/spool/uploads` está **casi vacío**. Ampliar el volumen requiere una ventana de mantenimiento que no tenemos.»

- Servicio: `POST http://127.0.0.1:18105/upload` y `GET /session` (crea sesiones) · contenedor `drill05-app` (`./drill.sh shell 05`).
- Código y configuración en `/opt/app` (`app.env`). Recarga: `./drill.sh reload 05`.
- Tiempo objetivo: **20 min**. Sin IA. Herramientas: `df`, `du`, `find`, `ls`, `stat`, `lsof`, `/proc/mounts`.

## Qué se considera arreglado

1. Las subidas vuelven a funcionar (20 de 20).
2. **Con el tráfico normal en marcha**, siguen funcionando un rato después (no basta con limpiar una vez).
3. El volumen **no se ha ampliado** ni cambiado de configuración.

## Para el post-mortem

¿Por qué `df -h` no lo mostraba? ¿Qué otra causa clásica da "disco lleno" con `du` casi vacío, y cómo la distinguirías?
