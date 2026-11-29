# 02 · La API que muere tras unos cientos de peticiones

**Ticket (on-call, P1):** «`catalog-api` arranca bien y responde rápido, pero **tras unos cientos de peticiones empieza a devolver 500
y después deja de responder** (los clientes se quedan colgados hasta el timeout). Reiniciar el contenedor lo arregla… durante un rato.
El equipo propone subir réplicas.»

- API: `http://127.0.0.1:18102/api/item/<id>` (ids 0–99) y `/health`.
- Contenedor: `drill02-app` (`./drill.sh shell 02`). Código editable en `/opt/app`. Recarga: `./drill.sh reload 02`.
- Tiempo objetivo: **20 min**. Sin IA. Documentación permitida: `man`, docs del kernel y de Python.

## Qué se considera arreglado

1. La API aguanta **1.500 peticiones** seguidas (8 clientes concurrentes) sin un solo error.
2. Tras la carga, el proceso del servicio **no acumula recursos** del sistema operativo.
3. Los límites del proceso **no se han tocado**: arregla la causa, no el síntoma.

## Para el post-mortem

¿Por qué "subir réplicas" o "subir el límite" no lo arregla? ¿Qué métrica de nodo/proceso lo habría detectado antes del incidente?
