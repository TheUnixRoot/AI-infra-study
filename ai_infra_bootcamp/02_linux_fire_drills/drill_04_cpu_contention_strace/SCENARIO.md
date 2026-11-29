# 04 · Colgado al 100 % de CPU

**Ticket (on-call, P2):** «Esta noche el nodo de `reports` se reinició de golpe (corte de energía en el rack). Desde que volvió,
**`/report` no responde nunca** (los clientes dan timeout) y el contenedor está **al 100 % de CPU** sin tráfico apreciable.
`/health` sí responde, aunque cada vez más lento. Los logs no dicen nada.»

- Servicio: `http://127.0.0.1:18104/report` y `/health` · contenedor `drill04-app` (`./drill.sh shell 04`), código en `/opt/app`.
- Recarga del servicio tras editarlo: `./drill.sh reload 04`.
- Tiempo objetivo: **25 min**. Sin IA. Herramientas: `top`, `ps`, `strace -f -p`, `/proc/<pid>/{status,stack,fd,task}`, `py-spy dump`.

## Qué se considera arreglado

1. `/report` responde **200 en menos de 3 s**.
2. Si el servicio vuelve a sufrir un **reinicio abrupto a mitad de un informe**, `/report` sigue funcionando sin intervención manual.
3. En reposo, el proceso del servicio **no consume CPU**.

## Para el post-mortem

¿Qué te dijo `strace` que no te decía `top`? ¿Qué primitiva del kernel evita este problema por diseño?
