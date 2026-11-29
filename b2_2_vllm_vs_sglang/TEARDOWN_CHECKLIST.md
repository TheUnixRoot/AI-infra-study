# Checklist de cierre de la VM (kit cloud B2.2)

No cierres la sesión SSH hasta marcar todo. Una GPU olvidada encendida se come el presupuesto de varios kits.

## 1. Antes de apagar: llévate los datos

- [ ] La suite ha terminado: existe `artifacts/b2_2_suite/report.md` y `runs.json` con todos los puntos (sin `"error"`).
- [ ] Captura del dashboard de Grafana durante la carga más alta (por túnel: `ssh -L 3000:localhost:3000 <vm>`).
- [ ] Copia a tu PC (desde tu PC):

```bash
scp -r <vm>:AI-infra-study/artifacts/b2_2_suite    ./artifacts/
scp -r <vm>:AI-infra-study/artifacts/b2_2_logs     ./artifacts/      # logs del servidor (no se versionan)
```

- [ ] Anota en el informe: modelo, GPU, versión de vLLM (`artifacts/b2_2_suite/env.json`), coste real (horas × precio) y cualquier
      flag que hayas cambiado.
- [ ] Comprueba que **no** copias secretos: nada de `HF_TOKEN` en logs ni en `env.json` (`grep -ri hf_ artifacts/b2_2_*`).

## 2. Apaga y DESTRUYE

- [ ] `docker compose -f b2_2_vllm_vs_sglang/observability/docker-compose.observability.yml down`
- [ ] Para vLLM: `kill "$(cat artifacts/b2_2_logs/vllm_serve.pid)"`.
- [ ] En la consola del proveedor: **elimina la instancia** (no basta con pararla si el disco o la IP pública se facturan aparte).
- [ ] Elimina también discos/volúmenes y snapshots creados para la prueba, e IPs públicas reservadas.
- [ ] Si programaste `sudo shutdown -h +90`, no te fíes de él: el apagado del SO no siempre detiene la facturación.

## 3. Después

- [ ] Publica en el repo solo resultados reales (`artifacts/b2_2_suite/`), sin rutas absolutas de la VM.
- [ ] Añade la fila de resultados a [`INFORME_RESULTADOS.md`](../INFORME_RESULTADOS.md) y marca B2.2 `[CLD]` en el índice del README.
- [ ] Revisa la factura del proveedor a las 24 h: debe coincidir con lo que calculaste.
