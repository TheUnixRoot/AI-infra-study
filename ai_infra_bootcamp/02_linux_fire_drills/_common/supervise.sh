#!/bin/sh
# Supervisor mínimo (como systemd con Restart=always): relanza el servicio si termina.
# Uso: supervise.sh <comando...>. El PID del servicio queda en /run/drill-app.pid.
# Para recargar tu código tras editarlo:  kill "$(cat /run/drill-app.pid)"   (o desde el host: ./drill.sh reload NN)
mkdir -p /var/log/drill
while true; do
  echo "$(date -Is) supervisor: arrancando: $*" >> /var/log/drill/supervisor.log
  "$@" >> /var/log/drill/app.log 2>&1 &
  echo $! > /run/drill-app.pid
  wait $!
  rc=$?
  echo "$(date -Is) supervisor: el proceso terminó (exit=$rc); relanzo en 1 s" >> /var/log/drill/supervisor.log
  sleep 1
done
