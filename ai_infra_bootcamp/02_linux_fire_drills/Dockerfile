# Imagen base COMÚN de los 8 fire drills (se construye una sola vez: ./drill.sh build).
# Un único Debian slim con Python y las herramientas de diagnóstico de una ronda de troubleshooting en vivo.
# ~250 MB. Docker Desktop guarda las imágenes en C:; comprueba antes el espacio libre (ver README).
FROM python:3.12-slim-trixie

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      procps psmisc iproute2 iputils-ping bind9-dnsutils curl netcat-openbsd \
      strace lsof sysstat tcpdump nginx less vim-tiny ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir py-spy==0.4.4

WORKDIR /opt/app
