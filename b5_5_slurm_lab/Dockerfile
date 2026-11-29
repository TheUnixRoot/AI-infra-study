# Imagen única para el controlador y los nodos del lab de Slurm (Debian 13 "trixie" → Slurm 24.11 de los paquetes de Debian).
FROM debian:trixie-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends slurm-wlm munge python3 procps iproute2 less \
 && rm -rf /var/lib/apt/lists/*

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
