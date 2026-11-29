#!/bin/bash
# Arranque de un contenedor del lab: `controller` (slurmctld) o `node` (slurmd).
set -euo pipefail
role="${1:?uso: entrypoint.sh controller|node}"

# 1) Clave de munge compartida (la genera el controlador la primera vez, en el volumen /shared-munge).
if [[ "$role" == controller && ! -s /shared-munge/munge.key ]]; then
  dd if=/dev/urandom bs=1 count=1024 of=/shared-munge/munge.key 2>/dev/null
fi
for _ in $(seq 60); do [[ -s /shared-munge/munge.key ]] && break; sleep 1; done
install -o munge -g munge -m 0400 /shared-munge/munge.key /etc/munge/munge.key
mkdir -p /run/munge && chown munge:munge /run/munge
runuser -u munge -- munged

# 2) "GPUs" falsas: dispositivos de carácter con el mismo major/minor que /dev/null (c 1 3), permitidos por Docker.
#    Slurm las asigna como GPUs reales (gres.conf: File=/dev/fakegpu[0-3]) y exporta CUDA_VISIBLE_DEVICES al job.
for i in 0 1 2 3; do [[ -e /dev/fakegpu$i ]] || mknod /dev/fakegpu$i c 1 3; done

# 3) Directorios de estado y logs
mkdir -p /var/spool/slurmctld /var/spool/slurmd /var/log/slurm /shared/ckpt /shared/out
chown -R slurm:slurm /var/spool/slurmctld /var/log/slurm
chmod 1777 /shared/ckpt /shared/out

case "$role" in
  controller) exec slurmctld -D ;;
  node)       exec slurmd -D ;;
  *) echo "rol desconocido: $role" >&2; exit 1 ;;
esac
