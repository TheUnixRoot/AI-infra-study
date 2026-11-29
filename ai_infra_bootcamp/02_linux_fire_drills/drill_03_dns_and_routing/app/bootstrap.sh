#!/bin/sh
# Bootstrap de storefront (lo genera el sistema de gestión de configuración; se ejecuta en cada arranque del servicio).
set -e
cp /opt/app/resolv.conf.tmpl /etc/resolv.conf
echo "$(date -Is) bootstrap: configuración de red aplicada" >> /var/log/drill/bootstrap.log
