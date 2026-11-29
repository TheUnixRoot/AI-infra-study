#!/usr/bin/env bash
# AUDITORÍA de los fire drills (mantenimiento, no para el alumno): para cada drill comprueba que
#   1) recién arrancado, ./drill.sh check FALLA (el escenario está realmente roto) y
#   2) tras copiar el arreglo de referencia (fixes/drill_NN/) y aplicar APPLY (reload | restart), check PASA.
# Uso: verify_all.sh [NN ...]   (DRILL_IMAGE=python:3.12 permite verificar sin construir la imagen base,
#       salvo los drills que necesitan herramientas de la imagen base, p. ej. nginx en el 07)
set -uo pipefail
export MSYS_NO_PATHCONV=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && { pwd -W 2>/dev/null || pwd; })"
DRILLS="$HERE/../../02_linux_fire_drills"
WARMUP="${WARMUP:-8}"
cd "$DRILLS" || exit 1
ids=("$@"); [[ ${#ids[@]} -gt 0 ]] || ids=($(ls -d drill_*/ | cut -d_ -f2))
fails=0
for nn in "${ids[@]}"; do
  name="$(basename "$(ls -d drill_"$nn"_*)")"
  echo "════════ drill $nn ($name)"
  ./drill.sh reset "$nn" >/dev/null
  ./drill.sh start "$nn" >/dev/null 2>&1 || { echo "  ✗ no arranca"; fails=$((fails+1)); continue; }
  sleep "$WARMUP"
  if ./drill.sh check "$nn" >/tmp/verify_broken_$nn.txt 2>&1; then
    echo "  ✗ el check PASA con el escenario roto"; fails=$((fails+1))
  else
    echo "  ✓ roto detectado: $(grep -c '^  ❌' /tmp/verify_broken_$nn.txt) síntoma(s)"
  fi
  cp -R "$HERE/fixes/drill_$nn/." ".work/$name/" && rm -f ".work/$name/APPLY"
  case "$(cat "$HERE/fixes/drill_$nn/APPLY")" in
    reload) ./drill.sh reload "$nn" >/dev/null ;;
    restart) ./drill.sh restart "$nn" >/dev/null 2>&1 ;;
    *) bash -c "$(cat "$HERE/fixes/drill_$nn/APPLY")" ;;
  esac
  sleep "$WARMUP"
  if ./drill.sh check "$nn" >/tmp/verify_fixed_$nn.txt 2>&1; then
    echo "  ✓ arreglo de referencia: check PASA"
  else
    echo "  ✗ con el arreglo de referencia el check FALLA:"; sed 's/^/      /' /tmp/verify_fixed_$nn.txt; fails=$((fails+1))
  fi
  ./drill.sh reset "$nn" >/dev/null
done
echo; [[ $fails -eq 0 ]] && echo "AUDITORÍA DRILLS OK" || echo "AUDITORÍA DRILLS: $fails fallo(s)"
exit $((fails > 0))
