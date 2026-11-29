#!/usr/bin/env bash
# Fire drills de Linux/redes: levanta un escenario roto, te deja depurarlo y comprueba si lo has arreglado.
#
#   ./drill.sh build                 construye la imagen base común (una vez, ~250 MB)
#   ./drill.sh list                  lista los escenarios
#   ./drill.sh start 01              levanta el escenario 01 (copia de trabajo en .work/drill_01)
#   ./drill.sh shell 01 [servicio]   abre una shell en el contenedor (por defecto: app)
#   ./drill.sh logs 01               logs de los contenedores del escenario
#   ./drill.sh reload 01             reinicia solo el proceso del servicio (tras editar /opt/app)
#   ./drill.sh restart 01            recrea los contenedores CONSERVANDO tus cambios en .work/
#   ./drill.sh check 01              ¿está arreglado? (solo describe síntomas, nunca la causa)
#   ./drill.sh reset 01              para, borra tus cambios y deja el escenario como nuevo
#
# Variables: DRILL_IMAGE (imagen a usar; por defecto ai-bootcamp/drill-base:1), PYTHON (intérprete para check.py).
set -euo pipefail
export MSYS_NO_PATHCONV=1   # Git Bash (Windows): no traducir rutas /proc, /sys, /opt...

# Ruta nativa (D:/... en Git Bash) para que docker.exe y python.exe la entiendan sin conversión MSYS.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && { pwd -W 2>/dev/null || pwd; })"
WORK="$ROOT/.work"
BASE_IMAGE="ai-bootcamp/drill-base:1"
export DRILL_IMAGE="${DRILL_IMAGE:-$BASE_IMAGE}"

die() { echo "❌ $*" >&2; exit 1; }

python_bin() {
  local p
  for p in "${PYTHON:-}" python3 python; do
    [[ -n "$p" ]] && "$p" -c "import sys; sys.exit(sys.version_info < (3, 8))" >/dev/null 2>&1 && { echo "$p"; return; }
  done
  die "necesito Python 3.8+ en el host para ejecutar check.py (o exporta PYTHON=...)"
}

drill_dir() {
  local nn; nn="$(printf '%02d' "$((10#${1:?falta el número de drill, p. ej. 01}))")"
  local d; d="$(ls -d "$ROOT"/drill_"$nn"_* 2>/dev/null | head -1 || true)"
  [[ -n "$d" ]] || die "no existe el drill $nn (./drill.sh list)"
  echo "$d"
}

need_docker() {
  command -v docker >/dev/null || die "Docker no está instalado"
  docker info >/dev/null 2>&1 || die "el daemon de Docker no responde (¿Docker Desktop arrancado?)"
  if [[ "$DRILL_IMAGE" == "$BASE_IMAGE" ]] && ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
    die "falta la imagen base: ejecuta primero ./drill.sh build"
  fi
}

compose() {  # compose <dir_trabajo> <args...>
  local w="$1"; shift
  docker compose -p "$(basename "$w" | cut -d_ -f1-2 | tr -d _)" -f "$w/compose.yml" "$@"
}

cmd_build() {
  command -v docker >/dev/null || die "Docker no está instalado"
  echo "ℹ️  La imagen ocupa ~250 MB en el disco de datos de Docker (en Windows suele estar en C:)."
  docker build -t "$BASE_IMAGE" "$ROOT"
}

cmd_list() {
  local d
  for d in "$ROOT"/drill_*/; do
    printf '  %s  %s\n' "$(basename "$d" | cut -d_ -f2)" "$(head -1 "$d/SCENARIO.md" | sed 's/^# *//')"
  done
}

cmd_start() {
  local src w name; src="$(drill_dir "$1")"; name="$(basename "$src")"; w="$WORK/$name"
  need_docker
  if [[ ! -d "$w" ]]; then
    mkdir -p "$WORK"
    cp -R "$src" "$w"
    cp -R "$ROOT/_common" "$w/_common"
  fi
  compose "$w" up -d --force-recreate
  echo
  sed -n '1,/^## Qué se considera arreglado/p' "$src/SCENARIO.md" | sed '$d'
  echo "➡️  Entra con: ./drill.sh shell $1     ·  comprueba con: ./drill.sh check $1"
  echo "   Tu copia editable: .work/$name/ (también montada en el contenedor en /opt/app)"
}

cmd_shell() {
  local w; w="$WORK/$(basename "$(drill_dir "$1")")"
  [[ -d "$w" ]] || die "el drill no está en marcha: ./drill.sh start $1"
  local c; c="$(basename "$w" | cut -d_ -f1-2 | tr -d _)-${2:-app}"
  local tty=(-it); [[ -t 0 ]] || tty=(-i)
  if [[ -n "${MSYSTEM:-}" ]] && command -v winpty >/dev/null; then
    winpty docker exec "${tty[@]}" "$c" bash
  else
    docker exec "${tty[@]}" "$c" bash
  fi
}

cmd_logs()    { local w; w="$WORK/$(basename "$(drill_dir "$1")")"; compose "$w" logs --tail 100; }
cmd_reload() {
  local w; w="$WORK/$(basename "$(drill_dir "$1")")"
  local c; c="$(basename "$w" | cut -d_ -f1-2 | tr -d _)-${2:-app}"
  docker exec "$c" sh -c 'kill "$(cat /run/drill-app.pid)" 2>/dev/null || true' && echo "🔁 servicio de $c recargado (el supervisor lo relanza en ~1 s)"
}

cmd_restart() { local w; w="$WORK/$(basename "$(drill_dir "$1")")"; [[ -d "$w" ]] || die "no hay copia de trabajo: ./drill.sh start $1"; compose "$w" up -d --force-recreate; }

cmd_check() {
  local src; src="$(drill_dir "$1")"
  [[ -d "$WORK/$(basename "$src")" ]] || die "el drill no está en marcha: ./drill.sh start $1"
  PYTHONPATH="$ROOT/_lib" PYTHONIOENCODING=utf-8 "$(python_bin)" "$src/check.py"
}

cmd_reset() {
  local w; w="$WORK/$(basename "$(drill_dir "$1")")"
  if [[ -d "$w" ]]; then
    compose "$w" down -v -t 1 --remove-orphans || true
    rm -rf "$w"
  fi
  echo "🧹 Drill $1 reseteado (contenedores y cambios borrados)."
}

case "${1:-}" in
  build) cmd_build ;;
  list) cmd_list ;;
  start|shell|logs|reload|restart|check|reset) c="$1"; shift; "cmd_$c" "$@" ;;
  *) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
