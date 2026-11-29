#!/usr/bin/env bash
# Lab de Slurm (A5). ./run.sh --smoke-test (< 30 s, sin construir nada) · ./run.sh (levanta el clúster y lanza un job de prueba)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && { pwd -W 2>/dev/null || pwd; })"
export MSYS_NO_PATHCONV=1
py() { local p; for p in "${PYTHON:-}" python3 python; do [[ -n "$p" ]] && "$p" -c "import sys" >/dev/null 2>&1 && { "$p" "$@"; return; }; done; echo "❌ falta Python 3" >&2; exit 1; }

if [[ "${1:-}" == "--smoke-test" ]]; then
  mkdir -p "$HERE/artifacts"
  bash -n "$HERE/entrypoint.sh" "$HERE/run.sh" && for f in "$HERE"/jobs/*.sbatch; do bash -n "$f"; done && echo "✅ bash -n"
  py -m py_compile "$HERE"/jobs/*.py "$HERE"/tools/*.py && echo "✅ py_compile"
  if command -v docker >/dev/null; then (cd "$HERE" && docker compose config -q) && echo "✅ docker compose config"; fi
  py "$HERE/tools/check_conf.py"
  (cd "$HERE" && py -m unittest discover -s tests 2>&1 | tail -3)
  printf '{"lab": "b5_5_slurm_lab", "mode": "smoke-test (estático, sin Slurm)", "ok": true, "date": "%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$HERE/artifacts/b5_5_smoke.json"
  find "$HERE" -name __pycache__ -prune -exec rm -rf {} +
  echo "✅ smoke test OK → artifacts/b5_5_smoke.json"
  exit 0
fi

docker compose -f "$HERE/docker-compose.yml" up -d --build
echo "… esperando a que los nodos estén idle"
for _ in $(seq 60); do
  docker exec slurm-ctld sinfo -h -o '%T' 2>/dev/null | grep -q idle && break
  sleep 2
done
docker exec slurm-ctld sinfo
docker exec slurm-ctld sbatch /jobs/hello_gpu.sbatch
echo "➡️  Entra con: docker exec -it slurm-ctld bash   ·  ejercicios en LAB_SLURM.md"
