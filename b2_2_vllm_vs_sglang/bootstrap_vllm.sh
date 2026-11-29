#!/usr/bin/env bash
# ==============================================================================
# bootstrap_vllm.sh · Kit cloud de B2.2 (Practicum): arranca vLLM con prefix caching y métricas Prometheus.
# Ejecutar EN LA VM (1× L40S 48 GB, A100/H100 80 GB), tras clonar el repo:
#   PROFILE=7b  bash b2_2_vllm_vs_sglang/bootstrap_vllm.sh      # Qwen2.5-7B-Instruct  (>= 24 GB)
#   PROFILE=14b bash b2_2_vllm_vs_sglang/bootstrap_vllm.sh      # Qwen2.5-14B-Instruct (>= 40 GB)
#   PROFILE=32b bash b2_2_vllm_vs_sglang/bootstrap_vllm.sh      # Qwen2.5-32B-Instruct (>= 80 GB)
#   MODEL=<repo HF> MIN_VRAM_GB=<n> bash ...                     # cualquier otro modelo
#   bash b2_2_vllm_vs_sglang/bootstrap_vllm.sh --dry-run          # local, sin GPU: muestra el plan
# Variables: PORT (8000) · MAX_MODEL_LEN (8192) · GPU_MEM_UTIL (0.90) · HF_TOKEN (solo por entorno, nunca al repo)
# ==============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
PROFILE="${PROFILE:-7b}"
case "$PROFILE" in
  7b)  DEF_MODEL="Qwen/Qwen2.5-7B-Instruct";  DEF_VRAM=24 ;;
  14b) DEF_MODEL="Qwen/Qwen2.5-14B-Instruct"; DEF_VRAM=40 ;;
  32b) DEF_MODEL="Qwen/Qwen2.5-32B-Instruct"; DEF_VRAM=80 ;;
  *) echo "❌ PROFILE debe ser 7b, 14b o 32b (o define MODEL y MIN_VRAM_GB)" >&2; exit 1 ;;
esac
MODEL="${MODEL:-$DEF_MODEL}"
MIN_VRAM_GB="${MIN_VRAM_GB:-$DEF_VRAM}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
LOGS="$REPO/artifacts/b2_2_logs"; SUITE="$REPO/artifacts/b2_2_suite"   # artifacts/ raíz del repo, como run_compare.sh
SERVE=(vllm serve "$MODEL" --port "$PORT" --enable-prefix-caching --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len "$MAX_MODEL_LEN")

if [[ "${1:-}" == "--dry-run" ]]; then
  echo "== [PREP] plan de bootstrap_vllm.sh (no se ejecuta nada) =="
  echo "1. sudo shutdown -h +90                  # auto-apagado (AGENTS.md §2)"
  echo "2. nvidia-smi: VRAM >= ${MIN_VRAM_GB} GB para $MODEL"
  echo "3. venv $REPO/.venv-vllm con vllm (pip --no-cache-dir), versiones a $SUITE/env.json"
  echo "4. nohup ${SERVE[*]}  > $LOGS/vllm_serve.log"
  echo "5. esperar http://localhost:$PORT/health y comprobar métricas vllm:* en /metrics"
  echo "6. siguiente: docker compose -f $HERE/observability/docker-compose.observability.yml up -d"
  echo "            python3 $HERE/run_load_suite.py --model $MODEL"
  exit 0
fi

echo "[1/6] Auto-apagado en 90 min (cancelar: sudo shutdown -c)"
sudo shutdown -h +90 || echo "⚠️  No se pudo programar el apagado: apaga la VM a mano al terminar."

echo "[2/6] GPU y VRAM"
command -v nvidia-smi >/dev/null || { echo "❌ sin nvidia-smi: imagen sin driver NVIDIA" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')"
if (( VRAM_MIB < MIN_VRAM_GB * 1000 )); then
  echo "❌ $MODEL necesita >= ${MIN_VRAM_GB} GB y la GPU tiene ${VRAM_MIB} MiB. Usa un PROFILE menor o una GPU mayor." >&2; exit 1
fi

echo "[3/6] Entorno vLLM"
mkdir -p "$LOGS" "$SUITE"
if [[ ! -x "$REPO/.venv-vllm/bin/vllm" ]]; then
  python3 -m venv "$REPO/.venv-vllm"
  "$REPO/.venv-vllm/bin/pip" install --no-cache-dir -U pip vllm aiohttp
fi
export PATH="$REPO/.venv-vllm/bin:$PATH"
python3 - "$SUITE/env.json" "$MODEL" <<'PY'
import importlib.metadata as md, json, subprocess, sys
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
ver = lambda p: md.version(p) if p in {d.metadata["Name"].lower() for d in md.distributions()} else None
json.dump({"model": sys.argv[2], "gpu": gpu, "vllm": ver("vllm"), "torch": ver("torch")}, open(sys.argv[1], "w"), indent=1)
PY
cat "$SUITE/env.json"

echo "[4/6] Arrancando: ${SERVE[*]}"
if curl -fsS "http://localhost:$PORT/health" >/dev/null 2>&1; then
  echo "      ya hay un servidor en :$PORT (no arranco otro)"
else
  nohup "${SERVE[@]}" > "$LOGS/vllm_serve.log" 2>&1 &
  echo $! > "$LOGS/vllm_serve.pid"
fi

echo "[5/6] Esperando /health (descarga y carga del modelo: varios minutos)"
for _ in $(seq 1 180); do
  curl -fsS "http://localhost:$PORT/health" >/dev/null 2>&1 && break
  if [[ -f "$LOGS/vllm_serve.pid" ]] && ! kill -0 "$(cat "$LOGS/vllm_serve.pid")" 2>/dev/null; then
    echo "❌ vLLM ha terminado; últimas líneas del log:" >&2; tail -n 40 "$LOGS/vllm_serve.log" >&2; exit 1
  fi
  sleep 5
done
curl -fsS "http://localhost:$PORT/health" >/dev/null || { echo "❌ /health no responde tras 15 min (ver $LOGS/vllm_serve.log)" >&2; exit 1; }
n="$(curl -fsS "http://localhost:$PORT/metrics" | grep -c '^vllm:' || true)"
echo "      ✅ vLLM listo en :$PORT · $n series vllm:* en /metrics"
curl -fsS "http://localhost:$PORT/metrics" | grep -E '^vllm:(kv_cache_usage_perc|num_requests_running|num_requests_waiting|prefix_cache_(hits|queries)_total)' || \
  echo "⚠️  Alguna métrica esperada no aparece con ese nombre: revisa /metrics y ajusta el dashboard (los nombres cambian entre versiones)."

echo "[6/6] Siguiente:"
echo "   docker compose -f $HERE/observability/docker-compose.observability.yml up -d     # Grafana en :3000"
echo "   python3 $HERE/run_load_suite.py --model $MODEL                                   # ~30-60 min"
echo "   y al terminar: $HERE/TEARDOWN_CHECKLIST.md"
