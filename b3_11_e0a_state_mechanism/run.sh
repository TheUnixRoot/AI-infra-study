#!/usr/bin/env bash
# B3.11 · E0a: mecanismo de la norma del estado en los híbridos GDN/GDP (CPU FP32, 0 €). Ver README.md.
#   ./run.sh --smoke-test            pruebas offline (sin descargas, < 30 s)
#   ./run.sh --validate  [args]      §4 del pre-registro: paridad con los checkpoints reales -> artifacts/e0a_validity.json
#   ./run.sh --run       [args]      medición completa (exige el tag e0a-prereg y e0a_validity.json con ok=true)
#   ./run.sh --analyze               análisis congelado -> artifacts/e0a_verdict.json
#   ./run.sh --analyze-guarded       idem excluyendo cabezas con norma 0 tras redondeo (desviación, DEVIATIONS.md)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON_BIN:-python3}"
export PYTHONUTF8=1 RETENTION_GDP_BACKEND=pytorch RETENTION_GDN_BACKEND=pytorch
ART=artifacts
mode="${1:---smoke-test}"; shift || true

frozen() {
  git rev-parse -q --verify refs/tags/e0a-prereg >/dev/null || { echo "falta el tag e0a-prereg: congela antes de medir" >&2; exit 3; }
  if ! git diff --quiet e0a-prereg -- PREREGISTRATION_E0a.md e0a_analyze.py e0a_math.py e0a_tasks.py e0a_run.py fetch_natural.py; then
    echo "los ficheros congelados difieren del tag e0a-prereg (anota la desviación en DEVIATIONS.md)" >&2; exit 3
  fi
}

case "$mode" in
  --smoke-test)
    (cd .. && CUDA_VISIBLE_DEVICES=-1 "$PY" -m unittest tests/test_b3_11_e0a_analyze.py tests/test_b3_11_e0a_math.py \
       tests/test_b3_11_e0a_guarded.py) ;;
  --validate)
    CUDA_VISIBLE_DEVICES=-1 "$PY" e0a_run.py --validate --out-dir "$ART" "$@" ;;
  --run)
    frozen
    "$PY" - "$ART/e0a_validity.json" <<'EOF' || { echo "lanza antes ./run.sh --validate (y que salga ok=true)" >&2; exit 3; }
import json, sys; sys.exit(0 if json.load(open(sys.argv[1], encoding="utf-8")).get("ok") else 1)
EOF
    CUDA_VISIBLE_DEVICES=-1 "$PY" e0a_run.py --out-dir "$ART" "$@" ;;
  --analyze)
    frozen
    "$PY" e0a_analyze.py --heads "$ART/e0a_heads.jsonl" --margins "$ART/e0a_margins.jsonl" --out "$ART/e0a_verdict.json" ;;
  --analyze-guarded)   # desviación 2026-12-31 (DEVIATIONS.md): mismo analizador congelado, sin las cabezas con norma 0
    frozen
    "$PY" e0a_analyze_guarded.py --heads "$ART/e0a_heads.jsonl" --margins "$ART/e0a_margins.jsonl" --out "$ART/e0a_verdict.json" ;;
  *) echo "uso: $0 [--smoke-test | --validate | --run | --analyze | --analyze-guarded] [args de e0a_run.py]" >&2; exit 2 ;;
esac
