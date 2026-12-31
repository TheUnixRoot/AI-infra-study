#!/usr/bin/env bash
# B3.11 · E0a y E0a-32K: mecanismo de la norma del estado en los híbridos GDN/GDP (CPU FP32, 0 €). Ver README.md.
#   ./run.sh --smoke-test              pruebas offline (sin descargas, < 30 s)
# E0a (cerrado; tag e0a-prereg):
#   ./run.sh --validate  [args]        §4: paridad con los checkpoints reales -> artifacts/e0a_validity.json
#   ./run.sh --run       [args]        medición (exige que el runner coincida con e0a-prereg: hoy ya no, E0a está cerrado)
#   ./run.sh --analyze                 análisis congelado -> artifacts/e0a_verdict.json
#   ./run.sh --analyze-guarded         idem excluyendo cabezas con norma 0 tras redondeo (desviación, DEVIATIONS.md)
# E0a-32K (tag e0a32-prereg; PREREGISTRATION_E0a32.md):
#   ./run.sh --validate32 --natural-text <txt>   §4 con el runner congelado -> artifacts/e0a32/e0a_validity.json
#   ./run.sh --run32      --natural-text <txt>   medición 16K/24K/32K, semillas 3-7 -> artifacts/e0a32/
#   ./run.sh --analyze32                          análisis congelado -> artifacts/e0a32/e0a32_verdict.json
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON_BIN:-python3}"
export PYTHONUTF8=1 RETENTION_GDP_BACKEND=pytorch RETENTION_GDN_BACKEND=pytorch
ART=artifacts
ART32=artifacts/e0a32
E0A_ALL="PREREGISTRATION_E0a.md e0a_analyze.py e0a_math.py e0a_tasks.py e0a_run.py fetch_natural.py"
E0A_ANALYSIS="PREREGISTRATION_E0a.md e0a_analyze.py"
E0A32_ALL="PREREGISTRATION_E0a32.md e0a32_analyze.py e0a_math.py e0a_tasks.py e0a_run.py fetch_natural.py"
mode="${1:---smoke-test}"; shift || true

frozen() {   # frozen <tag> <ficheros...>
  local tag="$1"; shift
  git rev-parse -q --verify "refs/tags/$tag" >/dev/null || { echo "falta el tag $tag: congela antes de medir" >&2; exit 3; }
  if ! git diff --quiet "$tag" -- "$@"; then
    echo "los ficheros congelados difieren del tag $tag (anota la desviación en DEVIATIONS.md)" >&2; exit 3
  fi
}

valid_ok() {
  "$PY" - "$1" <<'EOF' || { echo "lanza antes la validación (y que salga ok=true): $1" >&2; exit 3; }
import json, sys; sys.exit(0 if json.load(open(sys.argv[1], encoding="utf-8")).get("ok") else 1)
EOF
}

case "$mode" in
  --smoke-test)
    (cd .. && CUDA_VISIBLE_DEVICES=-1 "$PY" -m unittest tests/test_b3_11_e0a_analyze.py tests/test_b3_11_e0a_math.py \
       tests/test_b3_11_e0a_guarded.py tests/test_b3_11_e0a32_analyze.py tests/test_b3_11_e0a32_runner.py) ;;
  --validate)
    CUDA_VISIBLE_DEVICES=-1 "$PY" e0a_run.py --validate --out-dir "$ART" "$@" ;;
  --run)
    frozen e0a-prereg $E0A_ALL
    valid_ok "$ART/e0a_validity.json"
    CUDA_VISIBLE_DEVICES=-1 "$PY" e0a_run.py --out-dir "$ART" "$@" ;;
  --analyze)
    frozen e0a-prereg $E0A_ANALYSIS
    "$PY" e0a_analyze.py --heads "$ART/e0a_heads.jsonl" --margins "$ART/e0a_margins.jsonl" --out "$ART/e0a_verdict.json" ;;
  --analyze-guarded)   # desviación 2026-12-31 (DEVIATIONS.md): mismo analizador congelado, sin las cabezas con norma 0
    frozen e0a-prereg $E0A_ANALYSIS
    "$PY" e0a_analyze_guarded.py --heads "$ART/e0a_heads.jsonl" --margins "$ART/e0a_margins.jsonl" --out "$ART/e0a_verdict.json" ;;
  --validate32)
    frozen e0a32-prereg $E0A32_ALL
    CUDA_VISIBLE_DEVICES=-1 "$PY" e0a_run.py --validate --out-dir "$ART32" "$@" ;;
  --run32)
    frozen e0a32-prereg $E0A32_ALL
    valid_ok "$ART32/e0a_validity.json"
    CUDA_VISIBLE_DEVICES=-1 "$PY" e0a_run.py --out-dir "$ART32" --lengths 16384,24576,32768 --seeds 3,4,5,6,7 \
      --margin-all-lengths --no-bf16-replay "$@" ;;
  --analyze32)
    frozen e0a32-prereg $E0A32_ALL
    "$PY" e0a32_analyze.py --heads "$ART32/e0a_heads.jsonl" --margins "$ART32/e0a_margins.jsonl" \
      --out "$ART32/e0a32_verdict.json" ;;
  *) echo "uso: $0 [--smoke-test | --validate | --run | --analyze | --analyze-guarded | --validate32 | --run32 | --analyze32]" >&2
     exit 2 ;;
esac
