#!/usr/bin/env bash
# Vigila un job de Modal leyendo SUS logs en el Volume (no solo el `modal run` local, que dice rc=0 aunque el motor falle).
#   watch_job.sh <job> <log_local_de_modal_run> [patrones_extra]
# Emite: líneas nuevas relevantes de worker.log y de *_base.log / *_lora.log, y al terminar el resumen del JSON de resultado.
set -u
JOB="$1"; RUNLOG="$2"; EXTRA="${3:-}"
PAT="Traceback|Error|ERROR|error:|raise |Exception|rc=|Loading weights took|Model loading took|KV cache|Available KV|max_total_num_tokens|Application startup complete|listo en|no arrancó|preemption|resume${EXTRA:+|$EXTRA}"
TMP="$(mktemp -d)"; declare -A SEEN
while :; do
  for f in worker.log vllm_base.log vllm_lora.log sglang_base.log sglang_lora.log; do
    modal volume get qwen4-ladder "jobs/$JOB/$f" "$TMP/$f" --force >/dev/null 2>&1 || continue
    n=$(wc -l < "$TMP/$f"); s=${SEEN[$f]:-0}
    if [ "$n" -gt "$s" ]; then
      tail -n +"$((s + 1))" "$TMP/$f" | grep -E "$PAT" | grep -v "repo_utils.py" | cut -c1-300 | sed "s|^|[$f] |" | tail -n 8
      SEEN[$f]=$n
    fi
  done
  if grep -qE "^EXIT [0-9]+" "$RUNLOG" 2>/dev/null || grep -qE "App completed|Stopping app" "$RUNLOG" 2>/dev/null; then
    grep -E "Traceback|Error|NO SE LANZA|'rc'" "$RUNLOG" | tail -n 3 | sed 's|^|[modal run] |'
    for e in vllm sglang; do
      if modal volume get qwen4-ladder "jobs/$JOB/s0_probe_$e.json" "$TMP/r.json" --force >/dev/null 2>&1; then
        python -c "import json,sys;r=json.load(open(sys.argv[1],encoding='utf-8'));print('[resultado]', json.dumps({'ple_carga':r['ple'].get('base_load_ok'),'msg':r['ple'].get('base_load_msg'),'vram':r.get('vram'),'gate':r.get('gate_inputs')},ensure_ascii=False)[:900])" "$TMP/r.json"
      fi
    done
    echo "[fin] $JOB"; rm -rf "$TMP"; exit 0
  fi
  sleep 45
done
