#!/usr/bin/env python3
"""Normaliza los datos PROPIOS (topology-moe-gateway + ESCRITURA) al formato de ladder/splits.py, sin red ni npm.

  python3 scripts/build_own_jsonl.py --gateway ../../topology-moe-gateway --out data/raw

Salidas (data/ no se versiona):
  own_synthetic_pilot_a.jsonl   400 pares sintéticos ES (kind=cot: <think>derivation_steps</think> + reference_output).
                                family = parent_id || id: las variantes de familias reservadas de benchmark-v2 caen al hold-out
                                forzado y nunca entran en entrenamiento.
  own_fact_pairs.jsonl          backlog-sft (hechos verificados con fuente, kind=qa) + respuestas de Gemma 4 de fact-answers que
                                NO tienen hueco verificado en fact-gaps/verified-facts.jsonl (las que lo tienen eran incorrectas:
                                se sustituyen por el hecho verificado del backlog o se descartan).
  eval_benchmark_v2.jsonl       226 ítems de benchmark-v2 (solo prompt), familias reservadas.
  eval_escritura.jsonl          48 prompts fijos de ESCRITURA.
  reserved_families.txt         familias de hold-out forzado (48 de benchmark-v2 + los ids de ESCRITURA).
  own_report.json               recuentos reales de cada paso (citable en artifacts/).
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def family_of_question(qid: str) -> str:
    """'qa_003_CIENCIA#q14' -> 'qa_003_CIENCIA'."""
    return qid.split("#", 1)[0]


def build(gw: Path) -> tuple[dict[str, list[dict]], list[str], dict]:
    data = gw / "data"
    rep: dict = {}
    reserved = json.loads((data / "benchmark-v2" / "reserved-families.json").read_text(encoding="utf-8"))
    fams = sorted(f["id"] for f in reserved["families"])

    synth = []
    for f in sorted((data / "synthetic-pilot-a").glob("*.jsonl")):
        for r in rows(f):
            think = (r.get("derivation_steps") or "").strip()
            ans = (r.get("reference_output") or "").strip()
            if not (r.get("synthetic_prompt") and ans):
                continue
            synth.append({"id": f"synth:{r['id']}", "domain": r["domain"], "lang": "es", "kind": "cot",
                          "family": r.get("parent_id") or r["id"], "source": "topology-moe-gateway:data/synthetic-pilot-a",
                          "messages": [{"role": "user", "content": r["synthetic_prompt"]},
                                       {"role": "assistant", "content": (f"<think>\n{think}\n</think>\n\n" if think else "") + ans}]})
    rep["synthetic_pilot_a"] = {"rows": len(synth), "in_reserved_families": sum(r["family"] in set(fams) for r in synth)}

    verified = {r["id"]: r for r in rows(data / "fact-gaps" / "verified-facts.jsonl")}
    backlog = rows(data / "domain-facts" / "backlog-sft.jsonl")
    pairs = []
    for r in backlog:
        if not (r.get("question") and r.get("fact")):
            continue
        pairs.append({"id": f"backlog:{r['id']}", "domain": r["domain"], "lang": "es", "kind": "qa",
                      "family": family_of_question(r["id"]), "source": "topology-moe-gateway:data/domain-facts(backlog SFT)",
                      "messages": [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["fact"]}]})
    n_ans = n_gap = 0
    for f in sorted(glob.glob(str(data / "fact-answers" / "**" / "*.jsonl"), recursive=True)):
        for r in rows(Path(f)):
            n_ans += 1
            if r["id"] in verified:                 # Gemma falló aquí: no se entrena su respuesta
                n_gap += 1
                continue
            pairs.append({"id": f"fa:{r['id']}", "domain": r["domain"], "lang": "es", "kind": "qa",
                          "family": r.get("family") or family_of_question(r["id"]), "source": "topology-moe-gateway:data/fact-answers",
                          "messages": [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["answer"]}]})
    rep["fact_pairs"] = {"backlog_sft": len(backlog), "fact_answers": n_ans, "fact_answers_with_verified_gap_dropped": n_gap,
                         "pairs": len(pairs), "verified_facts": len(verified),
                         "in_reserved_families": sum(r["family"] in set(fams) for r in pairs)}

    bench = [{"id": f"bench:{r['id']}", "domain": r["domain"], "lang": "es", "kind": "qa", "family": r["family"],
              "source": "topology-moe-gateway:data/benchmark-v2", "messages": [{"role": "user", "content": r["prompt"]}]}
             for r in rows(data / "benchmark-v2" / "items.jsonl")]
    esc = [{"id": f"esc:{r['id']}", "domain": "ESCRITURA", "lang": r["lang"], "kind": "instr", "family": f"escritura:{r['id']}",
            "source": "b3_5_qwen4_ladder:eval/escritura_prompts.jsonl", "messages": [{"role": "user", "content": r["prompt"]}]}
           for r in rows(HERE / "eval" / "escritura_prompts.jsonl")]
    rep["eval"] = {"benchmark_v2_items": len(bench), "benchmark_v2_families": len({r["family"] for r in bench}),
                   "escritura_prompts": len(esc)}
    rep["by_domain_train_candidates"] = dict(sorted(Counter(r["domain"] for r in synth + pairs).items()))
    force = fams + [r["family"] for r in esc]
    return {"own_synthetic_pilot_a.jsonl": synth, "own_fact_pairs.jsonl": pairs, "eval_benchmark_v2.jsonl": bench,
            "eval_escritura.jsonl": esc}, force, rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", type=Path, default=HERE.parents[1] / "topology-moe-gateway")
    ap.add_argument("--out", type=Path, default=HERE / "data" / "raw")
    a = ap.parse_args()
    outs, force, rep = build(a.gateway)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, rs in outs.items():
        with open(a.out / name, "w", encoding="utf-8", newline="\n") as fh:
            for r in rs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (a.out / "reserved_families.txt").write_text("\n".join(force) + "\n", encoding="utf-8", newline="\n")
    (a.out / "own_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
