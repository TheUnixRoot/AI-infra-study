#!/usr/bin/env python
"""Tables of artifacts/razor_probe.json (offline, seconds).

  python analyze.py [--in artifacts/razor_probe.json] [--out artifacts]
writes razor_summary.json and razor_summary.md.

Fixed before the results existed:
  * primary endpoint: KL(35B || student) of razor48 - reapsum48 (and razorsum48 - reapsum48) on the "ood"
    text, which was never used to choose any rule; the 16 held-out chunks and the probes are secondary;
  * probes left out: 51 (broken continuation), 61 and 83 (several correct continuations). Results without
    the alternative-spelling probes are reported too.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
B34 = HERE.parent / "b3_4_qwen4_9b_surgery" / "artifacts"
BOOT = 10_000
BROKEN = {51, 61, 83}
SPELLING = {0, 13, 20, 46, 49, 55, 82}

PAIRS = [  # (a, b): differences are a - b
    ("razor48", "reapsum48"), ("razorsum48", "reapsum48"),          # primary
    ("razor48", "razorsum48"), ("reapmean48", "reapsum48"), ("reaprms48", "reapsum48"),   # aggregation
    ("razor48", "reaprms48"), ("razor48", "reapmean48"), ("rcsloo48", "razor48"),         # quantity
    ("razor48", "random48"), ("reapsum48", "random48"), ("iter48", "razor48"), ("greedy48", "reapsum48"),
    ("razor48", "v2_plexact"), ("reapsum48", "v2_plexact"),
    ("razor128", "reapsum128"), ("razor128", "reapmean128"), ("razor192", "reapsum192"),
    ("v2_plexact", "v2"), ("v2_ple600k", "v2_ple74k"), ("v2_ple74k", "v2"),
    ("v3_plexact", "v3"), ("v3_ple600k", "v3"),                      # table swap on a healed model
    # arms of ple_arms.py (added after the first results, to separate the table from the experts)
    ("full_compact", "full_nople"), ("full_t600k", "full_compact"),
    ("reapsum48_compact", "v2"), ("reapsum48_compact", "v3"), ("reapsum48", "reapsum48_compact"),
    ("reapsum128_compact", "v3"), ("reapsum128", "reapsum128_compact"),
]


def mcnemar_p(a_only: int, b_only: int) -> float:
    """Exact two-sided McNemar test on the discordant probes."""
    n = a_only + b_only
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def boot_ci(delta: np.ndarray, seed: int = 0):
    """Mean of paired differences and its 95 % bootstrap interval."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, delta.size, (BOOT, delta.size))
    m = delta[idx].mean(1)
    return [float(delta.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def chunk_pair(a: dict, b: dict) -> dict:
    out = {}
    for key, name in (("chunk_kl", "d_kl"), ("chunk_nll", "d_nll")):
        d = np.array(a[key]) - np.array(b[key])
        out[name] = boot_ci(d)
        out[name + "_chunks_lower"] = f"{int((d < 0).sum())}/{d.size}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", type=Path, default=HERE / "artifacts" / "razor_probe.json")
    ap.add_argument("--out", type=Path, default=HERE / "artifacts")
    a = ap.parse_args()
    d = json.loads(a.src.read_text(encoding="utf-8"))
    res, layers, meta = d["results"], d["layers"], d["probe_meta"]
    extra = a.src.with_name("razor_probe_ple.json")
    if extra.is_file():
        res.update(json.loads(extra.read_text(encoding="utf-8"))["results"])

    keep_p = np.array([i not in BROKEN for i in range(len(meta))])
    strict = np.array([i not in BROKEN | SPELLING for i in range(len(meta))])
    lang = np.array([m["lang"] for m in meta])
    col = lambda s, k: np.array([p[k] for p in res[s]["probes"]], float)
    t_ok = col("teacher", "ok").astype(bool)

    rows = {}
    for s, r in res.items():
        ok = col(s, "ok").astype(bool)
        rows[s] = {"ppl_base8": r["ppl"]["base8"], "ppl_all16": r["ppl"]["all16"], "kl_heldout": r["kl_teacher"],
                   "kl_reverse_heldout": r["kl_reverse"], "same_top1": r["same_top1"],
                   "ppl_by_domain": r["ppl"],
                   "probes_ok": int(ok[keep_p].sum()), "probes_ok_es": int(ok[keep_p & (lang == "es")].sum()),
                   "probes_ok_en": int(ok[keep_p & (lang == "en")].sum()),
                   "probes_ok_strict": int(ok[strict].sum()),
                   "probes_first_token_ok": int(col(s, "first_ok")[keep_p].sum()),
                   "probes_ok_where_teacher_ok": int((ok & t_ok & keep_p).sum()),
                   "probes_logprob": float(-col(s, "nll")[keep_p].mean())}
        if "ood" in r:
            o = r["ood"]
            rows[s] |= {"ppl_ood": o["ppl"]["all"], "kl_ood": o["kl_teacher"], "kl_reverse_ood": o["kl_reverse"],
                        "same_top1_ood": o["same_top1"], "ppl_ood_by_domain": o["ppl"]}

    pairs = {}
    for x, y in PAIRS:
        if x not in res or y not in res:
            continue
        p = {"heldout": chunk_pair(res[x], res[y])}
        if "ood" in res[x] and "ood" in res[y]:
            p["ood"] = chunk_pair(res[x]["ood"], res[y]["ood"])
        sel = keep_p & t_ok
        xa, ya = col(x, "ok").astype(bool)[sel], col(y, "ok").astype(bool)[sel]
        only_x, only_y = int((xa & ~ya).sum()), int((~xa & ya).sum())
        p["probes"] = {"items": int(sel.sum()), "only_a": only_x, "only_b": only_y, "mcnemar_p": mcnemar_p(only_x, only_y),
                       "d_logprob": boot_ci((-col(x, "nll") + col(y, "nll"))[keep_p])}
        pairs[f"{x} - {y}"] = p

    # ---- checks against numbers measured earlier by b3_4 (CPU, FP32)
    checks = {"teacher_token_nll": res["teacher"].get("vs_b3_4_token_nll")}
    for key, f in (("v2", "eval_v2_bf16.json"), ("v3", "eval_v3_bf16.json")):
        ref = json.loads((B34 / f).read_text(encoding="utf-8"))
        per = ref["per_chunk_ppl"] if "per_chunk_ppl" in ref else ref["ppl"]["per_chunk_ppl"]
        here = [math.exp(x) for x in res[key]["chunk_nll"]][: len(per)]
        checks[key] = {"chunks": len(per),
                       "max_rel_diff_chunk_ppl": float(max(abs(h - p) / p for h, p in zip(here, per))),
                       "ppl_base8_here": rows[key]["ppl_base8"],
                       "ppl_base8_b3_4": ref.get("base8", ref.get("ppl", {}).get("global_ppl"))}

    # share of the v2 gap to the 35B that disappears with the teacher's PLE rows (given v2's experts)
    ple_share = {}
    for grp in ("heldout", "ood"):
        pick = (lambda s: res[s]) if grp == "heldout" else (lambda s: res[s]["ood"])
        nll = {s: float(np.mean(pick(s)["chunk_nll"])) for s in ("teacher", "v2", "v2_plexact")}
        ple_share[grp] = (nll["v2"] - nll["v2_plexact"]) / (nll["v2"] - nll["teacher"])

    rules = list(layers[0]["local"])
    local = {r: {k: float(np.mean([l["local"][r][k] for l in layers])) for k in layers[0]["local"][r]} for r in rules}
    stab = {c: float(np.mean([l["stability_half_vs_half"][c] for l in layers]))
            for c in layers[0]["stability_half_vs_half"]}
    orth = {w: {k: float(np.mean([l["orthogonality"][w][k] for l in layers])) for k in layers[0]["orthogonality"][w]}
            for w in ("weights", "output")}
    keeps = list(layers[0]["keep"])
    overlap = {f"{x} & {y}": float(np.mean([len(set(l["keep"][x]) & set(l["keep"][y])) for l in layers]))
               for x, y in (("v2", "reapsum48"), ("v2", "razor48"), ("reapsum48", "razor48"),
                            ("reapsum48", "razorsum48"), ("reaprms48", "razor48"), ("reapmean48", "razor48"),
                            ("razor48", "razorsum48"), ("reapsum48", "greedy48"), ("razor48", "random48"))
               if x in keeps and y in keeps}

    out = {"streams": rows, "pairs": pairs, "checks": checks, "ple_share_of_v2_gap": ple_share,
           "local_by_rule": local, "stability_experts_of_48": stab, "orthogonality": orth,
           "mean_overlap_per_layer": overlap, "dominated_tokens_per_layer": [l["dominated_tokens"] for l in layers],
           "meta": d["meta"]}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "razor_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    md = ["# Resumen del sondeo (generado por `analyze.py`; no editar)", "",
          "## Contraste con las cifras medidas antes (b3_4, CPU)", "", "```", json.dumps(checks, indent=1), "```", "",
          "## Variantes", "",
          "Held-out: 16×256 tokens (b3_4). OOD: 24×256 tokens nunca usados para elegir nada. Factuales: "
          f"{int(keep_p.sum())} preguntas.", "",
          "| variante | PPL base8 | PPL all16 | PPL OOD | KL held-out | KL OOD | top-1 = 35B (OOD) | factuales | ES | EN | logprob |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s, r in rows.items():
        o = (f"{r['ppl_ood']:.2f}", f"{r['kl_ood']:.3f}", f"{r['same_top1_ood']:.1%}") if "ppl_ood" in r else ("—",) * 3
        md.append(f"| {s} | {r['ppl_base8']:.2f} | {r['ppl_all16']:.2f} | {o[0]} | {r['kl_heldout']:.3f} | {o[1]} | {o[2]} | "
                  f"{r['probes_ok']} | {r['probes_ok_es']} | {r['probes_ok_en']} | {r['probes_logprob']:.2f} |")
    md += ["", "## Diferencias pareadas a − b (media e IC 95 % bootstrap; negativo en KL/NLL = gana a)", "",
           "| a − b | ΔKL OOD | OOD: fragmentos con a mejor | ΔKL held-out | ΔNLL held-out | factuales solo a / solo b (p McNemar) | Δ logprob |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in pairs.items():
        o = (f(v["ood"]["d_kl"]), v["ood"]["d_kl_chunks_lower"]) if "ood" in v else ("—", "—")
        q = v["probes"]
        md.append(f"| {k} | {o[0]} | {o[1]} | {f(v['heldout']['d_kl'])} | {f(v['heldout']['d_nll'])} | "
                  f"{q['only_a']} / {q['only_b']} ({q['mcnemar_p']:.2g}) | {f(q['d_logprob'])} |")
    md += ["", f"Parte del hueco v2→35B (en NLL) que desaparece con las filas PLE exactas, con los expertos de v2: "
               f"held-out {ple_share['heldout']:.0%}, OOD {ple_share['ood']:.0%}.", "",
           "## Diagnóstico por capa (media de 40 capas, tokens held-out no usados para elegir)", "",
           "| regla | error relativo de la mezcla MoE | top-8 del 35B retenido | tokens que pierden los 8 |",
           "|---|---:|---:|---:|"]
    for r in rules:
        v = local[r]
        md.append(f"| {r} | {v['rel_err']:.3f} | {v['teacher_top8_retained']:.1%} | {v['all8_removed']:.2%} |")
    md += ["", f"Estabilidad (expertos comunes de 48 entre dos mitades de la calibración): `{json.dumps(stab)}`", "",
           f"Ortogonalidad de los 256 expertos: `{json.dumps(orth)}`", "",
           f"Expertos comunes por capa entre selecciones: `{json.dumps(overlap)}`", ""]
    md += ["## PPL por dominio", "",
           "Los intervalos agregados mezclan dominios en los que el signo de una diferencia cambia; mirar esta tabla.", "",
           "| variante | " + " | ".join(f"held-out {d}" for d in res["teacher"]["ppl"] if d not in ("all", "base8", "all16"))
           + " | " + " | ".join(f"OOD {d}" for d in res["teacher"]["ood"]["ppl"] if d != "all") + " |"]
    md.append("|---|" + "---:|" * (md[-1].count("|") - 2))
    for s, r in res.items():
        cells = [f"{r['ppl'][d]:.2f}" for d in r["ppl"] if d not in ("all", "base8", "all16")]
        cells += [f"{r['ood']['ppl'][d]:.2f}" if "ood" in r else "—" for d in res["teacher"]["ood"]["ppl"] if d != "all"]
        md.append(f"| {s} | " + " | ".join(cells) + " |")
    md += ["", f"La columna McNemar usa solo las {int((keep_p & t_ok).sum())} preguntas (de {int(keep_p.sum())}) que el 35B acierta; "
               "Δ logprob usa todas.", ""]
    (a.out / "razor_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
