#!/usr/bin/env python3
"""Parser de la salida de texto de NVIDIA nccl-tests (all_reduce_perf, all_gather_perf, alltoall_perf...).

Uso:
  python3 parse_nccl_results.py artifacts/raw/*.log --out artifacts/

Los ficheros se nombran <test>_p2p<0|1>.log (los crea run_nccl_lab.sh). Genera:
  nccl_results.csv / nccl_results.json   una fila por tamaño de mensaje y modo (out-of-place / in-place)
  nccl_report.md                          resumen: busbw máximo por test y por P2P on/off, ratio y comprobaciones
  nccl_busbw.png                          gráfica busbw vs tamaño (si matplotlib está instalado)

El parser localiza la línea de cabecera de la tabla (la que contiene "size" y "busbw") y mapea las columnas por nombre,
así que tolera columnas extra de versiones nuevas. Comprueba busbw ≈ algbw × factor, con los factores de
doc/PERFORMANCE.md de nccl-tests: AllReduce 2(n-1)/n · ReduceScatter, AllGather y AlltoAll (n-1)/n · Broadcast y Reduce 1.
Solo stdlib (matplotlib opcional).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

FACTORS = {  # doc/PERFORMANCE.md (nccl-tests)
    "all_reduce": lambda n: 2 * (n - 1) / n,
    "reduce_scatter": lambda n: (n - 1) / n,
    "all_gather": lambda n: (n - 1) / n,
    "alltoall": lambda n: (n - 1) / n,
    "broadcast": lambda n: 1.0,
    "reduce": lambda n: 1.0,
}
RANK_LINE = re.compile(r"^#\s*Rank\s+\d+\b")
AVG_LINE = re.compile(r"Avg bus bandwidth\s*:\s*([0-9.]+)")
NCCL_VERSION = re.compile(r"NCCL version\s+([0-9][0-9.]*\S*)")
NAME = re.compile(r"(?P<test>[a-z_]+?)(?:_perf)?_p2p(?P<p2p>[01])")


class ParseError(ValueError):
    pass


def _header_columns(line: str) -> list[str]:
    """'#  size  count  type  redop  root  time  algbw  busbw #wrong  time ...' -> nombres normalizados."""
    toks = line.lstrip("#").split()
    return [t.lstrip("#").lower() for t in toks]


def parse_log(text: str, test: str | None = None, nranks: int | None = None) -> dict:
    """Devuelve {'nranks', 'nccl_version', 'avg_busbw', 'rows': [...]} a partir de la salida de un *_perf."""
    lines = text.splitlines()
    header_idx = next((i for i, l in enumerate(lines) if l.startswith("#") and " size" in l and "busbw" in l), None)
    if header_idx is None:
        raise ParseError("no encuentro la cabecera de la tabla (línea con 'size' y 'busbw'): ¿es una salida de nccl-tests?")
    cols = _header_columns(lines[header_idx])
    # Las métricas se repiten: primero out-of-place, después in-place.
    metric_pos: dict[str, list[int]] = {}
    for i, c in enumerate(cols):
        metric_pos.setdefault(c, []).append(i)
    for need in ("size", "count", "time", "algbw", "busbw"):
        if need not in metric_pos:
            raise ParseError(f"la cabecera no tiene la columna '{need}': {lines[header_idx].strip()}")
    n = nranks or sum(1 for l in lines if RANK_LINE.match(l)) or None
    rows = []
    for l in lines[header_idx + 1:]:
        if not l.strip() or l.startswith("#"):
            continue
        toks = l.split()
        if len(toks) != len(cols) or not toks[0].isdigit():
            continue  # líneas de log de NCCL (NCCL INFO ...), avisos, etc.
        base = {"size_bytes": int(toks[metric_pos["size"][0]]), "count": int(toks[metric_pos["count"][0]])}
        for key in ("type", "redop", "root"):
            if key in metric_pos:
                base[key] = toks[metric_pos[key][0]]
        for mode_i, mode in enumerate(("out-of-place", "in-place")):
            if len(metric_pos["busbw"]) <= mode_i:
                break
            row = dict(base, mode=mode)
            for m in ("time", "algbw", "busbw"):
                row[{"time": "time_us", "algbw": "algbw_gbps", "busbw": "busbw_gbps"}[m]] = float(toks[metric_pos[m][mode_i]])
            if "wrong" in metric_pos and len(metric_pos["wrong"]) > mode_i:
                w = toks[metric_pos["wrong"][mode_i]]
                row["wrong"] = int(w) if w.isdigit() else w
            rows.append(row)
    if not rows:
        raise ParseError("la tabla de resultados está vacía")
    avg = AVG_LINE.search(text)
    ver = NCCL_VERSION.search(text)
    return {"test": test, "nranks": n, "nccl_version": ver.group(1) if ver else None,
            "avg_busbw_gbps": float(avg.group(1)) if avg else None, "rows": rows}


def check_factor(parsed: dict, tol: float = 0.05) -> list[str]:
    """Filas donde busbw no coincide con algbw × factor (solo mensajes grandes: en los pequeños el redondeo domina)."""
    test, n = parsed.get("test"), parsed.get("nranks")
    if test not in FACTORS or not n:
        return []
    f = FACTORS[test](n)
    bad = []
    for r in parsed["rows"]:
        if r["algbw_gbps"] >= 1.0 and abs(r["busbw_gbps"] - r["algbw_gbps"] * f) > tol * max(r["busbw_gbps"], 1e-9):
            bad.append(f"{test} {r['size_bytes']} B {r['mode']}: busbw {r['busbw_gbps']} != algbw {r['algbw_gbps']} × {f:.3f}")
    return bad


def summarize(results: list[dict]) -> dict:
    out = {}
    for p in results:
        key = (p["test"], p["p2p"])
        best = max(p["rows"], key=lambda r: r["busbw_gbps"])
        out[f"{key[0]}|p2p={key[1]}"] = {"test": key[0], "p2p": key[1], "nranks": p["nranks"],
                                        "max_busbw_gbps": best["busbw_gbps"], "at_size_bytes": best["size_bytes"],
                                        "avg_busbw_gbps": p["avg_busbw_gbps"]}
    return out


def human(nbytes: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if nbytes < 1024 or unit == "GiB":
            return f"{nbytes:g} {unit}" if unit == "B" else f"{nbytes:.0f} {unit}"
        nbytes /= 1024
    return str(nbytes)


def write_report(results: list[dict], out: Path) -> None:
    summ = summarize(results)
    lines = ["# Resultados de nccl-tests (generado por parse_nccl_results.py)", "",
             "| Test | P2P | Ranks | busbw máx (GB/s) | en tamaño |", "| :-- | :-: | :-: | --: | --: |"]
    for s in sorted(summ.values(), key=lambda s: (s["test"], -s["p2p"])):
        lines.append(f"| {s['test']} | {'on' if s['p2p'] else 'off'} | {s['nranks'] or '?'} | {s['max_busbw_gbps']:.2f} | {human(s['at_size_bytes'])} |")
    lines += ["", "## P2P activado frente a desactivado (`NCCL_P2P_DISABLE=1`)", ""]
    for test in sorted({s["test"] for s in summ.values()}):
        on, off = summ.get(f"{test}|p2p=1"), summ.get(f"{test}|p2p=0")
        if on and off and off["max_busbw_gbps"] > 0:
            lines.append(f"- **{test}**: {on['max_busbw_gbps']:.2f} vs {off['max_busbw_gbps']:.2f} GB/s "
                         f"(× {on['max_busbw_gbps'] / off['max_busbw_gbps']:.2f} con P2P)")
    issues = [msg for p in results for msg in check_factor(p)]
    lines += ["", "## Comprobaciones", "",
              "- busbw = algbw × factor (doc/PERFORMANCE.md): " + ("✅ coherente" if not issues else f"⚠️ {len(issues)} filas no cuadran")]
    lines += [f"  - {m}" for m in issues[:10]]
    wrong = [(p["test"], r["size_bytes"]) for p in results for r in p["rows"] if r.get("wrong") not in (0, None, "N/A")]
    lines.append("- Errores de validación (`#wrong`): " + ("✅ ninguno" if not wrong else f"⚠️ {len(wrong)} filas con errores"))
    (out / "nccl_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(results: list[dict], out: Path) -> None:
    flat = [dict(test=p["test"], p2p=p["p2p"], nranks=p["nranks"], **r) for p in results for r in p["rows"]]
    (out / "nccl_results.json").write_text(json.dumps({"runs": results, "summary": summarize(results)}, indent=1), encoding="utf-8")
    fields = ["test", "p2p", "nranks", "mode", "size_bytes", "count", "type", "redop", "root", "time_us", "algbw_gbps", "busbw_gbps", "wrong"]
    with open(out / "nccl_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(flat)


def write_plot(results: list[dict], out: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for p in sorted(results, key=lambda p: (p["test"], -p["p2p"])):
        rows = [r for r in p["rows"] if r["mode"] == "out-of-place"]
        ax.plot([r["size_bytes"] for r in rows], [r["busbw_gbps"] for r in rows], marker=".",
                linestyle="-" if p["p2p"] else "--", label=f"{p['test']} P2P {'on' if p['p2p'] else 'off'}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("tamaño del mensaje (bytes)")
    ax.set_ylabel("busbw (GB/s)")
    ax.set_title("nccl-tests: busbw por tamaño, P2P activado vs desactivado")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "nccl_busbw.png", dpi=150)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    ap.add_argument("--nranks", type=int, help="nº de ranks/GPUs si el log no incluye las líneas '# Rank N'")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    results = []
    for path in a.logs:
        m = NAME.search(path.stem)
        if not m:
            print(f"⚠️  {path.name}: nombre no reconocido (esperado <test>_p2p<0|1>.log); se omite", file=sys.stderr)
            continue
        test = m.group("test").replace("_perf", "")
        try:
            parsed = parse_log(path.read_text(encoding="utf-8", errors="replace"), test=test, nranks=a.nranks)
        except ParseError as e:
            print(f"❌ {path.name}: {e}", file=sys.stderr)
            return 1
        parsed.update(p2p=int(m.group("p2p")), source=path.name)
        results.append(parsed)
    if not results:
        print("❌ no hay logs válidos", file=sys.stderr)
        return 1
    write_tables(results, a.out)
    write_report(results, a.out)
    plotted = write_plot(results, a.out)
    print(f"✅ {len(results)} ejecuciones → {a.out}/nccl_report.md, nccl_results.csv/json" + (", nccl_busbw.png" if plotted else " (sin gráfica: falta matplotlib)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
