#!/usr/bin/env python3
"""Block 0 corpus builder for Option B Phase 2 pilots (FINANZAS & CODIFICACION).

Runs on CPU (< 1 GB RAM, 1-2 threads, 0 EUR Modal cost), redirecting all HF/temp
paths onto D: under b3_6_micro_llm_distill/.tmp so C: is untouched.

Outputs:
  - b3_6_micro_llm_distill/artifacts/pilot_raw_finanzas.jsonl    (2,000-2,500 items)
  - b3_6_micro_llm_distill/artifacts/pilot_raw_codificacion.jsonl (2,000-2,500 items)
  - b3_6_micro_llm_distill/artifacts/pilot_data_report.json       (exact counts, provenance, 0-leak audit)

Strict policy:
  - Only 100% Own / Apache-2.0 / MIT verified sources (AGENTS.md §5.8).
  - Zero intersection (SHA-256 and 32-token Qwen4 windows) against:
      * b3_5_qwen4_ladder/data/gen_pack.jsonl (messages + HumanEval/MBPP code/tests)
      * b3_5_qwen4_ladder/data/splits_own/holdout.jsonl
      * b3_5_qwen4_ladder/data/ladder/eval_ids.npy
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from array import array
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BASE_DIR.parent
TMP_DIR = BASE_DIR / ".tmp"
TMP_HF = TMP_DIR / "hf_cache"
TMP_HF.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(TMP_HF)
os.environ["HF_DATASETS_CACHE"] = str(TMP_HF / "datasets")
os.environ["TMP"] = str(TMP_DIR)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

LADDER_DIR = REPO_DIR / "b3_5_qwen4_ladder" / "data"
GEN_PACK_PATH = LADDER_DIR / "gen_pack.jsonl"
HOLDOUT_PATH = LADDER_DIR / "splits_own" / "holdout.jsonl"
EVAL_IDS_PATH = LADDER_DIR / "ladder" / "eval_ids.npy"
SYNTH_QA_CLEAN = LADDER_DIR / "ladder" / "synth_qa_clean.jsonl"
SYNTH_DOCS = LADDER_DIR / "ladder" / "synth_docs.jsonl"
LORA_TRAIN_FIN = LADDER_DIR / "splits_own" / "lora_train_FINANZAS.jsonl"
LORA_TRAIN_COD = LADDER_DIR / "splits_own" / "lora_train_CODIFICACION.jsonl"
OWN_PILOT_A = LADDER_DIR / "raw" / "own_synthetic_pilot_a.jsonl"
QWEN4_TOK_DIR = REPO_DIR / "b3_4_qwen4_9b_surgery" / "models" / "qwen4_35b_meta"

OUT_FIN = BASE_DIR / "artifacts" / "pilot_raw_finanzas.jsonl"
OUT_COD = BASE_DIR / "artifacts" / "pilot_raw_codificacion.jsonl"
OUT_REPORT = BASE_DIR / "artifacts" / "pilot_data_report.json"

_WS_RE = re.compile(r"\s+")
LETTERS = "ABCDEFGHIJ"

PINNED_REVISIONS = {
    "openai/gsm8k": ("mit", "740312add88f781978c0658806c59bc2815b9866"),
    "m-a-p/CodeFeedback-Filtered-Instruction": ("apache-2.0", "a08c213a9748c66c15d0225814be80a2e77adf4a"),
    "open-thoughts/OpenThoughts3-1.2M": ("apache-2.0", "61bcf9d4eb38b30295efc2021227a63cc5bb34c8"),
    "JanosAudran/financial-reports-sec": ("apache-2.0", "5da7e3c8b920a586b8c36eecba4aaa0152a59a52"),
}


def norm_text(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", text)).strip().lower()


def sha256_norm(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def token_windows_from_ids(ids: list[int], n: int = 32) -> set[bytes]:
    if not ids:
        return set()
    raw = array("q", ids).tobytes()
    mv = memoryview(raw)
    step = 8  # bytes per int64
    if len(ids) < n:
        return {hashlib.blake2b(mv, digest_size=12).digest()}
    span = n * step
    return {
        hashlib.blake2b(mv[i * step : i * step + span], digest_size=12).digest()
        for i in range(len(ids) - n + 1)
    }


def record_full_text(r: dict[str, Any]) -> str:
    parts = [f"{m['role']}: {m['content']}" for m in r.get("messages", [])]
    if "teacher_answer" in r and r["teacher_answer"]:
        parts.append(f"assistant: {r['teacher_answer']}")
    return "\n".join(parts)


def record_prompt_text(r: dict[str, Any]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in r.get("messages", []) if m["role"] != "assistant")


def build_forbidden_index(tok_q4) -> tuple[set[str], set[bytes], dict[str, int]]:
    forb_sha: set[str] = set()
    forb_win: set[bytes] = set()
    counts = {"gen_pack_rows": 0, "holdout_rows": 0, "eval_ids_rows": 0, "windows_total": 0}

    def add_text(txt: str) -> None:
        if not txt:
            return
        forb_sha.add(sha256_norm(txt))
        ids = tok_q4(norm_text(txt), add_special_tokens=False)["input_ids"]
        forb_win.update(token_windows_from_ids(ids, 32))

    # 1) gen_pack.jsonl (messages + extra HumanEval/MBPP prompt & test strings)
    with open(GEN_PACK_PATH, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            counts["gen_pack_rows"] += 1
            msg_txt = "\n".join(m["content"] for m in r.get("messages", []))
            add_text(msg_txt)
            ex = r.get("extra", {}) or {}
            if ex.get("prompt"):
                add_text(str(ex["prompt"]))
            if ex.get("test"):
                add_text(str(ex["test"]))

    # 2) holdout.jsonl (full messages + user-only prompt)
    with open(HOLDOUT_PATH, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            counts["holdout_rows"] += 1
            full_t = "\n".join(f"{m['role']}: {m['content']}" for m in r.get("messages", []))
            add_text(full_t)
            add_text("\n".join(m["content"] for m in r.get("messages", [])))

    # 3) eval_ids.npy (32 x 256 raw Qwen4 IDs)
    arr = np.load(EVAL_IDS_PATH)
    counts["eval_ids_rows"] = int(arr.shape[0])
    for row in arr:
        forb_win.update(token_windows_from_ids([int(x) for x in row.tolist()], 32))

    counts["windows_total"] = len(forb_win)
    return forb_sha, forb_win, counts


def load_own_clean(domain: str, holdout_families: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # 1) splits_own/lora_train_<DOMAIN>.jsonl
    src_split = LORA_TRAIN_FIN if domain == "FINANZAS" else LORA_TRAIN_COD
    with open(src_split, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({
                "id": r["id"],
                "domain": domain,
                "lang": r.get("lang", "es"),
                "source": r.get("source", "own:splits_own"),
                "license": "own",
                "revision": "local_b3_5",
                "task_style": "own_fact_sft",
                "needs_teacher_gen": False,
                "messages": r["messages"],
                "exact_gold": None,
                "gold_kind": None,
            })

    # 2) ladder/synth_qa_clean.jsonl
    with open(SYNTH_QA_CLEAN, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("domain") == domain:
                rows.append({
                    "id": r["id"],
                    "domain": domain,
                    "lang": r.get("lang", "es"),
                    "source": "own:qwen4-35b:synth_qa_clean",
                    "license": "own",
                    "revision": "local_b3_5",
                    "task_style": "own_synth_qa_35b",
                    "needs_teacher_gen": False,
                    "messages": r["messages"],
                    "exact_gold": None,
                    "gold_kind": None,
                })

    # 3) raw/own_synthetic_pilot_a.jsonl (strictly skip holdout families)
    with open(OWN_PILOT_A, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("domain") == domain and r.get("family") not in holdout_families:
                rows.append({
                    "id": r["id"],
                    "domain": domain,
                    "lang": r.get("lang", "es"),
                    "source": r.get("source", "own:pilot_a"),
                    "license": "own",
                    "revision": "local_b3_5",
                    "task_style": "own_cot",
                    "needs_teacher_gen": False,
                    "messages": r["messages"],
                    "exact_gold": None,
                    "gold_kind": None,
                })
    return rows


def generate_finstmt_bilingual(n_total: int = 920) -> list[dict[str, Any]]:
    """Deterministic bilingual ES/EN corporate financial table & economics reasoning prompts with exact gold."""
    rng = random.Random(20261217)
    companies_en = [
        "Meridian Industrial", "Crestview Logistics", "Harborline Health", "Solstice Energy",
        "Boreal Software", "Vanguard Components", "Pacific Freight", "Aegis Materials",
        "Cascade Semiconductors", "Summit Packaging", "Vertex Foods", "Beacon Telecom",
    ]
    companies_es = [
        "Ibérica Logística", "Cantábrica Industrial", "Levante Energía", "Norte Componentes",
        "Altamira Software", "Mediterránea Salud", "Castilla Distribución", "Ebro Materiales",
        "Guadarrama Envases", "Atlántico Transporte", "Andina Alimentación", "Sierra Telecom",
    ]
    out: list[dict[str, Any]] = []

    # Part A: Financial Table Quantitative Calculations (310 EN + 310 ES = 620)
    n_table_each = 310
    for lang in ("en", "es"):
        for idx in range(n_table_each):
            comp = (companies_en if lang == "en" else companies_es)[idx % 12]
            y1, y2 = 2021 + (idx % 3), 2022 + (idx % 3)
            rev1 = round(rng.uniform(420, 4800), 1)
            growth = rng.uniform(-0.18, 0.34)
            while abs(growth) < 0.02:
                growth = rng.uniform(-0.18, 0.34)
            rev2 = round(rev1 * (1.0 + growth), 1)
            cogs1 = round(rev1 * rng.uniform(0.45, 0.72), 1)
            cogs2 = round(rev2 * rng.uniform(0.44, 0.73), 1)
            opex1 = round(rev1 * rng.uniform(0.12, 0.24), 1)
            opex2 = round(rev2 * rng.uniform(0.12, 0.24), 1)
            da1 = round(rev1 * rng.uniform(0.03, 0.07), 1)
            da2 = round(rev2 * rng.uniform(0.03, 0.07), 1)
            ebit1 = round(rev1 - cogs1 - opex1 - da1, 1)
            ebit2 = round(rev2 - cogs2 - opex2 - da2, 1)
            if ebit1 <= 5.0 or ebit2 <= 5.0:
                cogs1 = round(rev1 * 0.50, 1)
                opex1 = round(rev1 * 0.15, 1)
                da1 = round(rev1 * 0.04, 1)
                cogs2 = round(rev2 * 0.49, 1)
                opex2 = round(rev2 * 0.15, 1)
                da2 = round(rev2 * 0.04, 1)
                ebit1 = round(rev1 - cogs1 - opex1 - da1, 1)
                ebit2 = round(rev2 - cogs2 - opex2 - da2, 1)
            interest1 = round(rng.uniform(4.0, 45.0), 1)
            interest2 = round(rng.uniform(4.0, 45.0), 1)
            tax_rate = rng.choice([0.21, 0.25, 0.28])
            net1 = round(max(1.0, (ebit1 - interest1) * (1.0 - tax_rate)), 1)
            net2 = round(max(1.0, (ebit2 - interest2) * (1.0 - tax_rate)), 1)
            debt2 = round(rng.uniform(120, 1600), 1)
            cash2 = round(rng.uniform(30, 500), 1)
            equity2 = round(rng.uniform(300, 2600), 1)
            ocf2 = round(net2 + da2 + rng.uniform(-25, 65), 1)
            capex2 = round(rng.uniform(15, 160), 1)
            shares2 = round(rng.uniform(25, 220), 1)
            seg_share = rng.uniform(0.22, 0.58)
            seg_rev2 = round(rev2 * seg_share, 1)
            ebitda2 = round(ebit2 + da2, 1)

            if lang == "en":
                table_txt = (
                    f"{comp} reported the following consolidated figures (in $ millions) for fiscal years {y1} and {y2}.\n"
                    f"Segment Alpha generated ${seg_rev2} million of revenue in {y2}, diluted shares stood at {shares2} million, "
                    f"year-end cash was ${cash2} million, total debt was ${debt2} million, and shareholders' equity was ${equity2} million.\n\n"
                    f"TABLE:\n"
                    f"| Metric ($M) | {y1} | {y2} |\n"
                    f"| Revenue | {rev1} | {rev2} |\n"
                    f"| Cost of Goods Sold | {cogs1} | {cogs2} |\n"
                    f"| SG&A Expense | {opex1} | {opex2} |\n"
                    f"| D&A | {da1} | {da2} |\n"
                    f"| Operating Income (EBIT) | {ebit1} | {ebit2} |\n"
                    f"| Interest Expense | {interest1} | {interest2} |\n"
                    f"| Net Income | {net1} | {net2} |\n"
                    f"| Operating Cash Flow | - | {ocf2} |\n"
                    f"| Capital Expenditures | - | {capex2} |"
                )
                q_kind = idx % 8
                if q_kind == 0:
                    q_txt = f"What was the percentage change in revenue from {y1} to {y2} (answer as a percentage, e.g. 12.5%)?"
                    gold = f"{100.0 * (rev2 - rev1) / rev1:.2f}%"
                elif q_kind == 1:
                    q_txt = f"What was the operating margin (EBIT / Revenue) in {y2}, expressed as a decimal ratio?"
                    gold = f"{ebit2 / rev2:.4f}"
                elif q_kind == 2:
                    q_txt = f"What was the Free Cash Flow (Operating Cash Flow minus Capital Expenditures) per diluted share in {y2}?"
                    gold = f"{(ocf2 - capex2) / shares2:.4f}"
                elif q_kind == 3:
                    q_txt = f"What fraction of {y2} total revenue came from Segment Alpha (express as a percentage)?"
                    gold = f"{100.0 * seg_rev2 / rev2:.2f}%"
                elif q_kind == 4:
                    q_txt = f"What was the average annual net income across {y1} and {y2} (in $ millions)?"
                    gold = f"{0.5 * (net1 + net2):.2f}"
                elif q_kind == 5:
                    q_txt = f"What was the Net Debt to EBITDA ratio at the end of {y2} (Net Debt = Total Debt - Cash; EBITDA = EBIT + D&A)?"
                    gold = f"{(debt2 - cash2) / ebitda2:.4f}"
                elif q_kind == 6:
                    gm1 = (rev1 - cogs1) / rev1
                    gm2 = (rev2 - cogs2) / rev2
                    q_txt = f"By how many percentage points did the gross profit margin change from {y1} to {y2}?"
                    gold = f"{100.0 * (gm2 - gm1):.2f}"
                else:
                    q_txt = f"What was the Return on Equity (Net Income / Shareholders' Equity) in {y2} as a percentage?"
                    gold = f"{100.0 * net2 / equity2:.2f}%"

                # Alternate direct-numeric and explicit concise-step suffixes so teacher learns FinQA-style concise steps
                suffix = (
                    "Answer with the final number only (no units, no words)."
                    if idx % 3 == 0
                    else "Show 2-3 brief calculation steps first, then put only the final number on the last line."
                )
                prompt = f"{table_txt}\n\nQuestion: {q_txt}\n{suffix}"
            else:
                table_txt = (
                    f"{comp} publicó las siguientes magnitudes consolidadas (en millones de EUR) para los ejercicios {y1} y {y2}.\n"
                    f"El segmento Alpha aportó {seg_rev2} millones EUR de ingresos en {y2}, el número de acciones diluidas fue {shares2} millones, "
                    f"la caja a cierre fue {cash2} millones EUR, la deuda financiera bruta {debt2} millones EUR y el patrimonio neto {equity2} millones EUR.\n\n"
                    f"TABLA:\n"
                    f"| Partida (M EUR) | {y1} | {y2} |\n"
                    f"| Ingresos totales | {rev1} | {rev2} |\n"
                    f"| Coste de ventas | {cogs1} | {cogs2} |\n"
                    f"| Gastos de explotación (SG&A) | {opex1} | {opex2} |\n"
                    f"| Amortización y depreciación (D&A) | {da1} | {da2} |\n"
                    f"| Resultado operativo (EBIT) | {ebit1} | {ebit2} |\n"
                    f"| Gastos financieros | {interest1} | {interest2} |\n"
                    f"| Beneficio neto | {net1} | {net2} |\n"
                    f"| Flujo de caja operativo | - | {ocf2} |\n"
                    f"| Inversiones (CapEx) | - | {capex2} |"
                )
                q_kind = idx % 8
                if q_kind == 0:
                    q_txt = f"¿Cuál fue la variación porcentual interanual de los ingresos de {y1} a {y2} (en %, p. ej. 12.5%)?"
                    gold = f"{100.0 * (rev2 - rev1) / rev1:.2f}%"
                elif q_kind == 1:
                    q_txt = f"¿Cuál fue el margen operativo (EBIT / Ingresos totales) en {y2}, expresado como ratio decimal?"
                    gold = f"{ebit2 / rev2:.4f}"
                elif q_kind == 2:
                    q_txt = f"¿Cuál fue el flujo de caja libre por acción diluida ((Flujo operativo - CapEx) / acciones) en {y2}?"
                    gold = f"{(ocf2 - capex2) / shares2:.4f}"
                elif q_kind == 3:
                    q_txt = f"¿Qué porcentaje de los ingresos totales de {y2} representó el segmento Alpha?"
                    gold = f"{100.0 * seg_rev2 / rev2:.2f}%"
                elif q_kind == 4:
                    q_txt = f"¿Cuál fue el beneficio neto medio anual entre {y1} y {y2} (en millones EUR)?"
                    gold = f"{0.5 * (net1 + net2):.2f}"
                elif q_kind == 5:
                    q_txt = f"¿Cuál fue la ratio Deuda Neta / EBITDA al cierre de {y2} (Deuda Neta = Deuda - Caja; EBITDA = EBIT + D&A)?"
                    gold = f"{(debt2 - cash2) / ebitda2:.4f}"
                elif q_kind == 6:
                    gm1 = (rev1 - cogs1) / rev1
                    gm2 = (rev2 - cogs2) / rev2
                    q_txt = f"¿En cuántos puntos porcentuales cambió el margen bruto de {y1} a {y2}?"
                    gold = f"{100.0 * (gm2 - gm1):.2f}"
                else:
                    q_txt = f"¿Cuál fue el ROE (Beneficio neto / Patrimonio neto) en {y2} expresado en porcentaje?"
                    gold = f"{100.0 * net2 / equity2:.2f}%"

                suffix = (
                    "Responde con el número final."
                    if idx % 3 == 0
                    else "Muestra primero 2-3 pasos breves de cálculo y escribe únicamente el número final en la última línea."
                )
                prompt = f"{table_txt}\n\nPregunta: {q_txt}\n{suffix}"

            out.append({
                "id": f"finstmt:{lang}:tbl:{idx:04d}",
                "domain": "FINANZAS",
                "lang": lang,
                "source": "own:finstmt_synth_v1",
                "license": "apache-2.0",
                "revision": "local_script_v1",
                "task_style": "fin_table_numeric",
                "needs_teacher_gen": True,
                "messages": [{"role": "user", "content": prompt}],
                "exact_gold": gold,
                "gold_kind": "numeric",
            })

    # Part B: Bilingual Economics, Accounting & Corporate Finance MC Reasoning (150 ES + 150 EN = 300)
    n_mc_each = (n_total - len(out)) // 2
    for lang in ("es", "en"):
        for idx in range(n_mc_each):
            kind = idx % 6
            if kind == 0:  # Break-even units
                fc = rng.choice([24000, 36000, 48000, 60000, 75000, 90000])
                p = rng.choice([40, 50, 60, 80, 100, 120])
                vc = rng.choice([15, 20, 25, 30, 35, 45])
                while vc >= p:
                    vc = rng.choice([15, 20, 25, 30])
                ans_val = fc / (p - vc)
                d1 = fc / (p + vc)
                d2 = fc / vc
                d3 = fc / p
                d4 = (fc + vc) / p
                d5 = (fc / (p - vc)) * 0.5
                q_body = (
                    f"Una empresa soporta costes fijos de {fc:,} EUR, vende su producto a {p} EUR/unidad y tiene un coste variable unitario de {vc} EUR/unidad. ¿Cuál es su punto muerto en unidades?"
                    if lang == "es"
                    else f"A firm incurs fixed costs of ${fc:,}, sells each unit at ${p}, and faces variable cost of ${vc}/unit. What is the break-even volume in units?"
                )
                opts_vals = [ans_val, d1, d2, d3, d4, d5]
                fmt = lambda v: f"{v:,.1f} uds" if lang == "es" else f"{v:,.1f} units"
            elif kind == 1:  # WACC
                we = round(rng.uniform(0.5, 0.8), 2)
                wd = round(1.0 - we, 2)
                ke = round(rng.uniform(0.08, 0.14), 3)
                kd = round(rng.uniform(0.04, 0.08), 3)
                tax = rng.choice([0.20, 0.25, 0.30])
                ans_val = 100.0 * (we * ke + wd * kd * (1.0 - tax))
                d1 = 100.0 * (we * ke + wd * kd)
                d2 = 100.0 * (we * ke * (1.0 - tax) + wd * kd)
                d3 = 100.0 * (wd * ke + we * kd * (1.0 - tax))
                d4 = 100.0 * (ke + kd * (1.0 - tax)) * 0.5
                d5 = 100.0 * (we * ke + wd * kd * tax)
                q_body = (
                    f"Calcula el WACC de una firma con {int(we*100)} % de equity (coste {ke*100:.1f} %), {int(wd*100)} % de deuda (coste antes de impuestos {kd*100:.1f} %) y tasa impositiva del {int(tax*100)} %."
                    if lang == "es"
                    else f"Compute the WACC for a company financed with {int(we*100)}% equity (cost {ke*100:.1f}%), {int(wd*100)}% debt (pre-tax cost {kd*100:.1f}%), and a {int(tax*100)}% corporate tax rate."
                )
                opts_vals = [ans_val, d1, d2, d3, d4, d5]
                fmt = lambda v: f"{v:.2f}%"
            elif kind == 2:  # CAPM
                rf = round(rng.uniform(0.02, 0.045), 3)
                rm = round(rng.uniform(0.08, 0.115), 3)
                beta = round(rng.uniform(0.7, 1.8), 2)
                ans_val = 100.0 * (rf + beta * (rm - rf))
                d1 = 100.0 * (rf + beta * rm)
                d2 = 100.0 * (rm + beta * (rm - rf))
                d3 = 100.0 * (rf + (rm - rf) / max(beta, 0.1))
                d4 = 100.0 * (beta * rm)
                d5 = 100.0 * (rf + beta * (rm + rf))
                q_body = (
                    f"Según el modelo CAPM, si la tasa libre de riesgo es {rf*100:.2f} %, el retorno esperado del mercado es {rm*100:.2f} % y la beta de la acción es {beta}, ¿cuál es el rendimiento esperado?"
                    if lang == "es"
                    else f"Under CAPM, given a risk-free rate of {rf*100:.2f}%, expected market return of {rm*100:.2f}%, and stock beta of {beta}, what is the expected return?"
                )
                opts_vals = [ans_val, d1, d2, d3, d4, d5]
                fmt = lambda v: f"{v:.2f}%"
            elif kind == 3:  # Fisher real interest rate
                inom = round(rng.uniform(0.05, 0.12), 3)
                inf = round(rng.uniform(0.015, 0.055), 3)
                ans_val = 100.0 * (((1.0 + inom) / (1.0 + inf)) - 1.0)
                d1 = 100.0 * (((1.0 + inf) / (1.0 + inom)) - 1.0)
                d2 = 100.0 * (inom + inf)
                d3 = 100.0 * (inom * (1.0 + inf))
                d4 = 100.0 * (((1.0 + inom) * (1.0 + inf)) - 1.0)
                d5 = 100.0 * (inom / inf - 1.0)
                q_body = (
                    f"Si un bono rinde un {inom*100:.1f} % nominal anual y la inflación esperada es del {inf*100:.1f} %, ¿cuál es la tasa de interés real exacta mediante la ecuación de Fisher?"
                    if lang == "es"
                    else f"If a bond offers a nominal annual yield of {inom*100:.1f}% while expected inflation is {inf*100:.1f}%, what is the exact real interest rate using the Fisher equation?"
                )
                opts_vals = [ans_val, d1, d2, d3, d4, d5]
                fmt = lambda v: f"{v:.2f}%"
            elif kind == 4:  # Cash Conversion Cycle
                dio = rng.randint(25, 70)
                dso = rng.randint(20, 65)
                dpo = rng.randint(18, 55)
                ans_val = float(dio + dso - dpo)
                d1 = float(dio + dso + dpo)
                d2 = float(dio - dso + dpo)
                d3 = float(dso - dio - dpo)
                d4 = float(dio + dpo - dso)
                d5 = float(dpo - dio - dso)
                q_body = (
                    f"Una distribuidora mantiene inventario durante {dio} días (DIO), cobra a clientes a {dso} días (DSO) y paga a proveedores a {dpo} días (DPO). ¿Cuántos días dura su ciclo de conversión de efectivo?"
                    if lang == "es"
                    else f"A distributor holds inventory for {dio} days (DIO), collects receivables in {dso} days (DSO), and pays suppliers in {dpo} days (DPO). What is its Cash Conversion Cycle in days?"
                )
                opts_vals = [ans_val, d1, d2, d3, d4, d5]
                fmt = lambda v: f"{int(round(v))} días" if lang == "es" else f"{int(round(v))} days"
            else:  # 2-year NPV
                inv = rng.choice([1000, 1500, 2000, 2500])
                cf1 = rng.choice([600, 800, 950, 1100, 1300])
                cf2 = rng.choice([700, 900, 1100, 1400, 1600])
                r = rng.choice([0.08, 0.10, 0.12])
                ans_val = -inv + cf1 / (1.0 + r) + cf2 / ((1.0 + r) ** 2)
                d1 = -inv + cf1 + cf2
                d2 = -inv + (cf1 + cf2) / (1.0 + r)
                d3 = inv - cf1 / (1.0 + r) - cf2 / ((1.0 + r) ** 2)
                d4 = -inv + cf1 * (1.0 + r) + cf2 * ((1.0 + r) ** 2)
                d5 = -inv + cf1 / (1.0 + r) + cf2 / (1.0 + 2 * r)
                q_body = (
                    f"Un proyecto requiere una inversión inicial de {inv} EUR y genera flujos de {cf1} EUR al final del año 1 y {cf2} EUR al final del año 2. Con tasa de descuento del {int(r*100)} %, ¿cuál es su VAN aproximado?"
                    if lang == "es"
                    else f"A project requires an initial outflow of ${inv} and generates cash flows of ${cf1} at Year 1 and ${cf2} at Year 2. At a {int(r*100)}% discount rate, what is its approximate NPV?"
                )
                opts_vals = [ans_val, d1, d2, d3, d4, d5]
                fmt = lambda v: f"{v:,.1f} EUR" if lang == "es" else f"${v:,.1f}"

            # Ensure unique formatted option strings before shuffling
            pairs = [(i == 0, fmt(v)) for i, v in enumerate(opts_vals)]
            seen_s = set()
            uniq_pairs = []
            for is_corr, s in pairs:
                if s not in seen_s:
                    seen_s.add(s)
                    uniq_pairs.append((is_corr, s))
            if len(uniq_pairs) < 5:
                continue
            rng.shuffle(uniq_pairs)
            gold_idx = [i for i, (is_c, _) in enumerate(uniq_pairs) if is_c][0]
            gold_letter = LETTERS[gold_idx]
            opts_block = "\n".join(f"{LETTERS[i]}) {txt}" for i, (_, txt) in enumerate(uniq_pairs))

            if lang == "es":
                instr = (
                    "Responde únicamente con la letra de la opción correcta."
                    if idx % 2 == 0
                    else "Razona brevemente en 2-3 pasos y pon únicamente la letra correcta en la última línea."
                )
            else:
                instr = (
                    "Answer with the letter of the correct option only."
                    if idx % 2 == 0
                    else "Reason briefly in 2-3 steps and write only the correct option letter on the last line."
                )

            out.append({
                "id": f"finstmt:{lang}:mc:{idx:04d}",
                "domain": "FINANZAS",
                "lang": lang,
                "source": "own:finstmt_synth_v1",
                "license": "apache-2.0",
                "revision": "local_script_v1",
                "task_style": "fin_mc",
                "needs_teacher_gen": True,
                "messages": [{"role": "user", "content": f"{instr}\n\n{q_body}\n{opts_block}"}],
                "exact_gold": gold_letter,
                "gold_kind": "mc",
            })

    return out


def fetch_gsm8k_finance(n_target: int = 680) -> list[dict[str, Any]]:
    lic, rev = PINNED_REVISIONS["openai/gsm8k"]
    ds = load_dataset("openai/gsm8k", "main", split="train", revision=rev)
    fin_kw = (
        "$", "dollar", "profit", "loss", "revenue", "interest", "tax", "discount",
        "price", "cost", "salary", "wage", "budget", "invest", "loan", "mortgage",
        "bank", "dividend", "margin", "save", "spend", "earns", "earning", "income",
        "rent", "commission", "company", "business", "percent", "%",
    )
    cands = []
    for i, r in enumerate(ds):
        q = r["question"].strip()
        ql = q.lower()
        if not any(k in ql for k in fin_kw):
            continue
        ans_raw = r["answer"].split("####")[-1].strip().replace(",", "").replace("$", "")
        cands.append({
            "id": f"gsm8k_fin:{i:05d}",
            "domain": "FINANZAS",
            "lang": "en",
            "source": "openai/gsm8k",
            "license": lic,
            "revision": rev,
            "task_style": "gsm8k_fin_numeric",
            "needs_teacher_gen": True,
            "messages": [{
                "role": "user",
                "content": (
                    f"{q}\n"
                    + (
                        "Answer with the final number only (no units, no words)."
                        if i % 3 == 0
                        else "Solve concisely in 2-4 steps, then write only the final number on the last line."
                    )
                ),
            }],
            "exact_gold": ans_raw,
            "gold_kind": "numeric",
            "_sort": hashlib.sha256(f"gsm8k:{i}:{q}".encode()).hexdigest(),
        })
    cands.sort(key=lambda x: x.pop("_sort"))
    return cands[:n_target]


def fetch_sec_excerpts(n_target: int = 180) -> list[dict[str, Any]]:
    """Stream a small prefix (~3 MB) of JanosAudran/financial-reports-sec without full multi-GB download."""
    import requests

    lic, rev = PINNED_REVISIONS["JanosAudran/financial-reports-sec"]
    url = f"https://huggingface.co/datasets/JanosAudran/financial-reports-sec/resolve/{rev}/data/large/train/shard_0.jsonl"
    by_doc: dict[str, list[str]] = collections.defaultdict(list)
    t_sec = time.perf_counter()
    try:
        with requests.get(url, stream=True, timeout=25) as resp:
            resp.raise_for_status()
            scanned = 0
            for raw_line in resp.iter_lines(decode_unicode=True):
                if time.perf_counter() - t_sec > 35.0:
                    break
                if not raw_line:
                    continue
                scanned += 1
                try:
                    obj = json.loads(raw_line)
                except Exception:
                    continue
                sent = str(obj.get("sentence", "")).strip()
                if len(sent) < 40:
                    continue
                doc_key = f"{obj.get('cik','0')}_{obj.get('filing_date','0')}_{obj.get('section','0')}"
                if len(by_doc[doc_key]) < 6:
                    by_doc[doc_key].append(sent)
                if len(by_doc) >= 500 and scanned >= 3500:
                    break
    except Exception as exc:
        print(f"[build_pilot_corpus] SEC stream partial/fallback: {exc}", flush=True)

    out: list[dict[str, Any]] = []
    idx = 0
    for doc_key, sents in by_doc.items():
        passage = " ".join(sents)
        nums = re.findall(r"(?:\$\s*\d[\d,\.]*|\d[\d,\.]*\s*%|\d[\d,\.]+\s*(?:million|billion))", passage, flags=re.I)
        if len(nums) < 2 or len(passage) < 220 or len(passage) > 2200:
            continue
        lang = "es" if idx % 3 == 0 else "en"
        if lang == "es":
            q = (
                f"Fragmento de informe financiero anual (SEC 10-K):\n{passage}\n\n"
                "Resume en 3 pasos breves las magnitudes financieras clave mencionadas y calcula o compara la relación o variación principal implícita."
            )
        else:
            q = (
                f"SEC 10-K financial excerpt:\n{passage}\n\n"
                "Concisely analyze the key financial figures reported above in 2-4 steps and compute any main ratio or year-over-year comparison supported by the numbers."
            )
        out.append({
            "id": f"sec10k:{lang}:{idx:04d}",
            "domain": "FINANZAS",
            "lang": lang,
            "source": "JanosAudran/financial-reports-sec",
            "license": lic,
            "revision": rev,
            "task_style": "sec_10k_analysis",
            "needs_teacher_gen": True,
            "messages": [{"role": "user", "content": q}],
            "exact_gold": None,
            "gold_kind": None,
        })
        idx += 1
        if len(out) >= n_target:
            break
    return out


def fetch_synth_doc_prompts(domain: str, n_target: int = 100) -> list[dict[str, Any]]:
    out = []
    with open(SYNTH_DOCS, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("domain") != domain:
                continue
            txt = d["text"].strip()[:2400]
            lang = d.get("lang", "es")
            if domain == "FINANZAS":
                prompt = (
                    f"Documento técnico de referencia:\n{txt}\n\nCon base exclusivamente en este fragmento, explica paso a paso el mecanismo financiero o contable principal y sus implicaciones prácticas."
                    if lang == "es"
                    else f"Reference financial note:\n{txt}\n\nBased strictly on this note, explain step by step the core financial or accounting mechanism and its practical implications."
                )
            else:
                prompt = (
                    f"Documento técnico de referencia:\n{txt}\n\nCon base exclusivamente en este fragmento, explica la regla de arquitectura o ingeniería de software descrita y pon un ejemplo breve en código o pseudocódigo."
                    if lang == "es"
                    else f"Reference engineering note:\n{txt}\n\nBased strictly on this note, explain the core software architecture or algorithmic rule and give a concise code example."
                )
            out.append({
                "id": f"synthdoc_prompt:{domain.lower()}:{d['doc_id']}",
                "domain": domain,
                "lang": lang,
                "source": "own:synth_docs_fresh_prompt",
                "license": "own",
                "revision": "local_b3_5",
                "task_style": "doc_grounded_qa",
                "needs_teacher_gen": True,
                "messages": [{"role": "user", "content": prompt}],
                "exact_gold": None,
                "gold_kind": None,
            })
            if len(out) >= n_target:
                break
    return out


def fetch_codefeedback_python(n_target: int = 1280) -> list[dict[str, Any]]:
    lic, rev = PINNED_REVISIONS["m-a-p/CodeFeedback-Filtered-Instruction"]
    ds = load_dataset(
        "m-a-p/CodeFeedback-Filtered-Instruction",
        split="train",
        streaming=True,
        revision=rev,
    )
    banned_libs = ("django", "flask", "fastapi", "tkinter", "pygame", "pytorch", "tensorflow", "matplotlib", "seaborn", "scikit", "keras", "selenium", "beautifulsoup", "sqlalchemy")
    out: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    for idx, r in enumerate(ds):
        if str(r.get("lang", "")).lower() != "python":
            continue
        q = str(r.get("query", "")).strip()
        if len(q) < 60 or len(q) > 1500:
            continue
        ql = q.lower()
        if any(b in ql for b in banned_libs):
            continue
        sh = sha256_norm(q)
        if sh in seen_q:
            continue
        seen_q.add(sh)
        prompt = (
            f"{q}\n\nProvide a clean, self-contained Python solution inside a single ```python``` block."
        )
        out.append({
            "id": f"codefeedback:{idx:06d}",
            "domain": "CODIFICACION",
            "lang": "en",
            "source": "m-a-p/CodeFeedback-Filtered-Instruction",
            "license": lic,
            "revision": rev,
            "task_style": "python_instruct",
            "needs_teacher_gen": True,
            "messages": [{"role": "user", "content": prompt}],
            "exact_gold": None,
            "gold_kind": "python_ast",
        })
        if len(out) >= n_target:
            break
    return out


def fetch_openthoughts_code(n_target: int = 380) -> list[dict[str, Any]]:
    lic, rev = PINNED_REVISIONS["open-thoughts/OpenThoughts3-1.2M"]
    ds = load_dataset(
        "open-thoughts/OpenThoughts3-1.2M",
        split="train",
        streaming=True,
        revision=rev,
    )
    out: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    for idx, r in enumerate(ds):
        if idx > 15000 or len(out) >= n_target:
            break
        if str(r.get("domain", "")).lower() != "code":
            continue
        convs = r.get("conversations") or []
        if not convs:
            continue
        q = str(convs[0].get("value", "")).strip()
        if len(q) < 80 or len(q) > 1700:
            continue
        ql = q.lower()
        # Prefer pure algorithmic / Python-friendly coding tasks
        if not any(w in ql for w in ("python", "function", "return", "array", "list", "string", "integer", "algorithm", "graph", "tree")):
            continue
        sh = sha256_norm(q)
        if sh in seen_q:
            continue
        seen_q.add(sh)
        prompt = f"{q}\n\nWrite a clean, correct Python implementation inside a single ```python``` block."
        out.append({
            "id": f"openthoughts_code:{idx:06d}",
            "domain": "CODIFICACION",
            "lang": "en",
            "source": "open-thoughts/OpenThoughts3-1.2M",
            "license": lic,
            "revision": rev,
            "task_style": "python_algo",
            "needs_teacher_gen": True,
            "messages": [{"role": "user", "content": prompt}],
            "exact_gold": None,
            "gold_kind": "python_ast",
        })
    return out


def generate_codsynth_es(n_func: int = 180, n_cs_mc: int = 140) -> list[dict[str, Any]]:
    """Deterministic Spanish Python function synthesis + CS/Algorithm multi-choice generator."""
    rng = random.Random(20261218)
    out: list[dict[str, Any]] = []

    func_specs = [
        ("dos_sumas", "nums: list[int], objetivo: int", "tuple[int, int] | None", "devuelva los índices del primer par cuya suma sea exactamente `objetivo`, o `None` si no existe"),
        ("fusionar_intervalos", "intervalos: list[tuple[int, int]]", "list[tuple[int, int]]", "fusione todos los intervalos solapados y los devuelva ordenados por inicio"),
        ("subcadena_sin_repetidos", "s: str", "int", "calcule la longitud de la subcadena contigua más larga sin caracteres repetidos"),
        ("es_palindromo_limpio", "texto: str", "bool", "compruebe si es palíndromo ignorando espacios, signos de puntuación y mayúsculas"),
        ("rotar_matriz_90", "matriz: list[list[int]]", "list[list[int]]", "rote una matriz cuadrada N×N exactamente 90 grados en sentido horario"),
        ("agrupar_anagramas", "palabras: list[str]", "list[list[str]]", "agrupe palabras que son anagramas preservando el orden interno"),
        ("ventana_maxima", "nums: list[int], k: int", "list[int]", "calcule el máximo de cada ventana deslizante de tamaño k en O(n)"),
        ("busqueda_rotada", "nums: list[int], objetivo: int", "int", "encuentre el índice de `objetivo` en una lista ordenada rotada (sin duplicados) en O(log n), o -1"),
        ("paren_validos", "expr: str", "bool", "valide si los paréntesis (), [], {} están correctamente balanceados y cerrados"),
        ("min_monedas", "monedas: list[int], cantidad: int", "int", "calcule el mínimo número de monedas para sumar `cantidad` usando programación dinámica, o -1"),
        ("orden_topologico", "n: int, aristas: list[tuple[int, int]]", "list[int]", "devuelva un orden topológico válido para n nodos (0..n-1) o [] si hay ciclo"),
        ("k_mas_frecuentes", "nums: list[int], k: int", "list[int]", "devuelva los k elementos más frecuentes desempatando por menor valor"),
        ("comprimir_rle", "s: str", "str", "aplique codificación run-length (p. ej. 'aaabbc' -> 'a3b2c1') devolviendo '' si está vacía"),
        ("aplana_diccionario", "d: dict, prefijo: str = ''", "dict", "aplane un diccionario anidado uniendo claves con '.' y preservando tipos hoja"),
        ("mcd_lista", "valores: list[int]", "int", "calcule el máximo común divisor de una lista no vacía de enteros positivos"),
        ("subconjunto_suma", "nums: list[int], objetivo: int", "bool", "determine si existe un subconjunto cuya suma exacta sea `objetivo`"),
        ("distancia_edicion", "a: str, b: str", "int", "calcule la distancia de Levenshtein mínima entre dos cadenas en O(|a|*|b|)"),
        ("criba_primos", "limite: int", "list[int]", "devuelva todos los números primos <= limite usando la criba de Eratóstenes"),
        ("lca_binario", "padres: dict[int, int | None], u: int, v: int", "int | None", "encuentre el ancestro común más bajo de u y v dado un mapa nodo -> padre"),
        ("mediana_corriente", "flujo: list[float]", "list[float]", "calcule la mediana acumulada tras cada nuevo elemento usando dos heaps"),
    ]
    variants_es = [
        "Implementa la función en Python con tipado estático, validación de casos borde (lista vacía, límites) y eficiencia óptima.",
        "Completa la siguiente función Python manejando correctamente entradas vacías y casos extremos.",
        "Escribe la implementación completa y limpia en Python sin librerías externas, en un único bloque ```python```.",
    ]
    for idx in range(n_func):
        fname, sig, ret, desc = func_specs[idx % len(func_specs)]
        suffix_num = idx // len(func_specs)
        fn_name = fname if suffix_num == 0 else f"{fname}_v{suffix_num}"
        v_txt = variants_es[idx % len(variants_es)]
        prompt = (
            f"{v_txt} Devuelve únicamente la solución dentro de un bloque ```python```.\n\n"
            f"```python\ndef {fn_name}({sig}) -> {ret}:\n"
            f'    """\n    Implementa {fn_name} de modo que {desc}.\n    """\n```'
        )
        out.append({
            "id": f"codsynth:es:fn:{idx:04d}",
            "domain": "CODIFICACION",
            "lang": "es",
            "source": "own:codsynth_es_v1",
            "license": "apache-2.0",
            "revision": "local_script_v1",
            "task_style": "python_fn_es",
            "needs_teacher_gen": True,
            "messages": [{"role": "user", "content": prompt}],
            "exact_gold": None,
            "gold_kind": "python_ast",
        })

    # CS/Algorithm multi-choice in Spanish (targeting MMLU-ProX ES CS)
    for idx in range(n_cs_mc):
        kind = idx % 5
        if kind == 0:  # Master theorem / recurrence
            a = rng.choice([2, 4, 8])
            b = 2
            k_pow = rng.choice([0, 1, 2, 3])
            log_ba = int(round(math.log2(a)))
            if log_ba > k_pow:
                ans = f"O(n^{log_ba})" if log_ba > 1 else "O(n)"
            elif log_ba == k_pow:
                ans = f"O(n^{k_pow} log n)" if k_pow > 1 else ("O(n log n)" if k_pow == 1 else "O(log n)")
            else:
                ans = f"O(n^{k_pow})" if k_pow > 1 else "O(n)"
            pool = ["O(log n)", "O(n)", "O(n log n)", "O(n^2)", "O(n^2 log n)", "O(n^3)", "O(n^3 log n)", "O(2^n)"]
            q_body = f"Por el Teorema Maestro, ¿cuál es la cota asintótica ajustada Θ de la recurrencia T(n) = {a}·T(n/2) + O(n^{k_pow})?"
            opts = [ans] + [p for p in pool if p != ans][:5]
        elif kind == 1:  # AMAT cache latency
            h = round(rng.uniform(0.80, 0.98), 2)
            t_hit = rng.choice([1, 2, 4])
            t_miss = rng.choice([50, 80, 100, 120])
            amat = t_hit + (1.0 - h) * t_miss
            opts = [
                f"{amat:.1f} ciclos",
                f"{t_hit + h * t_miss:.1f} ciclos",
                f"{h * t_hit + (1.0 - h) * t_miss:.1f} ciclos",
                f"{t_hit + t_miss / 2.0:.1f} ciclos",
                f"{(t_hit + t_miss) * (1.0 - h):.1f} ciclos",
                f"{t_hit * t_miss * (1.0 - h):.1f} ciclos",
            ]
            ans = opts[0]
            q_body = f"Una caché L1 tiene tiempo de acierto de {t_hit} ciclos, tasa de aciertos del {int(round(h*100))} % y penalización por fallo de {t_miss} ciclos. ¿Cuál es el tiempo medio de acceso a memoria (AMAT)?"
        elif kind == 2:  # Virtual memory page table / offset bits
            page_kb = rng.choice([4, 8, 16, 64])
            off_bits = int(round(math.log2(page_kb * 1024)))
            va_bits = rng.choice([32, 36, 48])
            vpn_bits = va_bits - off_bits
            opts = [f"{vpn_bits} bits", f"{off_bits} bits", f"{va_bits} bits", f"{vpn_bits + 2} bits", f"{vpn_bits - 2} bits", f"{va_bits // 2} bits"]
            ans = opts[0]
            q_body = f"Con direcciones virtuales de {va_bits} bits y páginas de {page_kb} KiB, ¿cuántos bits corresponden al número de página virtual (VPN)?"
        elif kind == 3:  # Bitwise operation evaluation
            x = rng.randint(12, 120)
            y = rng.randint(10, 95)
            val = (x ^ y) & 0x3F
            cand_nums = [val, (x & y) & 0x3F, (x | y) & 0x3F, x ^ y ^ 1, (val + 4) & 0x3F, (val ^ 7)]
            opts = []
            for v in cand_nums:
                s = str(v)
                if s not in opts:
                    opts.append(s)
            while len(opts) < 6:
                opts.append(str(len(opts) * 11 + 3))
            ans = str(val)
            q_body = f"En aritmética binaria entera, ¿cuál es el resultado en decimal de evaluar `({x} ^ {y}) & 0x3F`?"
        else:  # Binary tree / heap height & properties
            n_nodes = rng.choice([15, 31, 63, 127, 255, 511, 1023])
            h_edges = int(round(math.log2(n_nodes + 1))) - 1
            opts = [f"{h_edges}", f"{h_edges + 1}", f"{h_edges - 1}", f"{(n_nodes - 1)//2}", f"{h_edges * 2}", f"{n_nodes // 4}"]
            ans = str(h_edges)
            q_body = f"¿Cuál es la altura (contada en número de aristas desde la raíz hasta una hoja) de un árbol binario perfecto con exactamente {n_nodes} nodos?"

        if len(set(opts)) < 5:
            continue
        uniq_opts = list(dict.fromkeys(opts))[:6]
        rng.shuffle(uniq_opts)
        gold_letter = LETTERS[uniq_opts.index(ans)]
        opts_block = "\n".join(f"{LETTERS[i]}) {txt}" for i, txt in enumerate(uniq_opts))
        instr = (
            "Responde únicamente con la letra de la opción correcta."
            if idx % 2 == 0
            else "Razona brevemente en 2-3 pasos y pon únicamente la letra correcta en la última línea."
        )
        out.append({
            "id": f"codsynth:es:mc:{idx:04d}",
            "domain": "CODIFICACION",
            "lang": "es",
            "source": "own:codsynth_es_v1",
            "license": "apache-2.0",
            "revision": "local_script_v1",
            "task_style": "cs_mc_es",
            "needs_teacher_gen": True,
            "messages": [{"role": "user", "content": f"{instr}\n\n{q_body}\n{opts_block}"}],
            "exact_gold": gold_letter,
            "gold_kind": "mc",
        })
    return out


def filter_and_audit(
    domain: str,
    candidates: list[dict[str, Any]],
    forb_sha: set[str],
    forb_win: set[bytes],
    tok_q4,
    target_max: int = 2350,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    dropped = collections.Counter()

    for r in candidates:
        if len(kept) >= target_max:
            break
        full_t = record_full_text(r)
        prompt_t = record_prompt_text(r)
        sh_full = sha256_norm(full_t)
        sh_prompt = sha256_norm(prompt_t)
        if sh_full in forb_sha or sh_prompt in forb_sha:
            dropped["forb_sha"] += 1
            continue
        if sh_prompt in seen_sha:
            dropped["dup_prompt"] += 1
            continue

        # 32-token Qwen4 window check over full messages
        ids = tok_q4(norm_text(full_t), add_special_tokens=False)["input_ids"]
        if len(ids) > 1900:
            dropped["too_long_gt_1900_tok"] += 1
            continue
        wins = token_windows_from_ids(ids, 32)
        if wins & forb_win:
            dropped["shared_32tok_window"] += 1
            continue
        # Ensure inline <think> is never present
        if "<think>" in full_t or "</think>" in full_t:
            dropped["inline_think_tag"] += 1
            continue

        seen_sha.add(sh_prompt)
        r["sha256_prompt"] = sh_prompt
        r["q4_tokens_est"] = len(ids)
        kept.append(r)

    # Final independent post-verification pass: verify ZERO leaks in kept
    post_sha_hits = 0
    post_win_hits = 0
    for r in kept:
        full_t = record_full_text(r)
        if sha256_norm(full_t) in forb_sha or sha256_norm(record_prompt_text(r)) in forb_sha:
            post_sha_hits += 1
        ids = tok_q4(norm_text(full_t), add_special_tokens=False)["input_ids"]
        if token_windows_from_ids(ids, 32) & forb_win:
            post_win_hits += 1

    assert post_sha_hits == 0 and post_win_hits == 0, f"{domain} leaked! sha={post_sha_hits}, win={post_win_hits}"

    by_source = collections.Counter(r["source"] for r in kept)
    by_license = collections.Counter(r["license"] for r in kept)
    by_lang = collections.Counter(r["lang"] for r in kept)
    by_style = collections.Counter(r["task_style"] for r in kept)
    needs_gen = sum(1 for r in kept if r["needs_teacher_gen"])

    stats = {
        "domain": domain,
        "kept_total": len(kept),
        "needs_teacher_gen": needs_gen,
        "already_answered": len(kept) - needs_gen,
        "dropped_reasons": dict(dropped),
        "by_lang": dict(by_lang),
        "by_license": dict(by_license),
        "by_source": dict(by_source),
        "by_task_style": dict(by_style),
        "post_audit_sha_hits": post_sha_hits,
        "post_audit_qwen4_32tok_window_hits": post_win_hits,
    }
    return kept, stats


def main() -> int:
    print("[0/5] Loading Qwen4 tokenizer & building forbidden 32-tok index...", flush=True)
    tok_q4 = AutoTokenizer.from_pretrained(str(QWEN4_TOK_DIR), trust_remote_code=True)
    forb_sha, forb_win, forb_counts = build_forbidden_index(tok_q4)
    print(f"[1/5] Forbidden index ready: {forb_counts}", flush=True)

    holdout_families = set()
    with open(HOLDOUT_PATH, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                fam = json.loads(line).get("family")
                if fam:
                    holdout_families.add(fam)

    # ---- Build FINANZAS (~2,300 clean items) ----
    print("[2/5] Gathering FINANZAS candidates...", flush=True)
    fin_cands: list[dict[str, Any]] = []
    fin_cands.extend(load_own_clean("FINANZAS", holdout_families))
    fin_cands.extend(generate_finstmt_bilingual(1040))
    fin_cands.extend(fetch_gsm8k_finance(860))
    fin_cands.extend(fetch_sec_excerpts(180))
    fin_cands.extend(fetch_synth_doc_prompts("FINANZAS", 110))
    print(f"[2/5] Filtering & auditing FINANZAS ({len(fin_cands)} cands)...", flush=True)
    fin_kept, fin_stats = filter_and_audit("FINANZAS", fin_cands, forb_sha, forb_win, tok_q4, target_max=2350)
    print(f"[3/5] FINANZAS ready: kept={len(fin_kept)} hits={fin_stats['post_audit_qwen4_32tok_window_hits']}", flush=True)

    # ---- Build CODIFICACION (~2,300 clean items) ----
    print("[4/5] Gathering CODIFICACION candidates...", flush=True)
    cod_cands: list[dict[str, Any]] = []
    cod_cands.extend(load_own_clean("CODIFICACION", holdout_families))
    cod_cands.extend(generate_codsynth_es(180, 140))
    cod_cands.extend(fetch_codefeedback_python(1300))
    cod_cands.extend(fetch_openthoughts_code(380))
    cod_cands.extend(fetch_synth_doc_prompts("CODIFICACION", 110))
    print(f"[4/5] Filtering & auditing CODIFICACION ({len(cod_cands)} cands)...", flush=True)
    cod_kept, cod_stats = filter_and_audit("CODIFICACION", cod_cands, forb_sha, forb_win, tok_q4, target_max=2350)
    print(f"[5/5] CODIFICACION ready: kept={len(cod_kept)} hits={cod_stats['post_audit_qwen4_32tok_window_hits']}", flush=True)

    OUT_FIN.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FIN, "w", encoding="utf-8", newline="\n") as fh:
        for r in fin_kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_COD, "w", encoding="utf-8", newline="\n") as fh:
        for r in cod_kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "schema": "b3_6.pilot_data_report.v1",
        "forbidden_index": forb_counts,
        "pinned_hf_revisions": {
            k: {"license": lic, "revision": rev} for k, (lic, rev) in PINNED_REVISIONS.items()
        },
        "FINANZAS": fin_stats,
        "CODIFICACION": cod_stats,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
