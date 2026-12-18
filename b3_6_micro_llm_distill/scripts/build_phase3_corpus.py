#!/usr/bin/env python3
"""Block 2 corpus builder for Option B Phase 3 (all 6 remaining domains):
  CIENCIA, LEGAL, LONGEVIDAD, NUTRICION, DEPORTE, ESCRITURA.

Runs on local CPU (0 EUR Modal cost) redirecting all HF/TMP paths onto D:
(`b3_6_micro_llm_distill/.tmp`).

Strict compliance:
- 100% Own / Apache-2.0 / MIT verified sources pinned to manifest revisions (AGENTS.md §5.8).
- Zero overlap (SHA-256 and 32-token Qwen4 windows = 480,552 forbidden windows) against:
    * gen_pack.jsonl (2,195 items incl. benchmark_v2, escritura, headqa_es, medmcqa, mmlu_prox_es, finqa, humaneval, mbpp)
    * holdout.jsonl (739 items)
    * eval_ids.npy (32 x 256)
- Zero reserved benchmark_v2 families (holdout.jsonl + reserved-families.json).
- ESCRITURA: strictly strips any exam/CoT headers (`Paso 1`, `Razonamiento paso a paso`)
  and rejects repetition > 0.025.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import pickle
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
OWN_PILOT_A = LADDER_DIR / "raw" / "own_synthetic_pilot_a.jsonl"
QWEN4_TOK_DIR = REPO_DIR / "b3_4_qwen4_9b_surgery" / "models" / "qwen4_35b_meta"
RESERVED_FAM_PATH = Path(r"d:\qwen\topology-moe-gateway\data\benchmark-v2\reserved-families.json")
OUT_DIR = BASE_DIR / "artifacts"

DOMAINS6 = ("CIENCIA", "LEGAL", "LONGEVIDAD", "NUTRICION", "DEPORTE", "ESCRITURA")
_WS_RE = re.compile(r"\s+")
LETTERS = "ABCDEFGHIJ"

PINNED_REVISIONS = {
    "CohereLabs/aya_dataset": ("apache-2.0", "f9ea04583f02a8f86404ff6c58bf75fe637df8a2"),
    "OpenAssistant/oasst2": ("apache-2.0", "179dd21fc55192153d94adb0e0ce8f69e222bf75"),
    "FreedomIntelligence/medical-o1-reasoning-SFT": ("apache-2.0", "fc2c9e8a37b38f38da6d449564a8c350b244aef4"),
    "open-r1/OpenR1-Math-220k": ("apache-2.0", "e4e141ec9dea9f8326f4d347be56105859b2bd68"),
    "HuggingFaceH4/ultrachat_200k": ("mit", "8049631c405ae6576f93f445c6b8166f76f5505a"),
    "euclaise/writingprompts": ("mit", "35f0aa359452ba8147b34d925684fccee26679cc"),
}


def norm_text(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", text)).strip().lower()


def sha256_norm(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def rep_rate_4gram(text: str) -> float:
    toks = text.lower().split()
    if len(toks) < 8:
        return 0.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return 1.0 - (len(set(grams)) / max(len(grams), 1))


def has_exam_or_cot_header(text: str) -> bool:
    t = text.strip()
    pats = (
        r"(?i)^\s*razonamiento paso a paso",
        r"(?i)^\s*paso\s*1\b",
        r"(?i)^\s*step\s*1\b",
        r"(?i)^\s*\*\*c[aá]lculo\*\*",
        r"(?i)^\s*\*\*razonamiento\*\*",
        r"(?i)<think>",
        r"(?i)</think>",
    )
    return any(re.search(p, t) for p in pats)


def looks_like_clean_spanish(text: str) -> bool:
    tl = f" {text.lower()} "
    es_hits = sum(tl.count(w) for w in (" de ", " la ", " el ", " en ", " que ", " los ", " por ", " para ", " un ", " una ", " del "))
    return es_hits >= 2 or any(c in text for c in "áéíóúñ¿¡ÁÉÍÓÚÑ")


def token_windows_from_ids(ids: list[int], n: int = 32) -> set[bytes]:
    if not ids:
        return set()
    raw = array("q", ids).tobytes()
    mv = memoryview(raw)
    step = 8
    if len(ids) < n:
        return {hashlib.blake2b(mv, digest_size=12).digest()}
    span = n * step
    return {
        hashlib.blake2b(mv[i * step : i * step + span], digest_size=12).digest()
        for i in range(len(ids) - n + 1)
    }


def load_or_build_forbidden_index(tok_q4) -> tuple[set[str], set[bytes], dict[str, int]]:
    pkl_path = TMP_DIR / "forbidden_q4.pkl"
    if pkl_path.is_file():
        with pkl_path.open("rb") as fh:
            forb = pickle.load(fh)
        if "sha" in forb and "win32" in forb and len(forb["win32"]) >= 450000:
            meta = {"loaded_from_pkl": True, "sha_count": len(forb["sha"]), "windows_total": len(forb["win32"])}
            return forb["sha"], forb["win32"], meta

    forb_sha: set[str] = set()
    forb_win: set[bytes] = set()
    counts = {"gen_pack_rows": 0, "holdout_rows": 0, "eval_ids_rows": 0, "windows_total": 0}

    def add_text(txt: str) -> None:
        if not txt:
            return
        forb_sha.add(sha256_norm(txt))
        ids = tok_q4(norm_text(txt), add_special_tokens=False)["input_ids"]
        forb_win.update(token_windows_from_ids(ids, 32))

    with open(GEN_PACK_PATH, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            counts["gen_pack_rows"] += 1
            add_text("\n".join(m["content"] for m in r.get("messages", [])))
            ex = r.get("extra", {}) or {}
            if ex.get("prompt"):
                add_text(str(ex["prompt"]))
            if ex.get("test"):
                add_text(str(ex["test"]))

    with open(HOLDOUT_PATH, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            counts["holdout_rows"] += 1
            add_text("\n".join(f"{m['role']}: {m['content']}" for m in r.get("messages", [])))
            add_text("\n".join(m["content"] for m in r.get("messages", [])))

    arr = np.load(EVAL_IDS_PATH)
    counts["eval_ids_rows"] = int(arr.shape[0])
    for row in arr:
        forb_win.update(token_windows_from_ids([int(x) for x in row.tolist()], 32))

    counts["windows_total"] = len(forb_win)
    with pkl_path.open("wb") as fh:
        pickle.dump({"sha": forb_sha, "win32": forb_win}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return forb_sha, forb_win, counts


# ---------------------------------------------------------------------------
# 1. Own clean data + multi-angle synth_docs prompts
# ---------------------------------------------------------------------------
def load_own_for_domain(domain: str, holdout_families: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    split_file = LADDER_DIR / "splits_own" / f"lora_train_{domain}.jsonl"
    if split_file.is_file():
        with open(split_file, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                ans = r["messages"][-1]["content"]
                if domain == "ESCRITURA":
                    if has_exam_or_cot_header(ans) or rep_rate_4gram(ans) > 0.025:
                        continue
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

    if domain != "ESCRITURA":  # synth_qa_clean on ESCRITURA uses "Paso 1:" exam scaffolding -> forbidden!
        with open(SYNTH_QA_CLEAN, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("domain") == domain:
                    ans = r["messages"][-1]["content"]
                    if "<think>" in ans or "</think>" in ans:
                        continue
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

    if OWN_PILOT_A.is_file() and domain != "ESCRITURA":
        with open(OWN_PILOT_A, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("domain") == domain and r.get("family") not in holdout_families:
                    ans = r["messages"][-1]["content"]
                    if "<think>" in ans or "</think>" in ans:
                        continue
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


def load_synth_doc_prompts(domain: str, max_per_doc: int = 3) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    es_angles = {
        "CIENCIA": [
            "Con base estrictamente en este texto, explica paso a paso el mecanismo físico, químico o biológico central descrito.",
            "Resume las relaciones cuantitativas o de causa y efecto clave del fragmento y qué predicen experimentalmente.",
            "Identifica un error frecuente de interpretación sobre este fenómeno y refútalo apoyándote en los datos del texto.",
        ],
        "LEGAL": [
            "Con base en este texto jurídico, identifica la regla aplicable, sus requisitos y las excepciones o límites principales.",
            "Analiza paso a paso las consecuencias prácticas de esta norma o doctrina para las partes contratantes o afectadas.",
            "Formula y responde una cuestión práctica de cumplimiento o calificación jurídica derivada estrictamente de este texto.",
        ],
        "LONGEVIDAD": [
            "Explica de forma concisa el mecanismo biológico o epidemiológico descrito y qué limita trasladarlo a pacientes reales.",
            "Distingue claramente entre biomarcador o asociación y desenlace clínico duro según la evidencia de este fragmento.",
            "Resume los criterios operativos, umbrales o sesgos metodológicos relevantes señalados en el texto.",
        ],
        "NUTRICION": [
            "Explica de forma práctica y rigurosa el mecanismo metabólico o nutricional descrito, indicando población y dosis o condiciones.",
            "Resume las implicaciones prácticas para la planificación dietética evitando mitos frecuentes sobre este nutriente.",
            "Analiza la interacción fisiológica o de biodisponibilidad descrita en el fragmento.",
        ],
        "DEPORTE": [
            "Explica de forma aplicada el mecanismo fisiológico o biomecánico del ejercicio descrito y su efecto en carga y adaptación.",
            "Extrae una pauta práctica de entrenamiento o prevención de lesiones fundamentada en este texto.",
            "Diferencia la respuesta aguda descrita de la adaptación crónica y señala qué errores de ejecución conviene evitar.",
        ],
        "ESCRITURA": [
            "Reescribe la idea principal del siguiente pasaje en un texto claro, fluido y directo para un lector no especialista (sin listas de pasos ni rótulos de examen).",
            "Redacta un resumen ejecutivo breve y elegante en dos párrafos conservando el tono y los datos esenciales del texto.",
            "Propón una versión alternativa de estilo periodístico sobrio para comunicar lo esencial de este texto.",
        ],
    }
    en_angles = {
        "CIENCIA": [
            "Based strictly on this scientific passage, explain the core physical, chemical, or biological mechanism concisely step by step.",
            "Identify the main cause-and-effect or quantitative relationship in the excerpt and explain what it predicts.",
        ],
        "LEGAL": [
            "Based on this legal text, identify the governing rule, key elements, exceptions, and practical obligations concisely.",
            "Analyze the allocation of risk and compliance duties implied by the legal principle in this excerpt.",
        ],
        "LONGEVIDAD": [
            "Concisely explain the biomedical or gerontological mechanism in this excerpt and distinguish biomarker evidence from clinical outcome.",
            "Summarize the clinical criteria or confounding biases highlighted in this passage.",
        ],
        "NUTRICION": [
            "Explain the nutritional or metabolic mechanism above in clear, evidence-based clinical terms (dosage, bioavailability, context).",
        ],
        "DEPORTE": [
            "Explain the exercise physiology or biomechanical principle above and give its practical coaching/rehab takeaway.",
        ],
        "ESCRITURA": [
            "Rewrite the core message of the passage below in crisp, natural prose for an executive audience (no step-by-step scaffolding).",
            "Summarize the essential narrative or argument of this text in two polished, engaging paragraphs.",
        ],
    }

    with open(SYNTH_DOCS, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("domain") != domain:
                continue
            txt = d["text"].strip()
            if "<think>" in txt or "</think>" in txt or len(txt) < 280:
                continue
            txt = txt[:2200]
            lang = d.get("lang", "es")
            prompts = es_angles[domain] if lang == "es" else en_angles[domain]
            for j, ang in enumerate(prompts[:max_per_doc]):
                prefix = "Fragmento de referencia:" if lang == "es" else "Reference passage:"
                out.append({
                    "id": f"synthdoc3:{domain.lower()}:{d['doc_id']}:v{j}",
                    "domain": domain,
                    "lang": lang,
                    "source": "own:synth_docs_multi",
                    "license": "own",
                    "revision": "local_b3_5",
                    "task_style": "doc_grounded_writing" if domain == "ESCRITURA" else "doc_grounded_qa",
                    "needs_teacher_gen": True,
                    "messages": [{"role": "user", "content": f"{prefix}\n{txt}\n\n{ang}"}],
                    "exact_gold": None,
                    "gold_kind": None,
                })
    return out


# ---------------------------------------------------------------------------
# 2. Deterministic Quantitative / Scenario MC Generators (disjoint from benchmark_v2)
# ---------------------------------------------------------------------------
def _make_mc(item_id: str, domain: str, task_style: str, q_body: str, correct: str, distractors: list[str], rng: random.Random, idx: int) -> dict[str, Any]:
    opts = [correct]
    for d in distractors:
        if d not in opts:
            opts.append(d)
    opts = opts[:6]
    if len(opts) < 4:
        return {}
    rng.shuffle(opts)
    gold_letter = LETTERS[opts.index(correct)]
    opts_block = "\n".join(f"{LETTERS[i]}) {t}" for i, t in enumerate(opts))
    instr = (
        "Responde únicamente con la letra de la opción correcta."
        if idx % 2 == 0
        else "Muestra los pasos breves y termina con únicamente la letra correcta en la última línea."
    )
    return {
        "id": item_id,
        "domain": domain,
        "lang": "es",
        "source": f"own:synth_es:{task_style}",
        "license": "own",
        "revision": "phase3_v1",
        "task_style": task_style,
        "needs_teacher_gen": True,
        "messages": [{"role": "user", "content": f"{instr}\n\n{q_body}\n{opts_block}"}],
        "exact_gold": gold_letter,
        "gold_kind": "mc",
    }


def generate_ciencia_es_mc(n_target: int = 660) -> list[dict[str, Any]]:
    """Quantitative physics, chemistry, thermodynamics, optics, kinetics ES MC (avoids reserved CIENCIA topics)."""
    rng = random.Random(20261219)
    out: list[dict[str, Any]] = []
    for idx in range(n_target):
        kind = idx % 8
        if kind == 0:  # Charles / Gay-Lussac gas law (Kelvin conversion trap!)
            v1 = round(rng.uniform(4.0, 30.0), 1)
            t1_c = rng.randint(10, 60)
            t2_c = rng.randint(110, 320)
            v2 = v1 * (t2_c + 273.15) / (t1_c + 273.15)
            v2_c_trap = v1 * t2_c / max(t1_c, 1)
            c = f"{v2:.2f} L"
            d = [f"{v2_c_trap:.2f} L", f"{v1 * (t1_c + 273.15) / (t2_c + 273.15):.2f} L", f"{v2 * 1.35:.2f} L", f"{v2 * 0.68:.2f} L", f"{v1 + (t2_c - t1_c)/20:.2f} L"]
            qb = f"Un gas ideal ocupa {v1} L a {t1_c} °C y presión constante. Si se calienta hasta {t2_c} °C, ¿cuál será su nuevo volumen?"
        elif kind == 1:  # Calorimetry equilibrium Tf (mixing two liquids/metals)
            m1 = rng.choice([200, 300, 500, 800])
            m2 = rng.choice([150, 250, 400, 600])
            t1 = rng.randint(80, 95)
            t2 = rng.randint(15, 25)
            c1 = rng.choice([0.095, 0.215, 0.11])  # metal cal/g·C
            c2 = 1.0  # water
            tf = (m1 * c1 * t1 + m2 * c2 * t2) / (m1 * c1 + m2 * c2)
            c = f"{tf:.2f} °C"
            d = [f"{0.5 * (t1 + t2):.2f} °C", f"{(m1*t1 + m2*t2)/(m1+m2):.2f} °C", f"{tf + 4.5:.2f} °C", f"{tf - 3.8:.2f} °C", f"{t2 + 0.5:.2f} °C"]
            qb = f"Se sumergen {m1} g de un metal (c = {c1} cal/g·°C) a {t1} °C en {m2} g de agua (c = 1,00 cal/g·°C) a {t2} °C sin pérdidas térmicas. ¿Cuál es la temperatura final de equilibrio?"
        elif kind == 2:  # First-order decay / remaining fraction after k half-lives or activity
            t_half = rng.choice([4.0, 6.0, 8.0, 12.0, 24.0])
            mult = rng.choice([2, 3, 4, 5])
            t_tot = t_half * mult
            n0 = round(rng.uniform(40.0, 320.0), 1)
            rem = n0 * (0.5 ** mult)
            c = f"{rem:.2f} mg"
            d = [f"{n0 / mult:.2f} mg", f"{n0 * (0.5 ** (mult - 1)):.2f} mg", f"{n0 * (0.5 ** (mult + 1)):.2f} mg", f"{rem * 1.4:.2f} mg", f"{n0 * math.exp(-mult):.2f} mg"]
            qb = f"Un isótopo tiene semivida t_(1/2) = {t_half:.0f} horas. Si inicialmente hay {n0} mg de muestra, ¿cuánta masa queda sin desintegrar tras {t_tot:.0f} horas?"
        elif kind == 3:  # Molarity dilution M1*V1 = M2*(V1+V2)
            m1 = round(rng.uniform(1.2, 6.0), 2)
            v1 = rng.choice([25, 50, 100, 150])
            v_add = rng.choice([100, 150, 200, 350])
            m2 = m1 * v1 / (v1 + v_add)
            c = f"{m2:.3f} M"
            d = [f"{m1 * v1 / v_add:.3f} M", f"{m1 * (v1 + v_add) / v1:.3f} M", f"{m2 * 1.5:.3f} M", f"{m2 * 0.5:.3f} M", f"{m1 / 2:.3f} M"]
            qb = f"Se toman {v1} mL de una disolución acuosa {m1} M de NaCl y se añaden {v_add} mL de agua destilada (volúmenes aditivos). ¿Cuál es la molaridad final?"
        elif kind == 4:  # Carnot heat engine efficiency eta = 1 - Tc/Th
            tc_c = rng.randint(20, 80)
            th_c = rng.randint(260, 620)
            eta = 1.0 - (tc_c + 273.15) / (th_c + 273.15)
            eta_trap = 1.0 - tc_c / th_c
            c = f"{eta * 100:.1f} %"
            d = [f"{eta_trap * 100:.1f} %", f"{(1 - eta) * 100:.1f} %", f"{min(99.0, eta * 100 + 12.0):.1f} %", f"{max(5.0, eta * 100 - 11.0):.1f} %", f"{50.0:.1f} %"]
            qb = f"Una máquina térmica reversible de Carnot opera entre un foco caliente a {th_c} °C y un foco frío a {tc_c} °C. ¿Cuál es su rendimiento térmico máximo?"
        elif kind == 5:  # Electrostatics Coulomb F ~ 1/r^2 or resistor power P = V^2/R
            v_volt = rng.choice([12, 24, 110, 220])
            r1 = rng.choice([10, 20, 40, 60])
            r2 = rng.choice([10, 20, 30, 40])
            p_ser = (v_volt ** 2) / (r1 + r2)
            p_par = (v_volt ** 2) * (1.0 / r1 + 1.0 / r2)
            c = f"{p_ser:.1f} W"
            d = [f"{p_par:.1f} W", f"{(v_volt ** 2) / r1:.1f} W", f"{v_volt / (r1 + r2):.1f} W", f"{p_ser * 2:.1f} W", f"{p_ser * 0.5:.1f} W"]
            qb = f"Dos resistencias de {r1} Ω y {r2} Ω se conectan en serie a una fuente ideal de {v_volt} V. ¿Cuál es la potencia eléctrica total disipada en el circuito?"
        elif kind == 6:  # Optics Snell law / apparent depth d_app = d_real / n
            d_real = round(rng.uniform(3.0, 18.0), 1)
            n_idx = rng.choice([1.33, 1.50, 1.60])
            d_app = d_real / n_idx
            c = f"{d_app:.2f} cm"
            d = [f"{d_real * n_idx:.2f} cm", f"{d_real * (n_idx - 1):.2f} cm", f"{d_real / (n_idx + 0.5):.2f} cm", f"{d_app * 1.4:.2f} cm", f"{d_real - d_app:.2f} cm"]
            qb = f"Un objeto está en el fondo de un recipiente con {d_real} cm de espesor de un medio transparente de índice de refracción n = {n_idx:.2f}. Visto en incidencia casi normal desde el aire (n = 1,00), ¿cuál es su profundidad aparente?"
        else:  # Kinetic energy / work-energy theorem
            m = rng.choice([2.0, 4.0, 5.0, 8.0, 10.0])
            v1 = rng.choice([2.0, 4.0, 6.0])
            v2 = v1 + rng.choice([4.0, 6.0, 8.0])
            w = 0.5 * m * (v2 ** 2 - v1 ** 2)
            c = f"{w:.0f} J"
            d = [f"{0.5 * m * ((v2 - v1) ** 2):.0f} J", f"{0.5 * m * (v2 ** 2):.0f} J", f"{m * (v2 - v1):.0f} J", f"{w * 2:.0f} J", f"{0.5 * m * (v1 ** 2):.0f} J"]
            qb = f"Un bloque de {m:.0f} kg aumenta su rapidez horizontal desde {v1:.0f} m/s hasta {v2:.0f} m/s. ¿Cuál es el trabajo neto realizado sobre el bloque?"
        item = _make_mc(f"ciensynth:es:{idx:04d}", "CIENCIA", "ciencia_quant_mc_es", qb, c, d, rng, idx)
        if item:
            out.append(item)
    return out


def generate_legal_es_mc(n_target: int = 340) -> list[dict[str, Any]]:
    """Spanish & EU doctrinal/statutory law + parametric legal calc MC (zero clones, disjoint from reserved_families)."""
    rng = random.Random(20261220)
    scenarios = [
        ("Conforme al artículo 1256 del Código Civil español, la validez y el cumplimiento de un contrato:", "No pueden dejarse al arbitrio de uno solo de los contratantes", ["Pueden quedar al arbitrio del acreedor si media pacto expreso", "Solo se limitan en contratos de adhesión con consumidores", "Dependen exclusivamente de la voluntad de quien ostenta posesión", "Son libres salvo en compraventa inmobiliaria", "Pueden delegarse unilateralmente en cualquier contrato mercantil"]),
        ("Según el artículo 6.3 del Código Civil, los actos contrarios a normas imperativas y prohibitivas son:", "Nulos de pleno derecho, salvo que la propia norma prevea un efecto distinto", ["Anulables a instancia de parte en el plazo de cuatro años", "Válidos mientras no los impugne el Ministerio Fiscal", "Rescindibles por lesión en más de la cuarta parte", "Eficaces inter partes si media buena fe contractual", "Convertibles automáticamente en obligaciones naturales"]),
        ("De acuerdo con el artículo 2.2 del Código Civil español, por la simple derogación de una ley:", "No recobran vigencia las leyes que esa ley derogada hubiera derogado previamente", ["Recobran vigencia automática las normas anteriores compatibles", "Se reactiva el Derecho supletorio reglamentario del periodo previo", "Quedan derogados también los contratos celebrados bajo su vigencia", "Renacen solo las leyes orgánicas sobre la misma materia", "Se aplica retroactivamente la norma más antigua del ramo"]),
        ("Según el artículo 6 de la Ley Orgánica del Poder Judicial (LOPJ), ante un reglamento contrario a una ley los jueces y tribunales deben:", "No aplicar ese reglamento por vulnerar el principio de jerarquía normativa", ["Aplicarlo y elevar consulta suspensiva al Consejo de Ministros", "Anularlo con efectos erga omnes desde el juzgado de primera instancia", "Aplicarlo si es posterior en el tiempo a la ley invocada", "Solicitar convalidación parlamentaria antes de dictar sentencia", "Prevalecer el reglamento especial sobre la ley general"]),
        ("El artículo 8 del Código Penal español ordena resolver el concurso aparente de normas aplicando sucesivamente:", "Especialidad, subsidiariedad, consunción y alternatividad (precepto más grave)", ["Alternatividad, especialidad, temporalidad y proporcionalidad", "Cronología, consunción, jerarquía y equidad", "Subsidiedad, alternatividad, analogía favorable y especialidad", "Consunción, especialidad, remisión civil y subsidiariedad", "Rango orgánico, fecha de entrada en vigor y lenidad"]),
        ("En el RGPD (artículo 12.3), el plazo general del responsable para responder a una solicitud de acceso o supresión es de:", "Un mes desde la recepción, prorrogable dos meses más en casos complejos o numerosos", ["Cinco días hábiles improrrogables", "Quince días naturales con silencio positivo", "Seis meses desde el cierre del ejercicio fiscal", "Setenta y dos horas al igual que las brechas de seguridad", "Tres meses sin posibilidad de prórroga"]),
        ("En la Ley de Sociedades de Capital (artículo 327), una Sociedad Anónima está obligada a reducir su capital social por pérdidas cuando:", "El patrimonio neto caiga por debajo de 2/3 del capital y transcurra un ejercicio sin recuperarse", ["Cualquier pérdida supere el 10 % de las reservas voluntarias en un trimestre", "El flujo de caja operativo sea negativo durante dos trimestres consecutivos", "El pasivo corriente supere al activo circulante al cierre anual", "El capital social baje de la mitad del volumen de facturación", "Exista morosidad comercial superior a 30 días en dos facturas"]),
        ("Según la Ley 7/1998 sobre Condiciones Generales de la Contratación (art. 8.1), son nulas de pleno derecho:", "Las condiciones generales que contradigan en perjuicio del adherente una norma imperativa o prohibitiva", ["Únicamente las cláusulas manuscritas sin doble firma notarial", "Todas las cláusulas redactadas por un empresario fuera del Registro Mercantil", "Solo las cláusulas económicas en contratos entre sociedades anónimas", "Las cláusulas pactadas individualmente si el precio supera el valor de mercado", "Las estipulaciones de fuero cuando ambas partes son comerciantes"]),
        ("Conforme al artículo 1964.2 del Código Civil tras la Ley 42/2015, el plazo general de prescripción de las acciones personales sin término especial es de:", "Cinco años desde que pueda exigirse el cumplimiento de la obligación", ["Quince años desde la firma del documento privado", "Un año contado desde la notificación notarial", "Diez años si intervienen sociedades mercantiles", "Veinte años como regla subsidiaria única", "Tres años desde el vencimiento fiscal"]),
        ("Conforme al Reglamento de IA de la UE (Reglamento 2024/1689, art. 2.1.c), sus obligaciones alcanzan a un proveedor establecido fuera de la UE cuando:", "El resultado (output) generado por el sistema de IA se utiliza dentro de la Unión", ["Únicamente si el entrenamiento tuvo lugar físicamente en servidores europeos", "Solo si supera los 50 millones de euros de facturación en Europa", "Cuando el proveedor contrata personal residente en territorio Schengen", "Solo si ofrece código abierto bajo licencia copyleft", "Nunca, salvo ratificación bilateral por tratado aduanero"]),
        ("En el Derecho de sociedades español (art. 322 LSC), una Sociedad Limitada NO puede reducir capital para restablecer el equilibrio por pérdidas mientras:", "Cuente con cualquier clase de reservas", ["Tenga préstamos participativos a corto plazo", "Su cifra de negocios crezca respecto al ejercicio anterior", "Disponga de reservas voluntarias que no excedan del 50 %", "El administrador único mantenga participaciones propias", "La reserva legal sea inferior al 5 % de los activos"]),
        ("En la Ley 3/2004 de lucha contra la morosidad (y STJUE C-585/20 BFF Finance Iberia), la indemnización fija mínima de 40 euros por costes de cobro se devenga:", "Por cada operación comercial o factura impagada a su vencimiento, aunque se reclamen juntas", ["Una única vez por procedimiento judicial independientemente del número de facturas", "Solo si la deuda total reclamada supera 3.000 euros", "Exclusivamente en contratos con consumidores finales", "Por cada requerimiento burofax enviado tras 90 días", "Únicamente cuando se pacta expresamente en el anexo de tarifas"]),
        ("Según la doctrina del TJUE (C-240/98 Océano Grupo Editorial), ante una cláusula abusiva en un contrato con consumidores el juez nacional:", "Tiene la facultad y el deber de apreciar su carácter abusivo de oficio si dispone de los elementos necesarios", ["Solo puede examinarla si el consumidor la alega en la contestación inicial", "Debe remitir cuestión prejudicial obligatoria al Tribunal Supremo antes de actuar", "Carece de competencia salvo denuncia previa de asociación de consumo", "Debe moderar el porcentaje de intereses manteniendo la validez de la cláusula", "Solo puede intervenir en fase de apelación civil"]),
        ("Para resolver una antinomia jurídica cuando coexisten normas de distinto nivel y alcance, los criterios clásicos operan por orden de:", "Jerarquía (rango superior prevalece), especialidad (ley especial sobre general) y cronología (posterior sobre anterior)", ["Cronología pura sobre jerarquía constitucional", "Equidad contractual sobre norma orgánica imperativa", "Especialidad reglamentaria frente a tratado de la Unión", "Costumbre mercantil frente a prohibición legal expresa", "Voluntad declarada en preámbulo frente al articulado dispositivo"]),
    ]
    out: list[dict[str, Any]] = []
    # Emit each static doctrinal question at most once
    for idx, (q_tpl, corr, dist) in enumerate(scenarios):
        dist_copy = list(dist)
        rng.shuffle(dist_copy)
        item = _make_mc(f"legalsynth:doc:{idx:04d}", "LEGAL", "legal_doctrine_mc_es", q_tpl, corr, dist_copy[:5], rng, idx)
        if item:
            out.append(item)

    # Parametric legal scenarios with unique numerical facts (zero template duplication)
    seen_p: set[str] = set()
    p_idx = 0
    while len(out) < n_target and p_idx < n_target * 3:
        kind = p_idx % 7
        p_idx += 1
        if kind == 0:  # CC Art. 808 legitima estricta (1/3) + libre disposicion (1/3)
            estate = rng.randint(120, 960) * 1000
            n_kids = rng.choice([2, 3, 4])
            share = round((estate / 3.0) / n_kids, 2)
            qb = f"En Derecho común español (art. 808 del Código Civil), un causante deja un caudal computable de {estate:,} EUR y {n_kids} hijos sin haber dispuesto de la mejora ni del tercio libre por igual (se pregunta únicamente la legítima estricta individual de cada hijo). ¿Qué cuantía mínima intocable corresponde a cada hijo en concepto de legítima estricta?"
            c = f"{share:,.2f} EUR"
            d = [f"{estate / (3 * (n_kids + 1)):,.2f} EUR", f"{(estate * 2 / 3) / n_kids:,.2f} EUR", f"{estate / n_kids:,.2f} EUR", f"{(estate / 2) / n_kids:,.2f} EUR", f"{share * 0.5:,.2f} EUR"]
        elif kind == 1:  # Art. 56 ET indemnizacion despido improcedente: 33 dias/ano
            sal_d = rng.randint(55, 165)
            years = rng.choice([2, 3, 4, 5, 6, 8, 10])
            ind = sal_d * 33 * years
            qb = f"Conforme al artículo 56.1 del Estatuto de los Trabajadores (contrato posterior a 2012), un trabajador con salario regulador de {sal_d} EUR/día y antigüedad exacta de {years} años completos sufre un despido declarado improcedente (sin alcanzar el tope de 24 mensualidades). ¿Cuál es la indemnización legal aplicable (33 días por año)?"
            c = f"{ind:,} EUR"
            d = [f"{sal_d * 20 * years:,} EUR", f"{sal_d * 45 * years:,} EUR", f"{sal_d * 12 * years:,} EUR", f"{ind + sal_d * 33:,} EUR", f"{int(ind * 0.6):,} EUR"]
        elif kind == 2:  # Art. 1454 CC arras penitenciales (doble del importe)
            arras = rng.randint(4, 38) * 1500
            precio = arras * rng.randint(8, 15)
            qb = f"En una compraventa inmobiliaria de {precio:,} EUR se pactan expresamente arras penitenciales del artículo 1454 del Código Civil por importe de {arras:,} EUR entregadas por el comprador. Si quien desiste unilateralmente es el vendedor, ¿qué suma total debe restituir al comprador?"
            c = f"{arras * 2:,} EUR"
            d = [f"{arras:,} EUR", f"{arras * 3:,} EUR", f"{precio // 10:,} EUR", f"{arras + precio // 20:,} EUR", f"{arras // 2:,} EUR"]
        elif kind == 3:  # Ley 3/2004 morosidad costes cobro 40 EUR por factura
            n_fac = rng.randint(3, 29)
            imp_fac = rng.randint(400, 2900)
            qb = f"Entre dos sociedades mercantiles resultan impagadas a su vencimiento {n_fac} facturas distintas de {imp_fac:,} EUR cada una y se acumulan en la misma reclamación conforme a la Ley 3/2004 y STJUE C-585/20. ¿Qué cantidad mínima fija en concepto de indemnización por costes de cobro (sin contar intereses ni gastos adicionales acreditados) se devenga automáticamente?"
            c = f"{n_fac * 40:,} EUR"
            d = ["40 EUR", f"{n_fac * 20:,} EUR", f"{int(round(n_fac * imp_fac * 0.05)):,} EUR", f"{n_fac * 100:,} EUR", "0 EUR salvo condena en costas"]
        elif kind == 4:  # Art. 201.2 LSC quórum / capital social SA segunda convocatoria 25% o reforzado 50%/25%
            cap = rng.randint(200, 1200) * 1000
            req_first = int(cap * 0.5)
            req_second = int(cap * 0.25)
            qb = f"Una Sociedad Anónima española tiene un capital suscrito con derecho a voto de {cap:,} EUR y los estatutos no elevan los quórum legales del artículo 194 de la LSC. Para que la Junta General quede válidamente constituida en primera y en segunda convocatoria a fin de acordar una modificación estatutaria, ¿qué capital mínimo con derecho a voto se exige respectivamente?"
            c = f"{req_first:,} EUR en primera y {req_second:,} EUR en segunda"
            d = [f"{req_second:,} EUR en primera y sin mínimo en segunda", f"{int(cap*0.75):,} EUR en primera y {req_first:,} EUR en segunda", f"{cap:,} EUR en primera y {req_first:,} EUR en segunda", f"{int(cap*0.1):,} EUR en primera y {int(cap*0.05):,} EUR en segunda", "Mayoría simple de asistentes en ambas convocatorias sin porcentaje de capital"]
        elif kind == 5:  # Art. 36.1.e LSC disolucion SA por patrimonio neto < 1/2 capital
            cap_sl = rng.randint(90, 900) * 1000
            umbral = cap_sl // 2
            qb = f"Una sociedad mercantil española presenta un capital social cifrado en {cap_sl:,} EUR. Según el artículo 363.1.e) de la Ley de Sociedades de Capital, salvo aumento o reducción suficiente o concurso, la sociedad incurre en causa legal de disolución por pérdidas cuando su patrimonio neto quede reducido por debajo de:"
            c = f"{umbral:,} EUR (la mitad del capital social)"
            d = [f"{cap_sl * 2 // 3:,} EUR (dos tercios del capital social)", f"{cap_sl // 3:,} EUR (un tercio del capital social)", f"{int(cap_sl * 0.25):,} EUR (una cuarta parte del capital)", f"{cap_sl:,} EUR (el total del capital escriturado)", f"{int(cap_sl * 0.1):,} EUR (el 10 % del capital)"]
        else:  # Art. 1968.2 CC vs Art. 1964 CC accion responsabilidad extracontractual (1 ano) vs contractual (5 anos)
            yr_event = rng.randint(2016, 2024)
            qb = f"El 10 de mayo de {yr_event}, un peatón sufre daños materiales y personales por culpa extracontractual de un tercero y tiene pleno conocimiento del daño y del responsable ese mismo día (sin interrupción de plazo y bajo Derecho común español, art. 1968.2.º CC). ¿En qué año prescribe la acción de responsabilidad civil extracontractual?"
            c = f"El 10 de mayo de {yr_event + 1} (plazo de 1 año)"
            d = [f"El 10 de mayo de {yr_event + 5} (plazo general de 5 años)", f"El 10 de mayo de {yr_event + 4} (plazo de 4 años)", f"El 10 de mayo de {yr_event + 3} (plazo de 3 años)", f"El 10 de mayo de {yr_event + 15} (plazo de 15 años)", "Imprescriptible mientras subsista el daño moral"]
        if qb in seen_p:
            continue
        seen_p.add(qb)
        d_copy = list(d)
        rng.shuffle(d_copy)
        item = _make_mc(f"legalsynth:par:{p_idx:04d}", "LEGAL", "legal_parametric_es", qb, c, d_copy[:5], rng, p_idx)
        if item:
            out.append(item)
    return out


def generate_longevidad_es_mc(n_target: int = 440) -> list[dict[str, Any]]:
    """Quantitative + clinical pharmacology/physiology/epidemiology ES MC (zero clones) matching HEAD-QA style cleanly."""
    rng = random.Random(20261221)
    out: list[dict[str, Any]] = []
    static_clin = [
        ("En el sistema GRADE para graduar la certeza de la evidencia médica, los estudios observacionales parten por defecto de un nivel:", "Bajo", ["Moderado", "Alto", "Muy bajo sin excepciones", "Igual que los ensayos aleatorizados si N > 10.000", "Indeterminado"]),
        ("El sesgo de tiempo inmortal (immortal time bias) al clasificar tiempo previo a la primera prescripción como expuesto produce:", "Un falso efecto protector que reduce artificialmente la tasa de eventos en el grupo tratado", ["Un desplazamiento exacto hacia el valor nulo (RR = 1)", "Un falso exceso de mortalidad atribuible al fármaco", "Pérdida exclusiva de potencia sin sesgo direccional", "Inversión de la razón de probabilidades en el grupo control solamente", "Equivalencia con el sesgo de recuerdo en casos y controles"]),
        ("Según los criterios GLIM de desnutrición (Cederholm et al., 2019), el umbral de IMC bajo en adultos de 70 años o más es:", "Menor de 22 kg/m² (frente a < 20 kg/m² en menores de 70 años)", ["Menor de 18,5 kg/m² en todas las edades", "Menor de 25 kg/m² por sarcopenia fisiológica", "Menor de 17 kg/m²", "Mayor de 24 kg/m² con pliegue reducido", "Exactamente igual en todas las décadas (< 20 kg/m²)"]),
        ("En el patrón circadiano de presión arterial en MAPA de 24 horas, cuando la presión nocturna supera a la diurna se denomina perfil:", "Riser o reverse dipper (asociado a mayor riesgo cardiovascular)", ["Dipper fisiológico", "Extreme dipper", "Bimodal ortostático", "Efecto de bata blanca inverso", "Hipotensor postprandial"]),
        ("En un marcador de senescencia celular, la actividad beta-galactosidasa asociada a senescencia (SA-β-gal) se detecta específicamente a:", "pH 6,0 (diferenciándola de la actividad lisosomal basal medida a pH 4,0)", ["pH 2,0 en medio gástrico", "pH 4,0 exclusivamente", "pH 7,8 alcalino", "pH 8,5 tras fijación térmica", "pH 3,2 mitocondrial"]),
        ("En farmacología, un fármaco administrado por vía intravenosa de eliminación de primer orden con semivida t_1/2 alcanza > 95 % del estado estacionario tras aproximadamente:", "4 a 5 semividas de eliminación", ["1 semivida completa", "2 semividas exactas", "10 a 12 semividas independientemente de la dosis de carga", "0,693 semividas", "24 horas en todo fármaco liposoluble"]),
        ("Entre los siguientes antihipertensivos, ¿cuál eleva los niveles de bradicinina (produciendo tos seca característica) al inhibir la enzima convertidora de angiotensina?", "Enalapril (IECA)", ["Losartán (ARA-II)", "Amlodipino (calcioantagonista)", "Furosemida (diurético de asa)", "Bisoprolol (betabloqueante)", "Hidroclorotiazida (tiazida)"]),
        ("El mecanismo hipolipemiante principal de las estatinas (p. ej. atorvastatina) consiste en:", "Inhibir competitivamente la HMG-CoA reductasa hepática aumentando la expresión de receptores LDL", ["Bloquear el transportador intestinal NPC1L1 exclusivamente", "Inhibir la lipoproteína lipasa endotelial", "Activar PPAR-alfa reduciendo síntesis de quilomicrones", "Degradar directamente el colesterol HDL circulante", "Secuestrar sales biliares sin absorción sistémica"]),
        ("Según la clasificación EWGSOP2 de sarcopenia en adultos mayores, el parámetro principal inicial para sospechar 'sarcopenia probable' es:", "Baja fuerza muscular (p. ej., prensión manual baja o prueba de levantarse de la silla 5 veces > 15 s)", ["Velocidad de la marcha lenta exclusivamente como primer escalón diagnóstico", "Índice de masa corporal inferior a 21 kg/m² aislado", "Nivel sérico de creatinquinasa por debajo de 40 U/L", "Disminución de densidad mineral ósea en cadera", "Presencia de edema maleolar vespertino"]),
        ("¿Qué parámetro define la hipótesis del 'exbebedor enfermo' (sick quitter hypothesis, Shaper 1988) en estudios observacionales de longevidad?", "El grupo de 'abstemios actuales' incluye exbebedores que dejaron el alcohol por enfermedad, inflando su mortalidad", ["Los bebedores moderados infra-notifican su ingesta metabólica basal", "El alcohol acelera el metabolismo hepático de las estatinas", "Los jóvenes abstemios presentan mayor mortalidad extrínseca accidental", "La mortalidad por accidentes oculta la mortalidad cardiovascular en cohortes cortas", "El etanol induce relojes epigenéticos más lentos en roedores"]),
    ]
    # Emit each static clinical question at most once
    for s_idx, (q_tpl, corr, dist) in enumerate(static_clin):
        dist_c = list(dist)
        rng.shuffle(dist_c)
        item = _make_mc(f"longesynth:doc:{s_idx:04d}", "LONGEVIDAD", "longevidad_clin_mc_es", q_tpl, corr, dist_c[:5], rng, s_idx)
        if item:
            out.append(item)

    seen_l: set[str] = set()
    for idx in range(n_target * 2):
        if len(out) >= n_target:
            break
        subk = idx % 7
        if subk == 0:  # NNT = 1 / ARR
            p_ctrl = round(rng.choice([0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.32]), 2)
            rra = round(rng.choice([0.02, 0.04, 0.05, 0.08, 0.10]), 2)
            if p_ctrl <= rra:
                continue
            p_trt = round(p_ctrl - rra, 2)
            nnt = int(round(1.0 / rra))
            c = f"NNT = {nnt}"
            rrr = int(round(100.0 * rra / p_ctrl))
            d = [f"NNT = {rrr}", f"NNT = {int(round(100 * rra))}", f"NNT = {nnt * 2}", f"NNT = {max(2, nnt // 2)}", f"NNT = {nnt + 10}"]
            qb = f"En un ensayo clínico aleatorizado, el grupo control sufrió el evento en un {int(round(p_ctrl*100))} % de los casos y el grupo tratado en un {int(round(p_trt*100))} %. ¿Cuál es el Número Necesario a Tratar (NNT)?"
        elif subk == 1:  # Mean Arterial Pressure MAP = DBP + (SBP - DBP)/3
            dbp = rng.randint(58, 95)
            pp = rng.choice([24, 30, 36, 42, 48, 54, 60, 66])
            sbp = dbp + pp
            map_v = dbp + pp // 3
            c = f"{map_v} mmHg"
            d = [f"{(sbp + dbp) // 2} mmHg", f"{sbp - pp // 3} mmHg", f"{map_v + 12} mmHg", f"{map_v - 10} mmHg", f"{pp} mmHg"]
            qb = f"Un paciente presenta presión arterial sistólica de {sbp} mmHg y diastólica de {dbp} mmHg. ¿Cuál es su presión arterial media (PAM ≈ PAD + 1/3·[PAS−PAD])?"
        elif subk == 2:  # Cardiac output GC = FC * VS
            fc = rng.randint(52, 104)
            vs = rng.choice([55, 60, 65, 70, 75, 80, 85])
            gc_l = (fc * vs) / 1000.0
            c = f"{gc_l:.2f} L/min"
            d = [f"{(fc + vs)/20:.2f} L/min", f"{gc_l * 1.5:.2f} L/min", f"{gc_l * 0.5:.2f} L/min", f"{fc / vs:.2f} L/min", f"{gc_l * 10:.2f} L/min"]
            qb = f"Si la frecuencia cardíaca en reposo es {fc} lpm y el volumen sistólico es {vs} mL por latido, ¿cuál es el gasto cardíaco?"
        elif subk == 3:  # Cockcroft-Gault男性 CrCl = ((140 - age)*wt) / (72 * Cr)
            age = rng.choice([50, 60, 65, 68, 70, 75, 80])
            wt = rng.choice([60, 68, 72, 76, 80, 84])
            cr = rng.choice([0.8, 1.0, 1.2, 1.5, 2.0])
            crcl = ((140 - age) * wt) / (72.0 * cr)
            c = f"{crcl:.1f} mL/min"
            d = [f"{crcl * 0.85:.1f} mL/min", f"{crcl * 1.4:.1f} mL/min", f"{crcl * 0.55:.1f} mL/min", f"{((140 - age) * wt) / cr:.1f} mL/min", f"{crcl + 18:.1f} mL/min"]
            qb = f"Un varón de {age} años que pesa {wt} kg presenta creatinina sérica de {cr:.1f} mg/dL. Mediante la fórmula de Cockcroft-Gault (sin factor femenino), ¿cuál es su aclaramiento de creatinina estimado?"
        elif subk == 4:  # Friedewald LDL = CT - HDL - TG/5
            hdl = rng.randint(35, 65)
            tg = rng.choice([100, 125, 150, 175, 200, 250])
            ct = rng.randint(170, 260)
            ldl = ct - hdl - (tg // 5)
            if ldl <= 30:
                continue
            c = f"{ldl} mg/dL"
            d = [f"{ct - hdl} mg/dL", f"{ct - hdl - tg // 2} mg/dL", f"{ldl + 25} mg/dL", f"{max(10, ldl - 20)} mg/dL", f"{ct + hdl - tg // 5} mg/dL"]
            qb = f"Un análisis lipídico en ayunas arroja colesterol total {ct} mg/dL, HDL {hdl} mg/dL y triglicéridos {tg} mg/dL. Usando la fórmula de Friedewald, ¿cuál es el colesterol LDL calculado?"
        elif subk == 5:  # Serum Anion Gap AG = Na - (Cl + HCO3)
            na = rng.randint(132, 146)
            cl = rng.randint(96, 108)
            hco3 = rng.randint(10, 24)
            ag = na - (cl + hco3)
            if ag < 4:
                continue
            c = f"{ag} mEq/L"
            d = [f"{na - cl + hco3} mEq/L", f"{ag + 10} mEq/L", f"{max(2, ag - 6)} mEq/L", f"{na + cl - hco3} mEq/L", f"{cl - hco3} mEq/L"]
            qb = f"En una gasometría e ionograma sérico: Na⁺ = {na} mEq/L, Cl⁻ = {cl} mEq/L y HCO₃⁻ = {hco3} mEq/L (sin corregir por potasio). ¿Cuál es el anión gap sérico?"
        else:  # Pharmacokinetics loading dose DL = Vd * Ctarget (IV bioavailability 100%)
            vd = rng.choice([20, 30, 40, 50, 60])
            ctarg = rng.choice([4, 8, 10, 12, 15, 20])
            dl = vd * ctarg
            c = f"{dl} mg"
            d = [f"{dl // 2} mg", f"{dl * 2} mg", f"{vd + ctarg} mg", f"{int(dl * 0.7)} mg", f"{dl // 4} mg"]
            qb = f"Un antimicrobiano de distribución monocompartimental tiene volumen de distribución Vd = {vd} L. Para alcanzar instantáneamente una concentración plasmática objetivo de {ctarg} mg/L por vía intravenosa (F = 1), ¿qué dosis de carga inicial en mg debe administrarse?"
        if qb in seen_l:
            continue
        seen_l.add(qb)
        d_copy = list(d)
        rng.shuffle(d_copy)
        item = _make_mc(f"longesynth:es:{idx:04d}", "LONGEVIDAD", "longevidad_clin_mc_es", qb, c, d_copy[:5], rng, idx)
        if item:
            out.append(item)
    return out


def generate_nutricion_applied(n_target: int = 500) -> list[dict[str, Any]]:
    """Applied quantitative nutrition & metabolism (ES+EN) excluding reserved families."""
    rng = random.Random(20261222)
    out: list[dict[str, Any]] = []
    for idx in range(n_target):
        kind = idx % 5
        if kind == 0:  # Macro + EU fiber 2 kcal/g energy calculation
            g_prot = rng.randint(15, 45)
            g_cho = rng.randint(30, 80)
            g_fat = rng.randint(8, 30)
            g_fib = rng.randint(4, 18)
            kcal = 4 * g_prot + 4 * g_cho + 9 * g_fat + 2 * g_fib
            lang = "es" if idx % 3 != 2 else "en"
            q = (
                f"Una porción aporta {g_prot} g de proteína, {g_cho} g de carbohidratos disponibles, {g_fat} g de grasa y {g_fib} g de fibra alimentaria (2 kcal/g según Anexo XIV del Reg. UE 1169/2011). Calcula el aporte calórico total paso a paso y el porcentaje calórico procedente de proteínas."
                if lang == "es"
                else f"A serving contains {g_prot} g protein, {g_cho} g available carbohydrates, {g_fat} g fat, and {g_fib} g dietary fiber (2 kcal/g under EU Reg 1169/2011). Step by step, compute total kcal and protein % of energy ({kcal} kcal expected check)."
            )
            if lang == "en":
                q = f"A serving contains {g_prot} g protein, {g_cho} g available carbohydrates, {g_fat} g fat, and {g_fib} g dietary fiber (at 2 kcal/g for fiber). Step by step, compute total kcal and protein percentage of energy."
            g_kind = "numeric" if lang == "es" and idx % 2 == 0 else None
            gold = str(kcal) if g_kind else None
            if g_kind:
                q += "\nResponde en 2-3 pasos breves y escribe solo el número total de kcal en la última línea."
        elif kind == 1:  # Iron bioavailability / calcium / vitamin C case
            lang = "es" if idx % 4 != 3 else "en"
            q = (
                "Un paciente con ferritina sérica baja toma su suplemento o comida rica en hierro no hemo (lentejas y espinacas) junto con un vaso de leche entera y té negro. Explica fisiológicamente por qué la absorción se reduce y qué modificaciones alimentarias concretas (vitamina C, separación de calcio/polifenoles y DCYTB) la optimizan."
                if lang == "es"
                else "A patient with low ferritin consumes a non-heme iron meal alongside milk and black tea. Explain the intestinal mechanisms reducing non-heme iron uptake (calcium competition, polyphenols, phytates, DCYTB reduction) and give practical meal-timing changes."
            )
            g_kind, gold = None, None
        elif kind == 2:  # Protein distribution / muscle-full MPS threshold
            w_kg = rng.choice([55, 65, 75, 85, 95])
            lang = "es" if idx % 4 != 3 else "en"
            q = (
                f"Una persona de {w_kg} kg que entrena fuerza consume 1,8 g/kg/día de proteína repartidos en un desayuno mínimo de 8 g y una cena masiva de 85 g. Analiza esta distribución a la luz del umbral de leucina y el fenómeno 'muscle-full' de la síntesis proteica muscular (MPS) y propón un reparto diario cuantificado."
                if lang == "es"
                else f"A {w_kg} kg strength-trained adult eats 1.8 g/kg/day protein, heavily skewed toward an 8 g breakfast and an 85 g dinner. Analyze this pattern via the leucine trigger and the 'muscle-full' MPS refractory window and propose an optimized daily distribution."
            )
            g_kind, gold = None, None
        elif kind == 3:  # DFE folate conversion (1.7 factor)
            fa_ug = rng.choice([100, 200, 300, 400])
            food_ug = rng.choice([80, 120, 160])
            dfe = round(food_ug + 1.7 * fa_ug, 1)
            q = (
                f"Un menú diario aporta {food_ug} µg de folato natural de alimentos y {fa_ug} µg de ácido fólico añadido en alimentos enriquecidos (factor de biodisponibilidad 1,7 µg DFE/µg con comida). Calcula el total de Equivalentes Dietéticos de Folato (DFE) en µg en 2 pasos y escribe solo el número final en la última línea."
            )
            lang = "es"
            g_kind, gold = "numeric", str(int(dfe) if dfe == int(dfe) else dfe)
        else:  # Glycemic index vs glycemic load calculation
            gi = rng.choice([45, 55, 70, 75])
            cho_g = rng.choice([20, 30, 40, 50])
            gl = (gi * cho_g) / 100.0
            q = (
                f"Un alimento tiene un índice glucémico de {gi} y una ración aporta {cho_g} g de hidratos de carbono disponibles. Calcula su carga glucémica (CG = IG × g / 100) y clasifícala como baja (<10), media (11-19) o alta (>=20)."
            )
            lang, g_kind, gold = "es", None, None
        out.append({
            "id": f"nutrisynth:{lang}:{idx:04d}",
            "domain": "NUTRICION",
            "lang": lang,
            "source": "own:synth_nutricion_v1",
            "license": "own",
            "revision": "phase3_v1",
            "task_style": "nutricion_applied",
            "needs_teacher_gen": True,
            "messages": [{"role": "user", "content": q}],
            "exact_gold": gold,
            "gold_kind": g_kind,
        })
    return out


def generate_deporte_applied(n_target: int = 500) -> list[dict[str, Any]]:
    """Exercise physiology, biomechanics, load & energy availability (ES+EN) excluding reserved families."""
    rng = random.Random(20261223)
    out: list[dict[str, Any]] = []
    for idx in range(n_target):
        kind = idx % 5
        if kind == 0:  # Energy Availability EA = (EI - EEE)/FFM (RED-S < 30 threshold)
            ffm = rng.choice([42, 48, 54, 62])
            ei = rng.choice([1800, 2000, 2200, 2400])
            eee = rng.choice([450, 600, 750, 900])
            ea = round((ei - eee) / ffm, 1)
            q = (
                f"Una deportista con masa libre de grasa (FFM) de {ffm} kg ingiere {ei} kcal/día y presenta un gasto energético de ejercicio (EEE) de {eee} kcal/día. Calcula paso a paso su Disponibilidad Energética (EA = [Ingesta − EEE] / FFM) en kcal/kg FFM/día y valora si entra en riesgo de RED-S (< 30 kcal/kg FFM/día)."
            )
            lang = "es"
        elif kind == 1:  # Epley 1RM estimation & moderate velocity power load (40-60% NSCA 2019)
            w = rng.choice([60, 80, 100, 120])
            reps = rng.choice([4, 5, 6, 8, 10])
            orm = round(w * (1.0 + reps / 30.0), 1)
            lang = "es" if idx % 3 != 2 else "en"
            q = (
                f"Un levantador completa {reps} repeticiones técnicas con {w} kg. Estima su 1RM mediante la fórmula de Epley (1RM = peso × [1 + reps/30]) y calcula el rango de carga del 40–60 % 1RM recomendado por la NSCA para entrenar potencia a máxima velocidad concéntrica."
                if lang == "es"
                else f"A lifter completes {reps} technical reps with {w} kg. Estimate 1RM via Epley (weight * (1 + reps/30)) and compute the 40-60% 1RM load range recommended by the NSCA for high-velocity power training."
            )
        elif kind == 2:  # Joint moment / lever arm torque tau = F * d_perp
            m_load = rng.choice([15, 20, 25, 30])
            d1 = round(rng.uniform(0.25, 0.35), 2)
            d2 = round(d1 + rng.uniform(0.15, 0.25), 2)
            q = (
                f"Al sostener una carga externa de {m_load} kg (g ≈ 9,81 m/s²), el brazo de momento externo respecto a la articulación lumbar aumenta de {d1} m a {d2} m por inclinación del tronco. Calcula la variación en el torque externo (N·m) y explica por qué los músculos erectores espinales (brazo de palanca ~0,05 m) sufren una sobrecarga compresiva desproporcionada."
            )
            lang = "es"
        elif kind == 3:  # Sweating / body-mass hydration during endurance
            w_pre = rng.choice([68.0, 72.0, 76.0, 80.0])
            pct_loss = rng.choice([1.2, 2.5, 3.2])
            w_post = round(w_pre * (1.0 - pct_loss / 100.0), 2)
            q = (
                f"Un corredor pesa {w_pre} kg antes de una prueba de 2 horas y {w_post} kg al terminar tras beber 0,6 L durante la carrera (sin orinar). Explica si existe hipohidratación significativa (% de masa corporal perdida), diferencia hipohidratación de deshidratación dinámica y calcula la reposición líquida aproximada."
            )
            lang = "es"
        else:  # Periodization / VT1-VT2 / MLSS vs cardiovascular drift
            lang = "es" if idx % 3 != 2 else "en"
            q = (
                "Durante una sesión continua de ciclismo a potencia fija durante 75 minutos en ambiente cálido, la frecuencia cardíaca sube de 144 a 162 lpm aunque la potencia externa no cambia. Explica el mecanismo fisiológico de la deriva cardiovascular (volumen sistólico frente a gasto cardíaco) y por qué usar solo la frecuencia cardíaca en ese tramo sobreestima la intensidad metabólica."
                if lang == "es"
                else "During 75 minutes of constant-power cycling in warm conditions, heart rate rises from 144 to 162 bpm while power output stays constant. Explain the physiology of cardiovascular drift (stroke volume vs cardiac output) and how it impacts training zone monitoring."
            )
        out.append({
            "id": f"deportesynth:{lang}:{idx:04d}",
            "domain": "DEPORTE",
            "lang": lang,
            "source": "own:synth_deporte_v1",
            "license": "own",
            "revision": "phase3_v1",
            "task_style": "deporte_applied",
            "needs_teacher_gen": True,
            "messages": [{"role": "user", "content": q}],
            "exact_gold": None,
            "gold_kind": None,
        })
    return out


def generate_escritura_clean(n_target: int = 240) -> list[dict[str, Any]]:
    """Clean diverse ES+EN creative/editorial writing prompts (zero CoT/exam headers, zero overlap)."""
    out: list[dict[str, Any]] = []
    themes_es = [
        ("carta comercial", "una clínica veterinaria que explica a un cliente la reprogramación de su cita por una urgencia quirúrgica"),
        ("ensayo breve", "el valor del silencio en las ciudades modernas frente a la hiperconexión constante"),
        ("crónica narrativa", "la última guardia nocturna de un farero antes de automatizar la torre"),
        ("comunicado interno", "la transición de una empresa de logística hacia jornadas flexibles sin reuniones los viernes"),
        ("ficha editorial", "una reseña sobria de 180 palabras sobre una novela de ciencia ficción ambientada en un océano helado"),
        ("diálogo dramático", "una breve escena entre dos arquitectas que descubren una grieta estructural antes de la inauguración"),
        ("texto en lenguaje claro", "la explicación sencilla para personas mayores sobre cómo activar la verificación en dos pasos sin tecnicismos"),
        ("relato corto", "un relojero de provincia que hereda un cronómetro que adelanta exactamente dos minutos los días de tormenta"),
        ("contraste de estilo", "el descubrimiento de una nueva especie de luciérnaga subterránea: primero como nota periodística sobria (60 palabras) y luego como entrada poética"),
        ("revisión estilística", "mejora y concisión de un borrador farragoso y burocrático para convertirlo en un correo cordial y claro de tres párrafos"),
    ]
    constraints = [
        "Escribe con prosa natural, ritmo variado y lenguaje concreto.",
        "Mantén un tono sobrio, preciso y directo evitando clichés y adjetivos vacíos.",
        "Cuida la musicalidad de las frases y la transición entre párrafos sin emplear listas ni encabezados mecánicos.",
    ]
    for idx in range(n_target):
        kind, subj = themes_es[idx % len(themes_es)]
        cons = constraints[idx % len(constraints)]
        q = f"Redacta un {kind} en español sobre {subj}. {cons}"
        out.append({
            "id": f"escsynth:es:{idx:04d}",
            "domain": "ESCRITURA",
            "lang": "es",
            "source": "own:synth_escritura_v1",
            "license": "own",
            "revision": "phase3_v1",
            "task_style": "escritura_clean",
            "needs_teacher_gen": True,
            "messages": [{"role": "user", "content": q}],
            "exact_gold": None,
            "gold_kind": None,
        })
    return out


# ---------------------------------------------------------------------------
# 3. Permissive HF Dataset Harvesters (Apache-2.0 / MIT only)
# ---------------------------------------------------------------------------
_TOPIC_RULES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "CIENCIA": (
        ("physics", "chemistry", "biology", "molecule", "enzyme", "thermodynamic", "quantum", "gravity", "optics", "reaction", "atom", "photon", "entropy", "física", "química", "biología", "enzima", "termodinámica", "átomo", "gravedad", "reacción", "evolución", "genética", "célula", "molécula", "astrofísica", "ecología"),
        ("python", "javascript", "sql", "html", "css", "leetcode", "react", "typescript", "recipe", "poem", "sonnet", "story about"),
    ),
    "LEGAL": (
        ("law", "legal", "contract", "statute", "liability", "tort", "negligence", "copyright", "patent", "gdpr", "privacy", "regulation", "compliance", "court", "jurisdiction", "constitutional", "criminal", "civil code", "derecho", "ley", "contrato", "jurídic", "tribunal", "rgpd", "licencia", "normativa", "responsabilidad civil", "mercantil", "laboral", "despido", "sociedad limitada", "constitución", "delito"),
        ("python code", "javascript", "theorem", "molecule", "workout", "protein shake"),
    ),
    "LONGEVIDAD": (
        ("aging", "longevity", "senescence", "telomere", "autophagy", "mitochondri", "clinical", "patient", "diagnosis", "pharmacology", "blood pressure", "hypertension", "cholesterol", "diabetes", "dementia", "cardiovascular", "envejecimiento", "longevidad", "senescencia", "autofagia", "fármaco", "presión arterial", "paciente", "clínico", "diagnóstico", "mortalidad", "epidemiología", "vacuna", "sueño", "corazón"),
        ("javascript", "kubernetes", "sql", "poem"),
    ),
    "NUTRICION": (
        ("nutrition", "diet", "calorie", "protein", "carbohydrate", "lipid", "vitamin", "mineral", "insulin", "glucose", "microbiome", "fiber", "fasting", "metabolism", "nutrición", "dieta", "calorías", "proteína", "carbohidrato", "vitamina", "glucosa", "insulina", "microbiota", "fibra", "ayuno", "metabolismo", "hierro", "calcio", "grasas", "alimentación"),
        ("javascript", "kubernetes", "theorem", "statute"),
    ),
    "DEPORTE": (
        ("exercise", "workout", "training", "strength", "hypertrophy", "endurance", "vo2", "lactate", "muscle", "tendon", "ligament", "running", "cycling", "swimming", "biomechanics", "rehabilitation", "ejercicio", "entrenamiento", "fuerza", "hipertrofia", "resistencia", "lactato", "músculo", "tendón", "ligamento", "biomecánica", "deporte", "atleta", "carreras", "fisioterapia"),
        ("javascript", "kubernetes", "sql query", "statute"),
    ),
}

_EXCLUDED_RESERVED_TERMS = (
    "valor predictivo positivo", "hardy-weinberg", "rgpd) o no (false)", "artículo 9 del rgpd",
    "silencio administrativo", "desistimiento en venta", "apob frente", "sdma",
    "sodio a sal", "sodio_g", "sal_g", "almidón resistente", "síndrome de realimentación",
    "celiaquía", "conmoción", "femoropatelar", "valgo dinámico", "cómputo métrico",
    "dequeísmo", "laísmo", "error 500", "transacción fallida",
)


_STRONG_SINGLE: dict[str, tuple[str, ...]] = {
    "CIENCIA": (
        "thermodynamics", "quantum mechanics", "organic chemistry", "molecular biology", "electromagnetism",
        "astrophysics", "photosynthesis", "periodic table", "covalent bond", "enzyme kinetics",
        "cellular respiration", "ohm's law", "newton's law", "ideal gas law", "chemical equilibrium",
        "termodinámica", "mecánica cuántica", "química orgánica", "biología molecular", "electromagnetismo",
        "astrofísica", "fotosíntesis", "física nuclear", "enlace covalente", "genética molecular",
    ),
    "LEGAL": (
        "breach of contract", "tort law", "fiduciary duty", "statute of limitations", "intellectual property",
        "patent infringement", "constitutional law", "criminal law", "civil law", "arbitration clause",
        "legal liability", "due process", "jurisdiction", "plaintiff", "defendant", "gdpr", "rgpd",
        "derecho civil", "derecho penal", "derecho mercantil", "derecho administrativo", "código civil",
        "código penal", "responsabilidad civil", "tribunal constitucional", "jurisprudencia", "demanda judicial",
        "ley orgánica", "contrato mercantil", "despido improcedente", "sociedad limitada", "propiedad intelectual",
    ),
    "LONGEVIDAD": (
        "epidemiology", "pharmacology", "clinical trial", "hypertension", "cardiovascular",
        "pharmacokinetics", "insulin resistance", "autophagy", "senescence", "longevity",
        "farmacología", "ensayo clínico", "hipertensión", "cardiovascular", "envejecimiento",
    ),
}


def classify_domain_from_text(txt: str) -> str | None:
    tl = txt.lower()
    if any(term in tl for term in _EXCLUDED_RESERVED_TERMS):
        return None
    best_dom = None
    best_score = 0
    for dom, (pos, neg) in _TOPIC_RULES.items():
        if any(n in tl for n in neg):
            continue
        score = sum(1 for p in pos if re.search(rf"\b{re.escape(p)}", tl))
        if dom in _STRONG_SINGLE and any(re.search(rf"\b{re.escape(sp)}", tl) for sp in _STRONG_SINGLE[dom]):
            score += 2
        if score > best_score and score >= 2:
            best_score = score
            best_dom = dom
    return best_dom


def harvest_hf_pools(quotas: dict[str, int]) -> dict[str, list[dict[str, Any]]]:
    """Stream HF Apache-2.0 / MIT datasets once each and bucket cleanly into target domains."""
    buckets: dict[str, list[dict[str, Any]]] = {d: [] for d in DOMAINS6}

    def add_cand(dom: str, item: dict[str, Any]) -> None:
        if len(buckets[dom]) < quotas[dom]:
            buckets[dom].append(item)

    # 1) CohereLabs/aya_dataset (Apache-2.0, native Spanish) -> ESCRITURA + topical domains
    lic, rev = PINNED_REVISIONS["CohereLabs/aya_dataset"]
    aya = load_dataset("CohereLabs/aya_dataset", split="train", streaming=True, revision=rev)
    writing_kws_es = ("escribe", "redacta", "resume", "carta", "correo", "historia", "poema", "relato", "ensayo", "reescribe", "corrige", "titular", "artículo", "diálogo", "metáfora", "novela", "cuento", "explica con sencillez", "mensaje", "comunicado")
    code_neg = ("python", "c++", "java", "html", "sql", "código", "programa", "algoritmo", "función en")
    for idx, r in enumerate(aya):
        if r.get("language_code") != "spa":
            continue
        q = str(r.get("inputs", "")).strip()
        a = str(r.get("targets", "")).strip()
        if len(q) < 25 or len(q) > 1200 or len(a) < 30 or len(a) > 2200:
            continue
        ql = q.lower()
        if any(c in ql for c in code_neg) or any(e in ql for e in _EXCLUDED_RESERVED_TERMS):
            continue
        dom = classify_domain_from_text(q)
        if dom and dom in buckets:
            add_cand(dom, {
                "id": f"aya:es:{idx:05d}",
                "domain": dom,
                "lang": "es",
                "source": "CohereLabs/aya_dataset",
                "license": lic,
                "revision": rev,
                "task_style": "aya_es_qa",
                "needs_teacher_gen": True,  # Let Qwen4-35B produce crisp structured domain answer!
                "messages": [{"role": "user", "content": q}],
                "exact_gold": None,
                "gold_kind": None,
            })
        elif any(w in ql for w in writing_kws_es) and not has_exam_or_cot_header(a) and rep_rate_4gram(a) <= 0.025:
            add_cand("ESCRITURA", {
                "id": f"aya:esc:es:{idx:05d}",
                "domain": "ESCRITURA",
                "lang": "es",
                "source": "CohereLabs/aya_dataset",
                "license": lic,
                "revision": rev,
                "task_style": "aya_es_writing",
                "needs_teacher_gen": True,  # Consistent crisp teacher prose without template drift!
                "messages": [{"role": "user", "content": q}],
                "exact_gold": None,
                "gold_kind": None,
            })

    # 2) OpenAssistant/oasst2 (Apache-2.0, ES + EN root prompts ranked best)
    lic, rev = PINNED_REVISIONS["OpenAssistant/oasst2"]
    oa = load_dataset("OpenAssistant/oasst2", split="train", streaming=True, revision=rev)
    es_write_kws = ("escribe", "redacta", "resume", "cuento", "poema", "carta", "correo", "historia", "ensayo", "reescribe", "sintetiza", "write ", "rewrite ", "summarize ", "essay ", "story ", "email ", "poem ", "letter ")
    for idx, r in enumerate(oa):
        if r.get("role") != "prompter" or r.get("parent_id") is not None or r.get("deleted"):
            continue
        lang = str(r.get("lang", ""))
        if lang not in ("es", "en"):
            continue
        q = str(r.get("text", "")).strip()
        if len(q) < 30 or len(q) > 1300:
            continue
        ql = q.lower()
        if any(c in ql for c in ("python", "javascript", "c++", "html", "sql", "regex", "react", "typescript", "bash", "linux command", "leetcode")):
            continue
        if any(e in ql for e in _EXCLUDED_RESERVED_TERMS):
            continue
        dom = classify_domain_from_text(q)
        if dom and dom in buckets:
            add_cand(dom, {
                "id": f"oasst2:{lang}:{idx:06d}",
                "domain": dom,
                "lang": lang,
                "source": "OpenAssistant/oasst2",
                "license": lic,
                "revision": rev,
                "task_style": "oasst2_topical",
                "needs_teacher_gen": True,
                "messages": [{"role": "user", "content": q}],
                "exact_gold": None,
                "gold_kind": None,
            })
        elif any(w in ql for w in es_write_kws):
            add_cand("ESCRITURA", {
                "id": f"oasst2:esc:{lang}:{idx:06d}",
                "domain": "ESCRITURA",
                "lang": lang,
                "source": "OpenAssistant/oasst2",
                "license": lic,
                "revision": rev,
                "task_style": "oasst2_writing",
                "needs_teacher_gen": True,
                "messages": [{"role": "user", "content": q}],
                "exact_gold": None,
                "gold_kind": None,
            })

    # 3) open-r1/OpenR1-Math-220k (Apache-2.0) -> CIENCIA quantitative reasoning (EN)
    lic, rev = PINNED_REVISIONS["open-r1/OpenR1-Math-220k"]
    m_ds = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True, revision=rev)
    math_added = 0
    for idx, r in enumerate(m_ds):
        if idx > 16000 or math_added >= 720 or len(buckets["CIENCIA"]) >= quotas["CIENCIA"]:
            break
        q = str(r.get("problem", "")).strip()
        ans = str(r.get("answer", "")).strip()
        if len(q) < 40 or len(q) > 900 or not ans or len(ans) > 30:
            continue
        if any(e in q.lower() for e in _EXCLUDED_RESERVED_TERMS):
            continue
        # Validate whether exact numeric gold or open reasoning
        try:
            float(ans.replace(",", ""))
            gkind, egold = "numeric", ans.replace(",", "")
            prompt = f"{q}\nShow 2-4 concise calculation steps first, then put only the final number on the last line."
        except ValueError:
            gkind, egold = None, None
            prompt = f"{q}\nSolve concisely in 2-5 clear mathematical steps."
        add_cand("CIENCIA", {
            "id": f"openr1math:en:{idx:05d}",
            "domain": "CIENCIA",
            "lang": "en",
            "source": "open-r1/OpenR1-Math-220k",
            "license": lic,
            "revision": rev,
            "task_style": "openr1_quant",
            "needs_teacher_gen": True,
            "messages": [{"role": "user", "content": prompt}],
            "exact_gold": egold,
            "gold_kind": gkind,
        })
        math_added += 1

    # 4) FreedomIntelligence/medical-o1-reasoning-SFT (Apache-2.0, en) -> LONGEVIDAD, NUTRICION, DEPORTE
    lic, rev = PINNED_REVISIONS["FreedomIntelligence/medical-o1-reasoning-SFT"]
    med = load_dataset("FreedomIntelligence/medical-o1-reasoning-SFT", "en", split="train", streaming=True, revision=rev)
    nut_kw = ("nutrition", "vitamin", "mineral", "diet", "folate", "iron", "calcium", "glucose", "insulin", "obesity", "malnutrition", "fiber", "lipid", "electrolyte", "sodium", "potassium", "zinc", "b12")
    dep_kw = ("exercise", "muscle", "tendon", "ligament", "fracture", "knee", "shoulder", "sport", "aerobic", "athlet", "sprain", "rehabilitation", "oxygen uptake", "cartilage")
    for idx, r in enumerate(med):
        if idx > 15000:
            break
        if all(len(buckets[d]) >= quotas[d] for d in ("LONGEVIDAD", "NUTRICION", "DEPORTE")):
            break
        q = str(r.get("Question", "")).strip()
        if len(q) < 40 or len(q) > 1200 or any(e in q.lower() for e in _EXCLUDED_RESERVED_TERMS):
            continue
        ql = q.lower()
        if any(k in ql for k in nut_kw) and len(buckets["NUTRICION"]) < quotas["NUTRICION"]:
            add_cand("NUTRICION", {
                "id": f"medo1:nut:{idx:05d}",
                "domain": "NUTRICION",
                "lang": "en",
                "source": "FreedomIntelligence/medical-o1-reasoning-SFT",
                "license": lic,
                "revision": rev,
                "task_style": "med_o1_concise",
                "needs_teacher_gen": True,
                "messages": [{"role": "user", "content": q}],
                "exact_gold": None,
                "gold_kind": None,
            })
        elif any(k in ql for k in dep_kw) and len(buckets["DEPORTE"]) < quotas["DEPORTE"]:
            add_cand("DEPORTE", {
                "id": f"medo1:dep:{idx:05d}",
                "domain": "DEPORTE",
                "lang": "en",
                "source": "FreedomIntelligence/medical-o1-reasoning-SFT",
                "license": lic,
                "revision": rev,
                "task_style": "med_o1_concise",
                "needs_teacher_gen": True,
                "messages": [{"role": "user", "content": q}],
                "exact_gold": None,
                "gold_kind": None,
            })
        elif len(buckets["LONGEVIDAD"]) < quotas["LONGEVIDAD"]:
            add_cand("LONGEVIDAD", {
                "id": f"medo1:lon:{idx:05d}",
                "domain": "LONGEVIDAD",
                "lang": "en",
                "source": "FreedomIntelligence/medical-o1-reasoning-SFT",
                "license": lic,
                "revision": rev,
                "task_style": "med_o1_concise",
                "needs_teacher_gen": True,
                "messages": [{"role": "user", "content": q}],
                "exact_gold": None,
                "gold_kind": None,
            })

    # 5) euclaise/writingprompts (MIT) -> ESCRITURA (creative English prose without CoT headers)
    lic, rev = PINNED_REVISIONS["euclaise/writingprompts"]
    wp = load_dataset("euclaise/writingprompts", split="train", streaming=True, revision=rev)
    for idx, r in enumerate(wp):
        if idx > 2000 or len(buckets["ESCRITURA"]) >= quotas["ESCRITURA"]:
            break
        pr = str(r.get("prompt", "")).strip()
        pr = re.sub(r"^\[\s*WP\s*\]\s*", "", pr, flags=re.I).strip()
        if len(pr) < 30 or len(pr) > 500 or "trump" in pr.lower() or "nsfw" in pr.lower():
            continue
        add_cand("ESCRITURA", {
            "id": f"writingprompts:en:{idx:05d}",
            "domain": "ESCRITURA",
            "lang": "en",
            "source": "euclaise/writingprompts",
            "license": lic,
            "revision": rev,
            "task_style": "creative_story_en",
            "needs_teacher_gen": True,
            "messages": [{"role": "user", "content": f"Write a gripping, concise short story (~180-280 words) based on this premise:\n{pr}"}],
            "exact_gold": None,
            "gold_kind": None,
        })

    # 6) HuggingFaceH4/ultrachat_200k (MIT, train_sft) to top up any remaining LEGAL / CIENCIA / NUTRICION / DEPORTE / LONGEVIDAD / ESCRITURA
    lic, rev = PINNED_REVISIONS["HuggingFaceH4/ultrachat_200k"]
    uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True, revision=rev)
    uc_write_kws = ("write ", "rewrite ", "draft ", "summarize ", "edit ", "proofread", "story", "poem", "letter", "email", "speech", "headline", "dialogue", "paragraph")
    for idx, r in enumerate(uc):
        if idx > 120000:
            break
        if all(len(buckets[d]) >= quotas[d] for d in DOMAINS6):
            break
        msgs = r.get("messages") or []
        if not msgs or msgs[0].get("role") != "user":
            continue
        q = str(msgs[0].get("content", "")).strip()
        if len(q) < 40 or len(q) > 1200 or any(e in q.lower() for e in _EXCLUDED_RESERVED_TERMS):
            continue
        ql = q.lower()
        if any(c in ql for c in ("python", "javascript", "c++", "java", "sql", "html", "css", "php", "ruby", "regex")):
            continue
        dom = classify_domain_from_text(q)
        if dom and len(buckets[dom]) < quotas[dom]:
            add_cand(dom, {
                "id": f"ultrachat:en:{idx:06d}",
                "domain": dom,
                "lang": "en",
                "source": "HuggingFaceH4/ultrachat_200k",
                "license": lic,
                "revision": rev,
                "task_style": "ultrachat_topical",
                "needs_teacher_gen": True,
                "messages": [{"role": "user", "content": q}],
                "exact_gold": None,
                "gold_kind": None,
            })
        elif any(w in ql for w in uc_write_kws) and len(buckets["ESCRITURA"]) < quotas["ESCRITURA"]:
            add_cand("ESCRITURA", {
                "id": f"ultrachat:esc:en:{idx:06d}",
                "domain": "ESCRITURA",
                "lang": "en",
                "source": "HuggingFaceH4/ultrachat_200k",
                "license": lic,
                "revision": rev,
                "task_style": "ultrachat_writing",
                "needs_teacher_gen": True,
                "messages": [{"role": "user", "content": q}],
                "exact_gold": None,
                "gold_kind": None,
            })

    return buckets


def filter_and_audit(
    domain: str,
    candidates: list[dict[str, Any]],
    forb_sha: set[str],
    forb_win: set[bytes],
    seen_global_prompt_sha: set[str],
    tok_q4,
    target_max: int = 2100,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    dropped = collections.Counter()

    for r in candidates:
        if len(kept) >= target_max:
            break
        if not r or not r.get("messages"):
            continue
        prompt_t = "\n".join(f"{m['role']}: {m['content']}" for m in r["messages"] if m["role"] != "assistant")
        stem_t = re.sub(r"(?:\n[A-J]\)\s+[^\n]+)+(?:\n(?:Responde|Answer)[^\n]*)?$", "", prompt_t).strip()
        full_t = "\n".join(f"{m['role']}: {m['content']}" for m in r["messages"])
        sh_prompt = sha256_norm(prompt_t)
        sh_stem = sha256_norm(stem_t)
        sh_full = sha256_norm(full_t)

        if sh_full in forb_sha or sh_prompt in forb_sha or sh_stem in forb_sha:
            dropped["forb_sha"] += 1
            continue
        if sh_prompt in seen_global_prompt_sha or sh_stem in seen_global_prompt_sha:
            dropped["dup_prompt"] += 1
            continue
        if "<think>" in full_t or "</think>" in full_t:
            dropped["inline_think_tag"] += 1
            continue
        if domain == "ESCRITURA" and not r.get("needs_teacher_gen", True):
            ans = r["messages"][-1]["content"]
            if has_exam_or_cot_header(ans) or rep_rate_4gram(ans) > 0.025:
                dropped["escritura_style_or_rep"] += 1
                continue

        ids = tok_q4(norm_text(full_t), add_special_tokens=False)["input_ids"]
        if len(ids) > 1500:
            dropped["too_long_gt_1500_tok"] += 1
            continue
        if token_windows_from_ids(ids, 32) & forb_win:
            dropped["shared_32tok_window"] += 1
            continue

        seen_global_prompt_sha.add(sh_prompt)
        seen_global_prompt_sha.add(sh_stem)
        r["sha256_prompt"] = sh_prompt
        r["q4_tokens_est"] = len(ids)
        kept.append(r)

    post_sha_hits = 0
    post_win_hits = 0
    for r in kept:
        full_t = "\n".join(f"{m['role']}: {m['content']}" for m in r["messages"])
        prompt_t = "\n".join(f"{m['role']}: {m['content']}" for m in r["messages"] if m["role"] != "assistant")
        if sha256_norm(full_t) in forb_sha or sha256_norm(prompt_t) in forb_sha:
            post_sha_hits += 1
        ids = tok_q4(norm_text(full_t), add_special_tokens=False)["input_ids"]
        if token_windows_from_ids(ids, 32) & forb_win:
            post_win_hits += 1

    assert post_sha_hits == 0 and post_win_hits == 0, f"{domain} leak detected! sha={post_sha_hits}, win={post_win_hits}"

    stats = {
        "domain": domain,
        "kept_total": len(kept),
        "needs_teacher_gen": sum(1 for r in kept if r["needs_teacher_gen"]),
        "already_answered": sum(1 for r in kept if not r["needs_teacher_gen"]),
        "dropped_reasons": dict(dropped),
        "by_lang": dict(collections.Counter(r["lang"] for r in kept)),
        "by_license": dict(collections.Counter(r["license"] for r in kept)),
        "by_source": dict(collections.Counter(r["source"] for r in kept)),
        "by_task_style": dict(collections.Counter(r["task_style"] for r in kept)),
        "post_audit_sha_hits": post_sha_hits,
        "post_audit_qwen4_32tok_window_hits": post_win_hits,
    }
    return kept, stats


def _interleave_bilingual(items: list[dict[str, Any]], es_ratio: float = 0.68, seed: int = 1234) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    own_es = [r for r in items if not r.get("needs_teacher_gen", True) and r.get("lang") == "es"]
    gen_es = [r for r in items if r.get("needs_teacher_gen", True) and r.get("lang") == "es"]
    en_all = [r for r in items if r.get("lang") != "es"]
    rng.shuffle(gen_es)
    rng.shuffle(en_all)
    es_pool = own_es + gen_es
    # Interleave to enforce bilingual balance up to target_max
    merged = []
    i_es, i_en = 0, 0
    while i_es < len(es_pool) or i_en < len(en_all):
        want_es = (len(merged) == 0) or ((sum(1 for x in merged if x.get("lang") == "es") / len(merged)) < es_ratio)
        if want_es and i_es < len(es_pool):
            merged.append(es_pool[i_es])
            i_es += 1
        elif i_en < len(en_all):
            merged.append(en_all[i_en])
            i_en += 1
        elif i_es < len(es_pool):
            merged.append(es_pool[i_es])
            i_es += 1
        else:
            break
    return merged


def main() -> int:
    t0 = time.perf_counter()
    print("[0/4] Loading Qwen4 tokenizer & forbidden 32-tok index...", flush=True)
    tok_q4 = AutoTokenizer.from_pretrained(str(QWEN4_TOK_DIR), trust_remote_code=True)
    forb_sha, forb_win, forb_counts = load_or_build_forbidden_index(tok_q4)
    print(f"[1/4] Forbidden index ready: {forb_counts}", flush=True)

    holdout_families = set()
    with open(HOLDOUT_PATH, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                fam = json.loads(line).get("family")
                if fam:
                    holdout_families.add(fam)

    # Quotas for streaming HF pools per domain (headroom before dedup/contam filtering)
    hf_quotas = {
        "CIENCIA": 1550,
        "LEGAL": 1350,
        "LONGEVIDAD": 1500,
        "NUTRICION": 1150,
        "DEPORTE": 1100,
        "ESCRITURA": 1650,
    }
    print("[2/4] Harvesting Apache-2.0 / MIT pools from HF...", flush=True)
    hf_buckets = harvest_hf_pools(hf_quotas)
    for d in DOMAINS6:
        print(f"  HF harvested {d}: {len(hf_buckets[d])}", flush=True)

    generators = {
        "CIENCIA": generate_ciencia_es_mc(400),
        "LEGAL": generate_legal_es_mc(380),
        "LONGEVIDAD": generate_longevidad_es_mc(440),
        "NUTRICION": generate_nutricion_applied(560),
        "DEPORTE": generate_deporte_applied(560),
        "ESCRITURA": generate_escritura_clean(340),
    }
    es_ratios = {
        "CIENCIA": 0.62,
        "LEGAL": 0.72,
        "LONGEVIDAD": 0.68,
        "NUTRICION": 0.72,
        "DEPORTE": 0.72,
        "ESCRITURA": 0.65,
    }

    seen_global_prompt_sha: set[str] = set()
    report: dict[str, Any] = {
        "schema": "b3_6.phase3_data_report.v1",
        "forbidden_index": forb_counts,
        "pinned_hf_revisions": {k: {"license": lic, "revision": rev} for k, (lic, rev) in PINNED_REVISIONS.items()},
        "domains": {},
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for idx_d, dom in enumerate(DOMAINS6):
        cands: list[dict[str, Any]] = []
        cands.extend(load_own_for_domain(dom, holdout_families))
        cands.extend(load_synth_doc_prompts(dom, max_per_doc=3))
        cands.extend(generators[dom])
        cands.extend(hf_buckets[dom])
        ordered = _interleave_bilingual(cands, es_ratio=es_ratios[dom], seed=1234 + idx_d)

        kept, stats = filter_and_audit(
            dom, ordered, forb_sha, forb_win, seen_global_prompt_sha, tok_q4, target_max=2100
        )
        out_path = OUT_DIR / f"phase3_raw_{dom.lower()}.jsonl"
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        report["domains"][dom] = stats
        print(
            f"[3/4] {dom}: raw_cands={len(cands)} kept={stats['kept_total']} "
            f"(gen={stats['needs_teacher_gen']}, own={stats['already_answered']}, "
            f"lang={stats['by_lang']}, hits=0)",
            flush=True,
        )

    report["build_wall_s"] = round(time.perf_counter() - t0, 2)
    rep_path = OUT_DIR / "phase3_data_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[4/4] Saved {rep_path} in {report['build_wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
