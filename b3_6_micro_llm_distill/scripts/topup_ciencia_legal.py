#!/usr/bin/env python3
"""Targeted, zero-leak incremental top-up for CIENCIA (~1980) and LEGAL (~1920) without re-scraping other domains."""
from __future__ import annotations

import collections
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import build_phase3_corpus as bpc  # noqa: E402


def generate_ciencia_es_extra(n_target: int = 160) -> list[dict[str, Any]]:
    """Brand-new ES chemistry/physics/bio formulas (pH, stoichiometry, parallel R, Coulomb, osmotic)."""
    rng = random.Random(20261224)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx in range(n_target * 2):
        if len(out) >= n_target:
            break
        kind = idx % 5
        if kind == 0:  # pH of strong acid/base (aqueous 25 C)
            exp = rng.choice([1, 2, 3, 4, 5])
            coeff = rng.choice([1.0, 2.0, 2.5, 4.0, 5.0])
            h_conc = coeff * (10.0 ** (-exp))
            ph = -math.log10(h_conc)
            c = f"pH = {ph:.2f}"
            d = [
                f"pH = {14.0 - ph:.2f}",
                f"pH = {float(exp):.2f}",
                f"pH = {ph + 1.5:.2f}",
                f"pH = {max(0.1, ph - 1.2):.2f}",
                f"pH = {2.0 * ph:.2f}",
            ]
            qb = f"Una disolución acuosa de HCl fuerte a 25 °C presenta [H⁺] = {coeff} × 10^(-{exp}) M. ¿Cuál es su pH aproximado?"
        elif kind == 1:  # Stoichiometry moles & mass m = n * M
            n_mol = round(rng.uniform(0.25, 3.5), 2)
            subst, mm = rng.choice([("CaCO₃", 100.1), ("NaOH", 40.0), ("H₂SO₄", 98.1), ("KCl", 74.55), ("C₆H₁₂O₆", 180.16)])
            mass = n_mol * mm
            c = f"{mass:.1f} g"
            d = [f"{mm / n_mol:.1f} g", f"{mass * 2:.1f} g", f"{mass * 0.5:.1f} g", f"{mm + n_mol:.1f} g", f"{mass + 25:.1f} g"]
            qb = f"Se requieren {n_mol} moles puros de {subst} (masa molar M ≈ {mm} g/mol) para una síntesis de laboratorio. ¿Qué masa exacta debe pesarse en balanza?"
        elif kind == 2:  # Two resistors in parallel R_eq = R1*R2/(R1+R2)
            r1, r2 = rng.choice([(12, 12), (10, 40), (15, 30), (20, 60), (24, 24), (30, 60), (40, 40), (12, 24), (18, 36), (10, 15), (20, 30), (12, 36)])
            r_eq = (r1 * r2) / (r1 + r2)
            c = f"{r_eq:.1f} Ω"
            d = [f"{r1 + r2:.1f} Ω", f"{0.5 * (r1 + r2):.1f} Ω", f"{r_eq * 2:.1f} Ω", f"{abs(r1 - r2) or 5:.1f} Ω", f"{(r1 * r2):.1f} Ω"]
            qb = f"Dos resistencias ideales de {r1} Ω y {r2} Ω se conectan en paralelo entre los bornes A y B. ¿Cuál es la resistencia equivalente del conjunto?"
        elif kind == 3:  # Boyle-Mariotte isothermal P1*V1 = P2*V2
            p1 = rng.choice([1.0, 1.2, 1.5, 2.0, 2.5, 3.0])
            v1 = rng.choice([4.0, 6.0, 8.0, 10.0, 12.0])
            v2 = rng.choice([2.0, 3.0, 5.0, 16.0, 20.0])
            if v2 == v1:
                continue
            p2 = (p1 * v1) / v2
            c = f"{p2:.2f} atm"
            d = [f"{p1 * v2 / v1:.2f} atm", f"{p1 * (v1 + v2) / v1:.2f} atm", f"{p2 * 2:.2f} atm", f"{p2 * 0.5:.2f} atm", f"{p1 + abs(v2 - v1) * 0.1:.2f} atm"]
            qb = f"A temperatura constante (ley de Boyle-Mariotte), {v1} L de un gas ideal a {p1} atm se llevan a un volumen final de {v2} L. ¿Cuál será la presión final?"
        else:  # Osmolarity NaCl / CaCl2 complete dissociation i * M
            salt, i_fac = rng.choice([("NaCl", 2), ("CaCl₂", 3), ("K₂SO₄", 3), ("MgCl₂", 3), ("glucosa", 1)])
            molar = round(rng.uniform(0.10, 0.85), 2)
            osm = molar * i_fac
            c = f"{osm:.2f} Osm/L"
            d = [f"{molar:.2f} Osm/L", f"{molar * (i_fac + 1):.2f} Osm/L", f"{molar / max(i_fac, 1):.2f} Osm/L", f"{osm * 2:.2f} Osm/L", f"{round(osm + 0.5, 2):.2f} Osm/L"]
            qb = f"Suponiendo disociación ideal completa de {salt} en agua (factor de van 't Hoff i = {i_fac}), ¿cuál es la osmolaridad teórica de una disolución {molar:.2f} M?"
        if qb in seen:
            continue
        seen.add(qb)
        dc = list(d)
        rng.shuffle(dc)
        item = bpc._make_mc(f"ciensynth:ex:{idx:04d}", "CIENCIA", "ciencia_quant_mc_es", qb, c, dc[:5], rng, idx)
        if item:
            out.append(item)
    return out


def generate_legal_es_extra(n_target: int = 310) -> list[dict[str, Any]]:
    """Brand-new ES applied/parametric statutory & doctrinal scenarios (disjoint from all 36 reserved terms)."""
    rng = random.Random(20261225)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx in range(n_target * 3):
        if len(out) >= n_target:
            break
        kind = idx % 7
        if kind == 0:  # Art. 274 LSC reserva legal 10% beneficio hasta 20% capital
            cap = rng.randint(10, 120) * 10000
            ben = rng.randint(15, 95) * 1000
            dot_min = int(round(ben * 0.10))
            tope_res = int(round(cap * 0.20))
            qb = (
                f"Conforme al artículo 274 de la Ley de Sociedades de Capital, una sociedad con capital social de {cap:,} EUR "
                f"(sin reserva legal dotada aún) obtiene un beneficio líquido de {ben:,} EUR en el ejercicio. "
                f"¿Qué cifra mínima debe destinar este año a la reserva legal (10 % del beneficio) y qué importe total acumulará esa reserva legal obligatoria (20 % del capital)?"
            )
            c = f"{dot_min:,} EUR este año hasta alcanzar {tope_res:,} EUR"
            d = [
                f"{int(ben * 0.20):,} EUR este año hasta alcanzar {int(cap * 0.10):,} EUR",
                f"{int(ben * 0.05):,} EUR este año hasta alcanzar {int(cap * 0.50):,} EUR",
                f"{int(ben * 0.10):,} EUR este año sin tope legal respecto al capital",
                f"{int(ben * 0.30):,} EUR este año hasta alcanzar {cap:,} EUR",
                "0 EUR porque la reserva legal es facultativa en sociedades limitadas",
            ]
        elif kind == 1:  # Art. 53 ET despido objetivo 20 dias/ano tope 12 mensualidades
            sal_d = rng.randint(50, 150)
            yrs = rng.choice([2, 3, 4, 5, 6, 7, 9])
            ind_obj = sal_d * 20 * yrs
            qb = (
                f"En un despido procedente por causas económicas u objetivas al amparo del artículo 53.1.b) del Estatuto de los Trabajadores, "
                f"un empleado con {yrs} años de antigüedad y salario regulador de {sal_d} EUR/día (por debajo del tope de 12 mensualidades) "
                f"tiene derecho a percibir una indemnización legal equivalente a (20 días por año):"
            )
            c = f"{ind_obj:,} EUR"
            d = [
                f"{sal_d * 33 * yrs:,} EUR",
                f"{sal_d * 12 * yrs:,} EUR",
                f"{sal_d * 45 * yrs:,} EUR",
                f"{int(ind_obj * 0.5):,} EUR",
                "0 EUR salvo declaración previa de improcedencia",
            ]
        elif kind == 2:  # Art. 1524 CC retracto legal de comuneros/colindantes (9 dias)
            precio_finca = rng.randint(45, 320) * 1000
            tipo = rng.choice(["comunero copropietario", "propietario de finca rústica colindante inferior a 1 hectárea"])
            qb = (
                f"Un tercero adquiere por compra una cuota/parcela de {precio_finca:,} EUR e inscribe la transmisión en el Registro de la Propiedad. "
                f"Según el artículo 1524 del Código Civil español, ¿de qué plazo de caducidad dispone el {tipo} para ejercitar la acción de retracto legal "
                f"contado desde la inscripción (o desde que tuvo conocimiento completo si fue anterior)?"
            )
            c = "Nueve días naturales"
            d = [
                "Treinta días hábiles",
                "Un mes desde la escritura pública",
                "Quince días naturales",
                "Cuatro años como acción rescisoria general",
                "Un año conforme al artículo 1968 del Código Civil",
            ]
        elif kind == 3:  # Art. 122 LPACAP (Ley 39/2015) recurso de alzada contra acto expreso: 1 mes
            organo = rng.choice(["Dirección General de Industria", "Agencia Tributaria autonómica", "Subsecretaría ministerial", "Consejería de Medio Ambiente", "Secretaría General Técnica"])
            dia_not = rng.randint(3, 24)
            qb = (
                f"La {organo} dicta resolución expresa desfavorable que NO agota la vía administrativa, notificada válidamente al interesado el día {dia_not} de marzo. "
                f"Conforme al artículo 122.1 de la Ley 39/2015 (LPACAP), ¿qué plazo general tiene el interesado para interponer recurso administrativo de alzada?"
            )
            c = "Un mes desde el día siguiente a la notificación"
            d = [
                "Diez días hábiles contados desde la fecha del acto",
                "Dos meses al igual que el recurso contencioso-administrativo frente a silencio",
                "Tres meses en todo caso ante cualquier órgano sin superior",
                "Quince días naturales improrrogables",
                "Cuatro años mediante revisión de oficio obligatoria",
            ]
        elif kind == 4:  # Art. 90-91 LIVA calculo base y cuota (IVA general 21% o reducido 10%)
            base = rng.randint(5, 80) * 500
            rate = rng.choice([21, 10])
            cuota = int(round(base * rate / 100.0))
            total = base + cuota
            qb = (
                f"En una operación sujeta y no exenta al IVA español cuya base imponible asciende a {base:,} EUR y tributa al tipo del {rate} % "
                f"(arts. 90-91 LIVA), ¿cuál es la cuota devengada de IVA y el total factura repercutible al destinatario?"
            )
            c = f"Cuota {cuota:,} EUR y total {total:,} EUR"
            d = [
                f"Cuota {int(round(base * 0.04)):,} EUR y total {base + int(round(base * 0.04)):,} EUR",
                f"Cuota {cuota * 2:,} EUR y total {base + cuota * 2:,} EUR",
                f"Cuota {int(round(base - base / (1 + rate / 100.0))):,} EUR y total {base:,} EUR",
                f"Cuota {int(round(base * 0.15)):,} EUR y total {base + int(round(base * 0.15)):,} EUR",
                f"Exenta por inversión automática en toda operación mayor de 1.000 EUR",
            ]
        elif kind == 5:  # Art. 33 RGPD notificacion brecha de seguridad a AEPD (72 horas)
            incidente = rng.choice([
                "cifrado ransomware con exfiltración de datos de clientes",
                "envío erróneo de listado de nóminas por correo externo",
                "acceso ilegítimo a base de datos de historiales de facturación",
                "pérdida de soporte portátil sin cifrar con datos identificativos",
            ])
            qb = (
                f"Un responsable del tratamiento sufre un {incidente} que entraña riesgo para los derechos y libertades de los interesados. "
                f"De acuerdo con el artículo 33.1 del RGPD, ¿en qué plazo máximo debe notificar la brecha de seguridad a la autoridad de control competente (AEPD)?"
            )
            c = "Sin dilación indebida y, de ser posible, a más tardar en 72 horas desde que tuvo constancia"
            d = [
                "En un mes prorrogable otros dos meses por complejidad",
                "En el plazo de diez días hábiles administrativos",
                "Únicamente al cierre anual en la memoria de auditoría interna",
                "En veinticuatro horas improrrogables con sanción automática pasada la hora 25",
                "Solo si lo solicitan previamente al menos diez afectados",
            ]
        else:  # Art. 26 LPI (Ley de Propiedad Intelectual) 70 anos post mortem
            yr_death = rng.randint(1992, 2018)
            yr_pub_domain = yr_death + 71
            qb = (
                f"Un autor español de obra literaria fallece en noviembre de {yr_death} (régimen ordinario del art. 26 del TRLPI). "
                f"Dado que el plazo general de los derechos de explotación dura toda su vida y 70 años tras su muerte computados desde el 1 de enero del año siguiente, "
                f"¿en qué año pasa dicha obra al dominio público en España?"
            )
            c = f"El 1 de enero de {yr_pub_domain}"
            d = [
                f"El 1 de enero de {yr_death + 50}",
                f"El 1 de enero de {yr_death + 25}",
                f"El 1 de enero de {yr_death + 80}",
                f"El mismo día de noviembre de {yr_death + 70}",
                f"El 1 de enero de {yr_death + 10}",
            ]
        if qb in seen:
            continue
        seen.add(qb)
        dc = list(d)
        rng.shuffle(dc)
        item = bpc._make_mc(f"legalsynth:ex:{idx:04d}", "LEGAL", "legal_parametric_es", qb, c, dc[:5], rng, idx)
        if item:
            out.append(item)
    return out


def harvest_remaining_ultrachat(start_idx: int = 120001, max_sci: int = 200, max_leg: int = 260) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lic, rev = bpc.PINNED_REVISIONS["HuggingFaceH4/ultrachat_200k"]
    uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True, revision=rev)
    sci, leg = [], []
    for idx, r in enumerate(uc):
        if idx < start_idx:
            continue
        if len(sci) >= max_sci and len(leg) >= max_leg:
            break
        msgs = r.get("messages") or []
        if not msgs or msgs[0].get("role") != "user":
            continue
        q = str(msgs[0].get("content", "")).strip()
        if len(q) < 40 or len(q) > 1200 or any(e in q.lower() for e in bpc._EXCLUDED_RESERVED_TERMS):
            continue
        ql = q.lower()
        if any(c in ql for c in ("python", "javascript", "c++", "java", "sql", "html", "css", "php", "ruby", "regex")):
            continue
        dom = bpc.classify_domain_from_text(q)
        if dom == "CIENCIA" and len(sci) < max_sci:
            sci.append({
                "id": f"ultrachat2:sci:{idx:06d}", "domain": "CIENCIA", "lang": "en",
                "source": "HuggingFaceH4/ultrachat_200k", "license": lic, "revision": rev,
                "task_style": "ultrachat_topical", "needs_teacher_gen": True,
                "messages": [{"role": "user", "content": q}], "exact_gold": None, "gold_kind": None,
            })
        elif dom == "LEGAL" and len(leg) < max_leg:
            leg.append({
                "id": f"ultrachat2:leg:{idx:06d}", "domain": "LEGAL", "lang": "en",
                "source": "HuggingFaceH4/ultrachat_200k", "license": lic, "revision": rev,
                "task_style": "ultrachat_topical", "needs_teacher_gen": True,
                "messages": [{"role": "user", "content": q}], "exact_gold": None, "gold_kind": None,
            })
    return sci, leg


def harvest_extra_openr1(skip_first: int = 16001, max_keep: int = 160) -> list[dict[str, Any]]:
    lic, rev = bpc.PINNED_REVISIONS["open-r1/OpenR1-Math-220k"]
    ds = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True, revision=rev)
    out = []
    for idx, r in enumerate(ds):
        if idx < skip_first:
            continue
        if len(out) >= max_keep or idx > skip_first + 8000:
            break
        q = str(r.get("problem", "")).strip()
        ans = str(r.get("answer", "")).strip()
        if len(q) < 40 or len(q) > 900 or not ans or len(ans) > 30:
            continue
        if any(e in q.lower() for e in bpc._EXCLUDED_RESERVED_TERMS):
            continue
        try:
            float(ans.replace(",", ""))
            gkind, egold = "numeric", ans.replace(",", "")
            prompt = f"{q}\nShow 2-4 concise calculation steps first, then put only the final number on the last line."
        except ValueError:
            gkind, egold = None, None
            prompt = f"{q}\nSolve concisely in 2-5 clear mathematical steps."
        out.append({
            "id": f"openr1math2:en:{idx:06d}", "domain": "CIENCIA", "lang": "en",
            "source": "open-r1/OpenR1-Math-220k", "license": lic, "revision": rev,
            "task_style": "openr1_quant", "needs_teacher_gen": True,
            "messages": [{"role": "user", "content": prompt}], "exact_gold": egold, "gold_kind": gkind,
        })
    return out


def main() -> int:
    t0 = time.perf_counter()
    tok_q4 = AutoTokenizer.from_pretrained(str(bpc.QWEN4_TOK_DIR), trust_remote_code=True)
    forb_sha, forb_win, _ = bpc.load_or_build_forbidden_index(tok_q4)

    # Rebuild seen prompts from the OTHER 4 untouched domains so global dedup stays airtight
    seen_global: set[str] = set()
    for dom in ("LONGEVIDAD", "NUTRICION", "DEPORTE", "ESCRITURA"):
        p = bpc.OUT_DIR / f"phase3_raw_{dom.lower()}.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                pt = "\n".join(f"{m['role']}: {m['content']}" for m in r["messages"] if m["role"] != "assistant")
                stem_t = re.sub(r"(?:\n[A-J]\)\s+[^\n]+)+(?:\n(?:Responde|Answer)[^\n]*)?$", "", pt).strip()
                seen_global.add(bpc.sha256_norm(pt))
                seen_global.add(bpc.sha256_norm(stem_t))

    existing_sci = [json.loads(x) for x in (bpc.OUT_DIR / "phase3_raw_ciencia.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    existing_leg = [json.loads(x) for x in (bpc.OUT_DIR / "phase3_raw_legal.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]

    uc_sci, uc_leg = harvest_remaining_ultrachat(120001, max_sci=160, max_leg=280)
    or_sci = harvest_extra_openr1(16001, max_keep=140)
    ex_sci = generate_ciencia_es_extra(150)
    ex_leg = generate_legal_es_extra(320)
    print(f"Harvested extras: uc_sci={len(uc_sci)}, or_sci={len(or_sci)}, ex_sci={len(ex_sci)}, uc_leg={len(uc_leg)}, ex_leg={len(ex_leg)}")

    rep_path = bpc.OUT_DIR / "phase3_data_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    for dom, base_items, extras, target_max, es_r, seed in (
        ("CIENCIA", existing_sci, ex_sci + uc_sci + or_sci, 2000, 0.50, 2101),
        ("LEGAL", existing_leg, ex_leg + uc_leg, 1950, 0.65, 2102),
    ):
        merged = base_items + extras
        ordered = bpc._interleave_bilingual(merged, es_ratio=es_r, seed=seed)
        kept, stats = bpc.filter_and_audit(dom, ordered, forb_sha, forb_win, seen_global, tok_q4, target_max=target_max)
        out_p = bpc.OUT_DIR / f"phase3_raw_{dom.lower()}.jsonl"
        with out_p.open("w", encoding="utf-8", newline="\n") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        rep["domains"][dom] = stats
        print(f"Updated {dom}: kept={stats['kept_total']} (gen={stats['needs_teacher_gen']}, own={stats['already_answered']}, lang={stats['by_lang']}, hits=0)")

    rep["topup_wall_s"] = round(time.perf_counter() - t0, 2)
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
