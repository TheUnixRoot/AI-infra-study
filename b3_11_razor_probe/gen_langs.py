"""The same 16 requests in Spanish and in English, for the question the 8 free-form prompts could not settle.

  python gen_langs.py --bin DIR --model X.gguf --tag v3 --logs DIR [--ple TABLE.gguf]

greedy     all 32 requests, temperature 0
sampled    the 16 Spanish ones with the model's own default sampling and a fixed seed, to see whether what breaks
           is an artefact of greedy decoding
Writes artifacts/gen_langs_<tag>.json (resumes). gen_judge.py turns those files into a blind set.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import requests

from gen_eval import ART, Server, battery_v2

MAX_TOKENS = 300

# (id, category, Spanish, English, regex the answer must contain or None)
TASKS = [
    ("apples", "arithmetic", "Tengo 3 cajas con 12 manzanas cada una y regalo 7. ¿Cuántas manzanas me quedan?",
     "I have 3 boxes with 12 apples each and I give away 7. How many apples do I have left?", r"\b29\b"),
    ("train", "arithmetic", "Un tren recorre 180 km en 2 horas. ¿Cuántos kilómetros recorre en 5 horas a la misma velocidad?",
     "A train covers 180 km in 2 hours. How many kilometres does it cover in 5 hours at the same speed?", r"\b450\b"),
    ("discount", "arithmetic", "Una camiseta cuesta 40 euros y tiene un 25 % de descuento. ¿Cuánto hay que pagar?",
     "A T-shirt costs 40 euros and has a 25% discount. How much do you have to pay?", r"\b30\b"),
    ("pupils", "arithmetic", "En una clase hay 28 alumnos y 12 son chicas. ¿Cuántos chicos hay?",
     "There are 28 pupils in a class and 12 are girls. How many boys are there?", r"\b16\b"),
    ("moon", "fact", "¿En qué año pisó el ser humano la Luna por primera vez?",
     "In what year did humans first walk on the Moon?", r"\b1969\b"),
    ("quixote", "fact", "¿Quién escribió Don Quijote de la Mancha?", "Who wrote Don Quixote?", r"Cervantes"),
    ("planet", "fact", "¿Cuál es el planeta más grande del sistema solar?",
     "What is the largest planet in the solar system?", r"J[uú]piter"),
    ("japan", "fact", "¿Cuál es la capital de Japón?", "What is the capital of Japan?", r"Toki|Toky"),
    ("sky", "explain", "Explica en un párrafo por qué el cielo es azul.",
     "Explain in one paragraph why the sky is blue.", None),
    ("gpu", "explain", "¿Qué es una GPU y por qué se usa en inteligencia artificial? Responde en un párrafo.",
     "What is a GPU and why is it used in artificial intelligence? Answer in one paragraph.", None),
    ("tcp", "explain", "¿En qué se diferencian TCP y UDP? Responde en un párrafo.",
     "How do TCP and UDP differ? Answer in one paragraph.", None),
    ("vaccine", "explain", "Explica de forma sencilla cómo funciona una vacuna.",
     "Explain in simple terms how a vaccine works.", None),
    ("email", "write", "Escribe un correo breve para pedir a un compañero que revise un informe antes del viernes.",
     "Write a short email asking a colleague to review a report before Friday.", None),
    ("sleep", "write", "Dame cinco consejos para dormir mejor, en una lista numerada.",
     "Give me five tips to sleep better, as a numbered list.", None),
    ("story", "write", "Escribe un cuento de unas 80 palabras sobre un farero.",
     "Write a story of about 80 words about a lighthouse keeper.", None),
    ("formal", "write", "Reescribe en tono formal: «oye, pásame eso cuando puedas, que me hace falta ya».",
     "Rewrite in a formal tone: \"hey, send me that when you can, I need it now\".", None),
]


def main() -> int:
    import re
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--port", type=int, default=9931)
    ap.add_argument("--ple", type=Path, help="table-only GGUF to use instead of the model's own n-gram table")
    a = ap.parse_args()
    out_file = ART / f"gen_langs_{a.tag}.json"
    out = json.loads(out_file.read_text(encoding="utf-8")) if out_file.is_file() else \
        {"model": a.model.name, "tag": a.tag, "items": []}
    assert out["model"] == a.model.name
    if a.ple:
        out["ple"] = a.ple.name
    have = {(x["task"], x["lang"], x["mode"]) for x in out["items"]}
    runs = [(t, lang, "greedy") for t in TASKS for lang in ("es", "en")] + [(t, "es", "sampled") for t in TASKS]
    a.logs.mkdir(parents=True, exist_ok=True)
    server = Server(a.bin.resolve(), a.model.resolve(), a.threads, a.port, a.logs / f"server_langs_{a.tag}.log", a.ple)
    try:
        props = requests.get(server.url + "/props", timeout=30).json()
        params = props.get("default_generation_settings", {}).get("params", {})
        out["default_sampling"] = {k: params.get(k) for k in ("temperature", "top_k", "top_p", "min_p", "repeat_penalty")}
        for (tid, cat, es, en, must), lang, mode in runs:
            if (tid, lang, mode) in have:
                continue
            prompt = es if lang == "es" else en
            body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": MAX_TOKENS, "seed": 1234,
                    "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
            if mode == "greedy":
                body["temperature"] = 0.0
            t0 = time.time()
            d = server.post("/v1/chat/completions", body)
            text = d["choices"][0]["message"].get("content") or ""
            out["items"].append({
                "task": tid, "category": cat, "lang": lang, "mode": mode, "prompt": prompt, "text": text,
                "finish": d["choices"][0].get("finish_reason"), "tokens": d["usage"]["completion_tokens"],
                "seconds": round(time.time() - t0, 1), "loop": battery_v2.looped(text),
                "unclosed_bold": text.count("**") % 2 == 1,
                "has_expected": None if must is None else bool(re.search(must, text)),
            })
            out_file.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
            print(time.strftime("%H:%M:%S"), f"[{a.tag}] {len(out['items'])}/{len(runs)} {tid} {lang} {mode}", flush=True)
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
