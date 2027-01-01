"""Real greedy generation with llama.cpp on CPU: the checks teacher-forced metrics cannot do.

  python gen_eval.py --bin DIR --model X.gguf --tag v3 --work WORK --humaneval HumanEval.jsonl.gz [--he-step 1]

battery    b3_4's 12 prompts, its own code (scripts/battery_v2.py, llama-cli, regex checks, loop detector)
probes     the factual probes of this folder, prompt given as the same token ids as run.py; ok = the greedy
           continuation is exactly the answer, which is what "ok" means in razor_probe*.json
open       a few free-form requests, to be read
humaneval  b3_5's prompt, sampling and scorer (scripts/build_gen_pack.py, score_gen.py); runs model-written code
           in a subprocess with a timeout, so use a throw-away machine

With --ple, llama.cpp reads the n-gram table from that file, on demand (the model's hash constants must match it:
ple_swap.py).

Writes artifacts/gen_<tag>.json after every item and resumes from it.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
REPO = HERE.parent
sys.path[:0] = [str(REPO / "b3_4_qwen4_9b_surgery" / "scripts"), str(REPO / "b3_5_qwen4_ladder" / "scripts")]
import battery_v2  # noqa: E402
import score_gen  # noqa: E402

OPEN = [
    ("es_cielo", "Explícame en un párrafo por qué el cielo es azul."),
    ("es_correo", "Escribe un correo breve para pedir a un compañero que revise un informe antes del viernes."),
    ("en_tcp", "What are the main differences between TCP and UDP? Answer in one short paragraph."),
    ("es_curie", "Cuéntame brevemente quién fue Marie Curie y por qué es importante."),
    ("en_story", "Write a story of about 100 words about a lighthouse keeper."),
    ("es_manzanas", "Tengo 3 cajas con 12 manzanas cada una y regalo 7. ¿Cuántas me quedan? Explica el cálculo."),
    ("en_sql", "Write a SQL query returning the 5 customers with the highest total order amount, given tables "
               "customers(id, name) and orders(id, customer_id, amount)."),
    ("es_gpu", "¿Qué es una GPU y para qué se usa en inteligencia artificial?"),
]


def low_priority() -> None:
    """If memory runs out, the kernel should kill the model server first."""
    try:
        Path("/proc/self/oom_score_adj").write_text("900")
    except OSError:
        pass


class Server:
    def __init__(self, binary: Path, model: Path, threads: int, port: int, log: Path, ple: Path | None = None):
        self.url = f"http://127.0.0.1:{port}"
        cmd = [str(binary / "llama-server"), "-m", str(model), "-c", "2048", "-t", str(threads), "-tb", str(threads),
               "--host", "127.0.0.1", "--port", str(port), "--no-repack", "--fit", "off", "-np", "1", "--cache-ram", "0",
               "-ctxcp", "0", "--jinja", "-rea", "off"] + (["--ple", str(ple.resolve())] if ple else [])
        self.log = log.open("w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, preexec_fn=low_priority)
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise SystemExit(f"llama-server exited with {self.proc.returncode}; see {log}")
            try:
                if requests.get(self.url + "/health", timeout=5).status_code == 200:
                    break
            except requests.RequestException:
                pass
            if time.time() - t0 > 1200:
                raise SystemExit("llama-server did not become ready")
            time.sleep(2)

    def post(self, route: str, body: dict) -> dict:
        r = requests.post(self.url + route, json=body, timeout=3600)
        r.raise_for_status()
        return r.json()

    def chat(self, content: str, max_tokens: int) -> dict:
        t0 = time.time()
        d = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": content}], "temperature": 0.0,
                                               "top_p": 1.0, "seed": 1234, "max_tokens": max_tokens,
                                               "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
        c = d["choices"][0]
        return {"text": c["message"].get("content") or "", "finish": c.get("finish_reason"),
                "tokens": d["usage"]["completion_tokens"], "seconds": round(time.time() - t0, 1)}

    def close(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, required=True, help="directory with llama-cli and llama-server")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--work", type=Path, required=True, help="run.py work dir (probe_ids.npy, probe_meta.json)")
    ap.add_argument("--humaneval", type=Path, help="HumanEval.jsonl.gz from github.com/openai/human-eval")
    ap.add_argument("--he-step", type=int, default=1, help="take every N-th HumanEval problem")
    ap.add_argument("--sections", default="battery,probes,open,humaneval")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--port", type=int, default=9931)
    ap.add_argument("--logs", type=Path, default=None)
    ap.add_argument("--ple", type=Path, help="table-only GGUF to use instead of the model's own n-gram table")
    a = ap.parse_args()
    a.model, a.bin = a.model.resolve(), a.bin.resolve()
    logs = (a.logs or a.work).resolve()
    logs.mkdir(parents=True, exist_ok=True)
    sections = a.sections.split(",")
    out_file = ART / f"gen_{a.tag}.json"
    out = json.loads(out_file.read_text(encoding="utf-8")) if out_file.is_file() else {"model": a.model.name, "tag": a.tag}
    assert out["model"] == a.model.name, "artifact belongs to another model"
    if a.ple:
        out["ple"] = a.ple.name
        os.environ["LLAMA_ARG_SHARD"] = str(a.ple.resolve())      # the same as --ple, for llama-cli in the battery

    def save() -> None:
        out_file.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    def say(msg: str) -> None:
        print(time.strftime("%H:%M:%S"), f"[{a.tag}] {msg}", flush=True)

    if "battery" in sections and "battery" not in out:
        os.environ["LLAMA_ARG_REPACK"] = "0"            # repacked weights would not fit in RAM
        (logs / ".tmp").mkdir(exist_ok=True)
        battery_v2.CLI, battery_v2.ROOT, battery_v2.ART = a.bin / "llama-cli", logs, logs
        argv, sys.argv = sys.argv, ["battery_v2.py", "--model", str(a.model), "--tag", a.tag,
                                    "--threads", str(a.threads), "--timeout", "1800"]
        battery_v2.main()
        sys.argv = argv
        out["battery"] = json.loads((logs / f"battery_{a.tag}.json").read_text(encoding="utf-8"))
        save()
        say(f"battery {out['battery']['correct']}/12, loops {out['battery']['loops']}")

    if not set(sections) & {"probes", "open", "humaneval"}:
        return 0
    server = Server(a.bin, a.model, a.threads, a.port, logs / f"server_{a.tag}.log", a.ple)
    try:
        if "probes" in sections:
            ids = np.load(a.work / "probe_ids.npy")
            meta = json.loads((a.work / "probe_meta.json").read_text(encoding="utf-8"))
            done = out.setdefault("probes", [])
            for i in range(len(done), len(meta)):
                k, n = meta[i]["ans_start"], meta[i]["len"]
                d = server.post("/completion", {"prompt": ids[i, :k].tolist(), "n_predict": n - k, "temperature": 0.0,
                                                "cache_prompt": False, "return_tokens": True})
                done.append({"ok": d["tokens"] == ids[i, k:n].tolist(), "got": d["content"],
                             "answer": meta[i]["answer"]})
                save()
            say(f"probes {sum(p['ok'] for p in done)}/{len(done)}")

        if "open" in sections:
            done = out.setdefault("open", [])
            for name, prompt in OPEN[len(done):]:
                r = server.chat(prompt, 256)
                done.append({"name": name, "prompt": prompt, "loop": battery_v2.looped(r["text"]), **r})
                save()
                say(f"open {name}: {r['tokens']} tok in {r['seconds']}s, loop={int(done[-1]['loop'])}")

        if "humaneval" in sections:
            with gzip.open(a.humaneval, "rt", encoding="utf-8") as fh:
                problems = [json.loads(line) for line in fh][::a.he_step]
            done = out.setdefault("humaneval", [])
            have = {d["task_id"] for d in done}
            for p in problems:
                if p["task_id"] in have:
                    continue
                r = server.chat("Complete the following Python function. Return the full function in a single "
                                f"```python``` block and nothing else.\n\n```python\n{p['prompt']}```", 768)
                item = {"kind": "code_humaneval", "extra": {k: p[k] for k in ("prompt", "test", "entry_point")}}
                ok = score_gen.score_code_item(item, r["text"])
                done.append({"task_id": p["task_id"], "ok": bool(ok), "loop": battery_v2.looped(r["text"]), **r})
                save()
                say(f"{p['task_id']} ok={int(ok)} {r['tokens']} tok {r['seconds']}s "
                    f"| {sum(d['ok'] for d in done)}/{len(done)}")
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
