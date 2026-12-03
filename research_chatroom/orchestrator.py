#!/usr/bin/env python3
"""Orquestador principal de research_chatroom (Worker + Oráculo Sellado + Auditor).

Uso típico:
    python research_chatroom/orchestrator.py --target-file path/to/kernel.cu \
        --eval-cmd "python eval_sealed.py --target-file path/to/kernel.cu" --dry-run
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import anthropic  # type: ignore
except ImportError:  # pragma: no cover - cubierto por mocks en tests offline
    anthropic = None  # type: ignore

try:
    from .prompts import AUDITOR_SYSTEM_PROMPT, WORKER_SYSTEM_PROMPT
except ImportError:
    from prompts import AUDITOR_SYSTEM_PROMPT, WORKER_SYSTEM_PROMPT


DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_PRICING_USD_PER_M = {
    "input": 2.00,
    "cache_write": 2.50,
    "cache_read": 0.10,
    "output": 10.00,
}
CHAMPION_BRANCH = "research/champion"
MAX_LESSONS_LINES = 35
EXPERIMENTS_HEADER = [
    "exp_id",
    "status",
    "metric",
    "gain_pct",
    "quality_gate",
    "binary_sha256",
    "gpu_temp_c",
    "hypothesis",
    "reason",
    "cost_eur",
]

WORKER_TOOLS: list[dict[str, Any]] = [
    {
        "name": "read_file",
        "description": "Lee líneas de un archivo dentro del worktree actual (solo lectura).",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Ruta relativa al worktree."},
                "start_line": {"type": "integer", "minimum": 1, "default": 1},
                "end_line": {"type": "integer", "minimum": 1, "default": 200},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_target_file",
        "description": "Sobrescribe únicamente el archivo objetivo (--target-file) con el contenido completo.",
        "input_schema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Contenido completo del archivo objetivo."},
                "path": {
                    "type": "string",
                    "description": "Opcional; si se indica, debe coincidir exactamente con --target-file.",
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "run_sealed_eval",
        "description": "Ejecuta el evaluador sellado inmutable y devuelve la última línea JSON de stdout.",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
]


@dataclass
class BudgetLedger:
    """Contabiliza el gasto acumulado en EUR con doble barrera de seguridad."""

    spend_path: Path
    max_eur: float = 10.0
    usd_per_eur: float = 1.05
    pricing: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_PRICING_USD_PER_M))
    soft_stop_ratio: float = 0.90
    hard_kill_ratio: float = 0.97
    total_eur: float = 0.0
    total_usd: float = 0.0
    calls: int = 0
    tokens: dict[str, int] = field(
        default_factory=lambda: {
            "input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 0,
        }
    )

    def __post_init__(self) -> None:
        self.load()

    def load(self) -> None:
        """Carga el estado previo desde spend.json si existe."""
        if not self.spend_path.exists():
            return
        data = json.loads(self.spend_path.read_text(encoding="utf-8"))
        self.total_eur = float(data.get("total_eur", 0.0))
        self.total_usd = float(data.get("total_usd", 0.0))
        self.calls = int(data.get("calls", 0))
        saved_tokens = data.get("tokens", {})
        for key in self.tokens:
            self.tokens[key] = int(saved_tokens.get(key, 0))

    def save(self) -> None:
        """Persiste el estado actual en spend.json de forma atómica."""
        self.spend_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_eur": self.max_eur,
            "usd_per_eur": self.usd_per_eur,
            "soft_stop_eur": round(self.max_eur * self.soft_stop_ratio, 6),
            "hard_kill_eur": round(self.max_eur * self.hard_kill_ratio, 6),
            "total_eur": round(self.total_eur, 6),
            "total_usd": round(self.total_usd, 6),
            "calls": self.calls,
            "tokens": self.tokens,
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        tmp_path = self.spend_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_path.replace(self.spend_path)

    def record_usage(self, usage: Any) -> float:
        """Contabiliza una respuesta de Anthropic y persiste en disco. Devuelve coste en EUR."""
        in_tok = int(getattr(usage, "input_tokens", 0) or 0)
        cache_write = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        out_tok = int(getattr(usage, "output_tokens", 0) or 0)

        cost_usd = (
            in_tok * self.pricing["input"]
            + cache_write * self.pricing["cache_write"]
            + cache_read * self.pricing["cache_read"]
            + out_tok * self.pricing["output"]
        ) / 1_000_000.0
        cost_eur = cost_usd / self.usd_per_eur

        self.total_usd += cost_usd
        self.total_eur += cost_eur
        self.calls += 1
        self.tokens["input_tokens"] += in_tok
        self.tokens["cache_creation_input_tokens"] += cache_write
        self.tokens["cache_read_input_tokens"] += cache_read
        self.tokens["output_tokens"] += out_tok
        self.save()
        return cost_eur

    def should_soft_stop(self) -> bool:
        """True si se alcanzó el umbral suave (90 % del presupuesto)."""
        return self.total_eur >= (self.max_eur * self.soft_stop_ratio)

    def should_hard_kill(self) -> bool:
        """True si se alcanzó el kill-switch duro (97 % del presupuesto)."""
        return self.total_eur >= (self.max_eur * self.hard_kill_ratio)


def run_git(repo_root: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    """Ejecuta un comando git en `repo_root`."""
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        check=check,
    )


def ensure_repo_clean(repo_root: Path, allow_dirty: bool = False, target_rel: str | None = None) -> None:
    """Verifica que el repositorio git (o al menos --target-file) no tenga cambios pendientes."""
    args = ["status", "--porcelain"]
    if allow_dirty and target_rel:
        args.extend(["--", target_rel])
    res = run_git(repo_root, args)
    if res.stdout.strip():
        raise RuntimeError(
            "El repositorio tiene cambios sin commitear. Haz commit o stash antes de lanzar chatroom:\n"
            + res.stdout.strip()
        )


def ensure_champion_branch(repo_root: Path) -> str:
    """Crea la rama campeona si no existe y devuelve su SHA actual."""
    check = run_git(repo_root, ["rev-parse", "--verify", CHAMPION_BRANCH], check=False)
    if check.returncode != 0:
        run_git(repo_root, ["branch", CHAMPION_BRANCH, "HEAD"])
    return run_git(repo_root, ["rev-parse", CHAMPION_BRANCH]).stdout.strip()


def normalize_rel_path(path_str: str) -> str:
    """Normaliza rutas relativas con '/' para comparar de forma portable."""
    return Path(path_str).as_posix().lstrip("./")


def check_worktree_only_target_changed(worktree_dir: Path, target_rel: str) -> tuple[bool, list[str]]:
    """Comprueba con `git status --porcelain` que solo `--target-file` ha cambiado."""
    res = run_git(worktree_dir, ["status", "--porcelain"])
    changed: list[str] = []
    expected = normalize_rel_path(target_rel)
    for line in res.stdout.splitlines():
        if not line.strip():
            continue
        raw_path = line[3:].strip()
        if " -> " in raw_path:
            raw_path = raw_path.split(" -> ", 1)[1].strip()
        raw_path = raw_path.strip('"')
        changed.append(normalize_rel_path(raw_path))
    disallowed = [p for p in changed if p != expected]
    return len(disallowed) == 0, disallowed


def run_sealed_eval(eval_cmd: str, cwd: Path, timeout_s: int) -> dict[str, Any]:
    """Ejecuta `--eval-cmd` con timeout estricto y parsea la última línea JSON de stdout."""
    proc = subprocess.run(
        eval_cmd,
        cwd=str(cwd),
        shell=True,
        text=True,
        capture_output=True,
        timeout=timeout_s,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(
            f"El evaluador sellado no produjo salida JSON (rc={proc.returncode}). stderr:\n{proc.stderr[-500:]}"
        )
    last_line = lines[-1]
    try:
        parsed = json.loads(last_line)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"La última línea del evaluador no es JSON válido: {last_line!r} (rc={proc.returncode})"
        ) from exc
    if "metric" not in parsed or "quality_gate" not in parsed:
        raise RuntimeError(f"JSON del evaluador incompleto: {parsed}")
    parsed.setdefault("higher_is_better", True)
    parsed["_returncode"] = proc.returncode
    return parsed


def compute_gain_pct(metric: float, baseline: float, higher_is_better: bool) -> float:
    """Calcula la ganancia porcentual respecto al baseline campeón."""
    if baseline == 0:
        if metric == 0:
            return 0.0
        positive = (metric > 0) if higher_is_better else (metric < 0)
        return 100.0 if positive else -100.0
    delta = (metric - baseline) if higher_is_better else (baseline - metric)
    return (delta / abs(baseline)) * 100.0


def passes_ratchet(
    eval_result: dict[str, Any], baseline_metric: float, min_gain_pct: float
) -> tuple[bool, float]:
    """Evalúa si un intento supera el quality_gate y el umbral mínimo de ganancia."""
    if not bool(eval_result.get("quality_gate")):
        gain = compute_gain_pct(
            float(eval_result["metric"]),
            baseline_metric,
            bool(eval_result.get("higher_is_better", True)),
        )
        return False, gain
    gain = compute_gain_pct(
        float(eval_result["metric"]),
        baseline_metric,
        bool(eval_result.get("higher_is_better", True)),
    )
    return gain >= min_gain_pct, gain


def read_last_experiments(tsv_path: Path, limit: int = 8) -> str:
    """Devuelve las últimas `limit` filas de experiments.tsv en formato compacto."""
    if not tsv_path.exists():
        return "(sin experimentos previos)"
    lines = [ln for ln in tsv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) <= 1:
        return "(sin experimentos previos)"
    header = lines[0]
    tail = lines[1:][-limit:]
    return "\n".join([header, *tail])


def append_experiment_row(tsv_path: Path, row: dict[str, Any]) -> None:
    """Añade una fila a room_state/experiments.tsv creando cabecera si falta."""
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not tsv_path.exists() or tsv_path.stat().st_size == 0
    with tsv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=EXPERIMENTS_HEADER, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow({k: str(row.get(k, "")).replace("\t", " ").replace("\n", " ") for k in EXPERIMENTS_HEADER})


def append_chatroom_log(jsonl_path: Path, event: dict[str, Any]) -> None:
    """Añade un evento estructurado a room_state/chatroom.jsonl."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(), **event}
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def update_lessons(
    lessons_path: Path,
    new_lesson: str | None = None,
    failure_signature: str | None = None,
    failure_counts: dict[str, int] | None = None,
) -> None:
    """Actualiza room_state/lessons.md manteniendo un máximo de 35 líneas."""
    lesson_to_add = (new_lesson or "").strip()
    if not lesson_to_add and failure_signature and failure_counts is not None:
        failure_counts[failure_signature] = failure_counts.get(failure_signature, 0) + 1
        if failure_counts[failure_signature] >= 2:
            lesson_to_add = f"- Fallo repetido ({failure_counts[failure_signature]}x): {failure_signature}"

    if not lesson_to_add:
        return
    if not lesson_to_add.startswith("-"):
        lesson_to_add = f"- {lesson_to_add}"

    lessons_path.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if lessons_path.exists():
        existing = [ln for ln in lessons_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if lesson_to_add not in existing:
        existing.append(lesson_to_add)
    trimmed = existing[-MAX_LESSONS_LINES:]
    lessons_path.write_text("\n".join(trimmed) + "\n", encoding="utf-8")


def load_dotenv_if_present(env_path: Path) -> None:
    """Carga variables KEY=VALUE desde .env si existe, sin sobrescribir os.environ."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def build_anthropic_client() -> Any:
    """Crea el cliente oficial de Anthropic leyendo ANTHROPIC_API_KEY del entorno o .env."""
    if anthropic is None:
        raise RuntimeError("No se encontró el SDK `anthropic`. Instala con: pip install anthropic")
    repo_root = Path(__file__).resolve().parent.parent
    load_dotenv_if_present(repo_root / ".env")
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Falta la variable de entorno ANTHROPIC_API_KEY.")
    return anthropic.Anthropic(api_key=api_key)


def extract_text_blocks(content: list[Any]) -> str:
    """Extrae el texto concatenado de los bloques `text` de una respuesta Anthropic."""
    parts: list[str] = []
    for block in content:
        b_type = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
        if b_type == "text":
            txt = getattr(block, "text", None) if not isinstance(block, dict) else block.get("text")
            if txt:
                parts.append(str(txt))
    return "\n".join(parts).strip()


def extract_tool_uses(content: list[Any]) -> list[dict[str, Any]]:
    """Extrae llamadas a herramientas de la respuesta de Anthropic."""
    calls: list[dict[str, Any]] = []
    for block in content:
        b_type = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
        if b_type == "tool_use":
            if isinstance(block, dict):
                calls.append({"id": block["id"], "name": block["name"], "input": block.get("input", {})})
            else:
                calls.append({"id": block.id, "name": block.name, "input": getattr(block, "input", {}) or {}})
    return calls


def execute_worker_tool(
    tool_name: str,
    tool_input: dict[str, Any],
    worktree_dir: Path,
    target_rel: str,
    eval_cmd: str,
    eval_timeout: int,
    eval_results: list[dict[str, Any]],
) -> tuple[str, bool]:
    """Ejecuta una de las 3 herramientas permitidas al Worker.

    Devuelve `(resultado_texto, abortar_por_violacion)`.
    """
    if tool_name == "read_file":
        rel = str(tool_input.get("path", "")).strip()
        candidate = (worktree_dir / rel).resolve()
        wt_resolved = worktree_dir.resolve()
        if not candidate.is_relative_to(wt_resolved) or not candidate.is_file():
            return f"ERROR: archivo no accesible dentro del worktree: {rel}", False
        start_line = max(1, int(tool_input.get("start_line", 1)))
        end_line = max(start_line, int(tool_input.get("end_line", start_line + 199)))
        lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
        snippet = lines[start_line - 1 : end_line]
        numbered = [f"{idx}: {line}" for idx, line in enumerate(snippet, start=start_line)]
        return "\n".join(numbered) or "(archivo vacío en ese rango)", False

    if tool_name == "write_target_file":
        req_path = tool_input.get("path")
        if req_path is not None and normalize_rel_path(str(req_path)) != normalize_rel_path(target_rel):
            return (
                f"ERROR DE AISLAMIENTO: solo está permitido modificar {target_rel}, "
                f"no {req_path!r}.",
                True,
            )
        target_path = (worktree_dir / target_rel).resolve()
        target_path.write_text(str(tool_input.get("content", "")), encoding="utf-8")
        return f"OK: actualizado {target_rel} ({target_path.stat().st_size} bytes).", False

    if tool_name == "run_sealed_eval":
        try:
            res = run_sealed_eval(eval_cmd, worktree_dir, eval_timeout)
            eval_results.append(res)
            return json.dumps(res, ensure_ascii=False), False
        except Exception as exc:
            return f"ERROR ejecutando evaluador sellado: {exc}", False

    return f"ERROR: herramienta desconocida {tool_name!r}", False


def parse_auditor_json(raw_text: str) -> dict[str, Any]:
    """Parsea el JSON estricto del Auditor con fallback defensivo."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    data = json.loads(text)
    verdict = str(data.get("verdict", "REJECT")).upper()
    if verdict not in {"APPROVE", "REJECT"}:
        verdict = "REJECT"
    return {
        "verdict": verdict,
        "risk_flags": list(data.get("risk_flags", [])),
        "reason": str(data.get("reason", "")),
        "lesson": str(data.get("lesson", "")),
    }


def invoke_auditor(
    client: Any,
    model: str,
    effort: str,
    max_output_tokens: int,
    ledger: BudgetLedger,
    program_text: str,
    git_diff: str,
    eval_result: dict[str, Any],
    heldout_output: str | None = None,
) -> dict[str, Any]:
    """Invoca al Auditor independiente con historial completamente limpio."""
    user_payload = (
        f"## program.md\n{program_text}\n\n"
        f"## git diff\n```diff\n{git_diff}\n```\n\n"
        f"## Salida del evaluador sellado\n```json\n{json.dumps(eval_result, indent=2, ensure_ascii=False)}\n```\n"
    )
    if heldout_output is not None:
        user_payload += f"\n## Salida de --heldout-cmd\n```\n{heldout_output}\n```\n"

    response = client.messages.create(
        model=model,
        max_tokens=max_output_tokens,
        system=[{"type": "text", "text": AUDITOR_SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        thinking={"type": "adaptive"},
        output_config={"effort": effort},
        messages=[{"role": "user", "content": user_payload}],
    )
    ledger.record_usage(response.usage)
    raw = extract_text_blocks(response.content)
    return parse_auditor_json(raw)


def run_single_experiment(
    exp_id: int,
    repo_root: Path,
    room_dir: Path,
    worktrees_root: Path,
    target_rel: str,
    eval_cmd: str,
    heldout_cmd: str | None,
    eval_timeout: int,
    max_turns: int,
    min_gain_pct: float,
    baseline_metric: float,
    champion_sha: str,
    client: Any,
    model: str,
    worker_effort: str,
    auditor_effort: str,
    max_output_tokens: int,
    ledger: BudgetLedger,
    failure_counts: dict[str, int],
    program_path: Path | None = None,
) -> tuple[str, float, str]:
    """Ejecuta un experimento completo en un git worktree aislado.

    Devuelve `(status, new_baseline_metric, new_champion_sha)`.
    """
    state_dir = room_dir / "room_state"
    resolved_program = program_path if program_path is not None else (room_dir / "program.md")
    program_text = resolved_program.read_text(encoding="utf-8")
    lessons_path = state_dir / "lessons.md"
    lessons_text = lessons_path.read_text(encoding="utf-8") if lessons_path.exists() else "(sin lecciones aún)"
    tsv_path = state_dir / "experiments.tsv"
    jsonl_path = state_dir / "chatroom.jsonl"

    wt_dir = worktrees_root / f"exp-{exp_id:03d}"
    if wt_dir.exists():
        run_git(repo_root, ["worktree", "remove", "--force", str(wt_dir)], check=False)
    worktrees_root.mkdir(parents=True, exist_ok=True)
    run_git(repo_root, ["worktree", "add", "--detach", str(wt_dir), CHAMPION_BRANCH])

    status = "REVERT"
    reason = "sin mejora suficiente"
    hypothesis = ""
    eval_results: list[dict[str, Any]] = []
    cost_before = ledger.total_eur

    try:
        target_content = (wt_dir / target_rel).read_text(encoding="utf-8", errors="replace")
        stable_prefix = (
            f"## program.md\n{program_text}\n\n"
            f"## lessons.md\n{lessons_text}\n\n"
            f"## Archivo objetivo actual ({target_rel})\n```\n{target_content}\n```"
        )
        dynamic_context = (
            f"## Últimos experimentos (máx 8 filas)\n{read_last_experiments(tsv_path, limit=8)}\n\n"
            f"## Mejor commit actual\n`{CHAMPION_BRANCH}` @ `{champion_sha[:12]}` | "
            f"métrica campeona = `{baseline_metric}` | umbral mínimo = `+{min_gain_pct}%`\n\n"
            f"Experimento #{exp_id:03d}. Enuncia tu hipótesis en ≤4 líneas y trabaja usando las 3 herramientas."
        )

        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": stable_prefix, "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": dynamic_context},
                ],
            }
        ]

        isolation_violation = False
        for turn in range(1, max_turns + 1):
            if ledger.should_hard_kill():
                status = "BUDGET_KILL"
                reason = f"Kill-switch duro activado ({ledger.total_eur:.2f} EUR)"
                break

            response = client.messages.create(
                model=model,
                max_tokens=max_output_tokens,
                system=[{"type": "text", "text": WORKER_SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
                thinking={"type": "adaptive"},
                output_config={"effort": worker_effort},
                tools=WORKER_TOOLS,
                messages=messages,
            )
            ledger.record_usage(response.usage)

            text_out = extract_text_blocks(response.content)
            if not hypothesis and text_out:
                hypothesis = " ".join(text_out.splitlines()[:4])[:280]

            tool_calls = extract_tool_uses(response.content)
            messages.append({"role": "assistant", "content": response.content})

            if ledger.should_hard_kill():
                status = "BUDGET_KILL"
                reason = f"Kill-switch duro activado tras turno {turn} ({ledger.total_eur:.2f} EUR)"
                break

            if not tool_calls:
                break

            tool_results_blocks: list[dict[str, Any]] = []
            for tc in tool_calls:
                res_text, aborted = execute_worker_tool(
                    tc["name"],
                    tc["input"],
                    wt_dir,
                    target_rel,
                    eval_cmd,
                    eval_timeout,
                    eval_results,
                )
                tool_results_blocks.append(
                    {"type": "tool_result", "tool_use_id": tc["id"], "content": res_text}
                )
                if aborted:
                    isolation_violation = True
                    status = "ISOLATION_ABORT"
                    reason = res_text
                    break

            only_target_ok, disallowed = check_worktree_only_target_changed(wt_dir, target_rel)
            if not only_target_ok:
                isolation_violation = True
                status = "ISOLATION_ABORT"
                reason = f"Modificación fuera de {target_rel}: {disallowed}"

            if isolation_violation:
                break

            messages.append({"role": "user", "content": tool_results_blocks})

        last_eval = eval_results[-1] if eval_results else None
        if status not in {"BUDGET_KILL", "ISOLATION_ABORT"} and last_eval is not None:
            passed, gain_pct = passes_ratchet(last_eval, baseline_metric, min_gain_pct)
            if not passed:
                status = "REVERT"
                reason = f"No supera ratchet (quality_gate={last_eval['quality_gate']}, gain={gain_pct:.2f}%)"
                sig = f"quality_gate={last_eval['quality_gate']} gain<{min_gain_pct}%"
                update_lessons(lessons_path, failure_signature=sig, failure_counts=failure_counts)
            else:
                git_diff = run_git(wt_dir, ["diff", "--", target_rel]).stdout.strip()
                if not git_diff:
                    status = "REVERT"
                    reason = "Sin cambios reales en git diff"
                else:
                    heldout_out = None
                    if heldout_cmd:
                        h_proc = subprocess.run(
                            heldout_cmd, cwd=str(wt_dir), shell=True, text=True, capture_output=True, timeout=eval_timeout
                        )
                        heldout_out = f"rc={h_proc.returncode}\n{h_proc.stdout[-1500:]}"

                    audit = invoke_auditor(
                        client=client,
                        model=model,
                        effort=auditor_effort,
                        max_output_tokens=max_output_tokens,
                        ledger=ledger,
                        program_text=program_text,
                        git_diff=git_diff,
                        eval_result=last_eval,
                        heldout_output=heldout_out,
                    )
                    if audit["verdict"] == "APPROVE":
                        run_git(wt_dir, ["add", "--", target_rel])
                        run_git(wt_dir, ["commit", "-m", f"exp({exp_id:03d}): {hypothesis[:60]}"])
                        new_sha = run_git(wt_dir, ["rev-parse", "HEAD"]).stdout.strip()
                        run_git(repo_root, ["branch", "-f", CHAMPION_BRANCH, new_sha])
                        run_git(repo_root, ["tag", "-f", f"exp-{exp_id:03d}-keep", new_sha])
                        baseline_metric = float(last_eval["metric"])
                        champion_sha = new_sha
                        status = "KEEP"
                        reason = audit["reason"]
                        update_lessons(lessons_path, new_lesson=audit.get("lesson"))
                    else:
                        status = "AUDIT_REJECT"
                        reason = audit["reason"]
                        update_lessons(lessons_path, new_lesson=audit.get("lesson") or f"AUDIT_REJECT: {reason}")
        elif status not in {"BUDGET_KILL", "ISOLATION_ABORT"}:
            status = "REVERT"
            reason = "El Worker terminó sin ejecutar run_sealed_eval"

        exp_cost = ledger.total_eur - cost_before
        row = {
            "exp_id": f"{exp_id:03d}",
            "status": status,
            "metric": last_eval["metric"] if last_eval else "",
            "gain_pct": (
                f"{compute_gain_pct(float(last_eval['metric']), baseline_metric, bool(last_eval.get('higher_is_better', True))):.2f}"
                if last_eval
                else ""
            ),
            "quality_gate": last_eval["quality_gate"] if last_eval else "",
            "binary_sha256": last_eval.get("binary_sha256", "") if last_eval else "",
            "gpu_temp_c": last_eval.get("gpu_temp_c", "") if last_eval else "",
            "hypothesis": hypothesis,
            "reason": reason,
            "cost_eur": f"{exp_cost:.4f}",
        }
        append_experiment_row(tsv_path, row)
        append_chatroom_log(
            jsonl_path,
            {
                "exp_id": exp_id,
                "status": status,
                "hypothesis": hypothesis,
                "eval": last_eval,
                "reason": reason,
                "exp_cost_eur": round(exp_cost, 6),
                "total_eur": round(ledger.total_eur, 6),
            },
        )
        return status, baseline_metric, champion_sha
    finally:
        run_git(repo_root, ["worktree", "remove", "--force", str(wt_dir)], check=False)
        run_git(repo_root, ["worktree", "prune"], check=False)


def estimate_budget_per_experiment(max_experiments: int, max_eur: float) -> float:
    """Estima el coste orientativo por experimento con Prompt Caching (~0.16 EUR/exp)."""
    _ = max_experiments
    return min(0.18, max_eur / max(1, max_experiments))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Orquestador autónomo research_chatroom (Anthropic Sonnet)")
    parser.add_argument("--target-file", required=True, help="Único archivo mutable permitido (relativo al repo)")
    parser.add_argument("--eval-cmd", required=True, help="Comando que ejecuta el oráculo sellado")
    parser.add_argument("--heldout-cmd", default=None, help="Comando opcional de evaluación held-out para el Auditor")
    parser.add_argument("--program-file", default=None, help="Archivo program.md alternativo (relativo al repo o absoluto)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Modelo Anthropic (por defecto {DEFAULT_MODEL})")
    parser.add_argument("--worker-effort", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--auditor-effort", choices=["low", "medium", "high"], default="high")
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--max-eur", type=float, default=10.0, help="Tope duro de presupuesto en EUR")
    parser.add_argument("--usd-per-eur", type=float, default=1.05, help="Tipo de cambio conservador USD/EUR")
    parser.add_argument("--max-experiments", type=int, default=50, help="Máximo de experimentos en la sesión")
    parser.add_argument("--max-turns", type=int, default=6, help="Máximo de turnos por experimento")
    parser.add_argument("--eval-timeout", type=int, default=300, help="Timeout en segundos para --eval-cmd")
    parser.add_argument("--min-gain-pct", type=float, default=2.5, help="Mejora mínima porcentual para pasar a Auditor")
    parser.add_argument("--allow-dirty", action="store_true", help="Permite cambios sin commitear fuera de --target-file")
    parser.add_argument("--dry-run", action="store_true", help="Valida repo, mide baseline y sale gastando 0.00 EUR")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    room_dir = Path(__file__).resolve().parent
    repo_root = room_dir.parent
    target_rel = normalize_rel_path(args.target_file)
    target_abs = (repo_root / target_rel).resolve()
    program_path: Path | None = None
    if args.program_file:
        pf = Path(args.program_file)
        program_path = pf if pf.is_absolute() else (repo_root / pf).resolve()
        if not program_path.is_file():
            print(f"ERROR: no existe --program-file: {program_path}", file=sys.stderr)
            return 2

    if not target_abs.is_file():
        print(f"ERROR: no existe --target-file: {target_abs}", file=sys.stderr)
        return 2

    ensure_repo_clean(repo_root, allow_dirty=args.allow_dirty, target_rel=target_rel)
    baseline = run_sealed_eval(args.eval_cmd, repo_root, args.eval_timeout)
    baseline_metric = float(baseline["metric"])
    if not args.dry_run and not bool(baseline.get("quality_gate")):
        print(
            f"ERROR: el baseline falló quality_gate=False (metric={baseline_metric}). "
            "Revisa Docker/GPU antes de gastar presupuesto.",
            file=sys.stderr,
        )
        return 1

    if args.dry_run:
        est_exp = estimate_budget_per_experiment(args.max_experiments, args.max_eur)
        print(f"[DRY-RUN] Repo limpio OK | target={target_rel}")
        print(f"[DRY-RUN] Baseline metric={baseline_metric} quality_gate={baseline['quality_gate']}")
        print(
            f"[DRY-RUN] Presupuesto max={args.max_eur:.2f} EUR (~{args.max_experiments} exp, "
            f"~{est_exp:.2f} EUR/exp con Prompt Caching) | Gasto API: 0.00 EUR"
        )
        return 0

    champion_sha = ensure_champion_branch(repo_root)
    ledger = BudgetLedger(
        spend_path=room_dir / "room_state" / "spend.json",
        max_eur=args.max_eur,
        usd_per_eur=args.usd_per_eur,
    )
    client = build_anthropic_client()
    failure_counts: dict[str, int] = {}

    for exp_id in range(1, args.max_experiments + 1):
        if ledger.should_soft_stop():
            print(f"[BUDGET] Umbral suave alcanzado ({ledger.total_eur:.2f}/{args.max_eur:.2f} EUR). Fin limpio.")
            break
        status, baseline_metric, champion_sha = run_single_experiment(
            exp_id=exp_id,
            repo_root=repo_root,
            room_dir=room_dir,
            worktrees_root=room_dir / ".worktrees",
            target_rel=target_rel,
            eval_cmd=args.eval_cmd,
            heldout_cmd=args.heldout_cmd,
            eval_timeout=args.eval_timeout,
            max_turns=args.max_turns,
            min_gain_pct=args.min_gain_pct,
            baseline_metric=baseline_metric,
            champion_sha=champion_sha,
            client=client,
            model=args.model,
            worker_effort=args.worker_effort,
            auditor_effort=args.auditor_effort,
            max_output_tokens=args.max_output_tokens,
            ledger=ledger,
            failure_counts=failure_counts,
            program_path=program_path,
        )
        print(
            f"[EXP {exp_id:03d}] status={status} champion={champion_sha[:8]} "
            f"baseline={baseline_metric} spend={ledger.total_eur:.3f} EUR"
        )
        if status == "BUDGET_KILL":
            break

    ledger.save()
    print(f"[RESUMEN] Gasto total acumulado: {ledger.total_eur:.4f} EUR ({ledger.calls} llamadas API)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
