"""Cloud-native CLI orchestrator for evaluating Theunixroot/Qwen4-9B-A3B on NVIDIA L4 (24 GB).

Features:
  - Modular execution by phase (--phase all|0|1|2) or explicit tasks (--tasks mmlu,gsm8k)
  - Smoke mode (--smoke-limit N) for rapid end-to-end validation before full runs
  - Per-task process isolation (releases CUDA VRAM cleanly between benchmarks)
  - Idempotent checkpointing in ./results/<task>/ with remote pull/push sync
  - Verified auto-teardown hook (--auto-shutdown / ON_COMPLETE_CMD) after final sync
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from generate_report import generate_all_reports
from sync import SyncConfig, SyncManager

logger = logging.getLogger("bench.runner")


def load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from .env without overwriting existing env vars or printing secrets."""
    if not env_path.exists():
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


def setup_logging(logs_dir: Path | None) -> Path | None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.handlers.clear()
    root.addHandler(sh)

    if logs_dir is None:
        return None

    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = logs_dir / f"bench_{ts}.log"
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    return log_path


def is_valid_task_checkpoint(
    result_file: Path,
    expected_model_id: str,
    expected_smoke_limit: int | None,
    is_lm_eval: bool,
) -> bool:
    """Return True if a completed, valid checkpoint JSON already exists for the requested scope."""
    if not result_file.exists():
        return False
    try:
        data = json.loads(result_file.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False

    if data.get("status") != "completed":
        return False

    # Do not reuse a smoke-limited run when requesting a full run (or a different limit)
    if is_lm_eval:
        recorded_model = data.get("env", {}).get("model_id")
        if recorded_model and recorded_model != expected_model_id:
            return False
        recorded_limit = data.get("smoke_limit")
        if recorded_limit != expected_smoke_limit:
            return False
        if not data.get("results"):
            return False
    return True


def build_execution_plan(
    cfg: dict[str, Any],
    phases_arg: str,
    tasks_arg: str,
    bench_gguf: bool,
) -> list[dict[str, Any]]:
    """Resolve ordered list of work items from --phase, --tasks, and --bench-gguf."""
    plan: list[dict[str, Any]] = []
    phase1_map = {t["name"]: t for t in cfg["phases"]["phase1"]}
    phase2_map = {t["name"]: t for t in cfg["phases"]["phase2"]}
    all_lm_map = {**phase1_map, **phase2_map}

    if tasks_arg.strip():
        requested = [t.strip() for t in tasks_arg.split(",") if t.strip()]
        for name in requested:
            if name == "phase0_telemetry":
                plan.append({"name": "phase0_telemetry", "mode": "phase0_telemetry", "is_lm_eval": False})
            elif name == "phase0_gguf":
                plan.append({"name": "phase0_gguf", "mode": "phase0_gguf", "is_lm_eval": False})
            elif name in all_lm_map:
                plan.append({"name": name, "mode": "lm_eval", "is_lm_eval": True, "cfg": all_lm_map[name]})
            else:
                valid = ["phase0_telemetry", "phase0_gguf", *all_lm_map.keys()]
                raise ValueError(f"Unknown task {name!r}. Valid tasks: {', '.join(valid)}")
        if bench_gguf and "phase0_gguf" not in requested:
            plan.insert(0, {"name": "phase0_gguf", "mode": "phase0_gguf", "is_lm_eval": False})
        return plan

    raw_phases = [p.strip().lower() for p in phases_arg.split(",") if p.strip()]
    if "all" in raw_phases:
        selected = {"0", "1", "2"}
    else:
        selected = set(raw_phases)
        unknown = selected - {"0", "1", "2"}
        if unknown:
            raise ValueError(f"Invalid --phase value(s): {sorted(unknown)}. Use all, 0, 1, or 2.")

    if "0" in selected and cfg.get("phase0", {}).get("enabled", True):
        plan.append({"name": "phase0_telemetry", "mode": "phase0_telemetry", "is_lm_eval": False})
        if bench_gguf:
            plan.append({"name": "phase0_gguf", "mode": "phase0_gguf", "is_lm_eval": False})

    if "1" in selected:
        for t in cfg["phases"]["phase1"]:
            plan.append({"name": t["name"], "mode": "lm_eval", "is_lm_eval": True, "cfg": t})

    if "2" in selected:
        for t in cfg["phases"]["phase2"]:
            plan.append({"name": t["name"], "mode": "lm_eval", "is_lm_eval": True, "cfg": t})

    return plan


def filter_plan_for_backend(plan: list[dict[str, Any]], backend: str) -> list[dict[str, Any]]:
    """Drop tasks incompatible with the selected execution backend (e.g. phase0_telemetry on layer_stream)."""
    if backend != "layer_stream":
        return plan
    filtered: list[dict[str, Any]] = []
    for item in plan:
        if item["mode"] == "phase0_telemetry":
            logger.info("Skipping %s (not supported in layer_stream mode; requires full GPU residency).", item["name"])
            continue
        filtered.append(item)
    return filtered


def run_worker_subprocess(
    worker_script: Path,
    config_path: Path,
    item: dict[str, Any],
    task_out_dir: Path,
    backend: str,
    smoke_limit: int | None,
) -> int:
    cmd = [
        sys.executable,
        "-u",
        str(worker_script),
        "--config",
        str(config_path),
        "--mode",
        item["mode"],
        "--out-dir",
        str(task_out_dir),
        "--backend",
        backend,
    ]
    if item["is_lm_eval"]:
        cmd.extend(["--task-name", item["name"]])
        if smoke_limit is not None:
            cmd.extend(["--smoke-limit", str(smoke_limit)])

    logger.info("Executing worker: %s", " ".join(cmd))
    task_out_dir.mkdir(parents=True, exist_ok=True)
    worker_log = task_out_dir / "worker.log"
    with open(worker_log, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        tail: list[str] = []
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            tail.append(line.rstrip("\r\n"))
            if len(tail) > 30:
                tail.pop(0)
        rc = proc.wait()
    if rc != 0 and tail:
        logger.error("[%s] Worker output tail:\n%s", item["name"], "\n".join(tail))
    return rc


def execute_teardown(cfg: dict[str, Any], cli_auto_shutdown: bool, sync_ok: bool) -> int:
    env_auto = os.environ.get("AUTO_SHUTDOWN", "").strip() in ("1", "true", "TRUE", "yes")
    should_shutdown = cli_auto_shutdown or env_auto or bool(cfg.get("teardown", {}).get("auto_shutdown", False))
    if not should_shutdown:
        return 0

    if not sync_ok:
        logger.error("Skipping auto-shutdown because remote sync did NOT succeed! Preserving instance for inspection.")
        return 2

    cmd = (os.environ.get("ON_COMPLETE_CMD") or cfg.get("teardown", {}).get("on_complete_cmd") or "").strip()
    if not cmd:
        logger.warning("Auto-shutdown requested and sync verified, but ON_COMPLETE_CMD is empty. Exiting cleanly (rc=0).")
        return 0

    logger.info("Remote sync verified. Executing teardown hook: %s", cmd)
    res = subprocess.run(cmd, shell=True, check=False)
    return res.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modular L4 benchmarking pipeline for Theunixroot/Qwen4-9B-A3B")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config")
    parser.add_argument("--phase", default="all", help="Phase(s) to run: all | 0 | 1 | 2 | 0,1")
    parser.add_argument("--tasks", default="", help="Comma-separated task names (overrides --phase)")
    parser.add_argument("--smoke-limit", type=int, default=None, help="Limit samples per lm-eval task (e.g. 20)")
    parser.add_argument("--force", action="store_true", help="Re-run tasks even if valid checkpoint exists")
    parser.add_argument("--bench-gguf", action="store_true", help="Also run optional llama-bench on Q4_K_M GGUF")
    parser.add_argument("--backend", default=None, choices=["auto", "vllm", "hf", "layer_stream"], help="Override inference backend")
    parser.add_argument("--auto-shutdown", action="store_true", help="Run ON_COMPLETE_CMD after verified sync")
    parser.add_argument("--baseline-json", default=None, help="Optional teacher baseline JSON for report comparison")
    parser.add_argument("--dry-run", action="store_true", help="Print execution plan and exit without running GPU tasks")
    args = parser.parse_args(argv)

    base_dir = Path(__file__).resolve().parent
    load_dotenv(base_dir / ".env")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg_dir = config_path.parent
    paths_cfg = cfg.get("paths", {})
    def _resolve_cfg_path(raw: str, default: str) -> Path:
        p = Path(raw or default)
        return p if p.is_absolute() else (cfg_dir / p).resolve()

    results_dir = _resolve_cfg_path(paths_cfg.get("results_dir", ""), "./results")
    logs_dir = _resolve_cfg_path(paths_cfg.get("logs_dir", ""), "./logs")
    artifacts_dir = _resolve_cfg_path(paths_cfg.get("artifacts_dir", ""), "./artifacts")
    cache_dir = _resolve_cfg_path(paths_cfg.get("cache_dir", ""), "./.cache")
    os.environ.setdefault("HF_HOME", str(cache_dir / "hf"))
    if not args.dry_run:
        results_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(None if args.dry_run else logs_dir)
    backend = args.backend or cfg.get("hardware", {}).get("backend", "auto")
    plan = build_execution_plan(cfg, args.phase, args.tasks, args.bench_gguf)
    plan = filter_plan_for_backend(plan, backend)

    sync_mgr = SyncManager(SyncConfig.from_env_and_dict(cfg.get("sync")))
    if sync_mgr.enabled and cfg.get("sync", {}).get("pull_before_run", True) and not args.dry_run:
        logger.info("Pulling existing remote checkpoints (backend=%s)...", sync_mgr.config.backend)
        sync_mgr.pull_results(results_dir)

    model_id = cfg["model"]["id"]
    logger.info(
        "Plan (%d task(s)) | model=%s | backend=%s | smoke_limit=%s | sync=%s",
        len(plan),
        model_id,
        backend,
        args.smoke_limit,
        sync_mgr.config.backend,
    )

    for item in plan:
        task_dir = results_dir / item["name"]
        res_file = task_dir / "results.json"
        cached = (not args.force) and is_valid_task_checkpoint(
            res_file,
            expected_model_id=model_id,
            expected_smoke_limit=args.smoke_limit,
            is_lm_eval=item["is_lm_eval"],
        )
        status_tag = "SKIP (cached)" if cached else "RUN"
        logger.info("  - %-18s [%s]", item["name"], status_tag)

    if args.dry_run:
        logger.info("Dry-run requested; exiting without running tasks.")
        return 0

    worker_script = base_dir / "eval_worker.py"
    failed_tasks: list[str] = []
    all_sync_ok = True

    for item in plan:
        name = item["name"]
        task_dir = results_dir / name
        res_file = task_dir / "results.json"

        if not args.force and is_valid_task_checkpoint(
            res_file,
            expected_model_id=model_id,
            expected_smoke_limit=args.smoke_limit,
            is_lm_eval=item["is_lm_eval"],
        ):
            logger.info("[%s] Valid checkpoint found at %s; skipping.", name, res_file)
            continue

        rc = run_worker_subprocess(
            worker_script=worker_script,
            config_path=config_path,
            item=item,
            task_out_dir=task_dir,
            backend=backend,
            smoke_limit=args.smoke_limit,
        )
        if rc != 0:
            logger.error("[%s] Failed with exit code %d", name, rc)
            failed_tasks.append(name)
        else:
            logger.info("[%s] Completed successfully.", name)

        # Incremental sync after EVERY task (even on partial failure, to preserve logs)
        if sync_mgr.enabled:
            ok_res = sync_mgr.push_dir(task_dir, f"results/{name}")
            ok_log = sync_mgr.push_dir(logs_dir, "logs")
            if not (ok_res and ok_log):
                all_sync_ok = False
                logger.warning("[%s] Incremental sync reported an error.", name)

    # Generate publication artifacts from whatever completed JSONs are present
    baseline_path: Path | None = None
    if args.baseline_json:
        baseline_path = Path(args.baseline_json)
    elif cfg.get("teacher", {}).get("baseline_json"):
        cand = Path(cfg["teacher"]["baseline_json"])
        if not cand.is_absolute():
            cand = config_path.parent / cand
        if cand.exists():
            baseline_path = cand

    generate_all_reports(
        results_dir=results_dir,
        artifacts_dir=artifacts_dir,
        config=cfg,
        baseline_path=baseline_path,
    )

    if sync_mgr.enabled:
        ok_art = sync_mgr.push_dir(artifacts_dir, "artifacts")
        ok_log = sync_mgr.push_dir(logs_dir, "logs")
        all_sync_ok = all_sync_ok and ok_art and ok_log

    if failed_tasks:
        logger.error("Benchmark run finished with failed tasks: %s", ", ".join(failed_tasks))
        # Still do NOT trigger auto-shutdown unless sync succeeded and user requested it?
        # Even safer: only teardown cleanly if no tasks failed OR let cloud-init handle hard max_minutes.
        # However, spot/CI teardown on verified sync is handled cleanly here:
        if args.auto_shutdown:
            execute_teardown(cfg, args.auto_shutdown, all_sync_ok)
        return 1

    teardown_rc = execute_teardown(cfg, args.auto_shutdown, all_sync_ok)
    return teardown_rc


if __name__ == "__main__":
    sys.exit(main())
