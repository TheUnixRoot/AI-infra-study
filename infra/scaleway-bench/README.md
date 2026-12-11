# `infra/scaleway-bench` — Scaleway L4 (24 GB) Runner for Qwen4-9B-A3B Benchmarks

Reuses the hard-cap Terraform + Object Storage + self-termination architecture from [`infra/scaleway-train/`](../scaleway-train/README.md), tailored for `Theunixroot/Qwen4-9B-A3B` on **NVIDIA `L4-1-24G`** (`0.7875 EUR/h` reference) within a **7 EUR budget**.

## Budget Plan (<= 7 EUR total)

| Run (`-Tanda`) | GPU SKU | `max_minutes` | `boot_overhead` | Worst-Case Cap (`max_eur`) | Purpose |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `qwen4_l4_smoke` | `L4-1-24G` | 35 min | 10 min | **0.59 EUR** (`max_eur=0.75`) | Full pipeline smoke test (`--smoke-limit 20`) |
| `qwen4_l4_full` | `L4-1-24G` | 240 min | 10 min | **3.28 EUR** (`max_eur=4.00`) | Complete Phase 0 + 1 + 2 BF16 evaluation |
| **Combined worst case** | — | — | — | **~3.87 EUR** (<= 7.00 EUR) | Leaves > 3 EUR safety margin |

## Step-by-Step Commands (Run from PowerShell)

```powershell
# 0. Set Scaleway credentials in your shell (never committed)
$env:SCW_ACCESS_KEY = "..."
$env:SCW_SECRET_KEY = "..."
$env:SCW_DEFAULT_ORGANIZATION_ID = "..."

# 1. Free check: GPU stock and quota (0 EUR)
.\infra\scaleway-bench\run.ps1 -Preflight

# 2. Free check: Terraform plan for smoke run (0 EUR)
.\infra\scaleway-bench\run.ps1 -Plan -Tanda qwen4_l4_smoke

# 3. Launch smoke run (<= 0.75 EUR hard cap)
.\infra\scaleway-bench\run.ps1 -Up -Tanda qwen4_l4_smoke

# 4. Monitor and retrieve smoke results
.\infra\scaleway-bench\run.ps1 -Status
.\infra\scaleway-bench\run.ps1 -Logs
.\infra\scaleway-bench\run.ps1 -Fetch -Tanda qwen4_l4_smoke
.\infra\scaleway-bench\run.ps1 -Destroy -Tanda qwen4_l4_smoke

# 5. Launch full run after verifying smoke results (<= 4.00 EUR hard cap)
.\infra\scaleway-bench\run.ps1 -Plan -Tanda qwen4_l4_full
.\infra\scaleway-bench\run.ps1 -Up -Tanda qwen4_l4_full
.\infra\scaleway-bench\run.ps1 -Fetch -Tanda qwen4_l4_full
.\infra\scaleway-bench\run.ps1 -Destroy -Tanda qwen4_l4_full

# 6. Final sanity check: 0 servers alive
.\infra\scaleway-bench\run.ps1 -Verify
```

> **Important (PowerShell 5.1 & Scaleway rules):** Never pipe `run.ps1` or `terraform` through `2>&1` with `$ErrorActionPreference = "Stop"`, and always verify `0 servers, 0 volumes, 0 IPs` after `-Destroy`.
