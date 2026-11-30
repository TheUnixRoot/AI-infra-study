"""``torchrun`` que funciona también en Windows (mismos argumentos que torchrun; ver win_compat.py).

    python training/torchrun_win.py --standalone --nproc-per-node=2 --max-restarts=1 training/train_ddp.py --crash-at-step 12
    # en Linux/WSL2 es equivalente a:  torchrun --standalone --nproc-per-node=2 --max-restarts=1 training/train_ddp.py ...
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import win_compat  # noqa: E402

win_compat.patch_tcpstore()

from torch.distributed import run  # noqa: E402

if __name__ == "__main__":
    sys.exit(run.main())
