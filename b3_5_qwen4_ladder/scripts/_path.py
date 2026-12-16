"""Añade b3_5_qwen4_ladder/ al sys.path para importar el paquete `ladder` desde scripts/."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
