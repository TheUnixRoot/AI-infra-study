"""Simulacro minimo de `aws s3` (sync / ls / cp / rm) contra un directorio local ($FAKE_BUCKET), SOLO para probar run.ps1
(-Fetch, -ClearOut, -Destroy) sin red ni credenciales. Mapea s3://<bucket>/<clave> -> $FAKE_BUCKET/<clave>."""
import fnmatch, os, shutil, sys
from pathlib import Path

ROOT = Path(os.environ["FAKE_BUCKET"])
a = sys.argv[1:]
excl, pos, i = [], [], 0
while i < len(a):
    if a[i] == "--endpoint-url":
        i += 2
        continue
    if a[i] == "--exclude":
        excl.append(a[i + 1]); i += 2
        continue
    if a[i].startswith("--"):
        i += 1
        continue
    pos.append(a[i]); i += 1
cmd, args = pos[1], pos[2:]


def local(s3):  # s3://bucket/key -> ROOT/key
    return ROOT / s3.split("/", 3)[3]


if cmd == "sync":
    src, dest = local(args[0]), Path(args[1])
    for f in src.rglob("*"):
        if f.is_file() and not any(fnmatch.fnmatch(f.name, e) for e in excl):
            t = dest / f.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
elif cmd == "ls":
    d = local(args[0])
    for f in sorted(d.iterdir()) if d.exists() else []:
        if f.is_file():
            print(f"2026-12-06 12:00:00 {f.stat().st_size:>12} {f.name}")
elif cmd == "rm":
    shutil.rmtree(local(args[0]), ignore_errors=True)
elif cmd == "cp":
    src, dest = local(args[0]), (local(args[1]) if args[1].startswith("s3://") else Path(args[1]))   # s3->local y s3->s3 (copia en el bucket)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
else:
    sys.exit(2)
