"""Compatibilidad de torch.distributed en Windows: TCPStore sin libuv.

Desde PyTorch 2.4 el servidor de ``TCPStore`` usa libuv por defecto; el tutorial oficial "Introduction to Libuv
TCPStore Backend" documenta tres formas de volver al backend antiguo: ``use_libuv=False`` (argumento), ``use_libuv=0``
en el ``init_method`` y ``USE_LIBUV=0`` (variable de entorno, la de menor prioridad). Las ruedas de Windows se compilan
sin libuv (lo dice el propio error y el comentario de ``torch/distributed/rendezvous.py``: "PyTorch is built without
libuv support on windows"). Comprobado en este portátil (Windows 10, torch 2.14.1+cu126):

- ``init_process_group("gloo")`` con ``env://`` y procesos lanzados a mano (lo que hace el LocalExecutor) FUNCIONA:
  ``torch/distributed/rendezvous.py`` ya usa ``USE_LIBUV=0`` por defecto en ``win32``.
- ``torchrun`` NO funciona ni con ``USE_LIBUV=0``: los rendezvous ``c10d``/``static`` y el cliente del *agent store*
  construyen ``TCPStore(...)`` sin pasar ``use_libuv`` y fallan con
  ``DistStoreError: use_libuv was requested but PyTorch was built without libuv support``.

``patch_tcpstore()`` sustituye ``TCPStore`` (solo en Windows) por una subclase que fuerza ``use_libuv=False``. Lo usan
``torchrun_win.py`` (el lanzador) y ``train_ddp.py`` (los workers). En Linux no hace nada.
"""
from __future__ import annotations

import importlib
import sys


def patch_tcpstore() -> bool:
    if sys.platform != "win32":
        return False
    import torch.distributed as dist
    base = dist.TCPStore
    if getattr(base, "_mlp_no_libuv", False):
        return True

    class TCPStoreNoLibuv(base):  # type: ignore[misc, valid-type]
        _mlp_no_libuv = True

        def __init__(self, *args, **kwargs):
            kwargs["use_libuv"] = False
            super().__init__(*args, **kwargs)

    # Ojo: ``torch.distributed.rendezvous`` como atributo es la FUNCIÓN rendezvous; el módulo hay que pedirlo por nombre.
    mods = [dist] + [importlib.import_module(m) for m in (
        "torch.distributed.rendezvous",
        "torch.distributed.elastic.rendezvous.c10d_rendezvous_backend",
        "torch.distributed.elastic.rendezvous.static_tcp_rendezvous")]
    for m in mods:
        m.TCPStore = TCPStoreNoLibuv
    return True
