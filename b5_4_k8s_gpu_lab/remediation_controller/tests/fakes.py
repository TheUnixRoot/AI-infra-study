"""Cliente de Kubernetes falso para testear el controlador sin clúster."""
from __future__ import annotations

import copy

from remediation_common import NodeView


class FakeKubeAPI:
    def __init__(self, nodes: dict[str, NodeView], fail_on: set[tuple[str, str]] | None = None):
        self.nodes = copy.deepcopy(nodes)
        self.events: list[dict] = []
        self.calls: list[tuple[str, str]] = []
        self.fail_on = fail_on or set()  # {(método, nodo)} que lanzan RuntimeError

    def _maybe_fail(self, method: str, node: str) -> None:
        self.calls.append((method, node))
        if (method, node) in self.fail_on:
            raise RuntimeError(f"apiserver timeout ({method} {node})")

    def list_nodes(self) -> dict[str, NodeView]:
        return copy.deepcopy(self.nodes)

    def cordon(self, node: str) -> None:
        self._maybe_fail("cordon", node)
        self.nodes[node].unschedulable = True

    def set_taints(self, node: str, taints: list[dict]) -> None:
        self._maybe_fail("set_taints", node)
        self.nodes[node].taints = copy.deepcopy(taints)

    def create_event(self, body: dict) -> None:
        node = body.get("involvedObject", {}).get("name", "?")
        self._maybe_fail("create_event", node)
        self.events.append(copy.deepcopy(body))
