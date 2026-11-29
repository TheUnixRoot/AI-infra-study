import bisect
import hashlib
import time

from _gym import SLOWDOWN, GymTestCase


def pos(label: str) -> int:
    """Función de posición del enunciado (referencia independiente de la solución)."""
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big")


def model_points(nodes: dict, vnodes: int):
    """Puntos (posición, nodo) ordenados, construidos directamente de la definición del enunciado."""
    return sorted((pos(f"{name}#{i}"), name) for name, w in nodes.items() for i in range(vnodes * w))


def model_get_nodes(points, key: str, n: int) -> list:
    positions = [p for p, _ in points]
    start = bisect.bisect_left(positions, pos(key)) % len(points)
    out: list = []
    for step in range(len(points)):
        owner = points[(start + step) % len(points)][1]
        if owner not in out:
            out.append(owner)
            if len(out) == n:
                break
    return out


def loads(ring, keys) -> dict:
    counts: dict = {}
    for k in keys:
        owner = ring.get_node(k)
        counts[owner] = counts.get(owner, 0) + 1
    return counts


def max_deviation(counts: dict, names, total: int) -> float:
    mean = total / len(names)
    return max(abs(counts.get(n, 0) - mean) / mean for n in names)


def prefixes(n: int, tag: str = "prefix") -> list:
    return [f"{tag}-{i}" for i in range(n)]


class TestHashRing(GymTestCase):
    PROBLEM = "p28_consistent_hash_ring"

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        ring = self.m.HashRing(["vllm-0", "vllm-1", "vllm-2"])
        self.expect(ring.get_node("You are a helpful assistant."), "vllm-0")
        self.expect(ring.get_nodes("You are a helpful assistant.", 2), ["vllm-0", "vllm-2"])
        self.expect(ring.get_node("tenant-42/doc-7"), "vllm-1")
        self.expect(ring.get_nodes("tenant-42/doc-7", 5), ["vllm-1", "vllm-0", "vllm-2"])
        keys = prefixes(4000, "ej")
        before = {k: ring.get_node(k) for k in keys}
        ring.add_node("vllm-3")
        moved = [k for k in keys if ring.get_node(k) != before[k]]
        self.assertTrue(moved and all(ring.get_node(k) == "vllm-3" for k in moved), "las claves solo pueden moverse hacia el nodo nuevo")
        ring.remove_node("vllm-0")
        self.expect("vllm-0" in ring, False)

    def test_02_coincide_con_la_definicion_exacta(self):
        """get_node y get_nodes coinciden con la definición del enunciado (SHA-256, `#i`, sentido horario, wrap-around)."""
        keys = [f"user-{i}/prompt" for i in range(300)]
        for weights, vnodes in (({"a": 1, "b": 1, "c": 1}, 1), ({"a": 1, "b": 1, "c": 1}, 4),
                                ({"a": 1, "b": 2, "c": 3, "d": 1}, 7), ({"n0": 1, "n1": 1, "n2": 1, "n3": 1, "n4": 1}, 1)):
            ring = self.m.HashRing(vnodes=vnodes)
            for name, w in weights.items():
                ring.add_node(name, weight=w)
            points = model_points(weights, vnodes)
            if vnodes == 1 and len(weights) == 3:  # el test cubre el wrap-around (claves por encima del último punto)
                self.assertTrue(any(pos(k) > points[-1][0] for k in keys))
            for k in keys:
                for n in (1, 2, 3, 10):
                    want = model_get_nodes(points, k, min(n, len(weights)))
                    got = ring.get_nodes(k, n)
                    if got != want:
                        self.fail(f"con nodos={weights}, vnodes={vnodes}: get_nodes({k!r}, {n}) = {got}, esperado {want}")
                    self.expect(ring.get_node(k), want[0], key=k, nodos=weights, vnodes=vnodes)

    def test_03_clave_exactamente_en_un_nodo_virtual(self):
        """Una clave cuya posición coincide con un nodo virtual pertenece a ese nodo (`>=`, no `>`)."""
        ring = self.m.HashRing(["a", "b", "c"], vnodes=20)
        for name in "abc":
            for i in range(20):
                label = f"{name}#{i}"  # pos(label) == posición del nodo virtual
                self.expect(ring.get_node(label), name, key=label)

    def test_04_determinismo_e_independencia_del_orden(self):
        """Mismo resultado repitiendo, cambiando el orden de alta o quitando y volviendo a añadir un nodo."""
        keys = prefixes(1500)
        r1 = self.m.HashRing(["a", "b", "c", "d"])
        r2 = self.m.HashRing(["d", "b", "a", "c"])
        r3 = self.m.HashRing(vnodes=100)
        for name in ("c", "a", "d", "b"):
            r3.add_node(name)
        a1 = [r1.get_node(k) for k in keys]
        self.expect([r1.get_node(k) for k in keys], a1)  # repetible
        self.expect([r2.get_node(k) for k in keys], a1)
        self.expect([r3.get_node(k) for k in keys], a1)
        r1.remove_node("b")
        r1.add_node("b")
        self.expect([r1.get_node(k) for k in keys], a1)  # quitar y re-añadir restituye el reparto

    def test_05_anillo_vacio(self):
        """Un anillo vacío (desde el principio o tras quitar todos los nodos) lanza EmptyRingError."""
        ring = self.m.HashRing()
        with self.assertRaises(self.m.EmptyRingError):
            ring.get_node("k")
        with self.assertRaises(self.m.EmptyRingError):
            ring.get_nodes("k", 2)
        self.assertTrue(issubclass(self.m.EmptyRingError, LookupError))
        ring.add_node("solo")
        self.expect(ring.get_node("k"), "solo")
        ring.remove_node("solo")
        with self.assertRaises(self.m.EmptyRingError):
            ring.get_node("k")
        self.expect((len(ring), ring.nodes()), (0, []))

    def test_06_get_nodes_para_replicas(self):
        """get_nodes devuelve nodos distintos, el primero es get_node, y se recorta al número de nodos."""
        ring = self.m.HashRing([f"n{i}" for i in range(5)], vnodes=50)
        for k in prefixes(300, "rep"):
            for n in (1, 2, 3, 5):
                got = ring.get_nodes(k, n)
                self.expect(len(got), n, key=k, n=n)
                self.expect(len(set(got)), n, key=k, n=n)
                self.expect(got[0], ring.get_node(k), key=k, n=n)
                self.expect(ring.get_nodes(k, 5)[:n], got, key=k, n=n)  # los prefijos coinciden
            self.expect(len(ring.get_nodes(k, 99)), 5, key=k)
        single = self.m.HashRing(["x"])
        self.expect(single.get_nodes("k", 3), ["x"])
        for bad in (0, -1):
            with self.assertRaises(ValueError, msg=f"get_nodes(n={bad}) debería lanzar ValueError"):
                ring.get_nodes("k", bad)

    def test_07_failover_el_segundo_pasa_a_primero(self):
        """Si cae el primario de una clave, su nuevo dueño es el que era su segunda réplica."""
        nodes = [f"n{i}" for i in range(6)]
        ring = self.m.HashRing(nodes, vnodes=60)
        keys = prefixes(600, "fo")
        plan = {k: ring.get_nodes(k, 2) for k in keys}
        victim = "n2"
        ring.remove_node(victim)
        for k in keys:
            primary, secondary = plan[k]
            expected = secondary if primary == victim else primary
            self.expect(ring.get_node(k), expected, key=k, plan=plan[k])

    def test_08_equilibrio_con_100_vnodes(self):
        """Con 100 nodos virtuales por nodo, 1 000 y 10 000 claves quedan razonablemente equilibradas."""
        for n_nodes in (4, 5, 8):
            names = [f"node-{i}" for i in range(n_nodes)]
            ring = self.m.HashRing(names, vnodes=100)
            for total, tolerance in ((1_000, 0.35), (10_000, 0.30)):
                counts = loads(ring, prefixes(total))
                dev = max_deviation(counts, names, total)
                self.assertEqual(sum(counts.values()), total)
                self.assertLessEqual(dev, tolerance, f"{n_nodes} nodos, {total} claves: el nodo más cargado/descargado se desvía "
                                                      f"un {dev:.0%} de la media (máximo tolerado {tolerance:.0%}); carga: {counts}")

    def test_09_mas_nodos_virtuales_mejoran_el_reparto(self):
        """Con 1 nodo virtual por nodo el reparto es mucho peor que con 100."""
        names = [f"node-{i}" for i in range(6)]
        keys = prefixes(8000)
        dev1 = max_deviation(loads(self.m.HashRing(names, vnodes=1), keys), names, len(keys))
        dev100 = max_deviation(loads(self.m.HashRing(names, vnodes=100), keys), names, len(keys))
        self.assertGreater(dev1, 2 * dev100, f"vnodes=1 -> {dev1:.0%} de desviación; vnodes=100 -> {dev100:.0%}")

    def test_10_alta_de_nodo_mueve_una_fraccion_y_solo_hacia_el_nuevo(self):
        """Añadir un nodo mueve ≈ 1/(N+1) de las claves y solo hacia el nodo nuevo."""
        keys = prefixes(10_000)
        for n in (4, 9):
            ring = self.m.HashRing([f"node-{i}" for i in range(n)], vnodes=100)
            before = {k: ring.get_node(k) for k in keys}
            ring.add_node("node-new")
            after = {k: ring.get_node(k) for k in keys}
            moved = [k for k in keys if before[k] != after[k]]
            bad = [k for k in moved if after[k] != "node-new"]
            self.assertFalse(bad, f"{len(bad)} claves se movieron hacia un nodo que no es el nuevo (p. ej. {bad[:2]})")
            frac, ideal = len(moved) / len(keys), 1 / (n + 1)
            self.assertTrue(0.5 * ideal <= frac <= 1.5 * ideal, f"con {n} nodos + 1 se movió el {frac:.1%}; lo esperado ≈ {ideal:.1%}")

    def test_11_baja_de_nodo_solo_mueve_sus_claves(self):
        """Quitar un nodo solo reasigna las claves que eran suyas, repartidas entre los demás."""
        keys = prefixes(10_000)
        names = [f"node-{i}" for i in range(4)]
        ring = self.m.HashRing(names, vnodes=100)
        before = {k: ring.get_node(k) for k in keys}
        ring.remove_node("node-1")
        after = {k: ring.get_node(k) for k in keys}
        for k in keys:
            if before[k] == "node-1":
                self.assertNotEqual(after[k], "node-1")
            elif before[k] != after[k]:
                self.fail(f"la clave {k!r} no era del nodo eliminado pero cambió de {before[k]} a {after[k]}")
        heirs = {after[k] for k in keys if before[k] == "node-1"}
        self.expect(heirs, {"node-0", "node-2", "node-3"})  # con nodos virtuales el reparto es entre todos los restantes
        self.expect(("node-1" in ring, len(ring), ring.nodes()), (False, 3, ["node-0", "node-2", "node-3"]))

    def test_12_pesos(self):
        """Un nodo de peso w recibe ≈ w veces más claves que uno de peso 1."""
        ring = self.m.HashRing(vnodes=100)
        weights = {"a": 1, "b": 1, "c": 2, "d": 4}
        for name, w in weights.items():
            ring.add_node(name, weight=w)
        keys = prefixes(10_000)
        counts = loads(ring, keys)
        total_w = sum(weights.values())
        for name, w in weights.items():
            ideal = len(keys) * w / total_w
            self.assertLessEqual(abs(counts.get(name, 0) - ideal) / ideal, 0.30,
                                 f"el nodo {name} (peso {w}) recibió {counts.get(name, 0)} claves; ideal ≈ {ideal:.0f}")

    def test_13_validacion_y_errores(self):
        """Duplicados (ValueError), baja de un nodo desconocido (KeyError) y parámetros inválidos."""
        ring = self.m.HashRing(["a", "b"])
        keys = prefixes(200)
        snapshot = [ring.get_node(k) for k in keys]
        with self.assertRaises(ValueError):
            ring.add_node("a")
        for bad in (0, -1, 1.5):
            with self.assertRaises(ValueError, msg=f"add_node(weight={bad!r}) debería lanzar ValueError"):
                ring.add_node("c", weight=bad)
        with self.assertRaises(KeyError):
            ring.remove_node("zzz")
        self.expect([ring.get_node(k) for k in keys], snapshot)  # los errores no modifican el anillo
        self.expect(ring.nodes(), ["a", "b"])
        for bad in (0, -3, 2.5):
            with self.assertRaises(ValueError, msg=f"vnodes={bad!r} debería lanzar ValueError"):
                self.m.HashRing(["a"], vnodes=bad)

    def test_14_nodes_len_y_contains(self):
        """nodes() en orden de alta, len() cuenta nodos (no puntos), `in` consulta por nombre."""
        ring = self.m.HashRing(["z", "a"], vnodes=10)
        ring.add_node("m", weight=3)
        self.expect(ring.nodes(), ["z", "a", "m"])
        self.expect(len(ring), 3)
        self.expect(("a" in ring, "m" in ring, "q" in ring), (True, True, False))
        ring.remove_node("a")
        self.expect(ring.nodes(), ["z", "m"])

    def test_99_rendimiento(self):
        """50 nodos × 100 nodos virtuales, 200 000 consultas y 20 altas/bajas: exige búsqueda binaria."""
        budget = 6.0
        keys = prefixes(200_000, "prompt-prefix")
        t0 = time.perf_counter()
        with self.time_limit(budget, "construir el anillo y hacer 200 000 consultas"):
            ring = self.m.HashRing([f"node-{i}" for i in range(50)], vnodes=100)
            for start in range(0, len(keys), 20_000):
                for k in keys[start:start + 20_000]:
                    ring.get_node(k)
                if time.perf_counter() - t0 > budget * SLOWDOWN:
                    self.fail("Demasiado lento: las consultas no escalan con el número de nodos virtuales. "
                              "Revisa la complejidad esperada del enunciado.")
            for i in range(20):
                ring.add_node(f"extra-{i}")
            for i in range(20):
                ring.remove_node(f"extra-{i}")
        self.expect(len(ring), 50)
        self.assertIn(ring.get_node("x"), ring.nodes())
