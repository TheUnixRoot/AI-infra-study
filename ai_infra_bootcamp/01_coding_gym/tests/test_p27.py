import math
import random
import time

from _gym import SLOWDOWN, FakeClock, GymTestCase

INF = math.inf
STAT_KEYS = {"hits", "misses", "evictions", "expirations", "hit_rate"}


class NaiveModel:
    """Modelo ingenuo O(n) de la especificación del enunciado (lista ordenada de menos a más reciente)."""

    def __init__(self, capacity, ttl):
        self.capacity, self.ttl = capacity, INF if ttl is None else ttl
        self.items = []  # [clave, valor, caducidad]
        self.hits = self.misses = self.evictions = self.expirations = 0

    def _find(self, key):
        for i, item in enumerate(self.items):
            if item[0] == key:
                return i
        return -1

    def get(self, key, now):
        i = self._find(key)
        if i < 0:
            self.misses += 1
            return None
        item = self.items[i]
        if now >= item[2]:
            del self.items[i]
            self.expirations += 1
            self.misses += 1
            return None
        self.items.append(self.items.pop(i))
        self.hits += 1
        return item[1]

    def put(self, key, value, now, ttl=None):
        expires = now + (self.ttl if ttl is None else ttl)
        i = self._find(key)
        if i >= 0:
            if now >= self.items[i][2]:
                self.expirations += 1
            del self.items[i]
        elif len(self.items) >= self.capacity:
            victim = self.items.pop(0)
            if now >= victim[2]:
                self.expirations += 1
            else:
                self.evictions += 1
        self.items.append([key, value, expires])

    def delete(self, key, now):
        i = self._find(key)
        if i < 0:
            return False
        item = self.items.pop(i)
        if now >= item[2]:
            self.expirations += 1
            return False
        return True

    def contains(self, key, now):
        i = self._find(key)
        return i >= 0 and now < self.items[i][2]

    def purge(self, now):
        dead = [it for it in self.items if now >= it[2]]
        self.items = [it for it in self.items if now < it[2]]
        self.expirations += len(dead)
        return len(dead)

    def stats(self):
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses, "evictions": self.evictions,
                "expirations": self.expirations, "hit_rate": self.hits / total if total else 0.0}


class TestLRUCacheTTL(GymTestCase):
    PROBLEM = "p27_lru_ttl_cache"

    def make(self, capacity=3, ttl=None, start=0.0):
        clock = FakeClock(start)
        return self.m.LRUCacheTTL(capacity, ttl, time_fn=clock), clock

    def test_01_ejemplos_del_enunciado(self):
        """Los ejemplos del enunciado."""
        cache, clock = self.make(2, 10)
        cache.put("a", 1)
        cache.put("b", 2)
        self.expect(cache.get("a"), 1)
        cache.put("c", 3)
        self.expect(cache.get("b"), None)
        clock.advance(10)
        self.expect(cache.get("a"), None)
        self.expect(len(cache), 1)
        self.expect(cache.purge_expired(), 1)
        self.expect(cache.stats(), {"hits": 1, "misses": 2, "evictions": 1, "expirations": 2, "hit_rate": 1 / 3})

        cache, clock = self.make(2, 10)
        cache.put("x", 1, ttl=2)
        cache.put("y", 2, ttl=math.inf)
        cache.put("z", 3)
        clock.advance(2)
        self.expect(("x" in cache, "y" in cache, "z" in cache), (False, True, True))

    def test_02_expulsa_la_menos_recientemente_usada(self):
        """Al llenarse se expulsa la menos reciente; `get` y `put` sobre una clave existente la refrescan."""
        cache, _ = self.make(3)
        for k in "abc":
            cache.put(k, k.upper())
        cache.get("a")  # orden de menos a más reciente: b, c, a
        cache.put("d", "D")  # expulsa b
        self.expect([k in cache for k in "abcd"], [True, False, True, True])
        cache.put("c", "C2")  # actualizar refresca: orden a, d, c
        cache.put("e", "E")  # expulsa a
        self.expect([k in cache for k in "acde"], [False, True, True, True])
        self.expect(cache.get("c"), "C2")
        self.expect(len(cache), 3)
        self.expect(cache.stats()["evictions"], 2)

    def test_03_contains_y_len_no_refrescan_ni_cuentan(self):
        """`in` y `len` no cambian recencia ni contadores."""
        cache, _ = self.make(2)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertIn("a", cache)  # no debe refrescar a «a»
        self.assertNotIn("zzz", cache)
        cache.put("c", 3)  # expulsa «a» (sigue siendo la menos reciente)
        self.expect(("a" in cache, "b" in cache, "c" in cache), (False, True, True))
        self.expect(cache.stats(), {"hits": 0, "misses": 0, "evictions": 1, "expirations": 0, "hit_rate": 0.0})

    def test_04_ttl_exacto_y_get_no_refresca_el_ttl(self):
        """Caduca justo en t+ttl y `get` no alarga la vida de la entrada."""
        cache, clock = self.make(3, 10)
        cache.put("k", "v")
        clock.advance(9.5)
        self.expect(cache.get("k"), "v")  # vivo (hit)
        clock.advance(0.5)  # t=10: ttl cumplido aunque se leyó hace un momento
        self.expect(cache.get("k", "gone"), "gone")
        self.expect(cache.stats(), {"hits": 1, "misses": 1, "evictions": 0, "expirations": 1, "hit_rate": 0.5})

    def test_05_put_reinicia_el_ttl(self):
        """Reinsertar una clave viva reinicia su TTL (y su valor)."""
        cache, clock = self.make(3, 10)
        cache.put("k", 1)
        clock.advance(8)
        cache.put("k", 2)  # caduca ahora en t=18
        clock.advance(8)  # t=16
        self.expect(cache.get("k"), 2)
        clock.advance(2)  # t=18
        self.expect(cache.get("k"), None)

    def test_06_ttl_por_entrada_y_por_defecto(self):
        """TTL por entrada, TTL por defecto, `None` = defecto de la caché y `math.inf` = no caduca."""
        cache, clock = self.make(5, 10)
        cache.put("corta", 1, ttl=3)
        cache.put("larga", 2, ttl=100)
        cache.put("inf", 3, ttl=math.inf)
        cache.put("defecto", 4)
        cache.put("defecto2", 5, ttl=None)
        clock.advance(3)
        self.expect([k in cache for k in ("corta", "larga", "inf", "defecto", "defecto2")], [False, True, True, True, True])
        clock.advance(7)  # t=10
        self.expect([k in cache for k in ("larga", "inf", "defecto", "defecto2")], [True, True, False, False])
        clock.advance(10_000)
        self.expect([k in cache for k in ("larga", "inf")], [False, True])

        sin_ttl, clock2 = self.make(2)  # ttl=None: no caduca nunca
        sin_ttl.put("a", 1)
        clock2.advance(10**9)
        self.expect(sin_ttl.get("a"), 1)
        sin_ttl.put("b", 2, ttl=5)  # pero se puede dar TTL a una entrada concreta
        clock2.advance(5)
        self.expect(sin_ttl.get("b"), None)

    def test_07_expiracion_perezosa_len_y_purge(self):
        """Las caducadas siguen en len() hasta que algo las retira; purge_expired las retira y cuenta."""
        cache, clock = self.make(5, 10)
        cache.put("a", 1)
        cache.put("b", 2, ttl=20)
        cache.put("c", 3)
        cache.put("d", 4, ttl=math.inf)
        clock.advance(10)
        self.expect(len(cache), 4)  # a y c están caducadas pero no retiradas
        self.expect(("a" in cache, "b" in cache, "c" in cache, "d" in cache), (False, True, False, True))
        self.expect(len(cache), 4)  # `in` no retira nada
        self.expect(cache.stats()["expirations"], 0)
        self.expect(cache.purge_expired(), 2)
        self.expect(len(cache), 2)
        self.expect(cache.stats()["expirations"], 2)
        self.expect(cache.purge_expired(), 0)
        clock.advance(10)
        self.expect(cache.purge_expired(), 1)  # b (t=0 + 20)
        self.expect(sorted(k for k in "abcd" if k in cache), ["d"])

    def test_08_stats_hits_misses_y_hit_rate(self):
        """stats(): claves exactas, hit_rate = 0.0 sin accesos, solo `get` cuenta, devuelve una copia."""
        cache, _ = self.make(2)
        self.expect(cache.stats(), {"hits": 0, "misses": 0, "evictions": 0, "expirations": 0, "hit_rate": 0.0})
        self.assertIsInstance(cache.stats()["hit_rate"], float)
        cache.put("a", 1)
        "a" in cache  # noqa: B015 - no cuenta
        cache.delete("a")  # no cuenta
        self.expect(cache.stats()["hit_rate"], 0.0)
        cache.put("a", 1)
        cache.get("a")
        cache.get("a")
        cache.get("a")
        cache.get("nope")
        snap = cache.stats()
        self.expect(set(snap), STAT_KEYS)
        self.expect(snap, {"hits": 3, "misses": 1, "evictions": 0, "expirations": 0, "hit_rate": 0.75})
        snap["hits"] = 999  # modificar la copia no puede afectar a la caché
        self.expect(cache.stats()["hits"], 3)

    def test_09_expulsar_una_caducada_cuenta_como_expiration(self):
        """Si la víctima LRU ya había caducado cuenta como expiration; si estaba viva, como eviction."""
        cache, clock = self.make(2)
        cache.put("vieja", 1, ttl=5)
        cache.put("nueva", 2, ttl=100)
        clock.advance(6)
        cache.put("otra", 3)  # llena: la víctima es «vieja» (LRU), que ya caducó
        self.expect(cache.stats(), {"hits": 0, "misses": 0, "evictions": 0, "expirations": 1, "hit_rate": 0.0})
        self.expect(("vieja" in cache, "nueva" in cache, "otra" in cache), (False, True, True))
        cache.put("ultima", 4)  # la víctima es «nueva», viva
        self.expect(cache.stats(), {"hits": 0, "misses": 0, "evictions": 1, "expirations": 1, "hit_rate": 0.0})

    def test_10_put_sobre_clave_caducada(self):
        """Un put sobre una clave caducada cuenta una expiration y no expulsa a nadie."""
        cache, clock = self.make(2, 5)
        cache.put("a", 1)
        cache.put("b", 2, ttl=100)
        clock.advance(5)
        cache.put("a", 10)  # «a» estaba caducada: se cuenta y se re-inserta; no hay expulsión
        self.expect(cache.stats(), {"hits": 0, "misses": 0, "evictions": 0, "expirations": 1, "hit_rate": 0.0})
        self.expect(len(cache), 2)
        self.expect(cache.get("a"), 10)
        self.expect(cache.get("b"), 2)

    def test_11_delete(self):
        """delete: True si estaba viva; False si no existía o ya había caducado (esta se cuenta como expiration)."""
        cache, clock = self.make(3, 10)
        cache.put("a", 1)
        cache.put("b", 2)
        self.expect(cache.delete("a"), True)
        self.expect(cache.delete("a"), False)
        self.expect("a" in cache, False)
        self.expect(len(cache), 1)
        clock.advance(10)
        self.expect(cache.delete("b"), False)  # caducada
        self.expect(len(cache), 0)
        self.expect(cache.stats(), {"hits": 0, "misses": 0, "evictions": 0, "expirations": 1, "hit_rate": 0.0})
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        cache.delete("a")  # liberar hueco: ahora cabe «d» sin expulsar
        cache.put("d", 4)
        self.expect(cache.stats()["evictions"], 0)
        self.expect(len(cache), 3)

    def test_12_valores_none_default_y_tipos_de_clave(self):
        """Un valor None guardado es un hit; `default` solo se devuelve en un miss; claves hashables variadas."""
        cache, _ = self.make(4)
        cache.put("n", None)
        self.expect(cache.get("n", "DEFAULT"), None)
        self.expect(cache.get("ausente", "DEFAULT"), "DEFAULT")
        cache.put(("t", 1), "tupla")
        cache.put(42, "int")
        cache.put(frozenset({1}), "fs")
        self.expect([cache.get(("t", 1)), cache.get(42), cache.get(frozenset({1}))], ["tupla", "int", "fs"])
        self.expect((cache.stats()["hits"], cache.stats()["misses"]), (4, 1))

    def test_13_capacidad_uno(self):
        """Capacidad 1: cada clave nueva expulsa a la anterior; reinsertar la misma no expulsa."""
        cache, _ = self.make(1)
        cache.put("a", 1)
        cache.put("a", 2)
        self.expect(cache.stats()["evictions"], 0)
        cache.put("b", 3)
        self.expect(("a" in cache, "b" in cache, len(cache)), (False, True, 1))
        self.expect(cache.stats()["evictions"], 1)

    def test_14_validacion_de_parametros(self):
        """capacity < 1 o no entera, ttl <= 0 o NaN (constructor y put) lanzan ValueError."""
        for cap in (0, -1, 2.5, "3"):
            with self.assertRaises(ValueError, msg=f"capacity={cap!r} debería lanzar ValueError"):
                self.m.LRUCacheTTL(cap, time_fn=FakeClock())
        for ttl in (0, -1, float("nan")):
            with self.assertRaises(ValueError, msg=f"ttl={ttl!r} en el constructor debería lanzar ValueError"):
                self.m.LRUCacheTTL(3, ttl, time_fn=FakeClock())
        cache, _ = self.make(2, 10)
        cache.put("a", 1)
        for ttl in (0, -5, float("nan")):
            with self.assertRaises(ValueError, msg=f"put(ttl={ttl!r}) debería lanzar ValueError"):
                cache.put("b", 2, ttl=ttl)
        self.expect(("b" in cache, len(cache)), (False, 1))  # el put inválido no modifica la caché

    def test_15_reloj_por_defecto(self):
        """Sin time_fn funciona con el reloj real."""
        cache = self.m.LRUCacheTTL(2, ttl=3600)
        cache.put("a", 1)
        self.expect(cache.get("a"), 1)

    def test_16_equivale_a_un_modelo_ingenuo(self):
        """6 000 operaciones aleatorias (semilla fija) coinciden con un modelo ingenuo, incluidos los contadores."""
        rng = random.Random(27)
        clock = FakeClock()
        cache = self.m.LRUCacheTTL(5, 6, time_fn=clock)
        model = NaiveModel(5, 6)
        for step in range(6000):
            clock.advance(rng.choice((0, 0, 0.5, 1, 2, 7)))
            now = clock.t
            op = rng.choice(("get", "get", "put", "put", "put", "delete", "contains", "purge"))
            key = rng.randrange(9)
            if op == "get":
                got, want = cache.get(key), model.get(key, now)
            elif op == "put":
                ttl = rng.choice((None, None, 1, 3, INF))
                got, want = cache.put(key, step, ttl=ttl), model.put(key, step, now, ttl)
            elif op == "delete":
                got, want = cache.delete(key), model.delete(key, now)
            elif op == "contains":
                got, want = key in cache, model.contains(key, now)
            else:
                got, want = cache.purge_expired(), model.purge(now)
            where = f"operación {step}: {op}({key}) en t={now}"
            if got != want:
                self.fail(f"{where} devolvió {got!r}, esperado {want!r}")
            if len(cache) != len(model.items):
                self.fail(f"{where}: len={len(cache)}, esperado {len(model.items)}")
            if cache.stats() != model.stats():
                self.fail(f"{where}: stats={cache.stats()}, esperado {model.stats()}")

    def test_99_rendimiento(self):
        """500 000 operaciones mezcladas sobre una caché de 8 000 entradas: exige O(1) por operación."""
        rng = random.Random(99)
        n, budget = 500_000, 4.0
        keys = [rng.randrange(10_000) for _ in range(n)]
        clock = FakeClock()
        cache = self.m.LRUCacheTTL(8000, 300, time_fn=clock)
        gets = 0
        aborted = False
        t0 = time.perf_counter()
        with self.time_limit(budget, "500 000 operaciones get/put"):
            for i in range(n):
                clock.advance(0.01)
                k = keys[i]
                if i % 3:
                    cache.get(k)
                    gets += 1
                else:
                    cache.put(k, i)
                if i % 16384 == 0 and time.perf_counter() - t0 > budget * SLOWDOWN:
                    aborted = True  # abortamos pronto en vez de esperar minutos
                    break
        if aborted:
            self.fail("Demasiado lento: 500 000 operaciones get/put superaron el límite. Revisa la complejidad esperada del enunciado.")
        s = cache.stats()
        self.expect(s["hits"] + s["misses"], gets)
        self.assertLessEqual(len(cache), 8000)
        self.assertGreater(s["hits"], 0)
        self.assertGreater(s["evictions"] + s["expirations"], 0)
