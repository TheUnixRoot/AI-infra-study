import random

from _gym import GymTestCase, brief


def to_grid(rows):
    """['110', '001'] -> [['1','1','0'], ['0','0','1']]"""
    return [list(r) for r in rows]


def serpentine(n):
    """Mapa n×n con UNA sola isla en forma de serpiente (~n²/2 celdas en un único camino)."""
    grid = [["0"] * n for _ in range(n)]
    for r in range(n):
        if r % 2 == 0:
            grid[r] = ["1"] * n
        else:
            grid[r][n - 1 if (r // 2) % 2 == 0 else 0] = "1"
    return grid


def checkerboard(n):
    """Tablero de ajedrez n×n: cada "1" está aislado (diagonales no conectan)."""
    return [["1" if (r + c) % 2 == 0 else "0" for c in range(n)] for r in range(n)]


def brute_islands(grid):
    """Oráculo independiente: union-find sobre las celdas de tierra."""
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    parent = list(range(rows * cols))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != "1":
                continue
            for nr, nc in ((r + 1, c), (r, c + 1)):
                if nr < rows and nc < cols and grid[nr][nc] == "1":
                    parent[find(r * cols + c)] = find(nr * cols + nc)
    return len({find(r * cols + c) for r in range(rows) for c in range(cols) if grid[r][c] == "1"})


class TestNumberOfIslands(GymTestCase):
    PROBLEM = "p19_number_of_islands"

    def check(self, rows, expected):
        grid = to_grid(rows)
        self.expect(self.m.num_islands(grid), expected, grid=rows)

    def test_01_ejemplos_del_enunciado(self):
        """Los cuatro ejemplos del enunciado."""
        self.check(["11110", "11010", "11000", "00000"], 1)
        self.check(["11000", "11000", "00100", "00011"], 3)
        self.check(["10", "01"], 2)
        self.expect(self.m.num_islands([]), 0, grid=[])

    def test_02_vacio_y_celdas_sueltas(self):
        """Mapas vacíos, de una sola celda y sin tierra."""
        self.expect(self.m.num_islands([]), 0, grid=[])
        self.expect(self.m.num_islands([[]]), 0, grid=[[]])
        self.check(["1"], 1)
        self.check(["0"], 0)
        self.check(["000", "000"], 0)
        self.check(["111", "111", "111"], 1)

    def test_03_diagonales_no_conectan(self):
        """Las celdas en diagonal pertenecen a islas distintas."""
        self.check(["100", "010", "001"], 3)
        self.check(["101", "010", "101"], 5)
        self.check(["110", "011"], 1)  # aquí sí hay un vecino vertical compartido

    def test_04_filas_y_columnas_de_una_celda(self):
        """Mapas de una fila o de una columna."""
        self.check(["1011011"], 3)
        self.check(["1", "1", "0", "1", "0", "0", "1"], 3)
        self.check(["11111"], 1)

    def test_05_el_mapa_no_se_envuelve(self):
        """La primera y la última fila/columna no son vecinas (cuidado con los índices negativos)."""
        self.check(["101"], 2)
        self.check(["1", "0", "1"], 2)
        self.check(["11", "00", "11"], 2)
        self.check(["101", "000", "101"], 4)
        self.check(["1001", "0000", "1001"], 4)

    def test_06_lagos_e_islas_dentro_de_islas(self):
        """Un lago no separa la isla; una isla dentro del lago es otra isla."""
        self.check(["11111", "10001", "10101", "10001", "11111"], 2)
        self.check(["11111", "10001", "10001", "10001", "11111"], 1)
        self.check(["111", "101", "111"], 1)

    def test_07_formas_largas_y_tortuosas(self):
        """Espiral, peine y serpiente (una sola isla de forma complicada)."""
        self.check(["1111111", "0000001", "1111101", "1000101", "1011101", "1000001", "1111111"], 1)
        self.check(["1010101", "1010101", "1010101", "1111111"], 1)
        self.check(["1010101", "1010101", "1010101", "1010101"], 4)
        self.check(["1110000", "0010000", "0011100", "0000100", "0000111"], 1)

    def test_08_no_modifica_la_entrada(self):
        """No debe modificar `grid` (ni cambiar celdas ni reordenar filas)."""
        rows = ["11000", "11000", "00100", "00011"]
        grid = to_grid(rows)
        row_ids = [id(r) for r in grid]
        self.m.num_islands(grid)
        self.assertEqual(grid, to_grid(rows), "num_islands no debe modificar el mapa (usa una copia o `visited`)")
        self.assertEqual([id(r) for r in grid], row_ids, "no reemplaces las filas del mapa")

    def test_09_contra_union_find_aleatorio(self):
        """Mapas aleatorios (semilla fija) comparados con un oráculo independiente."""
        rng = random.Random(1909)
        seen_counts = set()
        for _ in range(400):
            rows, cols = rng.randint(1, 9), rng.randint(1, 9)
            density = rng.choice((0.2, 0.4, 0.5, 0.6, 0.8))
            grid = [["1" if rng.random() < density else "0" for _ in range(cols)] for _ in range(rows)]
            expected = brute_islands(grid)
            seen_counts.add(expected)
            copy = [row[:] for row in grid]
            self.expect(self.m.num_islands(copy), expected, grid=["".join(r) for r in grid])
        self.assertGreater(len(seen_counts), 5)  # sanidad del propio test: hay varios resultados distintos

    def test_99_rendimiento(self):
        """Mapas de hasta 1000×1000 (serpiente, tablero de ajedrez): exige O(celdas) y sin recursión."""
        # etapa 1: serpiente pequeña (un solo camino de ~11 000 celdas): revienta la recursión y los `in lista`
        grid = serpentine(150)
        try:
            with self.time_limit(0.5, "serpiente de 150×150"):
                res = self.m.num_islands(grid)
        except RecursionError:
            self.fail("RecursionError: una isla puede tener cientos de miles de celdas; usa una pila/cola explícita")
        self.expect(res, 1, grid="serpiente 150×150")
        # etapa 2: muchas islas pequeñas: no se puede reexaminar/copiar el mapa entero por cada isla
        grid = checkerboard(200)
        with self.time_limit(0.5, "tablero de ajedrez de 200×200 (20 000 islas)"):
            res = self.m.num_islands(grid)
        self.expect(res, 20_000, grid="tablero de ajedrez 200×200")
        # etapa 3: tamaño máximo
        for name, grid, expected in (
            ("serpiente 1000×1000 (1 isla de ~500 000 celdas)", serpentine(1000), 1),
            ("tablero de ajedrez 1000×1000 (500 000 islas)", checkerboard(1000), 500_000),
        ):
            try:
                with self.time_limit(6.0, name):
                    res = self.m.num_islands(grid)
            except RecursionError:
                self.fail("RecursionError: una isla puede tener cientos de miles de celdas; usa una pila/cola explícita")
            self.expect(res, expected, grid=name)
