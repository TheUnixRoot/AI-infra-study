# Cómo se escribe un problema del Coding Gym

Convenciones **obligatorias** (el campus web y `run_gym.py` dependen de ellas). Ejemplo completo y de referencia:
`problems/p01_two_sum.py`, `tests/test_p01.py` y, en `../99_solutions_locked/coding/`, `p01_two_sum.py` + `p01_two_sum.md`.
La lista de problemas (id, slug, título, complejidad, enlaces a documentación) está en `catalog.json`: **no la cambies**.

## 1. Los cuatro ficheros de un problema `pXX_slug`

| Fichero | Contenido |
| :--- | :--- |
| `problems/pXX_slug.py` | **Solo** docstring con el enunciado + firma(s) con `raise NotImplementedError`. Ni una línea de solución. |
| `tests/test_pXX.py` | Tests (`GymTestCase`), casos base, bordes y rendimiento. |
| `../99_solutions_locked/coding/pXX_slug.py` | Solución de referencia (misma API que el stub). |
| `../99_solutions_locked/coding/pXX_slug.md` | `## Hint 1`, `## Hint 2`, `## Solución` (explicación + complejidad + errores típicos). |

### 1.1 Stub (`problems/`)
- Docstring de módulo, **primera línea** `pXX · Título`, luego secciones `## Enunciado`, `## Ejemplos`, `## Restricciones`,
  `## Complejidad esperada` (opcional `## Notas`). Markdown simple (listas, `código`, **negrita**, bloques ``` ). Sin LaTeX.
- El enunciado se escribe **en español**, estilo entrevista: preciso, con ejemplos ejecutables y restricciones numéricas.
  Precisa lo que los tests comprueban (orden de la salida, qué excepción lanzar, si se puede mutar la entrada…).
- Firmas con type hints (`from __future__ import annotations`). Cada función/método del stub: `raise NotImplementedError`.
  Para clases, `__init__` y los métodos públicos lanzan `NotImplementedError` (que **no** se pueda instanciar "a medias").
- Estructuras auxiliares que forman parte del enunciado (p. ej. `TreeNode`, `ListNode`) se **definen completas** en el stub
  (son datos, no solución). Constantes/excepciones públicas (`CycleError`…) también.
- Nada de imports de otros ficheros del repo. Solo stdlib. Código compatible con Python 3.10–3.13 **y con Pyodide**
  (el campus web ejecuta el mismo código en el navegador).

### 1.2 Tests (`tests/test_pXX.py`)
```python
from _gym import GymTestCase            # también: FakeClock, requires_threads, brief

class TestXxx(GymTestCase):
    PROBLEM = "pXX_slug"                # el módulo del usuario queda en self.m
    def test_01_ejemplos_del_enunciado(self):
        """Descripción corta en español que verá el alumno (sin spoilers)."""
        self.expect(self.m.func(arg), esperado, arg=arg)
```
- Nombra los tests `test_01_…`, `test_02_…`, … `test_99_rendimiento` (se ejecutan por orden alfabético).
- **Docstring de una línea en cada test** (es el texto que se muestra en la UI).
- Cobertura mínima: ejemplos del enunciado → casos base → **bordes** (vacío, un elemento, duplicados, negativos, máximos…) →
  propiedades/invariantes (no muta la entrada, orden de salida) → **`test_99_rendimiento`** que una solución con la
  complejidad equivocada NO pueda pasar. Usa `with self.time_limit(segundos, "qué mides"):`.
  Calibra: la solución de referencia debe tardar < 25 % del límite en CPython (el navegador es ~3× más lento y ya se escala).
  Escoge `n` para que la solución mala falle por tiempo sin tardar minutos en CPython (< ~10 s la peor).
- Mensajes de fallo informativos: `self.expect(actual, esperado, entrada=...)` o `assertEqual(..., msg)`.
  Recuerda que se leen en un móvil: acorta entradas grandes (`brief()` ya lo hace).
- Validadores en vez de igualdad cuando hay varias respuestas correctas (p. ej. Two Sum con `i<j` y suma correcta;
  top-K sin orden). No obligues a un orden que el enunciado no fija.
- **Determinismo:** nada de `time.sleep` largos ni aleatoriedad sin semilla. Para tiempo usa `FakeClock` (inyectado por
  parámetro `time_fn`/`clock` — defínelo en el enunciado) y `random.Random(seed)` inyectable.
- **Hilos:** Pyodide (navegador) no tiene hilos reales. Un test que necesite `threading` va con `@requires_threads`
  (se omite en el navegador; en local sí corre) y debe existir ADEMÁS al menos un test determinista sin hilos.
- **async:** los tests pueden ser `async def test_…`; el motor los espera (también en el navegador). No uses
  `asyncio.run()` dentro del test ni `IsolatedAsyncioTestCase`. Evita sleeps largos (≤ 50–100 ms) y da holgura de temporización.
- **Estructuras enlazadas profundas** (árboles degenerados, listas enlazadas de miles de nodos): en `setUp` llama a
  `keep_shallow(self, self.m.TreeNode, "left", "right")` (de `_gym`). Liberar una cadena de > ~2 000 objetos desborda la pila
  de WebAssembly y **mata el motor del navegador** (error fatal de Pyodide); `keep_shallow` corta los enlaces al acabar el test.
- Sin ficheros temporales, sin red, sin subprocesos, sin `tracemalloc` (no es fiable en Pyodide) salvo que lo envuelvas
  en `skipUnless` y quede otro test equivalente.

### 1.3 Solución (`99_solutions_locked/coding/`)
- Código limpio, idiomático y comentado lo justo. Pasa el 100 % de los tests. Misma API que el stub.
- `.md` con exactamente estos encabezados `## Hint 1`, `## Hint 2`, `## Solución` (Español):
  - **Hint 1**: nudge conceptual, sin nombrar la estructura exacta si es posible (qué observación hace falta).
  - **Hint 2**: nombra la estructura/algoritmo y el invariante clave, sin dar el código.
  - **Solución**: idea, por qué es correcta, complejidad, errores típicos y variantes de entrevista ("¿y si el stream es infinito?").

## 2. Verificar (obligatorio antes de dar un problema por cerrado)
Desde `ai_infra_bootcamp/01_coding_gym/`:
```bash
python run_gym.py --audit --only p05        # una pasada: solución = 100 % ok · stub = todos NotImplementedError
python run_gym.py --audit                   # todos los problemas implementados
```
`--audit` exige: (1) con la solución, todos los tests pasan (los `requires_threads` cuentan como omitidos solo en el
navegador, en local corren); (2) con el stub, **todos** los tests acaban en `NotImplementedError` (si no, el stub o el
test tiene un fallo: p. ej. un test que pasa sin implementar nada, o un `NameError`); (3) la solución es estable
(se ejecuta 3 veces, sin tests intermitentes).

Además pasa `python -m py_compile` a tus ficheros. **Ejecuta con `TMP`/`TEMP` apuntando a `D:` (el disco `C:` está casi lleno).**

## 3. Reglas de contenido
- Nada de resultados "inventados": los ejemplos del enunciado deben ser ciertos (se ejecutan en los tests).
- No añadas ficheros fuera de los cuatro de cada problema. No toques `catalog.json`, `_gym.py`, `gym_runner.py`, `run_gym.py`.
  Si necesitas una utilidad nueva en `_gym.py`, descríbela en tu informe final en vez de editarla.
- Idioma: enunciados, docstrings de tests, hints y soluciones en **español**; identificadores del código en inglés.
