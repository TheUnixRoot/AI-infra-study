# p30 · Parser streaming de logs con p50/p95/p99 en memoria O(1)

## Hint 1
Un percentil exacto exige recordar todas las observaciones (o hacer varias pasadas). Si aceptas un error acotado, ¿qué resumen de tamaño fijo
de las latencias te basta para responder "¿por debajo de qué valor queda el 99 % de las peticiones?". Piensa en cómo lo hace Prometheus con
`histogram_quantile`. Para los parsers: escribe la expresión regular campo a campo a partir del `log_format`, y piensa qué partes de la línea XID
pueden variar.

## Hint 2
Histograma de **cubetas fijas**: una lista de contadores (`len(bounds) + 1`, la última `+Inf`), `bisect_left(bounds, v)` para la primera cota `>= v`,
y para el cuantil recorre el acumulado hasta alcanzar `rank = max(1, ceil(q · count))`; devuelve `min(cota, max)` (o `max` si cae en `+Inf`).
Con cotas geométricas de razón `r`, el error relativo es `< r - 1`. Parsers: `re.fullmatch` con `"([^"]*)"` para los campos entre comillas y
`\d{3}` para el status; para XID, `re.search` (puede haber cualquier prefijo) con `(?:PCI:)?` opcional. `summarize` es un único `for` sobre `lines`
que solo actualiza contadores.

## Solución
- **Parsers**: `_ACCESS.fullmatch(...)` sobre la línea sin `\r\n` (fullmatch rechaza basura antes o después); el status sale de `(\d{3})` y el tiempo de
  `rt=(\d+\.\d+)`. Como nginx escapa `"` en los valores (`\xXX`), `[^"]*` es seguro y admite espacios. Para XID, `search` de
  `NVRM: Xid \((?:PCI:)?(<pci>)\): (\d+)(?:,|$)`: el prefijo `PCI:` es opcional porque la propia documentación de NVIDIA muestra ambas formas.
- **Histograma**: memoria O(cubetas), `add` O(log cubetas), `quantile` O(cubetas). El valor devuelto es la cota superior de la cubeta del rango
  pedido: **sobreestima** como mucho un factor `r` (aquí `2^(1/8)` ≈ +9 %), nunca subestima, salvo que se recorte al máximo observado.
- **summarize**: una pasada, O(n) tiempo; memoria O(cubetas + clases de status + GPUs y códigos XID distintos), acotada por el hardware, no por el log.

Errores típicos:
- Guardar todas las latencias y ordenar al final: exacto pero O(n) memoria (es justo lo que la pregunta prohíbe).
- `re.match`/`search` en el access log en vez de `fullmatch`: acepta líneas truncadas o con basura al final.
- `(.*)` en los campos entre comillas: es codicioso y se come varios campos.
- Asumir siempre `PCI:` en la línea XID (pierdes la mitad de los eventos según la versión del driver) o exigir que la línea empiece por `NVRM`.
- `bisect_right` en lugar de `bisect_left`: una latencia igual a la cota cae en la cubeta siguiente (no es la semántica `le` de Prometheus).
- Cuantil con `int(q * count)` (sin `ceil`/sin `max(1, …)`): p0 sobre 1 elemento da rank 0.
- `readlines()` o `list(lines)`: rompe con un generador/`tail -f` y gasta O(n) memoria.

Variantes de entrevista: **interpolación lineal** dentro de la cubeta (lo que hace `histogram_quantile`); sketches con error relativo garantizado y
**fusionables** entre nodos (t-digest, DDSketch, HDR Histogram; los histogramas de cubetas fijas se fusionan sumando contadores, los cuantiles no);
percentiles en **ventana deslizante** (anillo de histogramas por minuto y se suman los últimos k); muestreo por reservorio (exacto en distribución pero con
varianza); alertar si la tasa de XID 79 de una GPU supera un umbral (contadores por ventana); ¿por qué no se puede promediar p99 entre réplicas?
