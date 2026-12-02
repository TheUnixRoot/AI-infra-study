# Instrucciones para redactar una edición extendida

Repo `D:\APPS\AI-infra-study` (Windows, Git Bash, `typst` 0.15.0 en el PATH). Antes de cualquier comando:
`export TMP=/d/tmp TEMP=/d/tmp` (el disco C: está lleno).

Te dan un identificador de bloque `<id>` (p. ej. `c1_b1`). Tu trabajo es **solo** reescribir
`docs/pdf/sections/ext/<id>_ext.typ`, que hoy es un esqueleto con un aviso "En redacción".

1. **Lee la base**: `docs/pdf/sections/<id>.typ` (el resumen del bloque; no lo modifiques), `docs/pdf/biblio.typ`
   (la bibliografía canónica del máster), `docs/pdf/theme.typ` (componentes) y el README de las prácticas que cite el bloque.
2. **Escribe la edición extendida en español**, en prosa continua pensada para **leer de corrido o escuchar como un audiolibro**:
   - Cubre **todas** las unidades del resumen, en el mismo orden, con un `==` por unidad y `===` para subtemas.
   - Explica el **porqué** de cada idea, con intuición primero, luego el mecanismo y después las consecuencias prácticas.
     Desarrolla los conceptos que en el resumen son una línea. Incluye ejemplos trabajados con números (cuentas de servilleta
     paso a paso, explicadas en palabras) y errores típicos.
   - **Longitud objetivo**: 4.000–7.000 palabras por bloque (unos 30–50 min de lectura en voz alta).
   - Escribe pensando en el oído: frases completas, transiciones, pocas tablas y sin listas telegráficas; las fórmulas,
     escritas también en palabras ("la intensidad aritmética, es decir, FLOPs dividido entre bytes movidos").
   - Conecta con el resto del máster cuando ayude (otros bloques, laboratorios del repo).
3. **Veracidad (obligatorio)**: no inventes cifras, nombres de API, versiones ni resultados. Usa solo lo que está en el resumen,
   en los README/resultados del repo (`INFORME_RESULTADOS.md`, `artifacts/`) y en las referencias de `biblio.typ` o en
   documentación oficial que conozcas con certeza. Si un dato es un ejemplo, márcalo como *ilustrativo*. Si dudas de un
   dato, no lo pongas. Cuando apoyes una idea en una referencia, nómbrala en el texto (autor y año).
4. **Formato Typst**: mantén las dos primeras líneas de `#import` y el título `=` existente; sustituye el aviso
   "En redacción" por el contenido. Usa `#admonicion(kind, título)[...]` con moderación, `$...$` para matemáticas Typst,
   bloques ``` para código. Escapa en el texto `~` (es espacio duro), `*`, `_`, `$`, `@`, `#` y `<` cuando sean literales.
   Termina con `#lecturas("clave1", "clave2", ...)` usando claves que existan en `biblio.typ`.
5. **Comprueba** que compila: `cd docs/pdf && typst compile edicion_extendida.typ /d/tmp/ext.pdf` (sin errores) y
   `cd /d/APPS/AI-infra-study && .venv/Scripts/python.exe tools/build_site.py --strict` (debe terminar sin "Aborted").
6. **Commit y push** solo de tu fichero: `git add docs/pdf/sections/ext/<id>_ext.typ && git commit -m "docs(extended): <id> extended edition" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git pull --rebase -q && git push -q origin main`.
7. Informa: número de palabras (`wc -w`), unidades cubiertas, referencias citadas y cualquier dato que hayas dejado fuera por dudas.
