#import "../theme.typ": *
#import "../biblio.typ": *

= Bibliografía canónica del máster

Si quieres dejar de generar código a ciegas y construir un *modelo mental propio* de lo que ocurre dentro de un LLM y de
la máquina que lo ejecuta, este es el canon que leen quienes diseñan estas técnicas, ordenado de abajo arriba. No hace falta
leerlo todo de golpe: cada bloque desbloquea una pieza distinta. Cada unidad del temario cita en un recuadro "Lecturas
canónicas" las entradas que le afectan, y la última columna de las tablas indica dónde.

#admonicion("info", "Cómo se mantiene", [
  Fuente única: `docs/pdf/biblio.typ`. Título, autores, año y licencia se verificaron en la página canónica (arXiv, editorial
  o web oficial) el 2026-12-02. Solo los artículos con licencia Creative Commons que permite redistribuirlos tienen *copia en
  el repo* (`biblio/papers/`, con su suma SHA-256 en `biblio/README.md`); los demás se enlazan. Los libros con copyright
  (Gersho & Gray, Kirk & Hwu, Hennessy & Patterson) solo se citan.
])

== Orden de lectura recomendado

+ *Bloque A* antes de cualquier unidad de cuantización: sin el _residual stream_ no se entiende por qué existen los _outliers_.
+ *Bloque C* (Roofline y los cuatro primeros capítulos de _How to Scale Your Model_) antes de medir nada: es el antídoto
  contra perseguir quimeras computacionales.
+ *Bloque B* en orden cronológico (Optimal Brain Surgeon → LLM.int8() → GPTQ → QuIP/QuIP\# → QuaRot/SpinQuant), y después
  _Scaling Laws for Precision_, BitNet b1.58 y EfficientQAT: es la genealogía exacta de lo implementado en Curso 3 (E2–E3).
+ *Bloques D y E* junto a las unidades de serving (C1 · B2) y paralelismo (C1 · B4).

#for (b, titulo) in bloques [
  == #titulo
  #styled-table(
    columns: (2.2fr, 2fr, 1.2fr),
    headers: ("Referencia", "Por qué importa", "Dónde se usa"),
    rows: biblio.pairs().filter(((k, r)) => r.bloque == b).map(((k, r)) => (
      [#ref-item(k) #text(size: 0.85em, fill: muted)[(#r.licencia)]],
      r.por,
      r.en.map(u => web-link(unidades.at(u).at(1))[#unidades.at(u).at(0)]).join([; ]),
    )),
  )
]
