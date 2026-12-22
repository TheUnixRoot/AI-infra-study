# Held-out de prompts reales: protocolo (escrito antes de ver los datos y cualquier predicción)

- **Fuente:** `OpenAssistant/oasst2`, revisión `179dd21fc55192153d94adb0e0ce8f69e222bf75`, fichero `…_ready.messages.jsonl.gz`
  (Apache-2.0). Solo primeros mensajes de usuario en español, sin borrados, sin duplicados exactos.
- **Muestra:** 320 prompts, semilla 0, estratificada por longitud en cuartiles. Un prompt = una unidad independiente
  (un árbol de conversación cada uno).
- **Etiquetas:** `CIENCIA`, `NUTRICION`, `DEPORTE`, `LONGEVIDAD`, `LEGAL`, `FINANZAS`, `CODIFICACION`, `ESCRITURA` u `OTRO`
  (ninguno de los ocho). `ESCRITURA` = la tarea es redactar, editar o crear texto. Si hay dos dominios, manda la tarea pedida.
- **Ciego:** se etiqueta solo con el texto, antes de ejecutar ningún router sobre la muestra, y las etiquetas van en un commit propio.
- **Quién etiqueta:** un modelo de IA (declarado). No es verdad de referencia humana: antes de citar cifras, una persona revisa 40
  elementos al azar y se publica el acuerdo.
- **Métricas:** top-1 sobre los prompts con dominio; aparte, la fracción `OTRO` y si el margen top1-top2 los detecta (AUROC).

## Convenciones fijadas al etiquetar (antes de ejecutar ningún router)

- Recetas y menús sin objetivo dietético: `OTRO`. Comida ligada a salud o dieta: `NUTRICION`.
- Economía, dinero, mercados, salarios, crear una empresa: `FINANZAS`.
- Matemáticas, ciencias naturales, síntomas y tratamientos: `CIENCIA`. Prevención y envejecimiento: `LONGEVIDAD`.
- Programación, sistemas y conceptos de informática: `CODIFICACION`. Recomendar aparatos o aplicaciones: `OTRO`.
- `ESCRITURA` solo si se pide componer o reescribir una pieza (relato, poema, carta, discurso, guion, ensayo, eslogan).
  Los resúmenes informativos van por su tema.
- Trivia deportiva: `OTRO` (`DEPORTE` es fisiología y entrenamiento).

`DEPORTE` quedó sin ejemplos, y `LEGAL` y `LONGEVIDAD` con 2 y 3: esta muestra no permite medir esos dominios.
