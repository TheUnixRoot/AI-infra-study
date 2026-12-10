#import "../../theme.typ": *
#import "../../biblio.typ": lecturas, ref-item, biblio

= Curso 3 · Módulo E3: Portabilidad a Gemma 4 E2B y Calidad Real · Edición extendida

#admonicion("info", "Edición extendida", [
  Versión larga del bloque, escrita para leerla de corrido o escucharla como un audiolibro. La versión corta
  (resumen para micro-sprints de 20 min, ejercicios y prácticas) está en #web-link("docs/campus/curso3/e3-gemma4-evals-pareto.md")[Curso 3 · E3 · Resumen].
])

#admonicion("warning", "Qué está medido y qué no", [
  El módulo se planteó como cinco sprints. Solo una parte se ejecutó. Lo que sí está medido en el repositorio es el pipeline
  de cuantización ternaria de `Gemma 4 E2B` (la receta N3A-1.5), evaluado con perplejidad, divergencia KL y coincidencia del
  token principal sobre texto de `wikitext-2`. Ese resultado es negativo. Lo que no se ejecutó es la comparación entre dos
  orígenes de checkpoint (BF16 frente a QAT), la mini-suite de `GSM8K`, `IFEval` y JSON con `<|think|>`, y la medición en
  Android con KV `q4_0`. En esta edición esos apartados aparecen como plan, como hipótesis o como preguntas abiertas, nunca
  como cifras. Las cifras proceden de `b3_2_gemma4_edge/README.md` y de sus JSON en `artifacts/`.
])

Este módulo responde a una pregunta de ingeniería muy concreta: ¿se puede llevar a un teléfono un modelo de lenguaje útil,
de menos de un gigabyte, que conserve lo que el modelo original hace bien? El módulo anterior, E2, enseñó a empaquetar pesos
ternarios, a rotarlos con una transformada de Hadamard y a compensar el error con GPTQ. Todo eso se probó sobre un modelo
pequeño de la familia Qwen. E3 traslada la receta a una arquitectura distinta, `Gemma 4 E2B`, y es entonces cuando aparecen
los problemas reales. Una receta que funciona en un Transformer plano puede romperse en un modelo que tiene tablas de búsqueda
por capa, ramas multimodales, una cabeza de salida con un tratamiento especial y capas que reutilizan la caché de otras.

La respuesta corta, que adelanto para tener un ancla mientras sigues la explicación, es que la receta no funcionó como esperábamos. El
pipeline sí es correcto: pasa sus pruebas de identidad y de paridad con el motor de referencia. Pero el modelo resultante,
con el cuerpo del decodificador convertido a ternario, pierde demasiada información para ser utilizable. Ese resultado está
documentado en el repositorio como resultado negativo y es una conclusión válida, no un fallo que haya que esconder. Lo que
sigue explica qué se hizo en cada unidad, por qué se hizo así, qué cifras salieron y qué parte del plan original quedó sin
hacer.

Conviene tener presente el orden de las ideas. Primero hay que leer el checkpoint y entender qué piezas tiene (unidad E3.1).
Después hay que decidir qué piezas se pueden comprimir y cuáles no, y por qué (unidad E3.2). Luego se aplica la cuantización
propiamente dicha (unidad E3.3), se mide con métricas que van más allá de un número de perplejidad (unidad E3.4) y, por último,
se piensa en el despliegue en un teléfono con caché de atención en 4 bits (unidad E3.5), que en este repositorio no se ha
ejecutado. Al final hay dos ejercicios trabajados. Cada paso resuelve un problema que el anterior deja abierto.

== Unidad E3.1 · Anatomía de Gemma 4 E2B: qué hay dentro del checkpoint

=== Por qué empezar por leer los nombres de los tensores

Un checkpoint de un modelo de lenguaje es, en el fondo, una bolsa de tensores con nombre. Cada tensor tiene una forma, un
tipo numérico y un nombre como `blk.7.attn_q.weight` o `per_layer_token_embd.weight`. Las herramientas de cuantización no
entienden el modelo: entienden nombres y formas. Deciden qué comprimir con reglas que casan con esos nombres. Por eso el
primer paso de cualquier cuantización seria no es cuantizar, sino inspeccionar. Si no sabes qué hace cada tensor, la regla
que escribes puede estar comprimiendo algo que no debía tocar, y el error no aparece en ningún mensaje. Aparece después,
en forma de un modelo que responde mal.

En el repositorio, esa inspección vive en `b3_2_gemma4_edge/inspect_gemma4.py`, que genera `gemma4_anatomy.json`, un inventario
por tensor con su tamaño y su papel. El punto de partida son dos ficheros GGUF, el formato binario que usa `llama.cpp` para
guardar pesos, metadatos y tipos de cuantización en un solo archivo. El primero es una versión F16 del checkpoint QAT, es
decir, del modelo entrenado con simulación de cuantización, publicada por un tercero en Hugging Face, de la que se han
eliminado los tensores de clave y valor muertos de las capas que comparten caché. El segundo es el `Q4_0` oficial que
publica Google, que sirve de referencia comercial. Hay que decir con claridad que el F16 no sale de Google sino de una
conversión de terceros, algo que el README también documenta.

=== Un decodificador con piezas que no son un Transformer plano

Gemma 4 E2B tiene 35 capas, un embedding de 1536 dimensiones y 8 cabezas de consulta que comparten una sola cabeza de clave y valor
(es decir, atención multiconsulta). El tamaño de cabeza es de 256 en las
capas de atención local y de 512 en las capas globales, que aparecen cada cinco capas. Las capas locales solo miran una
ventana deslizante de 512 tokens, y las globales miran el contexto completo. Hasta aquí, nada muy exótico. Lo que cambia la
historia son tres detalles.

El primero son los *Per-Layer Embeddings*, abreviados PLE. En un Transformer clásico, la entrada de cada capa es el residuo
que llega de la capa anterior, y el embedding del token solo se usa al principio. En Gemma 4 E2B, cada capa recibe además un
vector propio que depende del token actual. Ese vector se obtiene buscando el token en una tabla específica por capa, que el
README llama `per_layer_token_embd`, y proyectando el resultado con dos matrices pequeñas, `inp_gate` y `proj`. Cada capa
tiene 256 dimensiones de PLE. La idea intuitiva es que el modelo le da a cada capa una pista léxica directa sobre la palabra
que está procesando, sin tener que reconstruirla desde cero a partir de la atención. Lo importante para la cuantización es
que la búsqueda en la tabla es una operación de indexación, no una multiplicación de matrices. Cada token selecciona una
fila concreta. Si esa fila pierde precisión, todas las veces que aparezca ese token pierden precisión a la vez.

El segundo detalle es el *KV compartido*. De las 35 capas, 20 no calculan sus propias claves y valores. Leen la caché de
una capa donante: la capa 13 para las capas locales y la 14 para las globales, según el README. Eso ahorra memoria en tiempo
de ejecución, pero tiene una consecuencia para la cuantización. Las capas que no tienen sus propios pesos de clave y valor no
tienen nada que cuantizar en esas matrices, y las capas 15 a 34 reciben como entrada una caché que procede de un contexto ya
cuantizado. Eso obliga a calibrar esas capas en las condiciones reales del modelo ternario y no en las del original. Más
adelante veremos que el README midió la deriva en las capas donantes, con diferencias relativas de 0,125 en la capa 13 y de
0,174 en la 14.

El tercer detalle es un conjunto de normalizaciones y de un límite de salida. Gemma 4 normaliza las consultas y las claves
antes de la atención (el llamado QK-Norm), usa normalización antes y después de cada bloque, y aplica un *softcapping* a los
logits finales con un valor de 30. Ese softcapping significa que los logits se comprimen suavemente hacia un rango acotado
mediante una función tipo tangente hiperbólica. Para un lector no especialista basta con saber que la última capa del modelo
no puede producir puntuaciones arbitrariamente grandes, y que cerca del límite una pequeña perturbación cambia menos la
probabilidad final, pero lejos de él cambia más. Ese comportamiento no es un detalle decorativo: determina qué tokens sobreviven
al muestreo y, por tanto, cómo se comporta el modelo al terminar un turno.

Por último, el checkpoint incluye ramas multimodales, un `vision_tower` y un `audio_tower`, que sirven para entrada de imagen
y de audio. Para las tareas de texto que mide este repositorio no se usan, pero forman parte del fichero y, en una estrategia
de compresión, cada rama tiene que decidirse explícitamente. El plan original proponía protegerlas en mayor precisión. El
pipeline ejecutado, en cambio, solo ternariza las proyecciones lineales del decodificador de texto.

=== Cuánto pesa cada pieza, según el README

El README reparte el presupuesto de memoria en tres grupos. El decodificador, es decir, las proyecciones de atención y de
perceptrón de las 35 capas, ocupa unos 465 MiB. La tabla de embeddings de tokens, `token_embd`, ocupa unos 315 MiB. Las
matrices `inp_gate` y `proj` del PLE ocupan unos 48 MiB. Sumando los tres, quedan unos 829 MiB de pesos que son los que
importan para la memoria de la GPU de 2 GiB de la GTX 1050. La tabla `per_layer_token_embd`, en cambio, es enorme: el
README la sitúa en 1.838 con la unidad MiB, pero la suma con el tamaño total del fichero, de 2,62 GiB, solo cuadra si la
cifra está en GiB. Conviene leerla así: unos 1,8 GiB de tabla de búsqueda por capa, guardados en formato Q6_K, que no
caben en una estrategia de "todo a un bit" y que el repositorio mantiene en RAM del host, leyéndola de forma perezosa
(`TENSOR_READ_LAZY` en el código de `gemma4.cpp`), porque cada token solo necesita una fila.

Esta asimetría es la lección principal de la unidad. El tamaño que uno imagina para un modelo de dos mil millones de
parámetros efectivos no es el tamaño del fichero, porque las tablas de búsqueda ocupan mucho sin participar en las
multiplicaciones grandes. Quien planifica un despliegue por número de parámetros se equivoca de orden de magnitud.

== Unidad E3.2 · Reglas de exclusión: qué se ternariza y qué no

=== El principio: cuantizar por función, no por tamaño

Hay una tentación muy natural al cuantizar: comprimir lo que más pesa. Es el enfoque más simple y, en un Transformer plano,
a menudo funciona razonablemente. El problema es que en Gemma 4 lo que más pesa no siempre es lo que más sensible es a la
compresión. Una matriz de proyección del decodificador multiplica vectores densos y su error se reparte entre muchas
operaciones que se promedian. Una tabla de búsqueda no se promedia: cada fila es la respuesta definitiva para un token. Y una
cabeza de salida decide directamente qué token se emite. Por eso la regla correcta no es "comprimir lo grande", sino "comprimir
lo que tolera el error y dejar en precisión alta lo que lo amplifica".

En el pipeline de N3A-1.5, esa regla se implementa de forma explícita. Las proyecciones lineales del decodificador de texto
pertenecen a una categoría que el código llama `DECODER_LINEAR`. Solo esas reciben la rotación de Hadamard y la cuantización
ternaria. Los tensores `token_embd`, `per_layer_token_embd`, `inp_gate`, `proj` y las normas quedan sin rotar y sin ternarizar,
en formatos Q6_K o F32. El README deja constancia de que el modo compacto, que habría ternarizado también los embeddings, no se
implementó. Es una decisión deliberada: primero se quiso saber si el cuerpo del modelo aguanta, antes de arriesgar la tabla.

Vale la pena detenerse en por qué no se rota la tabla de embeddings. La rotación de Hadamard se pliega dentro de las matrices
de peso, de modo que la función del modelo no cambia. Para una matriz de proyección, esa rotación tiene sentido porque la
entrada también pasa por la misma rotación. Para una tabla de búsqueda, la entrada es un índice y la salida es la fila
misma; rotar la fila cambia el vector que recibe la capa siguiente sin que nada compense ese cambio, salvo que se modifique
también todo lo que consume esa salida. Es una pieza de cableado que hay que tratar como frontera, no como peso.

=== El error que evita la herramienta estándar

El README documenta una trampa concreta. La herramienta de cuantización de `llama.cpp`, `llama-quantize`, tiene reglas por
defecto que no conocen el PLE. Sin guarda explícita, las matrices `inp_gate` y `proj` y la tabla `per_layer_token_embd` caerían
al formato ternario `PQ2_0` sin rotación. La solución del repositorio es fijar el tipo de cada tensor con un argumento
`--tensor-type` que casa con expresiones regulares, y después auditar el resultado con un guardián, `pq2_guard.py`, que comprueba
el fichero final y no el comando que lo produjo.

La auditoría final es instructiva. El guardián encontró 205 tensores en `PQ2_0`, dejó `token_embd` y `per_layer_token_embd` en
Q6_K, dejó 70 proyecciones del PLE (dos por cada una de las 35 capas) también en Q6_K, y no encontró ninguna fuga. Lo más
importante es el método: una regla de cuantización se verifica leyendo el resultado, porque el comando puede estar bien
escrito y aun así producir un fichero distinto del que se pretendía. El propio README tropezó con esto al comparar tipos. El
formato `PQ2_0` tiene el identificador de ftype 141 en `llama-quantize`, pero el tipo de tensor que aparece en el GGUF es 142.
Un *assert* que compare el ftype con el tipo de tensor falla sin avisar de por qué. Hay que comparar siempre tipos de tensor.

=== Dos orígenes de checkpoint: la comparación que no se hizo

El plan del módulo proponía partir de dos orígenes: el checkpoint base en BF16 y el checkpoint QAT oficial. La intuición detrás
de la comparación es razonable. Un modelo entrenado con simulación de cuantización ya ha visto ruido de redondeo durante su
entrenamiento, así que sus pesos deberían tolerar mejor una compresión posterior. Un modelo base, en cambio, nunca vio ese ruido.
Si la hipótesis es cierta, el origen QAT debería dar un resultado mejor, y la diferencia entre ambos orígenes mediría cuánto
ayuda ese entrenamiento previo.

Esa comparación no se ejecutó. La descarga controlada del repositorio, `download_gemma4.py`, se lanzó con `--source-type qat`, y
todo el pipeline medido parte de la versión QAT. Por tanto, la afirmación del resumen de que el origen QAT reduce la brecha en
seguimiento de instrucciones es una hipótesis razonable que el repositorio no contrasta. Tampoco se ha medido nada sobre
`IFEval` con ninguno de los dos orígenes. Lo honesto es decir que el módulo tiene un solo origen medido, y que la segunda
mitad de la comparación queda pendiente.

== Unidad E3.3 · PTQ, Hadamard y GPTQ sobre Gemma 4 y el fichero resultante

=== Cuantización post-entrenamiento sin entrenar de nuevo

Antes de entrar en el detalle, conviene fijar el vocabulario. La cuantización post-entrenamiento, o PTQ por sus siglas en
inglés, toma un modelo ya entrenado y lo convierte a menos bits sin volver a entrenarlo. Es barata: se calcula en horas de CPU
y de GPU, no en semanas de cluster. La contrapartida es que el modelo no tiene ocasión de adaptarse al nuevo formato. Un
método de entrenamiento consciente de la cuantización, en cambio, reentrena los pesos con el ruido de la compresión presente
en cada paso. La literatura recoge ambos caminos. BitNet b1.58 entrena pesos ternarios desde cero (Ma y colaboradores, 2024),
y EfficientQAT afina de forma consciente de la cuantización durante un tiempo corto (Chen y colaboradores, ACL 2025). El PTQ
de este módulo se sitúa en el primer extremo de ese espectro: sin datos de entrenamiento ni reentrenamiento, solo con una
pequeña muestra de calibración.

El orden de las piezas del pipeline es el siguiente. Primero se construye la calibración, luego se pliega la rotación de
Hadamard dentro de los pesos y se comprueba que el modelo no cambió. Después se verifica el forward de Python contra
`llama.cpp`. Solo entonces se ejecuta GPTQ, se empaqueta el resultado en `PQ2_0` y se evalúa. Cada paso tiene una puerta de
verificación. Esa disciplina es lo que hace que un resultado negativo sea creíble: si la puerta de identidad hubiera fallado,
el problema habría sido el pipeline y no el modelo.

=== Calibración con mezcla de tipos de texto

La calibración usa 256 fragmentos de 512 tokens, con una mezcla de 60 % de prosa y código y 40 % de chat, de bloques de
pensamiento `<|think|>` y de llamadas a herramientas. La razón de esa mezcla tiene que ver con cómo funciona GPTQ, que se
explica en detalle más abajo. GPTQ necesita una estimación de la matriz de covarianza de las activaciones de cada capa, a la que
en la literatura se llama Hessiana por analogía con la segunda derivada. Esa matriz se calcula propagando texto real por el
modelo. Si el texto de calibración no contiene nunca JSON, delimitadores de turno ni tokens especiales, la matriz no tiene
información sobre los canales que se activan en esas situaciones, y el cuantizador no tiene motivo para cuidarlos.

El repositorio comprueba además que los identificadores especiales de Gemma, como `<end_of_turn>`, se tokenizan como un único
identificador y no como una secuencia de letras. Ese control es sencillo y evita una clase de error muy incómoda: una calibración
que parece correcta pero que nunca ha visto el token de fin de turno. La hipótesis que aparece en el resumen, según la cual
una mezcla insuficiente de JSON y de delimitadores explicaría los fallos de cierre de turno, es plausible, pero no está
probada en este repositorio. Es una de las ablaciones que el README sugiere como trabajo futuro.

=== La rotación de Hadamard: repartir los valores extremos

Un peso ternario solo puede tomar tres valores: menos una escala, cero o más esa escala. Si los pesos de una fila tienen unos
pocos valores muy grandes, la escala tiene que ser grande para cubrirlos, y entonces la mayoría de los pesos pequeños se
redondean a cero. Ese problema de los valores atípicos, o *outliers*, es conocido desde LLM.int8 (Dettmers y colaboradores,
2022), donde se observó que algunos canales de activación concentran magnitudes muy superiores al resto.

La transformada de Hadamard es una rotación ortogonal con una estructura especial que mezcla todos los canales de una vez.
Su efecto intuitivo es repartir un valor extremo entre muchos canales, de modo que cada uno reciba una parte pequeña. Después
de rotar, la distribución de valores se vuelve más uniforme y el redondeo a tres niveles pierde menos. Trabajos como QuaRot
(Ashkboos y colaboradores, 2024) y QuIP\# (Tseng y colaboradores, ICML 2024) usan esta idea de incoherencia con Hadamard para
cuantizar a pocos bits. El pipeline del repositorio usa bloques de 512 dimensiones con signos aleatorios compartidos por
ancho de entrada, de modo que la rotación solo se aplica al decodificador lineal, con la forma de multiplicar cada peso por
una matriz diagonal de signos y luego por el bloque de Hadamard.

La parte elegante es que la rotación no cambia la función del modelo. Si el peso se rota con una matriz ortogonal, la entrada
también se rota con la misma matriz en la capa anterior, y el producto final es idéntico. Por eso el README incluye una puerta
de identidad: compara el F16 original con el F16 con la rotación ya plegada sobre 8 fragmentos. La divergencia KL resultante
fue de 4 por 10 elevado a menos 6, y la coincidencia del token principal de 99,90 %, muy por encima de los umbrales de
menos de 1 por 10 elevado a menos 3 y de más de 99,5 %. Lo que esta puerta demuestra es que la rotación es correcta. No
demuestra que la rotación ayude a la cuantización. Esa ayuda solo se mide en la fase de evaluación, y el resultado final
muestra que, en este caso, no fue suficiente.

=== GPTQ: compensar el error mientras se redondea

El redondeo ingenuo trata cada peso por separado: lo redondea al valor más cercano y sigue con el siguiente. GPTQ (Frantar y
colaboradores, ICLR 2023) hace algo más inteligente. Su punto de partida es la idea de Optimal Brain Surgeon (Hassibi y Stork,
1992): cuando se modifica un peso, los demás deben reajustarse para compensar el cambio en la salida del modelo, y la Hessiana
indica cómo. GPTQ aplica esa idea de forma práctica. Redondea las columnas una a una y, después de cada columna, reparte el
error de redondeo entre las columnas que todavía no se han tocado, usando la inversa de la Hessiana. Así el error total no se
acumula en una sola dirección.

En el pipeline de N3A-1.5 hay varias particularidades. La cuantización va en orden lineal, por bloques físicos de 128 columnas,
que es el tamaño de grupo de la familia `g128`. Para cada fila se busca una escala óptima dentro de un intervalo, multiplicando
una escala base por un factor entre 0,72 y 1,20, y eligiendo el que minimiza el error ponderado por la diagonal de la Hessiana.
Cada peso se proyecta a uno de los tres valores menos la escala, cero o más la escala. Después de todas las capas, un refinado
global de tipo Gauss-Seidel ajusta las escalas en formato fp16 durante tres pasadas, con los códigos ternarios fijos.

La otra pieza del pipeline es algo que el resumen no menciona: la proyección asimétrica tipo ridge. Al cuantizar una capa, sus
entradas ya no son las del modelo original, porque las capas anteriores también se han cuantizado. La salida de la capa, por
tanto, deriva. El repositorio mantiene dos trayectorias: la limpia, que propaga el modelo original, y la cuantizada. El objetivo
de cada capa se recalcula de modo que, dado lo que llega realmente, produzca lo que habría producido el modelo original. Es
una corrección de deriva acumulada, y el parámetro de amortiguación, fijado en 0,08 veces la media de la diagonal de la
Hessiana, evita que la matriz se vuelva singular. En palabras sencillas: la capa intenta parecerse a sí misma, no a un ideal.

Hay que añadir una advertencia que el README subraya. La métrica interna del proceso, `rel_err`, que mide la diferencia
relativa entre las activaciones cuantizadas y las originales, sube hasta 0,27 en la capa 11 y termina en 0,017. Esa cifra
tranquilizadora no predijo la calidad final. La divergencia KL medida en `llama.cpp` es la que manda. Esta es una lección general
de la cuantización: un error interno pequeño es una señal necesaria pero no suficiente, y la evaluación de salida debe ser la
referencia.

=== El fichero resultante y su tamaño

El fichero final pesa 2,62 GiB, frente a 8,64 GiB del F16 y 3,12 GiB del `Q4_0` oficial. Eso es un ahorro real respecto al
F16, pero no cumple el objetivo de menos de un gigabyte del módulo. La razón está en la unidad anterior: la tabla
`per_layer_token_embd`, con unos 1,8 GiB en Q6_K, domina el fichero, mientras que el decodificador ternario ocupa unos 465 MiB.
El pipeline ternarizó lo que el plan pedía, pero el presupuesto del plan subestimaba la tabla de búsqueda. El ejercicio E3-A
más abajo muestra esa cuenta con cifras ilustrativas.

Conviene separar dos conceptos que se confunden fácilmente. El tamaño del fichero determina cuánto espacio ocupa en el
teléfono o en el disco. La memoria que realmente se lee en cada token determina la velocidad. La tabla de búsqueda pesa mucho
en disco, pero cada token solo lee una fila, así que su coste en velocidad es pequeño. Por eso el repositorio la deja en RAM del
host en lugar de en VRAM. Un objetivo de menos de un gigabyte, por tanto, es un objetivo sobre el fichero, y el fichero no lo
cumple aunque el cuerpo ternario sí quepa con holgura.

=== El coste de ejecutar la receta

La corrida completa tardó unas 4,8 horas contando un reinicio con `--resume`. Las capas 0 a 14, con FFN de 6144, tardaron unos
258 segundos cada una. Las capas 15 a 34, con FFN de 12288, tardaron unos 675 segundos. Las Hessianas se calcularon en CPU con
8 hilos, mientras que el paso de propagación hacia delante se hizo en la GTX 1050. El disco fue un límite práctico: un F16 de
E2B ocupa 8,6 GiB y cada intermedio ocupa otro tanto, así que hubo que procesar un solo origen cada vez y borrar intermedios
tras empaquetar. El README recomienda redirigir `HF_HOME`, `TMP` y `TEMP` a un disco con espacio, porque el disco del sistema
puede llenarse y tumbar incluso las herramientas temporales.

== Unidad E3.4 · Evaluación: por qué la perplejidad no basta y qué se midió

=== Qué mide la perplejidad

La perplejidad es, en lenguaje sencillo, lo sorprendido que queda el modelo ante un texto real. Si el modelo asigna mucha
probabilidad a cada palabra que aparece, la perplejidad es baja. Si se sorprende a menudo, sube. Es una métrica barata, que se
calcula en minutos, y que tiene una virtud clara: si un modelo empeora mucho, la perplejidad lo muestra. Su debilidad también
es clara: mide la calidad media sobre texto de prosa y no dice nada específico sobre tareas que dependen de un formato exacto.

En este repositorio, la perplejidad se midió sobre 32 fragmentos de `wikitext-2`, de 512 tokens cada uno, con `llama-perplexity`.
El F16 original dio 38,28. El `Q4_0` oficial de Google dio 40,84, es decir, un aumento de algo menos del 7 %. El modelo ternario
N3A-1.5 dio 71,09, un aumento de cerca del 86 %. Con solo estos datos, el veredicto ya es claro. Un modelo que casi duplica su
perplejidad no es una versión de bajo coste del original; es otra cosa.

=== Divergencia KL y coincidencia del token principal

Para entender por qué la perplejidad no basta, conviene mirar medidas que comparan el modelo comprimido con el original, token
a token, en lugar de comparar cada uno con el texto real. La primera es la divergencia de Kullback-Leibler, KL. En cada posición,
el modelo original produce una distribución de probabilidad sobre todo el vocabulario, y el modelo comprimido produce otra. La
divergencia KL mide cuánta información se pierde al usar la segunda en lugar de la primera, y se expresa en nats, la unidad que
resulta de usar logaritmo natural en lugar de logaritmo en base dos. Cero significa que las distribuciones son idénticas. Lo importante es el promedio y también la cola.

El `Q4_0` oficial obtuvo una KL media de 0,059 y un percentil 99 de 0,48. El ternario N3A-1.5 obtuvo una KL media de 1,106 y un
percentil 99 de 6,53. La cola es especialmente reveladora. En una fracción de posiciones pequeña pero no despreciable, el
modelo ternario se aleja muchísimo del original, y no son posiciones aisladas que se corrijan solas, porque cada error alimenta
el contexto del siguiente token.

La segunda medida es la coincidencia del token principal, llamada SameTop: en qué porcentaje de posiciones el token más probable
del modelo comprimido es el mismo que el del original. El `Q4_0` coincide en un 88,0 %. El ternario coincide en un 56,7 %. Dicho
de otra forma, el modelo ternario elige un token distinto al original en más de cuatro de cada diez posiciones. Para un usuario,
eso se nota como un texto que diverge pronto de lo que habría dicho el original, aunque mantenga un estilo parecido.

Las dos medidas juntas explican por qué el número de perplejidad, por sí solo, ya era un aviso suficiente. Un modelo puede tener
una perplejidad moderada y aun así elegir tokens distintos con frecuencia, porque la perplejidad solo compara con el texto
real, mientras que la KL y SameTop comparan con el modelo original. En este caso, las tres métricas apuntan en la misma
dirección. Esa coherencia es la razón por la que el README da la línea por cerrada con esas tres cifras.

=== Por qué la perplejidad no basta en general

El resumen del módulo sostiene una idea más fuerte: que un modelo puede subir apenas un poco de perplejidad y, sin embargo,
fallar en tareas de formato, como entrar en un bucle infinito por no emitir `<end_of_turn>`, o corromper las llaves de un JSON
en una llamada a herramienta. Es una afirmación plausible y coherente con cómo se comportan los modelos. Pero en este
repositorio no se midió, porque el resultado ternario ya fue malo en la perplejidad. Lo que sí se puede decir es que el riesgo
existe y que, para un modelo que sí pasara el umbral de KL, la evaluación funcional sería obligatoria antes de cualquier
despliegue.

El plan contemplaba una mini-suite de evaluación funcional con `lm-evaluation-harness` de EleutherAI: 200 muestras de `GSM8K`,
una prueba de razonamiento matemático en lenguaje natural; 200 muestras de `IFEval`, una prueba de seguimiento estricto de
instrucciones; y 30 prompts propios de JSON y de llamadas a herramientas, con el modo de pensamiento activado. Esa suite no se
ejecutó. El README fija además una regla de decisión explícita: solo valdría la pena validar con `GSM8K` e `IFEval` si la KL
bajara de unos 0,3. Como la KL está casi cuatro veces por encima de ese umbral, la regla dice que no hay que gastar el tiempo
en la suite. Es una decisión que se puede defender, y conviene recordarla cuando alguien proponga repetir el experimento con
otros hiperparámetros.

=== Las trampas de medir bien

La parte menos vistosa de la evaluación es la que más errores evita. El README recoge varias trampas que costaron tiempo.

La primera es que `-ngl 0`, que en `llama.cpp` significa no descargar capas a la GPU, no impide que se use la GPU. Algunas
operaciones con pesos F16 se envían al dispositivo en lotes, y la GTX 1050 se quedó sin memoria. Para medir en CPU de verdad hay
que ocultar la GPU con la variable de entorno `CUDA_VISIBLE_DEVICES` igual a `-1`.

La segunda es que los binarios de la variante de `llama.cpp` que se usó enlazan la biblioteca de CUDA, aunque solo se vaya a
tokenizar o cuantizar. En un contenedor hace falta exponer la GPU aunque no se use.

La tercera es que el valor de perplejidad que sale del modo KL de la referencia es unos 2 % más bajo que el real, porque ese
modo calcula a partir de logits guardados y comprimidos. El README lo mide: 37,48 frente a 38,28. Esa diferencia explica un
desfase de unos tres por ciento que apareció en la puerta de identidad. La conclusión práctica es comparar siempre contra la
perplejidad real del F16 y no contra la del modo KL. Hay que decir que es una hipótesis bien respaldada por la medida, no un
hecho aislado de una sola corrida.

La cuarta es la paridad del motor. Antes de lanzar la cuantización larga, el repositorio reprodujo el forward de Gemma 4 en
Python, con un espejo de `gemma4.cpp`, y comparó sus activaciones con las de `llama.cpp` sobre 96 y 640 tokens. El coseno mínimo
fue de 0,99990 y el acierto del token principal de 100 %. El segundo test importa porque 640 tokens superan la ventana local
de 512, y así se ejercita la ruta de atención que de otro modo quedaría sin probar. Un forward de Python que difiriera de
`gemma4.cpp` daría Hessianos erróneos sin lanzar ningún error, y la cuantización resultante sería plausible y mala. La puerta
de paridad existe para evitar exactamente esa situación.

== Unidad E3.5 · Despliegue en Android con KV `q4_0` (no ejecutado en este repositorio)

=== Por qué la caché de atención importa en un teléfono

Cuando un modelo genera texto, guarda las claves y los valores de todos los tokens anteriores para no recalcularlos. Esa caché
crece con la longitud del contexto y compite por la memoria con los pesos del modelo. En un ordenador de escritorio es un detalle.
En un teléfono de gama media, con unos pocos gigabytes compartidos entre el sistema y las aplicaciones, puede decidir si el
modelo cabe o no.

La estrategia del módulo es cuantizar también esa caché a 4 bits, con los parámetros `-ctk q4_0 -ctv q4_0` de `llama.cpp`, donde
`ctk` controla la caché de claves y `ctv` la de valores. Es una compresión distinta de la de los pesos: los pesos se cuantizan una
vez, mientras que la caché se escribe y se lee en cada token. El coste de esa compresión es un poco de precisión en la atención
y, a cambio, una caché que ocupa una fracción de la versión en 16 bits.

=== Cuánto ocupa la caché: la cuenta del ejercicio

El resumen propone una cuenta ilustrativa: con 35 capas, 2 cabezas de clave y valor, tamaño de cabeza de 256 y un contexto de
4096 tokens, almacenar cada valor en 0,5 bytes da unos 73 MB. La cuenta es la siguiente. Por cada token, se guardan clave y valor
(un factor 2) en cada capa (35), para cada cabeza de clave y valor (2), con 256 dimensiones. Eso son 35.840 valores por token. Con
4096 tokens, son unos 146,8 millones de valores. A medio byte cada uno, unos 73,4 millones de bytes.

Dos matices hacen esa cifra más cuidadosa. El primero es que el formato `q4_0` real de `ggml` guarda cada bloque de 32 valores con
una escala, lo que equivale a 4,5 bits por valor y no a 4. Con esa cifra, la caché ocupa unos 82 MB. El segundo es que la cuenta
supone que las 35 capas guardan su propia caché, y no es así: según la descripción del README, solo las capas donantes guardan
claves y valores, y las capas que comparten caché las leen. Además, las capas locales solo necesitan la ventana de 512 tokens.
Ambos factores reducen la caché real por debajo de la cifra del ejercicio. No lo he medido en este repositorio, así que no lo
cuento como resultado. La cifra del ejercicio es una cota superior ilustrativa.

=== Lo que habría que medir y lo que no existe todavía

Este es el apartado con menos resultados del módulo. En el repositorio no hay medidas de Android para E3: no hay tokens por
segundo, ni memoria pico, ni milivatios-hora por token. El entorno de Termux y la telemetría `sysfs` pertenecen al repositorio
compañero `edge-ternary-lab`, donde se ejecutan los experimentos de ARM64 y Vulkan del curso. Lo que sí se puede decir es qué
habría que medir para que la conclusión sea defendible.

Habría que medir tokens por segundo en generación, separados del tiempo de carga del modelo, con el mismo prompt y el mismo
contexto en todas las configuraciones. Habría que medir la memoria pico durante la generación de contextos largos, porque el
sistema operativo del teléfono mata procesos que la superan, y no la memoria en reposo. Y habría que medir la energía por token
con un medidor fiable, porque la potencia instantánea varía mucho con la temperatura y con el planificador del sistema. Hasta que
esas medidas existan, cualquier cifra de autonomía o de velocidad en móvil sería una estimación, no un resultado.

== Ejercicios trabajados

=== Ejercicio E3-A · Presupuesto en móvil (ilustrativo)

Supongamos un modelo con 2.000 millones de parámetros en el decodificador, con 1,725 bits por peso. Eso da unos 431 MB. Sus
capas protegidas, con 450 millones de parámetros entre PLE, embeddings y cabeza de salida, en Q4_0 a 4,5 bits por peso, ocupan
unos 253 MB. La caché de 4096 tokens, con la cuenta de la unidad anterior en 0,5 bytes por elemento, ocupa unos 73 MB. El total
es de unos 758 MB, por debajo del gigabyte. Las capas protegidas suponen algo más de un tercio del peso de los pesos, sin contar la
caché: 253 frente a 684 MB, un 37 %.

Ahora la lectura crítica. La cifra del ejercicio es ilustrativa, no medida. Con la tabla real del README, la situación es distinta:
el decodificador ocupa unos 465 MiB, pero la tabla de búsqueda por capa sola ocupa unos 1,8 GiB. El margen de un gigabyte no sobrevive
a la realidad del checkpoint. Y el margen se consume rápido incluso en la cuenta ilustrativa: si las capas protegidas se guardan
en Q6_K en lugar de Q4_0, su coste pasa de unos 253 MB a unos 369 MB, y el total supera ya los 870 MB sin que hayamos tocado el
cuerpo del modelo. Es la lección de presupuesto del módulo: en modelos pequeños, lo que no se comprime pesa tanto como lo que sí.

=== Ejercicio E3-B · Fallos silenciosos (hipótesis, no medidas)

El ejercicio pregunta por tres causas posibles cuando la perplejidad apenas empeora pero la evaluación funcional falla o el modelo
no cierra su turno. Conviene leerlo como un ejercicio de diagnóstico y no como un resultado, porque ninguna de las tres
ablaciones propuestas se ha ejecutado en este repositorio.

La primera causa es la sensibilidad de la cabeza de salida. Un error pequeño en `lm_head`, combinado con el softcapping de los logits,
puede cambiar qué token queda más probable cuando las alternativas están muy cerca, como ocurre al elegir entre un fin de turno y
una continuación. La ablación obvia es subir `lm_head` a Q8_0 o FP16 y medir si cambia la tasa de cierres correctos.

La segunda causa es una calibración sin JSON ni delimitadores. Si la matriz de covarianza nunca vio llamadas a herramientas ni
tokens de turno, los canales que esos tokens activan quedan mal representados. La ablación es mezclar un 25 a 30 % de chat multiturno,
JSON y código en la calibración y repetir la medida. La calibración del repositorio ya incluye un 40 % de chat, pensamiento y
herramientas, así que la ablación tendría que medir si esa proporción basta o si hace falta más.

La tercera causa son los valores atípicos en las capas de frontera, la primera y la última. La rotación por bloques pequeños no
aplana del todo esos canales. La ablación es dejar esas dos capas en Q4_0 mientras el cuerpo sigue en ternario, y medir cuánto
mejora la evaluación funcional frente al coste de unos pocos megabytes adicionales. Como el resumen apunta, la última capa es la
que traduce el estado interno a probabilidades de salida, así que sus errores pequeños se amplifican hacia los tokens de parada.

Ninguna de las tres hipótesis está confirmada aquí. Lo que sí queda claro es que la pregunta es la correcta: un modelo puede tener
una distancia pequeña en perplejidad y fallar en el formato, y hay que medir cada fuente por separado antes de atribuir la culpa.

== Qué queda abierto

El repositorio deja tres caminos para retomar la línea, y los tres están explícitos en el README. El primero es el entrenamiento
consciente de la cuantización sobre los pesos latentes, con destilación desde el modelo original. Ese es el camino que describen
BitNet b1.58 y EfficientQAT, y que el módulo opcional E6, sobre Colab o Kaggle con una T4, podría explorar. El segundo es usar
precisión mixta, por ejemplo formatos de 2 bits de tipo K o IQ en las capas sensibles en lugar de ternario puro en todo el cuerpo.
El tercero es validar con la suite funcional solo si la divergencia KL baja de unos 0,3.

Lo que no conviene hacer es repetir la misma receta PTQ con otro valor de amortiguación o de ridge esperando un cambio de orden de
magnitud. El repositorio lo dice con claridad: sin uno de esos tres cambios, el resultado no cambiará de orden. Eso no hace inútil el
trabajo. Un resultado negativo bien medido delimita dónde acaba la cuantización sin entrenamiento y dónde empieza el entrenamiento
consciente, que es una frontera útil para decidir qué medir después.

== Nota posterior · Cierre de B3.8 (poda MoE de Gemma 4 26B-A4B)

Tras documentar `E3` sobre `E2B`, se exploró en `b3_8_gemma4_26b_moe_prune/` la vía de poda estructural de expertos sobre `Gemma 4 26B-A4B-it` (`128` expertos por capa a `37` y `24`). En la Tanda 0 en H100 (`moe_gemma4_t0`), aunque la parte operativa completó los pasos y midió `1.141,7 tok/s` de healing en `K=37` con `25,31 GiB` de VRAM, el profesor sin podar obtuvo una perplejidad anómala de `9.686` en WikiText-2 (veredicto `REJECT`), invalidando la caché KL de destilación; además, el análisis de activaciones mostró que en este MoE conservar `37/128` expertos por frecuencia solo retiene de media el `63,57 %` del routing y que `reap = act/count` cayó al `28,82 %` al premiar expertos raros.

Antes de gastar presupuesto adicional en diagnosticar la divergencia en H100 o repetir la poda y lanzar el healing, se convirtió `K37` a `GGUF Q4_0` en local y se evaluó en `llama.cpp b13098` (CPU, sin red): midió `26.226,50 ± 2.241,52` en `wiki` y `14.485,31 ± 1.624,06` en la mezcla multilingüe (`b3_8_gemma4_26b_moe_prune/artifacts/ppl_gemma4_26b_pruned_k37_unhealed_q4_0.json`). Frente a las referencias ya operativas (`Gemma 4 E4B Q4_0` en `27,08` / `20,54` y `Qwen4-9B-A3B v3 Q4_K_M` en `17,32` / `16,87`), el coste de diagnosticar, corregir y reentrenar no compensaba, por lo que `B3.8` quedó cerrado en este punto y documentado en `b3_8_gemma4_26b_moe_prune/README.md`.

#lecturas("gptq", "quarot", "quipsharp", "llmint8", "bitnet", "efficientqat")
