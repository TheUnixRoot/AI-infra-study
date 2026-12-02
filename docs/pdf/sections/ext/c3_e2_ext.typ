#import "../../theme.typ": *
#import "../../biblio.typ": lecturas, ref-item, biblio

= Curso 3 · Módulo E2: Matemáticas y PTQ Sub-2-Bit (Base-3, Hadamard y GPTQ) · Edición extendida

#admonicion("info", "Edición extendida", [
  Versión larga del bloque, escrita para leerla de corrido o escucharla como un audiolibro. La versión corta
  (resumen para micro-sprints de 20 min, ejercicios y prácticas) está en #web-link("docs/campus/curso3/e2-ptq-hadamard-gptq.md")[Curso 3 · E2 · Resumen].
])

#admonicion("warning", "Qué es firme y qué no", [
  Este módulo describe un plan de seis sprints y, al mismo tiempo, un trabajo que ya se ejecutó en el repositorio con
  otro nombre de carpetas y otros formatos. Las cifras que aparecen en esta edición proceden del informe de la práctica
  B3.1 (`b3_1_hadamard_bonsai/README.md` y los JSON de `artifacts/`), medidas en una GTX 1050 dentro de Docker. Donde el
  resumen describe algo que el repositorio no contiene, lo digo en el texto. Y la cifra de "20 a 30 % de signos invertidos"
  que aparece en el resumen no está medida en ningún artefacto del repositorio, así que no la doy como resultado.
])

Este módulo tiene una pregunta sencilla y una respuesta que no lo es tanto. La pregunta es por qué un modelo de lenguaje
que ocupa unos dos mil millones de parámetros puede seguir hablando con coherencia cuando lo comprimimos a menos de dos
bits por peso, cuando una cuantización ingenua, la que redondea cada peso al valor más cercano, lo deja convertido en
ruido. La respuesta tiene tres piezas. La primera es un formato de empaquetado que permite guardar tres valores posibles
por peso sin desperdiciar bits. La segunda es una rotación ortogonal, la transformada de Hadamard, que reparte los valores
extremos entre todos los canales antes de redondear. La tercera es un algoritmo de compensación de error, GPTQ, que cuando
redondea un peso ajusta los pesos que todavía no se han redondeado para que el error total no se acumule.

Conviene tener presente el orden de las ideas porque el módulo lo sigue. Primero conviene entender qué se empaqueta y por
qué esos bits importan (unidad E2.1). Después hay que entender por qué una rotación no cambia la función del modelo
(unidad E2.2). Luego se mide la línea base sin nada de eso (unidad E2.3), se aplica la transformada (unidad E2.4), se añade
la compensación Hessiana (unidad E2.5) y, por último, se exporta y se verifica el resultado (unidad E2.6). Cada paso
resuelve un problema que el anterior deja abierto.

== Unidad E2.1 · Empaquetado ternario: `TQ2_0` y `TQ1_0`

=== Por qué importa cuántos bits ocupa cada peso

Un modelo de lenguaje en memoria es, sobre todo, una colección de números. Cuando la inferencia está limitada por la
memoria, que es lo habitual al generar tokens de uno en uno, el cuello de botella no es la aritmética sino el tráfico:
cada token obliga a leer prácticamente todos los pesos desde la memoria. Si cada peso ocupa 16 bits, leer un modelo de
2.000 millones de parámetros supone unos 4 gigabytes por token. Si cada peso ocupa 2 bits, son unos 500 megabytes. La
diferencia no es solo de disco: es de velocidad de generación y de memoria libre para el contexto.

Por eso el curso se obsesiona con los bits por peso, y por eso el término *sub-2-bit* importa. Una representación ternaria
usa solo tres valores, menos uno, cero y más uno. Matemáticamente, la información de un valor entre tres posibilidades
son log2 de 3, es decir, unos 1,585 bits. Ningún formato real puede alcanzar exactamente esa cifra, porque los bits se
guardan en bloques enteros, pero tener la cota en mente sirve para juzgar cada diseño. Un formato que use 2 bits por peso
desperdicia un poco más de 0,4 bits por peso. Un formato que empaquete cinco trits en un byte se acerca mucho más a la
cota.

=== Dos formatos de `llama.cpp`: `TQ2_0` y `TQ1_0`

En el código de `llama.cpp`, el motor de inferencia en C y C++ del proyecto `ggml-org/llama.cpp`, aparecen dos tipos de
bloque ternario. El primero, `TQ2_0`, es el más sencillo: cada peso ocupa 2 bits, así que caben cuatro pesos en un byte.
La codificación asigna el valor menos uno al código cero, el cero al código uno y el más uno al código dos. El código tres
no se usa. Descomprimir es leer dos bits, restar uno y multiplicar por la escala del bloque. No hay ninguna operación rara.

El segundo, `TQ1_0`, aprovecha un hecho aritmético: 3 elevado a 5 vale 243, y 243 cabe en un byte, cuyo rango va de 0 a
255. Eso significa que cinco trits, cada uno con tres valores posibles, se pueden condensar en un único número entre 0
y 242, y guardarlo en un byte. La densidad resultante es de 8 bits por cada 5 pesos, es decir, 1,6 bits por peso antes
de contar la escala. La medición que hace el repositorio del formato real con escala da alrededor de 1,69 bits por peso.
Esa diferencia entre 1,6 y 1,69 no es un error: es el coste de guardar también el factor de escala del bloque.

Hay una lección de método en esa diferencia. Cuando alguien dice "este formato usa 1,6 bits por peso", casi siempre está
hablando de la información de los trits y no del archivo completo. Si quieres saber cuánto pesa el modelo en disco o en
memoria, mide el archivo. El repositorio lo hace: en la tabla de la práctica B3.1, el Qwen3.5-2B en `TQ1_0` ocupa 686,5
MiB, frente a 1211,9 MiB del `Q4_K_M` y 3600,8 MiB del `F16`.

=== Decodificar sin dividir

El detalle más elegante de `TQ1_0` es cómo se descomprime. Un procesador gráfico o un procesador de un teléfono hace
multiplicaciones y desplazamientos muy rápido, pero las divisiones enteras son caras. Si para extraer los cinco trits
tuviéramos que dividir entre 3 y calcular restos, el coste se notaría en la inferencia. El truco es que el número guardado
se puede tratar como un número en coma fija en el que la parte entera de cada multiplicación por 3 es el trit siguiente.

Se hace así. Partimos del byte, que llamamos `xi`, y lo multiplicamos por 3. El resultado puede ser mayor que 255, pero
si lo desplazamos ocho bits a la derecha, es decir, dividimos entre 256 de forma barata, obtenemos el primer trit. Luego
nos quedamos con los ocho bits bajos del producto y repetimos cinco veces. Cada vez sale un trit y el resto queda en
`xi`. Como todo son multiplicaciones, desplazamientos y máscaras, el bucle se puede desenrollar y ejecutar sin
ramificaciones, lo que en una GPU y en un procesador ARM con NEON es importante.

Para que funcione, el codificador tiene que haber guardado el valor de forma compatible. Según el resumen del bloque, la
forma escalar es `b = floor((b_base3 * 256 + 242) / 243)`, donde `b_base3` es el número de cinco trits escrito en base 3.
Vamos a seguir un ejemplo completo para que el mecanismo quede claro, porque es el ejercicio E2-A del resumen contado con
palabras.

Tomemos los cinco pesos `[-1, +1, 0, -1, +1]`. Para pasarlos a base 3 los convertimos primero a dígitos: menos uno pasa a
cero, cero pasa a uno y más uno pasa a dos. Quedan los dígitos `[0, 2, 1, 0, 2]`. El número en base 3 con el primer dígito
como el más significativo vale 0 por 81, más 2 por 27, más 1 por 9, más 0 por 3, más 2 por 1. Son 54 más 9 más 2, es
decir, 65. Aplicamos la fórmula de escalado: 65 por 256 es 16.640; sumamos 242 y obtenemos 16.882; dividimos entre 243 y
tomamos la parte entera, que es 69. Ese es el byte que se guarda.

Ahora la decodificación. Partimos de `xi = 69`. Multiplicamos por 3 y obtenemos 207; desplazando ocho bits sale 0, que es
el trit menos uno. Dejamos los ocho bits bajos, que siguen siendo 207. Multiplicamos: 621. Desplazando sale 2, que es el
trit más uno, y los ocho bits bajos son 109. Multiplicamos: 327. Sale 1, que es el cero, y quedan 71. Multiplicamos: 213.
Sale 0, es decir, menos uno, y queda 213. Multiplicamos: 639. Sale 2, el más uno. Recuperamos exactamente la secuencia
original con cinco multiplicaciones, cinco desplazamientos y cinco máscaras, sin dividir ni calcular restos.

Un error típico al implementar esto es olvidar que la multiplicación por 3 puede desbordar el byte, y por eso hay que
guardar el producto en un entero de 16 bits antes de desplazar. Otro error es invertir el orden de los dígitos, de forma
que el primer trit decodificado sea el menos significativo. La prueba que de verdad protege contra ambos fallos es
codificar y decodificar los 243 posibles valores y comprobar que vuelven a salir idénticos. Ese es el tipo de prueba que
un sprint de este módulo debería incluir antes de dar nada por bueno.

=== Qué dice el repositorio sobre estos formatos

El repositorio no implementa `TQ2_0` ni `TQ1_0` como formatos propios. Lo que sí hace es medir el formato `TQ1_0` del
upstream de `llama.cpp` como línea base ingenua sobre Qwen3.5-2B, y ahí aparece el primer resultado importante de todo
el módulo. Con un tamaño de 686,5 MiB, el modelo produce una perplejidad de alrededor de dos millones, una divergencia
KLD media de 11,95 frente al modelo `F16` y un porcentaje de coincidencia del token más probable (SameTop) prácticamente
nulo. Es decir, el modelo empaquetado no se parece en nada al original. El empaquetado es correcto como empaquetado; el
problema es lo que se empaqueta.

Para la familia Bonsai, el repositorio usa los formatos `PQ2_0` y `PTQ1_0` del fork de PrismML de `llama.cpp`. El `PQ2_0`,
con grupos de 128 pesos por escala, ocupa 493,3 MiB; el `PTQ1_0` ocupa 409,3 MiB, con unos 1,83 bits por peso según el
informe. Estos formatos son los que el resto del módulo y de la práctica B3.1 comparan, y conviene tener claro que son
herramientas distintas del `TQ1_0` upstream aunque la idea de empaquetar trits sea parecida.

Hay un detalle del propio resumen que conviene revisar con honestidad. El resumen habla de `ternary_gptq.py` y de
`export_gguf.py` dentro de un directorio `quant/`. Ese directorio no existe. La implementación equivalente vive en
`b3_1_hadamard_bonsai/` y se reparte entre `gptq_ternary.py`, que hace la compensación GPTQ, y `make_bonsai_ablation.py`,
que construye las variantes del modelo y escribe el GGUF. Si vas a reproducir el módulo, usa esos nombres.

== Unidad E2.2 · Invarianza Hadamard y la idea de compensar el error

=== La identidad que hace posible rotar

Una matriz ortogonal es una matriz cuya inversa es su traspuesta. Dicho de otra forma, si la multiplicas por su traspuesta
obtienes la identidad. La transformada de Hadamard es un caso particular, normalizado, en el que además la matriz es igual
a su traspuesta. Eso significa que aplicarla dos veces devuelve el punto de partida. Matemáticamente se escribe $H^T H = I$,
y en el caso de Hadamard de Sylvester normalizado, $H = H^T = H^(-1)$.

Por qué eso sirve para un modelo lo explica la identidad central de todo el módulo. Una capa lineal calcula un producto
escalar entre un vector de activaciones $x$ y las filas de una matriz de pesos $W$, o, con notación de matrices, $x W^T$.
Si insertamos $H H^T = I$ entre medias, el resultado no cambia: $x W^T = x (H H^T) W^T = (x H)(W H)^T$. Lo que ha pasado es
que hemos guardado los pesos rotados, $tilde(W) = W H$, y rotamos la activación en tiempo de ejecución, $tilde(x) = x H$.
El producto de las dos cosas es exactamente el mismo.

Pensar en un ejemplo pequeño ayuda. Imagina un vector de activaciones con cuatro canales, `[10, 0, 0, 0]`, donde el primero
es un valor atípico gigantesco. Su rotación por una matriz de Hadamard de tamaño 4, normalizada con un factor de un medio,
da `[5, 5, 5, 5]`. Ya no hay ningún canal dominante: la energía se ha repartido por igual. Si la otra mitad del producto
escalar se rota también, el resultado final es idéntico. El sistema ha movido el problema de sitio sin resolverlo, pero
el nuevo sitio es mucho más amable para la cuantización, como veremos en la unidad E2.4.

Esta idea no es nueva en el curso. Ashkboos y colaboradores la usan en QuaRot, donde demuestran que se pueden plegar
rotaciones ortogonales en las capas normalizadoras y en los pesos sin cambiar la función del modelo (QuaRot, 2024). Tseng
y colaboradores la usan en QuIP\#, donde la rotación de Hadamard produce lo que llaman incoherencia y luego se cuantiza
con retículas de tipo E8 (QuIP\#, ICML 2024). Liu y colaboradores, en SpinQuant, plantean que se puede aprender la rotación
en lugar de elegirla al azar (SpinQuant, ICLR 2025). Y QuIP, de Chee y colaboradores, es el trabajo que formaliza con
garantías por qué la incoherencia ayuda a cuantizar a dos bits (QuIP, 2023). Son las lecturas que cubren esta idea.

=== Del error de redondeo a la compensación

Antes de hablar de GPTQ conviene entender el problema que resuelve. Cuando cuantizas un peso, cometes un error: el peso
real es, por ejemplo, 0,42, y lo sustituyes por 0 o por el valor más cercano permitido. Ese error no es grave en sí mismo.
Lo grave es que cada salida de una capa es una suma de muchos productos, y los errores de todos los pesos se suman en
la misma salida. Si los errores son independientes y pequeños, la suma crece poco. Si los errores están correlacionados,
o si el redondeo sistemáticamente empuja en la misma dirección, la suma se dispara.

La idea de compensar el error viene de mucho antes de los LLM. Hassibi y Stork, en 1992, propusieron Optimal Brain Surgeon,
un método para podar redes neuronales que usa la matriz de segundas derivadas para decidir qué peso eliminar y cómo
ajustar el resto para que la pérdida apenas suba (OBS, 1992). La intuición es que el error de eliminar un peso no se
queda en ese peso: se puede repartir entre los demás, y el reparto correcto depende de cómo se relacionan los pesos entre
sí, que es justo lo que codifica la segunda derivada.

GPTQ, de Frantar y colaboradores, aplica una versión de esa idea a cuantizar pesos capa a capa. Redondea los pesos de una
columna de la matriz, mide el error que ha cometido y lo reparte entre las columnas que todavía no se han redondeado,
usando la información de correlación que aportan las activaciones de calibración (GPTQ, ICLR 2023). Es, en esencia, un
descenso por bloques de la pérdida cuadrática en cada capa. La diferencia clave con el redondeo ingenuo, que se suele
llamar RTN por sus siglas en inglés de redondeo al más cercano, es que RTN ignora por completo las demás columnas.

=== Hessiano y Cholesky sin fórmulas innecesarias

El término técnico para esa información de correlación es el Hessiano de la capa. Para una capa lineal con entradas
calibradas $X$, el Hessiano de la pérdida cuadrática es proporcional a $X^T X$. No hace falta que recuerdes la derivación:
basta con saber que la matriz $X^T X$ dice cuánto se mueven juntas las activaciones de dos canales. Si dos canales casi
siempre se activan a la vez, errores en uno de ellos se parecen a errores en el otro, y conviene compensarlos juntos.

En la práctica, el repositorio construye $H = (2 / N) X^T X$, donde $N$ es el número de tokens de calibración, y le suma
un pequeño amortiguamiento de lambda igual a un 1 por ciento de la media de la diagonal. Ese amortiguamiento hace que la
matriz sea invertible aunque algún canal casi nunca se active. Después se calcula su descomposición de Cholesky, que es una
forma de factorizar una matriz simétrica definida positiva en producto de una triangular y su traspuesta. Con ella se
obtiene la inversa de $H$ de forma estable, y esa inversa es la que dice cuánto repartir el error de cada columna sobre
las siguientes.

Vale la pena fijar la intuición del amortiguamiento. Sin él, un canal que nunca se activa en la calibración tiene varianza
cero, y la inversa de $H$ explota. Con él, la matriz se vuelve inofensiva. El precio es que la compensación se suaviza un
poco. Es un compromiso habitual en este tipo de algoritmos y el valor 0,01 del repositorio es el que se usó en las
ejecuciones medidas.

== Unidad E2.3 · Línea base sin rotación ni compensación

=== Para qué sirve una línea base

Un módulo que habla de técnicas avanzadas se equivoca si no empieza por medir lo que pasa sin ellas. El sprint E2.3 pide
exactamente eso: una cuantización rápida con la herramienta `llama-imatrix`, que produce una matriz de importancia a
partir de un corpus, y que se usa para cuantizar Qwen3.5-2B a `TQ1_0`, `TQ2_0` e `IQ1_M` antes de aplicar nada. La matriz
de importancia dice, para cada peso, cuánto contribuye a las salidas según el corpus. Un cuantizador que la conoce puede
dar más precisión a los pesos importantes. Es otra forma de decirle al cuantizador dónde conviene gastar precisión, aunque no compensa errores columna a columna.

La razón de medir la línea base es que sin ella no sabes si una mejora viene de tu técnica o del corpus. Si cuantizas
con una matriz de importancia de Wikipedia y evalúas en Wikipedia, la cifra saldrá bonita por motivos que no tienen nada
que ver con la rotación. El sprint pide un corpus mixto, con texto general, código en Python y C++ y JSON de herramientas,
precisamente para no evaluar en el mismo terreno en el que se ha calibrado.

=== Lo que hay en el repositorio

Conviene decir con claridad lo que el repositorio tiene. En `artifacts/` no hay ningún resultado de `llama-imatrix`. Lo que
sí hay es la medición de `TQ1_0` upstream sin rotación ni calibración, que ya se citó en la unidad E2.1, y las
mediciones de `UD-IQ2_XXS` y `Q4_K_M` de Qwen3.5-2B en la práctica B3.1. Esas cifras no son exactamente las del sprint
E2.3, porque no usan el mismo corpus ni la misma herramienta de calibración, pero sirven como línea base de referencia.
La tabla es elocuente: el `UD-IQ2_XXS` de 732,7 MiB tiene una perplejidad de 26,01 y una KLD de 0,683, mientras que el
`Q4_K_M` de 1211,9 MiB tiene una perplejidad de 13,94 y una KLD de 0,039. Es decir, a dos bits sin rotación ya se pierde
la mayor parte de la calidad, y con cuatro bits se conserva casi todo.

Si vas a hacer el sprint de verdad, anota el commit exacto de `llama.cpp` con el que mides, como indica la práctica. Un
número de perplejidad sin commit es casi inútil dentro de seis meses, porque el upstream cambia el cálculo de bloques con
frecuencia.

== Unidad E2.4 · La transformada rápida de Hadamard por bloques

=== Por qué una transformada rápida

La matriz de Hadamard de tamaño $N$ tiene $N$ filas y $N$ columnas, así que multiplicar un vector por ella, en el caso
general, cuesta $N^2$ operaciones, igual que cualquier matriz densa. Pero la matriz de Hadamard tiene una estructura
recursiva que permite aplicarla con mucho menos trabajo. Es lo que se llama la transformada rápida de Hadamard, en inglés
Fast Hadamard Transform, FHT, o Fast Walsh-Hadamard Transform si se mira desde el punto de vista de las funciones de Walsh.
Funciona como la transformada rápida de Fourier: en lugar de hacer una multiplicación gigante, hace $log_2 N$ pasadas
sobre el vector, y en cada pasada combina pares de elementos con sumas y restas. A esas combinaciones se les llama
mariposas por la forma que dibujan en un diagrama.

Para $N$ igual a 1024, el número de pasadas es 10. En cada pasada se hacen unas 1024 sumas o restas, así que el total es
de unas 10.240 operaciones. Una multiplicación densa de una matriz de 1024 por 1024 contra un vector son unos dos millones
de operaciones, porque hay un millón de productos y otro millón de sumas. El cociente es de unas 200 veces menos trabajo,
o, dicho al revés, la transformada cuesta algo menos del 0,5 por ciento de la multiplicación. Ese es el ejercicio E2-B del
resumen, y la conclusión es la que hace viable todo el método: la rotación es prácticamente gratis frente al producto de
matrices que ya se hace.

Hay un matiz que el número no cuenta. La transformada tiene operaciones de un tipo distinto a la multiplicación, y las
pasadas recorren el vector varias veces. En una GPU eso se resuelve haciendo el vector caber en memoria compartida o en
registros, para no volver a memoria principal entre pasadas. Por eso el resumen dice que las diez pasadas se pueden
amortizar sin lecturas extra de DRAM si el bloque cabe en la memoria compartida.

=== Tamaño de bloque

La transformada se aplica por bloques, no sobre toda la fila de una vez. El resumen propone bloques de 128, 512 o 1024.
La razón es práctica: una rotación de bloque de tamaño fijo se puede implementar de forma eficiente, y una rotación sobre
toda la dimensión del modelo sería más cara. Un bloque grande mezcla más canales y reparte mejor los valores atípicos, pero cuesta más
cálculo y más memoria de trabajo. Un bloque pequeño es más barato y reparte peor esos valores. La elección es un
compromiso entre eficacia y coste, y no hay un tamaño que gane en todos los casos.

El repositorio elige el tamaño 512 para la práctica B3.1 de Bonsai 2. Así lo indican los metadatos `prism.hadamard` del
GGUF, con `block_size=512`, y así lo confirma el contrato de la rotación que el fork de PrismML lee desde el archivo. La
rotación de la capa de atención de claves, en cambio, se hace con un tamaño de 256 y la de valores con 64, según la
ablación de la caché KV. Son decisiones distintas por razones distintas, y no conviene pensar que hay un único tamaño
correcto.

=== Qué mide el repositorio sobre la rotación

La prueba de identidad que hace el repositorio es la que mejor muestra el principio de invarianza. Antes de cuantizar nada,
se inyecta la cabecera `prism.hadamard` en el modelo `F16` y se mide la perplejidad. Con un bloque de tipo identidad, que
no rota nada, la perplejidad es 13,4057 y la KLD frente al original es cero. Con la rotación Hadamard de bloque 512 aplicada
a 151 tensores, la perplejidad sigue en 13,4055 y el porcentaje de coincidencia de token es de 99,951 por ciento. La
diferencia de una décima de milésima en la perplejidad es ruido de redondeo. Eso confirma que la rotación, por sí sola, no
cambia la función del modelo, que es exactamente lo que dice la identidad de la unidad E2.2.

Hay un contraste con el que conviene quedarse. Esa misma rotación, sumada a una cuantización a dos bits con la escala
máxima, no sirve para nada. La escalera de ablación de la unidad E2.6 lo demuestra con cifras. Así que la rotación es
condición necesaria para que la cuantización funcione, pero no suficiente. Esa es la lección más importante de la unidad
y la que el resumen deja implícita en su frase de que la rotación "aplana los picos".

Para el sprint de implementación, el repositorio no tiene un `tests/test_hadamard.py` con pytest. Lo que tiene es una
función de autoprueba dentro de `gptq_ternary.py` que verifica la descomposición de Cholesky, la covarianza rotada y un
término de regularización de cresta. Y `make_bonsai_ablation.py` contiene la construcción de la matriz de Sylvester
normalizada. Si quieres la prueba de involución $H(H(x)) approx x$ con tolerancia de 1e-5 que pide el resumen, es
sencillo añadirla, pero hay que añadirla tú; no existe todavía.

== Unidad E2.5 · GPTQ capa a capa en CPU y en una GPU pequeña

=== El problema de memoria

El resumen plantea que la compensación se haga capa a capa en CPU, con menos de 10 GB de RAM, porque cargar el modelo
completo en FP32 ocupa del orden de 8 a 10 GB solo en pesos, sin contar activaciones. La idea de fondo es correcta: GPTQ
no necesita el modelo entero en memoria a la vez. Necesita, para cada capa, sus pesos, un lote de activaciones de
calibración y la matriz Hessiana de esa capa. Con eso se procesa la capa, se guarda el resultado y se pasa a la siguiente.

El repositorio hace algo parecido, con una diferencia que conviene conocer. Según la cabecera de `gptq_ternary.py`, la
ejecución recorre las subcapas del modelo Qwen3.5-2B una a una, con 18 bloques GatedDeltaNet y 6 bloques de atención
GQA más el FFN SwiGLU, y ejecuta cada bloque en CUDA con precisión FP16 o FP32 en la GTX 1050, con menos de 1,2 GB de VRAM
de pico. Es decir, no es una ejecución puramente en CPU: se aprovecha la GPU, pero solo para una capa cada vez. La lección
práctica es la misma: el modelo completo nunca vive entero en memoria de trabajo. El algoritmo en sí no necesita GPU,
aunque el script está pensado para CUDA; en una máquina sin GPU habría que adaptarlo y esperar más tiempo.

=== La ventana de calibración

La compensación necesita activaciones reales para estimar $X^T X$. La práctica usa 64 bloques de 512 tokens en la
primera ejecución, es decir, 32.768 tokens, y 256 bloques en la ejecución N3A, con una mezcla de 60 por ciento de texto
de chat y 40 por ciento de otros materiales. El script comenta que, en su mezcla de calibración, aproximadamente el 87 por
ciento es texto de WikiText-2 y el 13 por ciento restante es código y JSON. Esa proporción se parece mucho a la que
pedía el sprint E2.3, y no es casual: es la que hace que la compensación no sobreajuste a un solo registro de texto.

Un error de método que conviene evitar es calibrar y evaluar con los mismos tokens. Si la compensación ha visto las
activaciones exactas sobre las que luego mides la perplejidad, la cifra sale mejor de lo que debería. La evaluación de la
práctica se hace sobre `wiki.test.raw`, pero el informe no documenta por separado que los fragmentos de calibración no
se solapen con ese fichero. Si vas a publicar una cifra, comprueba esa separación antes.

=== El bucle por columnas y los bloques de 128

Dentro de cada capa, GPTQ recorre las columnas de la matriz de pesos en orden. Para cada columna cuantiza el peso, calcula
el error que ha cometido, y reparte ese error sobre las columnas que quedan por recorrer, usando la fila correspondiente de
la inversa de $H$. Hacerlo columna a columna sería lento, así que la versión práctica trabaja por bloques de 128 columnas.
Dentro del bloque se compensa de forma exacta, y al final del bloque se propaga el error acumulado a todo lo que queda por
delante. Es lo que se llama GPTQ por bloques, y coincide con el tamaño de grupo de `PQ2_0`, que también es 128.

Hay un detalle de orden que cambia el resultado. El script puede reordenar las columnas por su importancia antes de empezar,
con la opción de orden por activación (`--actorder`). Las columnas con más energía de activación se cuantizan primero, cuando
todavía hay muchos grados de libertad para compensar el error. En la ejecución N3A-2 se probó esa opción junto con escalas
estáticas por grupo, y el resultado fue un poco mejor en coincidencia de token pero peor en perplejidad. Es un ejemplo de
que una optimización local no siempre gana en la métrica global, y conviene medir las dos.

=== Escalas: máximo absoluto frente a TWN

La escala de cada bloque de 128 pesos es lo que decide qué valores quedan en cero y cuáles sobreviven. Con el criterio de
máximo absoluto, la escala es el peso de mayor magnitud del bloque. Esa es la política nativa de `PQ2_0`, según el informe,
y tiene un problema grave: un solo valor atípico grande fija una escala enorme, y casi todos los demás pesos del bloque
quedan redondeados a cero. Es el fenómeno que el informe llama colapso por `d = amax`.

La alternativa es TWN, de Ternary Weight Networks, que elige la escala y el umbral que minimizan el error cuadrático medio
del bloque, en lugar de tomar el máximo. La práctica la implementa con una búsqueda sobre el número de pesos que van a
quedar no nulos. Con TWN, el modelo sin rotación baja la perplejidad de 3,49 millones a unos 20.000, y con rotación más
TWN baja a unos 7.000. No llega a ser un modelo usable, pero la diferencia de órdenes de magnitud muestra que la elección
de escala importa más de lo que parece.

== Unidad E2.6 · Exportar y verificar: de la compensación al GGUF

=== La escalera de ablación

La práctica B3.1 no mide solo el punto de llegada, sino cada escalón. Con el mismo modelo base, el empaquetado final `PQ2_0`
y el mismo tamaño de 493,3 MiB, se construyen variantes que añaden una pieza cada vez. La tabla, con las cifras del informe,
se lee de arriba abajo como una historia.

Sin rotación y con escala por máximo absoluto, la perplejidad es de 3.494.603, la KLD media de 12,58 y el porcentaje de
coincidencia de token es cero. Añadir la rotación Hadamard con esa misma escala baja la perplejidad a 2.797.352, pero el
resultado sigue siendo inutilizable. Sin rotación y con TWN, la perplejidad cae a 19.995 y la coincidencia sube a 1,23 por
ciento. Con rotación y TWN, cae a 6.992, y la coincidencia es de 4,56 por ciento. Ese cociente, 2,86 veces menos perplejidad
por aplicar la rotación a una escala ya buena, es la medida más limpia del efecto de Hadamard que tiene el repositorio.
Los autores del informe lo resumen en que la rotación aplana los valores atípicos, y el dato lo respalda.

Después viene la compensación GPTQ, que es el salto más grande. La perplejidad baja de 6.992 a 58,37, unas 120 veces menos,
la KLD media baja a 1,50 y la coincidencia sube a 47,60 por ciento. Con el mismo tamaño, el empaquetado en `PQ2_0` apenas
cambia la perplejidad respecto al modelo sin empaquetar en `F16`: 58,37 frente a 58,35. Es decir, el empaquetado de dos
bits no añade pérdida apreciable una vez que los pesos ya son ternarios. Por último, la variante N3A-1, con un orden de
calibración de embedding primero y regularización asimétrica, baja a 53,12, y la versión oficial del modelo, Ternary
Bonsai 2 con su entrenamiento posterior, llega a 25,48 de perplejidad, KLD 0,524 y coincidencia de 64,46 por ciento.

La lectura honesta de la escalera tiene dos partes. La primera es que la rotación y la compensación son necesarias y
complementarias: ninguna sola basta. La segunda es que el hueco final entre la mejor variante PTQ, 53,12, y el modelo
oficial, 25,48, no lo cierra ninguna técnica de cuantización posterior al entrenamiento. El informe atribuye ese hueco al
post-entrenamiento consciente de la cuantización que hizo PrismML, y no a la rotación ni a GPTQ. Esa atribución es una
interpretación respaldada por la tabla, no una medida aislada de cada componente, y conviene decirlo así cuando la cites.

Hay además un dato de generación que la perplejidad no muestra. En un duelo de diez prompts con temperatura cero, las
variantes solo GPTQ emitían una marca de fin de texto inmediata en seis de los diez casos, mientras que la N3A-1 lo
eliminó por completo. Es decir, una mejora pequeña de perplejidad puede coincidir con una gran mejora de comportamiento.
Por eso el repositorio no se queda solo con la perplejidad.

=== Exportar al formato GGUF

El último paso es escribir el resultado en un GGUF que `llama.cpp` pueda cargar. El GGUF es un contenedor binario con una
cabecera de metadatos y los tensores. Hay que escribir correctamente la cabecera `prism.hadamard` si el modelo está
rotado, para que el motor sepa que debe rotar la activación en tiempo de ejecución, y hay que marcar el formato de cada
tensor. Un error habitual es olvidar la rotación de la salida compartida con la entrada, que en Bonsai está atada a la
capa de embedding mediante `tied_output`. Si no se avisa al motor, la función del modelo cambia en silencio.

El repositorio hace esa comprobación en dos niveles. El test de identidad en F16 confirma que la cabecera es coherente
con los pesos sin cuantizar: la perplejidad no cambia. Y la comparación entre el `N3` en F16 y el mismo `N3` empaquetado
en `PQ2_0` confirma que el empaquetado no altera el resultado, con una diferencia de 0,023 en perplejidad. La primera
prueba es la más importante para el diseño, porque separa los errores de la rotación de los errores del empaquetado.

=== Lo que no se ha medido: los signos invertidos

El resumen afirma que GPTQ invierte entre un 20 y un 30 por ciento de los signos de los pesos respecto al redondeo RTN, y
lo usa como señal de que la compensación hace algo no trivial. Es una idea razonable: si la compensación cambia un peso
de signo, es porque el redondeo ingenuo se ha corregido en esa dirección. Pero la cifra concreta no aparece en ningún
artefacto del repositorio. Ni `artifacts/` ni el informe la contienen. Por tanto, en esta edición la presento como una
hipótesis a comprobar y no como resultado.

Cómo comprobarlo es sencillo y es un buen ejercicio para el sprint. Se cuantiza la misma capa con RTN y con GPTQ, se
compara el signo de cada peso cuantizado con el signo del peso original, y se cuenta la fracción de pesos cuyo signo
cuantizado cambia entre los dos métodos. Eso da la cifra que el resumen quiere. Es importante no confundir esa fracción con
el error total: un cambio de signo en un peso de magnitud casi cero apenas altera la salida, y uno en un peso grande puede
alterarla mucho. Por eso la métrica útil no es solo el recuento, sino el error ponderado por la importancia del canal.

=== Ejercicios trabajados

El primer ejercicio es el del empaquetado, que ya se resolvió en la unidad E2.1. El segundo es el de la invarianza. Si
$H^T H = I$, y guardamos $tilde(W) = W H$ y $tilde(x) = x H$, entonces $tilde(x) tilde(W)^T = (x H)(W H)^T = x H H^T W^T$.
Como $H H^T = I$, el resultado es $x W^T$. La demostración es de tres líneas y cabe en la pizarra. Lo importante es ver
que el resultado es exacto en aritmética real, no aproximado, y que cualquier diferencia medida en la práctica viene de
la aritmética de coma flotante y no del método.

El tercer ejercicio pregunta por qué, a tan pocos niveles discretos, la compensación puede cambiar tantos signos. La
respuesta cualitativa es esta. Cuando el redondeo de un peso cae cerca del umbral entre dos niveles, el error de ese peso es
grande, porque cualquiera de las dos opciones está lejos del valor real. GPTQ reparte ese error sobre las columnas
siguientes proporcionalmente a la correlación que dice la inversa de $H$. Algunas de esas columnas tienen pesos pequeños,
cerca de cero, que con el reajuste pueden cruzar su propio umbral y cambiar de signo, de forma que el error acumulado de
los canales vecinos se cancele. No hace falta que el número exacto sea 20 o 30 por ciento para que el mecanismo tenga
sentido.

=== Conexiones con el resto del máster

Este módulo se apoya en dos ideas que aparecen en otros bloques. La primera es la de intensidad aritmética y memoria
limitada, que el curso 1 desarrolla con el modelo de roofline (Williams, Waterman y Patterson, 2009). Por qué el empaquetado
de bits importa tanto es una consecuencia directa de ese modelo: si la generación está limitada por memoria, cada bit
ahorrado se traduce en velocidad. La segunda es la de cuantización post-entrenamiento frente a entrenamiento consciente de
la cuantización. BitNet b1.58 entrena pesos ternarios desde cero (Ma y colaboradores, 2024), y EfficientQAT los entrena con
cuantización consciente dentro de un ajuste fino corto (Chen y colaboradores, ACL 2025). La escalera de este módulo muestra
en números por qué el PTQ puro se queda corto frente a esas alternativas.

Hacia delante, el módulo E3 aplica estas técnicas a Gemma 4 E2B y encuentra un resultado negativo que el repositorio ha
documentado. El estado del trabajo en `b3_2_gemma4_edge/README.md` indica que la línea de cuantización ternaria PTQ queda
cerrada, y que no conviene repetirla con otros hiperparámetros sin entrenamiento consciente de la cuantización o con bits
mixtos. Esa conclusión es la lección de fondo del módulo: las tres piezas de E2 son necesarias, pero en un modelo que no
se entrenó para ser ternario no bastan.

#lecturas("circuits", "gersho", "obs", "llmint8", "gptq", "quip", "quipsharp", "quarot", "spinquant")
