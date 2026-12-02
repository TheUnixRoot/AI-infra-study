#import "../../theme.typ": *
#import "../../biblio.typ": lecturas, ref-item, biblio

= Curso 1 · Bloque 1: Arquitectura GPU, CUDA C++ y Profiling (`CHAT-B1`) · Edición extendida

#admonicion("info", "Edición extendida", [
  Versión larga del bloque, escrita para leerla de corrido o escucharla como un audiolibro. La versión corta
  (resumen para micro-sprints de 20 min, ejercicios y prácticas) está en #web-link("docs/campus/curso1/b1-arquitectura-cuda.md")[Curso 1 · B1 · Resumen].
])

Este bloque tiene una pregunta de fondo que se repite en cada unidad: cuando un programa de GPU va lento, ¿qué es lo que le impide ir más rápido? La respuesta honesta casi nunca es "la GPU es lenta". Puede ser que los cálculos sean pocos y la memoria esté ociosa, que haya demasiados cálculos diminutos y la CPU no dé abasto, que la CPU esté esperando a la GPU sin hacer nada, o que el tensor esté repartido en memoria de un modo que obliga a barajar bytes. Cada una de esas causas tiene una firma medible, y el objetivo del bloque es aprender a distinguirlas con números reales en una tarjeta modesta.

La tarjeta es una GeForce GTX 1050 de arquitectura Pascal, con compute capability `sm_61` y 2 GB de memoria. Es una GPU pequeña incluso para su generación, y eso es una ventaja pedagógica. Cualquier cuello de botella aparece con claridad, porque el margen para esconderlo es mínimo. Las mediciones de este texto proceden de las prácticas del repositorio, que se han ejecutado en esa máquina y se guardan en `artifacts/`. Cuando una cifra no se ha medido, se dice explícitamente.

El bloque se organiza en cuatro unidades que van de lo general a lo particular. Primero se fija el modelo mental del hardware, con el modelo Roofline y la forma en que PyTorch representa un tensor. Después se baja a CUDA C++ y se escribe a mano una multiplicación de matrices, paso a paso, para ver por qué el acceso a memoria manda. La tercera unidad enseña a perfilar un sistema completo con Nsight Systems y perf, y a separar lo que está limitado por la CPU de lo que está limitado por la GPU. La cuarta es el salto a la nube, con Triton y Nsight Compute, donde por fin se puede fundir kernels en una GPU moderna. Esa última parte es, por ahora, un plan y no un resultado.

== Unidad B1.1 · Modelo mental de hardware, Roofline y PyTorch internals

Esta unidad tiene que dejarte una frase que puedas repetir sin notas: el rendimiento de un kernel está limitado por lo que le sobra, y casi siempre lo que le sobra es cómputo o ancho de banda. Para llegar a esa frase hace falta una sola magnitud, la intensidad aritmética, y un diagrama que la compare con dos techos. Ese diagrama se llama Roofline y lo popularizaron Williams, Waterman y Patterson en 2009. Es, quizá, la herramienta más útil que se lleva de este bloque.

=== Intensidad aritmética: cuántos cálculos por byte

Pensemos primero en un kernel que suma dos vectores de un millón de números en coma flotante de 32 bits. Por cada elemento hay que leer 4 bytes de un vector, 4 bytes del otro y escribir 4 bytes en el resultado, es decir, 12 bytes de tráfico con la memoria de la GPU. Y por cada elemento se hace una suma, un único FLOP. La relación entre FLOPs y bytes movidos es, por tanto, de un FLOP por cada 12 bytes, algo así como 0,08 FLOP por byte. A esa relación se le llama intensidad aritmética, y se calcula como el número de operaciones dividido entre los bytes que se transfieren desde la memoria principal de la GPU, la DRAM. En la notación del temario, la intensidad $I$ es los FLOPs ejecutados divididos entre los bytes transferidos.

Un kernel con intensidad tan baja no puede ir más rápido que lo que permita la memoria. Da igual cuántos núcleos CUDA tenga la tarjeta: cada FLOP llega acompañado de muchos bytes que hay que traer, y la memoria tiene un ritmo máximo. Ese ritmo es el ancho de banda, que en la GTX 1050 es de unos 112 GB/s según la especificación del fabricante para su bus de 128 bits con memoria GDDR5. Si multiplicas ese ancho de banda por la intensidad obtienes el rendimiento máximo que permite el kernel, medido en FLOP por segundo. Ese es el segundo techo del modelo.

El primer techo es el cómputo: el máximo de FLOP por segundo que la tarjeta puede ejecutar. En la GTX 1050, con sus 640 núcleos FP32 a su frecuencia de boost, son unos 1860 GFLOP/s. El rendimiento alcanzable de cualquier kernel es el mínimo de los dos techos. Por eso el diagrama tiene forma de tejado, con una pendiente que sube mientras la memoria manda y una meseta horizontal cuando manda el cómputo. El punto donde se juntan se llama punto de inflexión o *ridge point*, y se calcula dividiendo el pico de cómputo entre el ancho de banda. Para la GTX 1050, 1860 entre 112 da unos 16,6 FLOP por byte. Cualquier kernel con menos de 16,6 FLOP por byte está, en esta tarjeta, limitado por la memoria, aunque sea muy eficiente en lo suyo.

Hay una trampa que conviene nombrar desde el principio. La intensidad que importa para el modelo es la que cuenta bytes de DRAM, no los accesos que el programa hace en su código. Si un valor se lee dos veces pero la segunda lectura sale de la caché, solo cuenta una vez. Esa es la razón por la que el tiling en memoria compartida, que se estudia en la unidad B1.2, cambia tanto los resultados: no reduce las operaciones, reduce los viajes a DRAM.

=== Una cuenta de servilleta para la GTX 1050

Vamos a hacer la cuenta completa con un ejemplo. Supongamos un kernel que multiplica cada elemento de un tensor de 2048 por 2048 por un escalar y le suma otro. Hay unos cuatro millones de elementos, cada uno con dos FLOPs (la multiplicación y la suma), así que son unos 8,4 millones de FLOPs. La lectura y la escritura se hacen en FP32, con 4 bytes cada una: unos 33,5 MB de tráfico, que es lo que se descubre al leer y escribir el tensor entero. La intensidad es de unos 0,25 FLOP por byte. Muy por debajo de 16,6. El rendimiento máximo que permite la memoria es, por tanto, unos 0,25 veces 112 GB/s, es decir, unos 28 GFLOP/s, algo más del 1 % de los 1860 GFLOP/s de la tarjeta. Esa cuenta dice algo importante antes de escribir una sola línea de código: optimizar las operaciones aritméticas de ese kernel no sirve de nada, porque lo que hay que optimizar es el tráfico.

Compárese con una multiplicación de matrices de 2048 por 2048. Son unos 17,2 GFLOP (dos operaciones por cada término de un producto de tres índices de tamaño 2048). El tráfico mínimo es leer las dos matrices de entrada y escribir la de salida, unos 50 MB. La intensidad ideal es de unos 340 FLOP por byte, muy por encima del punto de inflexión. Eso predice que una buena multiplicación de matrices está limitada por el cómputo, no por la memoria. Y ese dato se puede comprobar en el repositorio: la cuenta da unos 9,2 ms para completar la operación al pico de 1860 GFLOP/s, y cuBLAS mide 10,6 ms en la misma tarjeta, es decir, alrededor del 87 % del pico. La teoría y la medida encajan, y eso es lo que da confianza al modelo.

=== Prefill y decode: por qué el batch importa

El modelo Roofline se entiende mejor cuando se aplica a la inferencia de un modelo de lenguaje, que es el motivo por el que el curso lo introduce tan pronto. Una inferencia tiene dos fases. En la fase de *prefill*, el modelo procesa a la vez todos los tokens del prompt, por ejemplo 2048 de ellos. Cada peso de la red se usa para muchos tokens a la vez, así que la intensidad es alta, del orden de miles de FLOP por byte de peso leído. Ese prefill está limitado por el cómputo. En la fase de *decode*, en cambio, se genera un token cada vez. Con un batch de un solo usuario, cada paso multiplica un vector por matrices de pesos que ocupan gigabytes. Se lee un byte de peso y se hace, en promedio, un FLOP con él. La intensidad ronda 1 FLOP por byte, y el decode es estrictamente limitado por la memoria.

La consecuencia práctica se formula así: subir el batch de decode aumenta la intensidad, porque los mismos pesos sirven para más usuarios a la vez. Si la intensidad sube hasta el punto de inflexión, el decode deja de estar limitado por memoria y empieza a aprovechar el cómputo. Conviene que lo digas con tus propias palabras, porque es la pregunta de control de la unidad: explica sin notas por qué subir el batch en decode eleva la intensidad hasta el codo del Roofline.

Para comprobarlo, hagamos la cuenta del ejercicio B1.1-A del resumen. Un modelo denso de 8 000 millones de parámetros en FP16, es decir, 2 bytes por parámetro, ejecuta un paso de decode con un solo token. Cada parámetro participa en dos FLOP, así que son 16 GFLOP. Los pesos ocupan 16 GB, y como el paso los lee una vez, el tráfico es de 16 GB. La intensidad es 1 FLOP por byte. Sobre una GPU con 312 TFLOP/s de pico y 2000 GB/s de ancho de banda, el punto de inflexión está en 156 FLOP por byte. Como 1 es mucho menor que 156, el paso es de memoria, y la latencia mínima teórica es 16 GB dividido entre 2000 GB/s, es decir, 8 ms por paso. Para acercarse al codo habría que servir a unos 156 tokens a la vez en el mismo paso, de modo que cada lectura de pesos rinda 156 veces más. Esta cuenta ignora la caché KV y la sobrecarga de la red, y conviene decirlo en voz alta cada vez que se hace, porque es el tipo de simplificación que luego se paga en producción.

=== PyTorch internals: storage, shape, stride y offset

Antes de escribir un kernel hay que entender qué le entrega PyTorch. Un `torch.Tensor` no es la matriz en sí, sino dos cosas separadas. La primera es un búfer lineal de bytes en la VRAM, que PyTorch llama `UntypedStorage`. La segunda es un descriptor ligero que vive en la CPU, con la forma (`shape`), la separación en memoria entre elementos consecutivos de cada dimensión (`stride`) y el desplazamiento del primer elemento dentro del búfer (`storage_offset`). Ese descriptor se implementa en la clase interna `TensorImpl`.

La dirección física del elemento de la fila $i$ y la columna $j$ se calcula sumando al origen el desplazamiento inicial más $i$ por el primer stride más $j$ por el segundo stride, y multiplicando todo por el tamaño del tipo. Con un tensor contiguo de 2048 por 2048 en FP32, los strides son $(2048, 1)$: saltar una fila avanza 2048 elementos y saltar una columna avanza uno. La memoria se recorre por filas, que es el orden en que las instrucciones de la GPU quieren leerla.

Ahora viene la observación que cambia la forma de pensar. Si escribes `y = x.transpose(0, 1)`, PyTorch no mueve ni un byte. Lo que hace es intercambiar los strides: el tensor `y` tiene forma $(2048, 2048)$ pero strides $(1, 2048)$. Los punteros de datos de `x` e `y` son idénticos, y así lo verifica la práctica con la comparación `y.data_ptr() == x.data_ptr()`. Esto se llama vista de tamaño cero (*zero-copy*). Es una operación de metadatos, y por eso en la GTX 1050 se mide en unos 0,0036 ms sin tráfico de DRAM. Pero eso es también un aviso: el tensor `y` ya no está contiguo en memoria, y cualquier kernel que lo lea tendrá que saltar.

=== Transponer es gratis, contiguous no

El coste aparece cuando alguien llama a `.contiguous()` sobre `y`. Entonces PyTorch reserva un búfer nuevo en la VRAM y lanza un kernel que copia cada elemento a su nueva posición. Para una matriz FP32 de 2048 por 2048, que ocupa 16 MiB, eso son 16,78 MB leídos y 16,78 MB escritos, es decir, 33,55 MB de tráfico. La práctica B1.1 mide ese caso en 1,004 ms, lo que da unos 33,4 GB/s, el 29,9 % del ancho de banda teórico.

La comparación justa es con `x.clone()`, que copia la misma cantidad de bytes pero leyendo en orden. Ese baseline tarda 0,366 ms, unos 91,8 GB/s, el 81,9 % del pico. La diferencia de 2,74 veces no es un problema de la tarjeta, porque la misma GPU copia a 92 GB/s cuando el acceso es coalescente. La diferencia es el patrón de acceso. Al transponer, el kernel lee por filas y escribe por columnas, y cada escritura cae en una línea de memoria distinta de la anterior. En la matriz de 8192 por 8192, la penalización sube a unas once veces: 8,2 GB/s frente a 92,7 GB/s para la copia coalescente. Cuanto más grande es el tensor, más evidente es el problema, porque las líneas de caché de la GPU no sirven para nada cuando el salto entre accesos es enorme.

Una cuenta de servilleta sirve para comprobar que la medida tiene sentido. Mover 33,55 MB a 112 GB/s debería llevar unos 0,30 ms. El `clone()` tarda 0,37 ms, unos 20 % por encima del ideal, lo cual es razonable para una tarjeta de este tipo. El `contiguous()` tarda más de tres veces ese ideal. La explicación no está en el lanzamiento del kernel ni en la CPU, sino en los accesos desordenados.

#admonicion("tip", "Error típico: transponer para calcular más rápido", [
  Muchos programas hacen `x.transpose(...)` y después llaman a `.contiguous()` "por si acaso", o lo introducen dentro de un bucle. Cada llamada es una copia completa del tensor. Si la operación que sigue acepta tensores no contiguos, no hace falta copiar. Si no los acepta, conviene reorganizar el orden de los ejes en origen, antes de que el tensor se use en un bucle caliente.
])

=== Compilación y fusión, en una frase

PyTorch 2 introdujo `torch.compile`, que tiene tres piezas. TorchDynamo captura el grafo de operaciones de Python, AOTAutograd traza el paso hacia adelante y el de retropropagación, y TorchInductor genera kernels Triton fusionados. Ese último paso es el que elimina los viajes innecesarios a DRAM, y se estudia en la unidad B1.4. Por ahora basta con saber que el compilador necesita una GPU con compute capability al menos 7.0, y que la GTX 1050, con `sm_61`, queda fuera. Ese límite es el motivo por el que el curso reserva la fusión para la nube.

=== Lo que mide la práctica B1.1

La práctica `b1_1_strides/` ejecuta el experimento completo. Crea un tensor de 2048 por 2048 en FP32, comprueba las vistas, mide con eventos de CUDA y repite 50 veces tras un calentamiento de 20, para reducir el ruido de los relojes de la GPU. Su modo `--smoke-test` usa una matriz de 512 por 512 y tarda menos de 30 segundos, pensado para validar el entorno. Los resultados completos están en `artifacts/b1_1_metrics.json`. Si vuelves a ejecutarla en otra máquina, lo que debe mantenerse es la proporción entre el transpose, el clone y el contiguous, más que los milisegundos absolutos.

== Unidad B1.2 · Fundamentos de CUDA C++ en local (`sm_61`)

La unidad anterior dejó una conclusión: el tráfico a memoria manda. Esta unidad enseña cómo se controla ese tráfico escribiendo kernels a mano. Lo haremos con una multiplicación de matrices, la operación más estudiada de la computación científica, porque tiene todos los ingredientes: reutilización de datos, acceso a memoria regular y un techo de cómputo bien definido. La práctica compara cinco versiones, desde una ingenua hasta cuBLAS, y en cada paso se puede explicar qué cambió y por qué cambió el resultado.

=== Warps: la unidad real de la memoria

Lo primero que hay que aceptar es que un hilo de CUDA no es la unidad que la GPU ejecuta. La unidad es el *warp*, un grupo de 32 hilos que avanzan en paso sincronizado y que emiten sus instrucciones de memoria juntos. Cuando los 32 hilos de un warp piden datos, el hardware los agrupa en transacciones. La memoria global se sirve en sectores de 32 bytes, y las líneas de caché L2 agrupan cuatro sectores, es decir, 128 bytes.

Cuál es la forma de agrupar depende de los índices. Si los 32 hilos piden 32 floats consecutivos, que son 128 bytes, la petición cabe en una línea. Si piden 32 floats separados 8192 bytes, cada uno cae en una línea distinta, y el hardware tiene que servir 32 transacciones para entregar 128 bytes útiles. El ancho de banda efectivo cae a una fracción. Esa diferencia se llama coalescencia, y es la regla más importante para leer memoria global en CUDA.

Hay un detalle que conviene recordar. Los hilos de un warp son los que tienen `threadIdx.x` consecutivo, de 0 a 31. Por eso, cuando decidimos qué índice va en `x` y cuál en `y`, estamos decidiendo qué hilos comparten un warp y, por tanto, qué accesos se agrupan. Eso parece un detalle de notación, pero es el origen de casi todas las diferencias de rendimiento de esta unidad.

=== De gemm_naive a gemm_coalesced: el mismo cálculo, otro reparto

En `gemm_naive` el índice `threadIdx.x` corresponde a la fila y `threadIdx.y` a la columna. Eso parece natural, pero tiene un efecto. Los hilos adyacentes de un warp tienen filas distintas y la misma columna. Para el operando `A`, cada hilo lee `A[row * K + k]`, y como las filas están separadas por K elementos, cada hilo pide una zona distinta de memoria. Solo aprovecha 4 bytes de cada sector de 32, lo que en la práctica significa que el 87,5 % del ancho de banda se desperdicia. El operando `B` tiene la misma dirección para todo el warp, así que se sirve con una difusión (*broadcast*) y no cuesta nada. Pero `A` y la escritura de `C` pagan el precio completo.

En `gemm_coalesced` se intercambian los índices. Ahora `threadIdx.x` corresponde a la columna. Los 32 hilos de un warp comparten fila, y para `A` leen la misma dirección, de modo que la difusión sale gratis. Para `B` y para `C` leen columnas consecutivas, que caen en la misma línea de 128 bytes. La cuenta cambia de forma radical. Lo único que se ha hecho es cambiar qué índice se asigna a qué dimensión, y el resultado matemático es idéntico.

Las medidas de la práctica en la GTX 1050, para matrices de 2048 por 2048, son estas: `gemm_naive` tarda 714,6 ms (24,0 GFLOP/s) y `gemm_coalesced` tarda 148,6 ms (115,6 GFLOP/s). La mejora es de 4,81 veces. El código se verifica contra cuBLAS con error máximo cero en la comparación de la práctica, así que la diferencia es solo de rendimiento. Una lección adicional: la mejora llega sin usar memoria compartida, solo reordenando índices, y eso ya merece el cambio de línea.

=== Tiling en memoria compartida: reutilizar en lugar de releer

La coalescencia reduce el coste de cada lectura, pero no reduce el número de lecturas. En una multiplicación ingenua, cada elemento de `A` y de `B` se lee de DRAM una y otra vez, una vez por cada elemento de la salida que lo necesita. El tiling soluciona eso. Un bloque de hilos carga a la vez un tile de `A` y un tile de `B` en la memoria compartida (`__shared__`), que es una memoria dentro del SM mucho más rápida que la DRAM, y luego todos los hilos del bloque multiplican usando esos tiles. Cada float se trae una vez de DRAM y se usa muchas veces desde la memoria compartida.

La versión `gemm_smem_tiled` usa tiles de 32 por 32, con 1024 hilos por bloque y unos 8 KB de memoria compartida (dos matrices de 4 KB). Cada float cargado se reutiliza 32 veces. En la GTX 1050 pasa de 24 GFLOP/s a 281,2 GFLOP/s, es decir, 11,69 veces más que la versión ingenua, y 61,1 ms frente a 714,6 ms. El patrón de carga con doble barrera es importante: la primera barrera `__syncthreads()` garantiza que el tile completo está cargado antes de multiplicar, y la segunda garantiza que todos los hilos han terminado de usar el tile antes de sobrescribirlo con el siguiente. Olvidar cualquiera de las dos produce resultados que cambian de una ejecución a otra, que es el síntoma más desagradable de los errores de sincronización.

Una cosa que conviene comprobar en Pascal es la ausencia de conflictos de banco. La memoria compartida está dividida en 32 bancos, y dos hilos que caen en el mismo banco se serializan. En la versión de 32 por 32, el acceso `As[ty][k]` es una difusión dentro del warp, y `Bs[k][tx]` asigna cada hilo a su propio banco. En la variante de 16 por 16, cada warp cubre dos filas, y los accesos se reparten en bancos distintos o son multidifusión. La práctica verifica que no hay conflictos en ambos casos.

=== Ocupación: el precio de un tile grande

El tile de 32 por 32 parece mejor, y en reutilización lo es, pero trae un coste oculto que se llama ocupación. Un SM de Pascal puede tener hasta 2048 hilos activos y dispone de 65 536 registros. Un bloque de 1024 hilos ocupa la mitad de los hilos del SM, así que solo caben dos bloques a la vez. Si cada hilo usa 32 registros o menos, los dos bloques caben en el registro y el SM trabaja al 100 %. Si el compilador asigna más de 32 registros por hilo, un segundo bloque ya no cabe, y el SM se queda con un solo bloque, es decir, con el 50 % de ocupación. Y como los 32 warps de ese bloque se paran juntos en cada `__syncthreads()`, durante esa espera no queda ningún otro trabajo que ocupe el hueco.

La variante de 16 por 16 usa 256 hilos por bloque y solo 2 KB de memoria compartida. Su reutilización baja a 16, así que hace el doble de cargas desde DRAM y el doble de barreras. Pero en cambio caben hasta ocho bloques por SM, y la caída de ocupación es gradual. Mientras un bloque espera en su barrera, el planificador puede ejecutar warps de otros bloques. Es el mismo principio que la ocupación en CPU, con hilos que se turnan para ocultar la latencia.

La cuenta de servilleta del ejercicio B1.2-A lo deja claro. Con bloques de 1024 hilos y 44 registros por hilo, un bloque necesita 45 056 registros, así que cabe uno solo en 65 536. La ocupación es 1024 de 2048, es decir, el 50 %. Con bloques de 256 hilos y los mismos 44 registros, un bloque necesita 11 264 registros, y caben cinco (65 536 dividido entre 11 264 da 5,8, que se redondea hacia abajo). Eso son 1280 hilos activos, el 62,5 %. Ninguno de los dos números es un techo de rendimiento; solo describen cuántos warps hay disponibles para ocultar latencia. La lección es que el tamaño del bloque no se elige por reutilización sola: se elige por la reutilización, los registros y la ocupación a la vez.

#admonicion("warning", "Cifra del README que se sustituyó", [
  El README original de B1.2 proyectaba rendimientos para `gemm_naive` y `gemm_smem_tiled` que nunca se midieron. Al ejecutar la práctica se vio que ninguno de los dos se acercaba a esas cifras, y se sustituyeron por las medidas. Es un buen recordatorio de que una tabla de rendimiento sin medida detrás no vale como evidencia, por mucho que tenga la forma de un resultado.
])

=== Online softmax y reducciones con shuffle

La última parte de la práctica no es una multiplicación, sino un softmax. Calcular un softmax sobre una fila de $N$ valores exige, en su forma clásica, tres pasadas: una para el máximo, otra para la suma de exponenciales y otra para normalizar. Eso son cuatro accesos lógicos por elemento, si se cuenta la lectura de entrada en las dos primeras pasadas y la escritura al final. El llamado softmax en línea reduce ese número a tres, combinando el máximo y la suma en una sola pasada.

El truco es mantener un par acumulado $(m, d)$, donde $m$ es el máximo visto hasta ahora y $d$ es la suma de las exponenciales relativa a ese máximo. Cuando llega un valor nuevo, si supera al máximo, la suma anterior se reescala multiplicándola por la exponencial de la diferencia de máximos. Milakov y Gimelshein describieron esta idea en 2018, y FlashAttention la usa en su forma por bloques de Dao y colaboradores (2022). Lo que a la práctica le interesa es que la operación de combinar dos pares es asociativa. Eso significa que se puede hacer en cualquier orden, y por tanto en paralelo, dentro de un warp.

Ahí entra la reducción con shuffle. La instrucción `__shfl_down_sync` copia un registro de un hilo a otro dentro del warp, sin pasar por la memoria compartida. Con desplazamientos de 16, 8, 4, 2 y 1, cinco pasos bastan para que el hilo cero tenga la combinación de los 32 pares. Ningún dato sale a DRAM ni a SMEM durante la reducción. La práctica mide un softmax de 1024 por 1024 en FP32: 0,1752 ms para la versión de tres pasadas y 0,1339 ms para la versión en línea, es decir, 1,31 veces más rápida, con un error máximo frente a la referencia en CPU de unos 3e-9.

Un error típico apareció durante el desarrollo y merece contarse. Cuando el número de elementos por fila es 16 o menos, algunos lanes del warp no tienen dato y se inicializan con máximo menos infinito y suma cero. Al combinar dos lanes vacíos, la operación calcula menos infinito menos menos infinito, que es NaN, y ese NaN se propaga a todo el resultado. La solución es comprobar explícitamente si la suma de un lane es cero antes de combinarlo. Es una lección de diseño: en una reducción paralela, los casos vacíos son el origen más frecuente de los errores silenciosos.

=== Qué se midió y qué no

Conviene separar lo medido de lo pendiente. Medido en la GTX 1050: la progresión naive, coalesced y tiled, con los números que ya se han dado; cuBLAS a 1627 GFLOP/s, que son unos 87 % del pico FP32 de unos 1862 GFLOP/s; el softmax en línea. Pendiente: el registro-bloqueo bidimensional y las cargas vectoriales de tipo `float4`, que son lo que cerraría la brecha con cuBLAS. El mejor kernel propio llega a un 17 % de cuBLAS. El README del repositorio menciona esa brecha, y la explicación más probable es la que se acaba de describir, pero no se ha medido todavía con un perfilado detallado. Esa es una pregunta abierta para el alumno que quiera seguir.

Hay un detalle en la práctica que es útil para el oído. Los kernels se compilan con `-arch=sm_61`, y en el repositorio se compila en un contenedor Docker con CUDA 12.6. La compilación para la nube se hace cambiando la variable `CUDA_ARCH` a `sm_89` o `sm_90`, según la GPU. El mismo código, con otra arquitectura, produce binarios distintos, y ese es el punto de partida de la unidad B1.4.

== Unidad B1.3 · Profiling multinivel con Nsight Systems y perf

Una vez que se sabe escribir un kernel, aparece la pregunta que más tiempo ahorra en la práctica profesional: ¿dónde se va el tiempo? Un programa de PyTorch no es un kernel; es un conjunto de llamadas de Python, operaciones que se encolan en la GPU, transferencias entre CPU y GPU y sincronizaciones que bloquean a la CPU. Perfilar significa mirar ese conjunto en el tiempo, no en promedio, para ver qué espera a qué.

=== Un perfil es una pregunta

Antes de abrir cualquier herramienta, conviene formular la pregunta. Si la pregunta es si el cuello de botella es la CPU, el análisis busca huecos en la cola de la GPU. Si es si la GPU está ocupada con trabajo inútil, el análisis cuenta kernels y mide cuánto tráfico mueve cada uno. Si es si la transferencia de datos es lenta, el análisis mira el canal PCIe. Nsight Systems sirve para responder a las tres, siempre que la pregunta esté delante.

La práctica B1.3 usa Nsight Systems en su versión 2024.5.1 nativa de Windows, con la opción `--trace=cuda,nvtx`. Esa opción captura las llamadas a la API de CUDA y los rangos anotados con NVTX, que son marcadores que el propio código coloca alrededor de cada fase. En Linux nativo se añade `osrt`, para capturar las llamadas del sistema operativo. La captura en WSL2 no sirve con esta GPU: nsys captura, pero no logra importar la traza porque la identidad de la GPU no se expone a través de WSL2. Por eso el perfil real se obtuvo en Windows.

=== Antipatrón A: `.item()` en el bucle caliente

El primer antipatrón es llamar a `.item()`, `float(t)` o `t.tolist()` dentro de un bucle de entrenamiento o de inferencia. Esas funciones necesitan el valor en la CPU, así que fuerzan una sincronización: la CPU espera a que la GPU vacíe su cola y luego copia el escalar. En el bucle, eso significa que el hilo de Python se detiene en cada iteración. El remedio es mantener la métrica como tensor en la GPU, acumularla allí, y leerla solo cada cierto número de pasos.

La trampa, que el repositorio documenta con honestidad, es que quitar `.item()` no siempre mejora el tiempo total. Si la CPU no tiene trabajo propio que solapar, la sincronización no es el cuello de botella. Eso lleva al segundo antipatrón, que es más sutil.

=== Antipatrón B: transferencias desde memoria paginable

La memoria que reserva Python por defecto es paginable: el sistema operativo puede moverla o llevarla a disco en cualquier momento. El motor de copia de la GPU no puede leerla directamente, así que el driver de CUDA primero copia los datos a un búfer intermedio anclado en memoria, y después lanza la transferencia PCIe, bloqueando el hilo mientras tanto. Con memoria anclada (*pinned*), creada con `pin_memory=True`, y una copia con `non_blocking=True`, la transferencia va directa por el bus y la CPU sigue trabajando.

En la práctica, sobre un tensor de 16 MiB, la transferencia H2D bajó de unos 3,71 ms a unos 1,78 ms, es decir, 2,08 veces más rápida. Es la única mejora clara del modo optimizado en el tiempo total del paso, con una reducción de algo menos de 2 ms por paso. Un matiz que merece la pena recordar: el ancho de banda PCIe efectivo de esta máquina, según el README, está entre 11,5 y 12,5 GB/s, muy por debajo de los 112 GB/s de la VRAM. Cada byte que viaja por PCIe cuesta unas diez veces más tiempo que un byte dentro de la GPU, y ese es un argumento poderoso para mantener los datos en la GPU siempre que sea posible.

=== Antipatrón C: seiscientos kernels que no se fusionan

El tercer antipatrón es el más caro. Imagina 200 pasos de la forma `x = torch.relu(x * 1.0001 + 0.0001)`. En modo eager, cada operación lanza un kernel independiente: una multiplicación, una suma y una activación, es decir, tres kernels por paso y 600 en total. Cada kernel lee el tensor entero de DRAM y escribe el resultado entero, porque el tensor de 16 MiB no cabe en la caché L2 de un megabyte. El resultado es un tráfico total de unos 20 GB por paso, en lugar de los 33 MB que costaría un solo recorrido fusionado.

Cada kernel tarda unos 362 microsegundos en la GPU, mientras que el coste de lanzarlo desde la CPU es de unos 3,5 microsegundos. La proporción es de cien a uno: el problema no es la sobrecarga de lanzamiento, sino el ancho de banda. Nsight Systems mide unos 93 GB/s por kernel, que es el 83 % del pico teórico de la GTX 1050. La GPU está haciendo bien su trabajo; lo que está haciendo es demasiado trabajo.

Por eso el antipatrón C no se corrige en la GTX 1050. La fusión que lo arregla requiere TorchInductor y generación de Triton, y ambos exigen una arquitectura más reciente. La práctica deja el caso documentado sin simular una fusión que no existe, que es lo que el repositorio llama "no inventar trazas". Esa honestidad es parte del método: si una mejora no se puede medir en la máquina disponible, se dice así y se planifica para la nube.

=== Lectura de nsys en dos minutos

Hay una forma de leer una traza de nsys que sirve para casi todo. Primero se mira la línea de tiempo de la GPU y se busca el hueco entre kernels. Si la GPU está casi siempre ocupada, el cuello de botella está en el cómputo o en la memoria de la GPU, y el siguiente paso es la tabla `cuda_gpu_kern_sum`, que muestra cuánto tiempo pasa en cada tipo de kernel. Si hay huecos largos y la CPU está en una llamada de API bloqueante, el problema es la sincronización, y la tabla `cuda_api_sum` dice qué llamada bloquea. Si las transferencias aparecen largas y separadas, el problema es el canal de memoria del host.

Con esa regla, la práctica llega a una conclusión que a primera vista parece contradictoria. En el modo malo, `.item()` aparece en la traza como una espera de unos 210 ms. Pero esa espera no es coste de sincronización: es la CPU esperando a que terminen los 600 kernels que ya estaban encolados, y que consumen casi todo el paso (unos 218 ms de 223). Quitar la llamada no reduce el tiempo porque el trabajo sigue ahí. Es la ley de Amdahl en su forma más cruda: si una parte domina el tiempo, optimizar las demás no cambia el total.

La consecuencia práctica se resume en una frase. Antes de optimizar la sincronización, hay que comprobar si la CPU tiene trabajo que solapar con la GPU. Si no lo tiene, el remedio está en el cómputo, no en las llamadas. La práctica incluye la opción `--cpu-work-ms` precisamente para mostrar ese efecto: simular trabajo de CPU por paso hace visible la pérdida de solapamiento que causa el `.item()`.

=== Perf y lo que queda pendiente

La otra herramienta del bloque es `perf`, que mira la CPU desde el sistema operativo: fallos de caché, ciclos perdidos y, con los paquetes adecuados, flamegraphs del propio hilo de Python. Es una herramienta exclusiva de Linux. En Windows no existe, y en WSL2 el paquete `linux-tools` no encaja con el kernel del subsistema. El repositorio por tanto no tiene una medida de `perf` en la GTX 1050, y la práctica B1.3 lo deja como pendiente, para ejecutarlo en Linux nativo o en la nube. Esa es una ausencia explícita, no un hueco que se haya rellenado con otra cosa.

== Unidad B1.4 · Salto a la nube: Triton y Nsight Compute

Esta última unidad es la más breve en resultados, porque lo que describe todavía no se ha medido en el repositorio. Su valor está en ser el puente que cierra el antipatrón C, y en mostrar cómo se planifica una ráfaga de nube sin gastar dinero en vano.

=== El modelo de programación de Triton

CUDA C++ obliga a pensar en hilos, en bancos de memoria compartida y en la sincronización entre ellos. Triton propone otro nivel: el programador escribe bloques de programa, donde cada bloque procesa un trozo vectorizado de datos. Las operaciones son vectores: `tl.load` lee un bloque de memoria con una máscara, `tl.arange` genera índices, y el compilador se encarga de la coalescencia, del uso de memoria compartida y de la asignación de registros. El código resultante se traduce a través de MLIR y LLVM hasta PTX, que es el lenguaje intermedio de NVIDIA.

Para la intuición basta con esto. En CUDA, el programador decide qué hace cada hilo. En Triton, decide qué hace cada bloque y el compilador decide qué hace cada hilo. A cambio se pierde control fino, y se gana velocidad de escritura y, en muchos casos, un rendimiento cercano al de una implementación manual. El repositorio fija el soporte oficial de Triton en `sm_80` o superior, lo cual deja fuera la GTX 1050 y deja dentro las L4 y L40S de la nube.

=== Fusión: contar viajes a HBM

La fusión es la idea que hay que entender. Un softmax o una normalización RMS ejecutados en modo eager suelen leer y escribir varias veces el tensor, cuatro, cinco o seis pasadas según la operación. Un kernel fusionado lee el tensor una vez, hace todos los cálculos con valores intermedios en registros y en la memoria compartida del bloque, y escribe el resultado una vez. Ese es el objetivo de los dos kernels de la práctica prevista, un softmax fusionado y un RMSNorm fusionado.

El cálculo de ahorro es el mismo de la unidad B1.1. Si el paso eager mueve unos 20 GB por cada 200 operaciones sobre un tensor de 16 MiB, el paso fusionado debería mover solo una lectura y una escritura por bloque de operaciones, es decir, unos 33 MB. La mejora teórica es grande, pero el dato real es el que hay que medir en la L4, y el repositorio todavía no lo tiene. Esa diferencia entre predicción y medida es la que el curso quiere que el alumno sepa explicar.

Al hablar de memoria de la nube conviene no perderse en siglas: lo que importa es el tráfico con la DRAM de la GPU, sea cual sea su tecnología, y la pregunta es siempre la misma: cuántas veces ha viajado cada byte.

=== Leer Nsight Compute: velocidad de la luz y paradas

Nsight Compute (`ncu`) perfila un kernel en lugar de una aplicación. La práctica prevista lo ejecuta con `--set roofline` para obtener un informe en CSV. La primera sección que se lee es la de velocidad de la luz (*Speed of Light*), que compara el porcentaje de uso del cómputo con el porcentaje de uso de la memoria DRAM. Si el kernel está lejos de ambos techos, el problema es otro, normalmente la latencia o la ocupación. Si está cerca del techo de memoria, la fusión es el remedio. Si está cerca del techo de cómputo, ya no hay mucho que ganar sin cambiar el algoritmo.

La segunda sección son las razones de parada de los warps. Un warp parado está esperando algo, y la razón dice qué. Si la razón es esperar datos de memoria lenta, el kernel está limitado por memoria. Si es esperar una barrera o una dependencia corta, el problema es de sincronización o de instrucciones dependientes. Si es saturación de la unidad aritmética, el kernel ya está en el techo de cómputo. Con esas tres categorías se puede leer casi cualquier informe de ncu sin perderse.

#admonicion("warning", "Estado de B1.4: plan, no resultado", [
  En el repositorio todavía no existe la carpeta de la práctica B1.4, ni hay fused softmax ni fused RMSNorm en Triton, ni informe de `ncu` en `artifacts/`. Los números que aparecen en esta unidad son predicciones y cuentas de servilleta, y así deben tratarse. La fusión sobre la L4 es el siguiente paso que el repositorio tiene que ejecutar y medir.
])

=== Cómo se planifica una ráfaga de nube

El procedimiento sigue una regla de la casa: no se alquila ninguna GPU sin haber completado la parte `[PREP]`. La parte local se hace en la GTX 1050, con el código de Triton escrito y probado en modo de comprobación, sin ejecutar sobre la GPU que no lo soporta, y con el benchmark preparado para correr en un minuto. Solo después se levanta la máquina de nube, una L4 con `sm_89`, y el primer comando de la máquina debe ser `sudo shutdown -h +90`, que la apaga automáticamente. Ninguna GPU se deja encendida. La práctica prevista ejecuta el benchmark de Triton frente a eager y frente a `torch.compile`, mide con `triton.testing.do_bench`, y guarda el perfil de `ncu` en `artifacts/`.

El coste de esa planificación es pequeño y el beneficio es grande. Una hora de L4 cuesta poco, pero una hora sin plan puede costar la tarde entera en depuración. Lo que el repositorio pide al alumno es que la ráfaga sea corta y tenga una pregunta concreta: cuántos bytes de DRAM se ahorran con la fusión, y cuánto tiempo se gana. Si la respuesta es "mucho", el resultado se publica en el informe con su medida. Si es "poco", el resultado también se publica, porque también enseña algo.

== Síntesis: lo que el bloque deja en la mano

Si el alumno recuerda una sola cosa de este bloque, que sea el orden de las preguntas. Primero se pregunta por la intensidad aritmética, para saber si el kernel está limitado por cómputo o por memoria. Después se pregunta por el patrón de acceso, para saber si los bytes se usan una vez o se desperdician. Luego se pregunta por la reutilización, para saber si cada byte que viaja se aprovecha varias veces. Por último, se pregunta por la sincronización y la CPU, para saber si la GPU está parada esperando órdenes. Esas cuatro preguntas cubren casi todos los problemas de rendimiento de un programa de GPU, y son las que se practican en las cuatro unidades.

El bloque también deja una forma de trabajar. Cada afirmación se apoya en una medida o en una cuenta que se puede repetir, y las que no se han medido se dicen en voz alta. Esa disciplina es la que separa un informe de rendimiento de una opinión sobre el rendimiento, y es la que el curso espera que el alumno aplique en su trabajo, en la GTX 1050 o en la nube.

#lecturas("roofline", "pmpp", "caqa", "udl", "llmc", "flash")
