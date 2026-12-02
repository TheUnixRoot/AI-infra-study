#import "../../theme.typ": *
#import "../../biblio.typ": lecturas, ref-item, biblio

= Curso 1 · Bloque 2: Motores de Inferencia, KV-Cache y Cargas Agénticas (`CHAT-B2`) · Edición extendida

#admonicion("info", "Edición extendida", [
  Versión larga del bloque, escrita para leerla de corrido o escucharla como un audiolibro. La versión corta
  (resumen para micro-sprints de 20 min, ejercicios y prácticas) está en #web-link("docs/campus/curso1/b2-motores-kv-cache.md")[Curso 1 · B2 · Resumen].
])

Este bloque responde a tres preguntas que parecen sencillas y no lo son. La primera: cuánta memoria necesita un modelo de lenguaje para atender a un usuario, y cuántos usuarios caben a la vez en una tarjeta. La segunda: por qué dos motores de inferencia que sirven el mismo modelo en la misma GPU pueden dar latencias muy distintas. La tercera: qué hace un servidor cuando la memoria se llena y llegan más peticiones de las que puede atender. Para contestarlas hacen falta tres piezas. La primera es el KV-cache, la caché donde el modelo guarda, para cada token ya procesado, la información que la atención necesitará en los pasos siguientes. La segunda es el reparto del trabajo entre el *prefill*, que procesa el prompt entero de una vez, y el *decode*, que genera un token por paso. La tercera es la planificación: qué peticiones entran en cada paso, cuáles se aparcan y cuáles se expulsan cuando los bloques de memoria se agotan.

Conviene decir desde el principio qué está medido y qué no. La calculadora de la unidad B2.1 se ejecuta en CPU, sin GPU, y sus cifras son analíticas; están guardadas en `artifacts/b2_1_kv_report.json` y el informe de resultados las reproduce. La comparación entre vLLM y SGLang de la unidad B2.2 está preparada pero no ejecutada: necesita una GPU de nube, y hasta que se haga no existen tablas de latencia reales del curso. Los números redondos que aparecen en las explicaciones son ejemplos, y se marcan como *ilustrativos*. Esa distinción es la misma que el máster pide en todo su contenido, y conviene mantenerla al escuchar, porque en serving es fácil confundir una cuenta de servilleta con una medida.

El bloque se organiza en cuatro unidades. La B2.1 fija la aritmética de la memoria: cuánto ocupa cada token, cuánto cada secuencia y cuánto queda para el batch. La B2.2 compara dos motores de código abierto, vLLM y SGLang, con la misma carga y el mismo método de medida. La B2.3 presenta el lado de NVIDIA: TensorRT-LLM y la arquitectura Dynamo, con la idea de separar prefill y decode en máquinas distintas. La B2.4 aplica todo lo anterior a un caso concreto, las cargas agénticas, en las que decenas de agentes repiten el mismo prefijo enorme y exigen respuestas con un formato estricto.

== Unidad B2.1 · Aritmética del KV-Cache, Atención y Prefill vs. Decode

Esta unidad debería dejarte una capacidad concreta: dado un modelo y una tarjeta, poder estimar en papel cuántas secuencias de 8 000 tokens caben. Esa estimación no es un ejercicio académico. Es la primera pregunta que se hace cualquier equipo que dimensiona un servicio, porque decide cuántas GPU hay que alquilar y con qué precisión conviene guardar los pesos y la caché. Las ideas son pocas, pero hay que manejarlas con soltura, así que vamos despacio.

=== Por qué el modelo guarda una caché

Un Transformer genera texto de izquierda a derecha, un token cada vez. Para producir el token número 500, la capa de atención necesita comparar la consulta de ese token con las claves de los 499 anteriores y combinar sus valores. Si cada vez que se genera un token se recalcularan las claves y los valores de todo el pasado, el coste crecería con el cuadrado de la longitud. Para evitarlo, el modelo guarda las claves y los valores de cada token en cuanto los calcula, y en los pasos siguientes solo calcula las claves y los valores del token nuevo. Esa memoria guardada se llama KV-cache, y su tamaño crece de forma lineal con la longitud de la secuencia.

La consecuencia es la que todo el bloque tiene que grabar. El KV-cache no ocupa la memoria de los pesos del modelo, que es fija, sino la de cada conversación en curso, que crece sin parar mientras la conversación dure. Un modelo pequeño con pesos ligeros puede tener un KV-cache enorme si atiende muchas conversaciones largas a la vez. Por eso la pregunta de capacidad no se responde mirando solo el tamaño del modelo.

=== La fórmula, paso a paso

Para un modelo con MHA, o con GQA, que es la variante que usan casi todos los modelos abiertos actuales, la memoria del KV-cache se calcula con una fórmula que se puede leer en voz alta. Se multiplica el número de capas por el número de cabezas de clave y valor, por la dimensión de cada cabeza, por la longitud de la secuencia, por el número de secuencias del batch, por el número de bytes de cada elemento. Y después se multiplica todo por 2, porque se guardan dos tensores por capa, las claves y los valores.

Esa lectura es casi toda la teoría. Las palabras clave son tres. Las capas (`L`) son los bloques apilados del Transformer. Las cabezas de clave y valor (`n_kv`) son el número de grupos de claves y valores que se guardan en cada capa. La dimensión de cabeza (`d_head`) es el tamaño de cada uno de esos vectores. El resto son multiplicadores: longitud, batch y bytes por elemento.

La palabra que más confunde es «cabezas de clave y valor». En la atención clásica, MHA, cada cabeza de consulta tiene su propia cabeza de clave y de valor, así que `n_kv` coincide con el número de cabezas de consulta. En GQA, varias cabezas de consulta comparten un mismo par de claves y valores, y entonces `n_kv` es menor. Ese cambio no altera la calidad de la atención de forma apreciable en los modelos que lo usan, y reduce el KV-cache en la misma proporción en que se reduce `n_kv`. Es la razón por la que casi todos los modelos recientes usan GQA. El detalle se desarrolla en la literatura original de Transformers, y en el repositorio se aplica sin ambigüedad: la calculadora toma `n_kv` del `config.json` de cada modelo.

=== Ejemplo trabajado: Llama-3-8B

Hagamos la cuenta con un modelo real, Llama-3-8B, cuya configuración está en la calculadora. Tiene 32 capas, 32 cabezas de consulta, 8 cabezas de clave y valor y una dimensión de cabeza de 128. Con pesos y caché en FP16, que son dos bytes por elemento, la cuenta es esta: 2 por 32 capas, por 8 cabezas, por 128 dimensiones, por 2 bytes. Eso da 131 072 bytes por token, es decir, 128 KiB. Con una secuencia de 8 192 tokens, la memoria es 8 192 veces 128 KiB, que son exactamente 1 GiB por secuencia.

Ahora imagina que el modelo fuera MHA, con las 32 cabezas de clave y valor en lugar de 8. El mismo cálculo daría 512 KiB por token, cuatro veces más. Esa es la ganancia práctica de GQA en una sola cuenta, y conviene recordarla cada vez que alguien proponga un modelo sin explicar su tipo de atención.

La calculadora confirma la cifra y la traduce a capacidad. La tarjeta de referencia de la nube es una H100 de 80 GiB, y la calculadora supone que se puede usar el 90 % de la memoria, lo que deja 72 GiB, y resta 2 GiB de *overhead* para buffers, kernels y fragmentación. Quedan 70 GiB útiles. Los pesos de Llama-3-8B en FP16 ocupan unos 15 GiB, así que quedan unos 55 GiB para el KV-cache. Como cada secuencia de 8 192 tokens ocupa 1 GiB, caben 55 secuencias. En la L40S, de 48 GiB, la memoria útil es de 41,2 GiB, con los mismos pesos quedan unos 26 GiB, y caben 26 secuencias. Esos son los números que aparecen en el informe.

Si los pesos y la caché pasan a FP8, de un byte por elemento, los pesos bajan a unos 7,5 GiB y el KV-cache de cada secuencia baja a 0,5 GiB. En la H100 quedan unos 62,5 GiB para la caché, y caben 125 secuencias. Es decir, la misma tarjeta sirve más del doble de usuarios concurrentes cuando el número se cambia de precisión, sin tocar la arquitectura del modelo. Conviene decirlo de otra manera, porque es la lección práctica: la precisión de la caché es una palanca de capacidad tan importante como la compra de otra GPU.

=== MLA y el caso de DeepSeek-V3

DeepSeek-V3 cambia la fórmula, no solo sus números. Su atención se llama MLA, Multi-Head Latent Attention, y se describe en el informe técnico de DeepSeek-AI (2024). La idea es que, en vez de guardar claves y valores separados para cada cabeza, el modelo comprime la información de cada token en un vector latente conjunto, de dimensión `kv_lora_rank`, que vale 512 en este modelo. Además guarda una clave auxiliar de dimensión `qk_rope_head_dim`, que vale 64, para llevar la codificación posicional RoPE por separado. La memoria por token queda como 61 capas por la suma de 512 más 64, multiplicado por los bytes de cada elemento. Y no hay factor 2, porque el vector latente sustituye al par de tensores.

Con esa fórmula, DeepSeek-V3 necesita 68,6 KiB por token en FP16. Qwen2.5-72B, que es un modelo GQA con 80 capas y 8 cabezas de clave y valor, necesita 320 KiB por token en FP16. La proporción es de unas 4,7 veces a favor de DeepSeek-V3 con la misma precisión. Cuidado con una comparación común y engañosa: si se compara el KV de DeepSeek-V3 en FP8, de 34,3 KiB, con el de Qwen2.5-72B en FP16, de 320 KiB, el cociente sale de unas 9,3 veces, pero una parte de esa diferencia es de precisión y no de arquitectura. Lo correcto es separar las dos palancas.

Hay que añadir una advertencia sobre los pesos. DeepSeek-V3 tiene unos 671 000 millones de parámetros. En FP8 son unos 625 GiB solo de pesos, que no caben en una H100. Con 70 GiB útiles por tarjeta, hacen falta al menos nueve H100 para guardar los pesos, y esas nueve ya no dejan prácticamente sitio para la caché de muchas secuencias. Por eso en el informe la fila de DeepSeek-V3 dice que necesita varias máquinas. La ventaja de MLA en el KV-cache es real, pero llega después de resolver el problema de los pesos.

=== Presupuesto de VRAM y la trampa del overhead

El presupuesto de memoria se resume en una ecuación. La memoria útil es la memoria total multiplicada por la fracción de utilización que se configura, menos un overhead fijo. Lo que queda después de restar los pesos es lo que puede usar el KV-cache, y el número de secuencias concurrentes es ese sobrante dividido entre la memoria de una secuencia completa. Si el sobrante no alcanza para una sola secuencia, el servicio no puede arrancar con esa configuración, y la calculadora lo marca como `OOM: Available KV < 1 seq`.

El error típico es olvidar el overhead. En una tarjeta de 80 GiB, pensar que el 100 % está disponible es optimista, porque el propio runtime de CUDA, los kernels precompilados, las cachés de grafos y la fragmentación de la asignación consumen memoria que no aparece en la cuenta de los pesos. La calculadora usa 2 GiB como estimación prudente; en producción conviene medir el margen real con la herramienta del motor que se vaya a usar, y no fiarse de la cifra teórica.

Un segundo error habitual es olvidar que los pesos pueden no caber en absoluto. Qwen2.5-72B en FP16 ocupa unos 135 GiB de pesos. No cabe en una H100 de 80 GiB, así que necesita dos tarjetas solo para los pesos, y el KV-cache queda repartido entre ellas. En FP8, los pesos bajan a unos 67,7 GiB, y entonces sí caben en una H100, pero quedan solo 2,29 GiB libres. Como una secuencia de 8 192 tokens con KV en FP16 ocupa 2,5 GiB, no entra ni una. Con el KV en FP8, que ocupa 1,25 GiB por secuencia, entra exactamente una. El informe lo resume así: en una sola H100, Qwen2.5-72B solo sirve una conversación de 8k cuando la caché también está en FP8, y en producción se usaría tensor parallelism para repartir pesos y caché entre varias tarjetas.

=== Preemption: cuando la memoria se llena en mitad de la conversación

La calculadora trabaja con una foto fija: cuántas secuencias caben al mismo tiempo. Un servidor real trabaja con una película. Las peticiones entran y salen, cada una tiene una longitud distinta y la caché crece token a token. Cuando los bloques de memoria se agotan, el *scheduler* del motor tiene que decidir qué hacer. La opción más sencilla es esperar, pero eso rompe el flujo de tokens de todas las conversaciones activas. La opción habitual es expulsar, o *preempt*, a alguna de las peticiones en curso. Los motores modernos que usan paginación del KV-cache, como vLLM, pueden recalcular más tarde la caché de la petición expulsada, o intercambiarla a memoria de CPU, según la versión y la configuración. Ambas soluciones tienen coste: recalcular significa repetir un prefill que ya se hizo, y el intercambio significa mover bytes por el bus PCIe.

Lo que el usuario percibe es un salto en el percentil 99 de la latencia del primer token. La petición expulsada vuelve a la cola, espera a que haya memoria y después repite trabajo. Sus tokens siguientes también tardan más. Por eso el dato que vigila un operador no es solo la latencia media, sino el p99 y el número de expulsiones. Un servicio puede tener un TPOT mediano excelente y, aun así, un p99 de TTFT desastroso si el batch supera de forma intermitente lo que cabe en la caché. Ese es el patrón que el bloque entrena a reconocer.

=== Prefill frente a decode, y los tres SLO

Hay que volver al Roofline de la unidad B1.1, porque el prefill y el decode tienen firmas distintas. El prefill procesa muchos tokens a la vez, así que cada peso se usa para varios cálculos y la operación está limitada por el cómputo. El decode genera un token por paso, y en cada paso se lee casi todo el modelo desde la memoria para hacer muy poco cálculo, así que está limitado por el ancho de banda. Roofline (Williams, Waterman y Patterson, 2009) es la herramienta para pensar en esto, y la guía de Austin et al. (2025) en *How to Scale Your Model* aplica exactamente el mismo razonamiento a Transformers con cuentas de servilleta.

De ahí salen las tres métricas que el curso usa como SLO. La primera es el TTFT, *time to first token*, el tiempo hasta el primer token de salida. Está dominado por el prefill del prompt y por el tiempo que la petición pasa en cola. La segunda es el TPOT, *time per output token*, o su versión por paso, la ITL, el intervalo entre tokens consecutivos. Está dominado por el decode, y por tanto por el ancho de banda de la memoria y el tamaño del batch. La tercera es el goodput: el número de peticiones por segundo que cumplen a la vez el TTFT y el TPOT objetivo. Esta última es la más útil para decidir una configuración, porque un servidor que atiende muchas peticiones fuera de SLO no ha servido nada a nadie.

El conflicto entre métricas es el corazón del tema. Un batch grande de decode eleva el aprovechamiento de la GPU, porque los pesos se leen una vez para muchos usuarios. Pero también alarga el tiempo de cada paso y puede desplazar el prefill de las peticiones nuevas, que sube el TTFT. Subir el batch mejora el número de tokens por segundo y empeora la latencia por usuario. Ajustar un motor es, en gran medida, encontrar el punto en el que el goodput es máximo antes de que alguna de las dos latencias rompa su objetivo.

=== Cómo se lee el informe

El informe de la unidad B2.1 contiene una matriz de tres modelos, tres combinaciones de precisión y dos tarjetas. Conviene leerla por filas, no por columnas, porque cada fila cuenta una historia. Llama-3-8B es el caso sano: el modelo cabe holgadamente y la precisión de la caché decide casi toda la capacidad. Qwen2.5-72B es el caso de la presión: los pesos son el problema y la caché compite con ellos por cada gigabyte. DeepSeek-V3 es el caso de la escala: su caché es pequeña por token, pero el modelo entero exige varias máquinas antes de que la caché importe. Un buen dimensionamiento empieza por identificar en cuál de los tres casos está uno.

El cálculo se ejecuta con `cd b2_1_kv_cache && ./run.sh`, sin GPU y en segundos. Por eso es una herramienta de primera parada: sirve para descartar configuraciones inviables antes de alquilar nada. La cuenta exacta importa, pero lo importante es el orden de magnitud. Un error de un 5 % en la memoria puede cambiar la concurrencia en unas pocas secuencias, y eso no decide nada. Un error de un factor dos, por olvidar el tipo de atención o la precisión, decide todo.

#admonicion("warning", "Error típico", [
  Confundir el número de parámetros con la memoria del KV-cache. Un modelo pequeño con atención MHA puede necesitar más caché por token que un modelo enorme con MLA, porque la forma de la atención decide la caché y no el número de parámetros. La caché depende de la arquitectura de atención, no del tamaño total del modelo.
])

=== Ejercicio resuelto: B2.1-A

El ejercicio pide calcular a mano la caché de un modelo con 40 capas, 40 cabezas de consulta, 8 cabezas de clave y valor y dimensión de cabeza 128, con secuencias de 32 768 tokens. Los pesos en FP16 ocupan 28 GiB y la H100 tiene 70 GiB útiles. Este es el orden de la cuenta, con cifras ilustrativas de un modelo hipotético.

Primero, el KV por token. Dos tensores, 40 capas, 8 cabezas, 128 dimensiones y 2 bytes dan 163 840 bytes, es decir, 160 KiB por token. Segundo, la memoria de una secuencia de 32 768 tokens: 32 768 veces 160 KiB son 5 242 880 KiB, que son 5 GiB exactos. Tercero, la memoria libre para la caché: 70 GiB menos 28 GiB de pesos dan 42 GiB. Cuarto, el número de secuencias: 42 entre 5 da 8,4, así que caben ocho secuencias completas a la vez. El resultado es ocho, no nueve, y el redondeo debe hacerse hacia abajo, porque una novena secuencia no entra. Conviene notar que el ejercicio no mide nada: es una estimación de capacidad que luego habría que validar con el motor real.

#lecturas("attention", "paged", "scalingbook", "roofline", "fp8", "deepseekv3", "udl")

== Unidad B2.2 · Comparativa Práctica: vLLM vs. SGLang y FlashInfer

Esta unidad trata de comparar dos motores de serving sin engañarse. Es fácil publicar una tabla en la que uno gana, y casi siempre la razón está en la carga de prueba y no en el motor. Por eso el diseño de la práctica importa tanto como sus resultados, y por eso la unidad empieza por cómo se mide.

=== Qué se compara, y en qué condiciones

La práctica usa `Qwen/Qwen2.5-Coder-7B-Instruct` en BF16, sobre una L40S o una H100 de nube. Los dos motores reciben la misma carga: 1 024 tokens de entrada, 256 tokens de salida y niveles de concurrencia de 1, 8, 32 y 64 peticiones simultáneas. El harness arranca un motor, espera a que responda su endpoint de salud, mide la carga, lo para y libera la memoria antes de arrancar el siguiente. Así no hay dos servidores compitiendo por la misma VRAM.

La primera decisión de diseño es la más importante. Los prompts se generan como identificadores de token aleatorios y únicos por petición. Parece un detalle, pero es una protección contra un sesgo: si todas las peticiones comparten el mismo prefijo, un motor con caché de prefijos gana por una razón que no tiene que ver con su núcleo de cálculo. El diseño mide primero el caso puro, sin prefijo compartido, y después un caso separado con una fracción de prefijo compartido, de modo que el ahorro de la caché se vea aparte y no se mezcle con la velocidad de cada motor.

La segunda decisión es forzar la longitud de salida. Las peticiones usan `ignore_eos` y `min_tokens` para que el modelo genere exactamente 256 tokens, aunque quiera terminar antes. Sin eso, cada motor generaría longitudes distintas y las latencias no serían comparables. Por último, el cliente hace un calentamiento antes de medir, porque la primera petición siempre paga la compilación de kernels y la carga de memoria.

=== PagedAttention y la caché de prefijos en vLLM

vLLM se apoya en la idea de PagedAttention, descrita por Kwon et al. (2023). En vez de reservar para cada secuencia un bloque contiguo de memoria del tamaño máximo posible, el KV-cache se divide en páginas de tamaño fijo, y cada secuencia tiene una tabla que apunta a sus páginas. Eso evita la fragmentación que deja la reserva contigua, porque una secuencia corta no desperdicia el espacio de una larga, y permite compartir páginas entre peticiones. Esa misma estructura hace posible el *automatic prefix caching*, o APC, que reutiliza las páginas de un prefijo ya calculado cuando llega una petición que empieza igual.

La reutilización por prefijo tiene una condición que se olvida con frecuencia: el prefijo tiene que coincidir token a token, desde el principio. Un cambio de una sola palabra al inicio del system prompt invalida la caché desde ese punto. Por eso, en una carga agéntica, el orden de las partes del prompt es una decisión de rendimiento. Lo fijo debe ir primero y lo variable al final.

=== RadixAttention en SGLang

SGLang propone otra organización, RadixAttention, descrita por Zheng et al. (2023). Su caché de prefijos se guarda en un árbol radix: cada nodo contiene una secuencia de tokens y apunta a sus valores de KV, y las ramas representan las bifurcaciones donde dos conversaciones dejan de coincidir. Cuando llega una petición, el motor recorre el árbol y reutiliza el prefijo más largo que ya tiene. Cuando falta memoria, desaloja las hojas menos usadas recientemente, con una política LRU. Esta estructura encaja muy bien con los programas multi-llamada, donde un mismo contexto se bifurca en varias respuestas, y con los agentes que vuelven a un contexto anterior tras una herramienta.

El otro rasgo que distingue a SGLang es el planificador. La idea, según la documentación del proyecto, es solapar el trabajo de la CPU, que prepara el siguiente batch, con el trabajo de la GPU, que ejecuta el paso actual, para que la GPU no espere a la CPU. Conviene que cada afirmación de rendimiento de ese planificador se compruebe en la versión instalada, porque cambia con frecuencia, y la práctica no lo ha medido todavía.

=== FlashInfer: atención sobre lotes irregulares

Hay una tercera pieza que aparece en ambos motores: los núcleos de atención. En decode con continuous batching, cada petición del lote tiene una longitud de KV distinta, y sus bloques no están contiguos en memoria. Eso es un problema de forma de los tensores: no es una matriz rectangular sino un conjunto de piezas de tamaños diferentes, lo que se llama un tensor irregular o *ragged*. Un núcleo pensado para matrices densas desperdicia ocupación o tiene que rellenar con ceros.

FlashInfer es una biblioteca de núcleos de atención diseñada para esos casos: atención paginada y irregular, con variantes para FP16 y FP8, y con núcleos compilados just in time para cada configuración. El linaje de la idea viene de FlashAttention, descrito por Dao et al. (2022), que reorganiza el cálculo para moverse entre la memoria rápida y la lenta con menos viajes. FlashAttention-2 (Dao, 2023) mejora el reparto del trabajo entre bloques y warps, y FlashAttention-3 (Shah et al., 2024) lo lleva a las arquitecturas Hopper con asincronía y precisión baja. La práctica pide el backend de FlashInfer en ambos motores para que la comparación no dependa de qué núcleo usa cada uno por defecto, aunque la forma exacta de activarlo depende de la versión instalada, y la README lo advierte.

=== Métricas y cómo se calculan

El cliente calcula el TTFT como el tiempo desde el envío de la petición hasta el primer fragmento de salida. El TPOT de una petición es el tiempo total menos el TTFT, dividido entre el número de tokens posteriores al primero. La ITL son los huecos entre fragmentos consecutivos del flujo SSE. Las tres se reportan en percentiles p50, p95 y p99, porque la mediana oculta exactamente lo que más duele en producción. También se reportan los tokens por segundo y el uso de la caché KV y el número de expulsiones, leídos de las métricas Prometheus de cada servidor.

Esos nombres de métricas cambian entre versiones, y la README lo dice sin rodeos: los nombres se probaron, pero no se han podido comprobar sin GPU. En la primera ejecución real hay que consultar el endpoint de métricas del servidor y confirmar qué nombre expone. Un dato sin su definición exacta no es comparable con otro, y eso vale para cualquier artefacto del bloque.

#admonicion("warning", "Lo que todavía no sabemos", [
  La unidad no contiene ninguna tabla de latencias real de vLLM frente a SGLang. Los archivos de dry-run que genera el harness son sintéticos, están marcados así en su contenido y no deben citarse como resultados. La conclusión de cuál motor es más rápido para esta carga queda pendiente de la ejecución en nube, y depende además de la versión de cada motor en la fecha de la prueba.
])

=== Ejercicio B2.2-A: la cadena causal de una saturación

El ejercicio plantea un caso ilustrativo. Al pasar de 32 a 64 peticiones concurrentes, el ITL mediano apenas sube, de unos 14 ms a unos 17 ms, pero el TTFT p99 salta de unos 180 ms a unos 2 400 ms, y el número de expulsiones pasa de cero a diecinueve. ¿Qué ocurre físicamente?

La clave está en separar lo que le pasa a las peticiones que están en marcha de lo que les pasa a las que esperan. Las peticiones que ya están decodificando siguen generando un token por paso, y el coste de ese paso sube poco porque el batch ha crecido sin que el ancho de banda de la memoria cambie de forma radical. Por eso el ITL mediano apenas se mueve. Pero las peticiones nuevas necesitan memoria para su prefill, y al llenarse la caché el planificador tiene que elegir entre admitirlas y expulsar a otras. Cuando expulsa, las peticiones expulsadas pierden su progreso en la caché, vuelven a la cola y repiten su prefill, mientras las recién llegadas también esperan. Ese retraso se concentra en la cola de la distribución, y por eso el p99 del TTFT se dispara mientras la mediana del decode no se entera.

Para corregirlo hay tres palancas razonables, todas ilustrativas y todas con nombres a verificar en la versión instalada. La primera es reducir el tamaño de la caché por token, con el KV en FP8, que la unidad B2.1 ya demostró que duplica la capacidad. La segunda es subir la fracción de memoria que el motor reserva, con cuidado, porque el margen de seguridad existe por una razón. La tercera es limitar el número de secuencias activas, para que el planificador admita menos peticiones a la vez pero no las expulse, o activar el prefill troceado (chunked prefill), que reparte el prefill de un prompt largo en varios pasos y evita que una sola petición bloquee el batch. Ninguna palanca es gratis: limitar la concurrencia baja el throughput máximo, y en ese trade-off se decide el SLO.

#lecturas("paged", "sglang", "flash", "flash2", "flash3", "orca")

== Unidad B2.3 · TensorRT-LLM y Arquitectura NVIDIA Dynamo (Offline + Cloud)

Hasta ahora los motores eran intérpretes flexibles de un grafo de cómputo. Esta unidad presenta el enfoque complementario de NVIDIA: compilar el modelo para una tarjeta concreta, y montar alrededor de ese motor un sistema que separe las fases de la inferencia y reparta las peticiones con cuidado. Su objetivo es que el alumno sepa qué piezas existen y qué problema resuelve cada una, aunque la práctica de esta unidad sea sobre todo de modelado en CPU.

=== Compilar frente a interpretar

TensorRT-LLM es el motor de NVIDIA para LLM. Su idea central es compilar el modelo en un motor optimizado para una GPU y una configuración concretas: se fusionan operaciones para reducir los viajes a memoria, se eligen kernels según la arquitectura, y se aplican precisiones como FP8 o cuantización INT4 cuando el modelo lo permite. Ese paso de compilación es caro en tiempo, pero el resultado es un motor muy eficiente para una combinación fija de modelo, GPU y parámetros.

La contrapartida es la rigidez. Un motor compilado para una H100 con un tamaño de batch máximo no se adapta sin recompilar a otro escenario. Por eso el ecosistema ofrece también un backend en PyTorch, más fácil de iterar, y la decisión práctica se toma según la fase del proyecto: investigar con el camino flexible y servir en producción con el motor compilado cuando el modelo y la carga están estables. Un patrón común es desplegar el motor compilado detrás de Triton Inference Server, que gestiona las peticiones, los modelos y las métricas.

Hay que ser prudente con los nombres de comandos y opciones de TensorRT-LLM, porque la herramienta evoluciona rápido. El curso no los fija aquí. Lo que sí queda claro es el concepto: compilar cambia el coste fijo, en tiempo de preparación, por un coste variable más bajo, en tiempo de servicio.

=== Dynamo: separar prefill y decode

NVIDIA Dynamo es, en la descripción del propio proyecto, una capa de orquestación para servir modelos a gran escala sobre varios motores. Su idea más importante es el *disaggregated serving*: separar en máquinas distintas el pool que hace prefill y el pool que hace decode. La motivación viene de la asimetría que vimos en la unidad B2.1. El prefill es intensivo en cómputo y quiere mucho proceso en un solo paso. El decode es intensivo en memoria y quiere mantener un batch grande y estable. Mezclarlos en las mismas tarjetas obliga a compromisos: un prefill largo bloquea el decode de los demás usuarios, y ese es el problema de *head-of-line blocking* que el summary menciona.

La separación tiene un coste que hay que pagar en cada petición: el KV-cache generado en el prefill debe viajar al pool de decode. Ese es el papel de la librería de transferencia de datos NIXL, que mueve el KV por redes rápidas. La cuenta de servilleta es sencilla y conviene hacerla. Con Llama-3-8B en FP16, un prompt de 16 384 tokens ocupa 16 384 veces 128 KiB, es decir, unos 2 GiB de caché. Si el enlace entre máquinas da unos 25 GB/s, que es un valor ilustrativo, el traslado tarda unos 85 ms. Ese tiempo se suma al TTFT. Merece la pena pagarlo solo si el decode gana más de lo que pierde el TTFT, y para eso sirven los modelos de los que hablan DistServe (Zhong et al., 2024) y Splitwise (Patel et al., 2023): ambos trabajos argumentan que separar las fases puede mejorar el rendimiento bajo SLO, con la condición de que el enlace de transferencia sea lo bastante rápido.

=== El router que conoce la caché

El tercer componente es el router. Un balanceador clásico reparte las peticiones por turnos o al azar, y eso destruye la caché de prefijos, como veremos en la unidad B2.4. Un router con conciencia de KV, en cambio, sabe qué worker ya tiene en memoria los bloques de un prefijo y envía la petición allí. Así la reutilización de la caché sobrevive al reparto entre réplicas. La idea es la misma que el sticky routing de la unidad siguiente, llevada a un sistema con varias GPU y varias máquinas.

=== Modelar antes de alquilar

El último componente de la unidad es una herramienta de modelado. AIConfigurator, en la descripción del curso, permite explorar combinaciones de paralelismo de tensor, paralelismo de datos, tamaño de batch y SLO sin ejecutar nada en GPU, y AIPerf sirve para medir la carga de forma homogénea. La utilidad es clara: en lugar de alquilar varias H100 para probar configuraciones a ciegas, se simulan en la CPU local y solo se alquila la GPU para contrastar el resultado.

Esa es la filosofía de todo el curso, y conviene ponerla en práctica. La práctica de esta unidad pide modelar con SLOs concretos, un TTFT de 350 ms y un TPOT de 25 ms, para `Qwen2.5-7B` y `Llama-3-70B`. El resultado no es una medida. Es una hipótesis de configuración, y la función del ejercicio es que la hipótesis se pueda contrastar después con las mediciones de la unidad B2.2. Si la herramienta predice una configuración que el motor real no puede sostener, el error está en el modelo, y hay que saber cuál es el supuesto que falla.

Un error típico es confiar en la simulación más allá de sus supuestos. Un modelador de rendimiento no sabe nada que no se le haya dicho: el tamaño real de los prompts, la distribución de longitudes de salida, la versión exacta del motor. Cuanto más se parezca la carga simulada a la real, más útil es la simulación. Cuando no se parece, la simulación es una opinión bien formateada.

#lecturas("distserve", "splitwise", "paged", "scalingbook")

== Unidad B2.4 · Optimización de Cargas Agénticas (Hito 1 de Proyecto A)

Las cargas agénticas son el caso en el que el serving de LLM se vuelve más exigente. Un agente no hace una pregunta y espera una respuesta libre. Envía, una y otra vez, el mismo contexto de instrucciones y herramientas, recibe una respuesta corta y estructurada, la ejecuta y vuelve a llamar al modelo. Esa forma de tráfico cambia las prioridades: el prefijo repetido pesa más que la generación, y el formato de salida importa tanto como el contenido.

=== El perfil de tráfico agéntico

Un agente típico tiene un *system prompt* largo, con la descripción de entre diez y treinta herramientas y algunos ejemplos de uso, que en conjunto pueden ocupar de 3 000 a 6 000 tokens. Ese bloque es idéntico en cada llamada del mismo agente, y en un sistema con decenas de agentes que comparten plantilla, es idéntico entre ellos. Sobre él se añade una observación corta, quizá de 256 tokens, y el modelo responde con una salida breve: una llamada a una herramienta en formato JSON, por ejemplo.

Este perfil tiene dos consecuencias. La primera es que el prefill se repite de forma masiva y casi siempre sobre lo mismo, así que la caché de prefijos puede ahorrar la mayor parte del trabajo. La segunda es que la salida es corta y estructurada, así que el decode es breve, pero el formato es estricto: una coma de más invalida la llamada. Cualquier sistema agéntico serio necesita que la salida sea válida al cien por cien, no en el noventa y nueve por ciento de los casos.

=== Prefix caching en la práctica

La caché de prefijos convierte un coste que crecía con el cuadrado de la longitud en una lectura directa de la memoria. Sin caché, cada petición recalcula los 3 072 tokens del prefijo. Con caché, el primer agente los calcula y los siguientes reutilizan esas páginas. En la carga de la práctica, con un prefijo de 3 072 tokens y una observación nueva de 256 tokens por turno, la fracción de tokens de prefill que se ahorra en cada turno posterior al primero es de 3 072 entre 3 328, es decir, el 92,3 %. Ese es el cálculo del ejercicio y es exacto para ese reparto de tokens, aunque el ahorro real en latencia depende de la carga y de cuánto del prefill domine el TTFT.

La memoria también mejora, no solo el cómputo. Con la cifra de Llama-3-8B de la calculadora, 128 KiB por token, un prefijo de 3 072 tokens ocupa 384 MiB. Si cincuenta agentes tuvieran cada uno su copia, serían 18,75 GiB de caché para el mismo texto. Con el prefijo compartido, es un solo bloque de 384 MiB. Esta cuenta es ilustrativa, y muestra por qué compartir prefijos y no duplicarlos es una decisión de capacidad y no solo de latencia.

=== El coste del formato: constrained decoding

La otra mitad del problema es que la salida tiene que ser un JSON válido según un esquema. La técnica habitual es el *constrained decoding*: en cada paso, una máquina de estados finitos, o una gramática libre de contexto, calcula qué tokens del vocabulario son válidos en ese punto y pone a menos infinito los logits de los demás. La salida no puede salirse del esquema porque el muestreo nunca elige un token prohibido. Herramientas como XGrammar o llguidance precompilan esa información para que el cálculo de la máscara sea rápido.

El problema es el coste de calcular esa máscara en cada token. Si la máscara se computa en la CPU de forma ingenua, el decode se detiene mientras la CPU trabaja, y a alta concurrencia esas pausas se acumulan. Si la gramática está precompilada y las máscaras se cachean, el coste se vuelve pequeño y el formato se garantiza sin pausas notables. Por eso la práctica compara explícitamente dos situaciones, JSON libre y JSON con XGrammar, en lugar de asumir que el constrained decoding es gratis. La respuesta depende de la implementación, y la medida es la única manera de saberla.

=== La matriz de la práctica

La práctica de esta unidad propone una matriz de dos por dos. El primer eje es la caché de prefijos, desactivada o activada. El segundo es el formato de salida, JSON libre o JSON con gramática estricta. Se mide en vLLM y en SGLang, con 32 a 64 agentes concurrentes, un prefijo común de 3 000 tokens, diez definiciones de herramientas y respuestas en streaming con esquema estricto.

La lectura de la matriz tiene que hacerse por celdas. La celda de caché activada y JSON libre mide el beneficio del prefijo en aislamiento. La celda de caché desactivada y JSON con gramática mide el coste de la gramática sin ayuda de la caché. La celda donde ambas están activas es la configuración candidata para producción. Conviene exigir también que la validez del JSON se mida, no que se asuma: el porcentaje de respuestas que pasan el esquema es una métrica tan importante como el TTFT. Y como todas las medidas de esta unidad, necesitan la GPU de nube para existir; en local solo se diseña el generador de carga.

Un detalle de diseño: si la caché de prefijos está activa, la afinidad del router se vuelve decisiva, como se vio en B2.3. Medir la caché con un reparto aleatorio entre réplicas mide un escenario que nadie usaría en producción.

=== Ejercicio B2.4-A: el reparto entre réplicas

El ejercicio pide un escenario con 50 agentes que comparten un prefijo de 3 072 tokens, reciben 256 tokens nuevos por turno y producen 128 tokens de salida. Ya vimos el ahorro del prefill tras el primer turno: 92,3 %. La segunda parte es la que de verdad enseña algo, porque el ahorro depende de dónde cae cada petición.

Supongamos un balanceador round-robin ciego, que reparte las peticiones por turnos entre R réplicas sin mirar el contenido. Cada réplica tiene su propia caché. Si la primera petición de un agente cae en la réplica A, esa réplica calcula el prefijo. La siguiente petición del mismo agente cae en la réplica B, que no lo tiene, y lo calcula de nuevo. Con reparto circular, la réplica que ya tiene el prefijo recibe la petición solo una de cada R veces, así que la probabilidad de acierto en la caché es aproximadamente 1 entre R. Con cuatro réplicas, unos 25 %; con ocho, unos 12,5 %. Ese es un cálculo ilustrativo que supone un reparto uniforme. La pérdida de ahorro es grande, y el coste en cómputo vuelve a aparecer en cada réplica.

Con un balanceador que tiene afinidad por prefijo, en cambio, todas las peticiones de un mismo agente o de un mismo prefijo van a la réplica que ya lo tiene. El ahorro de prefill se acerca así al 92 % ideal que vimos antes, con el matiz de que el reparto de la carga entre réplicas puede no ser perfecto. Este es el motivo por el que el sticky routing y el routing con conciencia de caché aparecen en la unidad B2.3 y en el hito del proyecto A. La caché de prefijos y el router son una sola decisión de diseño, y tratarlos por separado produce sistemas que pagan dos veces el mismo prefill.

#lecturas("sglang", "orca", "paged", "distserve", "scalingbook", "udl")
