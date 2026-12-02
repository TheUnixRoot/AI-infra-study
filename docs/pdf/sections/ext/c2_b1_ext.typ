#import "../../theme.typ": *
#import "../../biblio.typ": lecturas, ref-item, biblio

= Curso 2 · Bloque 1: Databricks, MLflow y Gobernanza por Diseño (`CHAT-B1`) · Edición extendida

#admonicion("info", "Edición extendida", [
  Versión larga del bloque, escrita para leerla de corrido o escucharla como un audiolibro. La versión corta
  (resumen para micro-sprints de 20 min, ejercicios y prácticas) está en #web-link("docs/campus/curso2/b1-databricks-mlflow-uc.md")[Curso 2 · B1 · Resumen].
])

Imagina un martes por la tarde. Un equipo de datos ha desplegado un agente que responde a clientes de una aseguradora sobre el estado de sus reclamaciones. A las dos horas, un cliente recibe una respuesta incorrecta: le dice que su siniestro está cubierto cuando no lo está. El responsable de cumplimiento llama y hace tres preguntas que parecen sencillas. Primera: qué documentos estaban en el índice de búsqueda del agente en el momento exacto de esa respuesta. Segunda: qué código, qué instrucciones de sistema y qué versión del modelo estaban activos. Tercera: quién autorizó que esa versión llegara a producción, y con qué pruebas.

Si para contestar esas preguntas el equipo tiene que buscar en el historial de la consola de un contenedor que ya se reinició, o en el chat del equipo de Slack donde alguien dijo «ya está aprobado», el problema no es del modelo. Es de gobernanza. Y es un problema caro, porque en sectores regulados (banca, seguros, sanidad, y cada vez más en cualquier sitio donde aplique el reglamento europeo de inteligencia artificial) la respuesta a esas tres preguntas es una obligación, no una cortesía. Este bloque trata de que esas preguntas tengan respuesta por diseño, es decir, que la evidencia sea un subproducto del propio pipeline y no un documento que alguien escribe a toda prisa cuando llega la auditoría.

El bloque se organiza en tres unidades que siguen el orden lógico de cualquier despliegue. La primera, B1.1, decide dónde vive el modelo: en una plataforma gestionada como Databricks Mosaic AI o en un clúster de Kubernetes que operamos nosotros. La segunda, B1.2, define cómo se versiona un agente y cómo se promociona desde desarrollo hasta producción sin que nadie toque una versión ya publicada, usando MLflow 3. La tercera, B1.3, hace que el gobierno de los datos y la auditoría salgan del propio flujo: permisos y linaje en Unity Catalog, tablas del sistema para consultar quién hizo qué, y un paquete de evidencias con huellas criptográficas que acompaña cada despliegue.

Antes de empezar conviene decir qué hay y qué no hay en el repositorio, porque la honestidad sobre las fuentes es la misma disciplina que pedimos en los modelos. El Curso 2 todavía no tiene código ni carpeta de artefactos medidos: las prácticas `[LOC]` y `[LAB]` que aparecen en el resumen describen el trabajo que hay que hacer, no algo que ya esté construido. El fragmento de `promote_gate.py` que verás más abajo es un borrador pensado para una práctica futura, no un programa que haya pasado por un pipeline real. La ruta `docs/adr/` donde debe vivir el ADR de la primera unidad todavía no existe. Y la bibliografía canónica del máster (el fichero `biblio.typ`) no tiene entradas sobre Databricks, MLflow ni gobernanza de datos: para esos temas la fuente primaria son las documentaciones oficiales, que enlazo en el resumen del bloque y cuyas funciones y nombres conviene comprobar en la versión vigente antes de fijarlos en un documento, porque cambian rápido. Las cifras que aparezcan en este texto son ilustrativas, salvo que se diga lo contrario, y están hechas con números redondos para practicar la aritmética, no con precios reales de ningún proveedor.

== Unidad B1.1 · Databricks Mosaic AI y topologías de serving (ADRs)

Cuando alguien dice «vamos a servir el modelo en Databricks» o «lo vamos a servir en Kubernetes», en el fondo está decidiendo quién opera cada capa de la pila. Hay una pregunta previa que casi nunca se formula en voz alta: quién actualiza el sistema operativo de los nodos, quién gestiona los drivers de la GPU, quién mantiene la malla de servicios, quién responde a las 3 de la madrugada cuando un nodo se queda sin memoria. Cada respuesta tiene un coste, y ese coste rara vez aparece en la hoja de cálculo que compara precios de máquinas.

Por eso esta unidad empieza por la arquitectura y no por las herramientas. Entender la arquitectura de la plataforma permite decidir con criterio, y también permite defender la decisión ante alguien que pregunte por qué no se eligió la alternativa obvia.

=== Dos planos: control y cómputo

Databricks separa de manera estricta dos planos. El primero es el *Control Plane*: la interfaz web, la API, el planificador de trabajos y los metadatos viven alojados por Databricks. El segundo es el *Compute Plane*: el lugar donde se ejecuta de verdad el trabajo, es decir, donde corren los clústeres de Spark, los notebooks y los endpoints de servicio.

Hay dos modalidades de cómputo y conviene no confundirlas. En la modalidad *classic*, el cómputo se despliega dentro de la red virtual del propio cliente (una VPC en AWS o una VNet en Azure), y la comunicación con el plano de control se hace a través de un enlace privado. Los datos no salen de la cuenta del cliente. En la modalidad *serverless*, el cómputo lo administra Databricks en cuentas aisladas, también conectadas al cliente mediante un enlace privado. La consecuencia práctica es importante: «serverless» no significa «sin red ni gobierno». Significa que tú no operas los nodos. La red, los permisos y la auditoría siguen existiendo; simplemente el mantenimiento de las máquinas ya no es tu problema.

Contrasta eso con una arquitectura de Kubernetes. Si sirves el modelo en un clúster propio, tú gestionas los nodos con GPU, los drivers, la red de pods, la malla de servicios (por ejemplo Istio), los certificados, el escalado y las actualizaciones de todas esas piezas. A cambio, lo controlas todo: puedes imponer mTLS entre cada par de servicios, restringir el tráfico de salida (*egress*), fijar flags del kernel o usar GPU que la plataforma gestionada no ofrece. Es un intercambio clásico: control a cambio de operación.

El error típico al comparar ambas opciones es medir solo el coste de las máquinas. Imagina un equipo de dos personas (ilustrativo) que dedica, de media, un día a la semana a actualizar Istio, a revisar un nodo con GPU que no arranca tras una actualización del driver y a ajustar el escalado para que los picos de tráfico no tiren el servicio. Ese día tiene un coste real aunque no aparezca en ninguna factura de nube. Si el equipo tiene que atender también producto, datos y evaluaciones, ese día se roba a algo más valioso. Una comparación honesta suma el coste de las máquinas y el de las personas que las mantienen, y lo pone en la misma escala.

=== Tres tipos de endpoint bajo una sola gobernanza

Mosaic AI Model Serving agrupa tres tipos de *endpoint* bajo la misma capa de gobierno, y entender esa agrupación es lo que hace útil la plataforma para un equipo que ya trabaja con datos en el Lakehouse.

El primer tipo son las *Foundation Model APIs*, que dan acceso a modelos fundacionales alojados por la plataforma. Pueden facturarse por token consumido o con *provisioned throughput*, una capacidad reservada con garantías de tokens por minuto. La diferencia es la de cualquier reserva: pagas por la capacidad aunque no la uses, a cambio de un rendimiento predecible. Cuál de las dos opciones compensa depende del patrón de tráfico, y ese cálculo es precisamente el tipo de decisión que el ADR de esta unidad debe recoger.

El segundo tipo son los modelos personalizados (*custom models*), empaquetados como modelos de MLflow. Aquí el equipo aporta su propio modelo, su firma y sus dependencias, y la plataforma se encarga de exponerlo como un servicio HTTP con escalado.

El tercer tipo son los sistemas compuestos o agentes (*compound AI*): una orquestación que combina un modelo, herramientas y un índice de búsqueda vectorial, con trazabilidad mediante MLflow Tracing. Es el tipo que más nos interesa en este curso, porque un agente de reclamaciones no es un modelo: es un grafo de llamadas que incluye un buscador, unas herramientas y unas instrucciones de sistema.

Lo que une a los tres tipos es que el modelo registrado vive en Unity Catalog, el mismo catálogo que gobierna las tablas. Eso significa que los permisos, el linaje y la auditoría del modelo siguen las mismas reglas que los datos de los que depende. Para un auditor, esa unificación vale más que cualquier función concreta.

=== Cuándo migrar a Mosaic AI y cuándo quedarse en Kubernetes

La pregunta de qué plataforma elegir se responde mejor preguntando qué restricción manda. Una restricción es un límite que no se puede negociar en la reunión de arquitectura: una exigencia regulatoria, una latencia comprometida, un proveedor que no puede ser un único punto de dependencia. Cuando hay una restricción dura, ella decide. Cuando no la hay, decide el tiempo de llegada al mercado y el número de personas disponibles para operar.

El resumen del bloque propone una regla práctica que conviene repetir con sus propias palabras. Hacia Mosaic AI se migra cuando el dato maestro y los índices vectoriales ya viven en Unity Catalog, cuando el equipo de plataforma es pequeño y cuando la prioridad es llegar rápido con auditoría y con escalado a cero (*scale-to-zero*), sin operar GPU ni actualizar Kubernetes e Istio. Se mantiene Kubernetes cuando hace falta controlar el planificador de inferencia (vLLM o SGLang), cuando se usan GPU heterogéneas o instancias *spot*, cuando hay pipelines de preprocesado y postprocesado complejos con Kafka o gRPC, cuando se necesita tráfico en sombra (*shadow traffic*) con políticas de Istio, o cuando la portabilidad entre nubes es obligatoria.

Conviene detenerse en el «control del planificador», porque es la frase que más se repite y la que menos se entiende. Un servidor de inferencia no atiende peticiones una a una; agrupa las que llegan en lotes que cambian en cada paso de generación, y gestiona la memoria del caché de claves y valores (el KV-cache) que cada petición necesita mientras genera texto. Dos ideas explican gran parte del rendimiento de los motores modernos. La primera es el *continuous batching*: en vez de esperar a que termine todo un lote, el planificador incorpora peticiones nuevas en cuanto hay hueco. Orca (Yu et al., 2022) es el artículo que formalizó esa planificación por iteración. La segunda es la gestión paginada del KV-cache: en vez de reservar un bloque contiguo de memoria para cada petición con su longitud máxima posible, se reparte la memoria en páginas, como hace la memoria virtual de un sistema operativo. PagedAttention (Kwon et al., 2023), en el que se apoya vLLM, es la referencia. Quien elige Kubernetes para controlar el planificador está diciendo que quiere ajustar exactamente estas decisiones; quien elige la plataforma gestionada acepta las que tome el proveedor a cambio de no tener que tomarlas.

Hay una consecuencia del *scale-to-zero* que suele sorprender. Un endpoint que se apaga cuando no recibe tráfico ahorra dinero en las horas muertas, pero la primera petición tras el silencio tiene que esperar a que el endpoint arranque. Supón (ilustrativo) que el arranque en frío tarda 60 segundos y que el objetivo de latencia es un p99 inferior a 2 segundos. Cualquier petición que llegue a un endpoint apagado viola ese objetivo. Si el tráfico es constante, el problema no aparece; si el tráfico es irregular, cada periodo de silencio produce un fallo de SLO que no tiene nada que ver con la calidad del modelo. El ADR debe decir cuál de los dos males se acepta, y con qué mitigación: un endpoint mínimo siempre encendido, un calentamiento programado o simplemente aceptar la latencia para ciertas rutas.

=== Redactar el ADR: formato Nygard y criterios cuantitativos

Un registro de decisión de arquitectura (ADR, por sus siglas en inglés) es un documento corto que captura una decisión, el contexto que la hizo necesaria y las consecuencias que se acepta. Michael Nygard lo propuso en 2011 en un artículo sobre cómo documentar decisiones de arquitectura, con una plantilla muy simple: título, estado, contexto, decisión y consecuencias. Su intención era que alguien que llegara al proyecto dentro de dos años pudiera entender por qué el sistema es como es, y no solo cómo es.

La plantilla del bloque amplía el original con piezas que la experiencia pide: los *drivers* (las fuerzas que mandan, como el SLO de latencia o el coste por petición), las opciones evaluadas, una matriz ponderada y, sobre todo, los criterios de reversión. Estos últimos son la parte más valiosa del documento y la más olvidada. Una decisión sin criterios de reversión no dice cuándo volver a mirarla, y las decisiones de infraestructura caducan: cambian los precios, cambia el tráfico y aparece un producto nuevo. Un buen criterio de reversión es un umbral medible: «revisar la decisión si el gasto mensual supera X durante tres meses seguidos» o «revisar si el p99 exige tráfico en sombra antes de cada despliegue».

La matriz ponderada merece un ejemplo trabajado, con cifras inventadas para practicar (ilustrativo). Supongamos cuatro criterios con sus pesos: el SLO de latencia pesa un 40 %, el coste un 25 %, la gobernanza un 20 % y la portabilidad un 15 %. Puntuamos cada opción de 1 a 5. Mosaic AI obtiene 3 en SLO, 4 en coste, 5 en gobernanza y 2 en portabilidad. Kubernetes obtiene 5 en SLO, 3 en coste, 3 en gobernanza y 5 en portabilidad. La media ponderada de Mosaic AI es 0,4 por 3 más 0,25 por 4 más 0,2 por 5 más 0,15 por 2, lo que da 3,5. La de Kubernetes es 0,4 por 5 más 0,25 por 3 más 0,2 por 3 más 0,15 por 5, lo que da 4,1. Con estos pesos gana Kubernetes.

Ahora cambia solo los pesos: SLO 10 %, coste 20 %, gobernanza 50 % y portabilidad 20 %. Mosaic AI pasa a 4,0 y Kubernetes a 3,6. Gana la otra opción sin que hayamos tocado ni una puntuación. La lección es que la matriz no decide por nosotros: esconde la decisión dentro de los pesos. Por eso el ADR debe justificar los pesos con el mismo rigor que las cifras, y debe mostrar la sensibilidad: qué tendría que cambiar para que la decisión se invirtiera. Si un pequeño cambio en los pesos invierte el resultado, la decisión es frágil y conviene decirlo en el documento.

El criterio del punto de equilibrio (*break-even*) es el otro gran instrumento cuantitativo. Supón (ilustrativo) una réplica dedicada que cuesta 5 euros por hora y que, encendida todo el mes, sale a 3.600 euros mensuales, porque un mes tiene unas 720 horas. Supón también que un servicio por uso equivalente cobra 10 euros por hora efectiva de cómputo. El punto de equilibrio es la fracción de horas en que el servicio por uso iguala el coste de la réplica dedicada: 3.600 dividido entre 10 por 720, es decir, la mitad de las horas, un 50 %. Por debajo de ese uso, compensa pagar por uso; por encima, compensa la réplica dedicada. El ADR debe escribir esa fórmula con las cifras reales de su contrato, no con las de este ejemplo, y debe fijar qué uso medio se espera y cuánto puede desviarse.

El tráfico en sombra merece también una explicación, porque aparece en las condiciones de Kubernetes. Consiste en copiar cada petición real a una versión candidata del modelo y registrar su respuesta, sin devolvérsela nunca al usuario. Así se compara el comportamiento de la versión nueva con el tráfico de verdad antes de exponerla. Si el p99 de un sistema exige que cualquier cambio pase por ese filtro, la decisión de quedarse en Kubernetes está justificada por un requisito concreto, y el ADR debe citarlo.

=== Errores típicos al decidir

El primer error es el ADR sin fecha de revisión ni umbral, que ya hemos comentado. Es un documento que nadie vuelve a leer.

El segundo error es comparar solo el coste de las máquinas, olvidando el coste de las personas y el tiempo hasta llegar al mercado. Un equipo que tarda seis meses en tener Kubernetes listo ha pagado esos meses aunque su factura de nube sea baja.

El tercero es elegir la matriz sin mirar los pesos, como acabamos de ver. El cuarto es olvidar la licencia. El resumen del bloque y las pautas del repositorio advierten de que Seldon Core, en sus versiones 1 y 2, se publica bajo la licencia BSL 1.1 desde enero de 2024 y que no debe usarse en producción sin una licencia comercial. Eso no descarta la opción de Kubernetes, pero obliga a incluir la licencia en la matriz como un criterio, y a comprobar si existen alternativas con licencias distintas. Las condiciones de licencia cambian, así que la comprobación debe hacerse en el momento de tomar la decisión, no con lo que dice esta página.

El quinto error es confundir la decisión con la implementación. El ADR decide que se usará Mosaic AI para el agente de reclamaciones; no decide la estructura de carpetas del repositorio ni la configuración de la red. Un documento que mezcla ambos niveles envejece en semanas.

=== Práctica y defensa en tres minutos

La práctica de la unidad consiste en escribir el ADR `docs/adr/001-serving-topology-databricks-vs-seldon.md`, que aún no existe en el repositorio, y en poder defenderlo en tres minutos en una entrevista técnica. La defensa tiene una forma reconocible: empezar por la restricción que manda, mencionar la alternativa descartada y su razón, dar un número (el punto de equilibrio o el umbral de reversión) y cerrar con lo que haría que la decisión cambiara. Quien consigue esas cuatro cosas en tres minutos ha entendido la decisión, no solo la ha memorizado.

== Unidad B1.2 · Ciclo de vida de modelos y agentes con MLflow (promoción `dev -> test -> prod`)

Si la primera unidad decide dónde vive el modelo, la segunda decide qué es exactamente lo que vive allí y cómo llega de un entorno a otro sin perder la identidad. Esa identidad es el punto débil de la mayoría de los despliegues de IA generativa: se promociona «el agente», pero el agente no es una cosa bien definida.

=== Un agente no es un fichero

En un modelo clásico de clasificación, lo que se despliega es un fichero de pesos y, con suerte, el código que lo carga. En un agente generativo, lo que cambia el comportamiento está repartido en varios sitios: el código del grafo de llamadas (por ejemplo, con LangGraph o con Python plano), las instrucciones de sistema (el *system prompt*), los esquemas de las herramientas que el agente puede invocar, la versión exacta del modelo de lenguaje y la configuración del recuperador de documentos (cuántos fragmentos devuelve, con qué umbral de similitud, qué índice usa).

Si cambias cualquiera de esas piezas, cambias el comportamiento. Por eso no basta con guardar el fichero de pesos, y por eso MLflow 3 modela el agente como un `LoggedModel`: una entidad versionada que agrupa todos los artefactos y metadatos necesarios para reproducir el comportamiento. La idea de fondo es que la unidad de promoción es el conjunto completo, no el fichero principal. Un equipo que promociona solo el código, sin la versión de las instrucciones, ha promocionado algo que no sabe qué es.

=== Firma, dependencias fijadas y procedencia

El `LoggedModel` lleva tres grupos de información que conviene entender por separado.

El primero es la *firma* del modelo (*model signature*): el contrato estricto de entrada y salida. Piensa en ella como en la firma de una función en un lenguaje tipado. Si un consumidor envía un campo renombrado o un tipo distinto, la firma permite detectarlo antes de que el error llegue al usuario, en vez de producir una respuesta incoherente que nadie sabe de dónde viene. En un agente conversacional, la firma suele describir una petición de tipo chat, con mensajes y roles, y su correspondiente respuesta; un esquema JSON puede describir la salida estructurada si el agente devuelve datos.

El segundo son las *dependencias fijadas*: un fichero de requisitos congelado, como `requirements.txt` con versiones exactas o un `uv.lock`, que describe exactamente qué bibliotecas se usaron. La razón es sencilla y se olvida a menudo. Dos versiones distintas de una biblioteca de parseo o de serialización pueden producir resultados ligeramente diferentes, y en un agente un pequeño cambio en el formato de una herramienta puede hacer que el modelo deje de invocarla. Sin dependencias fijadas, el mismo código puede comportarse de forma distinta según el día en que se instale.

El tercero es la *procedencia* (*provenance*): metadatos obligatorios que dicen de dónde viene cada versión. En el diseño del bloque son cuatro: `git_commit_sha`, que identifica el código exacto; `dataset_uc_version`, que identifica la versión de los datos en Unity Catalog; `run_id`, que identifica la ejecución de MLflow que produjo el artefacto, y `artifact_sha256`, que es la huella criptográfica de los bytes del artefacto. Cada uno responde a una pregunta distinta: qué código, con qué datos, en qué ejecución y qué bytes exactos. Juntos permiten reconstruir la versión sin depender de la memoria de nadie.

=== Aliases frente a los antiguos stages

Durante años, MLflow organizó las versiones de un modelo con *stages* rígidos: `None`, `Staging`, `Production` y pocos más. Cada versión ocupaba una de esas casillas, y promocionar significaba mover la versión de una casilla a otra. El problema es que las casillas eran fijas y limitadas, y que la noción de «producción» quedaba ligada al nombre del stage, no a un objeto con identidad.

MLflow reemplaza ese modelo por *aliases*: etiquetas con nombre libre que apuntan a una versión concreta. Un alias es un puntero mutable sobre una versión inmutable. Esa frase concentra toda la unidad. Puedes mover el puntero `@champion` de la versión 4 a la versión 5 en un segundo, pero nunca cambias el contenido de la versión 4. Si hay que corregir algo, la corrección genera una versión nueva, la 6, con su propia procedencia, sus propias pruebas y su propia huella.

El recorrido típico se lee como una escalera. Una versión nace con el alias `@dev` cuando el desarrollador la registra. Pasa a `@staging` cuando supera las pruebas automáticas. Pasa a `@challenger` cuando se le asigna una fracción pequeña del tráfico real, por ejemplo un 5 % (un despliegue de canario, que expone a una parte mínima de usuarios una versión nueva para observar su comportamiento). Y solo cuando el canario demuestra que se comporta bien, pasa a `@champion`, que es el alias que sirve al tráfico de producción. Cada paso es un movimiento de puntero, no una copia, y cada movimiento deja un rastro.

La ventaja de esta disciplina es que hace reversible cualquier promoción. Si `@champion` apunta a la versión 5 y se detecta un problema, volver a la versión 4 es mover un puntero, sin reentrenar, sin reconstruir la imagen y sin pedir a nadie que recuerde qué hizo. La reversión es una operación de segundos, siempre que la versión 4 siga registrada y su procedencia sea completa. Por eso el principio de no reescribir versiones no es un capricho estético: es lo que hace posible el *rollback* determinista.

=== El golden path y los gates de promoción

El flujo que el bloque propone para llegar a `@champion` es un camino dorado (*golden path*) con tres comprobaciones en serie. Primero, CI valida la firma del modelo y las dependencias fijadas. Segundo, se ejecuta un *evaluation gate*: un conjunto de evaluaciones automáticas, por ejemplo con `mlflow.genai.evaluate()`, cuyos resultados deben cumplir un umbral (un SLO de calidad). Tercero, se exige una aprobación humana, que en el bloque se implementa con una *environment protection rule*, la protección de entorno que obliga a una persona a aprobar antes de que un trabajo llegue a producción. Solo después se mueve el alias `@champion`.

La expresión clave es «ninguna promoción a producción ocurre por clic manual sin trazabilidad». El clic no está prohibido; lo que se prohíbe es el clic sin rastro. Una persona puede aprobar, pero la aprobación queda registrada y asociada a una versión concreta.

El resumen del bloque incluye un borrador de gate que conviene leer despacio, porque concentra las ideas de la unidad:

```python
# promote_gate.py - Validación obligatoria antes de mover alias @champion
from mlflow.tracking import MlflowClient
client = MlflowClient()
mv = client.get_model_version(name=model_name, version=version)
required = {"git_commit_sha", "artifact_sha256", "eval_passed", "approved_by"}
missing = required - set(mv.tags.keys())
assert not missing and mv.tags["eval_passed"] == "true", f"Gate bloqueado: {missing}"
client.set_registered_model_alias(name=model_name, alias="champion", version=version)
```

La primera línea lee la versión concreta que se quiere promocionar; no se trabaja con «la última», sino con un número de versión. La segunda calcula qué campos obligatorios faltan en las etiquetas de esa versión, restando del conjunto de requeridos el conjunto de etiquetas presentes. La tercera comprueba que faltan cero campos y que la evaluación fue aprobada. Y la cuarta mueve el alias.

Hay dos problemas en este borrador que vale la pena señalar, porque son errores típicos en cualquier gate de este tipo. El primero es el uso de `assert`. En Python, las aserciones se eliminan si el intérprete se ejecuta con la opción `-O`, de modo que un gate escrito con `assert` puede desaparecer silenciosamente en un entorno mal configurado. Un gate de promoción debe comprobar sus condiciones con una excepción explícita, por ejemplo `if missing or mv.tags.get("eval_passed") != "true": raise RuntimeError(f"Gate bloqueado: {missing}")`. El segundo problema es más profundo: el gate confía en etiquetas. Las etiquetas son metadatos, y cualquiera con el privilegio adecuado puede escribirlas. Un gate que solo lee un `eval_passed=true` que alguien pegó a mano no verifica nada. La versión robusta recalcula la huella del artefacto y la compara con `artifact_sha256`, y verifica que la evaluación referenciada existe y pertenece a esa misma versión. Este segundo punto conecta directamente con la unidad B1.3, porque la fuerza del gate depende de quién puede escribir las etiquetas.

=== Laboratorio local de MLflow

La práctica `[LOC]` levanta un servidor local de MLflow con un backend de metadatos en SQLite, según el arranque rápido del resumen:

```bash
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

Cada parte del comando tiene una función. `--backend-store-uri` indica dónde se guardan los metadatos de experimentos, ejecuciones, versiones y alias, y en este caso es un fichero SQLite, que basta para un laboratorio de una sola persona. Los artefactos, es decir, los ficheros pesados como los pesos o las dependencias, van a otro sitio, que se configura con una raíz de artefactos. Si no la indicas, quedan en un directorio local de la máquina. Eso sirve para aprender, pero en un equipo real esa raíz debe ser almacenamiento compartido y versionado, porque un artefacto que solo existe en el portátil de alguien no es evidencia de nada.

Recuerda que SQLite no está pensado para varios escritores concurrentes: basta para un laboratorio de una persona, no es la arquitectura de un servicio compartido.

=== Errores típicos de promoción

El error más frecuente es editar una versión que ya es `@champion`. Alguien corrige un detalle del prompt, cambia una etiqueta o sustituye un fichero, y la versión que estaba en producción deja de corresponderse con su huella. A partir de ese momento, el registro miente. La cura es estructural: la versión no se modifica nunca, y cualquier cambio genera una versión nueva que pasa por el mismo camino.

El segundo error es un gate que solo comprueba que existe una etiqueta. Ya hemos visto por qué no basta.

El tercero es seguir usando nombres antiguos. Si el código de un consumidor pide el modelo por `Production`, el stage ya no apunta a nada útil, mientras el alias `@champion` sí. Un consumidor que carga la versión por el nombre de un stage obsoleto puede servir una versión que nadie aprobó, o fallar sin explicación. La migración de stages a aliases debe ser completa y deben revisarse los consumidores, no solo los registros.

== Unidad B1.3 · Governance-by-Design: Unity Catalog, linaje, políticas y evidencias de auditoría

La tercera unidad es la que responde a las tres preguntas del auditor del principio. Su tesis es que el cumplimiento normativo no debe ser un formulario que se rellena al final, sino un subproducto automático del pipeline. Para que eso sea posible, el gobierno tiene que estar integrado en los datos, en los permisos y en el registro de cambios, y tiene que dejar rastros que se puedan consultar.

=== Un espacio de nombres de tres niveles

Todo activo de Unity Catalog sigue la jerarquía `catalog.schema.object`: un catálogo contiene esquemas y cada esquema contiene objetos. Los objetos pueden ser tablas Delta, volúmenes (almacenamiento de ficheros no estructurados, como PDF o documentos de texto), funciones, modelos registrados e índices vectoriales.

Esa jerarquía no es solo una convención de nombres. Permite conceder permisos a nivel de catálogo o de esquema y que se hereden hacia abajo, lo que simplifica la administración cuando hay cientos de objetos. Y da nombres estables: `catalog.schema.docs` identifica la misma tabla aunque cambie su contenido.

=== RBAC, ABAC y datos sensibles en el RAG

El control de acceso en Unity Catalog combina dos ideas. La primera es RBAC (*role-based access control*): los privilegios se conceden a grupos o roles, y cada persona hereda los de sus grupos. Es el modelo que cualquiera reconoce. La segunda es ABAC (*attribute-based access control*): las políticas se aplican según atributos de los datos, normalmente etiquetas, en lugar de enumerar cada columna a mano. Su ventaja es que, cuando se etiqueta una columna como PII, la política la protege automáticamente sin que alguien tenga que recordar actualizar veinte permisos. La disponibilidad concreta de ABAC depende de la versión de la plataforma, así que hay que comprobarla en el workspace antes de diseñar sobre ella.

Dentro de ese marco, el resumen menciona dos mecanismos. Los filtros de fila (*row-level security*) limitan qué filas puede ver cada grupo: un agente de reclamaciones de una oficina solo debería ver los expedientes de esa oficina. Las máscaras de columna (*column masking*) devuelven un valor oculto o transformado a quien no tiene permiso para ver el original: el número de póliza puede verse, pero el documento de identidad aparece enmascarado para un agente que no lo necesita.

En un sistema RAG aparece un matiz que se pasa por alto con facilidad. Las máscaras protegen la tabla, pero el agente no lee la tabla original cuando responde: lee fragmentos (*chunks*) que alguien generó a partir de documentos, y esos fragmentos viven en otra tabla y en un índice vectorial. Si el documento original del volumen contiene un número de identidad, y el fragmento lo copia tal cual, la máscara de la tabla de fragmentos debe existir también, o el dato sensible se filtra por la puerta de atrás. La protección tiene que seguir el dato a lo largo de toda la cadena, no solo en el último eslabón. Y conviene recordar que el enmascaramiento protege la lectura, no la existencia: el dato sigue estando en el documento de origen, así que la política de retención y de acceso al volumen también forma parte del diseño.

=== Linaje de extremo a extremo

El linaje (*lineage*) es el registro de qué objetos produjeron qué otros objetos. La promesa de Unity Catalog es que ese registro se construye solo, a partir de las operaciones que ejecuta la plataforma, sin que el equipo tenga que documentarlo a mano.

En el flujo del agente de reclamaciones, la cadena se lee así. Un documento fuente entra en un volumen. Un proceso de ingesta lo trocea y guarda los fragmentos en una tabla Delta. Un índice de Vector Search se construye sobre esa tabla. El agente, cuando se despliega, consulta ese índice. Y la versión del agente que está en producción es un `LoggedModel` con el alias `@champion`. El linaje automático conecta el documento con la tabla, la tabla con el índice y el índice con el consumo; la versión del agente se conecta a través de MLflow, con su procedencia.

Conviene separar lo que captura el linaje de lo que no captura. El linaje registra relaciones entre objetos de datos. No registra el contenido de un prompt ni el hash del código, porque no son objetos de datos gestionados por el catálogo. Esa información debe estar en la procedencia de MLflow: el `git_commit_sha`, el `run_id` y la huella del artefacto. Dos mecanismos complementarios cubren el mapa completo, y pedirle a uno lo que solo da el otro es un error de diseño frecuente.

=== Tablas del sistema: auditoría y costes consultables

Unity Catalog expone tablas del sistema, tablas de solo lectura en el esquema `system` que registran la actividad de la plataforma. Las dos que menciona el bloque son `system.access.audit`, que registra accesos y acciones sobre los objetos, y `system.billing.usage`, que atribuye el consumo y el coste a los recursos. Hay otras, como `system.access.table_lineage`, que conviene comprobar en el workspace antes de citarla en un documento de cumplimiento, porque el catálogo de tablas del sistema evoluciona con la plataforma.

El valor de estas tablas es que convierten la auditoría en una consulta. En lugar de capturas de pantalla y de confiar en la memoria de alguien, el auditor puede preguntar, con SQL, quién consultó el volumen el día 12 entre las 13:00 y las 15:00 UTC, o qué identidad concedió un permiso sobre el modelo. Esa diferencia, entre una pregunta que se responde en minutos y una reconstrucción que dura semanas, es la razón de ser de la unidad.

=== El paquete de evidencias

La práctica de la unidad es un generador de paquetes de evidencia, `audit-evidence.json`, que se emite tras cada despliegue. El contenido previsto incluye la URI del modelo, la huella SHA-256 del artefacto, la tabla de origen de los datos con su versión Delta o su hash, los resultados del gate de evaluación, la comprobación de las políticas de enmascaramiento, la identidad del aprobador y una huella SHA-256 del propio resumen en Markdown que acompaña al paquete.

Esa última idea merece explicarse con calma. Una huella criptográfica, como SHA-256, es un resumen de longitud fija que se calcula sobre cualquier cantidad de bytes. Dos propiedades importan aquí. La primera es que cualquier cambio en la entrada, por pequeño que sea, produce una huella completamente distinta. La segunda es que es prácticamente imposible fabricar otra entrada con la misma huella. Por eso, si guardas la huella de un paquete en un almacenamiento donde nadie puede sobrescribir lo ya escrito (lo que se llama WORM, de *write once, read many*, o un almacenamiento con versionado activado), cualquiera puede comprobar más tarde que el paquete no fue alterado. Ojo con lo que demuestra: la huella prueba integridad, es decir, que los bytes son los mismos que cuando se calcularon. No prueba veracidad: un paquete falso con una huella correcta sigue siendo falso. Por eso la huella debe calcularse en el pipeline, con una identidad de servicio, y no a mano.

Hay una regla de higiene que conecta con el resto del repositorio. Los artefactos que se publican no deben contener rutas absolutas de la máquina de quien los produjo, ni secretos. Un paquete de evidencias con `C:\Users\...` dentro es un paquete que revela detalles innecesarios del entorno y que no se puede reproducir en otra parte.

=== Resolver el ejercicio A: el auditor y el día 12

El primer ejercicio del bloque plantea la pregunta más difícil: qué documentos alimentaban el índice del agente de reclamaciones el día 12 a las 14:00 UTC, qué versión de prompt y código respondió y quién autorizó su paso a producción. La respuesta tiene tres partes, una por pregunta.

Para los documentos, la vía natural es la versión de la tabla fuente en Delta. Delta permite consultar una tabla tal como estaba en un instante, con las cláusulas de *time travel* (`VERSION AS OF` o `TIMESTAMP AS OF`). Si la tabla de fragmentos se consulta en ese instante, se obtiene exactamente el conjunto de fragmentos que existía. Hay dos matices. El primero es que esa capacidad depende de la retención configurada: Delta conserva el historial durante un plazo, y ese plazo se decide en la configuración de la tabla, así que hay que comprobar que cubre el día 12 antes de prometer la respuesta. El segundo es que el índice vectorial es un objeto derivado. Para reconstruir el estado exacto del índice hay que conocer la versión de la tabla de la que se sincronizó y el momento de esa sincronización, no solo el contenido de la tabla de hoy. Sin ese dato, la respuesta honesta es «documentos de la tabla en esa versión», no «exactamente el índice que servía».

Para la versión de prompt y código, la respuesta está en MLflow. Hay que encontrar qué `LoggedModel` tenía el alias `@champion` en ese instante, lo que se deduce del historial de movimientos de alias y de los registros de auditoría, y luego leer su `git_commit_sha` y su `artifact_sha256`. El código exacto se recupera del commit, y el artefacto se verifica recalculando su huella. Esa cadena responde qué prompt y qué código estaban activos sin depender de logs de consola.

Para la autorización, el primer impulso es mirar la etiqueta `approved_by` de la versión. Es útil como índice de consulta, pero no es una prueba, porque las etiquetas son mutables. La prueba fuerte es el *merge SHA* del pull request que introdujo ese código: Git registra ese identificador de forma inmutable, y el paquete de evidencias con su huella, archivado en almacenamiento WORM, demuestra que la aprobación se registró en su momento. Así, `approved_by` dice quién, y la combinación de commit y huella demuestra que ocurrió.

=== Resolver el ejercicio B: editar el champion

El segundo ejercicio plantea un caso de manual. Un desarrollador ajusta el *system prompt* editando directamente las etiquetas de la versión 4, que ya es `@champion`. ¿Por qué rompe esto la auditoría?

Porque la versión 4 en producción ya no corresponde a lo que se aprobó. Su `artifact_sha256` registrado describe los bytes originales; si el prompt cambió sin cambiar la huella, o si la huella se recalcula para ocultarlo, el registro dice una cosa y el sistema hace otra. Además, cualquier incidente anterior a la edición se vuelve imposible de reproducir, porque la versión que lo produjo ya no existe tal como era. Y el rollback deja de ser determinista: volver a «la versión 4» ya no devuelve el comportamiento que tenía.

La solución tiene dos partes que se refuerzan. La primera es que cualquier cambio genere una versión nueva, la 5, que pase por el pipeline completo: su propia procedencia, su gate de evaluación y su aprobación. La segunda es de permisos. Los privilegios de Unity Catalog que permiten crear versiones de un modelo (`CREATE MODEL VERSION`), aplicar etiquetas (`APPLY TAG`) y gestionar el objeto (`MANAGE`) deben quedar solo en la identidad de servicio del CI, que registra la versión 5, pasa los gates y reasigna `@champion`. Las personas conservan el privilegio de ejecutar el modelo (`EXECUTE`), pero no el de modificarlo. El resumen del bloque advierte, con razón, que esos nombres de privilegio deben verificarse en el workspace, porque la forma exacta de concederlos depende de la versión de la plataforma. Esa comprobación es parte del ejercicio, no un trámite.

Con esa configuración, el desarrollador que quiere ajustar el prompt abre un pull request, el CI genera la versión 5, el gate la evalúa, una persona la aprueba y el alias se mueve. Si algo sale mal, el rollback vuelve a la 4, que sigue intacta. Lo que antes era una edición silenciosa se convierte en un cambio con rastro.

=== Límites de la edición gratuita para practicar

La práctica `[LAB]` puede hacerse en Databricks Free Edition o en una prueba (*Trial*), y conviene conocer sus límites antes de planificar. Según las pautas del repositorio, la edición gratuita no ofrece endpoints con GPU ni *provisioned throughput*, tiene pocos endpoints de servicio y un único endpoint de Vector Search. Eso no impide practicar los patrones de este bloque (el registro, los aliases, la procedencia, el linaje y las tablas del sistema), pero sí impide probar el escalado, el rendimiento sostenido o el comportamiento con varios índices a la vez. Lo que se aprende en la edición gratuita es la forma de la solución, no su tamaño. Esa distinción es importante en una entrevista: decir «lo he practicado en la edición gratuita, y estas son las partes que no he podido validar a escala» es una respuesta más sólida que fingir una experiencia que no existe.

== Cierre del bloque: cómo encajan las tres piezas

Vale la pena volver al hilo que une las tres unidades. La primera decide la topología, es decir, quién opera la capa de servicio y qué control se conserva. La segunda decide la identidad de lo que se despliega: un agente con firma, dependencias fijadas y procedencia, promocionado mediante aliases sobre versiones inmutables. La tercera decide cómo se demuestra todo lo anterior: permisos y linaje en Unity Catalog, tablas del sistema consultables, y un paquete de evidencias con huellas criptográficas que se archiva donde nadie puede reescribirlo.

Las tres comparten una idea que ya apareció en el Curso 1, donde medir bien exigía fijar semillas, registrar versiones de drivers y descartar el calentamiento de la GPU. En el Curso 2 el objeto medido ya no es un kernel sino un artefacto de gobierno, pero la disciplina es la misma: un número o una decisión sin entorno registrado es una anécdota. El bloque B5 del Curso 1 propone puertas estadísticas que deciden si un nodo se acepta; aquí, el gate de promoción decide si una versión se acepta. Y la evaluación automática que el bloque B2 desarrolla será la que alimente ese gate, con sus propios riesgos de sesgo y de falsa confianza, que tendremos que tratar con el mismo rigor.

En una frase, el objetivo del bloque es que cualquier respuesta del agente pueda rastrearse hasta sus datos, su código, su versión y la persona que la aprobó, sin depender de nadie que se acuerde. Si lo consigues, la llamada del responsable de cumplimiento deja de ser una crisis y se convierte en una consulta.

#lecturas("distserve", "orca", "paged")
