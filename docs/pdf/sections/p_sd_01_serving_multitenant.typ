#import "../theme.typ": *

= SD-01 · Plataforma de inferencia LLM multi-tenant

*60 min* · asignatura P3 (repasa A2) · método y rúbrica en el #web-link("ai_infra_bootcamp/07_system_design_nebius/README.md")[README] · referencia en
`99_solutions_locked/system_design/sd_01_multitenant_llm_serving.md` (*no la abras antes de intentarlo*).

Repaso previo: #web-link("ai_infra_bootcamp/00_study_guides_mobile/01_llm_serving_internals.md")[guía 01 · LLM serving] (KV-cache, continuous
batching, prefix caching, Little), #web-link("ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers.md")[guía 06 · números] y el
#web-link("b2_2_vllm_vs_sglang/README.md")[kit vLLM]\. Ejercicios del Gym que reaparecen: p26 (rate limiter), p28 (consistent
hashing), p29 (continuous batching), p30 (percentiles), p35 (retry y circuit breaker).

== Enunciado

#quote(block: true)[
  Eres el responsable técnico de la *plataforma de inferencia serverless* de un AI Cloud. Cientos de clientes (startups y
  empresas) consumen modelos abiertos a través de una API compatible con la de OpenAI y pagan por token; algunos clientes
  enterprise compran *capacidad reservada*. Diseña la plataforma de extremo a extremo: cómo se *enruta* cada petición,
  cómo *escala* cada modelo, cómo *aíslas* a unos tenants de otros, cómo aplicas *límites por tokens* y si separarías
  *prefill y decode* en máquinas distintas. Tienes una flota de H100.
]

== Preguntas de aclaración sugeridas

1. ¿Qué modelos y en qué precisión? ¿Cuántos?
2. ¿Tráfico pico y valle? ¿Reparto entre modelos?
3. ¿Longitudes de entrada y salida (media y cola)? ¿Cuánto prefijo compartido hay?
4. ¿Cuántos tenants y qué tiers? ¿Qué se promete a cada uno?
5. ¿SLOs de TTFT, TPOT y disponibilidad? ¿Streaming?
6. ¿Hardware disponible y topología? ¿Una región o varias?
7. ¿Hay benchmarks de capacidad por réplica?
8. ¿Cómo se factura y qué límites existen hoy?
9. ¿Qué queda fuera de alcance?

#plegable("info", [Respuestas del entrevistador (despliega solo después de preguntar; datos _ilustrativos_)])[
  - *Modelos*: para la entrevista, dos: Llama 3.1 8B Instruct y Llama 3.1 70B Instruct, en BF16.
  - *Tráfico*: pico de *1.000 req/s* agregadas, 80 % al 8B y 20 % al 70B; el valle nocturno es un 30 % del pico.
  - *Longitudes*: entrada media *2.000 tokens*, salida media *250*; cola larga hasta 32K de entrada.
  - *Prefijos*: en torno al *60 %* de los tokens de entrada es prefijo repetido (system prompts, agentes, RAG),
    casi siempre dentro del mismo tenant.
  - *Tenants*: \~500 activos; tiers _free_ (best effort), _pay-as-you-go_ y _enterprise_ (capacidad reservada).
  - *SLOs* (tiers de pago, streaming): 8B *TTFT p99 ≤ 1 s* y *TPOT p99 ≤ 50 ms*; 70B *TTFT p99 ≤ 2 s* y
    *TPOT p99 ≤ 80 ms*; disponibilidad del API *99,9 %* mensual.
  - *Hardware*: nodos HGX de 8×H100 SXM con NVLink e InfiniBand NDR entre nodos; una región para empezar.
  - *Benchmarks* (hipotéticos, con esa distribución de longitudes): 1×H100 con el 8B sostiene *64* peticiones
    concurrentes dentro del SLO; una réplica de 4×H100 (TP=4) con el 70B, *96*.
  - *Facturación*: por tokens de entrada y de salida; límites por tenant en tokens por minuto (TPM) y peticiones por
    minuto (RPM).
  - *Fuera de alcance*: fine-tuning, entrenamiento y moderación de contenido.
]
#plegable("warning", [Giros que puede introducir el entrevistador a mitad (para mocks en pareja)])[
  - Un tenant enterprise lanza a las 9:00 un lote de 50.000 peticiones con 30K tokens de contexto.
  - Se cae un nodo de 8 GPUs del pool del 70B en pleno pico.
  - Seguridad pregunta cómo garantizas que la prefix cache no filtra información entre tenants.
  - Producto quiere bajar el precio por token un 50 %: ¿qué palancas tienes?
  - Llegan nodos B200: ¿qué cambia en el diseño?
]

== Plantilla en blanco

=== 1. Requisitos funcionales

- …
- …
- Fuera de alcance: …

=== 2. Requisitos no funcionales y SLOs

#styled-table(
  columns: (0.6fr, 1.3fr, 1.2fr),
  headers: ([SLI], [Objetivo], [Ventana]),
  rows: (
    ([…], […], […]),
    ([…], […], […]),
    ([…], […], […]),
  ),
)

El requisito que domina el diseño es: …

=== 3. Estimaciones (supuestos primero)

```text
 tokens/s totales (in + out)       = …
 concurrencia 8B  (Little L = λW)  = …  ->  réplicas = …
 concurrencia 70B                  = …  ->  réplicas = …
 KV por secuencia 8B / 70B         = … / …
 FLOPs de prefill (2N x tokens)    = …  ->  GPUs = …
 ahorro por prefix cache           = …
 total H100 (con margen y N+1)     = …
 USD/h y USD por 1M tokens         = …
```

=== 4. API

```text
 POST /v1/chat/completions   campos: …
 cabeceras / errores:        …
 API de administración:      …
```

=== 5. Diagrama de alto nivel

```text
 cliente
   |
   v
 [ … ] --> [ … ] --> [ … ]
                        |
                        v
                      [ … ]
```

=== 6. Componentes

#styled-table(
  columns: (0.7fr, 1.0fr, 1.3fr),
  headers: ([Componente], [Responsabilidad], [Tecnología candidata]),
  rows: (
    ([…], […], […]),
    ([…], […], […]),
    ([…], […], […]),
  ),
)

=== 7. Datos y estado

- Estado por petición: …
- Estado por tenant (límites, uso): …
- Estado por réplica (KV, cola): …

=== 8. Deep dive (elige 1–2)

- Enrutado prefix-aware: …
- Autoscaling: …
- Rate limiting por tokens: …
- Disaggregation prefill/decode: …

=== 9. Fallos

#styled-table(
  columns: (0.6fr, 1.1fr, 1.2fr),
  headers: ([Fallo], [Detección], [Mitigación]),
  rows: (
    ([…], […], […]),
    ([…], […], […]),
    ([…], […], […]),
  ),
)

=== 10. Trade-offs

#styled-table(
  columns: (0.6fr, 1.8fr, 0.6fr),
  headers: ([Decisión], [Alternativa descartada], [Por qué]),
  rows: (
    ([…], […], […]),
    ([…], […], […]),
  ),
)

=== 11. Métricas y alertas

- SLIs: …
- Métricas que explican: …
- Alertas: …

=== 12. Coste

- GPU-h y USD/mes: …
- USD por 1M tokens: …
- Palancas: …

=== 13. Evolución (×10, B200, multi-región)

- …

*Autoevaluación:* puntúa con la #web-link("ai_infra_bootcamp/07_system_design_nebius/README.md")[rúbrica] y, solo después, abre la referencia.
