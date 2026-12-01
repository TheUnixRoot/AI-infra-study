#import "../theme.typ": *

= Curso 2 · De Senior DevOps / SRE a Staff Agentic Platform Engineer

#pill("Curso 2 · Enterprise MLOps & Agentic Platform Engineering")

4 bloques (`CHAT-B1` a `CHAT-B4`) y 12 unidades ejecutadas en micro-sprints de 20 minutos para construir el proyecto integrador `agentic-platform-golden-path`: Databricks Mosaic AI, MLflow 3, Unity Catalog, Evals, RAG, Seldon/Knative/Istio/ArgoCD/Crossplane y SRE.

#admonicion("abstract", [Dentro del Máster: Módulo 3 · Especialidad B])[
  Asignaturas *B1* Databricks/MLflow/gobernanza · *B2* Evaluación agéntica y RAG · *B3* Serving cloud-native y GitOps · *B4* Operación multi-región. B2.3 (OTel/FinOps) y B4.1 (SLOs y capacity) se imparten en el *Tronco Común* (TC4); B4.3 (preparación de entrevista) pasa al *Practicum*.

  Mapa completo, fuente canónica de cada tema y orden de estudio en el #web-link("docs/temario/04-plan-de-estudios-master.md")[Plan de Estudios (Máster)].
]

== Mapa de Dependencias (`agentic-platform-golden-path`)

#infografia(
  "Mapa de dependencias del Curso 2",
  "Los cuatro bloques se encadenan B1 -> B4: gobierno audit-ready, gate de evaluación automático, serving cloud-native con GitOps y resiliencia SRE.",
  height: 70pt,
)[
  #diag-node(4pt, 8pt, 104pt, 54pt, "Bloque 1 · CHAT-B1", sub: "Databricks · MLflow 3\nUnity Catalog\n(Gobierno & Audit-Ready)", fill: bg-navy, col: navy)
  #arrow-r(108pt, 35pt, 122pt)
  #diag-node(122pt, 8pt, 104pt, 54pt, "Bloque 2 · CHAT-B2", sub: "Agentic Evals · RAG\nOTel/FinOps\n(Evaluation Gate)", fill: bg-teal, col: teal)
  #arrow-r(226pt, 35pt, 240pt)
  #diag-node(240pt, 8pt, 110pt, 54pt, "Bloque 3 · CHAT-B3", sub: "Seldon v2 · Knative · Istio\nArgo · Crossplane\n(Serving & GitOps)", fill: bg-amber, col: amber)
  #arrow-r(350pt, 35pt, 364pt)
  #diag-node(364pt, 8pt, 108pt, 54pt, "Bloque 4 · CHAT-B4", sub: "SLOs Agénticos · GameDay\nMulti-Región UE\n(Resiliencia SRE)", fill: bg-purple, col: purple)
]

== Sistema Operativo del Curso (Regla 1-a-1)

- *Baseline asumido:* Ya dominas Kubernetes, CI/CD, IaC AWS/Azure, gestión de secretos/IAM y Prometheus/Grafana. Aquí *no repites fundamentos DevOps*: cierras al 100 % las brechas específicas de plataformas agénticas en entornos regulados.
- *4 Chats Activos máximo:* un chat limpio por bloque (`CHAT-B1`..`CHAT-B4`), cerrando cada micro-sesión de 20 minutos con un bloque `HANDOVER:` YAML (#web-link("docs/campus/progreso.md")[generador interactivo en Mi Progreso]).

== Módulos del Curso 2

#styled-table(
  columns: (0.8fr, 1.6fr, 2.2fr, 1fr),
  headers: ([Chat], [Bloque], [Entregables principales (`verify.sh < 60s`)], [Módulo]),
  rows: (
    ([`CHAT-B1`], [*B1 · Databricks, MLflow 3 y Unity Catalog*], [`docs/adr/001-serving-topology.md`, pipeline `@dev->@champion`, `audit-evidence.json`], [#web-link("docs/campus/curso2/b1-databricks-mlflow-uc.md")[Abrir Bloque 1 →]]),
    ([`CHAT-B2`], [*B2 · Evals Agénticas, RAG y OTel/FinOps*], [Arnés `mlflow.genai.evaluate()` (`15` casos), colector OpenSearch RAG, dashboard OTel/FinOps], [#web-link("docs/campus/curso2/b2-evals-rag-observabilidad.md")[Abrir Bloque 2 →]]),
    ([`CHAT-B3`], [*B3 · Seldon/Knative, Istio, ArgoCD y Crossplane*], [Manifiestos Knative KPA + Istio Canary + `AnalysisTemplate` + XRD `XAgenticEnvironment`], [#web-link("docs/campus/curso2/b3-serving-gitops-crossplane.md")[Abrir Bloque 3 →]]),
    ([`CHAT-B4`], [*B4 · SLOs Agénticos, GameDay y Multi-Región*], [Runbooks + simulacro _blameless_ + ADR enrutamiento soberano UE], [#web-link("docs/campus/curso2/b4-sre-slos-multiregion.md")[Abrir Bloque 4 →]]),
  ),
)

- *Manual PDF del Curso 2:* #web-link("docs/pdf/Curso_2_Agentic_Platform_MLOps.pdf")[Descargar `Curso_2_Agentic_Platform_MLOps.pdf`]
- *Playbook maestro original:* #web-link("docs/temario/01-agentic-mlops-playbook.md")[Leer el Playbook Maestro del Curso 2]
