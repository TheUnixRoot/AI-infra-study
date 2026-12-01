#import "theme.typ": *

#show: master-setup.with(
  title: "Practicum · Bootcamp de Entrevistas AI Infrastructure",
  subtitle: "Guías de estudio, system design para AI Cloud y packaging de carrera",
  edition: "Practicum Profesional",
)

#cover-page(
  "Módulo 5 del Máster · Practicum Profesional",
  "Practicum: Bootcamp AI Infrastructure",
  "Preparación intensiva de entrevistas Senior de AI Infrastructure, ML Platform y GPU SRE",
  [
    Reúne todo el Practicum en un único volumen: el mapa y el plan intensivo de 14 días del Bootcamp, las *8 guías de estudio* en micro-lecturas de 15–20 min con autoevaluación tipo entrevista, el *método de system design* con sus *5 cuadernos* (enunciado, respuestas del entrevistador y plantilla en blanco) y el material de *packaging de carrera*. Los ejercicios del Coding Gym, los _fire drills_ y los labs viven en el repositorio; las soluciones de referencia siguen bloqueadas en `99_solutions_locked/` y no se incluyen aquí.
  ],
  (
    (
      title: "Mapa y plan de 14 días",
      bg: bg-navy,
      col: navy,
      body: [Reglas del juego, carpetas del Bootcamp, calendario hasta el 1 de marzo y plan diario de Navidades.],
    ),
    (
      title: "Guías 01–08",
      bg: bg-teal,
      col: teal,
      body: [LLM serving, NCCL y paralelismo, fiabilidad GPU (XID/DCGM), Kubernetes y Slurm, chuleta Linux/SRE, cifras de entrevista, Ray/Flyte y multi-tenancy y coste.],
    ),
    (
      title: "System design (SD-01–SD-05)",
      bg: bg-amber,
      col: amber,
      body: [Reloj de 60 minutos, rúbrica de mock y cinco cuadernos de AI Cloud con giros del entrevistador y plantilla en blanco.],
    ),
    (
      title: "Packaging de carrera",
      bg: bg-purple,
      col: purple,
      body: [Preparación de un puesto de _AI Platform Engineer_, bullets de CV en inglés y borrador del README de `Logfit`.],
    ),
  ),
)

#outline(title: "Índice del Practicum", depth: 2, indent: 1.4em)

#pagebreak(weak: true)
#include "sections/p_bootcamp.typ"

#pagebreak(weak: true)
#include "sections/p_guia_01_llm_serving.typ"

#pagebreak(weak: true)
#include "sections/p_guia_02_distribuido_nccl.typ"

#pagebreak(weak: true)
#include "sections/p_guia_03_fiabilidad_gpu.typ"

#pagebreak(weak: true)
#include "sections/p_guia_04_k8s_slurm.typ"

#pagebreak(weak: true)
#include "sections/p_guia_05_linux_redes_sre.typ"

#pagebreak(weak: true)
#include "sections/p_guia_06_cifras_entrevista.typ"

#pagebreak(weak: true)
#include "sections/p_guia_07_ray_flyte_plataforma.typ"

#pagebreak(weak: true)
#include "sections/p_guia_08_multitenancy_coste.typ"

#pagebreak(weak: true)
#include "sections/p_sd_00_metodo.typ"

#pagebreak(weak: true)
#include "sections/p_sd_01_serving_multitenant.typ"

#pagebreak(weak: true)
#include "sections/p_sd_02_scheduler_gpu.typ"

#pagebreak(weak: true)
#include "sections/p_sd_03_salud_gpu.typ"

#pagebreak(weak: true)
#include "sections/p_sd_04_checkpoints.typ"

#pagebreak(weak: true)
#include "sections/p_sd_05_plataforma_self_service.typ"

#pagebreak(weak: true)
#include "sections/p_carrera_00_indice.typ"

#pagebreak(weak: true)
#include "sections/p_carrera_platform_role.typ"

#pagebreak(weak: true)
#include "sections/p_carrera_cv_bullets.typ"

#pagebreak(weak: true)
#include "sections/p_carrera_logfit_readme.typ"
