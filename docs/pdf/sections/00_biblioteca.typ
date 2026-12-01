#import "../theme.typ": *

= Biblioteca de Manuales PDF y Fuentes Typst

Todo el temario de los *tres cursos*, el Tronco Común, el Plan de Estudios y el mapa del Practicum, junto con *infografías vectoriales*, *ejercicios cuantitativos y de arquitectura con solucionario* y *bibliografía primaria*, está escrito en *Typst `0.15.0`*. Es la *fuente única*: de los mismos `.typ` salen los manuales PDF y las páginas de este sitio.

#admonicion("info", [Cómo se publica (fuente única)])[
  - Las fuentes viven en #repo-link("docs/pdf/")[`docs/pdf/`]: un documento por manual y una sección por página en `docs/pdf/sections/`. El manifiesto #repo-link("docs/pdf/web.toml")[`web.toml`] dice qué sección genera cada página y cada PDF.
  - En cada despliegue (workflow de GitHub Pages), #repo-link("tools/typst_web.py")[`tools/typst_web.py`] compila los *5 PDF* y exporta cada sección a HTML (exportación nativa de Typst) para MkDocs.
  - Ni los PDF ni las páginas generadas se versionan: un control anti-divergencia hace fallar el build si alguien edita una copia en lugar de la fuente.
]

== Descarga de los PDF

#styled-table(
  columns: (1.3fr, 2.4fr, 1fr, 1.3fr),
  headers: ([Edición], [Contenido incluido], [PDF], [Fuente (`.typ`)]),
  rows: (
    ([*Volumen Máster Unificado*], [Plan de Estudios + Campus + Tronco Común + Curso 1 (`B1`–`B5`) + Curso 2 (`B1`–`B4`) + Curso 3 (`E0`–`E6`) + Practicum + playbooks + Anexo], [#web-link("docs/pdf/Master_AI_Infra_y_Agentic_MLOps.pdf")[Descargar PDF Unificado]], [#repo-link("docs/pdf/master_ai_infra_y_mlops.typ")[`master_ai_infra_y_mlops.typ`]]),
    ([*Curso 1 · AI Infrastructure & GPU Systems*], [Tronco Común + Hardware CUDA, `nsys`/`ncu`, KV-Cache, vLLM/SGLang, FP8, MoE, NCCL, DCGM + Plan de Estudios], [#web-link("docs/pdf/Curso_1_AI_Infrastructure_GPU.pdf")[Descargar PDF Curso 1]], [#repo-link("docs/pdf/curso1_ai_infra.typ")[`curso1_ai_infra.typ`]]),
    ([*Curso 2 · Enterprise Agentic MLOps*], [Tronco Común + Databricks Mosaic AI, MLflow 3, Unity Catalog, Evals, RAG, Seldon/Istio/Argo, Crossplane, SRE + Plan de Estudios], [#web-link("docs/pdf/Curso_2_Agentic_Platform_MLOps.pdf")[Descargar PDF Curso 2]], [#repo-link("docs/pdf/curso2_agentic_mlops.typ")[`curso2_agentic_mlops.typ`]]),
    ([*Curso 3 · Edge-AI Sub-2-Bit & Portable Kernels*], [Tronco Común + `mWh/tok`, `Qwen3.5-2B` vs `Bonsai 2`, Hadamard + GPTQ CPU, `Gemma 4 E2B`, CUDA `__dp4a` + Vulkan GLSL, `< 8 W` + UMA + Plan de Estudios], [#web-link("docs/pdf/Curso_3_Edge_AI_Sub2Bit_Kernels.pdf")[Descargar PDF Curso 3]], [#repo-link("docs/pdf/curso3_edge_ai.typ")[`curso3_edge_ai.typ`]]),
    ([*Practicum · Bootcamp de Entrevistas*], [Mapa y plan de 14 días + 8 guías de estudio con autoevaluación + método y 5 cuadernos de system design + packaging de carrera (sin soluciones bloqueadas)], [#web-link("docs/pdf/Practicum_Bootcamp_AI_Infra.pdf")[Descargar PDF Practicum]], [#repo-link("docs/pdf/practicum_bootcamp.typ")[`practicum_bootcamp.typ`]]),
  ),
)

== Arquitectura Modular de Fuentes Typst

- Sistema de diseño e infografías vectoriales (sin dependencias externas; cada componente tiene rama PDF y rama web): #repo-link("docs/pdf/theme.typ")[`theme.typ`]
- Plan de Estudios, Campus, Biblioteca y Tronco Común: #repo-link("docs/pdf/sections/00_plan_estudios.typ")[`00_plan_estudios.typ`] · #repo-link("docs/pdf/sections/00_campus.typ")[`00_campus.typ`] · #repo-link("docs/pdf/sections/00_biblioteca.typ")[`00_biblioteca.typ`] · #repo-link("docs/pdf/sections/00_tronco_comun.typ")[`00_tronco_comun.typ`] · #repo-link("docs/pdf/sections/00_tronco_itinerarios.typ")[`00_tronco_itinerarios.typ`]
- Curso 1 (`B1`–`B5`): #repo-link("docs/pdf/sections/c1_portal.typ")[`c1_portal.typ`] · #repo-link("docs/pdf/sections/c1_b1.typ")[`c1_b1.typ`] · #repo-link("docs/pdf/sections/c1_b2.typ")[`c1_b2.typ`] · #repo-link("docs/pdf/sections/c1_b3.typ")[`c1_b3.typ`] · #repo-link("docs/pdf/sections/c1_b4.typ")[`c1_b4.typ`] · #repo-link("docs/pdf/sections/c1_b5.typ")[`c1_b5.typ`] · #repo-link("docs/pdf/sections/c1_playbook.typ")[`c1_playbook.typ`]
- Curso 2 (`B1`–`B4`): #repo-link("docs/pdf/sections/c2_portal.typ")[`c2_portal.typ`] · #repo-link("docs/pdf/sections/c2_b1.typ")[`c2_b1.typ`] · #repo-link("docs/pdf/sections/c2_b2.typ")[`c2_b2.typ`] · #repo-link("docs/pdf/sections/c2_b3.typ")[`c2_b3.typ`] · #repo-link("docs/pdf/sections/c2_b4.typ")[`c2_b4.typ`] · #repo-link("docs/pdf/sections/c2_playbook.typ")[`c2_playbook.typ`]
- Curso 3 (`E0`–`E6`): #repo-link("docs/pdf/sections/c3_portal.typ")[`c3_portal.typ`] · #repo-link("docs/pdf/sections/c3_e0_e1.typ")[`c3_e0_e1.typ`] · #repo-link("docs/pdf/sections/c3_e2.typ")[`c3_e2.typ`] · #repo-link("docs/pdf/sections/c3_e3.typ")[`c3_e3.typ`] · #repo-link("docs/pdf/sections/c3_e4.typ")[`c3_e4.typ`] · #repo-link("docs/pdf/sections/c3_e5_e6.typ")[`c3_e5_e6.typ`] · #repo-link("docs/pdf/sections/c3_playbook.typ")[`c3_playbook.typ`]
- Practicum: #repo-link("docs/pdf/sections/p_bootcamp.typ")[`p_bootcamp.typ`] · guías `p_guia_01`–`p_guia_08` · system design `p_sd_00`–`p_sd_05` · carrera `p_carrera_*` (todas en #repo-link("docs/pdf/sections/")[`docs/pdf/sections/`])

=== Compilar en local

```bash
# PDF sueltos (desde la raíz del repo; --root para que resuelvan las rutas absolutas)
typst compile --root . docs/pdf/master_ai_infra_y_mlops.typ docs/pdf/Master_AI_Infra_y_Agentic_MLOps.pdf
# Sitio completo: 4 PDF + páginas generadas en build_src/ y site/
pip install -r tools/requirements-site.txt
python tools/build_site.py --strict
```

Para cambiar el temario se edita el `.typ`; una página nueva necesita además su entrada `[[page]]` en `web.toml` y su ruta en `nav` de `mkdocs.yml`.

#admonicion("tip", [Requisitos de fuentes tipográficas])[
  Los `.typ` solo utilizan `Libertinus Serif` y `DejaVu Sans Mono` (incluidas en Typst) para que compilen en Linux, macOS, Windows y Termux sin descargas externas ni paquetes remotos de Typst. La versión de Typst está fijada en `web.toml` (la exportación HTML es beta).
]
