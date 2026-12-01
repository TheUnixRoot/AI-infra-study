# 🔒 System design · diseños de referencia — NO abrir antes de intentarlo

Si no has hecho todavía la sesión de **60 minutos en blanco** con el cronómetro, cierra esta carpeta y vuelve al cuaderno en
[`07_system_design_nebius/`](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/). Un diseño leído antes de pelearlo se "reconoce" pero
no se sabe **defender**, y la entrevista consiste justo en defenderlo frente a preguntas que no esperas.

| Referencia | Cuaderno |
| :--- | :--- |
| [`sd_01_multitenant_llm_serving.md`](sd_01_multitenant_llm_serving.md) | [SD-01](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/sd_01_multitenant_llm_serving/) |
| [`sd_02_gpu_cluster_scheduler.md`](sd_02_gpu_cluster_scheduler.md) | [SD-02](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/sd_02_gpu_cluster_scheduler/) |
| [`sd_03_gpu_health_remediation.md`](sd_03_gpu_health_remediation.md) | [SD-03](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/sd_03_gpu_health_remediation/) |
| [`sd_04_distributed_checkpoint_storage.md`](sd_04_distributed_checkpoint_storage.md) | [SD-04](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/sd_04_distributed_checkpoint_storage/) |
| [`sd_05_self_service_training_platform.md`](sd_05_self_service_training_platform.md) | [SD-05](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/sd_05_self_service_training_platform/) |

Cómo usarlas:

1. Puntúate primero con la rúbrica del [README de P3](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/).
2. Lee la referencia buscando **tres diferencias** con tu diseño: un número que no hiciste, un fallo que no viste y un
   trade-off que no justificaste. Apúntalas y repite el cuaderno a los +2, +7 y +21 días.
3. Una referencia no es "la" respuesta: es **una** solución defendible. Si tu diseño difiere pero justificas la diferencia
   con números y restricciones del enunciado, vale igual.

Veracidad: las cifras de hardware, modelos, fallos y precios salen de la
[guía 06](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/06_interview_cheat_numbers/) y de las guías 01–04 (fuentes consultadas el
2026-11-29), o de la documentación oficial enlazada en cada referencia. Todo lo que es hipótesis del enunciado o del diseño va
marcado como *ilustrativo*. Los diseños son genéricos "estilo AI Cloud" y no describen la arquitectura de ningún proveedor.
