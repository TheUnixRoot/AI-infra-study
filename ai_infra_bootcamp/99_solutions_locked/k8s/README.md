# 🔒 Soluciones del laboratorio Kubernetes GPU (B5.4)

No abrir antes de intentarlo: mismo protocolo que el Coding Gym (3 intentos fallidos → `## Hint 1`, 4 → `## Hint 2`,
5 → `## Solución`). Ver el [README de esta carpeta superior](../README.md).

| Fichero | Para qué |
| :--- | :--- |
| `remediation_controller.py` | Solución de referencia de `b5_4_k8s_gpu_lab/remediation_controller/controller.py` (misma API). |
| `remediation_controller.md` | Hint 1, Hint 2 y Solución con ideas clave, errores típicos y variantes de entrevista. |

Auditoría (desde `b5_4_k8s_gpu_lab/`):

```bash
K8S_LAB_TARGET=solutions python -m unittest discover -s remediation_controller/tests -v
```

La solución importa la fontanería común (`remediation_common.py`) del laboratorio; si mueves las carpetas, define
`B54_LAB_DIR` con la ruta de `b5_4_k8s_gpu_lab`.
