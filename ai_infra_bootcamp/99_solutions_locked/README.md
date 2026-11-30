# 🔒 Soluciones y pistas — NO abrir antes de intentarlo

Aquí viven las soluciones de referencia y las pistas escalonadas del bootcamp. **Si estás leyendo esto antes de haber peleado con el
ejercicio, cierra la carpeta.** El valor del entrenamiento está en bloquearte, depurar y salir sin ayuda: en la entrevista no habrá nadie.

## Protocolo (el mismo en la web y en el CLI)

1. Intenta el ejercicio con el cronómetro (25 min). Valida cuantas veces quieras.
2. **3 intentos fallidos** → pista 1 (`## Hint 1`): una observación, sin nombrar la estructura de datos si es posible.
3. **4 intentos fallidos** (y pista 1 vista) → pista 2 (`## Hint 2`): el algoritmo/estructura y el invariante clave, sin código.
4. **5 intentos fallidos** (y pista 2 vista) → solución (`## Solución` + código). El ejercicio queda marcado como «con ayuda» 🟠
   y debes repetirlo sin ayuda a los +2, +7 y +21 días.

## Contenido

| Ruta | Para qué |
| :--- | :--- |
| `coding/pXX_slug.py` | Solución de referencia del problema (misma API que el esqueleto de `01_coding_gym/problems/`). |
| `coding/pXX_slug.md` | `Hint 1`, `Hint 2` y `Solución` con complejidad, errores típicos y variantes de entrevista. |
| `linux/` | Pistas, diagnóstico y solución de los 8 *fire drills* + arreglos de referencia (`fixes/`) y `verify_all.sh`. |
| `k8s/` | Solución del controlador de auto-remediación del lab `b5_4_k8s_gpu_lab` (pistas y explicación). |
| `platform/` | Solución de los ejercicios del lab `b5_6_ml_platform_lab` (idempotencia y cancelación, clasificación de fallos, render del RayJob, checkpoint atómico). |
| `system_design/` | Diseños de referencia de los 4 *system design* (diagramas, API, cuentas con supuestos, fallos, trade-offs, coste). |

> Nota técnica: esta carpeta **no se publica** como ficheros sueltos en el sitio web. El campus sirve las pistas y la solución desde un JSON
> codificado que el navegador solo descarga cuando se desbloquean (`tools/gym_web.py`). Es una barrera pedagógica, no de seguridad:
> el sitio es estático, y el propio repositorio es público.
