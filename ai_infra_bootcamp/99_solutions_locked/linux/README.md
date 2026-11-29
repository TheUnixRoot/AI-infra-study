# 🔒 Soluciones de los fire drills (NO abrir antes de intentarlo)

Cada `drill_NN.md` tiene **Hint 1 → Hint 2 → Solución** (diagnóstico con comandos, causa raíz, mitigación frente a arreglo
permanente, detección temprana y cómo contarlo en una entrevista). Ábrelos **en ese orden** y solo tras 20–30 min de intento real.

`fixes/drill_NN/` contiene el arreglo de referencia (ficheros que se copian sobre `.work/drill_NN_*/`) y `APPLY` (`reload` o `restart`).

## Auditoría (mantenimiento)

```bash
cd ai_infra_bootcamp
bash 99_solutions_locked/linux/verify_all.sh            # todos (requiere la imagen base: ./drill.sh build)
DRILL_IMAGE=python:3.12 bash 99_solutions_locked/linux/verify_all.sh 01 02 03 04 05 06 08   # sin construir la imagen
```

Para cada drill comprueba que (1) recién arrancado `check` **falla** y (2) con el arreglo de referencia **pasa**.
El drill 07 necesita nginx, que solo está en la imagen base.
