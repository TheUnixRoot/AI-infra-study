# B3.10 · Fusión frente a poda: prelude-base 9B → ~4 B (Exp002)

Especificación y veredictos: [`exp002_prelude_4b_poda_spec.md`](../playbook/reevaluaciones/exp002_prelude_4b_poda_spec.md). Todo lo medido aquí se hizo en la GTX 1050 (2 GB) a 0 €, con el profesor recorrido capa a capa.

| Fichero | Qué hace |
| :-- | :-- |
| `corpus.py` | Corpus multilingüe (EN, ES, FR, DE, ZH, código) con particiones disjuntas |
| `vocab.py` | Vocabulario recortado (BPE cerrado por fusiones) y su alargamiento de secuencias |
| `lab.py` | Arnés capa a capa: identidad (`g0`), redundancia (`stats`), KLD de variantes (`s1`, `layers`, `s3`) y verificación (`verify`) |
| `materialize.py` | Construye físicamente el alumno desde el plan |
| `build_data.py` | Corpus de *healing* (ids del vocabulario recortado), sin solapes de 32 tokens con la evaluación |
| `heal4b.py`, `lowmem_adamw.py` | *Healing* KL en una H100 y AdamW de 4 bytes por parámetro |

`./run.sh --smoke-test` ejecuta las pruebas offline (CPU). Los artefactos medidos están en [`artifacts/`](artifacts/). El *healing* (S4) **no se ha ejecutado**; su paquete de Scaleway está en `infra/scaleway-train` (familia `exp002`).
