# SURGERY_AUDIT.md — Diagnóstico Inline Qwen4-35B-A3B → Qwen4-9B-BF16

Última actualización UTC: `2026-12-05T15:34:39.870854+00:00`

| Sensor | Estado | Hallazgo clave |
| :--- | :---: | :--- |
| S1 — Integridad de normas (`+1` PLE/Indexer/HC) | `PASS` | PASS: +1 delta=[1.0000, 1.0000], std delta=[0.0000, 0.0000], 0 NaN/Inf |
| S2 — Paridad bit-a-bit hash PLE (`splitmix64` + C++) | `PASS` | PASS: C++ uint64 16,000/16,000 OK (1 cruces EOS=248044), 1803 copias bit-a-bit idénticas (0 fallos), minimap 513 filas OK |
| S3 — Estabilidad Split-Half Router (Top-48 A vs B) | `WARN` | WARN: overlap A/B medio 81.4%, retención media 25.7%, capas <45%: 40/40 |
| S4 — Deriva sonda Teacher (256) vs Pruned (48) | `PASS` | PASS: Cosine final (L39): 0.6238, max caída Δcos=0.0733 en capa L17, solapamiento top-8 en L25..39=54.30% |
| S5 — Tokens especiales, dominio y hit-rate PLE | `PASS` | PASS: tokens especiales intactos (im_start=159, think=29); calib EN=9.38% ES=25.0% code=31.25% chat=34.38% | PLE hit EN=99.8% ES=99.8% code=99.9% |

## Top-5 capas con cola más ruidosa (Sensor 3)

| Capa | Retención Top-48 | Overlap A/B (%) | Jaccard A/B | Overlap cola 33..48 (%) | Entropía norm. |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 20 | 23.88% | 70.83% | 0.5484 | 18.75% | 0.9944 |
| 23 | 24.96% | 77.08% | 0.6271 | 18.75% | 0.9941 |
| 9 | 23.21% | 77.08% | 0.6271 | 25.00% | 0.9964 |
| 1 | 23.34% | 85.42% | 0.7455 | 25.00% | 0.9958 |
| 21 | 23.92% | 75.00% | 0.6000 | 25.00% | 0.9946 |

## Deriva Teacher vs Pruned (Sensor 4)

- Cosine final (L39): 0.6238, max caída Δcos=0.0733 en capa L17, solapamiento top-8 en L25..39=54.30%

## Cobertura held-out PLE por dominio (Sensor 5)

| Dominio | Tokens | Hit-rate PLE compacto | Media hits/n-grama |
| :--- | :---: | :---: | :---: |
| en | 520 | 99.75% | 99.75% |
| es | 612 | 99.82% | 99.82% |
| code | 946 | 99.92% | 99.92% |
| think | 741 | 99.90% | 99.90% |
