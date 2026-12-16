"""B3.5 · Escalera de ablación Qwen4 35B → 20B → 14B / 9B / 7B: utilidades de CPU pura (sin GPU, sin red).

Módulos:
  ple_layout    unidades de la tabla PLE (base por cabeza → filas totales → GB BF16)
  select_c5     criterio de selección de expertos C5 (REAP normalizado por capa y dominio + protección dura del backbone)
  paired_stats  McNemar exacto y bootstrap pareado estratificado para macro-QA
  gates         evaluador de gates.json (preregistro) y selección G-PLE
  splits        splits disjuntos por sha256, reserva de hold-out por grupo y tope de épocas en ES
  manifest      política de licencias de datasets_manifest.json
  text_metrics  distinct-n y tasa de repetición (protocolo ESCRITURA)
  ladder        validación de artifacts/ablation_ladder.json
"""
