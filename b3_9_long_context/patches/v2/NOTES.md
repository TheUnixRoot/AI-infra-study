# Parche v2: prefill sm_89 + KV fp8 (descuantización + FA2). Revisión

Base: `D:\qwen\AI-infra-study\b3_9_long_context\patches\flashinfer.py`. Las líneas citadas son de `flashinfer.py` v2, que está en esta carpeta.

## ¿Hay un bug? No: el FAIL viene del criterio del test

**Diagnóstico del max|Δ| = 0,03125 idéntico en los 6 casos:**
- El test viejo compara bf16 con bf16, porque la referencia se pasaba a bf16 (`.to(DTYPE)`). Con eso, el error está cuantizado en ulps.
- La petición con ctx=0 y q=1500 está en los seis casos. Su fila 0 solo se atiende a sí misma, así que la salida es igual a v₀. Esa v₀ es fp8(2·randn)·0,81. El máximo de unas 1000 gaussianas ronda 3,3σ, es decir 6,6 → fp8 6,5 → 6,5·0,81 ≈ 5,3. Las primeras filas, con 1 a 3 claves, tienen |out| en [4,8). Ahí 1 ulp de bf16 vale 2^(2−7) = 0,03125.
- Las filas con miles de claves tienen |out| ≈ 1,62/√N_ef, del orden de 0,05, y un ulp de ~2^-12.
- FA2 redondea P a bf16 antes de P·V (error relativo 2^-9) y el parche además redondeaba K·s y V·s a bf16. Basta para cruzar un límite de redondeo en una sola fila de magnitud ~5: eso da exactamente 1 ulp.
- **Por qué no puede ser un fallo:** un fallo produciría errores de magnitud O(1):
  - una diagonal causal alineada arriba a la izquierda haría que la petición q=1 con ctx=6000 viera solo k₀ (Δ ≈ |v|, ~1–5);
  - un GQA mal mapeado (h%Hkv en lugar de h//G) daría Δ de varias unidades en las filas cortas;
  - una escala mal aplicada daría errores relativos de ~100 %.
- Los tiempos (2000 q sobre 80k: 47,7 ms frente a FA2 paginado 50,9 ms) también encajan con un cálculo completo.

**Revisión del código (sin errores de corrección):**
- La causalidad depende de que `flash_attn_varlen_func` alinee la diagonal abajo a la derecha (seqlen_k ≥ seqlen_q siempre).
- `cu_seqlens_k` sale de `kv_lens_prefill_cpu`, que es contexto + tokens nuevos, ya escritos en la caché antes de la atención.
- El índice de destino es int64 (`row0`, `page` en int64), sin desbordes a 128k. El grid es (reqs, páginas, tiles). Las columnas de `block_table` más allá de seq_len salen pronto, y las máscaras cubren la página 1088 (BLOCK_N=16).
- `output` ya viene recortado a `num_actual_tokens`.
- Peticiones con q=1 que vayan por prefill y peticiones con ctx=0 son casos válidos.
- LoRA no toca la atención.
- CUDA graphs: en sm_89 el modo es UNIFORM_BATCH, así que solo se capturan decodes y el prefill es eager.
- Con MTP/spec, los decodes de q>1 siguen el camino de decode, que no cambia.

**Riesgos que no son bugs:**
1. **Memoria temporal no perfilada** (`flashinfer.py:535`). Son 2·total_k·Hkv·D·2 B: unos 335 MB con 80k y unos 540 MB con 128k por capa. El allocator reutiliza esa memoria entre capas, pero el profiling de arranque solo ejecuta el lote de tokens sin contexto. Hay que dejar unos 0,6 GB de margen en `gpu_memory_utilization` o bajarlo 0,03 en la L4.
2. El grid dim-1 = páginas ≤ 65535, lo que limita la página 16 a menos de 1M tokens. No aplica aquí.
3. **Prefill troceado:** cada trozo vuelve a descuantizar todo el contexto en cada capa, a ~2–3 ms por capa con 80k. Cachear el contexto en bf16 costaría unos 2,7 GB (8 capas × 80k), así que no compensa en una L4.
4. **`plan()` de FlashInfer** se sigue llamando. Es solo coste de CPU, una vez por paso y no por capa, y lo usan los asserts de `forward`. Saltárselo exige reordenar esos asserts y un fallback seguro, y la ganancia es menor de 1 ms por paso. No lo he cambiado.

## Cambios en v2

- **K sin escalar** (`flashinfer.py:463`, constexpr `APPLY_K_SCALE`; llamada `apply_k_scale=False`). La conversión de e4m3 a bf16 es exacta, y `k_scale` se pliega en `softmax_scale=self.scale * layer._k_scale_float` (`:3093`), igual que hace FlashInfer en `run()`. Así se elimina un redondeo bf16 de K sin coste. V sigue escalada en la descuantización, con un único redondeo.
- La API mantiene la compatibilidad (por defecto `apply_k_scale=True`).
- `flashinfer.diff` regenerado contra el original (6 hunks). `py_compile` OK.

## Criterio del test nuevo (fijado antes de medir)

- **Referencia:** fp32 sin redondear a bf16 y con TF32 desactivado, para que la referencia no sea peor que los caminos medidos.
- **Métricas:** se miden los tres caminos (nuevo, FlashInfer fp8 y FA2 bf16 paginado): max|Δ|, media|Δ|, rel_L2 y, por (petición, cabeza), el error relativo medio y el cos-sim mínimo.
- **Sanity absoluto:** todo finito, rel_L2 < 1e-2, error relativo medio < 1e-2 y cos mínimo > 0,9999. Con un fallo de índice, el error relativo sería de 10⁻¹ a 1 y el cos < 0,99.
- **Comparativo frente a FlashInfer fp8 (lo que se sirve hoy):**
  - rel_L2 ≤ 1,25·FI + 1e-4 y media|Δ| ≤ 1,25·FI + 1e-5. Ambos caminos usan P en bf16, y el nuevo añade como mucho un redondeo de V (2^-9 relativo, del mismo orden). El 25 % cubre el orden de acumulación distinto, mientras que un fallo real multiplica el error por 10 o más.
  - max|Δ| ≤ FI + 2 ulp bf16(max|ref|), porque el máximo está cuantizado en ulps.
  - cos mínimo ≥ FI − 1e-5.
  - Si FlashInfer no corre, se compara contra FA2 bf16.
- **Casos:**
  - lote mixto (ctx 4096/6000/0/2500, q 512/1/1500/333);
  - estrés de la diagonal (ctx 1/63/1087/1089, q 127/1/65/2049);
  - ctx=0 con q=3000;
  - q=1 sobre 20k;
  - segundo trozo de un prefill (2048 sobre 2048);
  - todo con páginas 16, 64 y 1088 y layouts NHD y HND;
  - 78k+2k con páginas 64 y 1088 (se puede saltar con `SKIP_80K=1`).
- Imprime los tiempos de los tres caminos.

No se ha ejecutado: no hay GPU sm_89 local (GTX 1050).
