# B5.6 · Ejercicios guiados de la plataforma ML self-service

Seis ejercicios de dificultad creciente (★ a ★★★) sobre el plano de control de [`platform/`](platform/mlp/__init__.py),
el SDK, el entrenamiento con checkpoint y su traducción a KubeRay + Kueue. Teoría:
[guía 07, micro-lecturas 4 y 5](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/07_ray_flyte_ml_platform/). Visión general,
resultados medidos y notas de Windows en el [README](README.md).

!!! warning "Antes de empezar"
    - Todos los comandos se lanzan desde `b5_6_ml_platform_lab/` con la venv activada (`python` = Python ≥ 3.10 con
      torch, fastapi, httpx, pyyaml). En Windows, Git Bash.
    - Los ejercicios 1 a 4 y 6 tienen funciones con `raise NotImplementedError` (`# TODO(ejercicio N)`). Los tests de tu
      plantilla fallan con un mensaje `NotImplementedError: <función> sin implementar` hasta que las completes.
    - Orden recomendado: 1 → 2 → 3 → 4 (los tests de extremo a extremo necesitan los tres primeros) → 5 → 6.
    - Mientras tanto puedes usar la solución de referencia para explorar: `MLP_TARGET=solutions python platform/serve.py`.
      Solo para auditar al final: `MLP_TARGET=solutions python -m unittest discover -s tests -v`.
    - Las pistas están plegadas. Protocolo del bootcamp: 3 intentos fallidos → Pista 1; 4 → Pista 2; 5 → solución en
      `ai_infra_bootcamp/99_solutions_locked/platform/` (no se publica en la web).

Punto de partida:

```bash
python -m unittest discover -s tests          # tu plantilla: 18 tests en verde, el resto NotImplementedError
./run.sh --smoke-test                          # solución en verde + plantilla "solo fallan los TODO"
```

---

## Ejercicio 1 · Submit idempotente ★ (30 min)

**Objetivo.** Que un cliente pueda reintentar `submit` tras perder la respuesta **sin lanzar dos entrenamientos**.

**Ficheros.** [`platform/mlp/store.py`](platform/mlp/store.py) (`JobStore.submit`) ·
[`sdk/client.py`](sdk/client.py) (léelo: genera la clave una vez y la reutiliza en cada reintento).

**Pasos.**

1. Lee el docstring de `submit` y los tests `TestIdempotentSubmit` de [`tests/test_store.py`](tests/test_store.py).
2. Implementa `submit`: huella del spec (`spec.fingerprint()`), índice `(tenant, clave) → job_id`, id `job-N`
   correlativo, historial inicial y devolución de **copias** (`copy.deepcopy`).
3. Pruébalo por HTTP: arranca `python platform/serve.py` y en otra terminal:

    ```bash
    python -m sdk submit examples/job_torch_local.yaml --key run-42
    python -m sdk submit examples/job_torch_local.yaml --key run-42      # mismo id
    mkdir -p .runs && sed 's/num_workers: 2/num_workers: 1/' examples/job_torch_local.yaml > .runs/otro.yaml
    python -m sdk submit .runs/otro.yaml --key run-42                     # {"error": 409, ...}
    ```

**Comprobación.**

```bash
python -m unittest discover -s tests -p test_store.py -k Idempotent -v
python -m unittest discover -s tests -p test_sdk.py -v                 # el SDK reintenta sin duplicar
```

**Criterio de éxito.**

- [ ] Los 5 tests de `TestIdempotentSubmit` en verde, incluido el de 8 hilos concurrentes con la misma clave.
- [ ] Sabes explicar por qué la consulta de la clave y el alta del job deben ir bajo el **mismo** lock.
- [ ] Sabes por qué el SDK **no** reintenta un 409 ni un 422, y qué cambia si la clave se generase en cada reintento
      (`test_without_idempotency_the_same_failure_duplicates`).

??? tip "Pista 1"
    Hay tres casos con clave: no existe (crear), existe con la misma huella (devolver el existente con `creado=False`)
    y existe con otra huella (excepción). Sin clave, siempre se crea. ¿De quién es la clave: global o del tenant?

??? tip "Pista 2"
    `self._by_key: dict[(tenant, key)] -> job_id`. Todo dentro de `with self._lock:`. El `Job` nace con
    `history=[{"state": "PENDING", "at": now, "attempt": 1}]` y se guarda en `self._jobs`; devuelve
    `copy.deepcopy(job)` para que nadie pueda modificar el estado interno desde fuera.

**Documentación.** [IETF Idempotency-Key (draft)](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/) ·
[AIP-155](https://google.aip.dev/155) · gym p36.

---

## Ejercicio 2 · Cancelación en dos fases ★★ (30 min)

**Objetivo.** Cancelar es asíncrono: un job `RUNNING` pasa a `CANCELLING` y solo llega a `CANCELLED` cuando sus procesos
han parado. Hasta entonces **su cuota sigue ocupada**.

**Ficheros.** `JobStore.cancel` en [`platform/mlp/store.py`](platform/mlp/store.py) · léelo junto a `Platform.cancel` y
`Platform._on_exit` en [`platform/mlp/controller.py`](platform/mlp/controller.py).

**Pasos.**

1. Implementa `cancel(job_id) -> (copia_del_job, estado_previo)`: `PENDING`/`ADMITTED` → `CANCELLED`; `RUNNING` →
   `CANCELLING`; en `CANCELLING` o terminal, no-op. Id desconocido → `JobNotFound`.
2. Observa en `controller.py` cómo se usa `estado_previo`: `RUNNING` → `executor.stop(...)` (fase 1); la fase 2 llega
   cuando el `LocalExecutor` ve salir todos los procesos y llama a `_on_exit`, que libera la cuota y cierra en `CANCELLED`.
3. En vivo: lanza un job largo y cancélalo.

    ```bash
    python platform/serve.py                     # terminal 1
    mkdir -p .runs && python - <<'EOF'          # terminal 2: job de 400 pasos lentos
    import yaml; d = yaml.safe_load(open("examples/job_torch_local.yaml"))
    d["entrypoint"] = ["python", "training/train_ddp.py", "--steps", "400", "--step-sleep", "0.05"]
    yaml.safe_dump(d, open(".runs/largo.yaml", "w"))
    EOF
    python -m sdk submit .runs/largo.yaml && sleep 8
    python -m sdk cancel job-1                   # "CANCELLING"
    python -m sdk get job-1                      # al cabo de un instante: "CANCELLED"
    ```

**Comprobación.**

```bash
python -m unittest discover -s tests -p test_store.py -k TwoPhase -v
python -m unittest discover -s tests -p test_controller.py -k cancel -v
python -m unittest discover -s tests -p test_api.py -k cancel -v
```

**Criterio de éxito.**

- [ ] Tests en verde; `test_cancel_running_holds_quota_until_processes_exit` demuestra que el siguiente job no arranca
      hasta que el cancelado ha parado.
- [ ] Sabes explicar qué pasaría con la cuenta de cuota si marcases `CANCELLED` en el acto.
- [ ] Sabes qué ventana da `SIGTERM` en Linux (último checkpoint) y por qué en Windows `Popen.terminate()` no la da
      (`TerminateProcess`).

??? tip "Pista 1"
    La función no para procesos: solo decide el estado. Quién para los procesos lo decide el controlador mirando el
    estado **anterior**.

??? tip "Pista 2"
    `prev = job.state`; `if prev in ("PENDING", "ADMITTED"): self._move(job, "CANCELLED", ...)`;
    `elif prev == "RUNNING": self._move(job, "CANCELLING", ...)`; devuelve `(copy.deepcopy(job), prev)`. `finish` ya
    sabe cerrar `CANCELLING → CANCELLED`.

**Documentación.** [guía 07, "Cancelación y cuotas"](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/07_ray_flyte_ml_platform/) ·
[AIP-136 (métodos personalizados `:cancel`)](https://google.aip.dev/136).

---

## Ejercicio 3 · Clase de fallo → política de reintentos ★★ (40 min)

**Objetivo.** No todos los fallos se reintentan igual: el error del usuario no debe quemar GPUs reintentando, el fallo de
infraestructura sí se reintenta (con límite) y la expropiación se reencola **sin** gastar intentos.

**Ficheros.** [`platform/mlp/failures.py`](platform/mlp/failures.py) (`classify_exit`, `retry_decision`).

**Pasos.**

1. Implementa `classify_exit(exit_code, reason=None)` siguiendo la tabla del docstring: primero el `reason` del
   orquestador; luego `None`, `0`, `75` (`EX_TEMPFAIL`), señales (Popen da `-N`, un shell o contenedor `128+N`) y el
   resto es del usuario.
2. Implementa `retry_decision(clase, attempt, max_retries)` (con `max_retries=2` hay como mucho 3 intentos).
3. Provoca cada clase con el script de entrenamiento y mira qué decide la plataforma:

    ```bash
    # con el servidor arrancado; edita --crash-kind en una copia de examples/job_torch_local.yaml
    #   infra   -> exit 75   -> 2 intentos y SUCCEEDED (reanuda desde el checkpoint)
    #   user    -> exit 1    -> FAILED en el intento 1
    #   sigkill -> 137/-9    -> se reintenta como infra
    python -m sdk submit mi_job.yaml --wait
    ```

**Comprobación.**

```bash
python -m unittest discover -s tests -p test_failures.py -v
python -m unittest discover -s tests -p test_e2e_local.py -v      # procesos reales; necesita también el ejercicio 1
```

**Criterio de éxito.**

- [ ] `test_failures.py` y los 4 tests e2e en verde (el de DDP tarda ~15 s).
- [ ] Sabes justificar por qué `OOMKilled` (exit 137) es del usuario aunque 137 sea SIGKILL.
- [ ] Sabes por qué la expropiación necesita un límite propio (o un `deadline`) aunque no gaste `max_retries`.

??? tip "Pista 1"
    Ordena las comprobaciones de la más específica a la más general. Un `reason` desconocido no decide nada: se sigue con
    el código de salida.

??? tip "Pista 2"
    Para las señales: `sig = -code if code < 0 else code - 128 if 128 < code < 160 else None`. SIGTERM (15) →
    `PREEMPTED`; SIGKILL (9) o SIGBUS (7) → `INFRA`. En `retry_decision`: `NONE→SUCCEED`, `PREEMPTED→REQUEUE`,
    `INFRA and attempt <= max_retries → RETRY`, todo lo demás `FAIL`.

**Documentación.** [Pod disruption conditions](https://kubernetes.io/docs/concepts/workloads/pods/disruptions/) ·
[Job `podFailurePolicy`](https://kubernetes.io/docs/concepts/workloads/controllers/job/) ·
[Kueue preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/) ·
[sysexits.h](https://man7.org/linux/man-pages/man3/sysexits.h.3head.html).

---

## Ejercicio 4 · Checkpoint atómico y torchrun elástico ★★ (45 min)

**Objetivo.** Que un reintento (de la plataforma o de `torchrun --max-restarts`) **reanude** en vez de empezar de cero, y
que un fallo a mitad de escritura no corrompa el último checkpoint bueno.

**Ficheros.** [`training/ckpt.py`](training/ckpt.py) (`save_checkpoint`, `load_checkpoint`) ·
[`training/train_ddp.py`](training/train_ddp.py) (léelo: quién guarda, quién carga, `barrier`).

**Pasos.**

1. Implementa `save_checkpoint` (temporal en el mismo directorio → `torch.save` → `flush` + `os.fsync` → `os.replace`) y
   `load_checkpoint` (`None` si no existe; `map_location="cpu"`, `weights_only=True`).
2. Fallo + reanudación con torchrun (en Linux/WSL2 cambia `python training/torchrun_win.py` por `torchrun`):

    ```bash
    rm -rf .runs/tr
    python training/torchrun_win.py --standalone --nproc-per-node=2 --max-restarts=1 --monitor-interval=0.2 \
        training/train_ddp.py --steps 30 --checkpoint-dir .runs/tr --crash-at-step 12 --crash-rank 1 --pg-timeout 5
    cat .runs/tr/events.jsonl        # start(resumed 0) -> crash(12) -> start(restart_count 1, resumed 10) -> done
    ```

3. Repite con `--max-restarts=0`: ¿qué devuelve torchrun y qué haría la plataforma con ese código de salida?
4. Repite sin `--pg-timeout 5` en Windows y mide cuánto tarda el reinicio (ver "Notas de Windows" del README).

**Comprobación.**

```bash
python -m unittest discover -s tests -p test_ckpt.py -v
python -m unittest discover -s tests -p test_e2e_local.py -k resume -v
```

**Criterio de éxito.**

- [ ] `test_ckpt.py` en verde, incluido `test_crash_while_writing_keeps_previous_checkpoint`.
- [ ] El segundo arranque muestra `resumed_from_step: 10` y `torchelastic_restart_count: 1`.
- [ ] Sabes por qué `./run.sh --full` obtiene **exactamente** las mismas pérdidas con y sin fallo (qué va en el
      checkpoint y qué propiedad tienen los datos de cada paso).
- [ ] Sabes qué cambia con FSDP2 (Distributed Checkpoint por rank, re-particionado) frente a este DDP.

??? tip "Pista 1"
    Un `os.replace` es la única operación que el lector puede ver "a medias": o ve el fichero viejo o el nuevo. Todo lo
    demás (escribir, sincronizar) debe pasar en otro nombre.

??? tip "Pista 2"
    `tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")`; `with open(tmp, "wb") as f: torch.save(state, f);
    f.flush(); os.fsync(f.fileno())`; `os.replace(tmp, path)`. Para cargar, captura `FileNotFoundError` y devuelve
    `None`.

**Documentación.** [torchrun](https://docs.pytorch.org/docs/2.15/elastic/run.html) ·
[guía 07, "El contrato checkpoint + resume"](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/00_study_guides_mobile/07_ray_flyte_ml_platform/) ·
[B5.5 `train_ckpt.py`](../b5_5_slurm_lab/jobs/train_ckpt.py).

---

## Ejercicio 5 · Ray Train y `FailureConfig` ★★ (40 min, necesita Ray)

**Objetivo.** Ver la misma idea en Ray Train: el *framework* reinicia el grupo de workers y tu `train_func` decide si
reanuda (`ray.train.get_checkpoint()`).

**Ficheros.** [`ray/train_ray.py`](ray/train_ray.py) · [`ray/ray_core_basics.py`](ray/ray_core_basics.py).
Requiere `pip install --no-cache-dir "ray[train]"` (en Windows hay rueda `cp311-win_amd64` de Ray 2.60.1). Sin Ray,
los scripts imprimen `[SKIP]` y no hacen nada.

**Pasos.**

1. `python ray/ray_core_basics.py`: tasks, actor, reintentos con `retry_exceptions=True`, placement group `STRICT_PACK`.
2. Con tolerancia: `python ray/train_ray.py --storage .runs/ray --max-failures 1 --crash-epoch 3 --out .runs/ray1.json`.
   Busca en la salida `empieza en la época 3`.
3. Sin tolerancia: lo mismo con `--max-failures 0` (el defecto de Ray). ¿Qué devuelve `fit()`?
4. Comenta el bloque `if ckpt:` de `train_func` y repite el paso 2: ¿desde qué época arranca el segundo intento?
5. Relanza el paso 2 con el **mismo** `--name` que un run terminado: ¿qué hace Ray Train y por qué la doc pide nombres
   únicos?

**Comprobación.**

```bash
python ray/train_ray.py --storage .runs/ray --max-failures 1 --crash-epoch 3 --out .runs/ray1.json; echo "rc=$?"
python -c "import json; d=json.load(open('.runs/ray1.json')); print(d['ok'], d['metrics'])"
#   True {'epoch': 5, 'loss': ..., 'start_epoch': 3}
```

**Criterio de éxito.**

- [ ] Con `max_failures=1`: `ok: true` y `start_epoch: 3`. Con `max_failures=0`: `ok: false` (rc=1).
- [ ] Sin cargar el checkpoint, el segundo intento empieza en la época 0 aunque haya checkpoints guardados.
- [ ] Sabes qué consume `max_failures` y qué no (caídas del driver: se relanza con el mismo `storage_path` + `name`).

??? tip "Pista 1"
    `max_failures` cuenta fallos de los workers; el checkpoint lo guarda Ray en `storage_path/name`, pero cargarlo es
    responsabilidad de tu código.

??? tip "Pista 2"
    En Windows no uses `--crash-mode exit` para este ejercicio: en el portátil de referencia, matar el proceso del worker
    tumbó el `raylet` (README, "Notas de Windows"). En Linux/WSL2 compara `raise` y `exit`.

**Documentación.** [Ray Train fault tolerance](https://docs.ray.io/en/latest/train/user-guides/fault-tolerance.html) ·
[Ray Train con PyTorch](https://docs.ray.io/en/latest/train/getting-started-pytorch.html) ·
[Task fault tolerance](https://docs.ray.io/en/latest/ray-core/fault_tolerance/tasks.html).

---

## Ejercicio 6 · RayJob + Kueue en el clúster kind de B5.4 ★★★ (60 min)

**Objetivo.** Traducir el `JobSpec` a un `RayJob` que **Kueue** encola en la LocalQueue del tenant y libera al
admitirlo, y verlo en un clúster real (kind + KWOK, sin GPUs).

**Ficheros.** `KubeRayRenderer.kueue_fields` en [`platform/mlp/kuberay.py`](platform/mlp/kuberay.py) ·
[`k8s/`](k8s/20-cluster-queues.yaml) · [`tools/render_rayjob.py`](tools/render_rayjob.py).

**Parte A (local, sin clúster).**

1. Implementa `kueue_fields(spec) -> (labels, campos)`: `kueue.x-k8s.io/queue-name` = `<tenant>-lq`,
   `kueue.x-k8s.io/priority-class` = `spec.priority_class`; `suspend: true`, `shutdownAfterJobFinishes: true`,
   `ttlSecondsAfterFinished` y `backoffLimit: 0`.
2. `python tools/render_rayjob.py examples/job_ray.yaml --job-id job-1` y compáralo con
   [`k8s/40-rayjob-sample.yaml`](k8s/40-rayjob-sample.yaml).

**Parte B (clúster; NO ejecutada en este laboratorio).** Necesita el clúster de [B5.4](../b5_4_k8s_gpu_lab/README.md)
(`./setup_cluster.sh`, ≈ 3 GB de imágenes en el disco de Docker, que en Windows es `C:`) y `helm`. Instalar KubeRay
descarga además la imagen del operador al mismo disco: comprueba el espacio libre antes, como en B5.4.

```bash
# 1) KubeRay v1.8.0 (versión fijada; comando de la guía oficial de instalación con Helm)
helm repo add kuberay https://ray-project.github.io/kuberay-helm/
helm install kuberay-operator kuberay/kuberay-operator --version 1.8.0 --namespace ray-system --create-namespace
kubectl -n ray-system rollout status deploy/kuberay-operator

# 2) Kueue ya gestiona RayJob: la configuración de b5_4 incluye "ray.io/rayjob" (k8s/snippets/kueue-integrations.yaml)
kubectl -n kueue-system get cm kueue-manager-config -o jsonpath='{.data.controller_manager_config\.yaml}' | grep ray.io

# 3) Tenants, colas y el RayJob en su variante KWOK (submitter en un nodo falso: no se descarga la imagen de Ray)
kubectl apply -f k8s/10-namespaces.yaml -f k8s/20-cluster-queues.yaml -f k8s/30-local-queues.yaml
kubectl apply -f k8s/41-rayjob-kwok.yaml
kubectl -n team-a get rayjobs,workloads,pods -o wide
kubectl -n team-a get rayjob ray-train-demo-job-2 -o jsonpath='{.spec.suspend}{"\n"}'   # false tras la admisión
kubectl get clusterqueue team-a -o jsonpath='{.status.flavorsUsage}{"\n"}'
```

**Qué observar (hipótesis a comprobar; este laboratorio no lo ha ejecutado).** El Workload de Kueue se admite en
`team-a` (2 GPUs de su nominal de 8), `spec.suspend` pasa a `false`, KubeRay crea el RayCluster y sus pods caen en nodos
`kwok-h100-*` por el `nodeSelector` del flavor `h100`. KWOK no ejecuta contenedores: el job de Ray no corre de verdad. Lo
que se ejercita es la admisión, la cuota y el ciclo de vida de los objetos.

**Comprobación.**

```bash
python -m unittest discover -s tests -p test_kuberay.py -v
python -m unittest discover -s tests -p test_manifests.py -v
```

**Criterio de éxito.**

- [ ] `test_kuberay.py` en verde (incluye las reglas de `validation.go` de KubeRay v1.8.0 y que los YAML de `k8s/` son
      la salida del renderer).
- [ ] (Clúster) Workload admitido y `suspend: false`; con un segundo RayJob de 8 GPUs por worker en `team-b` ves que no
      cabe (sin préstamo) y queda pendiente.
- [ ] Sabes por qué Kueue exige `shutdownAfterJobFinishes: true` y por qué un RayJob gestionado por Kueue no puede usar
      `clusterSelector`.

**Limpieza.** `kubectl delete -f k8s/41-rayjob-kwok.yaml -f k8s/30-local-queues.yaml -f k8s/20-cluster-queues.yaml -f k8s/10-namespaces.yaml`
y, si no lo vas a usar más, `helm uninstall kuberay-operator -n ray-system`.

??? tip "Pista 1"
    KubeRay rechaza un RayJob con `suspend: true` si `shutdownAfterJobFinishes` es `false`, y rechaza
    `ttlSecondsAfterFinished > 0` en ese mismo caso (`validation.go`). ¿Por qué el renderer pone `backoffLimit: 0` si la
    plataforma sí reintenta?

??? tip "Pista 2"
    `labels = {"kueue.x-k8s.io/queue-name": self.queue_name.format(tenant=spec.tenant),
    "kueue.x-k8s.io/priority-class": spec.priority_class}` y
    `fields = {"suspend": True, "shutdownAfterJobFinishes": True, "ttlSecondsAfterFinished": self.ttl_seconds_after_finished,
    "backoffLimit": 0}`.

**Documentación.** [Kueue: Run a RayJob](https://kueue.sigs.k8s.io/docs/tasks/run/rayjobs/) ·
[RayJob quickstart](https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/rayjob-quick-start.html) ·
[instalación de KubeRay](https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/kuberay-operator-installation.html) ·
[WorkloadPriorityClass](https://kueue.sigs.k8s.io/docs/concepts/workload_priority_class/).

---

## Para la entrevista

Con el lab hecho deberías poder dibujar en 5 minutos el flujo `SDK → API → cola/cuota → executor → procesos → on_exit →
clasificación → reintento/reencolado` y defender tres decisiones: dónde vive la idempotencia (y qué pasa si se pierde la
base de datos), cuándo se libera la cuota (al parar, no al cancelar) y quién reanuda (el código del usuario, con un
contrato que la plataforma documenta y comprueba). Siguiente paso:
[SD-05 · plataforma self-service de entrenamiento](https://theunixroot.github.io/AI-infra-study/ai_infra_bootcamp/07_system_design_nebius/sd_05_self_service_training_platform/).
