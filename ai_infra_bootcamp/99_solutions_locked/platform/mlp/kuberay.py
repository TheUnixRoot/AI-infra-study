"""KubeRayRenderer: JobSpec (framework=ray) -> RayJob ``ray.io/v1`` listo para Kueue (solución del EJERCICIO 6).

Solo RENDERIZA (no habla con Kubernetes). Campos comprobados en la doc de KubeRay (RayJob quickstart), en la página de
Kueue "Run a RayJob" y en ``ray-operator/controllers/ray/utils/validation.go`` de KubeRay v1.8.0:

- ``metadata.labels["kueue.x-k8s.io/queue-name"]``: LocalQueue del tenant (Kueue gestiona ``spec.suspend``).
- ``metadata.labels["kueue.x-k8s.io/priority-class"]``: WorkloadPriorityClass (ordena la cola sin tocar la prioridad del pod).
- ``spec.suspend: true``: nace suspendido; Kueue lo pone a ``false`` al admitir. Si Kueue no estuviera, no arrancaría
  nunca (falla cerrado). KubeRay rechaza ``suspend`` sin ``shutdownAfterJobFinishes: true``.
- ``spec.shutdownAfterJobFinishes: true``: obligatorio con Kueue (la cuota se libera al borrar el RayCluster).
- ``spec.ttlSecondsAfterFinished``: solo válido con ``shutdownAfterJobFinishes: true``.
- ``spec.backoffLimit: 0``: los reintentos los decide la plataforma según la clase de fallo, no KubeRay.
- nombre <= 47 caracteres (``MaxRayJobNameLength`` = 53 - 6 en KubeRay v1.8.0).
- Kueue: como mucho 18 PodSets por Workload -> como mucho 17 ``workerGroupSpecs`` (aquí siempre 1).
"""
from __future__ import annotations

import shlex
from dataclasses import dataclass

import yaml

from .spec import JobSpec
from .store import Job

MAX_RAYJOB_NAME = 47
PLATFORM_LABEL = "platform.ai-infra-study"


class _BlockDumper(yaml.SafeDumper):
    """Cadenas multilínea (runtimeEnvYAML) como bloque literal ``|``, legible en el manifiesto."""


_BlockDumper.add_representer(str, lambda d, s: d.represent_scalar(
    "tag:yaml.org,2002:str", s, style="|" if "\n" in s else None))


@dataclass(frozen=True)
class KubeRayRenderer:
    ray_version: str = "2.60.1"
    queue_name: str = "{tenant}-lq"          # LocalQueue de k8s/30-local-queues.yaml
    namespace: str = "{tenant}"              # un namespace por tenant
    head_cpu: str = "1"
    head_memory: str = "2Gi"
    ttl_seconds_after_finished: int = 300    # ilustrativo: margen para leer logs antes de borrar el clúster
    submitter_pod_template: dict | None = None   # spec.submitterPodTemplate (solo K8sJobMode); ver kwok_submitter()

    # ------------------------------------------------------------------ EJERCICIO 6
    def kueue_fields(self, spec: JobSpec) -> tuple[dict[str, str], dict]:
        """Devuelve ``(labels, campos_de_spec)`` que hacen que Kueue gestione el RayJob y que libere la cuota al acabar."""
        labels = {"kueue.x-k8s.io/queue-name": self.queue_name.format(tenant=spec.tenant),
                  "kueue.x-k8s.io/priority-class": spec.priority_class}
        fields = {"suspend": True, "shutdownAfterJobFinishes": True,
                  "ttlSecondsAfterFinished": self.ttl_seconds_after_finished, "backoffLimit": 0}
        return labels, fields

    # ------------------------------------------------------------------ resto
    def render_spec(self, spec: JobSpec, job_id: str, attempt: int = 1) -> dict:
        if spec.framework != "ray":
            raise ValueError("framework=torch se traduce a TrainJob/JobSet (Kubeflow Trainer), fuera de este lab")
        name = f"{spec.name}-{job_id}"
        if len(name) > MAX_RAYJOB_NAME:
            raise ValueError(f"nombre {name!r} > {MAX_RAYJOB_NAME} caracteres (límite de KubeRay)")
        kueue_labels, kueue_spec = self.kueue_fields(spec)
        worker_limits = {"cpu": f"{spec.cpu:g}", "memory": spec.memory}
        if spec.gpus_per_worker:
            worker_limits["nvidia.com/gpu"] = str(spec.gpus_per_worker)   # las GPUs van en limits
        env = {**spec.env, "MLP_JOB_ID": job_id, "MLP_ATTEMPT": str(attempt)}
        if spec.checkpoint_dir:
            env["CHECKPOINT_DIR"] = spec.checkpoint_dir
        return {
            "apiVersion": "ray.io/v1",
            "kind": "RayJob",
            "metadata": {
                "name": name,
                "namespace": self.namespace.format(tenant=spec.tenant),
                "labels": {**kueue_labels, f"{PLATFORM_LABEL}/tenant": spec.tenant,
                           f"{PLATFORM_LABEL}/job-id": job_id, f"{PLATFORM_LABEL}/attempt": str(attempt)},
            },
            "spec": {
                "entrypoint": shlex.join(spec.entrypoint),
                **kueue_spec,
                "submissionMode": "K8sJobMode",
                **({"submitterPodTemplate": self.submitter_pod_template} if self.submitter_pod_template else {}),
                "runtimeEnvYAML": yaml.safe_dump({"env_vars": env}, sort_keys=True),
                "rayClusterSpec": {
                    "rayVersion": self.ray_version,
                    "headGroupSpec": {
                        "rayStartParams": {},
                        "template": {"spec": {"containers": [{
                            "name": "ray-head", "image": spec.image,
                            "resources": {"requests": {"cpu": self.head_cpu, "memory": self.head_memory},
                                          "limits": {"cpu": self.head_cpu, "memory": self.head_memory}}}]}},
                    },
                    "workerGroupSpecs": [{
                        "groupName": "workers",
                        "replicas": spec.num_workers, "minReplicas": spec.num_workers, "maxReplicas": spec.num_workers,
                        "rayStartParams": {},
                        "template": {"spec": {"containers": [{
                            "name": "ray-worker", "image": spec.image,
                            "resources": {"requests": {"cpu": f"{spec.cpu:g}", "memory": spec.memory},
                                          "limits": worker_limits}}]}},
                    }],
                },
            },
        }

    @staticmethod
    def kwok_submitter(ray_version: str = "2.60.1") -> dict:
        """Submitter en un nodo KWOK del lab b5_4: allí nada se ejecuta ni se descarga (la imagen de Ray ocupa ~0,9 GB
        comprimida y Docker Desktop la guardaría en C:). Solo para observar la admisión de Kueue en kind."""
        return {"spec": {
            "restartPolicy": "Never",
            "nodeSelector": {"type": "kwok"},
            "tolerations": [{"key": "kwok.x-k8s.io/node", "operator": "Exists", "effect": "NoSchedule"},
                            {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}],
            "containers": [{"name": "ray-job-submitter", "image": f"rayproject/ray:{ray_version}",
                            "resources": {"requests": {"cpu": "500m", "memory": "512Mi"}}}]}}

    def render(self, job: Job) -> dict:
        return self.render_spec(job.spec, job.id, job.attempt)

    def to_yaml(self, manifest: dict) -> str:
        return yaml.dump(manifest, Dumper=_BlockDumper, sort_keys=False, default_flow_style=False)
