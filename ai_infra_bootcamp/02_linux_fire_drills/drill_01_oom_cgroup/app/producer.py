"""Productor de tráfico normal (simula el upstream): 4 jobs/s en /var/spool/jobs. No forma parte de la avería."""
import json
import os
import time
import uuid

SPOOL = "/var/spool/jobs"
os.makedirs(SPOOL, exist_ok=True)
while True:
    job_id = uuid.uuid4().hex
    tmp = os.path.join(SPOOL, f".{job_id}.tmp")
    with open(tmp, "w") as f:
        json.dump({"id": job_id, "source": "upstream"}, f)
    os.rename(tmp, os.path.join(SPOOL, f"{time.time():.6f}-{job_id}.json"))
    time.sleep(0.25)
