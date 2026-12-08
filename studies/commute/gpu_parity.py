"""Matched-noise actor inference parity and host-to-host batched throughput."""

import copy
import importlib.util
import json
import time
from pathlib import Path

import torch

root = Path.cwd()
spec = importlib.util.spec_from_file_location(
    "pilot_actor", root / "source/src/plunger_bc/policy.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
checkpoint = root / "source/models/clearance-right90-plain.pt"
payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
cpu = module.DiffusionPolicy(**payload["actor_config"]).eval()
cpu.load_state_dict(payload["actor"])
gpu = copy.deepcopy(cpu).cuda()
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(36019)
rows = []
with torch.no_grad():
    for n in (64, 256, 1024):
        obs = torch.randn(n, cpu.obs_dim)
        start = torch.randn(n, cpu.start_dim)
        noise = torch.randn(cpu.denoise + 1, n, cpu.dim)

        def infer(model, obs=obs, start=start, noise=noise, n=n):
            enc = model.encode(obs, start)
            draws = noise.to(model.device)
            x = draws[0]
            for k in reversed(range(model.denoise)):
                step = torch.full((n,), k, device=model.device, dtype=torch.long)
                x = model.reverse_mean(enc, x, step) + model.std[k] * draws[model.denoise - k]
            return x.clamp(-1, 1).cpu()

        a, b = infer(cpu), infer(gpu)
        torch.testing.assert_close(a, b, rtol=0.0003, atol=0.0003)
        timings = []
        for model in (cpu, gpu):
            begin = time.perf_counter()
            for _ in range(20):
                infer(model)
            timings.append((time.perf_counter() - begin) / 20)
        rows.append(
            dict(
                batch=n,
                max_abs=float((a - b).abs().max()),
                cpu_seconds=timings[0],
                gpu_seconds=timings[1],
            )
        )
report = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), rows=rows)
(root / "gpu-parity.json").write_text(json.dumps(report, indent=2) + "\n")
print(report)
