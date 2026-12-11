#!/usr/bin/env python3
"""Cost the Gate D bridge on synthetic shapes; this does not score or fit experimental data."""
import argparse
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseye.cache import write_json
from mindseye.models.reconstruction_first import ReconstructionFirstReadout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    b = args.batch_size
    torch.manual_seed(13)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = ReconstructionFirstReadout(out_dim=1024, d_model=256, n_layers=2).cuda().eval()
    x = torch.randn(b, 19, 2, 768, device="cuda")
    y = torch.randn(b, 1024, 16, 16, device="cuda")
    results = {}
    for mode in ("fp32", "bf16"):
        torch.cuda.reset_peak_memory_stats()
        for i in range(7):
            if i == 2:
                torch.cuda.synchronize()
                start = time.monotonic()
            model.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=mode=="bf16"):
                pred = model.predict_delta(x)
            loss, _, _ = model.regression(pred, y)
            loss.backward()
        torch.cuda.synchronize()
        dt = (time.monotonic()-start)/5
        grad = torch.cat([p.grad.detach().flatten() for p in model.parameters()])
        if not torch.isfinite(grad).all():
            raise ValueError(f"{mode}: nonfinite bridge gradient")
        if mode == "fp32":
            ref = grad.clone()
        results[mode] = dict(seconds_per_batch=dt, examples_per_s=b/dt,
                             gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                             loss=float(loss.detach()), gradient_relative_l2=float((grad-ref).norm()/ref.norm()))
    report = dict(gpu=torch.cuda.get_device_name(), batch=b, trainable=sum(p.numel() for p in model.parameters()),
                  modes=results, scope="synthetic stationary FP32 inputs, eval-mode forward+backward only; excludes optimizer, evaluation, I/O")
    write_json(args.out, report)
    print(report)


if __name__ == "__main__":
    main()
