"""Explicit device selection for isolated Arena experiments. No global backend changes."""
from dataclasses import dataclass
from pathlib import Path
import subprocess

import torch


@dataclass(frozen=True)
class Runtime:
    device: str = "cpu"
    precision: str = "fp32"

    def __post_init__(self):
        if self.device not in ("cpu", "cuda") or self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError(self)
        if self.device == "cpu" and self.precision != "fp32":
            raise ValueError("CPU reference requires fp32")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        if self.precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("native bf16 unavailable")

    def amp(self):
        return torch.autocast(self.device, dtype=getattr(torch, {
            "fp16": "float16", "bf16": "bfloat16", "fp32": "float32"
        }[self.precision]), enabled=self.precision != "fp32")

    def scaler(self):
        return torch.amp.GradScaler(self.device, enabled=self.precision == "fp16", init_scale=128)

    def sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def move(self, batch):
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}


def _residual_dtype(module, inputs, output):
    # ArenaNetV3 assigns adapter output into zeros_like(fused) via boolean indexing.
    return output.to(inputs[0].dtype)


def _fp32_logits(module, inputs, output):
    return output.float()


def prepare(model, runtime):
    """Apply to a fresh replica before using autocast. No state_dict changes."""
    if runtime.precision != "fp32":
        for adapter in model.group_adapters:
            adapter.register_forward_hook(_residual_dtype)
        model.category_head.register_forward_hook(_fp32_logits)
    return model.to(runtime.device)


def load(arena, path, runtime):
    data = arena.load_checkpoint(path)
    model = arena.build_model_from_checkpoint(data).eval()
    return prepare(model, runtime), data


def export_cpu(model, template, path):
    """Export weights only using the same architecture metadata. Never overwrite."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("nonfinite weights")
    with Path(path).open("xb") as f:
        torch.save(dict(template, model=state), f)


def health():
    rt = Runtime("cuda")
    device = torch.cuda.get_device_properties(0)
    info = dict(torch=str(torch.__version__), cuda=torch.version.cuda, available=torch.cuda.is_available(),
                cudnn=torch.backends.cudnn.version(), name=device.name, total=device.total_memory,
                native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
                driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                "--format=csv,noheader"], text=True).strip())
    torch.manual_seed(189)
    x = torch.randn(64, 32)
    y = x.cuda()
    assert torch.equal(y.cpu(), x)
    torch.manual_seed(189)
    z = torch.randn(32, 8, device="cuda")
    torch.manual_seed(189)
    assert torch.equal(z, torch.randn_like(z))
    before = torch.cuda.memory_allocated()
    buf = torch.ones(1024**2, device="cuda")
    during = torch.cuda.memory_allocated()
    del buf
    rt.sync()
    after = torch.cuda.memory_allocated()
    assert during > before and after == before
    info["allocation_bytes"] = [before, during, after]
    for precision in ["fp32", "fp16"] + (["bf16"] if info["native_bf16"] else []):
        config = Runtime("cuda", precision)
        scale = config.scaler()
        w = torch.nn.Parameter(z.clone())
        opt = torch.optim.AdamW([w])
        with config.amp():
            out = y @ w
            loss = out.float().square().mean()
        assert torch.isfinite(loss)
        scale.scale(loss).backward()
        scale.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_([w], 1., error_if_nonfinite=True)
        scale.step(opt)
        scale.update()
        assert not torch.equal(w, z) and torch.isfinite(w).all()
        info[precision] = dict(dtype=str(out.dtype), loss=loss.item(), grad_norm=norm.item())
    return info


if __name__ == "__main__":
    print(health())
