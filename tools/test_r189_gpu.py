"""Small synthetic edge cases. Use the R189 environment, no simulator jobs."""
import tempfile
import unittest
from pathlib import Path

import torch

from r189_gpu import CPU, CKPT, Runtime, arena, check, export_cpu, load


class DeviceTest(unittest.TestCase):
    def test_reject_cpu_amp(self):
        with self.assertRaises(ValueError):
            Runtime("cpu", "fp16")

    def test_exclusive_export(self):
        model, template = load(arena, CKPT, CPU)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new.pt"
            export_cpu(model, template, path)
            with self.assertRaises(FileExistsError):
                export_cpu(model, template, path)

    def test_synthetic_noncontiguous(self):
        # Include YES/NO and choose_other, absent from the historical search windows.
        categories = torch.tensor([[17, 18, 0], [15, 16, 0]])
        vectors = torch.zeros(2, 16)
        vectors[0, 0] = 1
        vectors[1] = -1
        x = dict(states=torch.zeros(2, 128), candidates=torch.zeros(2, 3, 240)[:, :, ::2],
                 categories=categories, card_ids=torch.zeros_like(categories),
                 yesno_v1=vectors, mask=categories != 0)
        configs = [CPU]
        if torch.cuda.is_available():
            configs.extend([Runtime("cuda"), Runtime("cuda", "fp16")])
            if torch.cuda.is_bf16_supported(including_emulation=False):
                configs.append(Runtime("cuda", "bf16"))
        for rt in configs:
            with self.subTest(runtime=rt):
                model, _ = load(arena, CKPT, rt)
                data = rt.move(x)
                data["candidates"] = torch.zeros(2, 3, 240, device=rt.device)[:, :, ::2]
                assert not data["candidates"].is_contiguous()
                with torch.no_grad(), rt.amp():
                    out = model.policy_distribution(**data)
                    actor = model.policy_distribution(**data, actor_only=True)
                self.assertIsNone(actor[-1])
                torch.testing.assert_close(out[0], actor[0], atol=0, rtol=0)
                check(out, data)
                self.assertTrue(torch.equal(out[0].exp()[:, 2], torch.zeros(2, device=rt.device)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
