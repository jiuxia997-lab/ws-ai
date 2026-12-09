import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import torch  # noqa: E402
import rl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="src", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

net, sd, cd = rl.load_net(args.src)
torch.save({"state_dict": net.state_dict(), "state_dim": sd, "card_dim": cd},
           Path("trainer/models") / Path(args.out).name)
print(f"exported {args.out} state_dim={sd} card_dim={cd}")
