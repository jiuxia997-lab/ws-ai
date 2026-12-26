"""Read-only verification of frozen inputs and isolated workers."""
import hashlib
import json
from pathlib import Path

BASE = Path(r"D:\temp\ws-d11-native-9bfda18")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    frozen = json.loads((BASE / "r133/before.json").read_text("utf-8-sig"))
    bad = [k for k, v in frozen.items() if digest(BASE / k) != v.lower()]
    assert len(frozen) == 85 and not bad, bad
    result = {"protected": len(frozen), "manifest": digest(BASE / "r133/before.json")}
    for name in ("r128", "r138", "r155"):
        files = list((BASE / name).rglob("WsTrainPlugin.dll"))
        assert files
        result[name] = {str(f.relative_to(BASE)): digest(f) for f in files}
    assert result["r155"][r"r155\release\WsTrainPlugin.dll"] == "26e20a5f91b429294dc9d66b52afaf52a46d11133f86c6a9a5b87d7ca5cb195e"
    assert digest(BASE / "r171/decoupled_heads/r171c_v3_H_yn_all3.pt") == "c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86"
    return result


if __name__ == "__main__":
    data = verify()
    baseline = BASE / "r174/protected-start.json"
    if baseline.exists():
        assert json.loads(baseline.read_text()) == data
    else:
        with baseline.open("x") as out:
            json.dump(data, out, indent=2)
    print("85/85", digest(baseline))
