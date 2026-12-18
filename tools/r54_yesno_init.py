"""Initialize two existing category biases from pinned R53 teacher evidence, without PPO."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import torch

import r47_c4_collect as collect
from training_gate import require, digest

M3 = "cba73d8c10a6ef7578dcadaf3e35d1f9ff899ac38a9d40c8361db8ccf58154ae"
TEACHER_AUDIT = "ecf890ad0011917089f728f5d4405534a581267c6af0a287a477b1a6818def58"


def checked(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, "source checksum mismatch")
    return json.loads(data)


def teacher_prior(folder):
    audit = checked(folder / "audit/independent_audit_manifest.json", TEACHER_AUDIT)
    require(audit["admitted"] is True and audit["replay_verified"] is True
            and audit["model_yesno"] is False and audit["checkpoint_sha256"] == M3, "teacher audit")
    manifest = checked(folder / "data/manifest.json", audit["manifest_sha256"])
    # Give each game equal weight. One pseudocount per answer avoids a deterministic policy.
    episodes, accepted, count = [], 0, 0
    for entry in manifest["episodes"]:
        rec = checked(folder / "data" / entry["raw_path"], entry["raw_sha256"])
        seal = rec.pop("seal")
        require(digest(rec) == seal and rec["job"]["policy"] == M3 and rec["terminated"]
                and rec["layered_v2"]["admitted"], "teacher episode")
        answers = []
        for row in rec["rows"]:
            if row["seat"] == rec["job"]["seat"] and row["t"] == "yesno":
                require(row["source"] == "aux_teacher" and row["receipt"] is True
                        and type(row["answer"]) is bool and row["seq"] not in rec["actor_rows"],
                        "teacher identity")
                answers.append(row["answer"])
        if answers:
            episodes.append(sum(answers) / len(answers))
            count += len(answers)
            accepted += sum(answers)
    require(len(episodes) > 0, "empty teacher sample")
    return dict(games=len(episodes), accepted=accepted, prompts=count,
                prior=(1 + sum(episodes)) / (2 + len(episodes)))


def initialize(parent, folder, output):
    require(collect.sha256_file(parent) == M3, "wrong M3")
    meta = teacher_prior(folder)
    base = collect.arena.load_checkpoint(parent)
    payload = {k: base[k] for k in ("arena_version", "decision_protocol_version", "action_encoding_version",
                                   "feature_schema_version", "policy_arch_version", "independent_critic_encoder",
                                   "deck_signature", "deck_pool", "card_vocab")}
    weights = dict(base["model"])
    key = "category_head.bias"
    bias = weights[key] = weights[key].clone()
    a, d = (collect.arena.CATEGORY_INDEX["yesno_" + name] for name in ("accept", "decline"))
    offset = math.log(meta["prior"] / (1 - meta["prior"])) / 2
    bias[a], bias[d] = offset, -offset
    meta.update(git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                teacher_audit_sha256=TEACHER_AUDIT, source_checkpoint_sha256=M3,
                source_update_index=base["ppo_checkpoint_metadata"]["update_index"])
    payload.update(model=weights, yesno_init=meta, is_production_checkpoint=False)
    with output.open("xb") as f:
        torch.save(payload, f)
    model, _ = collect.c2e.strict_load_model(output, base["deck_signature"])
    for k, tensor in model.state_dict().items():
        if k == key:
            require(set(torch.where(tensor != base["model"][k])[0].tolist()) == {a, d}, "bias difference")
        else:
            require(torch.equal(tensor, base["model"][k]), "unexpected weight change")
    require(collect.sha256_file(parent) == M3, "parent changed")
    return dict(**meta, checkpoint_sha256=collect.sha256_file(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("parent", "folder", "output"):
        parser.add_argument(name, type=Path)
    print(json.dumps(initialize(**vars(parser.parse_args())), indent=2))
