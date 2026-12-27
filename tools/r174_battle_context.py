"""Public binding only. Neither future events nor hidden zones are inputs."""
from r174_ledger import require


def bind(frame):
    e = frame["sync"]["effect"]
    b = e.get("battle")
    require(b and type(b["attack_id"]) is int and b["attack_id"] > 0 and
            b["attack_type"] == "FrontalAttack" and b["turn"] == frame["turn"] and
            b["phase"] == frame["phase"] == "Attack" and frame["arena"]["ownTurn"] == 0
            and b["effect_parent"] == e["parent"], "battle lifecycle")
    for name, side in (("attacker", "op"), ("defender", "me"), ("effect_source", "me")):
        ref = b[name]
        view = frame[side]
        i = ref["slot"]
        require(type(i) is int and 0 <= i < 5 and type(ref["uid"]) is int
                and ref["seat"] == (frame["p"] if side == "me" else 3-frame["p"])
                and view["stage_uids"].count(ref["uid"]) == 1
                and view["stage_uids"][i] == ref["uid"] and view["stage"][i] == ref["template"],
                "battle participant")
    require(b["defender"]["uid"] == e["defender"] != e["uid"]
            and b["effect_source"]["uid"] == e["uid"]
            and b["effect_source"]["template"] == e["source"], "battle target")
    return b["attacker"]["slot"]


def verify_journal(rows, log):
    import json
    active = confirmed = None
    previous = 0
    bindings = []
    for line in log.splitlines():
        if " BATTLE_OPEN " in line:
            active_new = json.loads(line.split(" BATTLE_OPEN ")[1])
            require(active is None and active_new["attack_id"] == previous+1, "attack order")
            active = active_new
            previous += 1
        elif " BATTLE_CONFIRM " in line:
            confirmed = json.loads(line.split(" BATTLE_CONFIRM ")[1])
            require(confirmed == active, "attack declaration")
        elif " BATTLE_BIND " in line:
            item = json.loads(line.split(" BATTLE_BIND ")[1])
            require(confirmed and all(item[k] == confirmed[k] for k in ("attack_id","turn","phase","attack_type"))
                    and all(item[side][k] == confirmed[side][k] for side in ("attacker","defender")
                            for k in ("seat","uid","template")), "attack binding")
            bindings.append(item)
        elif " BATTLE_CLOSE " in line:
            require(active and int(line.split(" BATTLE_CLOSE ")[1]) == previous, "attack close")
            active = confirmed = None
    expected = []
    for f in rows:
        if f["event"] == "decision":
            e = f["sync"]["effect"] or {}
            if "defender" in e:
                bind(f)
                expected.append(e["battle"])
    require(expected == bindings, "attack journal")
    return len(bindings)
