"""DSL census: which effect commands do our decks actually use?

Reads:
  - AutoActEffectLine enum from the decompiled game source (full command vocabulary)
  - CardData.txt per card set (structure + effect blocks)
  - DefaultDecks/*.txt deck lists

Outputs a per-deck command frequency table and the minimal implementation set.

Usage:
  python trainer/sim/dsl_census.py --cards "<...>/StreamingAssets/Cards" \
      --decks "<...>/DefaultDecks" --deck "AI_Emilia Book" --deck "AI_ShionAqua" \
      --deck "AI_Mushoku" --out trainer/sim/dsl_census.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ENUM_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\d+", re.M)


def load_enum(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    names = ENUM_RE.findall(text)
    out = []
    for n in names:
        if n not in out:
            out.append(n)
    return out


STRUCT = {
    "Character", "Event", "Climax", "Name", "Image", "EndCard", "Color", "Level",
    "Cost", "Soul", "Power", "Combo", "Army", "DeckLimit", "Text", "EffectText",
    "Trait1", "Trait2", "Trait3", "Trigger", "Cont", "Auto", "Act", "Effect",
    "Backup", "Counter", "Tag", "TimesPerTurn", "Clone", "Copy", "Quick",
    "Requirement", "ActivationRequirement", "InMemory", "Alarm", "InWaitingRoom",
    "InHand", "AINote", "EffectNote", "Slow", "ConditionalTrigger", "Act_Backup",
    "HandAction", "Instant", "InLevel", "JPName", "CustomTriggerIcon",
    "CustomTriggerEffect", "CustomTriggerImage", "CustomTriggerSoul",
    "SharedDeckLimit", "ActivationRequirement_Other", "Series", "SetName",
    "Prefix", "If", "Else", "IfTarget", "IfOther", "EndIf", "Repeat", "EndRepeat",
}


def parse_carddata(path: Path, vocab: set[str]) -> dict[str, Counter]:
    """card id -> Counter(command -> count)."""
    cards: dict[str, Counter] = {}
    cur: str | None = None
    depth = 0
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return cards
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        head = line.split(None, 1)[0]
        if head in ("Character:", "Event:", "Climax:"):
            # e.g. "Character: RZ/S55-E061 名前 ..."
            parts = line.split(":", 1)[1].strip().split()
            cur = parts[0] if parts else None
            if cur:
                cards.setdefault(cur, Counter())
            depth = 0
            continue
        if line == "EndCard":
            cur = None
            depth = 0
            continue
        if cur is None:
            continue
        # track braces to know if we're inside an effect block
        if line.endswith("{"):
            depth += 1
            continue
        if line == "}":
            depth = max(0, depth - 1)
            continue
        if depth > 0:
            tok = head if head.isalpha() else ""
            if tok and tok in vocab and tok not in STRUCT:
                cards[cur][tok] += 1
    return cards


def build_series_index(cards_root: Path, vocab: set[str]) -> dict[str, dict[str, dict[str, Counter]]]:
    """prefix -> series -> set -> {card: Counter}."""
    idx: dict[str, dict[str, dict[str, dict[str, Counter]]]] = {}
    for series_dir in sorted(p for p in cards_root.iterdir() if p.is_dir()):
        datas: list[tuple[str, Path]] = []
        flat = series_dir / "CardData.txt"
        if flat.exists():
            datas.append((series_dir.name, flat))
        for set_dir in sorted(p for p in series_dir.iterdir() if p.is_dir()):
            f = set_dir / "CardData.txt"
            if f.exists():
                datas.append((set_dir.name, f))
        for setname, f in datas:
            cards = parse_carddata(f, vocab)
            for cid, cnt in cards.items():
                prefix = cid.split("/", 1)[0].upper() if "/" in cid else "?"
                idx.setdefault(prefix, {}).setdefault(series_dir.name, {}).setdefault(setname, {})[cid] = cnt
    return idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", required=True)
    ap.add_argument("--decks", required=True)
    ap.add_argument("--deck", action="append", default=[])
    ap.add_argument("--enum", default=".tools/decompiled/AutoActEffectLine.cs")
    ap.add_argument("--out", default="trainer/sim/dsl_census.json")
    args = ap.parse_args()

    vocab_list = load_enum(Path(args.enum))
    vocab = set(vocab_list)
    print(f"command vocabulary: {len(vocab)}")

    cards_root = Path(args.cards)
    decks_dir = Path(args.decks)
    idx = build_series_index(cards_root, vocab)
    print(f"series prefixes: {len(idx)}")

    report: dict = {"vocabulary": len(vocab), "decks": {}}
    overall: Counter = Counter()
    overall_used_cards: set[str] = set()
    for deck_name in args.deck:
        dpath = decks_dir / f"{deck_name}.txt"
        if not dpath.exists():
            print(f"!! deck missing: {dpath}")
            continue
        ids = [ln.strip() for ln in dpath.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        counts: Counter = Counter()
        missing: list[str] = []
        sets_used: set[str] = set()
        for cid in ids:
            prefix = cid.split("/", 1)[0] if "/" in cid else "?"
            cands = [cid, cid.rstrip("SfR"), cid.upper(), cid.rstrip("SfR").upper()]
            hit = None
            for c in cands:
                for series, sets in idx.get(prefix.upper(), {}).items():
                    for setname, cards in sets.items():
                        match = None
                        for key, cnt in cards.items():
                            if key.upper() == c:
                                match = cnt
                                break
                        if match is not None:
                            hit = match
                            sets_used.add(f"{series}/{setname}")
                            break
                    if hit is not None:
                        break
                if hit is not None:
                    break
            if hit is None:
                missing.append(cid)
            else:
                counts.update(hit)
        overall.update(counts)
        overall_used_cards.update(ids)
        report["decks"][deck_name] = {
            "cards": len(ids),
            "sets": sorted(sets_used),
            "commands": dict(counts.most_common()),
            "distinct_commands": len(counts),
            "missing_cards": missing,
        }
        print(f"\n== {deck_name}: {len(ids)} cards, {len(counts)} distinct commands, missing={len(missing)}")
        for cmd, n in counts.most_common(20):
            print(f"   {cmd:32s} {n}")

    report["union"] = {
        "decks": args.deck,
        "distinct_commands": len(overall),
        "commands": dict(overall.most_common()),
        "cards_considered": len(overall_used_cards),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nunion of decks: {len(overall)} distinct commands -> {out}")


if __name__ == "__main__":
    main()
