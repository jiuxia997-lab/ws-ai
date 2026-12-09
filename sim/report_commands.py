"""Generate a machine-checked command-coverage appendix for ENGINE_REPORT.

* implemented commands: string literals compared against `cmd` in effects.py
  (`cmd == "X"` / `cmd in ("X", "Y")` / `cmd.startswith(...)` ignored)
* deck-used commands: first token of every effect line of the three training decks
* universe: `AutoActEffectLine` enum from the decompiled source
"""
from __future__ import annotations

import re
from pathlib import Path

SIM = Path(__file__).resolve().parent
ROOT = SIM.parents[1]

EFFECTS = (SIM / "effects.py").read_text(encoding="utf-8")
IMPL = set(re.findall(r'cmd == "([^"]+)"', EFFECTS))
for grp in re.findall(r'cmd in \(([^)]*)\)', EFFECTS):
    IMPL.update(re.findall(r'"([^"]+)"', grp))

ENUM = set()
enum_file = ROOT / ".tools" / "decompiled" / "AutoActEffectLine.cs"
if enum_file.exists():
    for line in enum_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*[,=]", line)
        if m:
            ENUM.add(m.group(1))

import sys
sys.path.insert(0, str(SIM))
import cards  # noqa: E402
import selfplay  # noqa: E402

DB = cards.CardDB(ROOT / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
DECKS = ["AI_Emilia Book", "AI_Mushoku", "AI_ShionAqua"]

used = {}
for d in DECKS:
    ids = selfplay.load_deck(d)
    for cid in ids:
        card = DB.get(cid)
        for b in card.blocks:
            for line in b.body:
                tok = line.strip().split()[0] if line.strip() else ""
                tok = tok.rstrip(":{}")
                if re.match(r"^[A-Za-z_]", tok):
                    used.setdefault(tok, set()).add(d)

used_cmds = sorted(used)
missing = [c for c in used_cmds if c not in IMPL]
impl_not_in_enum = sorted(c for c in IMPL if ENUM and c not in ENUM)
unimplemented_enum = sorted(c for c in ENUM if c not in IMPL)

lines = []
lines.append("# 命令覆盖清单（自动生成）\n")
lines.append(f"- 解释器实现命令：**{len(IMPL)}** 个")
lines.append(f"- 反编译枚举命令：**{len(ENUM)}** 个")
lines.append(f"- 三套训练卡组用到的命令：**{len(used_cmds)}** 个；未实现：**{len(missing)}** 个\n")
lines.append("## 三套训练卡组用到的命令\n")
for c in used_cmds:
    lines.append(f"- `{c}` — {', '.join(sorted(used[c]))}")
lines.append("\n## 未实现命令（枚举中存在、解释器未分派）\n")
for c in unimplemented_enum:
    lines.append(f"- `{c}`")
if impl_not_in_enum:
    lines.append("\n## 解释器分派但枚举中不存在（宏/兼容名）\n")
    for c in impl_not_in_enum:
        lines.append(f"- `{c}`")

out = SIM / "COMMAND_COVERAGE.md"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"implemented={len(IMPL)} enum={len(ENUM)} used={len(used_cmds)} missing={len(missing)}")
print("missing:", missing)
