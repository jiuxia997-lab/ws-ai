import re

p = "features.py"
s = open(p, encoding="utf-8").read()
m = re.search(r"TYPE_LIST = \[(.*?)\]", s, re.S)
items = [x.strip().strip('",') for x in m.group(1).split("\n") if x.strip()]
assert "attack" in items
items = [x for x in items if x != "attack"] + ["attack"]
new = "TYPE_LIST = [\n" + "".join(f'    "{x}",\n' for x in items) + "]"
s = s[: m.start()] + new + s[m.end():]
s = s.replace('    "climax",\n}', '    "climax",\n    "attack",\n}')
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("done")
