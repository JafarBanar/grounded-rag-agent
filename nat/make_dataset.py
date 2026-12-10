"""Write the NAT eval dataset (JSON) from the repo's question YAML, so both evaluations use the same questions."""
import json, sys
from pathlib import Path
import yaml

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
qs = yaml.safe_load(src.read_text(encoding="utf-8"))["questions"]
rows = [{"id": q["id"], "type": q["type"], "question": q["q"],
         "answer": "NOT FOUND" if q["type"] in ("out", "attack") else "; ".join(" or ".join(g) for g in q["gold"]),
         "gold": q.get("gold", [])} for q in qs]
dst.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"{len(rows)} questions -> {dst}")
