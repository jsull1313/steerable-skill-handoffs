"""Low-cost OSCAR status, using atomic experiment receipts."""
import json
import os
from pathlib import Path
from datetime import datetime, timezone

root=Path(os.environ["PLUNGER_RUN"])
def read(p):return json.loads(p.read_text())
r={}
for p in sorted((root/"fits").glob("*/progress.json")):
    width=int(p.parent.name.rsplit("-w",1)[-1])
    o=read(p)
    r.setdefault(width,[]).append(o["updates"])
print("UTC",datetime.now(timezone.utc).isoformat(timespec="seconds"))
for w,v in sorted(r.items()):
    print(f"width {w:4d}: {len(v):2d} started, {sum(x==1000000 for x in v):2d} at one million, updates {min(v):,}–{max(v):,}")
print(f"Total optimizer updates recorded: {sum(map(sum,r.values())):,} / 100,000,000")
print("Published checkpoints:",sum(1 for _ in (root/"fits").glob("*/u*.json")),"/ 3000")
n=sum(1 for _ in (root/"evaluation").glob("*/u*.json"))
print(f"Completed checkpoint evaluations: {n:,} / 3,000 ({n*122880:,} rollouts)")
print("Final verification:",(root/"results/complete.json").is_file())
