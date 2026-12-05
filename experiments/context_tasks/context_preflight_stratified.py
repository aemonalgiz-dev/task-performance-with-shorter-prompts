"""Tokenize every planned full prompt exactly as the runner does, on CPU."""
from collections import Counter
import hashlib,json
from pathlib import Path
from transformers import AutoTokenizer
from panel import LIMITS,raw_json
from selection import prepare

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
models=("GLM-4-32B-0414","Mistral-Small-24B-Instruct-2501","Olmo-3.1-32B-Instruct","Qwen2.5-72B-Instruct")
raw=(HERE/"panel.jsonl").read_bytes();rows=list(map(json.loads,raw.splitlines()))
out=dict(panel_sha256=hashlib.sha256(raw).hexdigest(),selector_sha256=hashlib.sha256((HERE/"selection.py").read_bytes()).hexdigest(),
         rule="Check full prompt including native single-user generation wrapper plus the entire allowed output cap. First 32/task on GLM, Mistral and OLMo; task indices below 32 with ordinal modulo four equal to 1 or 2 on the 72B checkpoint.",
         models={},exceeded=[])
for name in models:
    meta=json.loads((ROOT/f"results/model_manifest/{name}.json").read_text())
    cfg=json.loads((Path(meta["path"])/"config.json").read_text())
    opts={"fix_mistral_regex":True} if name.startswith("Mistral-Small") else {}
    tok=AutoTokenizer.from_pretrained(meta["path"],local_files_only=True,**opts)
    n=int(cfg["max_position_embeddings"])
    bucket=[];counts=Counter()
    for row in rows:
        task=row["task"];i=counts[task];counts[task]+=1
        if i>=32 or (name.startswith("Qwen") and i%4 not in (1,2)):continue
        ids,_=prepare(tok,row,"full")
        total=len(ids)+LIMITS[task]
        r=dict(id=row["id"],task=task,task_index=i,prompt_tokens=len(ids),max_output_tokens=LIMITS[task],
               total_budget=total,remaining_context=n-total)
        bucket.append(r)
        if total>n:
            out["exceeded"].append(dict(model=name,**r));print("EXCEEDS",name,r,flush=True)
    highest=max(bucket,key=lambda x:x["total_budget"])
    out["models"][name]=dict(revision=meta["sha"],context_limit=n,rows_checked=len(bucket),maximum=highest,
                             max_by_task={t:max(r["total_budget"] for r in bucket if r["task"]==t) for t in counts},rows=bucket)
    raw_json(HERE/"context_preflight_stratified.json",out)
    print(name,len(bucket),n,highest["total_budget"],highest["id"],flush=True)
assert sum(v["rows_checked"] for v in out["models"].values())==448
