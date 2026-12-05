"""Register transfer slots and scoring protocol before collecting any output."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from panel_transfer import raw_json
from run_transfer import HERE,BASE,ROOT,MODEL,REGISTRY,digest

SEED=178364
SOURCES=(HERE/"panel.jsonl",HERE/"manifest.json",HERE/"panel_transfer.py",HERE/"run_transfer.py",HERE/"freeze_protocol.py",
         BASE/"selection.py",BASE/"panel.py",BASE/"run.py",ROOT/"experiments/impact_04_question_blocks/select_context.py",
         ROOT/"experiments/family_validation/flops.py",ROOT/"experiments/pruning_round2/tasks/family.py",ROOT/"experiments/pruning_round2/h3/retrieval.py")
PANEL_SHA="66e83d666de8ba27709339f25afacc6ec774aaa64b6870e2dc791c518784c6cf"


def balance(rows,rng):
    # Randomize within fixed equal-sized folds, then retain the assignment that
    # minimizes imbalance in source types and prompt lengths. Never inspect outputs.
    task=rows[0]["task"]
    def strata(row):
        m=row["metadata"]
        return (m["agency"],m["length_stratum"]) if task=="multi_news" else (m["route_category"],m["subtype"])
    total=Counter(strata(v) for v in rows);best=None
    for _ in range(6000):
        tmp=rows.copy();rng.shuffle(tmp);folds=[tmp[i::4] for i in range(4)]
        delta=sum(sum(abs(4*n-total[k]) for k,n in ((k,sum(strata(r)==k for r in f)) for k in total)) for f in folds)
        loads=[sum(r["metadata"]["native_source_tokens"] for r in f) for f in folds]
        objective=(delta,max(loads)-min(loads))
        if best is None or objective<best[0]:best=objective,folds
    return best[1]


def freeze():
    if any((HERE/"raw").rglob("*.jsonl")):raise RuntimeError("Transfer outcomes exist; registration is closed")
    if digest(HERE/"panel.jsonl")!=PANEL_SHA:raise RuntimeError("Unexpected frozen input file")
    rows=list(map(json.loads,(HERE/"panel.jsonl").read_bytes().splitlines()));rng=random.Random(SEED)
    bytask={t:balance([r for r in rows if r["task"]==t],rng) for t in ("extraction","multi_news")}
    folds=[]
    for i in range(4):
        entries={}
        for task,groups in bytask.items():
            group=groups[i].copy();rng.shuffle(group)
            orders=[["full","task_half"],["task_half","full"]]*3;rng.shuffle(orders)
            entries[task]=[dict(id=r["id"],arms=a) for r,a in zip(group,orders)]
        seq=[r for pair in zip(entries["extraction"],entries["multi_news"]) for r in pair]
        folds.append(dict(fold=i,pairs=seq,source_tokens=sum(r["metadata"]["native_source_tokens"] for groups in bytask.values() for r in groups[i])))
    meta=json.loads((ROOT/f"results/model_manifest/{MODEL}.json").read_bytes())
    ref=dict(design="Independent transfer confirmation. All 24 original GovReport and all 24 MBTA cases; within-source paired full vs task_half. No post-selection of examples or budgets.",
        model=dict(name=MODEL,checkpoint=meta["model"],revision=meta["sha"],precision="BF16",parallelism=1),
        inputs="Full frozen publication text and protected instructions. Neither reference nor answer metadata enters selection.",
        primary=dict(extraction="Exact, order-insensitive, case-sensitive JSON record set with three string fields. Duplicate fields/rows and missing or additional records score zero.",
                     multi_news="Brief executive summary of at most 180 words, scored against full-length official GAO or CRS reference, ROUGE-L F v1.0.1 on the complete generated response. No cross-task score averaging."),
        secondary="Complete record F1, executive-summary word-limit compliance, generated token count, cap hits, paired elapsed wall time, TTFT, peak allocated/reserved GPU bytes, full-prefix matrix FLOPs.",
        timing="Single request at a time; greedy natural EOS; no KV cache; entire growing prefix recomputed. Same dense engine, warmups, selection and FLOP calculation as primary run. Paired arm order fixed and balanced within fold/task. Stop at output cap 384 for GTFS, 256 for brief GovReport executive summaries (180 words or fewer). Score after timing.",
        output_limits={"extraction":384,"multi_news":256},seed=SEED,folds=folds,
        file_hashes={p.relative_to(ROOT).as_posix():digest(p) for p in SOURCES})
    if REGISTRY.exists():
        if json.loads(REGISTRY.read_bytes())!=ref:raise RuntimeError("Registration exists and conflicts with this protocol")
    else:raw_json(REGISTRY,ref)
    print("Registered",digest(REGISTRY),[f["source_tokens"] for f in folds])
if __name__=="__main__":freeze()
