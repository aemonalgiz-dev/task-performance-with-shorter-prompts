"""Freeze 96 new target questions without consulting labels, outputs or test scores."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import unicodedata
import zipfile

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE))
from panel import REV,from_longbench,raw_json,digest
from selection import prepare

MODELS=("Mistral-Small-24B-Instruct-2501","Olmo-3.1-32B-Instruct","GLM-4-32B-0414","Qwen2.5-72B-Instruct")
SEED="new-target-trec-confirm-20261201-v1"


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def normalized(q):
    q=re.sub(r"^\s*question\s*:\s*","",q,flags=re.I)
    q=re.split(r"\n\s*type\s*:",q,flags=re.I,maxsplit=1)[0]
    q=unicodedata.normalize("NFKC",q).casefold()
    return " ".join(re.findall(r"[^\W_]+",q,flags=re.UNICODE))


def freeze():
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    if any((HERE/"raw").rglob("*.jsonl")):raise RuntimeError("Cannot rebuild after generation")
    primary=[r for r in map(json.loads,(BASE/"panel.jsonl").read_bytes().splitlines()) if r["task"]=="trec"]
    earlier=[r for r in map(json.loads,(ROOT/"experiments/pruning_round2/tasks/panel.jsonl").read_bytes().splitlines()) if r["task"]=="trec"]
    excluded=primary[:32]+earlier;assert len(excluded)==64 and len({r["id"] for r in excluded})==64
    ids={r["id"] for r in excluded};contexts={digest(r["context"]) for r in excluded}
    questions={normalized(r["query"]) for r in excluded};future={r["id"] for r in primary[32:]}
    zpath=Path(hf_hub_download("zai-org/LongBench","data.zip",repo_type="dataset",revision=REV,local_files_only=True))
    source_hash=sha(zpath);assert source_hash==json.loads((BASE/"manifest.json").read_bytes())["archive_sha256"]
    with zipfile.ZipFile(zpath) as z: raw=z.read("data/trec.jsonl")
    data=sorted(map(json.loads,raw.splitlines()),key=lambda v:digest(SEED+"/"+v["_id"]))
    models={}
    for name in MODELS:
        meta=json.loads((ROOT/f"results/model_manifest/{name}.json").read_bytes());p=Path(meta["path"])
        cfg=json.loads((p/"config.json").read_bytes())
        opts={"fix_mistral_regex":True} if name.startswith("Mistral") else {}
        tok=AutoTokenizer.from_pretrained(p,local_files_only=True,**opts)
        models[name]=(meta["model"],meta["sha"],cfg["max_position_embeddings"],tok)
    unused=set(future);kept=[];reasons=Counter();natives={k:[] for k in MODELS}
    for v in data:
        cid=v["_id"];q=normalized(v["input"]);ctx=digest(v["context"])
        if cid in ids:reasons["existing_id"]+=1;continue
        if ctx in contexts:reasons["existing_source"]+=1;continue
        if q in questions:reasons["existing_normalized_target"]+=1;continue
        if not q:raise ValueError("empty target")
        # The inclusion decisions above and below depend only on target/prompt text.
        blind={"id":cid,"task":"trec","context":v["context"],"query":v["input"],
               "prefix":"Use the labeled examples to classify the final question. Return the question type exactly as it appears in the examples.\n\n",
               "suffix":"\n\n"+v["input"]}
        counts={name:len(prepare(t,blind,"full")[0]) for name,(_,_,_,t) in models.items()}
        if any(counts[k]+32>models[k][2] for k in MODELS):reasons["native_context_cap"]+=1;continue
        final=from_longbench(v);assert all(final[k]==x for k,x in blind.items())
        final["metadata"].update(normalized_target_sha256=digest(q),context_sha256=ctx,confirm_index=len(kept))
        kept.append(final);ids.add(cid);contexts.add(ctx);questions.add(q)
        for name,n in counts.items():natives[name].append(n)
        if len(kept)==96:break
    assert len(kept)==96
    payload=b"".join((json.dumps(r,ensure_ascii=True)+"\n").encode() for r in kept)
    (HERE/"panel.jsonl").write_bytes(payload)
    readme=dict(seed=SEED,archive_sha256=source_hash,source="zai-org/LongBench",revision=REV,source_member="data/trec.jsonl",
                member_sha256=hashlib.sha256(raw).hexdigest(),total_source_rows=len(data),
                prior_primary_ids=[r["id"] for r in primary[:32]],prior_pruning_ids=[r["id"] for r in earlier],
                excluded_target_hashes=sorted(digest(normalized(r["query"])) for r in excluded),
                excluded_context_hashes=sorted(digest(r["context"]) for r in excluded),
                sampled_unseen_primary_tail_ids=sorted(unused & {r["id"] for r in kept}),rejections_before_quota=dict(reasons),
                screen="Seeded SHA256 order of source ID; exclude exact past source, ID or Unicode-NFKC casefolded, punctuation/whitespace-normalized target. Within-panel uniqueness enforced. Include full prompt only if all four native tokenizers fit with 32 output tokens. Selection never uses gold label, previous model scores or group balance.",
                panel_sha256=hashlib.sha256(payload).hexdigest(),
                tokenizer_checks={n:dict(model=p[0],revision=p[1],context_limit=p[2],prompt_tokens_min=min(natives[n]),prompt_tokens_median=statistics.median(natives[n]),
                                  prompt_tokens_max=max(natives[n]),generation_cap=32,all_prompt_lengths=natives[n]) for n,p in models.items()})
    raw_json(HERE/"manifest.json",readme)
    print("Frozen",readme["panel_sha256"],"rows",len(kept),"old excluded",len(excluded),"prior ungenerated tail overlap",len(readme["sampled_unseen_primary_tail_ids"]))
if __name__=="__main__":freeze()
