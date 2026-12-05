"""Freeze and score non-QA context-shortening tasks. Scoring never executes generated code."""
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import statistics
import sys
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REV="5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
SCORER_REV="2e00731f8d0bff23dc4325161044d0ed8af94c1e"
SEED=948271
TASKS=("trec","multi_news","lcc","extraction")
LIMITS={"trec":32,"multi_news":256,"lcc":64,"extraction":256}
MAX_INPUT=32000
EXCLUSIONS=("experiments/pruning_round2/tasks/panel.jsonl","experiments/family_validation/holdout.jsonl")
BLOCKED_CODE=re.compile(r"exploit|shellcode|metasploit|ransomware|reverse.shell|cobaltstrike|credential.steal",re.I)


def digest(text):return sha256(text.encode("utf8")).hexdigest()


def raw_json(path,value):
    path.write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+"\n").encode())


def common(id,task,context,prefix,suffix,query,retrieval_query,answers,metadata):
    return dict(id=id,task=task,context=context,prefix=prefix,suffix=suffix,query=query,
                retrieval_query=retrieval_query,answers=answers,max_new_tokens=LIMITS[task],metadata=metadata)


def from_longbench(r):
    ds=r["dataset"];context=r["context"];query=r["input"]
    meta=dict(dataset=ds,split="test",source_id=r["_id"],source_length_original=r["length"],
              language=r["language"],classes=r.get("all_classes"),original_input_sha256=digest(query))
    if ds=="trec":
        prefix="Use the labeled examples to classify the final question. Return the question type exactly as it appears in the examples.\n\n"
        suffix="\n\n"+query
        search=query.removeprefix("Question: ").removesuffix("\nType:")
        return common(r["_id"],ds,context,prefix,suffix,query,search,r["answers"],meta)
    if ds=="multi_news":
        query="Write a one-page summary of the important facts across all the news reports. Give the summary only."
        return common(r["_id"],ds,context,"News reports:\n\n","\n\n"+query+"\nSummary:",query,query,r["answers"],meta)
    if ds=="lcc":
        query="Complete the source file with exactly its next line of code."
        return common(r["_id"],"lcc",context,query+"\n\n","\n",query,"\n".join(context.splitlines()[-12:]),r["answers"],meta)
    assert ds=="repobench-p" and query
    instruction="Use the cross-file code below to complete the final source fragment. Return exactly its next line of code."
    return common(r["_id"],"lcc",context,instruction+"\n\n","\n\n"+query,instruction,
                  "\n".join(query.splitlines()[-12:]),r["answers"],meta)


def ledger(i):
    rng=random.Random(f"receiving-audit-v2/{SEED}/{i}")
    n=(112,160,208)[i%3]
    count=3+(i//2)%2
    vendors=("Alder","Birch","Cedar","Larch","Maple","Pine","Spruce","Willow")
    depots=("Carson","Dayton","Fresno","Mobile","Salem","Tacoma")
    statuses=("received","quarantined","returned","backordered","released")
    depot=rng.choice(depots);status=rng.choice(statuses)
    numbers=rng.sample(range(100000,999999),n)
    # One eligible record in each source region. Other records share either filter field.
    hits=sorted(rng.randrange(n*j//count,n*(j+1)//count) for j in range(count))
    records=[];lines=[]
    for j,num in enumerate(numbers):
        p,s=rng.choice(depots),rng.choice(statuses)
        if j in hits:p,s=depot,status
        elif j%3==0:p,s=depot,rng.choice([x for x in statuses if x!=status])
        elif j%3==1:p,s=rng.choice([x for x in depots if x!=depot]),status
        elif (p,s)==(depot,status):s=rng.choice([x for x in statuses if x!=status])
        vendor=rng.choice(vendors);units=rng.randint(1,280);dock=rng.randrange(1,13)
        ident=f"R-{num}"
        lines.append(f"Receipt {ident} | depot {p} | status {s} | supplier {vendor} | units {units} | dock {dock:02d}")
        records.append(dict(id=ident,supplier=vendor,units=units))
    mode="lookup_ids" if i%2==0 else "filter_fields"
    if mode=="lookup_ids":
        ids=[records[j]["id"] for j in hits];rng.shuffle(ids)
        detail="receipt IDs "+", ".join(ids)
        search=" ".join(ids)
    else:
        detail=f"every receipt whose depot is {depot} and whose status is {status}"
        search=f"depot {depot} status {status}"
    query=f"Extract {detail}. Return a JSON array with one object per matching receipt, in any order. Each object must contain exactly id (string), supplier (string), and units (integer). Return only the array."
    context="Inbound receiving register\n"+"\n".join(lines)
    return common(f"receiving-v2-{i:03d}","extraction",context,"","\n\n"+query,query,search,[[records[j] for j in hits]],
                  dict(dataset="receiving-audit-v2",synthetic=True,split="generated",mode=mode,rows=n,target_count=count,
                       target_indices=hits,language="en",source_id=f"receiving-v2-{i:03d}"))


@lru_cache(maxsize=1)
def rouge_metric():
    # The pure Python wheels make the official LongBench ROUGE behavior portable.
    for name in ("rouge-1.0.1-py3-none-any.whl","six-1.17.0-py2.py3-none-any.whl"):
        wheel=HERE/"scorer_wheels"/name
        if wheel.is_file() and str(wheel) not in sys.path:sys.path.insert(0,str(wheel))
    from rouge import Rouge
    return Rouge()


def strict_object(pairs):
    result={}
    for k,v in pairs:
        if k in result:raise ValueError("duplicate object key")
        result[k]=v
    return result


def extraction_score(pred,gold):
    try:
        obj=json.loads(pred,object_pairs_hook=strict_object)
    except (ValueError,TypeError,RecursionError):
        obj=None
    required={"id","supplier","units"}
    typed=lambda r:isinstance(r,dict) and set(r)==required and type(r["id"]) is str and type(r["supplier"]) is str and type(r["units"]) is int
    parsed=isinstance(obj,list)
    rows=obj if parsed else []
    valid=parsed and all(typed(r) for r in rows) and len({r["id"] for r in rows if typed(r)})==len(rows)
    key=lambda r:(r["id"],r["supplier"],r["units"])
    expected=Counter(key(r) for r in gold)
    predicted=Counter(key(r) for r in rows if typed(r))
    tp=sum((predicted&expected).values())
    return dict(score=float(valid and expected==predicted),schema_valid=valid,record_f1=(2*tp/(len(gold)+len(rows)) if parsed else 0.0),
                matched_records=tp,expected_records=len(gold),predicted_records=len(rows),json_array=parsed)


def score(row,pred):
    task=row["task"]
    refs=row["answers"]
    if task=="extraction":return extraction_score(pred,refs[0])
    if task=="trec":
        first=pred.lstrip("\n").split("\n",1)[0]
        def official(gold):
            matches=[x for x in row["metadata"]["classes"] if x in first]
            # Preserve the published LongBench overlapping-label disambiguation.
            for x in matches:
                if x!=gold and x in gold:matches.remove(x)
            return 1/len(matches) if gold in matches else 0.0
        return dict(score=max(map(official,refs)),exact_label=any(first.strip()==r for r in refs))
    if task=="lcc":
        first=next((s for s in pred.lstrip("\n").split("\n") if not any(k in s for k in ("`","#","//"))),"")
        # LongBench code_sim_score uses fuzzywuzzy.fuzz.ratio. Pin its pure-Python
        # SequenceMatcher backend and integer rounding to avoid optional-C-extension drift.
        val=max(int(round(100*SequenceMatcher(None,first,r).ratio())) for r in refs)/100
        return dict(score=val,exact_line=any(first==r for r in refs),trimmed_exact_line=any(first.strip()==r.strip() for r in refs))
    if task=="multi_news":
        def rouge(ref):
            if not pred.strip() or not ref.strip():return 0.0
            try:return rouge_metric().get_scores([pred],[ref],avg=True)["rouge-l"]["f"]
            except ValueError:return 0.0
        return dict(score=max(map(rouge,refs)))
    raise ValueError(task)


def excluded():
    ids=set();contexts=set();files={}
    for rel in EXCLUSIONS:
        p=ROOT/rel
        if not p.exists():raise FileNotFoundError(p)
        raw=p.read_bytes();files[rel]=sha256(raw).hexdigest()
        for l in raw.splitlines():
            x=json.loads(l);ids.add(x["id"]);contexts.add(digest(x["context"]))
    return ids,contexts,files


def freeze():
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    model=json.loads((ROOT/"results/model_manifest/Qwen3-8B.json").read_text())
    tok=AutoTokenizer.from_pretrained(model["path"],local_files_only=True)
    enc=lambda s:tok.encode(s,add_special_tokens=False,verbose=False)
    old_ids,old_context,exclude_files=excluded()
    archive=Path(hf_hub_download("zai-org/LongBench","data.zip",repo_type="dataset",revision=REV,local_files_only=True))
    by={};rejected={};seen_ids=set();seen_ctx=set()
    def accept(row):
        ctx=digest(row["context"])
        if row["id"] in old_ids or row["id"] in seen_ids or ctx in old_context or ctx in seen_ctx:return "prior_or_duplicate"
        ref=enc(row["prefix"]+row["context"]+row["suffix"])
        if len(ref)>MAX_INPUT:return "over_input_limit"
        row["metadata"].update(context_sha256=ctx,context_tokens=len(enc(row["context"])),full_prompt_tokens=len(ref),context_chars=len(row["context"]))
        seen_ids.add(row["id"]);seen_ctx.add(ctx)
        return None
    with zipfile.ZipFile(archive) as z:
        for ds,n in (("trec",64),("multi_news",64),("lcc",32),("repobench-p",32)):
            raw=[json.loads(s) for s in z.read(f"data/{ds}.jsonl").splitlines()]
            raw.sort(key=lambda r:digest(f"{SEED}/{ds}/{r['_id']}"))
            rows=[];reasons=Counter()
            for r in raw:
                if ds in ("lcc","repobench-p") and BLOCKED_CODE.search(r["context"]+"\n"+r["input"]+"\n"+"\n".join(r["answers"])):
                    reasons["security_sensitive_content"]+=1;continue
                row=from_longbench(r);reason=accept(row)
                if reason:reasons[reason]+=1;continue
                rows.append(row)
                if len(rows)==n:break
            assert len(rows)==n
            by[ds]=rows;rejected[ds]=dict(reasons)
    by["lcc"]=[r for pair in zip(by["lcc"],by.pop("repobench-p")) for r in pair]
    by["extraction"]=[ledger(i) for i in range(64)]
    for row in by["extraction"]:assert accept(row) is None
    rows=[by[t][i] for i in range(64) for t in TASKS]
    assert len(rows)==len(seen_ids)==len(seen_ctx)==256
    for r in rows:
        example=json.dumps(r["answers"][0],ensure_ascii=False) if r["task"]=="extraction" else r["answers"][0]
        r["metadata"]["reference_tokens"]=len(enc(example))
        if r["task"]=="extraction":
            assert score(r,example)["score"]==1 and len(enc(example))<LIMITS["extraction"]
    payload="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
    (HERE/"panel.jsonl").write_bytes(payload)
    table={}
    for t in TASKS:
        records=[r for r in rows if r["task"]==t]
        counts=[r["metadata"]["full_prompt_tokens"] for r in records]
        answers=[r["metadata"]["reference_tokens"] for r in records]
        table[t]=dict(n=len(records),prompt_tokens_min=min(counts),prompt_tokens_median=statistics.median(counts),
                      prompt_tokens_max=max(counts),reference_tokens_median=statistics.median(answers),reference_tokens_max=max(answers))
    raw_json(HERE/"manifest.json",dict(seed=SEED,panel_sha256=sha256(payload).hexdigest(),model_for_length={"model":model["model"],"sha":model["sha"]},
        context_cap=MAX_INPUT,cap_policy="Exclude complete overlength prompts before selection; no source text truncated. Lengths exclude any host chat wrapper.",
        repository="zai-org/LongBench",revision=REV,archive_sha256=sha256(archive.read_bytes()).hexdigest(),split="test",
        previous_panels=exclude_files,old_ids=len(old_ids),old_contexts=len(old_context),candidate_rejections_before_quota=rejected,
        tasks=table,ordered_ids=[r["id"] for r in rows],generation_limits=LIMITS,
        scorer_revision=SCORER_REV,scorer_reference=f"https://github.com/THUDM/LongBench/blob/{SCORER_REV}/LongBench/metrics.py",
        scorer_implementations=dict(trec="LongBench first-line class containment and ambiguity weighting, plus strict exact label.",multi_news="LongBench ROUGE-L F from rouge 1.0.1; max over released references.",lcc="LongBench first eligible code line and fuzzywuzzy pure-Python character ratio; literal and whitespace-trimmed exact line auxiliary.",extraction="Study-generated operational records. Primary strict typed JSON exact set; order independent, no duplicate keys or records. Secondary complete-record micro F1 per item."),
        scorer_wheel_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted((HERE/"scorer_wheels").glob("*.whl"))},
        format="Native source context copied without edits. Render prefix + context + suffix; ranking uses only retrieval_query and source, never gold or metadata.targets. Original RepoBench-P target file is protected in suffix. Study prompts/caps, not official leaderboard results.",
        sampling="Stable hash order, blind to model scores. Round robin across four tasks. Code alternates LCC and RepoBench-P; extraction alternates key lookup and filter.",
        extraction="Fictional seeded receiving ledgers, 112/160/208 receipts, 3 or 4 matching records spanning the document. Near-match depot/status distractors."))
    print(json.dumps(table,indent=2))


if __name__=="__main__":freeze()
