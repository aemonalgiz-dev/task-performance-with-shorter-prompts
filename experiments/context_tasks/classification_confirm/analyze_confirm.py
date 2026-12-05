"""Check coverage and report the prespecified paired TREC contrasts."""
import argparse
import json
import math
import os
from pathlib import Path
import numpy as np
from run_confirm import HERE,LOCK,REGISTRY,decision,digest,job_version,read_registry,score

METRICS=("score","exact_label","seconds","ttft","matched_step_seconds","matrix_flops","prefill_flops","retained_source_tokens",
         "prompt_tokens","generated_tokens","calls","eos","line","cap","peak_allocated_gib")
REL={"seconds","ttft","matched_step_seconds","matrix_flops","prefill_flops","retained_source_tokens","prompt_tokens","peak_allocated_gib"}


def read_rows(data_root,p,rows,c):
    waived_file=HERE/"scope.json"
    waived=json.loads(waived_file.read_bytes())["waived"] if waived_file.exists() else {}
    if set(waived)-set(p["models"]) or any(not isinstance(v,str) or not v.strip() for v in waived.values()):raise ValueError("Invalid owner-waived scope")
    models={};result={};hashes={}
    for m,info in p["models"].items():
        seen={};dest=data_root/m
        expected_version=job_version(m,c)
        for file in sorted(dest.glob("fold_*.jsonl")):
            fid=int(file.stem.split("_")[1]);allowed={x["i"] for x in p["folds"][fid]}
            raw=file.read_bytes()
            if raw and not raw.endswith(b"\n"):raw=raw[:raw.rfind(b"\n")+1]
            hashes[f"{m}/{file.name}"]=__import__("hashlib").sha256(raw).hexdigest()
            for line in raw.splitlines():
                r=json.loads(line);i=r["index"];key=i,r["arm"]
                if (not c["decision"]=="compare" or i not in allowed or r["fold"]!=fid or r["id"]!=rows[i]["id"]
                    or r["model_revision"]!=info["revision"] or r["version"]!=expected_version or r["lock_sha256"]!=c["lock_sha256"]
                    or r["model"]!=m or key in seen or r["arm"] not in ("full",c["selected"])):raise ValueError(f"Invalid/stale row: {m} {key}")
                recompute=score(rows[i],r["output"])
                if abs(recompute["score"]-r["score"])>1e-10 or recompute["exact_label"]!=r["exact_label"]:raise ValueError("Score mismatch")
                s=r["selection"];times=r["step_times"]
                if (r["task"]!="trec" or r["halt"] not in ("line","cap","eos") or r["calls"]!=len(times) or r["calls"]>32
                    or r["calls"]!=r["generated_tokens"]+int(r["halt"]=="eos") or r["generated_tokens"]!=len(r["output_ids"])
                    or r["halt"]=="cap" and r["calls"]!=32 or not times or times[0]!=r["first_seconds"] or times!=sorted(times)
                    or times[-1]>r["seconds"]+1e-6 or s["context_id"]!=rows[i]["metadata"]["context_sha256"] or s["mode"]!=r["arm"]
                    or r["prompt_tokens"]!=s["n_prompt"] or r["arm"]=="full" and s["selected_context_id"]!=s["context_id"]):
                    raise ValueError(f"Timing or source invariant: {m} {key}")
                seen[key]=dict(score=recompute["score"],exact_label=float(recompute["exact_label"]),seconds=r["seconds"],ttft=r["first_seconds"],
                    matrix_flops=r["matrix_flops"],prefill_flops=r["prefill_flops"],retained_source_tokens=s["retained_context_tokens"],
                    prompt_tokens=r["prompt_tokens"],generated_tokens=r["generated_tokens"],calls=r["calls"],eos=r["halt"]=="eos",
                    line=r["halt"]=="line",cap=r["halt"]=="cap",peak_allocated_gib=sum(r["peak_bytes"])/2**30,times=times)
        both=[i for i in range(96) if (i,"full") in seen and (i,c["selected"]) in seen]
        if c["decision"]=="skip_full":status="skip_full"
        elif len(both)==96:status="complete"
        elif m in waived:status="waived"
        else:status="pending"
        desc=dict(status=status,planned_cases=96,paired_cases=len(both),raw_rows=len(seen))
        if m in waived:desc["waiver_reason"]=waived[m]
        models[m]=desc
        if status=="complete":
            for i in both:
                a,b=seen[i,"full"],seen[i,c["selected"]];n=min(len(a["times"]),len(b["times"]))-1
                a["matched_step_seconds"]=a["times"][n];b["matched_step_seconds"]=b["times"][n]
            result[m]=seen
    return models,result,hashes


def compare(sets,selected,draw):
    z={}
    for metric in METRICS:
        vals=[]
        for a in ("full",selected):
            vals.append(np.array([[s[i,a][metric] for i in range(96)] for s in sets],dtype=float).mean(axis=0))
        x,y=vals;d=y-x
        bucket=dict(full_mean=float(x.mean()),selected_mean=float(y.mean()))
        if metric in REL:
            base=draw@x
            if np.any(base<=0):raise ValueError(metric)
            bucket["saving_pct"]=float(100*(1-y.sum()/x.sum()))
            ci=np.quantile(100*(1-(draw@y)/base),[.025,.975])
        else:
            scale=100 if metric in ("score","exact_label","eos","line","cap") else 1
            bucket["difference"]=float(scale*d.mean());ci=np.quantile(scale*(draw@d)/96,[.025,.975])
        bucket["ci95"]=[float(v) for v in ci]
        z[metric]=bucket
    return z


def report(data_root,p,rows,c,draws=50000):
    meta,sets,raw=read_rows(data_root,p,rows,c)
    rng=np.random.default_rng(434903)
    w=rng.multinomial(96,[1/96]*96,size=draws).astype(float) if sets else None
    for m,case in sets.items():meta[m]["metrics"]=compare([case],c["selected"],w)
    pooled=dict(models=list(sets),paired_cases=96 if sets else 0,all_registered_models_resolved=all(v["status"]!="pending" for v in meta.values()))
    if sets:pooled["metrics"]=compare(list(sets.values()),c["selected"],w)
    return dict(**c,planned_cases=96,draws=draws,models=meta,pooled=pooled,raw_sha256=raw,
                interval="Resample the 96 target questions, keeping policy arms and all model outcomes together in each draw. Model-specific and equal-model pooled score changes are percentage points. Wall time and arithmetic savings use ratios of paired totals.",
                source_scope="TREC target questions are disjoint from the prior 64 tested targets. The shared benchmark draws labeled demonstrations from the same pool.")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--self-test",action="store_true");opt=parser.parse_args()
    p,rows=read_registry()
    if opt.self_test:
        from test_confirm import test
        test(p,rows);return
    c=decision(p)
    out=report(HERE/"raw",p,rows,c)
    folder=HERE/"report";folder.mkdir(exist_ok=True)
    t=folder/f".summary.{os.getpid()}.tmp";t.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8");os.replace(t,folder/"summary.json")
    print(c["decision"],{m:v["status"] for m,v in out["models"].items()})
if __name__=="__main__":main()
