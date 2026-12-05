"""Use the primary classification generator on one registered independent model/fold."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE))
from panel import score
sys.path.insert(0,str(BASE/"transfer"))
from run_transfer import output_file,digest

REGISTRY=HERE/"protocol.json"
LOCK=BASE/"selection_lock.json"


def read_registry():
    p=json.loads(REGISTRY.read_bytes())
    for n,h in p["file_hashes"].items():
        if digest(ROOT/n)!=h:raise RuntimeError(f"Frozen source mismatch: {n}")
    rows=[json.loads(v) for v in (HERE/"panel.jsonl").read_bytes().splitlines()]
    if len(rows)!=96 or [r["id"] for r in rows]!=p["ordered_ids"]:raise ValueError("Input IDs are not registered")
    return p,rows


def decision(proto):
    if not LOCK.is_file():raise FileNotFoundError("Primary development selection_lock.json is required before any confirmation run")
    lock=json.loads(LOCK.read_bytes())
    if (lock["panel_sha256"]!=proto["primary_panel_sha256"] or lock["protocol_sha256"]!=proto["primary_protocol_sha256"]
        or lock["development_observations"]!=768 or lock["models"]!=list(proto["models"])[:3]
        or len(lock["development_rows_sha256"])!=64):raise ValueError("Unexpected primary development lock")
    task=lock["tasks"]["trec"];arms=task["arms"]
    names=("full","paper","task_half","headtail_half")
    if set(names)!=set(arms):raise ValueError("Unregistered primary comparison")
    elig=[]
    for n in names:
        a=arms[n]
        deltas=list(a["score_delta_by_model"].values())
        good=sum(deltas)/3>=-.01-1e-12 and min(deltas)>=-.04-1e-12
        if bool(a["eligible"])!=good:raise ValueError("Primary eligibility mismatch")
        if good:elig.append(n)
    winner=min(elig,key=lambda n:arms[n]["normalized_time_sum"])
    if winner!=task["selected"]:raise ValueError("Primary decision mismatch")
    return dict(selected=winner,decision="skip_full" if winner=="full" else "compare",
                lock_sha256=digest(LOCK),development_rows_sha256=lock["development_rows_sha256"],
                registry_sha256=digest(REGISTRY))


def job_version(model,choice):
    return hashlib.sha256(json.dumps({"model":model,**choice},sort_keys=True,separators=(",",":")).encode()).hexdigest()


def sample(case,arm,net,tok,eos,width,engine):
    torch,prepare,forward,sync,matrix_work,line_complete=engine
    for d in range(torch.cuda.device_count()):torch.cuda.reset_peak_memory_stats(d)
    sync();start=perf_counter()
    blind={k:case[k] for k in ("id","task","context","query","prefix","suffix","retrieval_query")}
    ids,s=prepare(tok,blind,arm);diag=s["diagnostic_s"];cpu=perf_counter()-start-diag
    limit=case["max_new_tokens"]
    if len(ids)+limit>net.config.max_position_embeddings:raise ValueError("Context overflow")
    x=torch.tensor([ids],device=net.device);times=[];outputs=[];halt="cap"
    for _ in range(limit):
        y=int(forward(net,x)[-1].argmax());times.append(perf_counter()-start-diag)
        if y in eos:halt="eos";break
        outputs.append(y)
        if line_complete("trec",tok.decode(outputs,skip_special_tokens=True)):halt="line";break
        x=torch.cat((x,x.new_tensor([[y]])),dim=1)
    sync();text=tok.decode(outputs,skip_special_tokens=True);elapsed=perf_counter()-start-diag
    return dict(id=case["id"],task="trec",arm=arm,prompt_tokens=len(ids),calls=len(times),generated_tokens=len(outputs),
        halt=halt,output=text,output_ids=outputs,selection=s,seconds=elapsed,prep_seconds=cpu,first_seconds=times[0],step_times=times,
        peak_bytes=[torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())],
        prefill_flops=matrix_work(len(ids),width),matrix_flops=sum(matrix_work(len(ids)+i,width) for i in range(len(times))),
        **score(case,text))


def run(model,folds,check):
    proto,rows=read_registry()
    if model not in proto["models"] or any(i not in range(4) for i in folds) or len(set(folds))!=len(folds):
        raise ValueError("Unregistered model or folds")
    if check and not LOCK.exists():
        print("96 input IDs and source hashes verified; runtime will await the primary lock");return
    choice=decision(proto)
    if check:print(choice,model,"folds",folds);return
    if choice["selected"]=="full":print("Primary full-text choice; duplicate confirmation omitted");return
    winner=choice["selected"];version=job_version(model,choice)
    folder=HERE/"raw"/model;folder.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        todo=[]
        for f in sorted(folds):
            pairs=proto["folds"][f]
            allowed={(rows[x["i"]]["id"],m) for x in pairs for m in ("full",winner)}
            out,done=output_file(stack,folder/f"fold_{f}.jsonl",allowed,version)
            for x in pairs:
                i=x["i"];cid=rows[i]["id"]
                for a in (("full",winner) if x["full_first"] else (winner,"full")):
                    if (cid,a) not in done:todo.append((f,i,a,out))
        if not todo:return
        from run import torch,load,prepare,forward,sync,widths,matrix_work,line_complete
        count=proto["models"][model]["gpu_count"]
        if torch.cuda.device_count()!=count:raise RuntimeError(f"{model} requires exactly {count} visible H100s per worker")
        net,tok,state,meta=load(model)
        if meta["sha"]!=proto["models"][model]["revision"] or net.config.use_cache is not False:raise ValueError("Unexpected weights/cache")
        state.mode="dense";width=widths(json.loads((Path(meta["path"])/"config.json").read_bytes()))
        eos=net.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);eos.add(tok.eos_token_id)
        with torch.inference_mode():
            seeds=tok.encode("This is a warmup for a task inference measurement. ",add_special_tokens=False)
            for n in (512,2048,4096):forward(net,torch.tensor([(seeds*(1+n//len(seeds)))[:n]],device=net.device))
            sync()
            for f,i,a,out in todo:
                r=sample(rows[i],a,net,tok,eos,width,(torch,prepare,forward,sync,matrix_work,line_complete))
                r.update(fold=f,index=i,version=version,lock_sha256=choice["lock_sha256"],model_revision=meta["sha"],
                         model=model,gpus=os.environ.get("CUDA_VISIBLE_DEVICES"))
                out.write((json.dumps(r,ensure_ascii=True)+"\n").encode());out.flush();os.fsync(out.fileno())
                print(model,f,i,a,r["calls"],round(r["seconds"],3),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",required=True)
    p.add_argument("--folds",nargs="+",type=int,default=[0,1,2,3]);p.add_argument("--check-only",action="store_true")
    a=p.parse_args();run(a.model,a.folds,a.check_only)
