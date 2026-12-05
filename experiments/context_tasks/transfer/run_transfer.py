"""Run one or more frozen, exclusively owned Mistral transfer folds."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
MODEL="Mistral-Small-24B-Instruct-2501"
REGISTRY=HERE/"protocol.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_protocol():
    protocol=json.loads(REGISTRY.read_bytes())
    for name,checksum in protocol["file_hashes"].items():
        if digest(ROOT/name)!=checksum:raise RuntimeError(f"Frozen source has changed: {name}")
    cases={r["id"]:r for r in map(json.loads,(HERE/"panel.jsonl").read_bytes().splitlines())}
    assignments=[r for f in protocol["folds"] for r in f["pairs"]]
    if len(cases)!=48 or len(assignments)!=len(cases) or set(cases)!={r["id"] for r in assignments}:
        raise RuntimeError("The four folds must partition all 48 cases.")
    for r in assignments:
        if sorted(r["arms"])!=["full","task_half"]: raise RuntimeError("Invalid comparison")
    return protocol,cases


def output_file(stack,path,allowed,version):
    import fcntl
    lock=stack.enter_context(path.with_suffix(".lock").open("a+b"))
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError as e:raise RuntimeError(f"Another worker owns {path.name}") from e
    out=stack.enter_context(path.open("a+b"))
    out.seek(0);data=out.read()
    if data and not data.endswith(b"\n"):
        # Discard only the incomplete tail after a failed append, under the fold lock.
        n=data.rfind(b"\n")+1;data=data[:n];out.seek(n);out.truncate()
    seen=set()
    for raw in data.splitlines():
        r=json.loads(raw);key=(r["id"],r["arm"])
        if r["version"]!=version or key in seen or key not in allowed:
            raise ValueError(f"Conflicting result in {path.name}: {key}")
        seen.add(key)
    out.seek(0,2)
    return out, seen


def compute(case,arm,net,tok,width,eos,engine):
    torch,prepare,forward,sync,matrix_work,score=engine
    torch.cuda.reset_peak_memory_stats(0);sync()
    start=perf_counter()
    inputs={k:case[k] for k in ("id","task","context","query","retrieval_query","prefix","suffix")}
    ids,s=prepare(tok,inputs,arm)
    diagnostic=s["diagnostic_s"]
    cpu=perf_counter()-start-diagnostic
    limit=case["max_new_tokens"]
    if len(ids)+limit>net.config.max_position_embeddings:raise ValueError("Context exceeded")
    x=torch.tensor([ids],device=net.device)
    outputs=[];ts=[];halt="cap"
    for _ in range(limit):
        y=int(forward(net,x)[-1].argmax())
        ts.append(perf_counter()-start-diagnostic)
        if y in eos:
            halt="eos";break
        outputs.append(y)
        x=torch.cat((x,x.new_tensor([[y]])),dim=1)
    sync()
    text=tok.decode(outputs,skip_special_tokens=True)
    elapsed=perf_counter()-start-diagnostic
    return dict(id=case["id"],task=case["task"],arm=arm,prompt_tokens=len(ids),calls=len(ts),generated_tokens=len(outputs),
                halt=halt,output=text,output_ids=outputs,selection=s,seconds=elapsed,prep_seconds=cpu,
                first_seconds=ts[0],step_times=ts,peak_bytes=[torch.cuda.max_memory_allocated(0)],
                peak_reserved_bytes=[torch.cuda.max_memory_reserved(0)],prefill_flops=matrix_work(len(ids),width),
                matrix_flops=sum(matrix_work(len(ids)+i,width) for i in range(len(ts))),**score(case,text))


def main(folds,check_only=False):
    from panel_transfer import score,LIMITS
    protocol,cases=read_protocol()
    version=digest(REGISTRY)
    if len(set(folds))!=len(folds) or any(i not in range(4) for i in folds):
        raise ValueError("--folds must contain unique integers from 0 to 3")
    assignments=[(i,protocol["folds"][i]["pairs"]) for i in sorted(folds)]
    if check_only:
        for i,rows in assignments:
            assert all(LIMITS[cases[r["id"]]["task"]]==cases[r["id"]]["max_new_tokens"] for r in rows)
            print(f"fold={i}, pairs={len(rows)}, arms={sum(len(r['arms']) for r in rows)}, registry={version}")
        return
    folder=HERE/"raw"/MODEL;folder.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        todo=[]
        for i,rows in assignments:
            dest=folder/f"fold_{i}.jsonl"
            allowed={(r["id"],a) for r in rows for a in r["arms"]}
            out,complete=output_file(stack,dest,allowed,version)
            for idx,pair in enumerate(rows):
                for arm in pair["arms"]:
                    if (pair["id"],arm) not in complete:todo.append((out,i,idx,pair["id"],arm))
        if not todo:return
        sys.path.insert(0,str(BASE))
        from run import torch,load,prepare,forward,sync,widths,matrix_work
        if torch.cuda.device_count()!=1:raise RuntimeError("Each transfer worker requires exactly one isolated GPU")
        net,tok,state,meta=load(MODEL)
        if meta["sha"]!=protocol["model"]["revision"] or net.config.use_cache is not False:raise RuntimeError("Unpinned model/cache")
        state.mode="dense"
        width=widths(json.loads((Path(meta["path"])/"config.json").read_bytes()))
        eos=net.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);eos.add(tok.eos_token_id)
        with torch.inference_mode():
            warm=tok.encode("This is a warmup for a task inference measurement. ",add_special_tokens=False)
            for n in (512,2048,4096):
                seq=(warm*(n//len(warm)+1))[:n];forward(net,torch.tensor([seq],device=net.device))
            sync()
            engine=(torch,prepare,forward,sync,matrix_work,score)
            for out,i,idx,cid,arm in todo:
                case=cases[cid]
                result=compute(case,arm,net,tok,width,eos,engine)
                result.update(version=version,model_revision=meta["sha"],fold=i,index=idx,
                              gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),device=torch.cuda.get_device_name(0))
                payload=(json.dumps(result,ensure_ascii=True)+"\n").encode()
                out.write(payload);out.flush();os.fsync(out.fileno())
                print(f"{i} {cid} {arm} calls={result['calls']} seconds={result['seconds']:.3f}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folds",required=True,nargs="+",type=int)
    p.add_argument("--check-only",action="store_true",help="Verify inputs and allocations on CPU, without loading weights")
    a=p.parse_args();main(a.folds,a.check_only)
