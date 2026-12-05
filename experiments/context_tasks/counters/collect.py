"""Collect the frozen Mistral comparison on one assigned H100, without changing driver settings."""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading

from prepare import ARMS,HERE,INST,OPS,ROOT,read

NCU=Path("ncu")
LIMIT=16*1024*1024


def count(path):
    with path.open(encoding="utf-8") as f:
        table=csv.DictReader(line for line in f if line.startswith('"'))
        if not {OPS,INST}<=set(table.fieldnames or ()):raise ValueError(f"Missing hardware metrics in {path}")
        values=[]
        for r in table:
            if not (r.get("ID") or "").strip().isdigit() and not (r.get(OPS) or "").strip()[:1].isdigit():
                continue
            try:
                row=[Decimal(r[k].replace(",","")) for k in (OPS,INST)]
            except InvalidOperation as exc:raise ValueError(f"Missing or invalid hardware counter in {path}") from exc
            if any(n<0 or n!=n.to_integral_value() for n in row):raise ValueError("Invalid integer metric")
            values.append(row)
        if not values or not sum(r[0] for r in values):raise ValueError(f"Empty measured scope in {path}")
        return dict(profile_rows=len(values),bf16_tensor_ops=int(sum(r[0] for r in values)),
                    tensor_warp_instructions=int(sum(r[1] for r in values)))


def capture(pipe,dest,over):
    size=0
    with dest.open("wb") as f:
        for chunk in iter(lambda:pipe.read(65536),b""):
            f.write(chunk[:max(0,LIMIT-size)]);size+=len(chunk)
    if size>LIMIT:over.append(dest.name)
    pipe.close()


def command(ncu,gpu,scope,arm,seconds):
    return ["env",f"CUDA_VISIBLE_DEVICES={gpu}","USE_TF=0","USE_FLAX=0",
            "HF_HUB_OFFLINE=1","TOKENIZERS_PARALLELISM=false","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=1",
            "PYTHONDONTWRITEBYTECODE=1",
            "timeout","--signal=TERM","--kill-after=5s",f"{seconds}s",str(ncu),"--config-file","0",
            "--target-processes","all","--clock-control","none","--cache-control","none",
            "--replay-mode","app-range" if scope=="whole" else "kernel","--nvtx","--nvtx-include","measure/",
            "--metrics",f"{OPS},{INST}","--page","raw","--csv","--print-units","base",
            sys.executable,str(HERE/"probe.py"),scope,arm]


def collect(ncu,gpu,scope,seconds):
    frozen=read(HERE/"inputs.json")
    version=subprocess.check_output([str(ncu),"--version"],text=True)
    definitions=subprocess.check_output([str(ncu),"--query-metrics","--chip","gh100"],text=True).splitlines()
    relevant=[line.strip() for line in definitions if line.split()[:1] in ([OPS[:-4]],[INST[:-4]])]
    if len(relevant)!=2:raise ValueError("Required GH100 metrics are unavailable")
    result=dict(scope=scope,source=frozen["case"],model=frozen["model"],revision=frozen["revision"],
                layers=frozen["layers"] if scope=="whole" else 1,cache=False,physical_gpu=gpu,ncu=version.strip(),
                metrics=relevant,arms={})
    for arm in ARMS:
        args=command(ncu,gpu,scope,arm,seconds)
        path=HERE/f"{scope}_{arm}.csv"
        tmp=path.with_suffix(".csv.tmp");log=path.with_suffix(".log")
        over=[]
        with subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=ROOT) as proc:
            threads=[threading.Thread(target=capture,args=(stream,destination,over)) for stream,destination in ((proc.stdout,tmp),(proc.stderr,log))]
            for thread in threads:thread.start()
            code=proc.wait()
            for thread in threads:thread.join()
        if code or over:raise RuntimeError(f"Counter process failed (exit {code}, capped logs {over}); see {log} and {tmp}")
        measured=count(tmp)
        if scope=="whole" and measured["profile_rows"]!=1:raise ValueError("Expected exactly one complete NVTX application range")
        notes=[json.loads(s.removeprefix("METADATA ")) for s in log.read_text().splitlines() if s.startswith("METADATA ")]
        if not notes or any(n!=notes[0] for n in notes):raise ValueError(f"Absent or inconsistent probe metadata: {log}")
        meta=notes[0];expected=frozen["arms"][arm]
        if (meta["arm"]!=arm or meta["scope"]!=scope or meta["ids_sha256"]!=expected["sha256_uint32_le"]
                or meta["nominal_ops"]!=expected["nominal_"+scope] or meta["first_token"]!=expected["expected_first_token"]):
            raise ValueError("Measured range differs from registered prompt or nominal work")
        tmp.replace(path)
        result["arms"][arm]=dict(**measured,metadata=meta,csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    d,s=(result["arms"][arm] for arm in ARMS)
    result["measured_tensor_ops_saved_fraction"]=1-s["bf16_tensor_ops"]/d["bf16_tensor_ops"]
    result["ideal_matrix_ops_saved_fraction"]=1-s["metadata"]["nominal_ops"]/d["metadata"]["nominal_ops"]
    out=HERE/f"{scope}_summary.json"
    temp=out.with_suffix(".tmp");temp.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8");temp.replace(out)
    print(f'{scope} measured BF16 tensor-op change: {100*result["measured_tensor_ops_saved_fraction"]:.3f}% saved')


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--scope",choices=("whole","block"),default="whole")
    p.add_argument("--ncu",type=Path,default=Path(shutil.which("ncu") or NCU))
    p.add_argument("--seconds-per-arm",type=int,default=105,choices=range(20,151),metavar="20..150")
    p.add_argument("--check-only",action="store_true",help="Verify the synthetic prompt token hashes and print both profiling commands.")
    a=p.parse_args()
    if a.check_only:
        for arm, entry in read(HERE/"inputs.json")["arms"].items():
            from prepare import token_hash
            assert len(entry["prompt_ids"]) == entry["n"] and token_hash(entry["prompt_ids"]) == entry["sha256_uint32_le"]
            print(f"{arm}: {entry['n']} original synthetic receipt prompt tokens verified")
        for arm in ARMS:print(" ".join(command(a.ncu,a.gpu,a.scope,arm,a.seconds_per_arm)))
    else:collect(a.ncu,a.gpu,a.scope,a.seconds_per_arm)
