"""Instrumented rerun of the unmodified primary dense target; emits one warmed NVTX range."""
import argparse
import json
import sys
from pathlib import Path

import torch
from prepare import ARMS,BASE,HERE,MODEL,REV,read,token_hash
sys.path.insert(0,str(BASE))
from run import forward,load


@torch.inference_mode()
def main(scope,arm):
    q=read(HERE/"inputs.json");e=q["arms"][arm]
    assert torch.cuda.device_count()==1 and q["model"]==MODEL and q["revision"]==REV
    assert token_hash(e["prompt_ids"])==e["sha256_uint32_le"]
    net,tok,state,meta=load(MODEL)
    assert meta["sha"]==REV and net.config.use_cache is False and net.generation_config.use_cache is False
    gpu=torch.cuda.get_device_name(0)
    if "H100" not in gpu:raise RuntimeError("Probe requires one NVIDIA H100")
    state.mode="dense";x=torch.tensor([e["prompt_ids"]],device=net.device)
    assert x.shape==(1,e["n"])
    def synchronize():
        torch.cuda.synchronize(0)
    warmed=forward(net,x)
    assert int(warmed[-1].argmax())==e["expected_first_token"]
    del warmed
    synchronize()
    def start(*unused):
        synchronize();torch.cuda.nvtx.range_push("measure")
    def end(*unused):
        synchronize();torch.cuda.nvtx.range_pop()
    if scope=="whole":
        start();logits=forward(net,x);end()
    else:
        # Full production model still runs. Only block zero is in the measured range.
        b=net.model.layers[0]
        with b.register_forward_pre_hook(start),b.register_forward_hook(end):
            logits=forward(net,x)
    choice=int(logits[-1].argmax())
    assert choice==e["expected_first_token"]
    meta=dict(scope=scope,arm=arm,gpu=gpu,case=q["case"],model=MODEL,revision=REV,
              cache=False,mode=state.mode,layer=0 if scope=="block" else None,tokens=e["n"],
              first_token=choice,ids_sha256=e["sha256_uint32_le"],nominal_ops=e["nominal_"+scope])
    print("METADATA "+json.dumps(meta,sort_keys=True),file=sys.stderr,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scope",choices=("whole","block"));p.add_argument("arm",choices=ARMS)
    args=p.parse_args();main(args.scope,args.arm)
