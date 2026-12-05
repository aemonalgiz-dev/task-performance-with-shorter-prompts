"""Freeze the exact Mistral chat encodings of the first primary extraction item (CPU only)."""
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
MODEL="Mistral-Small-24B-Instruct-2501"
REV="8f4e4ef338fcc155464a42e15580e27a3bc91dd9"
CASE="receiving-v2-000"
ARMS=("full","task_half")
OPS="sm__ops_path_tensor_src_bf16_dst_fp32.sum"
INST="sm__inst_executed_pipe_tensor.sum"


def read(path):
    return json.loads(path.read_bytes())


def token_hash(ids):
    return hashlib.sha256(struct.pack("<"+"I"*len(ids),*ids)).hexdigest()


def build():
    from transformers import AutoTokenizer
    sys.path.insert(0,str(BASE));from selection import prepare
    primary=next(r for r in map(json.loads,(BASE/"panel.jsonl").read_bytes().splitlines()) if r["task"]=="extraction")
    assert primary["id"]==CASE
    info=read(ROOT/"results/model_manifest"/(MODEL+".json"));assert info["sha"]==REV
    tok=AutoTokenizer.from_pretrained(info["path"],local_files_only=True,fix_mistral_regex=True)
    config=read(Path(info["path"])/"config.json")
    assert config["model_type"]=="mistral" and config.get("sliding_window") is None
    delivered={}
    with gzip.open(BASE/"diagnostics/delivered_text.jsonl.gz","rt",encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if r["id"]==CASE and r["mode"] in ARMS:delivered[r["mode"]]=r
    out={}
    for source in (BASE/"raw"/MODEL).glob("part_*_of_*.jsonl"):
        provenance=read(source.with_suffix(".protocol.json"))
        for r in map(json.loads,source.read_bytes().splitlines()):
            a=r["arm"]
            if r["id"]!=CASE or a not in ARMS:continue
            assert a not in out and r["index"]==0 and r["version"]==provenance["version"] and provenance["revision"]==REV
            assert provenance["cache"] is False and r["task"]=="extraction" and r["output_ids"]
            ids,meta=prepare(tok,primary,a)
            visible=delivered[a]["selected"];sha=hashlib.sha256(visible.encode()).hexdigest()
            assert sha==meta["selected_context_id"]==r["selection"]["selected_context_id"]==delivered[a]["selected_sha256"]
            message=primary["prefix"]+visible+primary["suffix"]
            independent=tok.apply_chat_template([dict(role="user",content=message)],tokenize=True,add_generation_prompt=True,enable_thinking=False)
            assert ids==independent and len(ids)==r["prompt_tokens"]
            n=len(ids);h=config["hidden_size"];d=config["head_dim"];heads=config["num_attention_heads"];g=config["num_key_value_heads"]
            per_block=n*(4*h*(heads+g)*d+6*h*config["intermediate_size"])+2*n*(n+1)*heads*d
            whole=per_block*config["num_hidden_layers"]+2*h*config["vocab_size"]
            assert whole==r["prefill_flops"]
            out[a]=dict(prompt_ids=ids,sha256_uint32_le=token_hash(ids),n=n,selected_source_sha256=sha,
                        expected_first_token=r["output_ids"][0],nominal_whole=whole,nominal_block=per_block,
                        primary_version=r["version"],primary_file=source.relative_to(ROOT).as_posix())
    assert set(out)==set(ARMS)
    result=dict(case=CASE,model=MODEL,revision=REV,layers=config["num_hidden_layers"],cache=False,
                measured="One batch-one first answer-token forward from the original full or task_half prompt.",arms=out)
    file=HERE/"inputs.json"
    if file.exists() and read(file)!=result:raise ValueError("Existing counter input registration does not match the primary records")
    file.write_text(json.dumps(result,separators=(",",":"))+"\n",encoding="utf-8")
    print(json.dumps({a:{k:v for k,v in out[a].items() if k!="prompt_ids"} for a in ARMS},indent=2))


if __name__=="__main__":build()
