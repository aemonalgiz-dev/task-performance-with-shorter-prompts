"""Estimate primary-panel inference matrix FLOPs at recorded lengths; no GPU or profiler required."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np

HERE = Path(__file__).resolve().parent
HOSTS = {
    "llama": ("model.json","primary/original.jsonl","llama.py"),
    "olmo": ("model.json","primary.jsonl","olmo2.py"),
    "glm": ("manifest.json","main.jsonl","glm4_moe.py"),
    "deepseek": ("model.json","primary.jsonl","deepseek_v2.py"),
}
VLLM = "https://github.com/vllm-project/vllm/blob/v0.18.1/vllm/model_executor/"
COMPONENTS = ("attention_projections","qk_and_av","dense_mlp","routed_mlp","shared_mlp","router","vocabulary")
EXPLANATION = {
    "unit":"One real multiply-add is two FLOPs. Counts represent logical matrix products of the whole model across all heads and active experts, counting each product once. Tensor-parallel replication and redundant execution are excluded.",
    "stages":"Prefill processes each of P prompt tokens once, with one vocabulary projection on its final token. Producing G>=1 output tokens requires G-1 cached forward steps, each with one vocabulary projection. No prompt logprobs or speculative decode.",
    "attention":"GQA uses the actual Q/K/V/output projection widths. Each admitted query-key pair contributes one score dot and one value accumulation per query head. OLMo uses 48 sliding layers with at most 4096 keys per query and 16 full-attention layers.",
    "mlp":"Three SwiGLU matrix multiplies. Dense layers execute one full-width MLP. Each MoE layer executes its selected top-k expert MLPs, always-active shared expert widths and the dense router projection over all routed experts. Unselected and optional multi-token prediction layers contribute zero.",
    "mla":"DeepSeek's canonical prefill uses compressed Q/KV input projections, separate non-RoPE and RoPE Q/K dimensions, expanded KV and V head dimensions. The main decode estimate uses vLLM's documented latent-cache score/value dimensions Lkv+R and Lkv. Alternative totals quantify expanded-KV decode and an idealized 4096-token chunk reconstruction schedule; actual MLA scheduler choices, recomputation and hardware instruction counts were not profiled.",
    "omissions":"Embedding lookups, bias/adds, normalization, nonlinearities, RoPE, softmax, top-k expert selection, CPU selector/tokenization, memory movement, communication, tensor-core tile/padding work and kernel dispatch are excluded. These are arithmetic estimates rather than counter measurements, energy or latency.",
    "uncertainty":"For a fixed set of recorded lengths, arithmetic totals are deterministic conditional on the execution model. Time and throughput come from separate experiments. Savings intervals resample whole source documents within each task (200000 draws, seed 843013), preserving each task's question weight.",
}


def causal_pairs(length, window=None):
    """Inclusive causal edges for queries 1..length, capped at window visible keys."""
    size = min(length,window) if window else length
    return size*(size+1)//2 + (length-size)*size


def widths(cfg):
    hidden, layers = cfg["hidden_size"],cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    moe = bool(cfg.get("n_routed_experts"))
    expert_layers = sum(i >= cfg["first_k_dense_replace"] and i % cfg.get("moe_layer_freq",1) == 0
                        for i in range(layers)) if moe else 0
    layer_types = cfg.get("layer_types",["full_attention"]*layers)
    assert len(layer_types)==layers and set(layer_types)<= {"full_attention","sliding_attention"}
    sliding = layer_types.count("sliding_attention")
    active = cfg.get("num_experts_per_tok",0)
    shared = cfg.get("n_shared_experts") or 0
    expert_width = cfg.get("moe_intermediate_size",0)
    linear = dict(dense_mlp=6*hidden*cfg["intermediate_size"]*(layers-expert_layers),
                  routed_mlp=6*hidden*expert_width*active*expert_layers,
                  shared_mlp=6*hidden*expert_width*shared*expert_layers,
                  router=2*hidden*(cfg.get("n_routed_experts") or 0)*expert_layers)
    if "kv_lora_rank" in cfg:
        rq,rkv = cfg["q_lora_rank"],cfg["kv_lora_rank"]
        nope,rope,val = cfg["qk_nope_head_dim"],cfg["qk_rope_head_dim"],cfg["v_head_dim"]
        # Q-down/Q-up, KV-down (+ rotary K), KV-up, then output.
        q_up = rq*heads*(nope+rope)
        kv_up = rkv*heads*(nope+val)
        proj = hidden*rq + q_up + hidden*(rkv+rope) + kv_up + heads*val*hidden
        # Absorbed decode moves the K-up and V-up transposes to Q and output.
        # Each has the same per-token FLOP count as its prefill counterpart.
        pre_pair,dec_pair = 2*heads*(nope+rope+val),2*heads*(2*rkv+rope)
        extra = 2*kv_up*layers
    else:
        hd = cfg.get("head_dim") or hidden//heads
        kv_heads = cfg["num_key_value_heads"]
        proj = hidden*(heads*hd + 2*kv_heads*hd) + heads*hd*hidden
        pre_pair = dec_pair = 4*heads*hd
        extra = 0
    linear["attention_projections"] = 2*proj*layers
    return dict(per_token_matrix_flops=linear, prefill_flops_per_head_summed_pair=pre_pair,
        decode_flops_per_head_summed_pair=dec_pair, dense_layers=layers-expert_layers,
        moe_layers=expert_layers,full_attention_layers=layers-sliding,sliding_attention_layers=sliding,
        sliding_window=cfg.get("sliding_window"),vocabulary_per_logit_position=2*hidden*cfg["vocab_size"],
        mla_prior_token_reexpansion_flops=extra)


def request_cost(p,g,w):
    if p<1 or g<1: raise ValueError(f"Unexpected recorded prompt/output lengths {p}/{g}")
    dec = g-1
    def edges(n):
        return (w["full_attention_layers"]*causal_pairs(n) +
                w["sliding_attention_layers"]*causal_pairs(n,w["sliding_window"]))
    pre_edges,dec_edges = edges(p),edges(p+dec)-edges(p)
    def stage(n, pairs, per_pair, logits):
        costs={k:v*n for k,v in w["per_token_matrix_flops"].items()}
        costs.update(qk_and_av=pairs*per_pair,vocabulary=w["vocabulary_per_logit_position"]*logits)
        return costs
    pre=stage(p,pre_edges,w["prefill_flops_per_head_summed_pair"],1)
    post=stage(dec,dec_edges,w["decode_flops_per_head_summed_pair"],dec)
    pre_total,dec_total=sum(pre.values()),sum(post.values())
    values={"prompt_tokens":p,"output_tokens":g,"incremental_decode_tokens":dec,
            "unwindowed_prefill_causal_pairs":causal_pairs(p),
            "prefill_layerwise_causal_pairs":pre_edges,"decode_layerwise_causal_pairs":dec_edges,
            "prefill":pre_total,"decode":dec_total,"total":pre_total+dec_total}
    for name in COMPONENTS:
        values["prefill_"+name]=pre[name]
        values["decode_"+name]=post[name]
    if w["mla_prior_token_reexpansion_flops"]:
        # Context already processed at the start of each 4096-token scheduler chunk.
        # No concurrency or prefix hits; shorter internal/admitted chunks change this.
        prefix_revisits=sum(range(4096,p,4096))
        extra=prefix_revisits*w["mla_prior_token_reexpansion_flops"]
        values["mla_chunk4096_refill_extra"]=extra
        values["mla_prefill_with_chunk_reconstruction"]=pre_total+extra
        values["mla_total_with_chunk_reconstruction"]=pre_total+dec_total+extra
        values["mla_total_with_expanded_decode"]=pre_total+dec_total+dec_edges*(
            w["prefill_flops_per_head_summed_pair"]-w["decode_flops_per_head_summed_pair"])
    return values


def paired_ci(by_question):
    # Reuse each document's entire question group within its domain.
    strata=defaultdict(lambda:defaultdict(list))
    for (task,doc),costs in by_question: strata[task][doc].append(costs)
    draws=200000
    rng=np.random.default_rng(843013)
    sums=np.zeros((draws,4))
    for task,docs in sorted(strata.items()):
        groups=[np.array(docs[k],dtype=np.float64) for k in sorted(docs)]
        sizes=np.array([len(x) for x in groups])
        grouped=np.array([x.sum(0) for x in groups])
        for start in range(0,draws,5000):
            weights=rng.multinomial(len(docs),[1/len(docs)]*len(docs),size=5000)
            sums[start:start+len(weights)] += (weights@grouped)/(weights@sizes)[:,None]*sum(sizes)
    return {metric:(100*np.quantile(1-sums[:,i+1]/sums[:,i],[.025,.975])).tolist()
            for metric,i in [("prefill",0),("total",2)]}


def family(name,previous):
    manifest_file,raw_file,source=HOSTS[name]
    manifest=json.loads((HERE/name/manifest_file).read_text())
    url=f"https://huggingface.co/{manifest['model']}/resolve/{manifest['sha']}/config.json"
    native=Path(manifest["path"])/"config.json"
    saved=previous.get(name,{})
    if native.is_file():
        buf=native.read_bytes()
    elif saved.get("model_sha")==manifest["sha"] and "native_config" in saved:
        buf=None
    else:
        with urlopen(url,timeout=30) as f: buf=f.read()
    cfg=json.loads(buf) if buf is not None else saved["native_config"]
    w=widths(cfg)
    result={"model":manifest["model"],"model_sha":manifest["sha"],"config_url":url,
            "config_sha256":sha256(buf).hexdigest() if buf is not None else saved["config_sha256"],
            "native_config":cfg,"matrix_dimensions":w,"model_implementation":VLLM+"models/"+source}
    if name=="deepseek":
        result["attention_implementation"]=VLLM+"layers/attention/mla_attention.py"
    raw_path=HERE/name/raw_file
    result["raw_file"]=raw_path.relative_to(HERE).as_posix()
    raw=raw_path.read_bytes() if raw_path.exists() else b""
    records=[json.loads(l) for l in raw.splitlines() if l.strip()]
    result["raw_rows_observed"]=len(records)
    if len(records)<960:
        result["status"]="awaiting_complete_320_question_panel"
        return result
    assert len(records)==960
    by={}
    for row in records:
        assert row["model_sha"]==manifest["sha"]
        key=(row["id"],row["mode"])
        if key in by: raise ValueError("Duplicate question and arm")
        by[key]=row
    ids=sorted({k[0] for k in by})
    assert len(ids)==320 and {k[1] for k in by}=={"adaptive","full","bm25"}
    modes={m:Counter() for m in ("full","adaptive","bm25")}
    samples=[]
    for i in ids:
        rows={m:by[i,m] for m in modes}
        if any("skipped" in r for r in rows.values()): continue
        seen={(r["kind"],r["context_id"]) for r in rows.values()}
        assert len(seen)==1
        costs={m:request_cost(r["n_prompt"],r["n_new"],w) for m,r in rows.items()}
        for m,c in costs.items(): modes[m].update(c)
        f,a=costs["full"],costs["adaptive"]
        samples.append((seen.pop(),[f["prefill"],a["prefill"],f["total"],a["total"]]))
    n=len(samples)
    result.update(status="complete",raw_sha256=sha256(raw).hexdigest(),paired_questions=n,
        sum_over_requests={m:dict(v) for m,v in modes.items()},
        mean_per_request={m:{k:v/n for k,v in cnt.items()} for m,cnt in modes.items()})
    full,adaptive=modes["full"],modes["adaptive"]
    result["adaptive_savings_percent"]={k:100*(1-adaptive[k]/v) for k,v in full.items() if v}
    result["paired_ci95_savings_percent"]=paired_ci(samples)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"flops.json")
    parser.add_argument("--require-complete",action="store_true")
    args=parser.parse_args()
    previous=json.loads(args.out.read_text()).get("families",{}) if args.out.exists() else {}
    result={k:family(k,previous) for k in HOSTS}
    if args.require_complete and any(v["status"]!="complete" for v in result.values()):
        raise SystemExit("Incomplete primary study data")
    tmp=args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"methods":EXPLANATION,"families":result},indent=2))
    tmp.replace(args.out)
    for k,v in result.items():
        s=v.get("adaptive_savings_percent",{})
        print(k,v["status"],{m:round(s[m],4) for m in ("prefill","total") if m in s})

if __name__=="__main__":
    main()

