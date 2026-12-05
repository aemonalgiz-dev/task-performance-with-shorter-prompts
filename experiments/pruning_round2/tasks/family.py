"""Run the same historical-page policy after each architecture's native Q/K transforms."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent/"h3"))
from retrieval import fa3, retrieve


def sync():
    for gpu in range(torch.cuda.device_count()):
        torch.cuda.synchronize(gpu)


def load(name):
    info = json.loads((ROOT/"results/model_manifest"/(name+".json")).read_text())
    cfg = AutoConfig.from_pretrained(info["path"],local_files_only=True)
    tokenizer_options = {"fix_mistral_regex":True} if name.startswith("Mistral-Small-") else {}
    tok = AutoTokenizer.from_pretrained(info["path"],local_files_only=True,**tokenizer_options)
    n = torch.cuda.device_count()
    devices = {"":0} if n == 1 else {"model.embed_tokens":0, "model.norm":n-1,
                                      "model.rotary_emb":0, "lm_head":n-1,
                                      **{f"model.layers.{i}":i*n//cfg.num_hidden_layers for i in range(cfg.num_hidden_layers)}}
    net = AutoModelForCausalLM.from_pretrained(info["path"],local_files_only=True,dtype=torch.bfloat16,
                                              device_map=devices,attn_implementation="sdpa").eval().requires_grad_(False)
    net.config.use_cache = net.generation_config.use_cache = False
    # Identical pointwise-MLP chunking in each arm bounds transients on the longest prompts.
    for block in net.model.layers:
        original=block.mlp.forward
        def chunk(x,inner=original):
            if x.size(1)<=8192:return inner(x)
            parts=[inner(part) for part in x.split(4096,dim=1)]
            if isinstance(parts[0],tuple):
                return torch.cat([p[0] for p in parts],1),torch.cat([p[1] for p in parts],0)
            return torch.cat(parts,1)
        block.mlp.forward=chunk
    st = SimpleNamespace(mode="stock",split=0,page=256,cap=8,local=3,observer=None,calls=0)
    native = ALL_ATTENTION_FUNCTIONS["sdpa"]
    layers = set(block.self_attn for block in net.model.layers)
    def attention(module,q,k,v,mask,dropout=0.,scaling=None,**kw):
        if module not in layers:
            return native(module,q,k,v,mask,dropout=dropout,scaling=scaling,**kw)
        st.calls += 1
        window = kw.get("sliding_window") or getattr(module,"sliding_window",None)
        if st.mode == "stock" or window or getattr(module,"attention_type",None)=="sliding_attention":
            return native(module,q,k,v,mask,dropout=dropout,scaling=scaling,**kw)
        if cfg.model_type=="llama" and q.size(-2)<=2048:
            # A 512-token DeepSeek parity probe found one numerically sensitive position.
            # Keep the checkpoint's own SDPA backend on short sequences for both arms.
            z,_=native(module,q,k,v,mask,dropout=dropout,scaling=scaling,**kw)
            s=st.heads.get(module.layer_idx) if st.mode=="heads" else None
            if s is not None:
                ix=s["indices"];s["indices"]=None
                active=torch.zeros(z.shape[:-1],device=z.device,dtype=torch.bool).scatter_(-1,ix,True)
                z=z*active[...,None]+s["offset"].view(1,1,z.size(-2),z.size(-1))
            return z,None
        assert not dropout and q.size(0)==1 and q.size(-2)==k.size(-2)
        assert scaling is None or math.isclose(scaling,q.size(-1)**-.5,rel_tol=1e-5)
        with torch.cuda.device(q.device):
            return routed(module,q,k,v)
    def routed(module,q,k,v):
        q,k,v = (a.transpose(1,2) for a in (q,k,v))
        split = min(st.split,q.size(1))//st.page*st.page
        if st.observer is not None:
            st.observer(module.layer_idx,q,k,split)
        if st.mode == "heads":
            router = st.heads.get(module.layer_idx)
            if router is None:
                return fa3(q,k,v),None
            from native_token import native_token
            indices = router["indices"]
            router["indices"] = None
            z = native_token(q.contiguous(),k.contiguous(),v.contiguous(),indices,block=256,head_ids=True)
            if getattr(st,"kernel_checks",None) is not None and module.layer_idx not in st.kernel_checks:
                mask=torch.zeros(q.shape[:-1],device=q.device,dtype=torch.bool).scatter_(-1,indices,True)
                target=fa3(q,k,v)*mask[...,None]
                rel=float((z-target).float().norm()/target.float().norm().clamp_min(1e-8))
                st.kernel_checks[module.layer_idx]=dict(relative_l2=rel,tokens=q.size(1),
                    max_absolute=float((z-target).abs().max()))
                if rel>.025:raise RuntimeError(f"Physical head kernel mismatch at layer {module.layer_idx}: {rel}")
            return z + router["offset"].view(1,1,q.size(2),q.size(3)),None
        if st.mode=="dense" or split <= st.cap*st.page:
            return fa3(q,k,v),None
        assert st.mode=="pages"
        out = retrieve(q[:,:split],k[:,:split],v[:,:split],st.page,st.cap,st.local,"landmark")
        if split<q.size(1):
            out = torch.cat((out,fa3(q[:,split:],k,v)),1)
        return out,None
    ALL_ATTENTION_FUNCTIONS.register("sdpa",attention)
    return net,tok,st,dict(info,tokenizer_options=tokenizer_options,mlp_chunk="4096 when sequence exceeds 8192",
        short_attention="Original SDPA up to 2048 tokens; matched head masks on short quality probes" if cfg.model_type=="llama" else "FA3")


def encode(tok,row):
    text = row["context"]+"\n\n"+row["query"]
    chat = tok.apply_chat_template([dict(role="user",content=text)],tokenize=False,
                                   add_generation_prompt=True,enable_thinking=False)
    ids = tok.encode(chat,add_special_tokens=False)
    suffix = len(tok.encode(row["query"],add_special_tokens=False))+256
    return ids,max(0,len(ids)-suffix)//256*256


def forward(net,x,positions=1):
    if isinstance(positions,torch.Tensor):
        r=net.model(x,past_key_values=None,use_cache=False)
        assert r.past_key_values is None
        hidden=r.last_hidden_state
        return net.lm_head(hidden.index_select(1,positions.to(hidden.device)))[0]
    r=net(x,past_key_values=None,use_cache=False,logits_to_keep=positions)
    assert r.past_key_values is None
    return r.logits[0]


def parity(net,st,ids):
    evidence=[]
    for n in (512,min(len(ids),6144)):
        x=torch.tensor([ids[:n]],device=net.device)
        pos=torch.arange(0,n,max(1,n//16),device=net.device)
        st.mode="stock"; z=forward(net,x,pos).float()
        st.mode="dense"; h=forward(net,x,pos).float()
        p=z.log_softmax(-1);q=h.log_softmax(-1)
        kl=(p.exp()*(p-q)).sum(-1)
        evidence.append(dict(tokens=x.size(1),positions=len(pos),mean_kl=float(kl.mean()),
                       max_kl=float(kl.max()),top1_agreement=float((z.argmax(-1)==h.argmax(-1)).float().mean())))
    if st.calls<net.config.num_hidden_layers*4 or max(e["mean_kl"] for e in evidence)>.01:
        raise RuntimeError(f"Dense kernel parity failed: {evidence} calls={st.calls}")
    return evidence
