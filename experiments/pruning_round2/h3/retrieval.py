"""Causal per-query-head historical page selection and paged FlashAttention-3."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"experiments/dynamic_head_kernel/flash3vendor/build/torch27-cxx11-cu128-x86_64-linux"))
from flash_attn3 import flash_attn_func,flash_attn_with_kvcache

def fa3(q,k,v):
    y=flash_attn_func(q,k,v,causal=True)
    return y[0] if isinstance(y,tuple) else y

def page_ids(q,k,page,cap,local,method):
    """Return [Q tiles, query heads, cap]. The first query is the only routing query."""
    _,n,h,d=q.shape
    g=k.shape[2];r=h//g;nt=n//page
    qt=q[0,cap*page::page].reshape(-1,g,r,d).permute(1,0,2,3).reshape(g,-1,d)
    keys=k[0].reshape(nt,page,g,d)
    if method=="landmark":
        centers=keys.mean(1).transpose(0,1)
        scores=torch.bmm(qt,centers.transpose(1,2))
    elif method=="bound":
        hi=keys.amax(1).permute(1,2,0);lo=keys.amin(1).permute(1,2,0)
        scores=torch.bmm(qt.clamp_min(0),hi)+torch.bmm(qt.clamp_max(0),lo)
    elif method=="recent":
        scores=torch.arange(nt,device=q.device,dtype=torch.float32)[None,None,:].expand(g,qt.shape[1],nt)
    else: raise ValueError(method)
    tile=torch.arange(cap,nt,device=q.device,dtype=torch.int32)
    key=torch.arange(nt,device=q.device,dtype=torch.int32)
    allowed=(key[None,:]>0)&(key[None,:]<=tile[:,None]-local)
    scores=scores.reshape(g,nt-cap,r,nt).permute(1,0,2,3).reshape(nt-cap,h,nt)
    historical=scores.masked_fill(~allowed[:,None,:],-float("inf")).topk(cap-1-local,dim=-1,sorted=False).indices.to(torch.int32)
    trailing=tile[:,None,None]+torch.arange(1-local,1,device=q.device,dtype=torch.int32)
    return torch.cat([torch.zeros_like(historical[:,:,:1]),historical,trailing.expand(-1,h,-1)],-1)

def retrieve(q,k,v,page=256,cap=8,local=3,method="landmark",return_plan=False):
    b,n,h,d=q.shape;g=k.shape[2];nt=n//page
    assert b==1 and n%page==0 and 0<local<cap-1
    if nt<=cap: return fa3(q,k,v)
    ids=page_ids(q,k,page,cap,local,method)
    physical=ids*g+(torch.arange(h,device=q.device,dtype=torch.int32)//(h//g))[None,:,None]
    def pack(x):return x[0].reshape(nt,page,g,d).transpose(1,2).contiguous().reshape(nt*g,page,1,d)
    qc=q[:,cap*page:].reshape(nt-cap,page,h,d).transpose(1,2).contiguous().reshape(-1,page,1,d)
    lens=torch.full((qc.shape[0],),cap*page,device=q.device,dtype=torch.int32)
    tail=flash_attn_with_kvcache(qc,pack(k),pack(v),cache_seqlens=lens,
              page_table=physical.reshape(-1,cap).contiguous(),causal=True,num_splits=1)
    if isinstance(tail,tuple):tail=tail[0]
    tail=tail.reshape(nt-cap,h,page,d).transpose(1,2).reshape(1,-1,h,d)
    out=torch.cat([fa3(q[:,:cap*page],k[:,:cap*page],v[:,:cap*page]),tail],1)
    return (out,ids) if return_plan else out

def pair_fraction(n,prefix,page,cap):
    assert prefix%page==0
    p=prefix//page
    skipped=max(0,p-cap)*(max(0,p-cap)+1)//2*page*page
    return 1-skipped/(n*(n+1)/2)
