"""Verify the manuscript figure data against the saved generations and draw vector figures."""
from collections import Counter
import hashlib
import json
from math import isclose
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
MISTRAL = "Mistral-Small-24B-Instruct-2501"
TASKS = {"trec": "Question classification", "multi_news": "News summarization",
         "lcc": "Next-line code", "extraction": "Receipt extraction"}
INK = "#25323a"
GRAY = "#647584"
TEAL = "#136b70"
GRID = "#dce2e4"
matplotlib.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.6, "text.color":INK,
                            "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
                            "svg.fonttype":"path", "svg.hashsalt":"context-task-paper-figures"})


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def collected():
    primary = read(STUDY/"report/summary.json")
    assert primary["status"]=="final" and primary["completed"]==primary["expected"]==1792
    models = primary["models"]
    raw = {}
    for model in models:
        for path in sorted((STUDY/"raw"/model).glob("part_*_of_*.jsonl")):
            for r in rows(path):
                key = (model,r["id"],r["arm"])
                assert key not in raw
                raw[key] = r
    assert len(raw)==1792
    return primary, raw


def savings(primary,raw):
    out = []
    for task in TASKS:
        arm = primary["selection"]["tasks"][task]["selected"]
        pooled = primary["splits"]["held_out"][task]["pooled"]
        ids = pooled["ids"]
        assert len(ids)==16 and pooled["observations"]==len(ids)*len(primary["models"])==64
        paired = pooled["paired"][arm+"_vs_full"]
        seed = int.from_bytes(hashlib.sha256("|".join(ids).encode()).digest()[:8],"big")
        draws = np.random.default_rng(seed).multinomial(16,[1/16]*16,size=primary["bootstrap_draws"])/16
        values = []
        for field,metric in (("seconds","request_saved_pct"),("matrix_flops","matrix_flops_saved_pct")):
            base,selected = (np.array([np.mean([raw[m,i,a][field] for m in primary["models"]]) for i in ids])
                             for a in ("full",arm))
            point = 100*(1-selected.sum()/base.sum())
            ci = np.quantile(100*(1-(draws@selected)/(draws@base)),[.025,.975])
            assert isclose(point,paired[metric]["value"],abs_tol=1e-8)
            assert np.allclose(ci,paired[metric]["ci95"],atol=1e-8)
            values.append((point,*ci))
        out.append(values)
    return np.asarray(out)


def bare(text):
    lines=text.strip().splitlines()
    fence="```"
    if (len(lines)>=3 and lines[0].rstrip().casefold() in (fence+"json",fence) and lines[-1].strip()==fence
            and all(l.strip()!=fence for l in lines[1:-1])):
        return "\n".join(lines[1:-1])
    return text


def exact(text, gold):
    def unique(keys):
        if len(keys)!=len(dict(keys)):raise ValueError("duplicate key")
        return dict(keys)
    try:
        parsed = json.loads(text,object_pairs_hook=unique)
    except (ValueError,TypeError):
        return False
    if not isinstance(parsed,list) or not all(isinstance(r,dict) for r in parsed):
        return False
    # Canonical JSON preserves field types and lets the record order vary.
    canonical=lambda records:Counter(json.dumps(r,sort_keys=True,ensure_ascii=False) for r in records)
    return canonical(parsed)==canonical(gold)


def extraction(primary,raw):
    arms=("full","task_half")
    receipt_data=primary["splits"]["held_out"]["extraction"]["by_model"][MISTRAL]
    receipts={r["id"]:r for r in rows(STUDY/"panel.jsonl") if r["task"]=="extraction"}
    transit={r["id"]:r for r in rows(STUDY/"transfer/panel.jsonl") if r["task"]=="extraction"}
    scores=read(STUDY/"transfer/report/summary.json")["tasks"]["extraction"]["diagnostics"]
    traw={}
    for path in sorted((STUDY/"transfer/raw"/MISTRAL).glob("fold_*.jsonl")):
        for r in rows(path):
            if r["task"]=="extraction":
                k=(r["id"],r["arm"])
                assert k not in traw
                traw[k]=r["output"]
    assert len(traw)==48 and len(receipt_data["ids"])==16 and len(transit)==24
    pairs=[]
    for a in arms:
        row=[]
        for panel,ids in ((receipts,receipt_data["ids"]),(transit,list(transit))):
            texts=[(raw[MISTRAL,i,a]["output"] if panel is receipts else traw[i,a],panel[i]["answers"][0]) for i in ids]
            strict=sum(exact(text,gold) for text,gold in texts)
            valid=sum(exact(bare(text),gold) for text,gold in texts)
            assert strict==0
            ref=(receipt_data["absolute"][a]["content_only_exact"]*len(ids) if panel is receipts else scores[a]["fence_stripped_exact"])
            assert isclose(valid,ref)
            row.append((valid,len(ids)))
        pairs.append(row)
    return pairs


def frame(ax,limits,ticks):
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.tick_params(axis="both",length=0,pad=4,labelsize=8)
    ax.grid(axis="x",color=GRID,linewidth=.55,zorder=0)
    ax.axvline(0,color="#8e9ba1",lw=.75,zorder=1)
    for side in ax.spines.values():side.set_visible(False)


def save(fig,path):
    fig.savefig(path,format="svg",metadata={"Date":None})
    plt.close(fig)


def draw_savings(values):
    fig,axes=plt.subplots(1,2,figsize=(6.9,2.38),sharey=True)
    fig.subplots_adjust(left=.235,right=.992,bottom=.265,top=.83,wspace=.14)
    y=np.arange(len(TASKS))
    for j,(ax,title,color) in enumerate(zip(axes,("Measured request time","Modeled matrix FLOPs"),(TEAL,GRAY))):
        frame(ax,(-3,77),[0,20,40,60])
        ax.barh(y,values[:,j,0],height=.45,color=color,zorder=2)
        for i,(v,low,high) in enumerate(values[:,j,:]):
            ax.plot([low,high],[i,i],color=INK,lw=.95,zorder=3)
            ax.vlines([low,high],i-.09,i+.09,color=INK,lw=.8,zorder=3)
            ax.text(high+2.2,i,f"{v:.1f}",ha="left",va="center",fontsize=8.4)
        ax.set_ylim(3.5,-.5)
        ax.set_title(title,loc="left",fontweight="bold",fontsize=10.2,pad=8)
    axes[0].set_yticks(y,list(TASKS.values()))
    fig.text(.61,.065,"Savings relative to full context (%)",ha="center",fontsize=8.7)
    save(fig,HERE/"task_savings.svg")


def draw_extraction(pairs):
    fig,axes=plt.subplots(1,2,figsize=(6.9,2.20),sharey=True)
    fig.subplots_adjust(left=.19,right=.968,bottom=.32,top=.81,wspace=.15)
    for j,(ax,title) in enumerate(zip(axes,("Synthetic receipts","MBTA timetables"))):
        frame(ax,(0,100),[0,25,50,75,100])
        ax.set_title(title,loc="left",fontweight="bold",fontsize=10.2,pad=8)
        for i,color in enumerate((GRAY,TEAL)):
            n,total=pairs[i][j];pct=100*n/total
            ax.barh(i,pct,height=.42,color=color,zorder=2)
            ax.text(pct+2.5,i,f"{n}/{total}",va="center",ha="left",fontsize=9.3)
        ax.set_ylim(1.6,-.6)
    axes[0].set_yticks([0,1],["Full context","Task-aware half"])
    fig.text(.58,.10,"Exact record sets after removing a Markdown fence (%)",ha="center",fontsize=8.7)
    save(fig,HERE/"extraction_exact.svg")


if __name__=="__main__":
    main_report, primary_rows=collected()
    draw_savings(savings(main_report,primary_rows))
    draw_extraction(extraction(main_report,primary_rows))
