"""Audit source text actually passed to native chat, independently of generation or weights."""
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE))
from selection import prepare
from panel import digest,raw_json

MODES=("full","paper","bm25_half","task_half","headtail_half")
MODEL="Mistral-Small-24B-Instruct-2501"
RECEIPT=re.compile(r"^Receipt (R-\d+) \| depot ([^|]+?) \| status ([^|]+?) \| supplier ([^|]+?) \| units (\d+) \| dock (\d+)$")
HEADING=re.compile(r"(?m)^Passage \d+:[ \t]*\r?\n")
EXAMPLE=re.compile(r"(?m)^Question:[^\n]*\nType:[ \t]*([^\n\r]+)")
WORDS=re.compile(r"[^\W_]+(?:['’][^\W_]+)?",re.UNICODE)


class Capture:
    def __init__(self,tok):self.tok=tok;self.message=None
    def __getattr__(self,name):return getattr(self.tok,name)
    def __call__(self,*a,**kw):return self.tok(*a,**kw)
    def apply_chat_template(self,messages,*a,**kw):
        assert len(messages)==1 and messages[0]["role"]=="user"
        self.message=messages[0]["content"]
        return self.tok.apply_chat_template(messages,*a,**kw)


def ledgers(r,src):
    records={}
    for l in r["context"].splitlines()[1:]:
        hit=RECEIPT.fullmatch(l);assert hit
        id,depot,status,supplier,units,dock=hit.groups()
        records[id]=dict(depot=depot,status=status,supplier=supplier,units=int(units),full=l)
    if r["metadata"]["mode"]=="lookup_ids":
        wanted=set(re.findall(r"R-\d+",r["query"]))
    else:
        cond=re.search(r"depot is (\w+) and whose status is (\w+)",r["query"]);assert cond
        wanted={id for id,info in records.items() if (info["depot"],info["status"])==cond.groups()}
    assert wanted=={v["id"] for v in r["answers"][0]}
    obs=[]
    for id in sorted(wanted):
        f=records[id]
        candidate=re.search(re.escape(id)+r"(?!\d)([^\n\r]*)",src)
        text=candidate.group(1) if candidate else ""
        # Prevent linking fields across an inserted boundary or into a different record.
        text=re.split(r"Receipt R-\d+",text)[0]
        present=lambda key,v:re.search(r"\b"+key+r" "+re.escape(str(v))+r"(?![\w.-])",text) is not None
        fields={k:present(k,f[k]) for k in ("depot","status","supplier","units")}
        predicate=bool(candidate) and (r["metadata"]["mode"]=="lookup_ids" or (fields["depot"] and fields["status"]))
        sufficient=predicate and fields["supplier"] and fields["units"]
        obs.append(dict(id=id,id_in_source=bool(candidate),predicate_present=predicate,sufficient=sufficient,full_line=f["full"] in src,fields=fields))
    return dict(subtype=r["metadata"]["mode"],record_targets=len(obs),record_sufficient=sum(x["sufficient"] for x in obs),
                all_targets_sufficient=all(x["sufficient"] for x in obs),targets=obs,
                matched_full_source_records=sum(v["full"] in src for v in records.values()),total_source_records=len(records))


def words(t):return WORDS.findall(t.casefold())
def eight(ws):return set(tuple(ws[i:i+8]) for i in range(len(ws)-7))


def news(r,src):
    parts=HEADING.split(r["context"]);assert not parts[0].strip() and len(parts)>1
    bodies=parts[1:]
    anchors=[]
    for body in bodies:
        w=words(body)
        anchors.append(list(dict.fromkeys(tuple(w[i:i+8]) for i in range(0,len(w)-7,8))))
    multi=Counter(anchor for body in bodies for anchor in eight(words(body)))
    selected=eight(words(src));details=[]
    for i,a in enumerate(anchors):
        unique=[x for x in a if multi[x]==1]
        kept=sum(x in selected for x in unique)
        details.append(dict(article=i+1,total_anchors=len(unique),kept_anchors=kept,represented=bool(kept),
                            first_anchor=unique[0] in selected if unique else None,full_verbatim=bodies[i].strip() in src))
    return dict(article_count=len(bodies),assessable=sum(v["total_anchors"]>0 for v in details),articles=details,
                all_assessable_articles_represented=all(v["represented"] for v in details if v["total_anchors"]))


def trec(r,src):
    found=list(EXAMPLE.finditer(r["context"]));assert found
    labels={m.group(1).strip() for m in found}
    kept=[(i,m.group(1).strip()) for i,m in enumerate(found) if m.group(0) in src]
    kept_labels={v for i,v in kept}
    return dict(total_examples=len(found),complete_examples=len(kept),complete_example_indices=[i for i,v in kept],
                total_unique_labels=len(labels),unique_labels_retained=len(kept_labels),reference_label_among_complete_examples=any(ref in kept_labels for ref in r["answers"]),
                reference_label_among_source_examples=any(ref in labels for ref in r["answers"]))


def code(r,src,tok):
    original=r["context"];sub=r["metadata"]["dataset"]
    aa=tok.encode(original,add_special_tokens=False);bb=tok.encode(src,add_special_tokens=False)
    tail=0
    for x,y in zip(reversed(aa),reversed(bb)):
        if x!=y:break
        tail+=1
    return dict(subtype=sub,source_tokens=len(aa),contiguous_editable_suffix_tokens=tail,
                editable_last_128_tokens=tail>=min(len(aa),128),
                cursor_policy="unmodified protected current file" if sub=="repobench-p" else "current file inside editable source",
                complete_cursor_last128=True if sub=="repobench-p" else tail>=min(len(aa),128))


def summarize(task,rows):
    mean=lambda name:statistics.mean(float(v[name]) for v in rows)
    def ratio(a,b):return sum(v[a] for v in rows)/sum(v[b] for v in rows)
    out=dict(n=len(rows),mean_retained_source_fraction=statistics.mean(v["retained_tokens"]/v["source_tokens"] for v in rows))
    if task=="extraction":
        out.update(all_targets_sufficient_rate=mean("all_targets_sufficient"),target_record_sufficiency=ratio("record_sufficient","record_targets"),
                   record_coverage=ratio("matched_full_source_records","total_source_records"),
                   target_records=sum(v["record_targets"] for v in rows),sufficient_records=sum(v["record_sufficient"] for v in rows))
    elif task=="multi_news":
        arts=[a for v in rows for a in v["articles"] if a["total_anchors"]]
        out.update(all_assessable_articles_represented_rate=mean("all_assessable_articles_represented"),articles=sum(v["article_count"] for v in rows),
                   assessable_articles=len(arts),article_representation=statistics.mean(float(a["represented"]) for a in arts),
                   original_lead_anchor_kept=statistics.mean(float(a["first_anchor"]) for a in arts),
                   retained_article_anchors=sum(a["kept_anchors"] for a in arts)/sum(a["total_anchors"] for a in arts))
    elif task=="trec":
        out.update(complete_example_fraction=ratio("complete_examples","total_examples"),distinct_label_fraction=ratio("unique_labels_retained","total_unique_labels"),
                   gold_label_present_rate=mean("reference_label_among_complete_examples"),original_gold_label_present_rate=mean("reference_label_among_source_examples"))
    else:out.update(cursor_has_last_128_rate=mean("complete_cursor_last128"),editable_last_128_rate=mean("editable_last_128_tokens"),
                    median_contiguous_editable_suffix_tokens=statistics.median(v["contiguous_editable_suffix_tokens"] for v in rows))
    return out


def main():
    raw=(BASE/"panel.jsonl").read_bytes();rows=list(map(json.loads,raw.splitlines()))
    model=json.loads((ROOT/f"results/model_manifest/{MODEL}.json").read_text())
    tok=AutoTokenizer.from_pretrained(model["path"],local_files_only=True,fix_mistral_regex=True)
    wrapper=Capture(tok);results=[];ordinal=Counter()
    with gzip.open(HERE/"delivered_text.jsonl.gz","wt",encoding="utf8") as delivered,(HERE/"evidence.jsonl").open("w",encoding="utf8") as evidence:
        for j,r in enumerate(rows):
            t=r["task"];i=ordinal[t];ordinal[t]+=1
            # Neither references nor any oracle metadata are passed to a selector.
            blind={k:r[k] for k in ("id","task","context","prefix","suffix","query","retrieval_query")}
            for mode in MODES:
                ids,meta=prepare(wrapper,blind,mode)
                message=wrapper.message;pre,post=r["prefix"],r["suffix"]
                assert message.startswith(pre) and message.endswith(post)
                src=message[len(pre):len(message)-len(post) if post else None]
                assert digest(src)==meta["selected_context_id"] and len(ids)==meta["n_prompt"]
                if mode=="full":assert src==r["context"]
                metrics=(ledgers(r,src) if t=="extraction" else news(r,src) if t=="multi_news" else trec(r,src) if t=="trec" else code(r,src,tok))
                if mode=="full":
                    if t=="extraction":assert metrics["all_targets_sufficient"]
                    elif t=="trec":assert metrics["total_examples"]==metrics["complete_examples"]
                    elif t=="lcc":assert metrics["complete_cursor_last128"]
                    else:assert metrics["all_assessable_articles_represented"]
                rec=dict(id=r["id"],task=t,task_index=i,mode=mode,split="development" if i%4 in (0,3) else "holdout",
                         source_tokens=meta["full_context_tokens"],retained_tokens=meta["retained_context_tokens"],
                         selected_sha256=meta["selected_context_id"],fallback=meta["fallback"],**{k:v for k,v in metrics.items() if k!="source_tokens"})
                results.append(rec);evidence.write(json.dumps(rec)+"\n")
                delivered.write(json.dumps(dict(id=r["id"],mode=mode,selected_sha256=rec["selected_sha256"],selected=src,source_token_spans=meta.get("source_token_spans")))+"\n")
            if (j+1)%32==0:print(j+1,len(rows),flush=True)
    groups={}
    for scope,subset in (("all64",results),("scheduled32",[r for r in results if r["task_index"]<32]),("holdout16",[r for r in results if r["task_index"]<32 and r["split"]=="holdout"])):
        groups[scope]={}
        for t in ("extraction","multi_news","trec","lcc"):
            for subtype in (["all","lookup_ids","filter_fields"] if t=="extraction" else ["all","lcc","repobench-p"] if t=="lcc" else ["all"]):
                key=t if subtype=="all" else t+"/"+subtype
                groups[scope][key]={m:summarize(t,[r for r in subset if r["task"]==t and r["mode"]==m and (subtype=="all" or r["subtype"]==subtype)]) for m in MODES}
    raw_json(HERE/"summary.json",dict(tokenizer=model["model"],tokenizer_revision=model["sha"],fix_mistral_regex=True,panel_sha256=hashlib.sha256(raw).hexdigest(),
                    selection_sha256=hashlib.sha256((BASE/"selection.py").read_bytes()).hexdigest(),groups=groups,
                    interpretation="Record sufficiency requires the query filter/ID and the typed answer fields on the same delivered source record. News coverage is an article-unique contiguous 8-word anchor proxy, not correctness. TREC examples are verbatim question-label pairs. Code distinguishes the actual cursor from editable cross-file source tails.",
                    raw_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (HERE/"delivered_text.jsonl.gz",HERE/"evidence.jsonl")}))
if __name__=="__main__":main()
