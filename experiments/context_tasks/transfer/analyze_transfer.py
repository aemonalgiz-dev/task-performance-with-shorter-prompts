"""Report fully paired transfer contrasts with uncertainty for each task."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import numpy as np

from panel_transfer import FIELDS, score, strict_object
from run_transfer import HERE, MODEL, REGISTRY, digest, read_protocol

ARMS=("full","task_half")
DRAWS=50000
SEED=297146
NUMBER=re.compile(r"(?<![\w.])(?P<sign>[-+]?)(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?P<pct>\s*(?:%|percent\b))?",re.IGNORECASE)
TIME=re.compile(r"(?:[01]\d|2\d):[0-5]\d:[0-5]\d$")
FENCE=re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$",re.IGNORECASE|re.DOTALL)


def numbers(text):
    return {str(Decimal((m["sign"] or "")+m["num"].replace(",","")).normalize())+("%" if m["pct"] else "") for m in NUMBER.finditer(text)}


def details(case,raw):
    answer=raw["output"];s=raw["selection"]
    data=score(case,answer)
    if not math.isclose(data["score"],raw["score"],abs_tol=1e-10):
        raise ValueError(f"Stored score differs from recomputation for {case['id']}")
    data.update(seconds=raw["seconds"],ttft=raw["first_seconds"],prefill_flops=raw["prefill_flops"],whole_request_flops=raw["matrix_flops"],
                source_tokens=s["retained_context_tokens"],prompt_tokens=raw["prompt_tokens"],prep_seconds=raw["prep_seconds"],
                generated_tokens=raw["generated_tokens"],cap_hit=raw["halt"]=="cap",eos=raw["halt"]=="eos",
                empty=not bool(answer.strip()),peak_allocated_gib=max(raw["peak_bytes"])/2**30,
                peak_reserved_gib=max(raw["peak_reserved_bytes"])/2**30)
    if case["task"]=="extraction":
        try: obj=json.loads(answer,object_pairs_hook=strict_object)
        except (ValueError,TypeError,RecursionError):obj=None
        values=obj if isinstance(obj,list) else []
        parsed=[r for r in values if isinstance(r,dict)]
        times=[r.get("departure_time") for r in parsed];valid=sum(isinstance(s,str) and bool(TIME.fullmatch(s)) for s in times)
        gold={tuple(x[k] for k in FIELDS) for x in case["answers"][0]}
        gold_keys={(t,n) for t,n,_ in gold}
        projected=Counter((r.get("trip_id"),r.get("stop_name"),r.get("departure_time")) for r in parsed if all(isinstance(r.get(k),str) for k in FIELDS))
        correct=sum((projected & Counter(gold)).values())
        known_key=sum(count for (t,n,_),count in projected.items() if (t,n) in gold_keys)
        m=FENCE.fullmatch(answer)
        data.update(json_array=isinstance(obj,list),outer_fence=bool(m),
                    fence_stripped_exact=score(case,m[1])["score"] if m else data["score"],
                    time_strings_in_range=valid,untyped_or_invalid_departure=len(values)-valid,
                    known_trip_stop_rows=known_key,correct_departures_at_known_keys=correct,
                    reference_records=len(gold))
    else:
        actual=numbers(answer);source=numbers(case["context"]);gold=numbers(case["answers"][0])
        data.update(output_numeric_forms=len(actual),source_attested_numeric_forms=len(source&actual),
                    reference_numeric_forms=len(gold),captured_reference_numeric_forms=len(gold&actual),
                    reference_words=len(case["answers"][0].split()))
    return data


def load_all(source,protocol,cases):
    expected_model=protocol["model"]["revision"];version=digest(REGISTRY)
    pairs={};checks={}
    for fold in protocol["folds"]:
        fid=fold["fold"];fp=source/f"fold_{fid}.jsonl"
        if not fp.is_file():raise ValueError(f"Missing results for fold {fid}")
        checks[fp.name]=digest(fp)
        planned={r["id"]:i for i,r in enumerate(fold["pairs"])}
        rows=[json.loads(s) for s in fp.read_bytes().splitlines()]
        for v in rows:
            cid=v["id"];arm=v["arm"];key=(cid,arm)
            if (cid not in planned or arm not in ARMS or key in pairs or v["version"]!=version or v["fold"]!=fid
                or v["index"]!=planned[cid] or v["model_revision"]!=expected_model or v["task"]!=cases[cid]["task"]):
                raise ValueError(f"Invalid registered result in {fp.name}: {key}")
            s=v["selection"];times=v["step_times"];stops={"cap","eos"}
            if (v["halt"] not in stops or v["calls"]!=len(times) or len(v["output_ids"])!=v["generated_tokens"]
                or v["calls"]!=v["generated_tokens"]+int(v["halt"]=="eos") or not times or times!=sorted(times)
                or not (0<v["first_seconds"]<=v["seconds"] and all(math.isfinite(x) for x in times))
                or v["first_seconds"]!=times[0] or times[-1]>v["seconds"]+1e-6
                or v["calls"]>cases[cid]["max_new_tokens"] or (v["halt"]=="cap" and v["calls"]!=cases[cid]["max_new_tokens"])
                or s["mode"]!=arm or s["context_id"]!=cases[cid]["metadata"]["context_sha256"]
                or (arm=="full" and s["selected_context_id"]!=s["context_id"])
                or v["prompt_tokens"]!=s["n_prompt"] or not 0<s["retained_context_tokens"]<=s["full_context_tokens"]
                or (v["matrix_flops"]<v["prefill_flops"] or v["prefill_flops"]<=0)
                or (not v["peak_bytes"] or not v["peak_reserved_bytes"])):
                raise ValueError(f"Inconsistent generated row: {key}")
            pairs[key]=(details(cases[cid],v),times)
        if len(rows)!=len(planned)*2:raise ValueError(f"Fold {fid} is incomplete: {len(rows)}/{len(planned)*2}")
    if len(pairs)!=96:raise ValueError(f"Expected 96 results, observed {len(pairs)}")
    for cid in cases:
        a,b=[pairs[(cid,m)] for m in ARMS];step=min(len(a[1]),len(b[1]))-1
        for vals,total in (a,b):vals["matched_step_seconds"]=total[step]
    return {k:v[0] for k,v in pairs.items()},checks


def interval(x):
    return [float(v) for v in np.quantile(x,[.025,.975])]


def contrast(pairs,cids,draw,metric,relative=False,scale=1.0):
    a,b=(np.array([pairs[(i,m)][metric] for i in cids],dtype=float) for m in ARMS)
    out={"full_mean":float(a.mean()),"task_half_mean":float(b.mean())}
    if relative:
        if a.sum()<=0:raise ValueError("Non-positive ratio denominator")
        out["saving_pct"]=100*(1-b.sum()/a.sum())
        if draw is not None:out["ci95"]=interval(100*(1-(draw@b)/(draw@a)))
    else:
        out["difference"]=scale*float((b-a).mean())
        if draw is not None:out["ci95"]=interval(scale*(draw@(b-a))/len(cids))
    return out


def aggregate(cases,pairs,cids,draw):
    task=cases[cids[0]]["task"]
    res=dict(cases=len(cids),primary=contrast(pairs,cids,draw,"score",scale=100),
             savings={k:contrast(pairs,cids,draw,k,True) for k in ("seconds","ttft","matched_step_seconds","whole_request_flops","prefill_flops","source_tokens","prompt_tokens","peak_allocated_gib","peak_reserved_gib")},
             generation={k:contrast(pairs,cids,draw,k) for k in ("generated_tokens","prep_seconds","empty","cap_hit","eos")})
    diagnostics={}
    for a in ARMS:
        rows=[pairs[(cid,a)] for cid in cids]
        def total(k):return sum(r[k] for r in rows)
        def ratio(num,den):return total(num)/total(den) if total(den) else None
        if task=="extraction":
            diagnostics[a]=dict(typed_json_success=sum(bool(r["schema_valid"]) for r in rows),exact_sets=total("score"),
                json_arrays=total("json_array"),outer_fences=total("outer_fence"),fence_stripped_exact=total("fence_stripped_exact"),
                predicted_records=total("predicted_records"),gold_records=total("reference_records"),exact_matched_records=total("matched_records"),
                strict_record_micro_f1=2*total("matched_records")/(total("predicted_records")+total("reference_records")),
                valid_time_strings=total("time_strings_in_range"),untyped_or_invalid_departure=total("untyped_or_invalid_departure"),
                matched_trip_stop_keys=total("known_trip_stop_rows"),correct_departures_at_matched_keys=total("correct_departures_at_known_keys"),
                correct_time_given_key=ratio("correct_departures_at_known_keys","known_trip_stop_rows"))
        else:
            diagnostics[a]=dict(mean_output_words=total("output_words")/len(rows),within_180_words=total("within_word_limit"),
                mean_full_reference_words=total("reference_words")/len(rows),empty_outputs=total("empty"),cap_hits=total("cap_hit"),
                output_numeric_forms=total("output_numeric_forms"),source_attested_numeric_forms=total("source_attested_numeric_forms"),
                source_presence_per_output_numeric_form=ratio("source_attested_numeric_forms","output_numeric_forms"),
                reference_numeric_forms=total("reference_numeric_forms"),reference_numbers_reproduced=total("captured_reference_numeric_forms"),
                numeric_reference_coverage=ratio("captured_reference_numeric_forms","reference_numeric_forms"))
    res["diagnostics"]=diagnostics
    extra=("schema_valid","record_f1") if task=="extraction" else ("within_word_limit","output_words")
    res["secondary"]={k:contrast(pairs,cids,draw,k,scale=1.0 if k=="output_words" else 100.0) for k in extra}
    return res


def build(source,protocol,cases,draws=DRAWS):
    pairs,checks=load_all(source,protocol,cases);out={}
    for j,t in enumerate(("extraction","multi_news")):
        ids=[i for i,r in cases.items() if r["task"]==t]
        strata=[cases[i]["metadata"]["route_category" if t=="extraction" else "agency"] for i in ids]
        draw=np.zeros((draws,len(ids)),dtype=np.float64)
        rng=np.random.default_rng(SEED+j)
        for k in sorted(set(strata)):
            idx=[i for i,s in enumerate(strata) if s==k]
            draw[:,idx]=rng.multinomial(len(idx),[1/len(idx)]*len(idx),size=draws)
        section=aggregate(cases,pairs,ids,draw)
        groupby="subtype" if t=="extraction" else "agency"
        groups=sorted({cases[i]["metadata"][groupby] for i in ids})
        section["descriptive_subgroups"]={g:aggregate(cases,pairs,[i for i in ids if cases[i]["metadata"][groupby]==g],None) for g in groups}
        out[t]=section
    return dict(protocol_sha256=digest(REGISTRY),input_hashes=checks,analysis_sha256=digest(Path(__file__)),cases=48,
        design="Paired percentile bootstrap of published reports/routes, stratified by source agency or transit category; both arms follow the same resampled cases. Seed 297146; pointwise 95% intervals; subgroup contrasts descriptive.",
        draws=draws,primary_units="score differences in percentage points; absolute score means on [0,1].",
        ratios="Savings = 100*(1 - sum(task_half)/sum(full)) over paired cases. Matched-step time includes CPU prep and elapsed generation through the shorter response's last shared forward.",
        numeric_notes="Transit time strings checked as hh:mm:ss with extended service-day hours 24-29 allowed. Report numeric forms normalize grouped decimals and percent notation, and count presence per document; this lexical diagnostic cannot verify proposition-level factual accuracy.",
        scope="48 cases and one model. GovReport is a brief executive summary compared with a longer full human abstract. GTFS questions are generated over real schedules from one transit agency and service date.",tasks=out)


def write(out,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    os.replace(temp,path)


def markdown(report):
    content=["# Independent transfer on Mistral Small 24B", "",
       "The two arms use the same frozen model and recompute the full prefix for each output token. Each task has 24 paired sources.", "",
       "| Task | Full score | Half-context score | Difference, pp [95% CI] | Request time saved [95% CI] | Time to first token saved | Matrix FLOPs saved |",
       "|---|---:|---:|---:|---:|---:|---:|"]
    def ci(r,k):
        lo,hi=r["ci95"];return f"{r[k]:.1f} [{lo:.1f}, {hi:.1f}]"
    for t,name in (("extraction","MBTA exact JSON"),("multi_news","GovReport ROUGE-L F")):
        s=report["tasks"][t];q=s["primary"];e=s["savings"]
        content.append(f"| {name} | {100*q['full_mean']:.1f} | {100*q['task_half_mean']:.1f} | {ci(q,'difference')} | {ci(e['seconds'],'saving_pct')}% | {e['ttft']['saving_pct']:.1f}% | {e['whole_request_flops']['saving_pct']:.1f}% |")
    content+=["","Timetable references contain 111 scheduled departures from one agency and one date. GovReport requests allow 180 words and 256 output tokens. ROUGE-L compares this brief output with the full published abstract. The JSON supplement gives separate time, arithmetic, output-format, numeric and length measurements."]
    return "\n".join(content)+"\n"


def main():
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");a=p.parse_args()
    proto,cases=read_protocol()
    if a.self_test:
        from test_analysis import self_test
        self_test(proto,cases);return
    report=build(HERE/"raw"/MODEL,proto,cases)
    write(report,HERE/"report"/"summary.json")
    (HERE/"report"/"REPORT.md").write_text(markdown(report),encoding="utf8")

if __name__=="__main__":main()
