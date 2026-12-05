"""CPU-only verification of protected prompts, context limits, source fidelity and scoring."""
import gzip
import json
import re
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
BASE=HERE.parent; ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE))
from panel import raw_json
from selection import prepare
from diagnostics.evidence import Capture
from panel_transfer import score,sha,FIELDS,DATE,read_table,active_services

MODELS=("Mistral-Small-24B-Instruct-2501","GLM-4-32B-0414","Olmo-3.1-32B-Instruct","Qwen2.5-72B-Instruct")
ARMS=("full","paper","task_half","headtail_half","bm25_half")
LINE=re.compile(r"^Trip ([^|]+?) \| sequence ([0-9]+) \| stop ([^|]+?) \| arrival ([\d:]+) \| departure ([\d:]+)$")


def check_transit(rows):
    unique={tid for r in rows for tid in r["metadata"]["trip_ids"]}
    with zipfile.ZipFile(HERE/"mbta_20241112.zip") as z:
        names={s["stop_id"]:s["stop_name"] for s in read_table(z,"stops")}
        services=active_services(z)
        trips={t["trip_id"]:t for t in read_table(z,"trips") if t["service_id"] in services}
        gt=defaultdict(list)
        for x in read_table(z,"stop_times"):
            if x["trip_id"] in unique:
                gt[x["trip_id"]].append((x["trip_id"],str(int(x["stop_sequence"])),names[x["stop_id"]],x["arrival_time"],x["departure_time"]))
    for r in rows:
        m=r["metadata"];q=m["predicate"]
        for t in m["trip_ids"]:
            assert trips[t]["route_id"]==m["route_id"] and trips[t]["direction_id"]==m["direction"]
        real=[s for t in m["trip_ids"] for s in sorted(gt[t],key=lambda x:int(x[1]))]
        presented=[LINE.fullmatch(x).groups() for x in r["context"].splitlines()[1:]]
        assert real==presented
        matches=sorted((t,s,d) for t,_,s,_,d in real if
                       ((s==q["stop_name"]) if "stop_name" in q else (q["trip_id"]==t and q["lo"]<=d<=q["hi"])))
        assert matches==sorted(tuple(rec[f] for f in FIELDS) for rec in r["answers"][0])
        gold=r["answers"][0]; assert score(r,json.dumps(list(reversed(gold))))["score"]==1
        for bad in (gold[:-1],gold+[gold[0]],[dict(x,extra="") for x in gold],"invalid"):
            assert score(r,json.dumps(bad))["score"]==0
    return sum(len(r["context"].splitlines())-1 for r in rows)


def save_report_sources(rows):
    needed={r["metadata"]["source_member"]:r["metadata"]["source_member_sha256"] for r in rows}
    members={}
    with tarfile.open(HERE/"gov-report.tar.gz","r|gz") as src:
        for m in src:
            if m.name in needed or m.name in ("gov-report/split_ids/crs_test.ids","gov-report/split_ids/gao_test.ids"):
                data=src.extractfile(m).read()
                if m.name in needed:assert sha(data)==needed[m.name]
                members[m.name]=data
    assert len(members)==len(rows)+2
    with zipfile.ZipFile(HERE/"selected_govreport_sources.zip","w") as f:
        for name,data in sorted(members.items()):
            f.writestr(zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0)),data,compress_type=zipfile.ZIP_DEFLATED)


def verify():
    raw=(HERE/"panel.jsonl").read_bytes(); rows=list(map(json.loads,raw.splitlines()))
    report_rows=[r for r in rows if r["task"]=="multi_news"];gtfs=[r for r in rows if r["task"]=="extraction"]
    transit_stops=check_transit(gtfs)
    save_report_sources(report_rows)
    out=dict(panel_sha256=sha(raw),native_context_checks={},transit_stop_time_rows_checked=transit_stops,
             transit_unique_routes=len({r["metadata"]["route_id"] for r in gtfs}),
             transit_modes=dict(Counter(r["metadata"]["route_category"] for r in gtfs)),
             transit_query_types=dict(Counter(r["metadata"]["subtype"] for r in gtfs)),
             report_agencies=dict(Counter(r["metadata"]["agency"] for r in report_rows)),
             report_sections=[min(r["metadata"]["source_sections"] for r in report_rows),max(r["metadata"]["source_sections"] for r in report_rows)],
             selected_report_source_zip_sha256=sha((HERE/"selected_govreport_sources.zip").read_bytes()),evidence_by_arm={})
    evidence=[]
    for name in MODELS:
        ref=json.loads((ROOT/f"results/model_manifest/{name}.json").read_text());p=Path(ref["path"])
        tok=AutoTokenizer.from_pretrained(p,local_files_only=True,**({"fix_mistral_regex":True} if name.startswith("Mistral") else {}))
        wrapper=Capture(tok);cap=json.loads((p/"config.json").read_text())["max_position_embeddings"]
        rows_checked=[]
        for r in rows:
            blind={k:r[k] for k in ("task","id","prefix","suffix","query","context","retrieval_query")}
            for mode in (ARMS if name==MODELS[0] else ("full",)):
                ids,meta=prepare(wrapper,blind,mode);total=len(ids)+r["max_new_tokens"];assert total<=cap and wrapper.message.endswith(r["suffix"])
                selected=wrapper.message[:-len(r["suffix"])];assert sha(selected)==meta["selected_context_id"]
                if mode=="full":
                    assert selected==r["context"]; rows_checked.append({"id":r["id"],"total":total})
                if name!=MODELS[0]:continue
                ev=dict(id=r["id"],task=r["task"],arm=mode,selected_sha256=sha(selected),source=meta["full_context_tokens"],kept=meta["retained_context_tokens"])
                if r["task"]=="extraction":
                    # Require the complete real stop-time line containing all reference fields.
                    target={tuple(o[f] for f in FIELDS) for o in r["answers"][0]}
                    lines=[(a[0],a[2],a[4],line) for line in r["context"].splitlines()[1:] if (m:=LINE.fullmatch(line)) and (a:=m.groups())]
                    gold=[line for *key,line in lines if tuple(key) in target]
                    assert len(gold)==len(target)
                    ev.update(target=len(gold),full_target_lines=sum(s in selected for s in gold))
                else:
                    headers=set(r["metadata"]["source_section_titles"]);ev.update(target=len(headers),full_heading_texts=sum(h in selected for h in headers))
                evidence.append(ev)
        out["native_context_checks"][name]=dict(native_limit=cap,tokenizer_revision=ref["sha"],rows=len(rows_checked),max_case=max(rows_checked,key=lambda x:x["total"]))
    for mode in ARMS:
        z=[r for r in evidence if r["arm"]==mode]
        led=[r for r in z if r["task"]=="extraction"];summ=[r for r in z if r["task"]=="multi_news"]
        out["evidence_by_arm"][mode]=dict(gtfs_all_targets_complete=sum(r["target"]==r["full_target_lines"] for r in led),
           gtfs_complete_target_lines=sum(r["full_target_lines"] for r in led),gtfs_targets=sum(r["target"] for r in led),
           gtfs_mean_kept_fraction=sum(r["kept"]/r["source"] for r in led)/len(led),
           govreport_mean_kept_fraction=sum(r["kept"]/r["source"] for r in summ)/len(summ),
           govreport_heading_string_presence=sum(r["full_heading_texts"] for r in summ)/sum(r["target"] for r in summ))
    (HERE/"selector_evidence.jsonl").write_bytes(b"".join((json.dumps(r)+"\n").encode() for r in evidence))
    raw_json(HERE/"verification.json",out);print(json.dumps(out,indent=1))
if __name__=="__main__":verify()
