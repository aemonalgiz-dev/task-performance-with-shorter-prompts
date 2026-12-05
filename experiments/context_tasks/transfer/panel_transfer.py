"""Freeze two independent transfer tasks from published government reports and timetables."""
import argparse
import csv
import hashlib
import io
import json
import re
import statistics
import sys
import tarfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE))
from panel import raw_json, rouge_metric, strict_object

SEED = "transfer-gov-mbta-v1"
ARCHIVES = {
    "gov-report.tar.gz": ("https://drive.usercontent.google.com/download?id=1ik8uUVeIU-ky63vlnvxtfN2ZN-TUeov2&export=download&confirm=t", "bedf7a780910afbaa8bb64e794742722f3faea06d3c156fd1cedc1a7b5c4cd3c"),
    "mbta_20241112.zip": ("https://cdn.mbtace.com/archive/20241112.zip", "4e707a01cf277d9f9405072d3f32474bb5611acf11f28ce8626279a2fd79aae6"),
}
DATE = "20241112"
FIELDS = ("trip_id", "stop_name", "departure_time")
LIMITS = {"extraction":384, "multi_news":256}


def sha(value):
    return hashlib.sha256(value if isinstance(value,bytes) else value.encode("utf8")).hexdigest()


def stable(text):
    return sha(f"{SEED}/{text}")


def archives(directory):
    for name, (url, checksum) in ARCHIVES.items():
        f = directory / name
        if not f.exists():
            with urllib.request.urlopen(url, timeout=90) as src, f.with_suffix(".part").open("wb") as dest:
                while chunk := src.read(1 << 20): dest.write(chunk)
            f.with_suffix(".part").rename(f)
        if sha(f.read_bytes()) != checksum: raise ValueError(f"Source digest mismatch: {f}")


def collect_report_nodes(nodes):
    """Pre-order traversal preserves original section, paragraph and subsection order."""
    sections, paragraphs = [], []
    for node in nodes:
        title = node["section_title"].strip()
        if title: sections.append(title)
        if title: paragraphs.append(title)
        paragraphs.extend(s.strip() for s in node.get("paragraphs", []) if s.strip())
        child_sections, child_paragraphs = collect_report_nodes(node.get("subsections", []))
        sections.extend(child_sections)
        paragraphs.extend(child_paragraphs)
    return sections, paragraphs


def row(task, id, context, query, search, answer, metadata):
    return dict(id=id, task=task, context=context, prefix="", suffix="\n\n"+query,
                query=query, retrieval_query=search, answers=[answer], max_new_tokens=LIMITS[task], metadata=metadata)


def govreport(path, tok, excluded):
    split = {}
    with tarfile.open(path, "r|gz") as tf:
        for member in tf:
            if member.name in ("gov-report/split_ids/gao_test.ids", "gov-report/split_ids/crs_test.ids"):
                agency = Path(member.name).name.split("_")[0]
                data = tf.extractfile(member).read()
                split[agency] = (set(data.decode().splitlines()), sha(data))
    entries = defaultdict(list)
    with tarfile.open(path, "r|gz") as tf:
        for member in tf:
            bits = member.name.split("/")
            if len(bits)!=3 or bits[1] not in split or Path(bits[2]).stem not in split[bits[1]][0]: continue
            data = tf.extractfile(member).read()
            entries[bits[1]].append((stable(bits[2]), member.name, data))
    out = []
    for agency in ("gao", "crs"):
        quota = {"8k_to_14k":6, "14k_to_24k":6}
        for _, name, data in sorted(entries[agency]):
            o = json.loads(data)
            roots = o["report"] if agency=="gao" else [o["reports"]]
            sections, paragraphs = collect_report_nodes(roots)
            if len(sections)<4: continue
            body = "\n\n".join([o["title"].strip(), *paragraphs])
            if sha(body) in excluded: continue
            n = len(tok.encode(body, add_special_tokens=False))
            band = "8k_to_14k" if 8192<=n<14336 else "14k_to_24k" if 14336<=n<=24576 else ""
            if not quota.get(band): continue
            ref = ("\n\n".join(collect_report_nodes(o["highlight"])[1]) if agency=="gao" else
                   "\n\n".join(s.strip() for s in o["summary"] if s.strip()))
            if not ref.strip() or len(tok.encode(ref,add_special_tokens=False))>1504: continue
            # References and highlights never enter the report body. Exclude literal
            # full-reference leakage, accounting for punctuation, spacing and case.
            norm = lambda txt: re.sub(r"\W+", " ", txt.casefold()).strip()
            if norm(ref) in norm(body): continue
            query="Write a brief executive summary of this government report in 180 words or fewer. Cover its purpose, main findings, and any recommendations the report makes. Return only the summary."
            out.append(row("multi_news", "govreport-"+o["id"], body, query, query, ref, dict(
                source="GovReport", agency=agency, official_split="test", report_id=o["id"], title=o["title"],
                original_url=o.get("url") or "https://www.congress.gov/crs-product/"+o["id"],
                source_member=name,source_member_sha256=sha(data),source_sections=len(sections),
                source_section_titles=sections,native_source_tokens=n,length_stratum=band)))
            quota[band]-=1
            if not any(quota.values()):break
        if any(quota.values()):raise ValueError((agency,quota))
    return out, {agency:dict(test_ids=len(ids),split_sha256=h) for agency,(ids,h) in split.items()}


def read_table(z, name):
    with z.open(name+".txt") as f:
        yield from csv.DictReader(io.TextIOWrapper(f,encoding="utf-8-sig",newline=""))


def active_services(z):
    active = {r["service_id"] for r in read_table(z,"calendar") if r["start_date"]<=DATE<=r["end_date"] and r["tuesday"]=="1"}
    for r in read_table(z,"calendar_dates"):
        if r["date"]==DATE:
            if r["exception_type"]=="1":active.add(r["service_id"])
            elif r["exception_type"]=="2":active.discard(r["service_id"])
    return active


def compact_record(trip_id, stop_name, departure_time):
    return dict(trip_id=trip_id, stop_name=stop_name, departure_time=departure_time)


def transit(path, tok):
    with zipfile.ZipFile(path) as z:
        active=active_services(z)
        stops={r["stop_id"]:r["stop_name"] for r in read_table(z,"stops")}
        routes={r["route_id"]:r for r in read_table(z,"routes")}
        trips={r["trip_id"]:r for r in read_table(z,"trips") if r["service_id"] in active}
        arrivals=defaultdict(list)
        for r in read_table(z,"stop_times"):
            if r["trip_id"] in trips:
                arrivals[r["trip_id"]].append((int(r["stop_sequence"]),r["stop_id"],r["arrival_time"],r["departure_time"]))
        member_hashes={m:sha(z.read(m)) for m in ("routes.txt","trips.txt","stops.txt","stop_times.txt","calendar.txt","calendar_dates.txt","feed_info.txt")}
    routes_dirs=defaultdict(lambda:defaultdict(list))
    for tid,points in arrivals.items():
        points.sort()
        if not points or any(not p[3] or not p[2] for p in points):continue
        tr=trips[tid]
        routes_dirs[tr["route_id"]][tr["direction_id"]].append((points[0][3],tid))
    quotas={"bus":12,"commuter_rail":6,"rapid_transit":6}
    out=[]
    for rid in sorted(routes_dirs,key=stable):
        route=routes[rid]; category={"3":"bus","2":"commuter_rail","0":"rapid_transit","1":"rapid_transit"}.get(route["route_type"])
        if not quotas.get(category):continue
        subtype="stop_across_trips" if (sum(quotas.values())%2)==0 else "trip_time_interval"
        for direction,departures in sorted(routes_dirs[rid].items(),key=lambda v:stable(rid+"/"+v[0])):
            departures.sort()
            accepted=None
            for j in sorted(range(len(departures)-5), key=lambda k:stable(f"{rid}/{direction}/{k}")):
                tids=[tid for _,tid in departures[j:j+6]]
                flattened=[(tid,seq,sid,a,d) for tid in tids for seq,sid,a,d in arrivals[tid]]
                if not 45<=len(flattened)<=350:continue
                label=route["route_short_name"] or route["route_long_name"]
                def rec(tid,sid,d):return compact_record(tid,stops[sid],d)
                if subtype=="stop_across_trips":
                    counts=Counter(stops[sid] for _,_,sid,_,_ in flattened)
                    options=sorted((s for s,n in counts.items() if 3<=n<=6),key=stable)
                    if not options:continue
                    target=options[0]
                    gold=[rec(tid,sid,d) for tid,_,sid,_,d in flattened if stops[sid]==target]
                    ask=f'List every scheduled departure at the stop named "{target}" in this timetable excerpt.'
                    search="stop "+target;pred=dict(stop_name=target)
                else:
                    tid=tids[int(stable(rid)[:4],16)%len(tids)];pp=arrivals[tid]
                    if len(pp)<5:continue
                    options=[]
                    for k in range(len(pp)-2):
                        lo,hi=pp[k][3],pp[k+2][3]
                        if lo>=hi:continue
                        selected=[rec(tid,sid,d) for _,sid,_,d in pp if lo<=d<=hi]
                        if 3<=len(selected)<=5:options.append((k,lo,hi,selected))
                    if not options:continue
                    _,lo,hi,gold=min(options,key=lambda v:stable(rid+"/"+str(v[0])))
                    ask=f'For trip {tid}, list every scheduled stop with departure time from {lo} through {hi}, inclusive, in this timetable excerpt.'
                    search=f"trip {tid} departure {lo} {hi}";pred=dict(trip_id=tid,lo=lo,hi=hi)
                if len({tuple(x.values()) for x in gold})!=len(gold):continue
                source=[f"MBTA scheduled service for 2024-11-12. Route {label} (ID {rid}), direction {direction}. Six consecutive trips in scheduled departure order."]
                for t,seq,sid,a,d in flattened:
                    source.append(f"Trip {t} | sequence {seq} | stop {stops[sid]} | arrival {a} | departure {d}")
                context="\n".join(source)
                q=ask+" Return only a JSON array. Each object must contain exactly trip_id, stop_name, and departure_time, each as a string copied from the timetable. Order does not matter."
                accepted=row("extraction","mbta-20241112-"+rid,context,q,search,gold,dict(
                    source="MBTA GTFS archive",service_date=DATE,route_id=rid,route_name=label,route_type=route["route_type"],
                    route_category=category,direction=direction,trip_ids=tids,service_ids=[trips[t]["service_id"] for t in tids],
                    subtype=subtype,source_stop_times=len(flattened),target_records=len(gold),predicate=pred,
                    native_source_tokens=len(tok.encode(context,add_special_tokens=False))))
                break
            if accepted:
                out.append(accepted);quotas[category]-=1;break
        if not any(quotas.values()):break
    if any(quotas.values()):raise ValueError(quotas)
    return out,member_hashes


def score(row,prediction):
    if row["task"]=="multi_news":
        length=len(prediction.split())
        extra=dict(output_words=length,within_word_limit=length<=180)
        if not prediction.strip():return dict(score=0.0,**extra)
        try:return dict(score=rouge_metric().get_scores([prediction],row["answers"],avg=True)["rouge-l"]["f"],**extra)
        except ValueError:return dict(score=0.0,**extra)
    gold=row["answers"][0]
    try:
        obj=json.loads(prediction,object_pairs_hook=strict_object)
    except (TypeError,ValueError,RecursionError):obj=None
    array=isinstance(obj,list)
    values=obj if array else []
    valid=lambda x:isinstance(x,dict) and set(x)==set(FIELDS) and all(type(x[k]) is str for k in FIELDS)
    keys=lambda x:tuple(x[k] for k in FIELDS)
    reference=Counter(map(keys,gold));predicted=Counter(keys(v) for v in values if valid(v))
    complete=array and all(valid(v) for v in values) and len(predicted)==len(values)
    tp=sum((predicted & reference).values())
    return dict(score=float(complete and reference==predicted),schema_valid=complete,matched_records=tp,
                expected_records=len(gold),predicted_records=len(values),record_f1=2*tp/(len(values)+len(gold)))


def main():
    from transformers import AutoTokenizer
    parser=argparse.ArgumentParser();parser.add_argument("--source-dir",type=Path,default=HERE)
    args=parser.parse_args();archives(args.source_dir)
    weights=json.loads((ROOT/"results/model_manifest/Qwen3-8B.json").read_text())
    tok=AutoTokenizer.from_pretrained(weights["path"],local_files_only=True)
    prior_paths=[BASE/"panel.jsonl",ROOT/"experiments/pruning_round2/tasks/panel.jsonl",ROOT/"experiments/family_validation/holdout.jsonl"]
    prior=[json.loads(s) for p in prior_paths for s in p.read_bytes().splitlines()]
    forbidden={sha(v["context"]) for v in prior}
    reports,splits=govreport(args.source_dir/"gov-report.tar.gz",tok,forbidden)
    transit_rows,gtfs_hashes=transit(args.source_dir/"mbta_20241112.zip",tok)
    dataset=[r for pair in zip(reports,transit_rows) for r in pair]
    assert len(dataset)==len({r["id"] for r in dataset})==len({sha(r["context"]) for r in dataset})==48
    assert not any(sha(r["context"]) in forbidden or r["id"] in {v["id"] for v in prior} for r in dataset)
    for r in dataset:
        ref=r["answers"][0] if r["task"]=="multi_news" else json.dumps(r["answers"][0],ensure_ascii=False)
        r["metadata"].update(context_sha256=sha(r["context"]),reference_sha256=sha(ref),
                             reference_tokens=len(tok.encode(ref,add_special_tokens=False)))
        if r["task"]=="extraction":assert r["metadata"]["reference_tokens"]<r["max_new_tokens"]
        assert score(r,ref)["score"]>.9999999
    encoded=b"".join((json.dumps(r,ensure_ascii=True)+"\n").encode("utf8") for r in dataset)
    (HERE/"panel.jsonl").write_bytes(encoded)
    coverage={}
    for typ,ls in (("govreport",reports),("gtfs",transit_rows)):
        counts=[r["metadata"]["native_source_tokens"] for r in ls]
        coverage[typ]=dict(n=len(ls),source_tokens=[min(counts),statistics.median(counts),max(counts)],
                            max_reference_tokens=max(r["metadata"]["reference_tokens"] for r in ls))
    raw_json(HERE/"manifest.json",dict(seed=SEED,panel_sha256=sha(encoded),archives=ARCHIVES,official_report_splits=splits,
        gtfs_member_sha256=gtfs_hashes,coverage=coverage,native_length_tokenizer=dict(model=weights["model"],sha=weights["sha"]),
        protected_prompt="prefix + selected source + suffix; entire instruction/output schema is protected in suffix",
        row_task_mapping={"extraction":"real GTFS timetable rows with generated queries and exact database-derived answers",
                          "multi_news":"official GovReport test documents with original agency-written public summaries; brief at most 180 words, 256 output tokens; full expert reference; existing summary selector unchanged"},
        prior_panel_sha256={p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in prior_paths},
        selector_sha256=sha((BASE/"selection.py").read_bytes()),ordered_ids=[r["id"] for r in dataset]))
    print(coverage,flush=True)

if __name__=="__main__":
    main()
