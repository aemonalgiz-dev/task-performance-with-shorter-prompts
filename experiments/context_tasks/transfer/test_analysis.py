"""In-memory negative/positive controls for the released transfer analysis."""
import json
import tempfile
from pathlib import Path
from analyze_transfer import ARMS,REGISTRY,digest,build,load_all,markdown,numbers
from panel_transfer import score


def self_test(proto,cases):
    assert numbers("1,000.0 and 5 percent and 5%") == numbers("1000 and 5%")
    version=digest(REGISTRY)
    with tempfile.TemporaryDirectory(prefix="context-transfer-test-") as tmp:
        folder=Path(tmp)
        for fold in proto["folds"]:
            rows=[]
            for idx,obj in enumerate(fold["pairs"]):
                r=cases[obj["id"]]
                for arm in obj["arms"]:
                    full=arm=="full"
                    if r["task"]=="extraction":
                        rec=r["answers"][0]
                        result=json.dumps(rec if full else rec[:-1])
                    else:
                        result=" ".join(r["answers"][0].split()[:80])
                    h=r["metadata"]["context_sha256"]
                    dur=2.0 if full else 1.0
                    retained=100 if full else 50
                    ev=dict(mode=arm,context_id=h,selected_context_id=h if full else "short",n_prompt=retained+20,full_context_tokens=100,retained_context_tokens=retained)
                    rows.append(dict(id=r["id"],arm=arm,task=r["task"],version=version,model_revision=proto["model"]["revision"],
                        fold=fold["fold"],index=idx,selection=ev,output=result,output_ids=[99],halt="eos",calls=2,generated_tokens=1,
                        seconds=dur,first_seconds=dur/3,prep_seconds=.02,step_times=[dur/3,dur*.95],prompt_tokens=retained+20,
                        prefill_flops=retained, matrix_flops=2*retained,peak_bytes=[10**8],peak_reserved_bytes=[11**7],**score(r,result)))
            (folder/f"fold_{fold['fold']}.jsonl").write_text("".join(json.dumps(o)+"\n" for o in rows),encoding="utf8")
        out=build(folder,proto,cases,draws=400)
        ext=out["tasks"]["extraction"];gov=out["tasks"]["multi_news"]
        assert ext["primary"]["difference"]==-100 and ext["primary"]["ci95"]==[-100.0,-100.0]
        assert gov["primary"]["difference"]==0 and gov["primary"]["ci95"]==[0.0,0.0]
        assert gov["savings"]["seconds"]["saving_pct"]==50 and ext["savings"]["source_tokens"]["ci95"]==[50.,50.]
        assert ext["diagnostics"]["full"]["correct_time_given_key"]==1 and ext["diagnostics"]["full"]["exact_matched_records"]==111
        assert sorted(v["cases"] for v in ext["descriptive_subgroups"].values())==[12,12]
        assert gov["diagnostics"]["full"]["within_180_words"]==24 and "100.0" in markdown(out)
        first=folder/"fold_0.jsonl";data=first.read_bytes().splitlines(keepends=True)
        for malformed in (data[1:],data+[data[0]],[data[0].replace(version.encode(),b"old")]+data[1:]):
            first.write_bytes(b"".join(malformed))
            try:load_all(folder,proto,cases)
            except ValueError:pass
            else:raise AssertionError("Incomplete, duplicate, or stale output accepted")
    print("PASS: 48 pairs; known zero/-100 pp and 50% contrasts; numeric/length/typed fields, subtype and agency counts, and rejection of incomplete, duplicate or stale runs. All fixture rows were temporary.")
