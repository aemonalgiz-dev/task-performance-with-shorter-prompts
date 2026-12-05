"""Exercise frozen-arm selection and analysis with disposable CPU-only fixtures."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import analyze_confirm as analysis
import run_confirm as runner
from panel import score

def test(proto,rows):
    from freeze_panel import normalized
    from panel import digest
    exclusion=json.loads((runner.HERE/"manifest.json").read_bytes())
    targets={digest(normalized(r["query"])) for r in rows}
    contexts={digest(r["context"]) for r in rows}
    assert len(targets)==len(contexts)==96
    assert targets.isdisjoint(exclusion["excluded_target_hashes"])
    assert contexts.isdisjoint(exclusion["excluded_context_hashes"])
    with tempfile.TemporaryDirectory(prefix="trec-confirm-check-") as tmp:
        base=Path(tmp);fake=base/"selection_lock.json"
        m=next(iter(proto["models"]))
        with patch.object(runner,"LOCK",fake),patch.object(analysis,"HERE",base):
            try:runner.decision(proto)
            except FileNotFoundError:pass
            else:raise AssertionError("Generator accepted absent primary lock")
            models=list(proto["models"])[:3]
            arms={a:dict(score_delta_by_model={n:0 for n in models},eligible=True,normalized_time_sum=3.0 if a=="full" else 4.0) for a in ("full","paper","task_half","headtail_half")}
            task=dict(selected="full",arms=arms)
            lock=dict(panel_sha256=proto["primary_panel_sha256"],protocol_sha256=proto["primary_protocol_sha256"],models=models,
                      development_observations=768,development_rows_sha256="0"*64,tasks={"trec":task})
            fake.write_text(json.dumps(lock));decision=runner.decision(proto)
            assert decision["decision"]=="skip_full"
            assert all(v["status"]=="skip_full" for v in analysis.report(base/"raw",proto,rows,decision,100)["models"].values())
            task["selected"]="task_half";arms["task_half"]["normalized_time_sum"]=2.2
            fake.write_text(json.dumps(lock));decision=runner.decision(proto);ver=runner.job_version(m,decision)
            dest=base/"raw"/m;dest.mkdir(parents=True);original=[]
            for fi,fold in enumerate(proto["folds"]):
                obs=[]
                for slot in fold:
                    i=slot["i"];case=rows[i];h=case["metadata"]["context_sha256"]
                    for arm in ("full","task_half"):
                        full=arm=="full";answer=case["answers"][0] if full else "Unrecognized";n=100 if full else 50;duration=2.0 if full else 1.0
                        selection=dict(mode=arm,context_id=h,selected_context_id=h if full else "short",n_prompt=n+12,retained_context_tokens=n)
                        obs.append(dict(model=m,id=case["id"],index=i,fold=fi,task="trec",arm=arm,version=ver,lock_sha256=decision["lock_sha256"],
                            model_revision=proto["models"][m]["revision"],output=answer,output_ids=[21],calls=2,generated_tokens=1,
                            halt="eos",seconds=duration,first_seconds=.5*duration,step_times=[.5*duration,.9*duration],
                            selection=selection,prompt_tokens=n+12,peak_bytes=[2**30],matrix_flops=n*2,prefill_flops=n,**score(case,answer)))
                payload=b"".join((json.dumps(x)+"\n").encode() for x in obs);(dest/f"fold_{fi}.jsonl").write_bytes(payload)
                original.append(payload)
            result=analysis.report(base/"raw",proto,rows,decision,200)
            assert result["models"][m]["status"]=="complete" and result["models"][m]["metrics"]["score"]["ci95"]==[-100.,-100.]
            assert result["pooled"]["metrics"]["seconds"]["ci95"]==[50.,50.]
            p=dest/"fold_0.jsonl";p.write_bytes(b"".join(original[0].splitlines(keepends=True)[1:]))
            assert analysis.report(base/"raw",proto,rows,decision,100)["models"][m]["status"]=="pending"
            (base/"scope.json").write_text(json.dumps({"waived":{m:"fixture"}}))
            assert analysis.report(base/"raw",proto,rows,decision,100)["models"][m]["status"]=="waived"
            p.write_bytes(original[0]+original[0].splitlines(keepends=True)[0])
            try:analysis.report(base/"raw",proto,rows,decision,100)
            except ValueError:pass
            else:raise AssertionError("Duplicate row accepted")
    print("PASS: 96 disjoint targets/sources, complete-lock requirement, full-skip, published arm validation, a 96-case -100 pp/50% savings fixture, pending vs explicit waiver, and duplicate rejection.")
