"""Freeze permitted models, paired order and analysis rules before confirmation."""
import hashlib
import json
import random
from pathlib import Path
from freeze_panel import HERE,BASE,ROOT,MODELS,raw_json,sha

def main():
    if any((HERE/"raw").rglob("*.jsonl")):raise RuntimeError("Registration closed")
    manifest=json.loads((HERE/"manifest.json").read_bytes())
    rows=list(map(json.loads,(HERE/"panel.jsonl").read_bytes().splitlines()))
    assert len(rows)==96
    rng=random.Random(9184621);folds=[]
    for fold in range(4):
        ids=list(range(fold,96,4));rng.shuffle(ids)
        order=[True]*12+[False]*12;rng.shuffle(order)
        folds.append([dict(i=i,full_first=o) for i,o in zip(ids,order)])
    files=[HERE/"panel.jsonl",HERE/"manifest.json",HERE/"freeze_panel.py",HERE/"register.py",HERE/"run_confirm.py",HERE/"analyze_confirm.py",
           BASE/"transfer/run_transfer.py",BASE/"panel.py",BASE/"selection.py",BASE/"run.py",
           ROOT/"experiments/impact_04_question_blocks/select_context.py",ROOT/"experiments/family_validation/flops.py",
           ROOT/"experiments/pruning_round2/tasks/family.py",ROOT/"experiments/pruning_round2/h3/retrieval.py"]
    data=dict(models={n:dict(revision=manifest["tokenizer_checks"][n]["revision"],gpu_count=2 if n.startswith("Qwen") else 1) for n in MODELS},
        ordered_ids=[r["id"] for r in rows],folds=folds,primary_panel_sha256=sha(BASE/"panel.jsonl"),
        primary_protocol_sha256=sha(BASE/"protocol.json"),panel_sha256=sha(HERE/"panel.jsonl"),
        registered_arms="Full context versus exactly the classification arm from the complete preregistered primary selection_lock.json. If that arm is full, skip the duplicate comparison.",
        endpoints="Official LongBench TREC primary score, first-line exact label, paired natural request elapsed time and matrix FLOPs. Secondary TTFT, matched-step elapsed, prompt/source tokens, generated calls, EOS, line, cap. All scores recomputed after collection.",
        uncertainty="50,000 paired question bootstrap draws, seed 434903. Resample each complete model's 96 questions jointly; pool equally across complete models within a question before resampling. Model-specific and pooled primary-score differences in percentage points; time/work savings = 100*(1-sum(short)/sum(full)). Pointwise percentile 95% intervals. No outcomes from partially observed models enter a pooled estimate; any waived model needs a stated reason.",
        target_scope="96 unique new TREC target questions from the original 200 benchmark rows. Demonstrations may overlap in different prompts. The question, source context and ID do not repeat across the confirmation or the excluded 64 previously generated cases.",
        inference="Unmodified BF16 dense model, full growing-prefix recomputation, no KV cache, batch one, 32 generated tokens max, stop on native EOS or complete nonempty physical line. Natural wall time includes timed CPU selection and tokenization. Alternate order balanced in each 24-question fold.",
        file_hashes={f.relative_to(ROOT).as_posix():sha(f) for f in files})
    path=HERE/"protocol.json"
    if path.exists() and json.loads(path.read_bytes())!=data:raise RuntimeError("Conflicting existing confirmation registration")
    raw_json(path,data);print("Protocol",sha(path))
if __name__=="__main__":main()
