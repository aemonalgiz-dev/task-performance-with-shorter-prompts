"""Paired, batch-one task generation with full-prefix recomputation at every step."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/family_validation'))
from flops import causal_pairs, widths
sys.path.insert(0, str(ROOT / 'experiments/pruning_round2/tasks'))
from family import forward, load, sync
sys.path.insert(0, str(HERE))
from selection import prepare
from panel import LIMITS, score

ARMS = ('full', 'paper', 'task_half', 'headtail_half')


def matrix_work(length, width):
    edges = width['full_attention_layers'] * causal_pairs(length)
    edges += width['sliding_attention_layers'] * causal_pairs(length, width['sliding_window'])
    return (sum(width['per_token_matrix_flops'].values()) * length
            + width['prefill_flops_per_head_summed_pair'] * edges + width['vocabulary_per_logit_position'])


def line_complete(task, decoded):
    if task not in ('lcc','trec') or '\n' not in decoded:
        return False
    lines = [s.strip() for s in decoded.split('\n')[:-1]]
    if task == 'lcc':
        return any(s and not s.startswith(('```', '#', '//')) for s in lines)
    return any(lines)


def selected_rows(rows, n, shard, count):
    ordinal = Counter()
    for row in rows:
        t = row['task']
        i = ordinal[t]
        ordinal[t] += 1
        bucket = int(i % 4 in (1,2)) if count==2 else i%count
        if i < n and bucket == shard:
            yield i,row


@torch.inference_mode()
def run(args):
    folder = HERE / 'raw' / args.model
    folder.mkdir(parents=True,exist_ok=True)
    path = folder / f'part_{args.shard}_of_{args.shards}.jsonl'
    panel = HERE / 'panel.jsonl'
    cases = list(selected_rows([json.loads(s) for s in panel.read_bytes().splitlines()],
                               args.n,args.shard,args.shards))
    if not cases:
        raise ValueError('Empty task shard')
    digests = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
               [panel,HERE/'run.py',HERE/'selection.py',HERE/'panel.py']}
    token = dict(model=args.model, hashes=digests, arms=ARMS, index=args.shard, shards=args.shards)
    version = hashlib.sha256(json.dumps(token,sort_keys=True).encode()).hexdigest()
    prior = [json.loads(s) for s in path.read_bytes().splitlines()] if path.exists() else []
    if any(r['version']!=version for r in prior):
        raise RuntimeError('Refusing to mix distinct experiment versions.')
    done = {(r['id'],r['arm']) for r in prior}
    if all((r['id'],arm) in done for _,r in cases for arm in ARMS):
        return
    net,tok,state,meta = load(args.model)
    state.mode = 'dense'
    raw_cfg = json.loads((Path(meta['path'])/'config.json').read_text())
    width = widths(raw_cfg)
    stops = net.generation_config.eos_token_id
    stops = set(stops if isinstance(stops,list) else [stops])
    if tok.eos_token_id is not None:
        stops.add(tok.eos_token_id)
    seed_ids = tok.encode('This is a warmup for a task inference measurement. ',add_special_tokens=False)
    for n in (512,2048,4096):
        ids = (seed_ids * (1+n//len(seed_ids)))[:n]
        forward(net,torch.tensor([ids],device=net.device))
    sync()
    manifest = dict(**token,version=version,revision=meta['sha'],family=meta['model'],
                    device_ids=os.getenv('CUDA_VISIBLE_DEVICES'),cache=False,
                    backend='BF16 dense attention, FA3 for global layers, native SDPA on sliding layers.',
                    timing='Batch one, synchronized full-prefix inference. Total includes per-arm CPU preparation and final detokenization. Generation includes EOS calls. Selection and host tokenization measured anew for every arm.',
                    widths=width,limits=LIMITS)
    path.with_suffix('.protocol.json').write_text(json.dumps(manifest,indent=2))
    line_tasks = {'lcc','trec'}
    with path.open('a',buffering=1,encoding='utf-8') as out:
        for index,row in cases:
            order = list(ARMS)
            random.Random('context-tasks-v1-'+row['id']).shuffle(order)
            for arm in order:
                if (row['id'],arm) in done:
                    continue
                for d in range(torch.cuda.device_count()):
                    torch.cuda.reset_peak_memory_stats(d)
                sync()
                start = perf_counter()
                ids,selection = prepare(tok,row,arm)
                measured_cpu = perf_counter()-start
                diagnostic = selection['diagnostic_s']
                cpu = measured_cpu-diagnostic
                ids = list(ids)
                task = row['task']
                limit = LIMITS[task]
                if len(ids)+limit > net.config.max_position_embeddings:
                    raise RuntimeError(f'Prompt exceeds native context: {task} {row["id"]} {len(ids)}')
                x = torch.tensor([ids],device=net.device)
                times = []
                outputs = []
                halt = 'cap'
                for step in range(limit):
                    choice = int(forward(net,x)[-1].argmax())
                    times.append(perf_counter()-start-diagnostic)
                    if choice in stops:
                        halt = 'eos'
                        break
                    outputs.append(choice)
                    if task in line_tasks and line_complete(task,tok.decode(outputs,skip_special_tokens=True)):
                        halt = 'line'
                        break
                    x = torch.cat((x,x.new_tensor([[choice]])),1)
                sync()
                text = tok.decode(outputs,skip_special_tokens=True)
                elapsed = perf_counter()-start-diagnostic
                flops = sum(matrix_work(len(ids)+i,width) for i in range(len(times)))
                result = dict(version=version,id=row['id'],index=index,task=task,arm=arm,
                              prompt_tokens=len(ids),calls=len(times),generated_tokens=len(outputs),
                              halt=halt,output=text,output_ids=outputs,selection=selection,
                              seconds=elapsed,prep_seconds=cpu,first_seconds=times[0],step_times=times,
                              prefill_flops=matrix_work(len(ids),width),matrix_flops=flops,
                              peak_bytes=[torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())],
                              **score(row,text))
                out.write(json.dumps(result,ensure_ascii=False)+'\n')
            print(index,task,row['id'],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    run(p.parse_args())
