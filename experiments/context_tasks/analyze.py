"""Analyze paired, cache-free task generation and freeze the preregistered selection."""
import argparse
from collections import Counter
from hashlib import sha256
from html import escape
from itertools import combinations
import json
import os
from pathlib import Path
import sys

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from panel import extraction_score

MODELS = ('Mistral-Small-24B-Instruct-2501','Olmo-3.1-32B-Instruct','GLM-4-32B-0414','Qwen2.5-72B-Instruct')
MODEL_LABEL = dict(zip(MODELS, ('Mistral 24B','OLMo 32B','GLM 32B','Qwen 72B')))
TASKS = {'trec':'Question classification','multi_news':'News summarization','lcc':'Next code line','extraction':'Receipt extraction'}
METRIC = dict(trec='class match',multi_news='ROUGE-L F',lcc='line similarity',extraction='exact record set')
SCORING = dict(
    trec='The primary score gives partial credit when several class labels match the first answer line. Exact label requires the reference label. The runner stops after a nonempty line, EOS or 32 tokens.',
    multi_news='ROUGE-L F measures longest-common-subsequence overlap with the reference summary. The prompt asks for a one-page summary and generation stops at EOS or 256 tokens. This score alone does not establish factual accuracy.',
    lcc='The primary score compares the first eligible code line with the reference using character similarity. Exact line requires a literal match and preserves indentation. Generation stops after an eligible line, EOS or 64 tokens.',
    extraction='Exact record set requires valid typed JSON, unique keys and IDs, and all and only the correct records. Record F1 gives partial credit for fully matching records. Generation stops at EOS or 256 tokens.')
ARMS = ('full','paper','task_half','headtail_half')
ARM_LABEL = dict(zip(ARMS, ('Full text','Paper BM25','Task-aware half','Head/tail half')))
EXTRA = dict(trec=('exact_label',),multi_news=(),lcc=('exact_line','trimmed_exact_line'),
             extraction=('schema_valid','record_f1','json_array','matched_records','expected_records','predicted_records',
                         'outer_json_fence','content_only_exact','rescued_by_fence_removal'))
BOOT = 20000
BASE_KEYS = ('score','seconds','first_seconds','prep_seconds','selector_s','prompt_tokens','generated_tokens',
             'calls','matrix_flops','prefill_flops','peak_gib','cap','eos','line','fallback','context_tokens',
             'retained_context_tokens','empty_output')


def read(p):
    return json.loads(p.read_bytes())


def write(p,v):
    body=(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    temp=p.with_name(f'.{p.name}.{os.getpid()}.tmp')
    temp.write_bytes(body)
    temp.replace(p)


def dev(i):
    return i < 32 and i % 4 in (0,3)


def planned(model,i):
    return i < 32 and (model!=MODELS[-1] or not dev(i))


def fence_scores(text,primary,gold):
    # Strip a single enclosing Markdown code block with an empty or JSON language tag.
    ls=text.strip().splitlines()
    wrapped=(len(ls)>=3 and ls[0].rstrip().casefold() in ('```json','```')
             and ls[-1].strip()=='```' and not any(line.strip()=='```' for line in ls[1:-1]))
    secondary=extraction_score('\n'.join(ls[1:-1]),gold)['score'] if wrapped else primary
    return dict(outer_json_fence=wrapped,content_only_exact=secondary,
                rescued_by_fence_removal=bool(wrapped and secondary and not primary))


def load_data(folder):
    payload=(folder/'panel.jsonl').read_bytes()
    panel={}; counts=Counter()
    for row in map(json.loads,payload.splitlines()):
        t=row['task']; cid=row['id']
        if cid in panel:raise ValueError('Duplicate source '+cid)
        panel[cid]=dict(row,index=counts[t]);counts[t]+=1
    if any(counts[t]<32 for t in TASKS):raise ValueError('Incomplete frozen panel')
    panel_hash=sha256(payload).hexdigest()
    protocol=read(folder/'protocol.json')
    if tuple(protocol['arms'])!=ARMS or 'remainder 0 or 3 modulo four' not in protocol['held_out_analysis']:
        raise ValueError('Unexpected analysis protocol')
    data={}; sources={}; recipes=set()
    for name in MODELS:
        files=sorted((folder/'raw'/name).glob('part*.jsonl'))
        for f in files:
            meta=read(f.with_suffix('.protocol.json'))
            if meta['model']!=name or meta['cache'] or meta['hashes']['panel.jsonl']!=panel_hash:
                raise ValueError(f'Shard protocol mismatch in {f}')
            recipes.add(json.dumps(meta['hashes'],sort_keys=True))
            if name in sources and sources[name]['revision']!=meta['revision']:raise ValueError('Mixed model revisions')
            sources[name]=dict(revision=meta['revision'],hashes=meta['hashes'])
            for line in f.read_bytes().splitlines(keepends=True):
                if not line.endswith(b'\n'):continue  # Writer may be appending on another host.
                r=json.loads(line); case=panel[r['id']];key=(name,r['id'],r['arm'])
                if key in data or r['arm'] not in ARMS or r['version']!=meta['version']:
                    raise ValueError('Duplicate observation, unknown arm or stale run '+str(key))
                if (case['task'],case['index'])!=(r['task'],r['index']) or not planned(name,r['index']):
                    raise ValueError('Unexpected task/index '+str(key))
                ts=r['step_times']
                if (len(ts)!=r['calls'] or not ts or ts!=sorted(ts) or ts[-1]>r['seconds']+1e-5
                        or r['halt'] not in {'cap','eos','line'} or r['calls']>case['max_new_tokens']
                        or (r['halt']=='cap' and r['calls']!=case['max_new_tokens'])
                        or not 0<=r['score']<=1):
                    raise ValueError('Invalid timing, stopping or score '+str(key))
                s=r['selection']
                if r['task']=='extraction':
                    r.update(fence_scores(r['output'],r['score'],case['answers'][0]))
                data[key]=dict(r,selector_s=s['selector_s'],peak_gib=sum(r['peak_bytes'])/2**30,
                               fallback=int(s['fallback']),cap=int(r['halt']=='cap'),eos=int(r['halt']=='eos'),
                               line=int(r['halt']=='line'),empty_output=int(not r['output'].strip()),
                               context_tokens=s['full_context_tokens'],retained_context_tokens=s['retained_context_tokens'])
    if len(recipes)>1:raise ValueError('Shards used different prompting, generator or scorer code')
    return panel,protocol,panel_hash,data,sources


def complete(ids,models,data):
    return [i for i in ids if all((m,i,a) in data for m in models for a in ARMS)]


def ordered_sum(values):
    # Reproduce the binary64 addition order used when the Python 3.10 lock was sealed.
    # Python 3.12 changed the precision of its built-in sum for floats.
    total=0.0
    for value in values:total+=value
    return total


def freeze(folder,panel,protocol,panel_hash,data):
    pathname=folder/'selection_lock.json'
    task_ids={t:[i for i,r in panel.items() if r['task']==t and dev(r['index'])] for t in TASKS}
    # Lock all task choices before emitting any held-out score.
    if not all(len(complete(ids,MODELS[:3],data))==16 for ids in task_ids.values()):
        if pathname.exists():raise ValueError('Selection lock exists but its development data is incomplete')
        return None
    results={};inputs=sha256()
    for t,ids in task_ids.items():
        details={}
        for a in ARMS:
            delta=[];ratio=[]
            for m in MODELS[:3]:
                base=[data[m,i,'full'] for i in ids];arm=[data[m,i,a] for i in ids]
                for r in arm:
                    inputs.update(json.dumps([m,r['id'],a,r['version'],r['score'],r['seconds']],separators=(',',':')).encode()+b'\n')
                delta.append(float(np.mean([r['score']-b['score'] for r,b in zip(arm,base)])))
                ratio.append(ordered_sum(r['seconds'] for r in arm)/ordered_sum(b['seconds'] for b in base))
            eligible=float(np.mean(delta))>=-.01-1e-12 and min(delta)>=-.04-1e-12
            details[a]=dict(eligible=eligible,average_score_delta=float(np.mean(delta)),
                            score_delta_by_model=dict(zip(MODELS[:3],delta)),normalized_time_by_model=dict(zip(MODELS[:3],ratio)),
                            normalized_time_sum=ordered_sum(ratio))
        winner=min((a for a in ARMS if details[a]['eligible']),key=lambda a:details[a]['normalized_time_sum'])
        results[t]=dict(selected=winner,arms=details)
    lock=dict(panel_sha256=panel_hash,protocol_sha256=sha256((folder/'protocol.json').read_bytes()).hexdigest(),
              development_observations=768,development_rows_sha256=inputs.hexdigest(),models=list(MODELS[:3]),tasks=results)
    if pathname.exists():
        if read(pathname)!=lock:raise ValueError('Frozen selection no longer matches its development evidence')
    else:write(pathname,lock)
    return lock


def segment(ids,models,data,task):
    ids=complete(ids,models,data);n=len(ids)
    if not n:return dict(n=0,observations=0)
    rng=np.random.default_rng(int.from_bytes(sha256('|'.join(ids).encode()).digest()[:8],'big'))
    w=rng.multinomial(n,[1/n]*n,size=BOOT).astype('float64')/n if n>1 else None
    keys=BASE_KEYS+EXTRA[task]
    # Rows in these arrays are independent source cases. Average across hosts before resampling.
    x={a:np.array([[np.mean([data[m,i,a][k] for m in models]) for k in keys] for i in ids]) for a in ARMS}
    def ci(samples):
        return None if samples is None else [float(v) for v in np.quantile(samples,[.025,.975])]
    means={a:x[a].mean(axis=0) for a in ARMS}
    samples={a:w@x[a] for a in ARMS} if n>1 else {}
    absolute={a:{k:float(means[a][j]) for j,k in enumerate(keys)} for a in ARMS}
    for a in ARMS:absolute[a]['score_ci95']=ci(samples[a][:,0] if n>1 else None)
    pairs={}
    units={'seconds':'request_saved_pct','first_seconds':'first_token_saved_pct','prompt_tokens':'prompt_saved_pct',
           'matrix_flops':'matrix_flops_saved_pct','prefill_flops':'prefill_flops_saved_pct','generated_tokens':'generated_saved_pct'}
    for ref,a in combinations(ARMS,2):
        effects={}
        for k in ('score',*EXTRA[task],'prep_seconds','peak_gib'):
            j=keys.index(k);scale=100 if k in ('score','exact_label','exact_line','trimmed_exact_line','schema_valid','record_f1','json_array',
                                               'outer_json_fence','content_only_exact','rescued_by_fence_removal') else 1
            val=scale*(means[a][j]-means[ref][j])
            draws=scale*(samples[a][:,j]-samples[ref][:,j]) if n>1 else None
            effects[k+'_delta']=dict(value=float(val),ci95=ci(draws))
        for k,label in units.items():
            j=keys.index(k)
            if means[ref][j]<=0:continue
            draws=None
            if n>1:
                den=samples[ref][:,j];ok=den>0
                if np.any(ok):draws=100*(1-samples[a][ok,j]/den[ok])
            effects[label]=dict(value=float(100*(1-means[a][j]/means[ref][j])),ci95=ci(draws))
        matched=[]
        for i in ids:
            case=[]
            for m in models:
                left,right=data[m,i,ref],data[m,i,a];step=min(left['calls'],right['calls'])
                case.append((left['step_times'][step-1],right['step_times'][step-1],step))
            matched.append(np.mean(case,axis=0))
        matched=np.array(matched);avg=matched.mean(axis=0)
        draws=w@matched if n>1 else None
        effects['common_steps_saved_pct']=dict(value=float(100*(1-avg[1]/avg[0])),
            ci95=ci(100*(1-draws[:,1]/draws[:,0]) if n>1 else None),reference_seconds=float(avg[0]),
            candidate_seconds=float(avg[1]),common_calls=float(avg[2]))
        pairs[a+'_vs_'+ref]=effects
    return dict(n=n,observations=n*len(models),ids=ids,absolute=absolute,paired=pairs)


def analyze(folder):
    panel,protocol,panel_hash,data,sources=load_data(folder)
    lock=freeze(folder,panel,protocol,panel_hash,data)
    expected=sum(planned(m,r['index'])*len(ARMS) for m in MODELS for r in panel.values())
    report=dict(status='final' if len(data)==expected else 'partial',completed=len(data),expected=expected,
                panel_sha256=panel_hash,models=sources,protocol=protocol,selection=lock,bootstrap_draws=BOOT,
                interval='Percentile intervals resample unique source cases. All model observations for each sampled case stay together.',
                progress={},splits={},examples=[])
    for receipt in sorted(folder.glob('*/merge.json')):
        plan_file=receipt.parent/'plan.json'
        if not plan_file.is_file():continue
        plan=read(plan_file)
        if plan.get('model')!=MODELS[-1]:continue
        merged=read(receipt);shard=folder/'raw'/MODELS[-1]/'part_1_of_2.jsonl'
        if sha256(shard.read_bytes()).hexdigest()!=merged['sha256']:
            raise ValueError('72B worker merge receipt differs from the scored shard')
        report['execution_72b']=dict(plan=plan,merge=merged)
    for m in MODELS:
        report['progress'][m]={}
        for t in TASKS:
            ids=[i for i,r in panel.items() if r['task']==t and planned(m,r['index'])]
            report['progress'][m][t]=dict(rows=sum((m,i,a) in data for i in ids for a in ARMS),
                                          complete_cases=len(complete(ids,[m],data)),planned_cases=len(ids))
    for phase,models in [('development',MODELS[:3]),('held_out',MODELS)]:
        if phase=='held_out' and lock is None:continue
        out={};report['splits'][phase]=out
        for t in TASKS:
            ids=[i for i,r in panel.items() if r['task']==t and r['index']<32 and dev(r['index'])==(phase=='development')]
            entry=dict(pooled=segment(ids,models,data,t),by_model={m:segment(ids,[m],data,t) for m in models},
                       high_context={},subtypes={});out[t]=entry
            for cutoff in (8192,16384):
                high=[i for i in ids if panel[i]['metadata']['full_prompt_tokens']>=cutoff]
                entry['high_context'][str(cutoff)]=dict(panel_n=len(high),pooled=segment(high,models,data,t),
                        by_model={m:segment(high,[m],data,t) for m in models})
            if t in ('lcc','extraction'):
                field='dataset' if t=='lcc' else 'mode'
                for value in sorted({panel[i]['metadata'][field] for i in ids}):
                    subset=[i for i in ids if panel[i]['metadata'][field]==value]
                    entry['subtypes'][value]=segment(subset,models,data,t)
            if phase=='held_out':
                i=ids[0];m=MODELS[-1]
                if i in complete([i],[m],data):
                    row=panel[i];arms={}
                    for a in ARMS:
                        r=data[m,i,a]
                        arms[a]={k:r[k] for k in ('output','score','halt','generated_tokens','prompt_tokens',*EXTRA[t])}
                    report['examples'].append(dict(task=t,model=m,id=i,index=row['index'],query=row['query'],
                                                   references=row['answers'],arms=arms))
    if report['status']=='final' and not lock:raise ValueError('Complete study lacks selection lock')
    return report


def num(v,d=1):
    return '—' if v is None else f'{v:,.{d}f}'


def effect(v):
    if not v:return '—'
    ci=v['ci95'];tail='' if ci is None else f' [{ci[0]:.1f}, {ci[1]:.1f}]'
    return f'{v["value"]:+.1f}'+tail


def table(headers,rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(h)+'</th>' for h in headers)
            +'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)
            +'</tbody></table></div>')


def plot(directory,results,phase):
    data=results['splits'][phase]
    if not any(e['pooled']['n'] for e in data.values()):return False
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=('#46535f','#277b91','#c76a36','#79915e')
    fig,axes=plt.subplots(2,2,figsize=(10,6.5))
    fig.subplots_adjust(left=.075,right=.98,top=.94,bottom=.17,hspace=.47,wspace=.22)
    for (t,e),ax in zip(data.items(),axes.flat):
        x=np.arange(3);cohort=e['pooled']
        case_label='case' if cohort['n']==1 else 'cases'
        ax.set_title(f"{TASKS[t]}  ·  {cohort['n']} {case_label}",loc='left',fontsize=12)
        if not cohort['n']:
            ax.set_axis_off();continue
        for j,a in enumerate(ARMS):
            arm=cohort['absolute'][a];v=100*arm['score'];base=cohort['absolute']['full']['seconds']
            time=100*arm['seconds']/base
            work=100*arm['matrix_flops']/cohort['absolute']['full']['matrix_flops'];pos=x+(.21*j-.315)
            ax.bar(pos,[v,time,work],width=.20,color=colors[j],label=ARM_LABEL[a])
            if arm['score_ci95']:
                low,high=np.array(arm['score_ci95'])*100
                ax.vlines(pos[0],low,high,color='#1b252c',linewidth=1)
            if a!='full':
                for index,metric in [(1,'request_saved_pct'),(2,'matrix_flops_saved_pct')]:
                    vci=cohort['paired'][a+'_vs_full'][metric]['ci95']
                    if vci:ax.vlines(pos[index],100-vci[1],100-vci[0],color='#1b252c',linewidth=1)
        ax.set_xticks(x,[METRIC[t]+'\n× 100','request time\n% of full','matrix FLOPs\n% of full'],fontsize=9)
        ax.set_ylim(bottom=0,top=max(110,ax.get_ylim()[1]));ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.17)
        for side in ('top','right'):ax.spines[side].set_visible(False)
    handles,labels=next(ax for ax in axes.flat if len(ax.patches)).get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.012),ncol=4,frameon=False)
    temp=directory/f'.{phase}.{os.getpid()}.png'
    fig.savefig(temp,dpi=155);plt.close(fig);temp.replace(directory/(phase+'.png'))
    return True


def write_report(folder,report):
    dest=folder/'report';dest.mkdir(exist_ok=True)
    examples=report['examples']
    write(dest/'examples.json',examples)
    complete_run=report['status']=='final';lock=report['selection']
    title='Context shortening across four generation tasks'
    parts=['<h1>'+title+'</h1>',
           f'<p><strong>{"Final" if complete_run else "Partial"} results.</strong> {report["completed"]:,} of {report["expected"]:,} planned requests are present. Three models contribute development cases. Four models contribute held-out cases. Full text and the three selectors use the same frozen model weights and recompute the entire prefix at each generated token.</p>',
           '<p><a href="summary.json">All estimates, intervals and source IDs</a> · <a href="../protocol.json">Analysis protocol</a> · <a href="examples.json">Generated outputs and references</a></p>']
    parts.append(table(['Model',*TASKS.values()],[[MODEL_LABEL[m],*[f'{v["complete_cases"]}/{v["planned_cases"]}' for v in report['progress'][m].values()]] for m in MODELS]))
    if 'execution_72b' in report:
        merge=report['execution_72b']['merge']
        board_counts=', '.join(f'{w["new_rows"]} requests on GPUs {w["device_ids"]}' for w in merge['workers'])
        parts.append(f'<p>The Qwen 72B run retained {merge["original_rows"]} requests from its initial GPU pair. The remaining work comprised {escape(board_counts)}. The merged shard contains {merge["final_rows"]} unique requests. The machine-readable summary includes the case assignments and the verified shard hash.</p>')
    parts.append('<p>Counts show cases with all four arms. All mean scores below use each task’s native metric. Model-specific estimates use their complete cases. Pooled estimates require the same cases to be complete on every model in the split. Pooled score changes weight the models equally. Pooled percentages saved compare total time or work across the matched requests, so slower requests contribute more to those ratios.</p>')
    parts.append(table(['Arm','Source text presented to the model'],[
        ['Full text','Entire original context.'],
        ['Paper BM25','The frozen QA selector keeps short inputs or falls back when query coverage is low or matches are dispersed. When it shortens text, it ranks blocks using BM25, nearby evidence and linked titles, targeting 38% with a 1,536-token minimum.'],
        ['Task-aware half','Keeps half the source budget. Classification retrieves examples with label coverage. News prioritizes article leads and topic terms. Code protects the visible tail and retrieves related earlier spans. Extraction ranks ledger rows using the requested IDs or filter terms.'],
        ['Head/tail half','Uses the same half-context budget, divided between the beginning and end.']]))
    parts.append('<h2>Policy selection</h2><p>Each task has 16 development and 16 held-out cases. Indices with remainder 0 or 3 modulo four form development. This balances both code sources and both extraction formats. A policy qualifies if its average development score is within one point of full text and every model is within four points. We choose the lowest summed request-time ratio among qualifying policies, including full text.</p>')
    if lock:
        rows=[]
        for t,l in lock['tasks'].items():
            a=l['selected'];detail=l['arms'][a]
            rows.append([TASKS[t],ARM_LABEL[a],num(detail['average_score_delta']*100,2),
                         num(min(detail['score_delta_by_model'].values())*100,2),num(detail['normalized_time_sum']/3,3)])
        parts.append(table(['Task','Frozen arm','Mean score Δ (pt)','Lowest model Δ (pt)','Mean time / full'],rows))
        parts.append('<p><a href="../selection_lock.json">Frozen selection and development evidence hash</a>. The selection tolerances apply to development point estimates. Held-out intervals show the remaining uncertainty.</p>')
        rows=[]
        for t,e in report['splits']['held_out'].items():
            pool=e['pooled'];a=lock['tasks'][t]['selected']
            if not pool['n']:continue
            p=pool['paired'].get(a+'_vs_full',{})
            baseline=dict(value=0,ci95=[0,0])
            rows.append([TASKS[t],ARM_LABEL[a],pool['n'],num(pool['absolute']['full']['score']*100),
                         num(pool['absolute'][a]['score']*100),effect(p.get('score_delta',baseline)),
                         effect(p.get('request_saved_pct',baseline)),effect(p.get('matrix_flops_saved_pct',baseline))])
        if rows:parts.append('<h3>Frozen choices on held-out cases</h3>'+table(['Task','Selected arm','Sources','Full score ×100','Selected score ×100','Δ score (pt)','Request saved %','Matrix work saved %'],rows))
    else:parts.append('<p>The development cohort is incomplete. Held-out scores will appear after all four choices are frozen.</p>')
    for phase in sorted(report['splits'],reverse=True):
        data=report['splits'][phase];name='Held-out' if phase=='held_out' else 'Development'
        parts.append('<h2>'+name+' results</h2>')
        if plot(dest,report,phase):
            parts.append(f'<figure><img src="{phase}.png" alt="{name} scores, request time and matrix work by task and arm"><figcaption>Higher scores, lower times and lower matrix work are favorable. Lines show 95% source-bootstrap intervals. Full text defines 100% for time and matrix FLOPs in each task.</figcaption></figure>')
        for t,e in data.items():
            parts.append('<h3>'+TASKS[t]+'</h3>')
            pool=e['pooled'];n=pool['n'];ng=len(MODELS) if phase=='held_out' else 3
            parts.append(f'<p>{n} of 16 sources paired across {ng} models. Primary score measures {escape(METRIC[t])}.</p>')
            parts.append('<p>'+escape(SCORING[t])+'</p>')
            def abs_rows():
                rows=[]
                for m,q in [('Pooled',pool)]+[(MODEL_LABEL[m],s) for m,s in e['by_model'].items()]:
                    if not q['n']:continue
                    for a,v in q['absolute'].items():
                        strict=('exact_label' if t=='trec' else 'exact_line' if t=='lcc' else 'schema_valid' if t=='extraction' else None)
                        rows.append([m,ARM_LABEL[a],q['n'],num(100*v['score']),num(100*v[strict]) if strict else '—',
                                     num(100*v['cap']),num(v['prompt_tokens'],0),num(v['generated_tokens']),num(v['prep_seconds']*1000,0),
                                     num(v['first_seconds']*1000,0),num(v['seconds'],2),num(v['matrix_flops']/1e15,2),num(v['peak_gib'],2)])
                return rows
            strict_title={'trec':'Exact label %','lcc':'Exact line %','extraction':'Valid schema %','multi_news':'Strict metric'}[t]
            rows=abs_rows()
            if rows:parts.append('<details><summary>Absolute scores, stopping and costs by arm and model</summary>'+table(
                ['Model','Arm','Cases','Score ×100',strict_title,'At cap %','Prompt tokens','Output tokens','Prep ms','First ms','Request s','PFLOP','Peak GiB'],rows)+'</details>')
            if not n:continue
            comparisons=[]
            for a in ARMS[1:]:
                pair=pool['paired'][a+'_vs_full'];tag=' (selected)' if phase=='held_out' and lock['tasks'][t]['selected']==a else ''
                comparisons.append([ARM_LABEL[a]+tag,num(pool['absolute'][a]['score']*100),effect(pair['score_delta']),
                    effect(pair['request_saved_pct']),effect(pair['common_steps_saved_pct']),effect(pair['matrix_flops_saved_pct'])])
            reference=pool['absolute']['full'];parts.append(f'<p>Full text scored {num(100*reference["score"])} and took {num(reference["seconds"],2)} seconds per request.</p>')
            stops=[[ARM_LABEL[a],num(v['retained_context_tokens']),num(100*v['fallback']),num(100*v['eos']),
                    num(100*v['line']),num(100*v['cap']),num(100*v['empty_output'])] for a,v in pool['absolute'].items()]
            parts.append('<details><summary>Context retention and generation cutoff rates</summary>'+table(
                ['Arm','Retained context tokens','Selector fallback %','EOS %','Line stop %','At cap %','Empty output %'],stops)+'</details>')
            parts.append(table(['Compared with full','Score ×100','Δ score (pt)','Request saved %','Matched steps saved %','Matrix work saved %'],comparisons))
            direct=[]
            for ref,a in combinations(ARMS[1:],2):
                pair=pool['paired'][a+'_vs_'+ref]
                direct.append([ARM_LABEL[a],ARM_LABEL[ref],effect(pair['score_delta']),effect(pair['request_saved_pct']),effect(pair['common_steps_saved_pct'])])
            parts.append('<details><summary>Direct comparisons between selectors</summary>'+table(
                ['Candidate','Reference','Δ score (pt)','Request saved %','Matched steps saved %'],direct)+'</details>')
            if t=='extraction':
                parts.append(table(['Arm','Strict exact set %','Exact after fence removal %','Outer fence %','Valid JSON array %','Valid schema %','Mean record F1 ×100','Expected records','Matched records'],
                    [[ARM_LABEL[a],num(100*v['score']),num(100*v['content_only_exact']),num(100*v['outer_json_fence']),num(100*v['json_array']),num(100*v['schema_valid']),
                      num(100*v['record_f1']),num(v['expected_records']),num(v['matched_records'])] for a,v in pool['absolute'].items()]))
                parts.append('<p>The secondary exact-set score strips one enclosing Markdown code block with an empty or JSON language tag and then applies the same typed-record scorer. Prose, invalid JSON and incorrect records receive their original score. Policy selection uses the strict score.</p>')
            if e['subtypes']:
                rows=[[variant,s['n'],*[num(100*s['absolute'][a]['score']) if s['n'] else '—' for a in ARMS]] for variant,s in e['subtypes'].items()]
                parts.append(table(['Source / format','Cases',*[ARM_LABEL[a] for a in ARMS]],rows))
            rows=[]
            for cutoff,sub in e['high_context'].items():
                s=sub['pooled']
                for a in ARMS:
                    if not s['n']:break
                    pair=s['paired'].get(a+'_vs_full',{})
                    rows.append([cutoff,ARM_LABEL[a],f'{s["n"]}/{sub["panel_n"]}',num(100*s['absolute'][a]['score']),
                                 effect(pair.get('score_delta')),effect(pair.get('request_saved_pct'))])
            if rows:parts.append('<details><summary>Longer prompts</summary>'+table(['Reference tokens ≥','Arm','Paired / planned','Score ×100','Δ score (pt)','Request saved %'],rows)+'</details>')
            else:parts.append('<p>No complete pooled cases reached 8,192 reference prompt tokens in this split.</p>')
    if examples:
        parts.append('<h2>Generated answers</h2><p>Each example uses the first held-out source in that task on Qwen 72B. The linked JSON preserves the complete outputs.</p>')
        for e in examples:
            refs=json.dumps(e['references'],ensure_ascii=False)
            parts.append('<details><summary>'+TASKS[e['task']]+' · '+escape(str(e['id']))+'</summary><p>'+escape(e['query'])+'</p><p><strong>Reference</strong></p><pre>'+escape(refs[:2400])+'</pre>')
            for a,v in e['arms'].items():
                parts.append('<p><strong>'+ARM_LABEL[a]+'</strong> · score '+num(100*v['score'])+' · '+escape(v['halt'])+'</p><pre>'+escape(v['output'][:2400])+'</pre>')
            parts.append('</details>')
    parts.append('<h2>Reading the measurements</h2><p>All comparisons pair the same sources and use 20,000 source-level bootstrap draws within each task. Each pooled draw keeps model observations together. Sparse subgroups have wide or degenerate intervals. Intervals describe individual contrasts and do not adjust for testing multiple arms.</p><p>Request time includes CPU selection, tokenization, full-prefix forwards and final detokenization. First-token time includes preparation. Matched-step time compares the two arms through the shorter output’s last shared forward count, including preparation, even if their emitted text diverges. Modeled matrix work counts two operations per multiply-add using each model’s native attention windows and every executed forward. Peak memory sums per-device peak allocated bytes, including weights. Longer-prompt thresholds use the same frozen reference tokenizer for every host. The two thresholds overlap.</p>')
    style='body{max-width:1120px;margin:3rem auto;padding:0 1.2rem 4rem;color:#22303a;font:16px/1.55 system-ui,sans-serif}h1,h2,h3{line-height:1.2}h1{font-size:2.25rem}h2{margin-top:2.5rem;border-bottom:1px solid #bbc9cd;padding-bottom:.35rem}h3{margin-top:2rem}p,figcaption{max-width:88ch}figure{margin:1rem 0}img{width:100%;max-width:950px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;margin:.8rem 0 1.2rem;font-size:.85rem}td,th{text-align:right;padding:.4rem .5rem;border-bottom:1px solid #d8e1e4}th{background:#f2f5f6}td:first-child,th:first-child{text-align:left}summary{cursor:pointer;color:#1d576a}details{margin:.7rem 0}a{color:#1d576a}pre{white-space:pre-wrap;font-size:.85rem;background:#f4f6f7;padding:.7rem}figcaption{font-size:.9rem}'
    temp=dest/f'.index.{os.getpid()}.tmp'
    temp.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+style+'</style><main>'+''.join(parts)+'</main></html>',encoding='utf-8')
    temp.replace(dest/'index.html')
    write(dest/'summary.json',report)  # Publish the completion marker after the matching HTML and figures.


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=HERE)
    args=parser.parse_args()
    result=analyze(args.folder)
    write_report(args.folder,result)
    print(result['status'],result['completed'],'/',result['expected'],'requests; selection frozen:',result['selection'] is not None)
