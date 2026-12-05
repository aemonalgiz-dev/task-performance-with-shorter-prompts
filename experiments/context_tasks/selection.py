"""Prepare intact chat prompts and source-only ablations without loading model weights."""
import hashlib
import importlib.util
import math
import re
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from time import perf_counter


PAPER = Path(__file__).resolve().parents[1] / "impact_04_question_blocks" / "select_context.py"
PAPER_SHA = "acb59def0dc8841702dc498fecdd29fec103bae623fb7e240a957838d31858f8"
if hashlib.sha256(PAPER.read_bytes()).hexdigest() != PAPER_SHA:
    raise RuntimeError("The original paper selector does not match the frozen source.")
spec = importlib.util.spec_from_file_location("frozen_question_selector", PAPER)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

MODES = ("full", "paper", "paper_bm25", "bm25_half", "task_half", "headtail_half")
QA_PREFIX = ("Use the text below to answer the question. Reply with the answer only. "
             "If the text does not answer the question, reply unanswerable.\n\n")


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def decode(tok, ids):
    return tok.decode(ids, clean_up_tokenization_spaces=False)


def fixed_bm25(tok, text, query, budget, n):
    """The archived evaluate.select(...,'bm25',budget,full_n) wrapper."""
    if budget >= n:
        return text
    index = original.Index(text, query, tok)
    candidate = original.control(index, "bm25", min(n, budget + 32))
    ids = encode(tok, candidate)
    if len(ids) < budget - 2:
        raise ValueError("Control undershot budget")
    return decode(tok, ids[:budget])


def terms(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


def scores(texts, query):
    counts = [Counter(terms(s)) for s in texts]
    n = len(counts)
    lengths = [sum(c.values()) for c in counts]
    mean = sum(lengths) / max(1, n)
    df = Counter(w for c in counts for w in c)
    words = set(terms(query))
    return [sum(math.log1p((n - df[w] + .5)/(df[w] + .5)) * c[w]*2.2 /
                (c[w] + 1.2*(.25+.75*length/max(1, mean))) for w in sorted(words) if c[w])
            for c,length in zip(counts,lengths)]


def ordered_spans(tok, text, ids, task, query, budget):
    """Rank disjoint native-token ranges using only visible input and task format."""
    n = len(ids)
    def tiles(start, end):
        return [(i,min(i+96,end)) for i in range(start,end,96)]
    def regions(pattern):
        starts = [m.start() for m in re.finditer(pattern,text)]
        if not starts:
            return [(0,n)]
        if tok.is_fast:
            offsets = tok(text,add_special_tokens=False,return_offsets_mapping=True)["offset_mapping"]
            ends = [end for _,end in offsets]
            bounds = [bisect_right(ends, x) for x in starts]
        else:
            bounds = [len(encode(tok,text[:x])) for x in starts]
        bounds = sorted({0,n,*bounds})
        return list(zip(bounds,bounds[1:]))
    def ranked(spans, query_text):
        ss = scores([decode(tok,ids[i:j]) for i,j in spans], query_text)
        return sorted(range(len(spans)),key=lambda i:(-ss[i],i))
    if task == "lcc":
        tail = n-max(1,budget//2)
        spans = tiles(0,tail)
        # The endpoint of the source always survives. Retrieve earlier definitions
        # and related uses from the remaining source with the visible cursor text.
        return [(tail,n)] + [spans[i] for i in ranked(spans,query)]
    if task == "extraction":
        # Rank complete input records before breaking the lowest-priority record.
        spans = regions(r"(?m)^\S")
        return [spans[i] for i in ranked(spans,query)]
    if task == "trec":
        spans = regions(r"(?im)^(?:question|input|q)\s*:")
        texts = [decode(tok,ids[i:j]) for i,j in spans]
        labels = [re.search(r"(?im)^(?:type|label|class)\s*:\s*([^\r\n]+)",s) for s in texts]
        ss = scores([s[:m.start()] if m else s for s,m in zip(texts,labels)],query)
        order = sorted(range(len(spans)),key=lambda i:(-ss[i],i))
        seen = set()
        first = []
        for i in order:
            if labels[i]:
                label = labels[i].group(1).strip().casefold()
                if label not in seen:
                    seen.add(label)
                    first.append(i)
        priority = set(first)
        return [spans[i] for i in first+[i for i in order if i not in priority]]
    if task == "multi_news":
        articles = regions(r"(?im)^\s*(?:passage|document|article|report)\s+\d+\s*:|\|{4,}")
        spans = [span for start,end in articles for span in tiles(start,end)]
        texts = [decode(tok,ids[i:j]) for i,j in spans]
        bags = [set(original.words(s)) for s in texts]
        freqs = Counter(w for bag in bags for w in bag)
        # Repeated content words identify cross-block topics without a reference
        # summary. Reserve the first tile of each report, then rank remaining tiles.
        topic = " ".join(w for w,_ in sorted(freqs.items(),key=lambda z:(-z[1],z[0]))[:24])
        ss = scores(texts,topic)
        leads = {a for a,_ in articles}
        order = sorted(range(len(spans)),key=lambda i:(spans[i][0] not in leads,-ss[i],i))
        return [spans[i] for i in order]
    spans = tiles(0,n)
    return [spans[i] for i in ranked(spans,query)]


def fixed_text(tok, text, ids, budget, task, query, positional):
    """Match the final retokenized source budget, preserving source order and code tail."""
    n = len(ids)
    order = None if positional else ordered_spans(tok,text,ids,task,query,budget)
    def render(take):
        if positional:
            front = (take+1)//2
            spans = [(0,front),(n-(take-front),n)]
        else:
            spans = []
            left = take
            for a,b in order:
                if left <= 0:
                    break
                end = min(b,a+left)
                spans.append((a,end))
                left -= end-a
        merged = []
        for a,b in sorted(spans):
            if a==b:
                continue
            if merged and merged[-1][1]==a:
                merged[-1]=(merged[-1][0],b)
            else:
                merged.append((a,b))
        return "\n\n".join(decode(tok,ids[a:b]) for a,b in merged),merged
    candidate = budget
    tried = set()
    best = None
    for _ in range(12):
        selected,spans = render(candidate)
        size = len(encode(tok,selected))
        if size==budget:
            return selected,spans
        if size<budget and (best is None or best[0]<size):
            best = (size,selected,spans)
        tried.add(candidate)
        candidate = max(0,min(n,candidate+budget-size))
        if candidate in tried:
            for offset in range(1,13):
                near = [k for k in (candidate-offset,candidate+offset) if 0<=k<=n and k not in tried]
                if near:
                    candidate=near[0]
                    break
    if best is None or budget-best[0]>2:
        raise ValueError(f"Cannot match selected source to {budget} tokens")
    return best[1],best[2]


def prepare(tokenizer, row, mode):
    """Return one list of prompt token IDs and traceable selection metadata.

    A task row supplies task/context/query, optionally protected prefix and suffix
    and a separate visible retrieval_query. QA rows with context/question use
    the original QA chat message. All selectors work on source text alone.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown context selection mode {mode}")
    start = perf_counter()
    text = row["context"]
    query = row["query"] if "query" in row else row["question"]
    task = row.get("task","qa")
    ids = None if mode=="full" else encode(tokenizer,text)
    n = None if ids is None else len(ids)
    budget = None if n is None else (n+1)//2
    meta = {"fallback":False, "selector_sha256":PAPER_SHA}
    spans = None
    if mode=="full" or not n:
        selected = text
        budget = n
    elif mode in ("paper","paper_bm25"):
        selected,details = original.Index(text,query,tokenizer).policy()
        meta.update(details)
        budget = len(encode(tokenizer,selected))
        if mode=="paper_bm25":
            selected = fixed_bm25(tokenizer,text,query,budget,n)
    elif mode=="bm25_half":
        selected = fixed_bm25(tokenizer,text,query,budget,n)
    elif budget>=n:
        selected = text
    else:
        search = row.get("retrieval_query",query)
        if task=="lcc" and "retrieval_query" not in row:
            search = "\n".join(text.rstrip().splitlines()[-12:])
        selected,spans = fixed_text(tokenizer,text,ids,budget,task,search,mode=="headtail_half")
    selected_s = 0.0 if mode=="full" else perf_counter()-start
    chat_start = perf_counter()
    if ("prefix" in row) != ("suffix" in row):
        raise ValueError("Supply both protected prefix and suffix")
    if "prefix" in row:
        prefix,suffix = row["prefix"],row["suffix"]
    elif "question" in row and "query" not in row:
        prefix,suffix = QA_PREFIX,"\n\nQuestion: "+query
    else:
        prefix,suffix = "","\n\n"+query
    prompt_ids = tokenizer.apply_chat_template([{"role":"user","content":prefix+selected+suffix}],
              tokenize=True,add_generation_prompt=True,enable_thinking=False)
    if hasattr(prompt_ids,"tolist"):
        prompt_ids = prompt_ids.tolist()
    if not isinstance(prompt_ids,list) or (prompt_ids and not isinstance(prompt_ids[0],int)):
        raise ValueError("Expected a single, flat sequence of prompt token IDs")
    chat_s = perf_counter()-chat_start
    if n is None:
        n = len(encode(tokenizer,text))
        budget = n
    retained = n if selected is text else len(encode(tokenizer,selected))
    meta.update(mode=mode,full_context_tokens=n,target_budget=budget,
                retained_context_tokens=retained,n_prompt=len(prompt_ids),
                selected_context_id=hashlib.sha256(selected.encode()).hexdigest(),
                context_id=hashlib.sha256(text.encode()).hexdigest(),selector_s=selected_s,prepare_s=chat_s)
    if spans is not None:
        meta["source_token_spans"]=spans
    meta["diagnostic_s"]=perf_counter()-start-selected_s-chat_s
    return prompt_ids,meta
