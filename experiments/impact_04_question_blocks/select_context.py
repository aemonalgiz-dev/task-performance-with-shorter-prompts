"""Query-only evidence selection; labels and dataset names are deliberately absent."""
import math, re
from collections import Counter

STOP=set('a an are and as at be been being by can did do does for from had has have how in into is it its of on or that the their them there these they this those to was were what when where which who why with would according based passage paper text question author authors'.split())

def words(t):
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w)>1 and w not in STOP]

class Index:
    def __init__(self,text,query,tok):
        self.text,self.query,self.tok=text,query,tok
        self.context_ids=tok.encode(text,add_special_tokens=False)
        parts=re.split(r'(?m)(?=^Passage \d+:\s*$)',text)
        parts=[x for x in parts if x.strip()]
        self.blocks=[]
        self.has_titles=len(parts)>1
        for p,part in enumerate(parts):
            title=part.splitlines()[1].strip() if self.has_titles and len(part.splitlines())>1 else ''
            ids=tok.encode(part,add_special_tokens=False)
            for j in range(0,len(ids),192):
                chunk=ids[j:j+192]
                s=tok.decode(chunk,clean_up_tokenization_spaces=False)
                self.blocks.append((p,title,chunk,s,Counter(words(s))))
        self.n=len(self.blocks)
        self.query_terms=set(words(query))
        df=Counter(w for *_,freq in self.blocks for w in freq)
        self.idf={w:math.log(1+(self.n-d+.5)/(d+.5)) for w,d in df.items()}
        self.avg=sum(sum(b[4].values()) for b in self.blocks)/self.n

    def bm25(self,terms):
        scores=[]
        for *_,counts in self.blocks:
            length=sum(counts.values())
            k=1.2*(.25+.75*length/max(1,self.avg))
            scores.append(sum(self.idf.get(w,0)*2.2*counts[w]/(k+counts[w]) for w in terms if counts[w]))
        return scores

    def bundle(self,scores,budget):
        # Keep within-block and source order. Truncate only the lowest-ranked
        # included block when the budget runs out.
        selected={}
        for i in sorted(range(self.n),key=lambda k:(-scores[k],k)):
            take=self.blocks[i][2][:budget]
            selected[i]=take
            budget-=len(take)
            if budget<=0: break
        return '\n\n'.join(self.tok.decode(selected[i],clean_up_tokenization_spaces=False) for i in sorted(selected))

    def policy(self):
        scores=self.bm25(self.query_terms)
        order=sorted(range(self.n),key=lambda i:-scores[i])
        top=order[:3]
        covered=set().union(*(self.blocks[i][4].keys() for i in top))
        observed=sum(self.idf.get(w,math.log1p(self.n)) for w in self.query_terms)
        coverage=sum(self.idf.get(w,0) for w in self.query_terms & covered)/max(.01,observed)
        dispersion=scores[order[min(7,self.n-1)]]/max(.01,scores[order[0]])
        if len(self.context_ids)<=2048 or coverage<.48 or dispersion>.80:
            return self.text,dict(fallback=True,coverage=coverage,dispersion=dispersion)
        # Passage title bridges link first-hop evidence to other passages that
        # name the entity. Damp highly common titles, weigh stronger seeds more.
        enriched=scores.copy()
        for candidate,(p,title,_,_,ct) in enumerate(self.blocks):
            t=set(words(title))
            for rank,j in enumerate(top):
                if candidate==j: continue
                sp,st,_,_,sc=self.blocks[j]
                scale=scores[j]/(1+rank)
                if sp!=p and t:
                    overlap=sum(self.idf.get(w,0) for w in t if w in sc)
                    total=sum(self.idf.get(w,0) for w in t)
                    enriched[candidate]+=.65*scale*(overlap/max(.01,total))**2
                if abs(candidate-j)==1 and p==sp:
                    enriched[candidate]+=.30*scale
        budget=min(len(self.context_ids),max(1536,round(len(self.context_ids)*.38)))
        return self.bundle(enriched,budget),dict(fallback=False,coverage=coverage,dispersion=dispersion)

def control(index,mode,budget):
    ids=index.context_ids
    if budget>=len(ids): return index.text
    if mode=='bm25': return index.bundle(index.bm25(index.query_terms),budget)
    if mode=='headtail':
        head=(budget+1)//2
        return index.tok.decode(ids[:head],clean_up_tokenization_spaces=False)+'\n\n'+index.tok.decode(ids[len(ids)-(budget-head):],clean_up_tokenization_spaces=False)
    raise ValueError(mode)
