# Neural exact-span ranker. Independent of solution.py.
import os, re, json, zipfile, random, math, gc, bisect
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from tqdm.auto import tqdm

VERTICALS=['Goods','Transport','Realty','Services']
NUM=re.compile(r'\d+(?:(?:[.,]\d+)|(?:[ \u00a0\u202f]+\d{3}(?!\d)))*')
WORD=re.compile(r'[а-яёa-z]+',re.I)
MASK=re.compile(r'<[^>\n]{1,100}>|\\u[0-9a-fA-F]{4}')
SUFFIX=re.compile(r'[ \u00a0\u202f]*(?:тысяч(?:ами|ей|и|у|а)?|тысч|тыщ(?:и|у|а)?|тыс\.?|млрд\.?|млн\.?|миллион(?:ов|а)?|мильон(?:ов|а)?|мил\.?|мл\.?|лям(?:ов|а)?|т(?:[ .]*р\.?)?\.?|[кkмm]|руб(?:лей|ля|ль|\.?)|рэ|р\.?|₽|\$|€|доллар(?:ов|а)?|usd|eur|тенге|дирхам(?:ов|а)?)(?![а-яёa-z])',re.I)
NUMWORD=re.compile(r'(?:ноль|один|одна|одну|дв[аеух]|тр[иеё](?:х|м)?|четыр[её](?:х)?|пять|шесть|семь|восемь|девять|десять|(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтора|полторы|полтинник|сотк[ауи]|десятк[ауи]|пят[её]рк[ауи]|единичку|миллион(?:ов|а)?|мильон|милион|лям(?:ов|а|он)?|лимон|тыс(?:яч(?:а|у|и)?)?|тыщ[ауи]?|полмиллиона|полцены|пару|двестиписят|пятьсят)',re.I)
def learn_suffix(df):
    c=Counter()
    for t in df.target:
        m=NUM.match(t)
        if m and m.end()<len(t):
            s=t[m.end():].lower()
            if len(s)<=22 and not re.search(r'\d',s): c[s]+=1
    return tuple(s for s,n in c.items() if n>=2 and not SUFFIX.fullmatch(s))

def candidates(text,extra=()):
    t=MASK.sub(lambda m:' '*len(m.group()),text); out=set()
    def add(a,b):
        while a<b and text[a].isspace(): a+=1
        while a<b and text[b-1].isspace(): b-=1
        if 0<b-a<=85: out.add((a,b))
    def expand(a,b):
        add(a,b); cur=b
        for _ in range(2):
            m=SUFFIX.match(t,cur)
            if not m: break
            e=m.end(); add(a,e)
            if t[e-1:e]=='.': add(a,e-1)
            if t[e:e+1]=='.': add(a,e+1)
            cur=e
        for s in extra:
            if t[b:b+len(s)].lower()==s: add(a,b+len(s))
        if cur>b:
            n=re.match(r'\s+\d{1,3}(?!\d)',t[cur:])
            if n:
                end=cur+n.end(); add(a,end)
                sm=SUFFIX.match(t,end)
                if sm: add(a,sm.end())
    for m in NUM.finditer(t):
        a,b=m.span(); expand(a,b)
        for p in re.finditer(r'\d+',m.group()):
            if p.start() and m.group()[p.start()-1].isspace(): expand(a+p.start(),a+p.end())
            if p.start()==0 and m.group()[p.end():p.end()+1].isspace(): add(a,a+p.end())
        s=re.match(r'-(?:ку|ка|к|тысяч\w*)\b',t[b:],re.I)
        if s: add(a,b+s.end())
    words=list(WORD.finditer(t))
    for i,w in enumerate(words):
        if not NUMWORD.fullmatch(w.group()): continue
        a,b=w.span(); expand(a,b)
        for w2 in words[i+1:i+5]:
            if not t[b:w2.start()].isspace() or not NUMWORD.fullmatch(w2.group()): break
            b=w2.end(); expand(a,b)
        if re.search(r'мил|лям|лимон|тыс|тыщ',w.group(),re.I):
            n=re.match(r'\s+(?:за\s+)?\d+(?:[.,]\d+)?',t[b:],re.I)
            if n: expand(a,b+n.end())
    for m in re.finditer(r'пол\s+цены|лям\s+чик',t,re.I): add(*m.span())
    return sorted(out)

@lru_cache(maxsize=100000)
def amount(s):
    l=s.lower(); m=NUM.search(l)
    if not m:
        if re.search('мил|лям|лимон',l): return 1e6
        if re.search('тыс|тыщ',l): return 1000.
        if 'сотк' in l: return 100.
        if 'полтин' in l: return 50.
        return 0.
    n=re.sub(r'\s','',m.group())
    try:
        if re.fullmatch(r'\d{1,3}(?:[.,]\d{3})+',n): v=float(re.sub('[.,]','',n))
        else: v=float(n.replace(',','.'))
    except ValueError: return 0.
    suff=l[m.end():].strip()
    if re.match(r'млн|мил|миль|лям|м\b|m\b|мл\b',suff): v*=1e6
    elif re.match(r'тыс|тыщ|т(?:\b|р|\.)|[кk]\b',suff): v*=1000
    return min(v,1e30)


# Extra forms observed in development; no targets from validation/test are used
# by the running pipeline. The grammar is intentionally broader than v1.
EXT = re.compile(r"(?:\d+(?:[.,'’]\d+)*)(?:\s*[-–—+]\s*\d+(?:[.,'’]\d+)*)+|\d+(?:[.,'’]\d+)+|\d+(?:[.,]\d+)*\s*(?:в\s+месяц|за\s+месяц|\+\s*ку|(?:руб\.?|р\.?)\s*/\s*(?:мес\.?|сут\.?|час)|мр|т[иы]ш|ть|лур)(?![а-яёa-z])", re.I)
MORE_SUFFIX = re.compile(r'\s*(?:руб\.?|р\.?|₽|тыс\.?|т\.?р\.?|к|млн\.?)(?:\s*/\s*(?:мес\.?|сут\.?|час))?(?![а-яёa-z])', re.I)
WORD_MORE = re.compile(r'\b(?:тр[её]хсот|двухсот|четыр[её]хсот|пятисот|шестисот|семисот|восьмисот|девятисот|полторашк[ауи]|полляма|поллямчика|косар[ьяей]+|штук[аиу])\b',re.I)

def expanded(text, extra):
    out=set(candidates(text,extra))
    masked=MASK.sub(lambda m:' '*len(m.group()),text)
    def add(a,b):
        while a<b and text[a].isspace(): a+=1
        while a<b and text[b-1].isspace(): b-=1
        if 0<b-a<=85: out.add((a,b))
    for pat in (EXT,WORD_MORE):
        for m in pat.finditer(masked):
            add(*m.span())
            s=MORE_SUFFIX.match(masked,m.end())
            if s: add(m.start(),s.end())
    for a,b in list(out):
        for pat in (MORE_SUFFIX, re.compile(r'\s*(?:в\s+месяц|за\s+месяц|\+\s*ку)(?![а-яёa-z])',re.I)):
            m=pat.match(masked,b)
            if m: add(a,m.end())
        if masked[b:b+1]=='.': add(a,b+1)
    # Match rare exact suffixes learned on train only, including punctuation.
    return sorted(out)


def load_data(path):
    path=Path(path)
    if path.is_file():
        with zipfile.ZipFile(path) as z:
            names={Path(n).name:n for n in z.namelist() if not n.endswith('/')}
            return [pd.read_csv(z.open(names[k+'.csv']),dtype=str,keep_default_na=False) for k in ('train','val','test')]
    return [pd.read_csv(path/(k+'.csv'),dtype=str,keep_default_na=False) for k in ('train','val','test')]

# Multi-architecture OOF ensemble. Configuration is supplied by the notebook.
import hashlib, pickle, copy, time, sqlite3, subprocess, sys, tempfile, argparse
from sklearn.model_selection import StratifiedKFold, train_test_split
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from scipy.stats import rankdata

CATS={'Goods':'товары','Transport':'транспорт','Realty':'недвижимость','Services':'услуги'}
PAT={k:re.compile(v,re.I) for k,v in {
 'buyout':r'выкуп|скуп|сдать на|продам|продать|вы покупае|возьм[её]те|купите',
 'buy':r'куплю|заберу|возьму|закажу|готов[аы]?\s+(?:купить|заплатить)|записат',
 'budget':r'бюджет|максимум|потолок|на руках|цену вижу|не дороже|сколько готовы',
 'offer':r'уступ|торг|отдадите|отдам|соглас|предлага|готов|можно за|давай|сможете',
 'min':r'минимум|крайн|последн|ниже|меньше|сниз|хотел|но могу',
 'other':r'предложили|наш[её]л|заказал|купил|покупал|продан|уже|рынок|перепродаж',
 'price':r'цен[аыуеой]|стоимост|сколько|сумм|руб|тысяч|\bденег\b|плат',
 'reject':r'дорого|дороговато|не подход|не устро|откаж|не интерес|не смогу',
 'confirm':r'верно|правильно|так же|окончательн|устроит|подойд|соглас',
 'tech':r'пробег|\bгод|\bчас|минут|метр|\bкг\b|\bсм\b|\bмм\b|м²|размер|модель|частот|гиг|мощност|штук|комнат|площад',
 'discount':r'скидк|доплат|обмен|доставк|процент|предоплат',
}.items()}

class Chat:
    def __init__(self,row,extra):
        self.id=row.chat_id; self.vertical=row.vertical; self.target=getattr(row,'target',None)
        self.texts=[]; self.sides=[]; self.segments=[]; self.spans=defaultdict(list)
        parts=[f'Категория: {CATS[self.vertical]}.\n']; pos=len(parts[0])
        for msg in json.loads(row.payload):
            t=msg.get('text') or ''; side=bool(msg['side'])
            # Skip media-only turns and exact consecutive repetitions; keep original text for spans.
            if not MASK.sub('',t).strip(): continue
            if self.texts and t==self.texts[-1] and side==self.sides[-1]: continue
            i=len(self.texts); self.texts.append(t); self.sides.append(side)
            marker='Продавец: ' if side else 'Покупатель: '
            parts.append(marker); pos+=len(marker); self.segments.append((pos,pos+len(t)))
            for a,b in expanded(t,extra): self.spans[t[a:b]].append((pos+a,pos+b,i,a,b))
            parts.extend([t,'\n']); pos+=len(t)+1
        self.text=''.join(parts)
        self.role_text=['\n'.join(t for t,s in zip(self.texts,self.sides) if s==role) for role in (False,True)]
        self.flags=[float(bool(p.search(t))) for t in self.role_text for p in PAT.values()]
        self.amounts=sorted({amount(s) for s in self.spans})
    def occurrences(self,s):
        if s in self.spans: return self.spans[s]
        out=[]
        if not s or s=='NONE': return out
        for i,t in enumerate(self.texts):
            for m in re.finditer(re.escape(s),t):
                a,b=m.span(); start=self.segments[i][0]; out.append((start+a,start+b,i,a,b))
        return out
    def features(self,s):
        occ=self.occurrences(s); v=amount(s); z=math.log1p(v); n=len(self.texts)
        buyer=[o for o in occ if not self.sides[o[2]]]; seller=[o for o in occ if self.sides[o[2]]]
        f=[z,len(s),sum(x.isdigit() for x in s),sum(x.isalpha() for x in s),int(' ' in s),int('.' in s),int(',' in s),
           int(bool(SUFFIX.search(s))),len(occ),len(buyer),len(seller),n,len(self.text),len(self.spans),
           bisect.bisect_left(self.amounts,v),len(self.amounts)-bisect.bisect_right(self.amounts,v),
           min((o[2]/max(1,n-1) for o in occ),default=-1),max((o[2]/max(1,n-1) for o in occ),default=-1)]
        f+=self.flags
        # All occurrences, nearby turns, both sides. No target-dependent features.
        for subset in (buyer,seller):
            contexts=[' '.join(self.texts[max(0,i-1):i+2]) for _,_,i,_,_ in subset]
            local=[self.texts[i][max(0,a-100):b+100] for _,_,i,a,b in subset]
            for p in PAT.values(): f.extend([sum(bool(p.search(t)) for t in local),sum(bool(p.search(t)) for t in contexts)])
        return f
    def make_marked(self,s,budget_chars=8000):
        # Prefer latest buyer occurrence; otherwise seller. Include first/last global context separately.
        occ=self.occurrences(s)
        if not occ: return self.text[:budget_chars]+'\nКандидат: '+s
        a,b,i,_,_=max(occ,key=lambda o:(not self.sides[o[2]],o[0]))
        room=max(100,budget_chars//2)
        return self.text[max(0,a-room):a]+' [PRICE] '+self.text[a:b]+' [/PRICE] '+self.text[b:b+room]

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def strat(df): return df.vertical.astype(str)+'_'+df.target.ne('NONE').astype(str)
def metric(df,p):
    y=df.target.to_numpy(); p=np.asarray(p); out={}
    for v in CATS:
        m=df.vertical.to_numpy()==v; a=y[m]; b=p[m]
        out[v]=float(2*((a==b)&(a!='NONE')).sum()/max(1,(a!='NONE').sum()+(b!='NONE').sum()))
    out['macro']=float(np.mean(list(out.values()))); return out

def atomic_pickle(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp')
    with open(tmp,'wb') as f: pickle.dump(obj,f,protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp,path)

def read_pickle(path):
    with open(path,'rb') as f: return pickle.load(f)

def tokenizer_for(name):
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(name,use_fast=True)
    if not t.is_fast or t.cls_token_id is None or t.sep_token_id is None: raise ValueError(f'Fast encoder tokenizer required: {name}')
    return t

# Runtime-only optimizations. No truncation or changes to candidate grammar.
RUNTIME = {}
TOKEN_DB = None

class LengthBatchSampler(Sampler):
    """Sortish batches: same batch size/number of updates, much less padding."""
    def __init__(self, rows, batch, shuffle=False, seed=42, bucket_batches=32):
        self.lengths = [len(r['ids']) for r in rows]
        self.batch = batch; self.shuffle = shuffle; self.seed = seed
        self.bucket_batches = bucket_batches; self.epoch = 0
    def __len__(self): return math.ceil(len(self.lengths)/self.batch)
    def __iter__(self):
        rng = random.Random(self.seed + self.epoch); self.epoch += 1
        idx = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(idx); size = self.batch*self.bucket_batches
            for lo in range(0,len(idx),size):
                idx[lo:lo+size] = sorted(idx[lo:lo+size],key=self.lengths.__getitem__)
        else: idx.sort(key=self.lengths.__getitem__)
        batches = [idx[i:i+self.batch] for i in range(0,len(idx),self.batch)]
        if self.shuffle:
            # Keep the partial batch at the end, preserving accumulation semantics.
            partial = batches.pop() if batches and len(batches[-1])<self.batch else None
            rng.shuffle(batches)
            if partial is not None: batches.append(partial)
        yield from batches


def fast_loader(data, batch, collate, device, shuffle=False, seed=42):
    rows = data.rows if hasattr(data,'rows') else data
    kw = dict(collate_fn=collate,num_workers=0,pin_memory=device.type=='cuda' and RUNTIME.get('PIN_MEMORY',True))
    if RUNTIME.get('LENGTH_BUCKETING',True):
        return DataLoader(rows,batch_sampler=LengthBatchSampler(rows,batch,shuffle,seed,RUNTIME.get('BUCKET_BATCHES',32)),**kw)
    return DataLoader(rows,batch_size=batch,shuffle=shuffle,generator=torch.Generator().manual_seed(seed),**kw)


def token_stream(chats,tok):
    """Batch tokenization + persistent cache of raw IDs/offsets (not targets).
    Cache key includes serialized tokenizer, so different models/revisions stay isolated.
    Raw offsets are reused; fold-specific candidate mapping is still computed separately.
    """
    global TOKEN_DB
    fingerprint=getattr(tok,'_ma_fingerprint',None)
    if fingerprint is None:
        fingerprint=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
        tok._ma_fingerprint=fingerprint
    use_cache=RUNTIME.get('TOKEN_CACHE',True) and TOKEN_DB is not None
    for lo in range(0,len(chats),128):
        chunk=chats[lo:lo+128]; found={}; missing=[]; keys=[]
        for c in chunk:
            key=hashlib.sha256((fingerprint+'\0'+c.text).encode('utf-8',errors='surrogatepass')).hexdigest()
            keys.append(key)
        if use_cache:
            q=','.join('?' for _ in keys)
            found=dict(TOKEN_DB.execute('SELECT k,v FROM tokens WHERE k IN ('+q+')',keys).fetchall())
        missing=[i for i,k in enumerate(keys) if k not in found]
        if missing:
            e=tok([chunk[i].text for i in missing],add_special_tokens=False,return_offsets_mapping=True,verbose=False)
            new={}
            for j,i in enumerate(missing):
                new[keys[i]]=pickle.dumps((e['input_ids'][j],e['offset_mapping'][j]),protocol=5)
            found.update(new)
            if use_cache:
                with TOKEN_DB: TOKEN_DB.executemany('INSERT OR IGNORE INTO tokens(k,v) VALUES(?,?)',new.items())
        for c,key in zip(chunk,keys):
            ids,off=pickle.loads(found[key]); yield c,ids,off


def open_token_cache(work):
    global TOKEN_DB
    if TOKEN_DB is not None: TOKEN_DB.close(); TOKEN_DB=None
    if RUNTIME.get('TOKEN_CACHE',True):
        TOKEN_DB=sqlite3.connect(str(Path(work)/'token_cache_v1.sqlite'),timeout=120)
        TOKEN_DB.execute('PRAGMA busy_timeout=120000')
        # Default rollback journal: short transactions, compatible with concurrent local workers.
        TOKEN_DB.execute('CREATE TABLE IF NOT EXISTS tokens(k TEXT PRIMARY KEY, v BLOB NOT NULL)')
        TOKEN_DB.commit()


def prepare_window_row(r):
    # Compact vectorized collate buffers, created once instead of per epoch.
    r['ids']=np.asarray(r['ids'],dtype=np.int32); r['_ids']=r['ids']
    r['off']=np.asarray(r['off'],dtype=np.int32)
    r['_valid']=r['off'][:,1]>r['off'][:,0]; r['_valid'][0]=True
    cs=r['cs']; g=r['chat'].target
    r['_a']=np.asarray([x[0] for x in cs],dtype=np.int64)
    r['_b']=np.asarray([x[1] for x in cs],dtype=np.int64)
    r['_f']=np.asarray([x[3] for x in cs],dtype=np.float32).reshape(-1,9)
    r['_rg']=np.asarray([g is not None and g==x[2] for x in cs],dtype=bool)
    # No later scoring stage needs Python copies of the nine numeric features.
    r['cs']=[(i,j,span,None) for i,j,span,_ in cs]
    return r

class WindowData(Dataset):
    def __init__(self,chats,tok,spec,mode,training):
        self.rows=[]; self.mode=mode; capacity=spec['length']-2; step=capacity-spec['overlap']; assert step>0
        for c,ids,off in tqdm(token_stream(chats,tok),total=len(chats),desc=f'{mode} tokenize/cache',leave=False):
            valid=[(i,a,b) for i,(a,b) in enumerate(off) if b>a]
            starts=[a for i,a,b in valid]; ends=[b for i,a,b in valid]
            def locate(a,b):
                x=bisect.bisect_right(ends,a); y=bisect.bisect_left(starts,b)-1
                if x>=len(valid) or y<x: return None
                i,sa,sb=valid[x]; j,ea,eb=valid[y]
                return (i,j,sa,eb) if i<=j and b>sa and a<eb else None
            mapped=[]
            if mode in ('rank','qa'):
                for s,occs in c.spans.items():
                    for a,b,mi,ma,mb in occs:
                        q=locate(a,b)
                        if q is None: continue
                        i,j,sa,eb=q
                        f=[math.log1p(amount(s))/20,len(s)/30,sum(x.isdigit() for x in s)/20,float(c.sides[mi]),
                           mi/max(1,len(c.texts)-1),float(a==sa),float(b==eb),float(' ' in s),float(bool(SUFFIX.search(s)))]
                        mapped.append((i,j,s,f))
            gold=[]
            if c.target not in (None,'NONE'):
                for a,b,*_ in c.occurrences(c.target):
                    q=locate(a,b)
                    if q: gold.append(q[:2])
            # Missing gold is not treated as a negative example for extractors.
            if training and c.target!='NONE' and ((mode=='rank' and c.target not in c.spans) or (mode=='qa' and not gold)):
                continue
            for lo in range(0,max(1,len(ids)),step):
                hi=min(lo+capacity,len(ids)); cs=[(i-lo+1,j-lo+1,s,f) for i,j,s,f in mapped if lo<=i<=j<hi]
                gs=[(i-lo+1,j-lo+1) for i,j in gold if lo<=i<=j<hi]
                if mode=='rank' and not cs:
                    if hi==len(ids): break
                    continue
                if mode=='rank': gs=[(i,j) for i,j,s,f in cs if s==c.target]
                pos=bool(gs) if mode!='gate' else bool(gs) or (c.target not in (None,'NONE') and not gold)
                w=1.0
                if training:
                    if c.target!='NONE' and not pos: w=.4
                    elif pos and c.vertical=='Services': w=1.6
                # Gate is trained with local evidence, plus a weak positive for unlocatable gold.
                self.rows.append(prepare_window_row(dict(chat=c,ids=[tok.cls_token_id]+ids[lo:hi]+[tok.sep_token_id],
                    off=[(0,0)]+off[lo:hi]+[(0,0)],cs=cs,gs=gs,positive=pos,weight=w)))
                if hi==len(ids): break
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return self.rows[i]

class WindowCollate:
    def __init__(self,pad,mode): self.pad=pad; self.mode=mode
    def __call__(self,rows):
        n=len(rows); L=math.ceil(max(len(r['ids']) for r in rows)/8)*8; C=max(1,max(len(r['cs']) for r in rows))
        ids=np.full((n,L),self.pad,dtype=np.int64); mask=np.zeros((n,L),np.int64); valid=np.zeros((n,L),bool)
        a=np.zeros((n,C),np.int64); b=np.zeros_like(a); features=np.zeros((n,C,9),np.float32); cm=np.zeros((n,C),bool)
        rg=np.zeros((n,C+1),bool); sg=np.zeros((n,L),bool); eg=np.zeros_like(sg)
        for k,r in enumerate(rows):
            if '_ids' not in r: prepare_window_row(r)
            l=len(r['ids']); m=len(r['cs']); ids[k,:l]=r['_ids']; mask[k,:l]=1; valid[k,:l]=r['_valid']
            a[k,:m]=r['_a']; b[k,:m]=r['_b']; features[k,:m]=r['_f']; cm[k,:m]=True; rg[k,1:m+1]=r['_rg']; rg[k,0]=not r['_rg'].any()
            for x,y in r['gs']: sg[k,x]=True; eg[k,y]=True
            if not sg[k].any(): sg[k,0]=True; eg[k,0]=True
        out=dict(ids=ids,mask=mask,valid=valid,a=a,b=b,features=features,cm=cm,rg=rg,sg=sg,eg=eg,
                 target=np.asarray([r['positive'] for r in rows],np.float32),w=np.asarray([r['weight'] for r in rows],np.float32))
        return {k:torch.from_numpy(v) for k,v in out.items()},rows

class EncoderHead(nn.Module):
    def __init__(self,spec,mode):
        super().__init__(); from transformers import AutoModel
        self.mode=mode; self.enc=AutoModel.from_pretrained(spec['name']); h=self.enc.config.hidden_size
        if spec.get('checkpointing'): self.enc.gradient_checkpointing_enable()
        if mode=='rank':
            self.left=nn.Linear(h,160); self.right=nn.Linear(h,160); self.context=nn.Linear(h,80)
            self.head=nn.Sequential(nn.LayerNorm(409),nn.Linear(409,192),nn.GELU(),nn.Dropout(.15),nn.Linear(192,1)); self.none=nn.Linear(h,1)
        elif mode=='qa': self.qa=nn.Linear(h,2)
        else: self.cls=nn.Sequential(nn.Dropout(.15),nn.Linear(h,1))
    def forward(self,x):
        h=self.enc(input_ids=x['ids'],attention_mask=x['mask']).last_hidden_state
        if self.mode=='rank':
            ix=torch.arange(h.shape[0],device=h.device)[:,None]; a=self.left(h)[ix,x['a']]; b=self.right(h)[ix,x['b']]
            c=self.context(h[:,0])[:,None,:].expand(-1,a.size(1),-1)
            z=self.head(torch.cat([a,b,c,x['features'].to(a.dtype)],-1)).squeeze(-1).float().masked_fill(~x['cm'],-1e9)
            return torch.cat([self.none(h[:,0]).float(),z],1)
        if self.mode=='qa': return self.qa(h).float().masked_fill(~x['valid'][:,:,None],-1e9)
        return self.cls(h[:,0]).squeeze(-1).float()

def loss_for(model,x,z=None):
    if z is None: z=model(x)
    def marginal(z,m): return torch.logsumexp(z,1)-torch.logsumexp(z.masked_fill(~m,-1e9),1)
    if model.mode=='rank': l=marginal(z,x['rg'])
    elif model.mode=='qa': l=(marginal(z[:,:,0],x['sg'])+marginal(z[:,:,1],x['eg']))/2
    else: l=nn.functional.binary_cross_entropy_with_logits(z,x['target'],reduction='none')
    return (l*x['w']).mean()

def checkpoint_metric(chats, scores, mode):
    # Entire held-out dialogues, including those with no candidates / unreachable target.
    df=pd.DataFrame([(c.id,c.vertical,c.target) for c in chats],columns=['chat_id','vertical','target'])
    active=[v for v in CATS if ((df.vertical==v)&(df.target!='NONE')).any()]
    if not active: return 0.,{},0.
    if mode=='gate':
        from sklearn.metrics import average_precision_score
        ap={}
        for v in active:
            part=df[df.vertical==v]
            z=[scores.get(k,{}).get('__GATE__',-1e9) for k in part.chat_id]
            ap[v]=float(average_precision_score(part.target.ne('NONE'),z))
        return float(np.mean(list(ap.values()))),ap,0.
    spans=[]; values=[]
    for key in df.chat_id:
        opts=scores.get(key,{})
        if opts:
            best=min(opts,key=lambda k:(-opts[k],k)); spans.append(best); values.append(opts[best])
        else: spans.append('NONE'); values.append(-np.inf)
    spans=np.asarray(spans); values=np.asarray(values,float)
    thresholds=threshold_for(df,spans,values)
    pred=apply_threshold(df,spans,values,thresholds)
    metrics=metric(df,pred); f={v:metrics[v] for v in active}
    positive=df.target.ne('NONE').to_numpy()
    r=float((positive & (spans==df.target.to_numpy())).sum()/max(1,positive.sum()))
    return float(np.mean(list(f.values()))),f,r

def fit_torch(model,data,collate,spec,device,seed,lossfn,epochs=None,lr_scale=1.,*,inner_data=None,inner_chats=None,checkpoint_mode=None):
    from transformers import get_linear_schedule_with_warmup
    seed_all(seed); epochs=epochs or spec['epochs']; amp=device.type=='cuda'; dtype=torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    raw=data.rows if hasattr(data,'rows') else data
    inner=inner_data.rows if hasattr(inner_data,'rows') else inner_data
    inner_chats=list(inner_chats or [])
    if not inner_chats: raise ValueError('Explicit shared inner holdout required')
    fit_ids={r['chat'].id for r in raw}
    if fit_ids & {c.id for c in inner_chats}: raise ValueError('Inner validation leakage')
    mode=checkpoint_mode or model.mode
    loader=fast_loader(raw,spec['batch'],collate,device,True,seed)
    iv=fast_loader(inner,spec['eval_batch'],collate,device) if inner else None
    best=(-float('inf'),-float('inf'),-float('inf')); best_state=None; best_epoch=0; best_scores={}
    if not len(loader): raise ValueError('Empty training dataset')
    params=[{'params':[p for n,p in model.named_parameters() if n.startswith('enc.') and p.requires_grad],'lr':spec['lr']*lr_scale},
            {'params':[p for n,p in model.named_parameters() if not n.startswith('enc.') and p.requires_grad],'lr':spec.get('head_lr',spec['lr'])*lr_scale}]
    opt_kw=dict(weight_decay=.01)
    if amp and RUNTIME.get('FUSED_ADAMW',True) and mode!='choice': opt_kw['fused']=True
    opt=torch.optim.AdamW([g for g in params if g['params']],**opt_kw); accum=spec['accum']; steps=math.ceil(len(loader)/accum)*epochs
    sch=get_linear_schedule_with_warmup(opt,int(.08*steps),steps); scaler=torch.amp.GradScaler('cuda',enabled=amp and dtype==torch.float16)
    for ep in range(epochs):
        model.train(); opt.zero_grad(set_to_none=True); bar=tqdm(loader,desc=f'{spec["id"]} epoch {ep+1}/{epochs}',leave=False)
        for i,(x,_) in enumerate(bar):
            x={k:v.to(device,non_blocking=True) for k,v in x.items()}; group=min(accum,len(loader)-(i//accum)*accum)
            with torch.autocast(device_type=device.type,enabled=amp,dtype=dtype): loss=lossfn(model,x)
            scaler.scale(loss/group).backward()
            if (i+1)%accum==0 or i+1==len(loader):
                scaler.unscale_(opt); nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
                old=scaler.get_scale(); scaler.step(opt); scaler.update()
                if scaler.get_scale()>=old: sch.step()
                opt.zero_grad(set_to_none=True)
            if i%50==0: bar.set_postfix(loss=float(loss.detach().cpu()))
        model.eval(); total=0.; size=0; scores=defaultdict(dict)
        if iv is not None:
            with torch.no_grad():
                for x,rows in iv:
                    x={k:v.to(device,non_blocking=True) for k,v in x.items()}
                    with torch.autocast(device_type=device.type,enabled=amp,dtype=dtype):
                        z=model(x)
                        val_loss=lossfn(model,x,z)
                    n=x['ids'].size(0); total+=float(val_loss.cpu())*n; size+=n
                    arr=z.float().cpu().numpy()
                    if mode=='cross':
                        for r,v in zip(rows,arr): put(scores,r['chat'].id,r['span'],v)
                    elif mode=='choice':
                        for i,r in enumerate(rows):
                            for j,span in enumerate(r['opts'][1:],1): put(scores,r['chat'].id,span,arr[i,j]-arr[i,0])
                    else: collect_window_scores(scores,arr,rows,mode,spec)
        val_loss=total/size if size else float('inf')
        value,per_vertical,recall=checkpoint_metric(inner_chats,scores,mode)
        label='Macro-AP' if mode=='gate' else 'Macro-F1'
        print(spec['id'], 'epoch',ep+1,'inner',label,round(value,5),
              'per vertical',json.dumps(per_vertical),'recall@1',round(recall,5),'loss (diagnostic)',round(val_loss,5),flush=True)
        key=(value,recall,-val_loss if np.isfinite(val_loss) else -float('inf'))
        if key>best:
            best=key; best_epoch=ep+1; best_scores=dict(scores)
            best_state={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        patience=spec.get('patience',2)
        if patience and ep+1-best_epoch>=patience:
            print(spec['id'],'early stop',flush=True); break
    if best_state is not None:
        with torch.no_grad():
            for n,p in model.named_parameters():
                if n in best_state: p.copy_(best_state[n].to(p.device))
        print(spec['id'],'restored inner-best epoch',best_epoch,'metric',round(best[0],5),flush=True)
        del best_state
    del opt,sch,scaler
    return best_scores

def put(out,key,s,z):
    z=float(z)
    if np.isfinite(z): out[key][s]=max(out[key].get(s,-np.inf),z)

def collect_window_scores(out,z,rows,mode,spec):
    for k,r in enumerate(rows):
        c=r['chat']; key=c.id
        if mode=='rank':
            values=z[k,1:len(r['cs'])+1]-z[k,0]
            for (_,_,s,_),value in zip(r['cs'],values): put(out,key,s,value)
        elif mode=='gate': put(out,key,'__GATE__',z[k])
        else:
            st,en=z[k,:,0],z[k,:,1]; null=st[0]+en[0]; off=r['off']
            for i,j,s,_ in r['cs']: put(out,key,s,st[i]+en[j]-null)
            # True extractive QA: propose previously unseen spans, exact char slicing.
            valid=[i for i,(a,b) in enumerate(off) if b>a]; top=int(spec.get('qa_top',18)); max_tokens=spec.get('qa_max_tokens',12)
            if not valid: continue
            aa=sorted(valid,key=lambda i:st[i],reverse=True)[:top]; bb=sorted(valid,key=lambda i:en[i],reverse=True)[:top]; found=[]
            for i in aa:
                for j in bb:
                    if not i<=j<i+max_tokens: continue
                    a,b=off[i][0],off[j][1]; s=c.text[a:b].strip()
                    if not s or len(s)>85 or s=='NONE' or MASK.search(s): continue
                    if not any(x<=a<=b<=y for x,y in c.segments): continue
                    if not (re.search(r'\d',s) or NUMWORD.search(s)): continue
                    found.append((st[i]+en[j]-null,s))
            for score,s in sorted(found,reverse=True)[:top]: put(out,key,s,score)

@torch.no_grad()
def infer_windows(model,data,collate,spec,device):
    model.eval(); out=defaultdict(dict); amp=device.type=='cuda'; dtype=torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    for x,rows in tqdm(fast_loader(data,spec['eval_batch'],collate,device),desc='infer '+spec['id'],leave=False):
        x={k:v.to(device,non_blocking=True) for k,v in x.items()}
        with torch.autocast(device_type=device.type,enabled=amp,dtype=dtype): z=model(x).cpu().numpy()
        collect_window_scores(out,z,rows,model.mode,spec)
    return dict(out)

def free(*args):
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def run_encoder(spec,fit_chats,eval_chats,cfg,device,seed,path,inner_chats):
    tok=tokenizer_for(spec['name']); mode=spec['mode']; collate=WindowCollate(tok.pad_token_id,mode)
    seed_all(seed); model=EncoderHead(spec,mode).to(device)
    tr=WindowData(fit_chats,tok,spec,mode,True); ev=WindowData(eval_chats,tok,spec,mode,False)
    inner=WindowData(inner_chats,tok,spec,mode,False)
    inner_scores=fit_torch(model,tr,collate,spec,device,seed,loss_for,inner_data=inner,inner_chats=inner_chats)
    result={spec['id']:infer_windows(model,ev,collate,spec,device)}
    result[spec['id']].update(inner_scores)
    if cfg.get('SAVE_WEIGHTS'): torch.save(model.state_dict(),path/f'{spec["id"]}_global.pt')
    # Separate warm-start per vertical, never sequentially fine-tune one expert into another.
    if spec.get('experts'):
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; expert={}
        for vi,v in enumerate(cfg['EXPERT_VERTICALS']):
            sub=[r for r in tr.rows if r['chat'].vertical==v]; subeval=[r for r in ev.rows if r['chat'].vertical==v]
            subinner=[r for r in inner.rows if r['chat'].vertical==v]; inner_v=[c for c in inner_chats if c.vertical==v]
            if not sub or not subeval or not any(c.target!='NONE' for c in inner_v): continue
            model.load_state_dict(state)
            inner_scores=fit_torch(model,sub,collate,spec,device,seed+101+vi,loss_for,epochs=cfg['EXPERT_EPOCHS'],lr_scale=cfg['EXPERT_LR_SCALE'],inner_data=subinner,inner_chats=inner_v)
            expert.update(infer_windows(model,subeval,collate,spec,device)); expert.update(inner_scores)
            if cfg.get('SAVE_WEIGHTS'): torch.save(model.state_dict(),path/f'{spec["id"]}_{v}.pt')
        del state; result[spec['id']+'_expert']=expert
    del model,tr,ev,inner; free(); return result

def cb_options(cfg,iterations):
    kw=dict(iterations=iterations,depth=6,learning_rate=.045,loss_function='Logloss',verbose=False,
            random_seed=cfg['SEED'],thread_count=cfg['THREADS'],allow_writing_files=False,l2_leaf_reg=6,task_type=cfg['CATBOOST_DEVICE'])
    if kw['task_type']=='GPU': kw['devices']=cfg['CATBOOST_GPU_IDS']
    return kw

def structural_model(fit_chats,eval_chats,cfg):
    fit=[c for c in fit_chats if c.target=='NONE' or c.target in c.spans]
    width=18+len(PAT)*6+4
    n=sum(len(c.spans) for c in fit); x=np.empty((n,width),np.float32); y=np.empty(n,np.int8); w=np.empty(n,np.float32); keys=[]
    j=0
    for c in fit:
        v=[float(c.vertical==v) for v in CATS]
        for span in c.spans:
            x[j]=c.features(span)+v; y[j]=int(span==c.target); w[j]=1/math.sqrt(max(1,len(c.spans))); keys.append((c.id,span)); j+=1
    if len(np.unique(y))<2: raise ValueError('Structural training needs positive and negative candidates')
    cb=CatBoostClassifier(**cb_options(cfg,cfg['BASE_CB_ITERATIONS'])); cb.fit(x,y,sample_weight=w)
    out=defaultdict(dict); wanted={c.id for c in eval_chats}; fit_ids={c.id for c in fit}
    if wanted & fit_ids:
        for (cid,span),z in zip(keys,cb.predict(x,prediction_type='RawFormulaVal')):
            if cid in wanted: put(out,cid,span,z)
    del x,y,w,keys
    pending=[c for c in eval_chats if c.id not in fit_ids]
    for lo in range(0,len(pending),512):
        chunk=pending[lo:lo+512]; n=sum(len(c.spans) for c in chunk)
        if not n: continue
        x=np.empty((n,width),np.float32); keys=[]; j=0
        for c in chunk:
            v=[float(c.vertical==v) for v in CATS]
            for span in c.spans: x[j]=c.features(span)+v; keys.append((c.id,span)); j+=1
        for (cid,span),z in zip(keys,cb.predict(x,prediction_type='RawFormulaVal')): put(out,cid,span,z)
    return dict(out)

def candidate_pool(c,sources,k):
    # Round-robin top-k per model to retain minority opinions and newly found QA spans.
    lists=[sorted(((s,z) for s,z in sc.get(c.id,{}).items() if s!='__GATE__' and s!='NONE'),key=lambda p:(-p[1],p[0]))[:k] for sc in sources.values()]
    seen={}
    for i in range(k):
        for l in lists:
            if i<len(l):
                s=l[i][0]
                if c.occurrences(s): seen[s]=None
    if not seen:
        for s in list(c.spans)[:k]: seen[s]=None
    return list(seen)

class CrossData(Dataset):
    def __init__(self,chats,sources,tok,spec,cfg,training,seed):
        self.rows=[]; rng=random.Random(seed)
        pending=[]
        def flush():
            if not pending: return
            texts=[]
            for c,s,a,b in pending:
                texts.extend([f'Категория: {CATS[c.vertical]}. Кандидат: {s}.',' [PRICE] '+s+' [/PRICE] ',c.text[max(0,a-12000):a],c.text[b:b+12000]])
            encoded=tok(texts,add_special_tokens=False,verbose=False)['input_ids']
            for i,(c,s,a,b) in enumerate(pending):
                prefix,center,left,right=encoded[4*i:4*i+4]; prefix=prefix[:64]
                budget=max(0,spec['length']-len(prefix)-len(center)-3)
                l=min(len(left),budget//2); r=min(len(right),budget-l); l=min(len(left),budget-r)
                seq=[tok.cls_token_id]+prefix+[tok.sep_token_id]+(left[-l:] if l else [])+center+right[:r]+[tok.sep_token_id]
                self.rows.append(dict(chat=c,span=s,ids=np.asarray(seq[:spec['length']],dtype=np.int32),positive=float(s==c.target),weight=(2.0 if s==c.target else 1.)*(1.3 if c.vertical=='Services' else 1.)))
            pending.clear()
        for c in tqdm(chats,desc='Cross candidates',leave=False):
            pool=candidate_pool(c,sources,cfg['CROSS_TOP_PER_MODEL'])
            if training:
                pool=pool[:cfg['CROSS_TRAIN_NEG']]
                easy=[s for s in c.spans if s not in pool and s!=c.target]
                pool+=rng.sample(easy,min(len(easy),cfg['CROSS_RANDOM_NEG']))
                if c.target!='NONE' and c.occurrences(c.target): pool.insert(0,c.target)
                if c.target!='NONE' and not c.occurrences(c.target): continue
            for s in dict.fromkeys(pool):
                occ=c.occurrences(s)
                if not occ: continue
                a,b,*_=max(occ,key=lambda o:(not c.sides[o[2]],o[0])); pending.append((c,s,a,b))
                if len(pending)>=64: flush()
        flush()
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return self.rows[i]
class CrossCollate:
    def __init__(self,pad): self.pad=pad
    def __call__(self,rows):
        L=math.ceil(max(len(r['ids']) for r in rows)/8)*8; ids=np.full((len(rows),L),self.pad,np.int64); mask=np.zeros_like(ids)
        for i,r in enumerate(rows): ids[i,:len(r['ids'])]=r['ids']; mask[i,:len(r['ids'])]=1
        return dict(ids=torch.from_numpy(ids),mask=torch.from_numpy(mask),target=torch.tensor([r['positive'] for r in rows],dtype=torch.float32),w=torch.tensor([r['weight'] for r in rows],dtype=torch.float32)),rows

@torch.inference_mode()
def infer_cross(model,ds,collate,spec,device):
    model.eval(); out=defaultdict(dict); amp=device.type=='cuda'; dtype=torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    for x,rows in tqdm(fast_loader(ds,spec['eval_batch'],collate,device),desc='Cross inference',leave=False):
        x={k:v.to(device,non_blocking=True) for k,v in x.items()}
        with torch.autocast(device_type=device.type,enabled=amp,dtype=dtype): z=model(x).cpu().numpy()
        for r,v in zip(rows,z): put(out,r['chat'].id,r['span'],v)
    return dict(out)
def run_cross(spec,fit_chats,eval_chats,sources,cfg,device,seed,path,inner_chats):
    tok=tokenizer_for(spec['name']); collate=CrossCollate(tok.pad_token_id); seed_all(seed); model=EncoderHead(spec,'gate').to(device)
    tr=CrossData(fit_chats,sources,tok,spec,cfg,True,seed); ev=CrossData(eval_chats,sources,tok,spec,cfg,False,seed)
    inner=CrossData(inner_chats,sources,tok,spec,cfg,False,seed)
    inner_scores=fit_torch(model,tr,collate,spec,device,seed,loss_for,inner_data=inner,inner_chats=inner_chats,checkpoint_mode="cross")
    out=infer_cross(model,ev,collate,spec,device); out.update(inner_scores)
    if cfg.get('SAVE_WEIGHTS'): torch.save(model.state_dict(),path/f'{spec["id"]}.pt')
    del model,tr,ev; free(); return out

# Optional causal-LM expert: QLoRA over an instruction prompt with candidate IDs.
# Constrained output, not unrestricted generation; option probabilities preserve exact spans.
class ChoiceData(Dataset):
    def __init__(self,chats,sources,tok,spec,cfg,training,seed):
        self.rows=[]; rng=random.Random(seed); letters='ABCDEFGHIJKLMNO'
        self.option_ids=[tok.encode(x,add_special_tokens=False) for x in letters]
        if any(len(x)!=1 for x in self.option_ids): raise ValueError('LLM choice labels must be single tokens')
        self.option_ids=[x[0] for x in self.option_ids]
        for c in tqdm(chats,desc='LLM choices',leave=False):
            pool=candidate_pool(c,sources,3)[:len(letters)-2]
            if training and c.target!='NONE':
                if not c.occurrences(c.target): continue
                if c.target not in pool: pool=pool[:len(letters)-3]+[c.target]
            if training: rng.shuffle(pool)
            opts=['NONE']+pool
            if len(opts)==1: continue
            if training and c.target not in opts: continue
            prompt='Выбери цену, которую участник со стороны покупателя предложил или считает приемлемой. При выкупе учитывай фактические роли и встречные предложения. Не путай цену со скидкой, временем и размерами. Если подходящей цены нет, выбери NONE. Ответь только буквой варианта.\nКатегория: '+CATS[c.vertical]+'\n'
            menu='\nВарианты:\n'+'\n'.join(f'{letters[i]}: {s}' for i,s in enumerate(opts))+'\nОтвет:'
            # Keep full transcript if possible, otherwise head+tail plus local candidate evidence.
            a=tok.encode(prompt,add_special_tokens=False); b=tok.encode(menu,add_special_tokens=False); text=tok.encode(c.text,add_special_tokens=False)
            budget=spec['length']-len(a)-len(b)-4
            if budget<20: continue
            if len(text)>budget:
                snippets='\n'.join(c.make_marked(s,400) for s in pool[:6]); sn=tok.encode(snippets,add_special_tokens=False)[:budget//3]
                rem=budget-len(sn); h=rem//2; text=text[:h]+text[-(rem-h):]+sn
            seq=a+text+b
            self.rows.append(dict(chat=c,opts=opts,ids=np.asarray(seq,dtype=np.int32),positive=opts.index(c.target) if c.target in opts else 0))
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return self.rows[i]
class ChoiceCollate:
    def __init__(self,pad): self.pad=pad
    def __call__(self,rows):
        L=max(len(r['ids']) for r in rows); ids=np.full((len(rows),L),self.pad,np.int64); mask=np.zeros_like(ids); valid=np.zeros((len(rows),15),bool)
        for i,r in enumerate(rows): ids[i,:len(r['ids'])]=r['ids']; mask[i,:len(r['ids'])]=1; valid[i,:len(r['opts'])]=True
        return dict(ids=torch.from_numpy(ids),mask=torch.from_numpy(mask),valid=torch.from_numpy(valid),target=torch.tensor([r['positive'] for r in rows],dtype=torch.long)),rows

class ChoiceLM(nn.Module):
    def __init__(self,enc,option_ids): super().__init__(); self.enc=enc; self.register_buffer('option_ids',torch.tensor(option_ids))
    def forward(self,x):
        # Avoid allocating [B,L,vocab] in the causal head: project just final hidden states.
        base=self.enc.get_base_model(); h=base.model(input_ids=x['ids'],attention_mask=x['mask'],use_cache=False).last_hidden_state
        last=h[torch.arange(h.shape[0],device=h.device),x['mask'].sum(1)-1]
        head=base.get_output_embeddings(); weight=head.weight.index_select(0,self.option_ids.to(head.weight.device)).to(last.dtype)
        z=nn.functional.linear(last,weight).float(); return z.masked_fill(~x['valid'],-1e9)
def run_llm(spec,fit_chats,eval_chats,sources,cfg,device,seed,path,inner_chats):
    if device.type!='cuda': raise ValueError('QLoRA requires CUDA; disable USE_LLM for CPU')
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    seed_all(seed); tok=AutoTokenizer.from_pretrained(spec['name']); tok.pad_token=tok.pad_token or tok.eos_token
    tr=ChoiceData(fit_chats,sources,tok,spec,cfg,True,seed); ev=ChoiceData(eval_chats,sources,tok,spec,cfg,False,seed); collate=ChoiceCollate(tok.pad_token_id)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    enc=AutoModelForCausalLM.from_pretrained(spec['name'],device_map={'':str(device)},quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype),torch_dtype=dtype)
    enc=prepare_model_for_kbit_training(enc,use_gradient_checkpointing=True); enc=get_peft_model(enc,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM'))
    model=ChoiceLM(enc,tr.option_ids); model.option_ids=model.option_ids.to(device)
    inner=ChoiceData(inner_chats,sources,tok,spec,cfg,False,seed)
    fit_torch(model,tr,collate,spec,device,seed,lambda m,x,z=None:nn.functional.cross_entropy(m(x) if z is None else z,x['target']),inner_data=inner,inner_chats=inner_chats,checkpoint_mode='choice')
    out=defaultdict(dict); model.eval()
    with torch.no_grad():
        for x,rows in fast_loader(ev,spec['eval_batch'],collate,device):
            x={k:v.to(device,non_blocking=True) for k,v in x.items()}; z=model(x).cpu().numpy()
            for i,r in enumerate(rows):
                for j,s in enumerate(r['opts'][1:],1): put(out,r['chat'].id,s,z[i,j]-z[i,0])
    if cfg.get('SAVE_WEIGHTS'): enc.save_pretrained(path/'llm_adapter')
    del model,enc,tr,ev; free(); return dict(out)

# Stacking: all candidate features on train come exclusively from their held-out outer fold.
def make_meta(chats,sources,names,cfg):
    X=[]; rows=[]
    for c in chats:
        pool=candidate_pool(c,sources,cfg['META_TOP_PER_MODEL']); values={}; stats={}
        for n in names:
            scores=sources.get(n,{}).get(c.id,{})
            cand={s:float(z) for s,z in scores.items() if s!='__GATE__' and np.isfinite(z)}
            order=sorted(cand,key=lambda s:(-cand[s],s)); rank={s:i+1 for i,s in enumerate(order)}
            a=np.asarray(list(cand.values()),float); top=cand[order[0]] if order else np.nan; second=cand[order[1]] if len(order)>1 else np.nan
            values[n]=(cand,rank); stats[n]=(len(order),top,second,float(np.mean(a)) if len(a) else np.nan,float(np.std(a)) if len(a) else np.nan,scores.get('__GATE__',np.nan))
        for s in pool:
            f=c.features(s)+[float(c.vertical==v) for v in CATS]; ranks=[]; scores=[]
            for n in names:
                d,r=values[n]; count,top,second,mean,std,gate=stats[n]; z=d.get(s,np.nan); rk=r.get(s,0)
                f.extend([z,float(rk or np.nan),float(rk==1),float(rk>0),float(count),top,top-second,z-top,(z-mean)/max(std,1e-3) if np.isfinite(std) else np.nan,gate])
                if rk: ranks.append(rk); scores.append(z)
            f.extend([len(ranks),sum(r==1 for r in ranks),min(ranks,default=0),np.mean(ranks) if ranks else np.nan,len(pool)])
            X.append(f); rows.append((c.id,c.vertical,s,int(s==c.target)))
    # Empty eval splits are supported with a defined feature width.
    width=18+len(PAT)*6+4+10*len(names)+5
    return np.asarray(X,dtype=np.float32).reshape(-1,width),pd.DataFrame(rows,columns=['chat_id','vertical','span','y'])

def fit_meta(x,rows,cfg):
    kw=cb_options(cfg,cfg['META_ITERATIONS']); kw.update(depth=5,l2_leaf_reg=10)
    global_model=CatBoostClassifier(**kw); weights=1/np.sqrt(rows.groupby('chat_id').chat_id.transform('size').to_numpy()); global_model.fit(x,rows.y,sample_weight=weights)
    specialists={}
    if cfg.get('META_EXPERTS'):
        for v in CATS:
            m=rows.vertical.eq(v).to_numpy()
            if rows.y[m].sum()<30 or len(np.unique(rows.y[m]))<2: continue
            model=CatBoostClassifier(**kw); model.fit(x[m],rows.y[m],sample_weight=weights[m]); specialists[v]=model
    return global_model,specialists

def meta_predict(models,x,rows,cfg):
    if not len(rows): return np.array([],float)
    glob,experts=models; z=glob.predict(x,prediction_type='RawFormulaVal').astype(float)
    for v,m in experts.items():
        sel=rows.vertical.eq(v).to_numpy()
        if sel.any(): z[sel]=(1-cfg['META_EXPERT_WEIGHT'])*z[sel]+cfg['META_EXPERT_WEIGHT']*m.predict(x[sel],prediction_type='RawFormulaVal')
    return expit(z)

def top_from_frame(df,rows,scores):
    rr=rows[['chat_id','span']].copy(); rr['score']=scores
    rr=rr.sort_values(['score','span'],ascending=[False,True]).drop_duplicates('chat_id').set_index('chat_id')
    return rr.span.reindex(df.chat_id).fillna('NONE').to_numpy(),rr.score.reindex(df.chat_id).fillna(-np.inf).to_numpy()
def threshold_for(df,span,score):
    y=df.target.to_numpy(); out={}
    for v in CATS:
        ix=np.flatnonzero(df.vertical.eq(v).to_numpy()&np.isfinite(score)); ix=ix[np.argsort(-score[ix],kind='stable')]; T=int((df.vertical.eq(v)&df.target.ne('NONE')).sum())
        if not len(ix): out[v]=float('inf'); continue
        hit=(span[ix]==y[ix])&(span[ix]!='NONE'); f=2*np.cumsum(hit)/(np.arange(len(ix))+1+T)
        cuts=np.flatnonzero(np.r_[score[ix[:-1]]!=score[ix[1:]],True]); j=cuts[np.argmax(f[cuts])]; out[v]=float(score[ix[j]]) if f[j]>0 else float('inf')
    return out

def apply_threshold(df,span,score,th): return np.where(np.isfinite(score)&(score>=df.vertical.map(th).to_numpy()),span,'NONE')

def save_scores(path,rows,score):
    frame=rows[['chat_id','vertical','span']].copy(); frame['score']=score; frame.to_csv(path,index=False,compression='gzip')

CACHE_VERSION='multi_arch_v4_fast_2'
CODE_SIGNATURE=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()[:20]

def run(cfg):
    global RUNTIME
    RUNTIME=cfg
    torch.set_num_threads(max(1,int(cfg['THREADS'])))
    work=Path(cfg['WORK']); work.mkdir(parents=True,exist_ok=True)
    device=torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if cfg['DEVICE']=='auto' else cfg['DEVICE'])
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('Enable CUDA in Kaggle')
    if device.type=='cuda':
        torch.cuda.set_device(device)
        if torch.cuda.get_device_capability(device)[0]>=8:
            torch.backends.cuda.matmul.allow_tf32=bool(cfg.get('TF32',True)); torch.backends.cudnn.allow_tf32=bool(cfg.get('TF32',True))
    if not cfg.get('STACK_ONLY'): open_token_cache(work)
    tr,va,te=load_data(cfg['DATA_PATH']);
    # Repeated identical training rows must not land in different OOF folds.
    before=len(tr); tr=tr.drop_duplicates().reset_index(drop=True)
    print('Exact duplicate train rows removed:',before-len(tr),flush=True)
    bad=tr.loc[tr.chat_id.duplicated(keep=False),'chat_id'].unique()
    if len(bad):
        print('Drop conflicting train chat IDs:',len(bad),flush=True); tr=tr[~tr.chat_id.isin(bad)].reset_index(drop=True)
    if any(not d.chat_id.is_unique for d in (tr,va,te)) or len(set(tr.chat_id)&set(va.chat_id)) or len(set(tr.chat_id)&set(te.chat_id)) or len(set(va.chat_id)&set(te.chat_id)): raise ValueError('Overlapping or duplicated chat IDs')
    if cfg.get('DEBUG_N'):
        tr=tr.sample(min(len(tr),cfg['DEBUG_N']),random_state=cfg['SEED']).reset_index(drop=True)
        va=va.sample(min(len(va),cfg['DEBUG_N']//3),random_state=cfg['SEED']).reset_index(drop=True)
        te=te.sample(min(len(te),cfg['DEBUG_N']//3),random_state=cfg['SEED']).reset_index(drop=True)
    # Stage hashes depend on data, fold split, upstream scores and model training settings.
    # Scheduling, devices, and unrelated later models do not invalidate base-model caches.
    h=hashlib.sha256()
    for d in (tr,va,te): h.update(pd.util.hash_pandas_object(d,index=False).values.tobytes())
    data_sig=h.hexdigest()
    runtime_keys={'WORK','DATA_PATH','RESUME','DEVICE','GPU_DEVICES','FOLD_IDS','STACK_ONLY','WORKER_ONLY','THREADS','CATBOOST_GPU_IDS','PIN_MEMORY','TOKEN_CACHE'}
    sig=digest([CACHE_VERSION,CODE_SIGNATURE,data_sig,{k:v for k,v in cfg.items() if k not in runtime_keys}]); root=work/('run_'+sig); root.mkdir(exist_ok=True)
    cache_root=work/'stage_cache_v4'/digest([CACHE_VERSION,CODE_SIGNATURE,data_sig,cfg['FOLDS'],cfg['SEED'],cfg.get('INNER_VALID_FRACTION',.1)])
    cache_root.mkdir(parents=True,exist_ok=True)
    print('Run:',root,'device:',device,flush=True)
    splits=list(StratifiedKFold(cfg['FOLDS'],shuffle=True,random_state=cfg['SEED']).split(tr,strat(tr)))
    names=[]
    for spec in cfg['MODELS']:
        names.append(spec['id'])
        if spec.get('experts'): names.append(spec['id']+'_expert')
    if cfg['USE_STRUCTURAL']: names.append('structural')
    if cfg['USE_CROSS']: names.append(cfg['CROSS']['id'])
    if cfg['USE_LLM']: names.append(cfg['LLM']['id'])
    if len(names)!=len(set(names)): raise ValueError('Model IDs must be unique')
    all_oof_x=[]; all_oof_rows=[]; folds_eval=[]
    for fold,(it,ih) in enumerate(splits):
        if cfg.get('FOLD_IDS') is not None and fold not in cfg['FOLD_IDS']: continue
        path=root/f'fold_{fold}'; path.mkdir(exist_ok=True); fp=path/'fold_meta.pkl'; seed=cfg['SEED']+fold*1000
        if (cfg['RESUME'] or cfg.get('STACK_ONLY')) and fp.exists():
            print('Resume complete fold',fold,flush=True); pack=read_pickle(fp)
        else:
            if cfg.get('STACK_ONLY'): raise FileNotFoundError(f'Missing fold artifact: {fp}')
            # Every fold learns its own suffix grammar from its fit subset only.
            frac=cfg.get('INNER_VALID_FRACTION',.10)
            try: it_fit,it_inner=train_test_split(it,test_size=frac,random_state=seed,stratify=strat(tr.iloc[it]))
            except ValueError: it_fit,it_inner=train_test_split(it,test_size=frac,random_state=seed)
            extra=learn_suffix(tr.iloc[it_fit]); fit=[Chat(r,extra) for r in tr.iloc[it_fit].itertuples(index=False)]; inner=[Chat(r,extra) for r in tr.iloc[it_inner].itertuples(index=False)]; held=[Chat(r,extra) for r in tr.iloc[ih].itertuples(index=False)]
            valid=[Chat(r,extra) for r in va.itertuples(index=False)]; test=[Chat(r,extra) for r in te.itertuples(index=False)]
            evaluation=held+valid+test; all_chats=fit+inner+evaluation; sources={}
            print('Fold',fold,'fit',len(fit),'inner',len(inner),'OOF',len(held),flush=True)
            stage_keys={}
            fold_cache=cache_root/f'fold_{fold}'; fold_cache.mkdir(exist_ok=True)
            # Stage dependency fingerprints: changing cross/LLM/meta does not retrain encoders.
            def stage(name,settings,fn):
                key=digest([name,settings]); stage_keys[name]=key
                p=fold_cache/(name+'_'+key); p.mkdir(exist_ok=True)
                artifact=p/'scores.pkl'
                if cfg['RESUME'] and artifact.exists(): print('Resume',name,key,flush=True); return read_pickle(artifact)
                print('Train',name,key,flush=True); start=time.perf_counter(); out=fn(p); atomic_pickle(artifact,out)
                print('Finished',name,'seconds',round(time.perf_counter()-start,1),flush=True); return out
            mining=cfg['USE_CROSS'] or cfg['USE_LLM']
            train_runtime={k:cfg.get(k) for k in ('LENGTH_BUCKETING','BUCKET_BATCHES','FUSED_ADAMW','TF32','SAVE_WEIGHTS')}
            for spec in cfg['MODELS']:
                # NONE head never contributes candidates to mining. Inner scores already computed by checkpoint selection.
                needs_fit=mining and spec['mode']!='gate'
                subset=(fit+evaluation) if needs_fit else evaluation
                settings=[spec,train_runtime,needs_fit]
                if spec.get('experts'): settings += [cfg['EXPERT_VERTICALS'],cfg['EXPERT_EPOCHS'],cfg['EXPERT_LR_SCALE']]
                sources.update(stage(spec['id'],settings,lambda p,spec=spec,subset=subset:run_encoder(spec,fit,subset,cfg,device,seed,p,inner)))
            if cfg['USE_STRUCTURAL']:
                subset=all_chats if mining else evaluation
                sources['structural']=stage('structural',[cfg['BASE_CB_ITERATIONS'],cfg['CATBOOST_DEVICE'],mining],lambda p:structural_model(fit,subset,cfg))
            if cfg['USE_CROSS']:
                spec=cfg['CROSS']; subset=fit+evaluation if cfg['USE_LLM'] else evaluation
                settings=[spec,train_runtime,list(stage_keys.items()),cfg['USE_LLM'],cfg['CROSS_TOP_PER_MODEL'],cfg['CROSS_TRAIN_NEG'],cfg['CROSS_RANDOM_NEG']]
                sources[spec['id']]=stage(spec['id'],settings,lambda p:run_cross(spec,fit,subset,sources,cfg,device,seed+22,p,inner))
            if cfg['USE_LLM']:
                spec=cfg['LLM']; sources[spec['id']]=stage(spec['id'],[spec,train_runtime,list(stage_keys.items())],lambda p:run_llm(spec,fit,evaluation,sources,cfg,device,seed+33,p,inner))
            pack={}
            for name,subset in [('oof',held),('val',valid),('test',test)]:
                x,rows=make_meta(subset,sources,names,cfg); pack[name]=(x,rows)
                if name=='oof':
                    gold=set((c.id,c.target) for c in subset if c.target!='NONE'); avail=set(zip(rows.chat_id,rows.span)); print('OOF candidate recall',len(gold&avail)/max(1,len(gold)),flush=True)
            atomic_pickle(fp,pack); del sources,all_chats,evaluation,fit,inner,held,valid,test; free()
        if cfg.get('WORKER_ONLY'):
            del pack; free(); continue
        x,rows=pack['oof']; rows=rows.copy(); rows['fold']=fold; all_oof_x.append(x); all_oof_rows.append(rows); folds_eval.append(fp)
        del pack; free()
    if cfg.get('WORKER_ONLY'): return root
    if len(folds_eval)!=cfg['FOLDS']: raise ValueError('Stacking requires all folds; set WORKER_ONLY for partial runs')
    X=np.concatenate(all_oof_x); R=pd.concat(all_oof_rows,ignore_index=True); del all_oof_x,all_oof_rows
    # Cross-fitted meta predictions for threshold fitting. Base OOF is genuine; meta CV is not nested.
    oof=np.zeros(len(R),float)
    for fold in range(cfg['FOLDS']):
        m=R.fold.eq(fold).to_numpy(); meta=fit_meta(X[~m],R.loc[~m],cfg); oof[m]=meta_predict(meta,X[m],R.loc[m],cfg)
    sv,cv=top_from_frame(tr,R,oof); th=threshold_for(tr,sv,cv); print('OOF meta (thresholds fitted on OOF, not independent)',metric(tr,apply_threshold(tr,sv,cv,th)),flush=True); print('Thresholds',th)
    save_scores(root/'meta_oof.csv.gz',R,oof)
    # At inference predict on each fold's candidate feature distribution, THEN ensemble probabilities.
    meta=fit_meta(X,R,cfg); del X; free()
    if cfg.get('SAVE_WEIGHTS'):
        meta[0].save_model(str(root/'meta_global.cbm'))
        for v,m in meta[1].items(): m.save_model(str(root/f'meta_{v}.cbm'))
    preds={}
    for split,df in [('val',va),('test',te)]:
        accum=defaultdict(float); count=Counter()
        for fp in folds_eval:
            x,rows=read_pickle(fp)[split]; z=meta_predict(meta,x,rows,cfg)
            for cid,s,v in zip(rows.chat_id,rows.span,z): accum[cid,s]+=float(v); count[cid,s]+=1
        # Average observed probabilities, optionally penalize candidates absent from some folds.
        rr=pd.DataFrame([(cid,s,z/(count[cid,s]**(1-cfg['MISSING_PENALTY'])*cfg['FOLDS']**cfg['MISSING_PENALTY'])) for (cid,s),z in accum.items()],columns=['chat_id','span','score'])
        rr['vertical']=rr.chat_id.map(df.set_index('chat_id').vertical); span,score=top_from_frame(df,rr,rr.score.to_numpy()); p=apply_threshold(df,span,score,th)
        if split=='val':
            print('VAL (OOF thresholds)',json.dumps(metric(df,p)),flush=True)
            # Optional diagnostic, NOT used for submission unless explicitly enabled.
            vt=threshold_for(df,span,score); print('VAL oracle-calibrated thresholds (optimistic)',json.dumps(metric(df,apply_threshold(df,span,score,vt))),flush=True)
            if cfg['CALIBRATE_ON_VAL']: th=vt; p=apply_threshold(df,span,score,th)
            pd.DataFrame({'chat_id':df.chat_id,'vertical':df.vertical,'target':df.target,'pred':p,'score':score}).to_csv(root/'ensemble_val.csv',index=False)
        save_scores(root/f'ensemble_scores_{split}.csv.gz',rr,rr.score.to_numpy()); preds[split]=p
    out=pd.DataFrame({'chat_id':te.chat_id,'target_price':preds['test']}); assert out.chat_id.is_unique and len(out)==len(te) and out.target_price.ne('').all()
    output=root/('answer_debug.csv' if cfg.get('DEBUG_N') else 'answer.csv'); out.to_csv(output,index=False,encoding='utf-8');
    if not cfg.get('DEBUG_N'): out.to_csv(work/'answer_multi.csv',index=False,encoding='utf-8')
    print('Saved',output,flush=True); return root



def launch(cfg):
    """Train folds on independent GPUs; stack once after all workers succeed."""
    cfg=copy.deepcopy(cfg); work=Path(cfg['WORK']); work.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('TOKENIZERS_PARALLELISM','true'); os.environ.setdefault('RAYON_NUM_THREADS',str(cfg['THREADS']))
    if cfg.get('FOLD_IDS') is not None and not cfg.get('WORKER_ONLY'): raise ValueError('FOLD_IDS requires WORKER_ONLY=True')
    if cfg.get('STACK_ONLY') or cfg.get('WORKER_ONLY'): return run(cfg)
    configured=cfg.get('GPU_DEVICES','auto')
    if cfg['DEVICE']=='cpu': devices=['cpu']
    elif configured=='auto':
        devices=[f'cuda:{i}' for i in range(torch.cuda.device_count())] if cfg['DEVICE']=='auto' else [cfg['DEVICE']]
        if not devices: raise RuntimeError('No CUDA GPU found. Set DEVICE=cpu explicitly for CPU training.')
    elif configured: devices=[configured] if isinstance(configured,str) else list(configured)
    else: devices=[cfg['DEVICE']]
    if len(set(devices))!=len(devices): raise ValueError('GPU_DEVICES contains duplicates')
    if len(devices)==1:
        cfg['DEVICE']=devices[0]
        return run(cfg)
    if any(not d.startswith('cuda:') for d in devices): raise ValueError('Parallel workers require distinct CUDA devices')
    if any(int(d.split(':')[1])>=torch.cuda.device_count() for d in devices): raise ValueError('Selected GPU unavailable')
    devices=devices[:cfg['FOLDS']]; jobs=[]
    # Ensure token cache schema is initialized before concurrent readers/writers.
    global RUNTIME,TOKEN_DB
    RUNTIME=cfg; open_token_cache(work)
    if TOKEN_DB is not None: TOKEN_DB.close(); TOKEN_DB=None
    print('Parallel fold workers:',devices,flush=True)
    script=str(Path(__file__).resolve())
    try:
        for i,device in enumerate(devices):
            ids=list(range(i,cfg['FOLDS'],len(devices)))
            child=copy.deepcopy(cfg); child.update(DEVICE=device,GPU_DEVICES=None,FOLD_IDS=ids,WORKER_ONLY=True,STACK_ONLY=False,THREADS=max(1,cfg['THREADS']//len(devices)))
            if child['CATBOOST_DEVICE']=='GPU': child['CATBOOST_GPU_IDS']=device.split(':')[1]
            path=work/f'worker_config_{i}.json'; path.write_text(json.dumps(child,default=str),encoding='utf-8')
            env=dict(os.environ); env['TOKENIZERS_PARALLELISM']='true'; env['RAYON_NUM_THREADS']=str(child['THREADS']); env['OMP_NUM_THREADS']=str(child['THREADS']); env['MKL_NUM_THREADS']=str(child['THREADS'])
            jobs.append(subprocess.Popen([sys.executable,'-u',script,'--worker',str(path)],env=env))
            print('Worker',device,'folds',ids,flush=True)
        while any(p.poll() is None for p in jobs):
            if any(p.poll() not in (None,0) for p in jobs): raise RuntimeError('A GPU worker failed; completed stages remain cached')
            time.sleep(2)
        if any(p.returncode for p in jobs): raise RuntimeError('A GPU worker failed; completed stages remain cached')
    finally:
        for p in jobs:
            if p.poll() is None: p.terminate()
        for p in jobs:
            if p.poll() is None:
                try: p.wait(timeout=10)
                except subprocess.TimeoutExpired: p.kill(); p.wait()
    final=copy.deepcopy(cfg); final.update(DEVICE='cpu',STACK_ONLY=True,WORKER_ONLY=False,FOLD_IDS=None)
    return run(final)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--config'); parser.add_argument('--worker'); args=parser.parse_args()
    path=args.worker or args.config
    if not path: parser.error('Specify --config or --worker JSON')
    config=json.loads(Path(path).read_text(encoding='utf-8'))
    if args.worker: run(config)
    else: launch(config)
