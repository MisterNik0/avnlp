"""Run only the two encoder stages and the original partial-OOF stacker.
No raw data is distributed with this repository.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import os
import gc
import time
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
import multi_arch_v4 as m

HERE = Path(__file__).resolve().parent
WANTED = ('rubert', 'modernbert')


def load(cfg):
    tr, va, te = m.load_data(cfg['DATA_PATH'])
    tr = tr.drop_duplicates().reset_index(drop=True)
    bad = tr.loc[tr.chat_id.duplicated(keep=False), 'chat_id'].unique()
    tr = tr[~tr.chat_id.isin(bad)].reset_index(drop=True)
    if cfg.get('DEBUG_N'):
        raise ValueError('This entry point requires full train/val/test.')
    if any(not x.chat_id.is_unique for x in (tr, va, te)):
        raise ValueError('Duplicate IDs')
    if any(set(a.chat_id) & set(b.chat_id) for a,b in ((tr,va),(tr,te),(va,te))):
        raise ValueError('Overlapping splits')
    h = hashlib.sha256()
    for d in (tr, va, te):
        h.update(pd.util.hash_pandas_object(d, index=False).values.tobytes())
    root = Path(cfg['WORK']) / 'stage_cache_v4' / m.digest([
        m.CACHE_VERSION, m.CODE_SIGNATURE, h.hexdigest(), cfg['FOLDS'],
        cfg['SEED'], cfg.get('INNER_VALID_FRACTION', .1)])
    splits = list(StratifiedKFold(cfg['FOLDS'], shuffle=True, random_state=cfg['SEED']).split(tr,m.strat(tr)))
    specs = {s['id']: s for s in cfg['MODELS']}
    if not all(n in specs for n in WANTED):
        raise ValueError('Original rubert and modernbert specifications required')
    return tr, va, te, root, splits, specs


def cache_path(root, cfg, specs, fold, name):
    s = specs[name]
    rt = {k:cfg.get(k) for k in ('LENGTH_BUCKETING','BUCKET_BATCHES','FUSED_ADAMW','TF32','SAVE_WEIGHTS')}
    mine = (cfg['USE_CROSS'] or cfg['USE_LLM']) and s['mode'] != 'gate'
    settings = [s, rt, mine]
    if s.get('experts'):
        settings += [cfg['EXPERT_VERTICALS'],cfg['EXPERT_EPOCHS'],cfg['EXPERT_LR_SCALE']]
    return root / f'fold_{fold}' / (name+'_'+m.digest([name,settings])) / 'scores.pkl'


def inner_split(tr, splits, cfg, f):
    it, ih = splits[f]
    kw = dict(test_size=cfg.get('INNER_VALID_FRACTION',.1),random_state=cfg['SEED']+f*1000)
    try:
        fit, inner = train_test_split(it, stratify=m.strat(tr.iloc[it]), **kw)
    except ValueError:
        fit, inner = train_test_split(it, **kw)
    return fit, inner, ih


def train_fold(cfg, f, device_name):
    tr,va,te,root,splits,specs = load(cfg)
    m.RUNTIME=cfg
    torch.set_num_threads(max(1,int(cfg['THREADS'])))
    device=torch.device(device_name)
    if device.type=='cuda':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA required; enable GPU')
        torch.cuda.set_device(device)
        if torch.cuda.get_device_capability(device)[0]>=8:
            torch.backends.cuda.matmul.allow_tf32=bool(cfg.get('TF32',True))
            torch.backends.cudnn.allow_tf32=bool(cfg.get('TF32',True))
    Path(cfg['WORK']).mkdir(parents=True,exist_ok=True)
    m.open_token_cache(Path(cfg['WORK']))
    fit,inner,held=inner_split(tr,splits,cfg,f)
    extra=m.learn_suffix(tr.iloc[fit])
    def chats(df): return [m.Chat(r,extra) for r in df.itertuples(index=False)]
    fc,ic=chats(tr.iloc[fit]),chats(tr.iloc[inner])
    ev=chats(tr.iloc[held])+chats(va)+chats(te)
    for name in WANTED:
        p=cache_path(root,cfg,specs,f,name)
        if p.is_file():
            print('Reuse',f,name,flush=True); continue
        p.parent.mkdir(parents=True,exist_ok=True)
        spec=specs[name]
        # Preserve the original encoder evaluation set used when candidate mining was enabled.
        subset=fc+ev if (cfg['USE_CROSS'] or cfg['USE_LLM']) and spec['mode']!='gate' else ev
        print('Train',f,name,device,flush=True)
        out=m.run_encoder(spec,fc,subset,cfg,device,cfg['SEED']+f*1000,p.parent,ic)
        m.atomic_pickle(p,out)
        del out; m.free()
    if m.TOKEN_DB is not None: m.TOKEN_DB.close(); m.TOKEN_DB=None


def stack(cfg, folds, dest):
    tr,va,te,root,splits,specs=load(cfg)
    if not folds: raise ValueError('No complete folds found')
    names=[]
    for n in WANTED:
        names.append(n)
        if specs[n].get('experts'): names.append(n+'_expert')
    meta_cfg=dict(cfg,CATBOOST_DEVICE='CPU',THREADS=4,META_ITERATIONS=400,META_EXPERTS=True)
    output=Path(cfg['WORK'])/'recovered_v4'; output.mkdir(parents=True,exist_ok=True)
    xs,rs=[],[]
    for f in folds:
        fit,_,ih=inner_split(tr,splits,cfg,f)
        extra=m.learn_suffix(tr.iloc[fit]); sources={}
        for n in WANTED:
            p=cache_path(root,cfg,specs,f,n)
            if not p.is_file(): raise FileNotFoundError(p)
            sources.update(m.read_pickle(p))
        if set(names)-set(sources): raise RuntimeError('Incomplete encoder scores')
        for split,df in [('oof',tr.iloc[ih]),('val',va),('test',te)]:
            chats=[m.Chat(r,extra) for r in df.itertuples(index=False)]
            x,rows=m.make_meta(chats,sources,names,meta_cfg)
            if split=='oof': xs.append(x); rs.append(rows)
            else: m.atomic_pickle(output/f'features_{f}_{split}.pkl',(x,rows))
            del chats,x,rows
        del sources; gc.collect()
    X=np.concatenate(xs); R=pd.concat(rs,ignore_index=True); del xs,rs
    held_ids=set(tr.iloc[np.concatenate([splits[f][1] for f in folds])].chat_id)
    held=tr[tr.chat_id.isin(held_ids)].reset_index(drop=True)
    oof=np.full(len(R),np.nan)
    for a,b in StratifiedKFold(3,shuffle=True,random_state=cfg['SEED']).split(held,m.strat(held)):
        ma=R.chat_id.isin(held.iloc[a].chat_id).to_numpy(); mb=R.chat_id.isin(held.iloc[b].chat_id).to_numpy()
        models=m.fit_meta(X[ma],R.loc[ma],meta_cfg)
        oof[mb]=m.meta_predict(models,X[mb],R.loc[mb],meta_cfg); del models
    if not np.isfinite(oof).all(): raise RuntimeError('Incomplete meta OOF')
    sp,sc=m.top_from_frame(held,R,oof); th=m.threshold_for(held,sp,sc)
    print('Partial OOF (calibration, not independent):',m.metric(held,m.apply_threshold(held,sp,sc,th)),flush=True)
    models=m.fit_meta(X,R,meta_cfg); del X,R; gc.collect()
    for split,df in [('val',va),('test',te)]:
        acc=defaultdict(float); count=Counter()
        for f in folds:
            x,rows=m.read_pickle(output/f'features_{f}_{split}.pkl')
            z=m.meta_predict(models,x,rows,meta_cfg)
            for cid,s,v in zip(rows.chat_id,rows.span,z): acc[cid,s]+=float(v); count[cid,s]+=1
            del x,rows,z
        penalty=cfg['MISSING_PENALTY']
        rr=pd.DataFrame([(cid,s,z/(count[cid,s]**(1-penalty)*len(folds)**penalty)) for (cid,s),z in acc.items()],columns=['chat_id','span','score'])
        sp,sc=m.top_from_frame(df,rr,rr.score.to_numpy()); p=m.apply_threshold(df,sp,sc,th)
        if split=='val':
            print('VAL:',m.metric(df,p),flush=True)
            pd.DataFrame({'chat_id':df.chat_id,'vertical':df.vertical,'target':df.target,'pred':p,'score':sc}).to_csv(output/'val.csv',index=False)
        else:
            result=pd.DataFrame({'chat_id':df.chat_id,'target_price':p})
            assert len(result)==len(te) and result.chat_id.is_unique and result.target_price.ne('').all()
            dest=Path(dest); dest.parent.mkdir(parents=True,exist_ok=True)
            result.to_csv(dest,index=False,encoding='utf-8'); print('Saved:',dest,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default=str(HERE/'config.json'))
    ap.add_argument('--data',help='Directory containing train/val/test CSVs, or original ZIP')
    ap.add_argument('--work',help='Private directory for stage cache and diagnostics')
    ap.add_argument('--output',default='answer.csv')
    ap.add_argument('--folds',nargs='+',type=int,help='Outer fold indices (default 0, 1 for training; all complete folds for cache-only)')
    ap.add_argument('--gpus',nargs='+',type=int,default=[0,1])
    ap.add_argument('--cache-only',action='store_true',help='No GPU training; require existing matching encoder score files')
    ap.add_argument('--worker-fold',type=int,help=argparse.SUPPRESS)
    ap.add_argument('--device',default='cuda:0',help=argparse.SUPPRESS)
    args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.data: cfg['DATA_PATH']=args.data
    if args.work: cfg['WORK']=args.work
    cfg['DATA_PATH']=str(Path(cfg['DATA_PATH']).resolve()); cfg['WORK']=str(Path(cfg['WORK']).resolve())
    if args.worker_fold is not None: train_fold(cfg,args.worker_fold,args.device); return
    _,_,_,root,splits,specs=load(cfg)
    complete=[f for f in range(len(splits)) if all(cache_path(root,cfg,specs,f,n).is_file() for n in WANTED)]
    folds=args.folds if args.folds is not None else (complete if args.cache_only else [0,1])
    if not folds or len(set(folds))!=len(folds) or any(f<0 or f>=len(splits) for f in folds):
        ap.error(f'Invalid or empty fold list. Complete matching folds: {complete}')
    print('Selected folds:',folds,'complete matching folds:',complete,flush=True)
    if args.cache_only:
        if not set(folds).issubset(complete): raise RuntimeError('Some requested folds have no matching cache')
    else:
        if not args.gpus or len(set(args.gpus))!=len(args.gpus): ap.error('GPU IDs must be unique')
        pending=[f for f in folds if f not in complete]
        if pending and any(g<0 or g>=torch.cuda.device_count() for g in args.gpus): ap.error('Requested GPU unavailable; specify --gpus 0 for one GPU')
        work=Path(cfg['WORK']); work.mkdir(parents=True,exist_ok=True)
        # Worker uses original configuration and model hyperparameters.
        cfgfile=work/'reproduction_config.json'; cfgfile.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
        jobs={}
        try:
            while pending or jobs:
                for g in args.gpus:
                    if pending and g not in jobs:
                        f=pending.pop(0); env=dict(os.environ,OMP_NUM_THREADS=str(max(1,cfg['THREADS']//len(args.gpus))),TOKENIZERS_PARALLELISM='false')
                        jobs[g]=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--config',str(cfgfile),'--worker-fold',str(f),'--device',f'cuda:{g}'],env=env)
                for g,p in list(jobs.items()):
                    if p.poll() is not None:
                        if p.returncode: raise RuntimeError(f'GPU {g} failed: {p.returncode}')
                        del jobs[g]
                if jobs: time.sleep(2)
        finally:
            for p in jobs.values():
                if p.poll() is None: p.terminate()
            for p in jobs.values(): p.wait()
    stack(cfg,folds,args.output)

if __name__=='__main__': main()
