"""Training-only UAV counting audit. Run beside common2.py. No test inference/submission.
Uses existing detector caches and completed CNN OOF arrays. This is exploratory
stacking CV, not fully nested CV; scores may be optimistic.
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from common2 import CACHE, PRED_DIR, SEED, TARGETS, load_tables, make_folds
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor


def score(y,p):
    return np.abs(y-np.rint(np.maximum(0,p))).mean(axis=0)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--det',default='y11x,y11x_g43,yw')
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--iterations',type=int,default=500)
    ap.add_argument('--out',default='audit_v4')
    args=ap.parse_args()
    tr,_,_=load_tables(args.root)
    y=tr[TARGETS].to_numpy(float); n=len(tr); folds=np.asarray(make_folds(tr))
    assert y.shape==(n,2) and np.isfinite(y).all() and len(folds)==n
    assert tr.Image.is_unique, 'Training names not unique'
    features=[]; candidates={}; names=tr.Image.tolist()
    for tag in args.det.split(','):
        with np.load(os.path.join(CACHE,f'det_{tag}.npz'),allow_pickle=True) as z:
            lookup=dict(zip(z['names'],z['feats'])); missing=[x for x in names if x not in lookup]
            if missing: raise ValueError(f'{tag}: missing {len(missing)} train images')
            d=np.asarray([lookup[x] for x in names],dtype=np.float32)
            features.append(d)
    D=np.concatenate(features,axis=1); D[~np.isfinite(D)]=np.nan
    nn=[]
    for f in sorted(glob.glob(os.path.join(PRED_DIR,'*.npz'))):
        with np.load(f,allow_pickle=False) as z:
            o=z['oof']
            if o.shape!=(n,4) or not np.isfinite(o).all():
                print('SKIP incomplete or incompatible:',f); continue
            if 'names' in z.files and z['names'].shape==(n,) and not np.array_equal(z['names'],np.asarray(names)):
                raise ValueError(f'OOF order differs: {f}')
            if np.any(np.all(o==0,axis=1)):
                print('WARNING: all-zero OOF rows in',f,'check completion/ordering')
            tag=os.path.basename(f)[:-4]; o=np.maximum(o,0).astype('float32')
            nn.append(o); candidates[tag+'_log']=o[:,:2]; candidates[tag+'_raw']=o[:,2:]; candidates[tag+'_mean']=(o[:,:2]+o[:,2:])/2
    if not nn: raise RuntimeError('No completed 4-column CNN OOF caches found; check PRED_DIR')
    N=np.concatenate(nn,axis=1); X=np.concatenate([D,N],axis=1)
    configs=[('lgb_det',D,'lgb'),('lgb_all_heads',X,'lgb')]
    try:
        from catboost import CatBoostRegressor
        configs.extend([('cat_all_heads',X,'cat'),('cat_residual',X,'res')])
    except ImportError:
        print('CatBoost not installed; running LightGBM only')
    anchor=np.mean([p for k,p in candidates.items() if k.endswith('_mean')],axis=0)
    for name,x,kind in configs:
        p=np.zeros_like(y)
        for f in np.unique(folds):
            a=folds!=f; b=~a
            for j in range(2):
                yy=y[:,j]-(anchor[:,j] if kind=='res' else 0)
                if kind=='lgb':
                    model=LGBMRegressor(objective='l1',n_estimators=args.iterations,learning_rate=.035,num_leaves=24,min_child_samples=30,verbosity=-1,n_jobs=args.threads,random_state=SEED)
                else:
                    model=CatBoostRegressor(loss_function='MAE',iterations=args.iterations,depth=6,learning_rate=.035,thread_count=args.threads,random_seed=SEED,verbose=False,allow_writing_files=False)
                model.fit(x[a],yy[a]); p[b,j]=model.predict(x[b])+(anchor[b,j] if kind=='res' else 0)
            print(name,'fold',f,score(y[b],p[b]),flush=True)
        candidates[name]=np.maximum(p,0)
    # Conservative per-class pair blending; candidate and weights selected on other folds only.
    keys=list(candidates); P=np.stack([candidates[k] for k in keys],axis=1)
    pred=np.zeros_like(y); weights=np.linspace(0,1,21)
    for f in np.unique(folds):
        a=folds!=f; b=~a
        for j in range(2):
            rank=np.argsort(np.abs(y[a,j,None]-np.rint(P[a,:,j])).mean(0))[:min(6,len(keys))]
            best=(np.inf,None,None,None)
            for ii,i in enumerate(rank):
                for k in rank[ii:]:
                    for w in weights:
                        q=w*P[a,i,j]+(1-w)*P[a,k,j]; e=np.abs(y[a,j]-np.rint(q)).mean()
                        if e<best[0]: best=(e,i,k,w)
            _,i,k,w=best; pred[b,j]=w*P[b,i,j]+(1-w)*P[b,k,j]
            print('blend',f,TARGETS[j],keys[i],keys[k],w,flush=True)
    candidates['crossfit_blend']=pred
    print('\nExploratory OOF (not fully nested):')
    for k,p in sorted(candidates.items(),key=lambda kv:score(y,kv[1]).mean()):
        s=score(y,p); print(f'{k:28s} {s.mean():.4f}  {s[0]:.4f}  {s[1]:.4f}')
    # Oracle is an unattainable diagnostic, not a prediction or validation score.
    err=np.abs(y[:,None,:]-np.rint(np.maximum(P,0))); oracle=err.min(axis=1).mean(axis=0)
    print('Per-image perfect-selector oracle (NOT achievable score):',oracle,oracle.mean())
    best=min(candidates,key=lambda k:score(y,candidates[k]).mean()); p=candidates[best]
    e=np.abs(y-np.rint(p)); per=e.mean(axis=1); k=max(1,int(np.ceil(.1*n)))
    print('Best exploratory candidate:',best,'top 10% share of total error:',np.sort(per)[-k:].sum()/max(per.sum(),1e-12))
    for j,t in enumerate(TARGETS):
        print('Actual-count error audit:',t)
        for lo,hi in [(0,10),(10,30),(30,75),(75,150),(150,np.inf)]:
            m=(y[:,j]>=lo)&(y[:,j]<hi)
            if m.any(): print(lo,hi,'n',m.sum(),'MAE',e[m,j].mean(),'bias',(p[m,j]-y[m,j]).mean(),'error share',e[m,j].sum()/max(e[:,j].sum(),1e-12))
    os.makedirs(args.out,exist_ok=True)
    df=pd.DataFrame({'Image':names,'fold':folds,'vehicles_actual':y[:,0],'people_actual':y[:,1],'vehicles_pred':p[:,0],'people_pred':p[:,1],'mae':per})
    df.sort_values('mae',ascending=False).to_csv(os.path.join(args.out,'worst_images.csv'),index=False)
    np.savez_compressed(os.path.join(args.out,'candidate_oof.npz'),**candidates)
    print('Saved training-only audit to',args.out,'; no final CSV generated.')

if __name__=='__main__': main()
