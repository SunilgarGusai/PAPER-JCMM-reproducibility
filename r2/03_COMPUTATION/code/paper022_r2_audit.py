"""R2 paired sensitivity; original outputs are read-only."""
import json, hashlib, sys, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
import paper022_analysis_v2 as a

out=a.ROOT.parent/'04_RESULTS'
out.mkdir(exist_ok=True)
df=a.load_data()
archive=pd.read_csv(a.OUT/'all_replicates_v2.csv')
assert hashlib.sha256(a.DATA.read_bytes()).hexdigest()==json.loads((a.OUT/'data_audit_v2.json').read_text())['sha256']
def reduced(source,target):
    cols=['slag_frac','fly_frac','wb','sp_b','ca_b','fa_b']
    su=a.mix_group_frame(source)
    sc=StandardScaler().fit(su[cols])
    x=sc.transform(su[cols]); t=sc.transform(target[cols])
    threshold=np.quantile(NearestNeighbors(n_neighbors=2).fit(x).kneighbors(x)[0][:,1],.95)
    return NearestNeighbors(n_neighbors=1).fit(x).kneighbors(t)[0][:,0]<=threshold

def evaluate(source,target,seed,scenario,kind,sev):
    train,cal=a.split_source_groups(source,seed)
    assert not set(train.mix_group)&set(target.mix_group)
    assert not set(cal.mix_group)&set(target.mix_group)
    model=a.fit_model(train,seed)
    scores=np.abs(cal.CMS.values-model.predict(cal[a.XCOLS]))
    pred=model.predict(target[a.XCOLS]); y=target.CMS.values
    s,_,_=a.support_flags(source,target); sr=reduced(source,target)
    ws,wt,auc,ess=a.estimate_ratio(source,target,seed)
    wc=pd.Series(ws,index=source.index).loc[cal.index].values
    qs={'Split-CP':np.full(len(y),a.finite_sample_q(scores)),
        'Estimated-WCP':a.weighted_q_per_target(scores,wc,wt)}
    if kind=='graded' and sev in (0,2.5):
        nc=cal.groupby('mix_group').mix_group.transform('size').values
        nt=target.groupby('mix_group').mix_group.transform('size').values
        qs['Mix-balanced Split-CP']=a.weighted_q_per_target(scores,1/nc,1/nt)
        qs['Mix-balanced Estimated-WCP']=a.weighted_q_per_target(scores,wc/nc,wt/nt)
    rows=[]
    for method,q in qs.items():
        lo=pred-q; hi=pred+q
        c=(y>=lo)&(y<=hi); f=np.isfinite(q)
        m=a.metrics(y,pred,lo,hi,s)
        m.update(seed=seed,scenario=scenario,scenario_type=kind,severity=sev,method=method,
          n_finite=int(f.sum()),n_covered_finite=int((c&f).sum()),n_covered=int(c.sum()),
          n_supported=int(s.sum()),n_unsupported=int((~s).sum()),
          n_covered_supported=int((c&s).sum()),n_covered_unsupported=int((c&~s).sum()),
          support_reduced=sr.mean(),n_supported_reduced=int(sr.sum()),
          n_covered_supported_reduced=int((c&sr).sum()),n_covered_unsupported_reduced=int((c&~sr).sum()),
          support_disagreement=int((s!=sr).sum()),n_cal=len(cal),n_cal_mix=cal.mix_group.nunique())
        if method in ('Split-CP','Estimated-WCP'):
            old=archive[(archive.seed==seed)&(archive.scenario==scenario)&(archive.method==method)]
            assert len(old)==1
            for k in ['coverage','coverage_finite','infinite_frac','support_rate','mean_width_finite','mae']:
                m['delta_'+k]=m[k]-old.iloc[0][k]
        rows.append(m)
    return rows

rows=[]
for sev in [0.,.75,1.5,2.5]:
    for seed in a.SEEDS:
        source,target=a.weighted_target_split(df,seed,sev)
        rows.extend(evaluate(source,target,seed,f'SCM-enrichment-{sev:g}','graded',sev))
    pd.DataFrame(rows).to_csv(out/'r2_replicates_partial.csv',index=False)
    print('Completed graded',sev,flush=True)
for kind,data,prefix in [('regime',df,'Holdout-'),('regime_28d',df[df.Age==28],'28d-Holdout-')]:
    for fam in ['No-SCM','Slag-only','Fly-ash-only','Dual-SCM']:
        for seed in a.SEEDS:
            rows.extend(evaluate(data[data.family!=fam].copy(),data[data.family==fam].copy(),seed,prefix+fam,kind,np.nan))
        pd.DataFrame(rows).to_csv(out/'r2_replicates_partial.csv',index=False)
        print('Completed',prefix+fam,flush=True)
res=pd.DataFrame(rows)
assert len(res)==840
res.to_csv(out/'r2_replicates.csv',index=False)
keys=['coverage','coverage_finite','mean_width_finite','infinite_frac','support_rate','support_reduced','coverage_supported','coverage_unsupported']
g=res.groupby(['scenario_type','scenario','method'])
summary=g[keys].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]
counts=g[['n','n_finite','n_covered_finite','n_supported','n_unsupported','n_covered_supported','n_covered_unsupported','n_supported_reduced','n_covered_supported_reduced','n_covered_unsupported_reduced']].sum()
summary.join(counts).to_csv(out/'r2_summary.csv')
audit={k:float(res[k].abs().max()) for k in res if k.startswith('delta_')}
(out/'r2_audit.json').write_text(json.dumps({'max_abs_baseline_delta':audit,'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'logistic_defaults':LogisticRegression().get_params()},indent=2,default=str))
print('COMPLETE',audit,flush=True)
