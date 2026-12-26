import pandas as pd, numpy as np, json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
r=pd.read_csv(root/'04_RESULTS/r2_replicates.csv')
a=pd.read_csv(root/'03_COMPUTATION/results_v2/all_replicates_v2.csv')
keys=['scenario','seed','method']
assert len(r)==840 and not r.duplicated(keys).any()
m=a.merge(r,on=keys,suffixes=('_old','_new'),validate='one_to_one')
assert len(m)==len(a)==720
for k in ['coverage','coverage_finite','infinite_frac','support_rate','mean_width_finite','mae','coverage_supported','coverage_unsupported','rmse','r2']:
    np.testing.assert_allclose(m[k+'_old'],m[k+'_new'],rtol=0,atol=1e-10,equal_nan=True)
assert (r.n_supported+r.n_unsupported==r.n).all()
assert (r.n_covered_supported+r.n_covered_unsupported==r.n_covered).all()
assert (r.n_covered_finite+r.n-r.n_finite==r.n_covered).all()
assert (r.groupby(['scenario','method']).size()==30).all()
s=pd.read_csv(root/'04_RESULTS/r2_summary.csv')
s['pooled_finite_coverage']=s.n_covered_finite/s.n_finite
s['pooled_supported_coverage']=s.n_covered_supported/s.n_supported
s['pooled_unsupported_coverage']=s.n_covered_unsupported/s.n_unsupported
s.to_csv(root/'04_RESULTS/r2_verified_summary.csv',index=False)
(root/'07_QA_AND_VERIFICATION/R2_NUMERICAL_GATE.json').write_text(json.dumps({'status':'PASS','records':len(r),'baseline':len(m),'tolerance':1e-10,'matching_nan_and_infinity_checked':True},indent=2))
print('PASS: 840 records; 720 matched baselines; count identities and nonfinite values verified')
