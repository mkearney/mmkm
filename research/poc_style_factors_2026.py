# Throwaway proof-of-concept (Nov 2026): do style factors emerge from free Barttorvik data
# once team quality is residualized out? Usage: python research/poc_style_factors_2026.py <dir>
# where <dir> holds p2026.csv (getadvstats.php?year=2026&csv=1), ff2026.csv, tr2026.csv.
# Superseded by the real pipeline once built. Barttorvik CSVs have trailing commas -> index_col=False.
import sys,pandas as pd,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FactorAnalysis
from sklearn.mixture import GaussianMixture
D=sys.argv[1]
p=pd.read_csv(f'{D}/p2026.csv',header=None)
p=p.rename(columns={1:'team',4:'minp',6:'usg',9:'orb',10:'drb',11:'ast',17:'2pa',20:'3pa',14:'fta',22:'blk',23:'stl',26:'ht',37:'rima',39:'mida',43:'dunka',54:'mp',3:'gp',64:'role'})
def inch(s):
    try: a,b=str(s).split('-'); return int(a)*12+int(b)
    except: return np.nan
p['hti']=p.ht.map(inch); p['min']=p.mp*p.gp
g=p[p['min']>0].groupby('team')
def agg(t):
    w=t['min']/t['min'].sum(); fga=t['2pa']+t['3pa']
    top=t.sort_values('min',ascending=False)
    u=(t.usg*w); share=u/u.sum()
    return pd.Series(dict(
      height=np.nansum(w*t.hti)/np.nansum(w[t.hti.notna()]),
      rim_rate=t.rima.sum()/fga.sum(), mid_rate=t.mida.sum()/fga.sum(),
      dunk_rate=t.dunka.sum()/fga.sum(),
      usage_conc=(share**2).sum(),
      depth=(t['min']/t['min'].sum()>0.05).sum(),
      bench_share=1-top['min'].head(5).sum()/t['min'].sum(),
      big_share=w[t.role.astype(str).str.contains('C|PF',regex=True)].sum()))
P=g.apply(agg)
ff=pd.read_csv(f'{D}/ff2026.csv',index_col=False); ff.columns=[c.strip() for c in ff.columns]
ff=ff.set_index('TeamName')[['3P rate','3P rate D','arate','arateD','FTR','FTR Def','OR%','DR%','TO%','TO% Def.']]
tr=pd.read_csv(f'{D}/tr2026.csv',index_col=False).set_index('team')[['adjt','adjoe','adjde']]
X=ff.join(P,how="inner").join(tr,how="inner").dropna()
qual=X[['adjoe','adjde']]; F=X.drop(columns=['adjoe','adjde'])
# strip quality: residualize on adjoe/adjde
from numpy.linalg import lstsq
A=np.c_[np.ones(len(F)),qual.values]
R=F.values-A@lstsq(A,F.values,rcond=None)[0]
Z=StandardScaler().fit_transform(R)
fa=FactorAnalysis(6,rotation='varimax',random_state=0).fit(Z)
L=pd.DataFrame(fa.components_.T,index=F.columns).round(2)
print(len(X),'teams\n',L.to_string())
S=pd.DataFrame(fa.transform(Z),index=F.index)
for k in range(6):
    s=S[k].sort_values(); print(f'F{k} top:',list(s.index[-6:][::-1]),' bottom:',list(s.index[:4]))
for n in range(3,13,3):
    gm=GaussianMixture(n,random_state=0,n_init=3).fit(S); print(n,'BIC',round(gm.bic(S)))
