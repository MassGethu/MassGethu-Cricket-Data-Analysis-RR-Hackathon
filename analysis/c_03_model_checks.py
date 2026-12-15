"""Fit without each scored fixture; quantify uncertainty for the four named bowlers."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from c_01_opponent_audit import Sample,balls,fit,DEST,zscore,OUT

def run():
    s=balls(); details=[]; future=[]; outputs=[]
    for role in ['batters','bowlers']:
        v=Sample(s,role); d=v.d
        t=v.score(v.all)
        pred=np.empty(len(d))
        for train,test in GroupKFold(5).split(v.y,groups=d.match_id):
            _,b,_=fit(v.own[train],v.opp[train],v.y[train],len(v.ids),len(v.opp_ids),300,300)
            pred[test]=b[v.opp[test]]
        correction=pd.Series(-pred,index=d.pid).groupby(level=0).sum()/t.matches
        t['crossfit']=t.F+correction
        t['full']=t.adjusted
        for col in ['F','full','crossfit']:
            f=t[col]
            if role=='bowlers':
                bounce=pd.read_csv(OUT/'final/bowlers_bounce_score.csv',index_col='pid').bounce.reindex(t.index)
                f=.9*zscore(f)+.1*zscore(bounce)
            t['rank_'+col]=f.rank(ascending=False)
        for k in [10,30,40]:
            outputs.append([role,k,len(set(t.index[t.rank_crossfit<=k])&set(t.index[t.rank_full<=k])),len(set(t.index[t.rank_crossfit<=k])&set(t.index[t.rank_F<=k]))])
        # Strict chronological hyperparameter selection for the prediction comparison.
        past=np.flatnonzero(d.match_date.lt('2025-01-01'))
        results={}
        for alpha in [30,100,300,1000,3000]:
            mse=[]
            for tr,te in GroupKFold(5).split(past,groups=d.match_id.iloc[past]):
                a,b,c=fit(v.own[past[tr]],v.opp[past[tr]],v.y[past[tr]],len(v.ids),len(v.opp_ids),alpha,alpha)
                ix=past[te]
                mse.append(((v.y[ix]-c-a[v.own[ix]]-b[v.opp[ix]])**2).mean())
            results[alpha]=np.mean(mse)
        best=min(results,key=results.get)
        mask=d.match_date.lt('2025-01-01').to_numpy()
        tr=v.score(mask,penalties=(best,best)); te=v.score(~mask)
        overlap=tr.matches.ge(8)&te.matches.ge(8)
        for col in ['F','adjusted']:
            future.append([role,best,col,overlap.sum(),tr[col][overlap].corr(te.F[overlap],method='spearman')])
        if role=='bowlers':
            rng=np.random.default_rng(1911)
            fixtures,mids=pd.factorize(d.match_id)
            focus=v.main.index[v.main.name.isin(['Ehsan Khan','Haider Ali','Junaid Siddique','Sufiyan Muqeem'])]
            strength=[]
            # Draw whole fixtures with replacement for coefficient estimation. Evaluate each draw on
            # the same observed opponent schedule to isolate uncertainty in opponent coefficients.
            for _ in range(300):
                freq=rng.multinomial(len(mids),np.full(len(mids),1/len(mids)))
                ix=np.repeat(np.arange(len(d)),freq[fixtures])
                _,b,_=fit(v.own[ix],v.opp[ix],v.y[ix],len(v.ids),len(v.opp_ids),300,300)
                strength.append([-b[v.opp[d.pid.eq(pid)]].sum()/t.matches[pid] for pid in focus])
            sims=pd.DataFrame(strength,columns=focus)
            for pid in focus:
                details.append([v.main.name[pid],t.loc[pid,'strength'],correction[pid],sims[pid].quantile(.05),sims[pid].quantile(.95)])
    pd.DataFrame(details,columns='name original heldout_match p05 p95'.split()).to_csv(DEST/'correction_uncertainty.csv',index=False)
    pd.DataFrame(outputs,columns='role k crossfit_vs_full crossfit_vs_baseline'.split()).to_csv(DEST/'heldout.csv',index=False)
    pd.DataFrame(future,columns='role past_alpha score players future_corr'.split()).to_csv(DEST/'past_tuning.csv',index=False)
if __name__=='__main__': run()
