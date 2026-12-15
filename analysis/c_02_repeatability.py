"""Paired split tests. Every half independently estimates all opponent effects from its own rows."""
import numpy as np
import pandas as pd
from c_01_opponent_audit import balls,Sample,DEST,zscore
from p6_02_bounce import player_matches
from scipy.stats import rankdata

def calc(v,game_mask,bounce_games):
    mask=game_mask[v.game]
    t=v.score(mask)
    t['team']=v.score(mask,team=True).centered
    t=t.drop(columns=['strength','balls'])
    if bounce_games is not None:
        ag=bounce_games.loc[game_mask].groupby('pid')[['n','sv','nb','svb']].sum().reindex(t.index)
        bounce=100*(ag.svb/ag.nb.where(ag.nb>0)-ag.sv/ag.n.where(ag.n>0))
        for col in ['F','adjusted','centered','team']:
            t['blend_'+col]=(.9*zscore(t[col])+.1*zscore(bounce)).where(t[col].notna())
    return t

def run():
    s=balls(); rows=[]
    for role in ['batters','bowlers']:
        v=Sample(s,role)
        g=v.games
        bg=None
        if role=='bowlers':
            bg=g.merge(player_matches(v.main.index)[['pid','match_id','n','sv','nb','svb']],on=['pid','match_id'],how='left',validate='1:1')
        counts=g.groupby('pid').pid.transform('size').to_numpy()
        rng=np.random.default_rng(1843)
        def test(kind,it,gm,future=False):
            a,b=calc(v,gm,bg),calc(v,~gm,bg)
            common=(a.matches>= (8 if future else 1)) & (b.matches>= (8 if future else 1))
            a,b=a[common],b[common]
            for col in a.drop(columns='matches'):
                y=b.F if future else b[col]
                rho=np.corrcoef(rankdata(a[col]),rankdata(y))[0,1]
                value=rho if future else 2*rho/(1+rho)
                ret=len(set(a[col].nlargest(30).index)&set(y.nlargest(30).index))
                rows.append([role,kind,it,col,len(a),rho,value,ret])
        test('past_to_future_F',0,g.match_date.lt('2025-01-01').to_numpy(),True)
        test('player_early_late',0,g.groupby('pid').cumcount().to_numpy()<counts/2)
        for i in range(200):
            ordered=pd.Series(rng.random(len(g))).groupby(g.pid).rank().to_numpy()
            test('player_random',i,ordered>counts/2)
        # Shared line-ups and conditions cannot cross halves of this stricter diagnostic.
        mids=g.match_id.unique()
        for i in range(200):
            test('fixture_random',i,g.match_id.isin(rng.permutation(mids)[:len(mids)//2]).to_numpy())
        print(role,'finished',flush=True)
        pd.DataFrame(rows,columns='role split repeat score eligible rho reliability top30_kept'.split()).to_csv(DEST/'split_detail.csv',index=False)
    df=pd.DataFrame(rows,columns='role split repeat score eligible rho reliability top30_kept'.split())
    baseline=df[df.score.isin(['F','blend_F'])].copy()
    df['base']=np.where(df.score.str.startswith('blend_'),'blend_F','F')
    df=df.merge(baseline[['role','split','repeat','score','reliability']].rename(columns={'score':'base','reliability':'base_result'}),on=['role','split','repeat','base'])
    df['gain']=df.reliability-df.base_result
    df.groupby(['role','split','score']).agg(players=('eligible','mean'),correlation=('rho','mean'),result=('reliability','mean'),gain=('gain','mean'),gain_p05=('gain',lambda x:x.quantile(.05)),gain_p95=('gain',lambda x:x.quantile(.95)),top30_kept=('top30_kept','mean')).to_csv(DEST/'split_summary.csv')
if __name__=='__main__': run()
