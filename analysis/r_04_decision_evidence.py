"""Regular-innings impact, separate super-over evidence, and past-only shrinkage checks."""
import numpy as np
import pandas as pd
from common import OUT, player_names, load
from p5_03_wpa_rules import balls
from p5_02_ranking_options import balls as value_balls, per_match, methods
from p5_04_reliability_tests import scores

dest=OUT/'review'
key=['match_id','innings','innings_ball_num']
s=balls().merge(pd.read_csv(OUT/'phase2/match_state.csv',usecols=key+['ctype','source','runs','total','legal','conceded','bowler_wkt','is_wicket','dismissed_player_id','wkts_in_hand','target','balls_left','state_ok','batting_team_id','bowling_team_id']),on=key,validate='1:1')
so=s[s.innings>2]
names=player_names()
for side,role,pid in [('bat','batters','striker_id'),('bowl','bowlers','bowler_id')]:
    evidence=so.groupby(['match_id','innings','source',pid]).agg(deliveries=('innings','size'),balls_faced=('faced','sum'),legal_balls=('legal','sum'),bat_runs=('runs','sum'),runs_conceded=('conceded','sum'),bowler_wickets=('bowler_wkt','sum')).reset_index()
    evidence.insert(4,'name',evidence[pid].map(names))
    cols=['balls_faced','bat_runs'] if side=='bat' else ['legal_balls','runs_conceded','bowler_wickets']
    evidence[['match_id','innings','source',pid,'name','deliveries']+cols].to_csv(dest/f'{role}_super_overs.csv',index=False)
    a=pd.read_csv(dest/f'{role}_audit.csv').set_index('pid')
    m=pd.read_csv(OUT/f'phase5/main_{role}.csv',index_col='pid')
    d=s[(s.innings<=2)&s.real&s['use_'+side]&(s.faced if side=='bat' else True)].copy()
    d['pid']=d[pid]
    d['adj']=d.wpa*d['boost_'+side]*(100 if side=='bat' else -100)
    g=d.groupby(['pid','match_id']).agg(adj=('adj','sum'),date=('match_date','first'),nr=('no_result','first'),ctype=('ctype','first')).reset_index()
    eligible=g[g.pid.isin(m.index)]
    h=eligible.groupby('pid').adj.mean()
    nr=eligible[~eligible.nr].groupby('pid').adj.mean()
    pd.DataFrame({'name':m.name,'regular_innings_F':h,'P3_no_result_excluded_F':nr,'P22_pool':m.index.isin(a.index)}).sort_values('regular_innings_F',ascending=False).to_csv(dest/f'{role}_regular_innings.csv')
    g=eligible[eligible.pid.isin(a.index)].copy()
    # Fit pooling parameters only with historical observations, and evaluate on later matches.
    for cut in ['2024','2025','2026']:
        old=g[g.date<cut].groupby('pid').adj.agg(['mean','var','count'])
        old=old[old['count']>=8]
        new=g[g.date>=cut].groupby('pid').adj.agg(['mean','count'])
        new=new[new['count']>=8]
        noise=old['var']/old['count']
        tau=max(old['mean'].var()-noise.mean(),0)
        pooled=(old['var']*(old['count']-1)).sum()/(old['count']-1).sum()/old['count']
        opts={'F':old['mean']}
        for label,v in [('individual variance',noise),('pooled variance',pooled)]:
            t=tau/(tau+v)
            opts[label]=old['mean'].mean()+t*(old['mean']-old['mean'].mean())
        j=old.index.intersection(new.index)
        for label,x in opts.items():
            y=new['mean'].loc[j]
            print(role,cut,label,'n',len(j),'rank corr',round(x.loc[j].corr(y,method='spearman'),3),'RMSE',round(np.sqrt(((x.loc[j]-y)**2).mean()),3),'top40',len(x.loc[j].nlargest(40).index.intersection(y.nlargest(40).index)))
    v=per_match(value_balls(),side)
    v=v.merge(g[['pid','match_id','adj']],on=['pid','match_id'])
    v['adj']/=100
    p=v[v.date<'2025']
    f=v[v.date>='2025']
    ids=p.groupby('pid').size().loc[lambda x:x>=8].index.intersection(f.groupby('pid').size().loc[lambda x:x>=8].index)
    past=scores(p[p.pid.isin(ids)],side)
    fut=scores(f[f.pid.isin(ids)],side)
    for title in ['F','final','D','E']:
        print(role,'2025 future F top40 retrieved using',title,len(past[title].nlargest(40).index.intersection(fut.F.nlargest(40).index)))
    print(role,'regular vs previous maximum F difference',round((h.reindex(a.index)-a.F).abs().max(),4))
