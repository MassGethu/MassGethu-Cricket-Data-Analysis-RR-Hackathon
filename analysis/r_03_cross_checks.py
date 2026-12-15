"""Cross-period pressure markers, role eligibility and combined-version F diagnostics."""
import numpy as np
import pandas as pd
from common import OUT, load
from p5_06_clarity import balls, resid, player_change, RISKY

dest=OUT/'review'
keys=['match_id','innings','innings_ball_num']
s=balls().merge(load('balls')[keys+['is_four','is_six','runs','batting_order']],on=keys,validate='1:1')
s['boundary']=s.is_four | s.is_six
s['single']=s.runs.eq(1)
dates=load('matches').set_index('match_id').match_date
s['early']=s.match_id.map(dates)<'2025'
print('Missing delivery style on usable legal balls',s.loc[s.legal,'delivery_style'].isna().sum(),'of',s.legal.sum())
print('other no-balls excluded from W1',s.extras_type.eq('other').sum())
state=pd.read_csv(OUT/'phase2/match_state.csv',low_memory=False)
print('Unreliable state rows',state.loc[~state.state_ok,['match_id','innings']].value_counts().to_dict())
print('All regular chase ties all out before time',state[(state.innings==2)&state.is_wicket&(state.wkts_in_hand==1)&(state.need-state.total==1)&(state.balls_left>1)].match_id.tolist())
for role,side,pid in [('batters','bat','striker_id'),('bowlers','bowl','bowler_id')]:
    a=pd.read_csv(dest/f'{role}_audit.csv').set_index('pid')
    w=pd.read_csv(OUT/f'phase5/watch_{role}.csv',index_col='pid')
    print(role,'watch rows, also main',len(w),sum(w.group=='main+watch'))
    if side=='bat':
        pos=s[s.faced].groupby(pid).batting_order.median()
        print('watch median position >7',pos.reindex(w.index).gt(7).sum())
    main=pd.read_csv(OUT/f'phase5/main_{role}.csv',index_col='pid')
    # Phase 5 counts delivery rows for bowlers. Test official legal-ball eligibility.
    eligible_rows=state[state['use_'+side] & (state.state_ok | state.no_result)]
    count=eligible_rows.groupby(pid)['faced' if side=='bat' else 'legal'].sum()
    lost=main.index[count.reindex(main.index)<250]
    print('legal/faced eligibility below 250',main.name.loc[lost].tolist(),'in filtered top40',a.name[a.index.isin(lost)&(a['rank']<=40)].tolist())
    d=s[s[pid].isin(a.index)&s['use_'+side]&(s.faced if side=='bat' else s.legal)].copy()
    d['pid']=d[pid]
    d['hp']=d['pw_'+side]>=1.5
    for marker in ['boundary','single','dot']+(['risky'] if side=='bat' else []):
        e=resid(d,marker,d.stroke.notna() if marker=='risky' else None)
        halves=[]
        for _,h in e.groupby('early'):
            v=player_change(h)
            halves.append(v.loc[(v.size_hp>=20)&(v.size_norm>=20),'change'])
        j=pd.concat(halves,axis=1).dropna()
        print(role,marker,'cross-period eligible',len(j),'rank correlation',round(j.iloc[:,0].corr(j.iloc[:,1],method='spearman'),3))
    combined=OUT/'combined'
    v=pd.read_csv(combined/'phase2/match_state.csv',usecols=keys+[pid,'faced','use_'+side,'no_result'])
    v=v[v[pid].isin(a.index)&v['use_'+side]&(v.faced if side=='bat' else True)]
    v=v.merge(pd.read_csv(combined/'phase3/pressure_weights.csv',usecols=keys+['pw_'+side,'li','usable']),on=keys,validate='1:1')
    v=v.merge(pd.read_csv(combined/'phase3/wp_leverage.csv',usecols=keys+['wpa']),on=keys,how='left',validate='1:1')
    v=v[v.usable|v.no_result]
    v['adj']=(100 if side=='bat' else -100)*v.wpa.fillna(0)*(v['pw_'+side].clip(upper=15)/v.li.where(v.li>0)).fillna(1)
    cf=v.groupby([pid,'match_id']).adj.sum().groupby(pid).mean()
    print(role,'combined F top40 overlap',len(cf.nlargest(40).index.intersection(a.F.nlargest(40).index)))
    x=a.loc[a['rank']<=40]
    print(role,'profile matches < 8 by pace/spin or over band')
    prof=pd.read_csv(dest/f'{role}_profiles.csv')
    print(prof[prof.pid.isin(x.index)].groupby(['axis','level']).matches.agg(['min','median']).to_string())
    print('Example top40 uncertainty',x.iloc[[0,1,2,38,39]][['name','top10_pct','top40_pct','rank_p05','rank_p95']].round(1).to_string(index=False))
