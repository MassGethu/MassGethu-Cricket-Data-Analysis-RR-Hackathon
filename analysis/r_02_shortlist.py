"""Sensitivity and match-cluster uncertainty on the published, fixed eligibility pools."""
import argparse
import numpy as np
import pandas as pd
from common import OUT, load
from p5_03_wpa_rules import balls
from p5_05_innings_balance import player_matches, add_balanced, per_player
from p3_03_pressure_weights import weights
import p5_02_ranking_options as ranking

parser = argparse.ArgumentParser()
parser.add_argument('--decision-pool', choices=['all', 'retirement-only', 'restricted'])
pool = parser.parse_args().decision_pool
dest = OUT / 'review'
if pool:
    dest = dest / ('regular_' + pool)
dest.mkdir(exist_ok=True, parents=True)
key = ['match_id','innings','innings_ball_num']
state = pd.read_csv(OUT/'phase2/match_state.csv', low_memory=False)
wpa = pd.read_csv(OUT/'phase3/wp_leverage.csv')
s = balls().merge(state[key + ['ctype','batting_team_id','bowling_team_id','legal','is_wicket','bowler_wkt','dismissed_player_id','conceded','total','phase','overid','shortened','source','dot','is_four','is_six']],on=key,validate='1:1')
meta = load('balls')[key+['pace_or_spin','batting_order']]
s = s.merge(meta,on=key,how='left',validate='1:1')
if pool:
    s=s[s.innings.le(2) & ~s.no_result].copy()
teams = load('teams').drop_duplicates('team_id').set_index('team_id').team_name
full = set('Afghanistan|Australia|Bangladesh|England|India|Ireland|New Zealand|Pakistan|South Africa|Sri Lanka|West Indies|Zimbabwe'.split('|'))
avail = pd.read_csv(OUT/'phase5/availability.csv')
rows = []
def z(x):
    return (x-x.mean())/x.std()
def score(df, col='adj'):
    return df.groupby(['pid','match_id'])[col].sum().groupby('pid').mean()
def shrunk(g):
    t = g.groupby('pid').adj.agg(['mean','var','count'])
    noise = t['var']/t['count']
    tau = max(0,t['mean'].var()-noise.mean())
    trust = tau/(tau+noise)
    return t['mean'].mean()+trust*(t['mean']-t['mean'].mean())
for side,label in [('bat','batters'),('bowl','bowlers')]:
    main = pd.read_csv(OUT/f'phase5/main_{label}.csv',index_col='pid')
    ex = avail[(avail['list']=='main_'+label)&avail.exclude.notna()].pid
    if pool == 'all':
        ex = []
    elif pool == 'retirement-only':
        ex = avail[(avail['list']=='main_'+label)&avail.exclude.str.contains('retir',case=False,na=False)].pid
    ids = main.index.difference(ex)
    bat = side=='bat'
    col = 'striker_id' if bat else 'bowler_id'
    sign = 100 if bat else -100
    d = s[s.real & s['use_'+side] & (s.faced if bat else True)].copy()
    d['pid'] = d[col]
    d['adj'] = sign*d.wpa*d['boost_'+side]
    d['opp'] = d['bowling_team_id' if bat else 'batting_team_id'].map(teams)
    d['strong'] = (d.ctype=='IPL') | ((d.ctype=='T20I') & d.opp.isin(full))
    all_scores = score(d).reindex(main.index)
    d = d[d.pid.isin(ids)].copy()
    base = score(d)
    top = base.nlargest(40).index
    candidates = pd.DataFrame({'name':main.name.reindex(ids),'F':base})
    def check(title,x):
        chosen=x.dropna().nlargest(40).index
        rows.append(dict(side=side,test=title,eligible=x.notna().sum(),kept=len(top.intersection(chosen)),enter=' | '.join(main.name.loc[chosen.difference(top)]),leave=' | '.join(main.name.loc[top.difference(chosen)])))
        candidates[title]=x
    g = d.groupby(['pid','match_id']).agg(adj=('adj','sum'),date=('match_date','first'),strong=('strong','first')).reset_index()
    check('no-result removed',score(d[~d.no_result]))
    check('super-over rows removed',score(d[d.innings<=2]))
    check('A-team removed',score(d[d.ctype!='A-team']))
    check('shortened innings removed',score(d[~d.shortened]))
    check('all P22 exclusions lifted',all_scores)
    check('500 balls',base[main.balls.reindex(ids)>=500])
    check('raw WPA',score(d.assign(raw=sign*d.wpa),'raw'))
    for title,flags,cap in [('no gentle floor',['f_pp_gentle'],15),('no PP floors',['f_pp_big','f_pp_gentle'],15),('no knockout',['f_knockout'],15),('no debut rules',['f_debut_bat','f_debut_bowl'],15),('cap 12',[],12),('no cap',[],np.inf)]:
        v=weights(d.assign(**{f:False for f in flags}))
        ratio=(v['pw_'+side].clip(upper=cap)/v.li.where(v.li>0)).fillna(1)
        check(title,score(d.assign(test=sign*d.wpa*ratio),'test'))
    check('per ball',d.groupby('pid').adj.sum()/d.groupby('pid')['faced' if bat else 'legal'].sum())
    xi=load('playing_eleven')
    # Count a selected player's eligible fixtures even if they never took this role.
    fixtures = state.loc[state.state_ok & (~state.no_result if pool else True), ['match_id','ctype']].drop_duplicates()
    selected = xi[xi.is_played.eq(True)].merge(fixtures,on='match_id')
    games = selected[['player_id','match_id','ctype']].drop_duplicates()
    main_n = games[games.ctype.isin(['IPL','T20I'])].groupby('player_id').size()
    games = games[(games.ctype!='A-team') | (games.player_id.map(main_n).fillna(0)<10)]
    appearances = pd.concat([games.rename(columns={'player_id':'pid'})[['pid','match_id']],g[['pid','match_id']]]).drop_duplicates()
    played=appearances.groupby('pid').size()
    check('per XI appearance',g.groupby('pid').adj.sum()/played.reindex(ids))
    chk = add_balanced(player_matches(s,side,ids))[0]
    check('innings balanced',per_player(chk).F_balanced)
    consistency=pd.read_csv(OUT/f'phase5/ranking_options_{label}.csv',index_col='pid')['D_consistency_%'].reindex(ids)
    if pool:
        vb=ranking.balls()
        matches=ranking.per_match(vb[vb.innings.le(2) & ~vb.no_result],side)
        consistency=ranking.methods(matches[matches.pid.isin(ids)])['D_consistency_%']
    candidates['consistency_pct']=consistency
    check('70F 30D',.7*z(base)+.3*z(consistency))
    check('shrink F',shrunk(g))
    for pct in [.1,.2] if not bat else []:
        check(f'bounce {pct:.0%}',(1-pct)*z(base)+pct*z(main.bounce.reindex(ids)))
    restricted=g[g.strong]
    check('IPL or full-member opposition',restricted.groupby('pid').adj.mean())
    candidates['matches']=g.groupby('pid').size()
    candidates['strong_matches']=restricted.groupby('pid').size().reindex(ids,fill_value=0)
    candidates['balls_per_match']=d.groupby('pid')['faced' if bat else 'legal'].sum()/candidates.matches
    candidates['typical_batting_position']=d.groupby('pid').batting_order.median() if bat else np.nan
    # Sensitivity to treating fielding and partner-driven outcomes as team-only (zero credit).
    event=((d.is_wicket & d.dismissed_player_id.ne(d.striker_id)) if bat else ((d.is_wicket & ~d.bowler_wkt) | d.total.ne(d.conceded)))
    check('team-only events neutral',score(d.assign(test=d.adj.mask(event,0)),'test'))
    future=g[g.date>='2025'].groupby('pid').adj.agg(['mean','count'])
    past=g[g.date<'2025']
    ok=past.groupby('pid').size().ge(8)&future['count'].ge(8)
    for title,sc in [('F',past.groupby('pid').adj.mean()),('shrunk',shrunk(past[past.pid.isin(ok[ok].index)]))]:
        print(side,'future',title,sc[ok.reindex(sc.index,fill_value=False)].corr(future['mean'],method='spearman'))
    # Resample entire fixtures together to preserve shared conditions and opponents.
    panel=g.pivot(index='match_id',columns='pid',values='adj')
    rng=np.random.default_rng(20261118)
    counts=rng.multinomial(len(panel),np.full(len(panel),1/len(panel)),size=1000)
    sims=(counts@panel.fillna(0).to_numpy())/np.maximum(counts@panel.notna().to_numpy(dtype=int),1)
    ranks=pd.DataFrame(sims,columns=panel.columns).rank(axis=1,ascending=False)
    for k in [10,40]:
        candidates[f'top{k}_pct']=100*(ranks<=k).mean()
    candidates['rank_p05']=ranks.quantile(.05)
    candidates['rank_p95']=ranks.quantile(.95)
    candidates['rank']=base.rank(ascending=False)
    candidates.sort_values('rank').to_csv(dest/f'{label}_audit.csv')
    # Batting profile rates: raw and expected-adjusted, with exposure for every cell.
    d=d.merge(pd.read_csv(OUT/'phase4/ball_values.csv',usecols=key+['val_'+side]),on=key,validate='1:1')
    profile=[]
    for axis,colname in [('pace_spin','pace_or_spin'),('overs','band')]:
        d['band']=pd.cut(d.overid,[0,10,15,20],labels=['1–10','11–15','16–20'])
        for (pid,level),h in d[(d.innings<=2)&d.usable & (~d.shortened if axis=='overs' else True)].groupby(['pid',colname],observed=True):
            w=h['pw_'+side].clip(upper=15)
            profile.append([pid,main.name[pid],axis,level,len(h),h.match_id.nunique(),100*(w*h['val_'+side]).sum()/w.sum() if w.sum()>0 else np.nan])
    pd.DataFrame(profile,columns=['pid','name','axis','level','deliveries','matches','pressure_runs_above_expected_per100']).to_csv(dest/f'{label}_profiles.csv',index=False)
    print(side,'pool',len(ids),'nr deliveries',d.no_result.sum(),'nr matches',d[d.no_result].match_id.nunique(),'nonzero NR',d.loc[d.no_result,'adj'].ne(0).sum(),'avg top40 retained',candidates.loc[top,'top40_pct'].mean(),'F vs workload',base.corr(candidates.balls_per_match,method='spearman'))
    print(candidates.loc[top[:5],['name','F','shrink F','matches','strong_matches','IPL or full-member opposition','rank_p05','rank_p95']].round(2).to_string(index=False))
pd.DataFrame(rows).to_csv(dest/'top40_sensitivity.csv',index=False)
print('Super-over input',s[s.innings>2].shape[0],'missing WPA',wpa.loc[wpa.innings>2,'wpa'].isna().sum())
