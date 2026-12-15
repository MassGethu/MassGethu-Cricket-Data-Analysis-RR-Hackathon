"""Review tables for the analyst's all-country pool retaining IPL retirement exclusions."""
import numpy as np
import argparse
import pandas as pd
from common import OUT, load
import p5_02_ranking_options as p2
import p5_03_wpa_rules as p3
import p5_04_reliability_tests as rel
import p5_06_clarity as clarity

parser = argparse.ArgumentParser()
parser.add_argument('--decision-pool', choices=['restricted', 'retirement-only'], default='retirement-only')
dest = OUT / 'review' / ('regular_' + parser.parse_args().decision_pool)

sb=p3.balls()
sb=sb[sb.innings.le(2)&sb.usable]
sv=p2.balls()
sv=sv[sv.innings.le(2)&sv.usable]
c=clarity.balls()
state=pd.read_csv(OUT/'phase2/match_state.csv',low_memory=False)
state=state[state.innings.isin([1,2]) & ~state.no_result & state.state_ok]
teams=load('teams').drop_duplicates('team_id').set_index('team_id').team_name
venues=load('matches').set_index('match_id').venue_country.replace({'UAE':'United Arab Emirates'})
avail=pd.read_csv(OUT/'phase5/availability.csv')
rng=np.random.default_rng(1843)
for side,role,pid in [('bat','batters','striker_id'),('bowl','bowlers','bowler_id')]:
    audit=pd.read_csv(dest/f'{role}_audit.csv',index_col='pid')
    g=p2.per_match(sv,side).merge(p3.per_match(sb,side)[['pid','match_id','adj']],on=['pid','match_id'],validate='1:1')
    g=g[g.pid.isin(audit.index)].sort_values(['pid','date'])
    h=g.groupby('pid').size()
    test=[]
    def halves(mask):
        a,b=rel.scores(g[mask],side),rel.scores(g[~mask],side)
        return {k:rel.sb(v) for k,v in rel.corr(a,b).items()}
    for i in range(200):
        perm=pd.Series(rng.random(len(g)),index=g.index).groupby(g.pid).rank()
        test.append(halves(perm>g.pid.map(h)/2))
    print(role,'random half reliability',pd.DataFrame(test).mean().round(3).to_dict())
    print(role,'early late',halves(g.groupby('pid').cumcount()<g.pid.map(h)/2))
    past=g[g.date<'2025']
    future=g[g.date>='2025']
    ok=past.groupby('pid').size().loc[lambda x:x>=8].index.intersection(future.groupby('pid').size().loc[lambda x:x>=8].index)
    a,b=rel.scores(past[past.pid.isin(ok)],side),rel.scores(future[future.pid.isin(ok)],side)
    print(role,'future n',len(ok),'r F/blend vs future F',a.F.corr(b.F,method='spearman'),a.final.corr(b.F,method='spearman'),'retrieved',len(a.F.nlargest(40).index.intersection(b.F.nlargest(40).index)),len(a.final.nlargest(40).index.intersection(b.F.nlargest(40).index)))
    full=rel.scores(g,side)
    markers=(clarity.batter_markers if side=='bat' else clarity.bowler_markers)(c,audit.index)
    if side=='bowl':
        for label,x in list(markers.items()):
            if label.startswith('W1'):
                x=x.copy()
                x['wd_nb']=x.extras_type.isin(['wide','Overstep','other'])
                markers[label]=clarity.resid(x,'wd_nb')
            else:
                x=x[x.delivery_style.notna()]
                markers[label]=clarity.resid(x,'full_toss')
    cols={}
    for lab,x in markers.items():
        t=clarity.player_change(x)
        cols[lab]=100*t.change.where(t.size_hp>=clarity.MIN_N.get(lab[:2],clarity.MIN_HP))
    extra=pd.DataFrame(cols)
    xi=state[state.ctype.eq('T20I')&state[pid].isin(audit.index)].copy()
    xi['own']=xi['batting_team_id' if side=='bat' else 'bowling_team_id'].map(teams)
    xi['venue']=xi.match_id.map(venues)
    xi['home']=xi.own.eq(xi.venue)
    x=g.merge(xi[[pid,'match_id','home']].drop_duplicates().rename(columns={pid:'pid'}),on=['pid','match_id'])
    groups=x.groupby(['pid','home']).adj.agg(['mean','size']).unstack()
    paired=groups[(groups['size']>=5).all(axis=1)&groups['size'].notna().all(axis=1)]
    print(role,'paired T20I home vs elsewhere n',len(paired),'median home minus other F',100*(paired['mean'][True]-paired['mean'][False]).median())
    eligible=pd.read_csv(OUT/f'phase5/main_{role}.csv',index_col='pid')
    shortlist=audit[['name','rank','F','matches','rank_p05','rank_p95','top10_pct','top40_pct','shrink F','consistency_pct','balls_per_match','strong_matches','innings balanced']].join(extra).join(eligible[['normal','pressure','delta','league_clutch_moments']])
    if side=='bowl':
        shortlist=shortlist.join(eligible[['bounce','bounce_balls']])
    shortlist['A']=full.A
    shortlist['E']=full.E
    shortlist['failure_pct']=p2.methods(g)['G_failure_rate_%']
    shortlist=shortlist.join(avail[avail['list'].eq('main_'+role)].set_index('pid')[['country']])
    alts=['shrink F','innings balanced','per ball','70F 30D']
    shortlist['alternative_top40']=audit[alts].rank(ascending=False).le(40).apply(lambda row:', '.join(row.index[row]),axis=1)
    # P29 (2026-11-18): keep every eligible player (was: top 40 + alternative top-40 only), so later final ranks
    # built on other scores (4-year window, shrinkage) always have their full columns.
    shortlist.sort_values('rank').to_csv(dest/f'{role}_shortlist.csv')
