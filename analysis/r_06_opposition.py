"""Within-player comparison of T20I opposition; run with .venv-statistics/bin/python."""
import argparse
import pandas as pd
import statsmodels.formula.api as smf
from common import OUT, load
from p5_03_wpa_rules import balls
parser = argparse.ArgumentParser()
parser.add_argument('--decision-pool', choices=['restricted', 'retirement-only'], default='retirement-only')
dest = OUT / 'review' / ('regular_' + parser.parse_args().decision_pool)
key=['match_id','innings','innings_ball_num']
s=balls()
s=s[s.innings.le(2)&s.usable].merge(pd.read_csv(OUT/'phase2/match_state.csv',usecols=key+['ctype','batting_team_id','bowling_team_id']),on=key,validate='1:1')
s=s[s.ctype=='T20I']
teams=load('teams').drop_duplicates('team_id').set_index('team_id').team_name
full=set('Afghanistan|Australia|Bangladesh|England|India|Ireland|New Zealand|Pakistan|South Africa|Sri Lanka|West Indies|Zimbabwe'.split('|'))
for side,role in [('bat','batters'),('bowl','bowlers')]:
    ids=pd.read_csv(dest/f'{role}_audit.csv').pid
    bat=side=='bat'
    d=s[s['use_'+side] & (s.faced if bat else True)].copy()
    d['pid']=d['striker_id' if bat else 'bowler_id']
    d=d[d.pid.isin(ids)]
    d['adj']=(100 if bat else -100)*d.wpa*d['boost_'+side]
    d['associate_opponent']=(~d['bowling_team_id' if bat else 'batting_team_id'].map(teams).isin(full)).astype(int)
    g=d.groupby(['pid','match_id']).agg(adj=('adj','sum'),associate_opponent=('associate_opponent','first'),innings=('innings','first'),date=('match_date','first')).reset_index()
    g['year']=g.date.str[:4]
    overlap=g.groupby('pid').associate_opponent.nunique()
    g=g[g.pid.isin(overlap[overlap==2].index)]
    model=smf.ols('adj ~ associate_opponent + C(pid) + C(year) + C(innings)',g).fit(cov_type='cluster',cov_kwds={'groups':g.match_id})
    print(role,len(g),g.pid.nunique(),g.match_id.nunique(),g.associate_opponent.sum(),round(model.params['associate_opponent'],2),model.conf_int().loc['associate_opponent'].round(2).tolist())
    audit=pd.read_csv(dest/f'{role}_audit.csv',index_col='pid')
    share=d.groupby(['pid','match_id']).associate_opponent.first().groupby('pid').sum().reindex(audit.index,fill_value=0)/audit.matches
    scenario=audit.F-model.params['associate_opponent']*share
    result=pd.DataFrame({'name':audit.name,'F':audit.F,'associate_opponent_match_share':share,'illustrative_adjusted_F':scenario})
    result.to_csv(dest/f'{role}_opposition.csv')
    print('top40 kept',len(audit.F.nlargest(40).index.intersection(scenario.nlargest(40).index)))
