"""Refresh evidence for all nine tie-break fixtures, keeping published score definitions."""
import argparse
import io
import json
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from common import OUT, player_names
from p6_02_bounce import player_matches, scores

parser=argparse.ArgumentParser()
parser.add_argument('--archive-dir',type=Path,help='optional local copies of ipl.zip and t20s_male.zip')
args=parser.parse_args()
dest=OUT/'review'/'all_countries_super_overs'
dest.mkdir(parents=True,exist_ok=True)
names=player_names()
registry=pd.read_csv(OUT/'external/player_map.csv').set_index('cs_id').player_id
archives={'ipl':{1473469:40725,1529281:50359},'t20s_male':{1263472:13613,1322362:21176,1442989:34429,1496937:45512}}
card='https://www.mykhel.com/cricket/india-vs-afghanistan-2024-3rd-t20i-scorecard-58580/'
sources={48027:'https://www.indiatoday.in/sports/cricket/story/bangladesh-a-beat-india-a-rising-stars-asia-cup-semi-final-super-over-2824008-2025-11-21',48029:'https://www.pcb.com.pk/news-detail/shaheens-win-asia-cup-rising-stars-after-thrilling-super-over-finale-against-bangladesh-a.html'}
state=pd.read_csv(OUT/'phase2/match_state.csv',low_memory=False)
dates=state.groupby('match_id').match_date.first()
rows=[]
def add(mid,inn,role,pid,balls,runs,wickets,source,origin):
    rows.append([mid,dates[mid],inn,role,pid,names[pid],balls,runs,wickets,source,origin])
for league,mapping in archives.items():
    url=f'https://cricsheet.org/downloads/{league}_json.zip'
    archive=zipfile.ZipFile(args.archive_dir/f'{league}.zip' if args.archive_dir else io.BytesIO(urllib.request.urlopen(url).read()))
    for public_id,mid in mapping.items():
        doc=json.loads(archive.read(f'{public_id}.json'))
        assert doc['info']['dates'][0]==dates[mid]
        ids=doc['info']['registry']['people']
        for inn,innings in enumerate(doc['innings'][2:],3):
            assert innings['super_over']
            for over in innings['overs']:
                for ball in over['deliveries']:
                    ex=ball.get('extras',{})
                    w=ball.get('wickets',[])
                    add(mid,inn,'batters',registry[ids[ball['batter']]],int('wides' not in ex),ball['runs']['batter'],None,url,f'Cricsheet {public_id}.json')
                    wickets=sum(x['kind'] not in ['run out','retired out','obstructing the field'] for x in w)
                    add(mid,inn,'bowlers',registry[ids[ball['bowler']]],int(not ('wides' in ex or 'noballs' in ex)),ball['runs']['total']-ex.get('byes',0)-ex.get('legbyes',0),wickets,url,f'Cricsheet {public_id}.json')
# Two successive ties require four distinct scorecard innings. All input figures are scorecard lines.
for inn,pid,balls,runs in [(3,2214,1,1),(3,6674,2,5),(3,1107,3,7),(4,126,4,13),(4,6819,2,2),(5,126,3,11),(5,4708,1,0),(5,2258,1,0),(6,1107,1,0),(6,6674,1,0),(6,5808,1,1)]:
    add(28962,inn,'batters',pid,balls,runs,None,card,'public scorecard')
for inn,pid,balls,runs,w in [(3,5041,6,13,0),(4,6676,6,15,0),(5,4201,5,11,1),(6,7503,3,1,2)]:
    add(28962,inn,'bowlers',pid,balls,runs,w,card,'public scorecard')
for role in ['batters','bowlers']:
    local=pd.read_csv(OUT/f'review/{role}_super_overs.csv')
    for r in local[local.match_id.isin(sources)].itertuples():
        bat=role=='batters'
        add(r.match_id,r.innings,role,r.striker_id if bat else r.bowler_id,r.balls_faced if bat else r.legal_balls,r.bat_runs if bat else r.runs_conceded,None if bat else r.bowler_wickets,sources[r.match_id],'supplied figures with public match report')
cols=['match_id','date','innings','role','pid','name','balls','runs','bowler_wickets','source_url','basis']
data=pd.DataFrame(rows,columns=cols)
idx=[x for x in cols if x not in ['balls','runs','bowler_wickets']]
lines=data.groupby(idx,as_index=False)[['balls','runs','bowler_wickets']].sum(min_count=1)
assert lines.match_id.nunique()==9 and len(lines[['match_id','innings']].drop_duplicates())==20
lines.sort_values(['date','innings','role','pid']).to_csv(dest/'super_over_evidence.csv',index=False)
for role in ['batters','bowlers']:
    table=pd.read_csv(OUT/f'final/{role}_pick_table.csv',index_col='pid')
    subset=lines[lines.role==role]
    evidence=[]
    for pid in table.index:
        h=subset[subset.pid==pid].sort_values(['date','innings'])
        notes=[]
        for r in h.itertuples():
            figure=f'{r.runs} off {r.balls}' if role=='batters' else f'{int(r.bowler_wickets)} wickets, {r.runs} conceded in {r.balls} legal balls'
            notes.append(f'{r.date} (tie-break {(r.innings-3)//2+1}): {figure}')
        evidence.append([h.match_id.nunique(),len(h),' | '.join(notes),' | '.join(h.source_url.unique())])
    table[['super_over_matches','super_over_innings','super_over_figures','super_over_sources']]=evidence
    table=table.drop(columns='super_over_apps')
    if role=='bowlers':
        ids=pd.read_csv(OUT/'final/bowlers_bounce_score.csv').pid
        g=player_matches(ids)
        ranks=scores(g).score_10.rank(ascending=False)
        assert ranks.loc[table.index].eq(table.final_rank).all()
        g['appearances']=1
        pivots={col:g.pivot(index='match_id',columns='pid',values=col).fillna(0) for col in ['appearances','adj','svb','nb','sv','n']}
        panel=pivots['adj']
        count=np.random.default_rng(20261118).multinomial(len(panel),np.full(len(panel),1/len(panel)),size=1000)
        totals={col:count@p.to_numpy() for col,p in pivots.items()}
        def safe(a,b):
            return np.divide(a,b,out=np.full(a.shape,np.nan),where=b>0)
        def z(v):
            return np.nan_to_num(((v-np.nanmean(v,axis=1,keepdims=True))/np.nanstd(v,axis=1,keepdims=True,ddof=1)).clip(-3,3))
        sims=.9*z(safe(totals['adj'],totals['appearances']))+.1*z(safe(totals['svb'],totals['nb'])-safe(totals['sv'],totals['n']))
        ranksim=pd.DataFrame(sims,columns=panel.columns).rank(axis=1,ascending=False)
        table['final_rank_p05']=ranksim.quantile(.05)
        table['final_rank_p95']=ranksim.quantile(.95)
        table['final_top10_pct']=100*(ranksim<=10).mean()
        table['final_top40_pct']=100*(ranksim<=40).mean()
    table.rename(columns={'rank':'F_rank','rank_range_90':'F_rank_range_90','top10_in_resamples_%':'F_top10_in_resamples_pct'}).to_csv(dest/f'{role}_shortlist.csv')
