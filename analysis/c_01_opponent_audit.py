"""Independent reconstruction and schedule sensitivity. All input/output stays in the pack."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.model_selection import GroupKFold
from common import OUT, load
import p6_06_opponent as original

DEST=OUT/'codex'
DEST.mkdir(exist_ok=True)
KEY=['match_id','innings','innings_ball_num']
FULL=set('Afghanistan|Australia|Bangladesh|England|India|Ireland|New Zealand|Pakistan|South Africa|Sri Lanka|West Indies|Zimbabwe'.split('|'))

def balls():
    s=pd.read_csv(OUT/'phase2/match_state.csv',low_memory=False)
    w=pd.read_csv(OUT/'phase3/pressure_weights.csv').drop(columns=['striker_id','bowler_id'])
    v=pd.read_csv(OUT/'phase3/wp_leverage.csv',usecols=KEY+['wpa'])
    s=s.merge(w,on=KEY,validate='1:1').merge(v,on=KEY,how='left',validate='1:1')
    s=s[s.usable & ~s.no_result & s.innings.isin([1,2])].copy()
    assert s.wpa.notna().all() and s.state_ok.all()
    teams=load('teams').drop_duplicates('team_id').set_index('team_id').team_name
    for role in ['batting','bowling']:
        s[role]=s[role+'_team_id'].map(teams)
    return s

class Sample:
    def __init__(self,d,role):
        bat=role=='batters'
        side='bat' if bat else 'bowl'
        self.d=d=d[d['use_'+side] & (d.faced if bat else True)].copy().reset_index(drop=True)
        d['pid']=d.striker_id if bat else d.bowler_id
        d['opp']=d.bowler_id if bat else d.striker_id
        d['team']=d.bowling if bat else d.batting
        d['ownteam']=d.batting if bat else d.bowling
        ratio=(d['pw_'+side].clip(upper=15)/d.li.where(d.li>0)).fillna(1)
        self.y=(d.wpa*ratio*(100 if bat else -100)).to_numpy()
        self.own,self.ids=pd.factorize(d.pid,sort=True)
        self.opp,self.opp_ids=pd.factorize(d.opp,sort=True)
        self.team,self.team_ids=pd.factorize(d.team,sort=True)
        self.games=d[['pid','match_id','match_date']].drop_duplicates().sort_values(['pid','match_date','match_id']).reset_index(drop=True)
        self.game=pd.MultiIndex.from_frame(self.games[['pid','match_id']]).get_indexer(pd.MultiIndex.from_frame(d[['pid','match_id']]))
        main=pd.read_csv(OUT/f'phase5/main_{role}.csv').set_index('pid')
        av=pd.read_csv(OUT/'phase5/availability.csv')
        self.main=main.loc[~main.index.isin(av.loc[av['list'].eq('main_'+role)&av.exclude.notna(),'pid'])]
        self.all=np.ones(len(d),dtype=bool)

    def score(self,mask,team=False,penalties=(300,300),return_fit=False):
        x=self.own[mask]
        z=(self.team if team else self.opp)[mask]
        nx=len(self.ids)
        nz=len(self.team_ids if team else self.opp_ids)
        y=self.y[mask]
        a,b,c=fit(x,z,y,nx,nz,*penalties)
        if return_fit:
            return a,b,c
        count=np.bincount(x,minlength=nx)
        match_count=np.bincount(self.ids.get_indexer(self.games.pid.to_numpy()[np.unique(self.game[mask])]),minlength=nx)
        den=np.where(match_count,match_count,np.nan)
        f=np.bincount(x,weights=y,minlength=nx)/den
        offset=-np.bincount(x,weights=b[z],minlength=nx)/den
        return pd.DataFrame({'F':f,'adjusted':f+offset,'centered':f+offset+b[z].mean()*count/den,
                             'strength':offset,'matches':match_count,'balls':count},index=self.ids).reindex(self.main.index)

def fit(x,z,y,nx,nz,alpha,beta):
    """Normal equations for the two one-hot blocks with an unpenalised intercept."""
    cross=sparse.coo_matrix((np.ones(len(y)),(x,z)),shape=(nx,nz)).tocsr()
    n=np.r_[np.bincount(x,minlength=nx),np.bincount(z,minlength=nz)]
    diagonal=n+np.r_[np.full(nx,alpha),np.full(nz,beta)]
    def multiply(v):
        return diagonal*v+np.r_[cross@v[nx:],cross.T@v[:nx]]-n*(n@v/len(y))
    rhs=np.r_[np.bincount(x,weights=y,minlength=nx),np.bincount(z,weights=y,minlength=nz)]-n*y.mean()
    operator=LinearOperator((len(n),len(n)),matvec=multiply)
    pre=LinearOperator(operator.shape,matvec=lambda v:v/diagonal)
    coef,status=cg(operator,rhs,M=pre,rtol=1e-9,atol=0)
    assert status==0
    return coef[:nx],coef[nx:],y.mean()-n@coef/len(y)

def zscore(s):
    return ((s-s.mean())/s.std()).clip(-3,3).fillna(0)

def run():
    s=balls()
    info=[]; cv=[]; cases=[]; networks=[]
    for role in ['batters','bowlers']:
        v=Sample(s,role); d=v.d
        t=v.score(v.all)
        ref=pd.read_csv(OUT/f'final/opponent_adjusted_{role}.csv',index_col=0).query('in_main')
        assert set(t.index)==set(ref.index)
        picks=pd.read_csv(OUT/f'final/{role}_pick_table.csv',index_col=0)
        original_cols=['F','adjusted','centered']
        t['name']=v.main.name
        F=t.F.copy()
        a,b,c=v.score(v.all,return_fit=True)
        print(role,'deliveries',len(d),'fixtures',d.match_id.nunique(),'own,opp ids',len(a),len(b),'main',len(t),'max F vs pick file',(F-picks.F).abs().max(),'adjusted vs 3dp source',(t.adjusted-ref.F_opp_adjusted).abs().max(),'match differences',(t.matches.loc[picks.index]!=picks.matches).sum(),'intercept',c,'opp mean across IDs',b.mean(),'across balls',b[v.opp].mean())
        watch=pd.read_csv(OUT/f'final/watch_{role}.csv').query("group=='watch' and matches>=10")
        print('exported extra watch-only ids beyond filtered watch pool',len(set(pd.read_csv(OUT/f'final/opponent_adjusted_{role}.csv').query('~in_main').iloc[:,0])-set(watch.pid)))
        for own,opp in [(30,30),(100,100),(300,300),(1000,1000),(3000,3000),(1000,300),(300,1000)]:
            errs=[]
            for tr,te in GroupKFold(5).split(v.y,groups=d.match_id):
                aa,bb,cc=fit(v.own[tr],v.opp[tr],v.y[tr],len(a),len(b),own,opp)
                errs.append(np.mean((v.y[te]-cc-aa[v.own[te]]-bb[v.opp[te]])**2))
            label=f'ridge_{own}_{opp}'
            t[label]=v.score(v.all,penalties=(own,opp)).adjusted
            cv.append([role,own,opp,np.mean(errs),*errs])
        t['team']=v.score(v.all,team=True).centered
        # Never fit opponents on the focal player's own balls: all eligible players, not just anecdotes.
        loo=[]
        for pid in t.index:
            target=d.pid.to_numpy()==pid
            _,op,_=v.score(~target,return_fit=True)
            loo.append(F[pid]-op[v.opp[target]].sum()/t.matches[pid])
        t['leave_player_out']=loo
        # If eligible, rank every policy against the adopted blend, across the full main pool.
        bounce=pd.read_csv(OUT/'final/bowlers_bounce_score.csv',index_col='pid').bounce if role=='bowlers' else None
        for col in original_cols+['team','leave_player_out']+[col for col in t if col.startswith('ridge_')]:
            sc=t[col] if bounce is None else .9*zscore(t[col])+.1*zscore(bounce.reindex(t.index))
            t['rank_'+col]=sc.rank(ascending=False)
            for k in [10,30,40]:
                base=set(t.index[t.rank_F<=k]); alt=set(t.index[t['rank_'+col]<=k])
                info.append([role,col,k,len(base&alt),' | '.join(t.name.loc[sorted(alt-base)]),' | '.join(t.name.loc[sorted(base-alt)])])
        assert (t.rank_F.loc[picks.index]==picks.final_rank).all()
        t.to_csv(DEST/f'{role}_scores.csv',index_label='pid')
        # Evidence links defined by role: opposing player has faced/bowled any usable ball in the IPL,
        # or represented a full member in a T20I, anywhere in this supplied period.
        ipl=set(d.loc[d.ctype=='IPL','opp'])
        fm=set(d.loc[(d.ctype=='T20I') & d.team.isin(FULL),'opp'])
        d['ipl_link']=d.opp.isin(ipl); d['fm_link']=d.opp.isin(fm)
        d['either']=d.ipl_link|d.fm_link
        d['full_team']=d.team.isin(FULL)
        adj=sparse.coo_matrix((np.ones(len(d)),(v.own,len(v.ids)+v.opp)),shape=(len(v.ids)+len(v.opp_ids),)*2)
        ncomp,cl=connected_components(adj,directed=False)
        print('graph components',ncomp,'largest node share',np.bincount(cl).max()/len(cl))
        for team,h in d[d.ctype=='T20I'].groupby('ownteam'):
            networks.append([role,team,len(h),h.match_id.nunique(),h.opp.nunique(),h.ipl_link.sum(),h.fm_link.sum(),h.either.sum(),h.full_team.sum()])
        if role=='bowlers':
            for pid in t.index[t.name.isin(['Ehsan Khan','Haider Ali','Sufiyan Muqeem','Junaid Siddique'])]:
                h=d[d.pid==pid]
                outside=d[(d.pid!=pid)&d.opp.isin(h.opp)].groupby('opp').size().reindex(h.opp,fill_value=0)
                cases.append([pid,t.name[pid],len(h),h.match_id.nunique(),h.opp.nunique(),h.ipl_link.sum(),h.fm_link.sum(),h.either.sum(),h.full_team.sum(),(outside<30).mean(),t.strength[pid],t.leave_player_out[pid]-F[pid],t.rank_F[pid],t.rank_adjusted[pid],t.rank_leave_player_out[pid]])
    for name,rows,cols in [('policies',info,'role variant k kept enter leave'),('cv',cv,'role own_alpha opponent_alpha mse fold1 fold2 fold3 fold4 fold5'),('connectivity',networks,'role team balls fixtures opponents IPL_link full_member_player_link union_link direct_full_member_team'),('cases',cases,'pid name balls matches opponents IPL_link FM_link either_link direct_FM_team share_opp_under30_other_balls strength leave_player_out_strength baseline_rank adjusted_rank leave_player_out_rank')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(DEST/f'{name}.csv',index=False)
if __name__=='__main__': run()
