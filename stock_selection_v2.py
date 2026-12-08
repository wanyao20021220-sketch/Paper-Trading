"""Additive selection V2: 15 liquid names + 5 names from illiquidity band.

Retains original selection directory, reuses its schedule and market identities.
Outputs a separate selection_v2 directory; no changes to raw data or old results.
Historical refinement is exploratory (the evaluation period was already seen).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

MODELS = ('Band_Only','Liquidity_Recovery','Momentum_Filter','Recovery_Momentum')
PRIMARY = 'Momentum_Filter'
CORE = 15
SATELLITE = 5
COLUMNS = ['date','symbol','score','liquid_rank','illiquid_rank','adv20','volatility60','raw_close','illiq20','illiq120']


def baskets(day):
    """All inputs known at signal close. Exact rules from exploratory test."""
    day = day.copy()
    if day.symbol.duplicated().any():
        raise ValueError('Duplicate symbol on signal date')
    day['percentile'] = (day.liquid_rank-1)/max(len(day)-1,1)
    day['recovery'] = 1-day.illiq20/day.illiq120.where(day.illiq120>0)
    core = day.sort_values(['liquid_rank','symbol']).head(CORE)
    pool = day.loc[day.percentile.between(.80,.95)&~day.symbol.isin(core.symbol)]
    rec = pool.loc[np.isfinite(pool.recovery)&pool.recovery.gt(0)]
    mom = pool.loc[pool.momentum60.gt(0)&np.isfinite(pool.momentum60)]
    both = rec.loc[rec.momentum60.gt(0)&np.isfinite(rec.momentum60)]
    def top(d,key):
        return d.sort_values([key,'symbol'],ascending=[False,True]).head(SATELLITE)
    sats = {'Band_Only':top(pool,'score'),'Liquidity_Recovery':top(rec,'recovery'),
            'Momentum_Filter':top(mom,'score'),'Recovery_Momentum':top(both,'recovery')}
    out={}
    for name,sat in sats.items():
        if len(core)!=CORE or len(sat)!=SATELLITE:
            # Identical to tested policy: entire basket targets cash if insufficient.
            result=day.iloc[:0].assign(tail='',target_weight=0.)
        else:
            result=pd.concat([core.assign(tail='liquid'),sat.assign(tail='illiquid')],ignore_index=True)
            result['target_weight']=1/(CORE+SATELLITE)
            if result.symbol.duplicated().any() or not np.isclose(result.target_weight.sum(),1):
                raise ValueError('Invalid basket')
        out[name]=result
    return out


def momentum_at_close(m, signal, symbols):
    k=m.calendar.get_loc(signal)
    ids=m.names.get_indexer(symbols)
    if (ids<0).any() or k<60:
        raise ValueError('Missing security history or insufficient calendar warmup')
    h=m.close[k-60:k+1,ids]
    good=m.valid[k-60:k+1,ids].all(axis=0)&np.isfinite(h).all(axis=0)&(h>0).all(axis=0)
    values=np.full(len(ids),np.nan)
    values[good]=h[-1,good]/h[0,good]-1
    return values


def build(data_dir, out=None):
    from .backtest import load_inputs
    data=Path(data_dir); out=Path(out or data/'selection_v2')
    orig=data/'selection'; liq=data/'liquidity'
    if out.resolve()==orig.resolve(): raise ValueError('Cannot overwrite baseline selection')
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Use empty output directory: {out}')
    out.mkdir(parents=True,exist_ok=True)
    m,_,_,sm=load_inputs(data,['Eligible_Universe_10D','Liquid_20_10D'])
    old_t=pd.read_parquet(orig/'targets.parquet')
    old_e=pd.read_csv(orig/'rebalance_schedule.csv',parse_dates=['signal_date','execution_date'])
    for c in ['signal_date','execution_date']: old_t[c]=pd.to_datetime(old_t[c])
    if set(MODELS)&set(old_e.strategy): raise ValueError('New names conflict with baseline')
    schedule=old_e.loc[old_e.strategy.eq('Liquid_20_10D')].sort_values('execution_date').set_index('signal_date')
    if schedule.empty or schedule.index.has_duplicates: raise ValueError('Invalid schedule')
    signals=set(schedule.index)
    previous={name:set() for name in MODELS}; new_t=[]; new_e=[]; seen=set()
    def process(signal,day):
        if signal in seen: raise ValueError('Duplicate signal date')
        seen.add(signal)
        execution=pd.Timestamp(schedule.loc[signal,'execution_date'])
        if m.calendar.get_loc(execution)!=m.calendar.get_loc(signal)+1: raise ValueError('Timing')
        if len(day): day=day.assign(momentum60=momentum_at_close(m,signal,day.symbol))
        else: day=day.assign(momentum60=pd.Series(dtype=float))
        for name,basket in baskets(day).items():
            names=set(basket.symbol); old=previous[name]
            new_e.append(dict(strategy=name,signal_date=signal,execution_date=execution,eligible_count=len(day),selected_count=len(basket),liquid_count=int(basket['tail'].eq('liquid').sum()),illiquid_count=int(basket['tail'].eq('illiquid').sum()),added=len(names-old),removed=len(old-names),retained=len(names&old),cash_target=float(basket.empty),status='cash_insufficient_candidates' if basket.empty else 'selected'))
            if not basket.empty: new_t.append(basket.drop(columns='date').assign(strategy=name,signal_date=signal,execution_date=execution))
            previous[name]=names
    partitions={int(p.stem.split('_')[-1]):p for p in (liq/'eligible_features').glob('year_*.parquet')}
    for year in sorted({x.year for x in signals}):
        if year not in partitions: raise FileNotFoundError(f'Missing year {year}')
        frame=pd.read_parquet(partitions[year],columns=COLUMNS)
        frame['date']=pd.to_datetime(frame.date)
        frame=frame.loc[frame.date.isin(signals)]
        groups={date:g for date,g in frame.groupby('date',sort=False)}
        for signal in sorted(x for x in signals if x.year==year):
            day=groups.get(signal,frame.iloc[:0])
            if len(day)!=int(schedule.loc[signal,'eligible_count']): raise ValueError(f'Incomplete eligible cross section: {signal}')
            process(signal,day)
        print(f'Processed {year}',flush=True)
    if seen!=signals or not new_t: raise ValueError('Incomplete generated signals')
    t=pd.concat(new_t,ignore_index=True); e=pd.DataFrame(new_e)
    validate(t,e)
    combined_t=pd.concat([old_t,t],ignore_index=True)
    combined_e=pd.concat([old_e,e],ignore_index=True).sort_values(['execution_date','strategy'])
    validate(combined_t,combined_e)
    combined_t.to_parquet(out/'targets.parquet',index=False,compression='zstd')
    combined_e.to_csv(out/'rebalance_schedule.csv',index=False)
    t.to_parquet(out/'refined_targets.parquet',index=False,compression='zstd')
    e.to_csv(out/'refined_schedule.csv',index=False)
    stats=combined_e.groupby('strategy').agg(rebalances=('strategy','size'),avg_selected=('selected_count','mean'),avg_added=('added','mean'),avg_removed=('removed','mean'),cash_events=('cash_target','sum'))
    stats.to_csv(out/'selection_summary.csv')
    meta={**sm,'status':'selection_complete','primary_strategy':PRIMARY,'baseline_primary_strategy':sm['primary_strategy'],'model_count':int(combined_e.strategy.nunique()),'target_rows':int(len(combined_t)),'rebalance_events':int(len(combined_e)), 'baseline_selection_sha256':hashlib.sha256((orig/'completion.json').read_bytes()).hexdigest(),'models':{**sm.get('models',{}), **{name:[name,CORE,SATELLITE,10,0] for name in MODELS}},'refinement_models':list(MODELS),'refinement_settings':{'core_count':CORE,'satellite_count':SATELLITE,'percentile_band':[.80,.95],'momentum_days':60,'momentum_threshold':0,'recovery_days':[20,120],'insufficient_candidates':'whole_basket_cash','frequency':'original Liquid_20_10D schedule'},'research_status':'post-baseline exploratory; not untouched OOS'}
    (out/'completion.json').write_text(json.dumps(meta,indent=2))
    print(stats.to_string(),flush=True)
    return m,t,e


def validate(t,e):
    keys=['strategy','execution_date']
    if t.duplicated(keys+['symbol']).any() or e.duplicated(keys).any(): raise ValueError('Duplicate target or schedule')
    counts=t.groupby(keys).size(); expected=e.set_index(keys).selected_count
    if not counts.index.isin(expected.index).all() or not counts.reindex(expected.index,fill_value=0).eq(expected).all(): raise ValueError('Selection count mismatch')
    if not t.groupby(keys).target_weight.sum().sub(1).abs().lt(1e-8).all(): raise ValueError('Invalid target weights')
    if not (e.signal_date<e.execution_date).all(): raise ValueError('Invalid timing')
    for name in MODELS:
        x=t.loc[t.strategy.eq(name)]
        if x.empty: continue
        counts=x.groupby(['execution_date','tail']).size().unstack(fill_value=0)
        if not (counts.liquid.eq(15)&counts.illiquid.eq(5)).all(): raise ValueError('Incorrect sleeve sizes')
        sat=x.loc[x['tail'].eq('illiquid')]
        if not sat.percentile.between(.80,.95).all(): raise ValueError('Band violation')
        if name in ('Momentum_Filter','Recovery_Momentum') and not sat.momentum60.gt(0).all(): raise ValueError('Momentum violation')
        if name in ('Liquidity_Recovery','Recovery_Momentum') and not sat.recovery.gt(0).all(): raise ValueError('Recovery violation')


def self_test():
    n=100
    d=pd.DataFrame({'symbol':[f'S{i:03d}' for i in range(n)],'liquid_rank':np.arange(1,n+1),'score':np.arange(1,n+1)/n,'illiq20':np.linspace(.1,.9,n),'illiq120':1.,'momentum60':np.where(np.arange(n)%2==0,.2,-.2)})
    b=baskets(d)
    for name,x in b.items():
        assert len(x)==20 and x.symbol.nunique()==20
        assert np.isclose(x.loc[x['tail'].eq('liquid'),'target_weight'].sum(),.75)
        assert np.isclose(x.loc[x['tail'].eq('illiquid'),'target_weight'].sum(),.25)
        assert x.loc[x['tail'].eq('illiquid'),'percentile'].between(.8,.95).all()
    assert b['Momentum_Filter'].loc[lambda x:x['tail'].eq('illiquid'),'momentum60'].gt(0).all()
    assert baskets(d.assign(momentum60=-.2))['Momentum_Filter'].empty
    print('SELECTION V2 SELF TEST PASSED',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path); p.add_argument('--out',type=Path); p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test: self_test(); return
    if a.data_dir is None: p.error('--data-dir is required')
    build(a.data_dir,a.out)

if __name__=='__main__': main()
