"""Read-only current signal builder for the paper-trading prototype.
Uses existing liquidity and selection V2 functions; no order/account mutation.
Current active/tradable universe differs from retrospective historical universe.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from .liquidity import compute_features, rank_features
from .stock_selection_v2 import baskets
from .portfolio import history_from_bars, validate_selection, PortfolioConfig, estimate_risk

PAPER='https://paper-api.alpaca.markets'
DATA='https://data.alpaca.markets'
EXCHANGES={'NYSE','NASDAQ','AMEX','ARCA','NYSEARCA','BATS','TXSE'}
NY='America/New_York'
BAR_COLS=['symbol','date','open','high','low','close','volume','vwap','trade_count']
PRIMARY='Momentum_Filter'
SIP_DELAY_MINUTES=20


def session():
    key,secret=os.getenv('ALPACA_API_KEY'),os.getenv('ALPACA_SECRET_KEY')
    if not key or not secret: raise RuntimeError('Set Alpaca PAPER key and secret in environment')
    s=requests.Session(); s.headers.update({'APCA-API-KEY-ID':key,'APCA-API-SECRET-KEY':secret}); return s


def get(s,url,params=None):
    # Fixed allowlist; no POST, DELETE, or configurable broker destination.
    if url not in {PAPER+'/v2/assets',PAPER+'/v2/calendar',DATA+'/v2/stocks/bars'}:
        raise ValueError('Unexpected endpoint')
    for i in range(6):
        try:
            r=s.get(url,params=params,timeout=90)
            if r.status_code in (429,500,502,503,504) and i<5:
                time.sleep(min(30,2**(i+1))); continue
            if r.status_code==403:
                try: message=str(r.json().get('message','Forbidden'))
                except (ValueError,AttributeError): message='Forbidden'
                for secret in (os.getenv('ALPACA_API_KEY'),os.getenv('ALPACA_SECRET_KEY')):
                    if secret: message=message.replace(secret,'[redacted]')
                raise RuntimeError(f'Alpaca 403 at {url}: {message[:500]}. Verify data entitlement and credentials; no IEX fallback.')
            r.raise_for_status(); return r.json()
        except (requests.Timeout,requests.ConnectionError):
            if i==5: raise
            time.sleep(min(30,2**(i+1)))
    raise RuntimeError('API retry limit')


def calendar_info(rows, now):
    d=pd.DataFrame(rows).sort_values('date').copy()
    if d.empty or d.date.duplicated().any(): raise ValueError('Invalid market calendar')
    d['date']=pd.to_datetime(d.date).dt.normalize()
    d['close_at']=pd.to_datetime(d.date.dt.strftime('%Y-%m-%d')+' '+d.close.astype(str)).dt.tz_localize(NY)
    d['open_at']=pd.to_datetime(d.date.dt.strftime('%Y-%m-%d')+' '+d.open.astype(str)).dt.tz_localize(NY)
    now=pd.Timestamp(now).tz_convert(NY)
    complete=d.loc[d.close_at+pd.Timedelta(minutes=30)<=now]
    if len(complete)<121: raise ValueError('Insufficient completed sessions')
    cal=pd.DatetimeIndex(complete.date.iloc[-121:],name='date')
    next_rows=d.loc[d.date>cal[-1]]
    if next_rows.empty: raise ValueError('Next session missing')
    nxt=next_rows.iloc[0]
    return cal,pd.Timestamp(nxt.date),nxt.open_at,now


def screen_assets(rows):
    d=pd.DataFrame(rows)
    req={'symbol','id','exchange','class','status','tradable','name'}
    if not req.issubset(d): raise ValueError('Asset response missing fields')
    d=d.copy(); d['symbol']=d.symbol.fillna('').astype(str)
    d['reason']='eligible'
    def exclude(mask,why): d.loc[mask & d.reason.eq('eligible'),'reason']=why
    exclude(~d['class'].eq('us_equity')|~d.exchange.isin(EXCHANGES),'outside_exchange_or_class')
    exclude(~d.status.eq('active')|~d.tradable.eq(True),'not_active_tradable')
    exclude(d.symbol.eq('')|d.symbol.eq('SPY'),'empty_or_benchmark')
    exclude(d.symbol.duplicated(keep=False),'ambiguous_symbol')
    # Explicit prospective safety screen, not asserted identical to old snapshot.
    names=d.name.fillna('').astype(str)
    exclude(names.str.contains(r'\b(?:warrants?|rights?|preferred|preference|depositary shares|units)\b',case=False,regex=True),'instrument_name_screen')
    return d.sort_values(['symbol','id']).reset_index(drop=True)


def sip_query_end(end,snapshot):
    """Freeze one safe historical cutoff for all raw/adjusted requests."""
    snapshot=pd.Timestamp(snapshot)
    if snapshot.tzinfo is None: raise ValueError('Snapshot must be timezone-aware')
    requested=pd.Timestamp(end).tz_localize(NY)-pd.Timedelta(seconds=1)
    return min(requested,snapshot.tz_convert(NY)-pd.Timedelta(minutes=SIP_DELAY_MINUTES))


def fetch(s,symbols,start,end,adjustment,query_end=None):
    if query_end is None: query_end=sip_query_end(end,pd.Timestamp.now(tz=NY))
    params=dict(symbols=','.join(symbols),timeframe='1Day',feed='sip',adjustment=adjustment,asof='-',limit=10000,
                start=pd.Timestamp(start).tz_localize(NY).isoformat(),end=pd.Timestamp(query_end).isoformat())
    rows=[]; seen=set()
    while True:
        payload=get(s,DATA+'/v2/stocks/bars',params)
        for sym,bars in (payload.get('bars') or {}).items():
            if sym not in symbols: raise ValueError('Unexpected returned symbol')
            for b in bars: rows.append([sym,b['t'],b['o'],b['h'],b['l'],b['c'],b['v'],b.get('vw'),b.get('n')])
        token=payload.get('next_page_token')
        if not token: break
        if token in seen: raise ValueError('Repeated pagination token')
        seen.add(token); params['page_token']=token
    f=pd.DataFrame(rows,columns=BAR_COLS)
    f['date']=pd.to_datetime(f.date,utc=True).dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    f=f.loc[f.date.ge(start)&f.date.lt(end)].copy()
    if f.duplicated(['symbol','date']).any(): raise ValueError('Duplicate bars')
    return f


def merge_bars(adj,raw,cal):
    b=adj.merge(raw.rename(columns={x:'raw_'+x for x in BAR_COLS[2:]}),on=['symbol','date'],how='outer',validate='one_to_one',indicator=True)
    b=b.loc[b.date.isin(cal)].copy()
    for c in BAR_COLS[2:]+['raw_'+x for x in BAR_COLS[2:]]: b[c]=pd.to_numeric(b[c],errors='coerce')
    raw_vwap=b.raw_vwap.where(np.isfinite(b.raw_vwap)&b.raw_vwap.gt(0),b.raw_close)
    b['dollar_volume']=raw_vwap*b.raw_volume
    valid=b['_merge'].eq('both')
    for c in ['open','high','low','close','raw_open','raw_high','raw_low','raw_close','raw_volume','dollar_volume']:
        valid &= np.isfinite(b[c])&b[c].gt(0)
    b['valid_bar']=valid
    return b.drop(columns='_merge').sort_values(['symbol','date']).reset_index(drop=True)


def signal_features(b,cal):
    # Reuse the original liquidity implementation, including strict warmup.
    f=compute_features(b,cal)
    if f.empty: return f
    f=f.loc[f.date.eq(cal[-1])].copy()
    if f.empty: return f
    p=b.pivot(index='date',columns='symbol',values='close').reindex(cal)
    f['momentum60']=f.symbol.map(p.iloc[-1]/p.iloc[-61]-1)
    return f


def identity_flags(b):
    # Prospective conservative safeguard: flag discontinuities in BOTH series.
    # Not a definitive corporate action classifier or the old segmentation engine.
    d=b.sort_values(['symbol','date']).copy()
    adj=d.open/d.groupby('symbol').close.shift(1)
    raw=d.raw_open/d.groupby('symbol').raw_close.shift(1)
    mask=((adj>=10)&(raw>=10))|((adj<=.1)&(raw<=.1))
    return d.loc[mask,['symbol','date','open','close','raw_open','raw_close']].assign(adjusted_open_ratio=adj[mask],raw_open_ratio=raw[mask])


def build(out,smoke=False,batch_size=100):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if (out/'completion.json').exists(): raise FileExistsError('Use a fresh output directory')
    if not 1<=batch_size<=100: raise ValueError('batch size 1..100')
    now=pd.Timestamp.now(tz=NY); today=now.date()
    with session() as s:
        rows=get(s,PAPER+'/v2/calendar',{'start':str(today-pd.Timedelta(days=300)),'end':str(today+pd.Timedelta(days=14))})
        cal,nxt,next_open,snapshot=calendar_info(rows,now)
        raw_assets=get(s,PAPER+'/v2/assets',{'status':'active','asset_class':'us_equity'})
        assets=screen_assets(raw_assets)
        assets.to_csv(out/'asset_screen.csv',index=False)
        eligible=assets.loc[assets.reason.eq('eligible'),'symbol'].tolist()
        if not eligible: raise ValueError('No current tradable universe')
        if smoke:
            sample=['AAPL','MSFT','NVDA','MU','SPY','QQQ','AMZN','META','RYAM','SD']
            symbols=sorted(set(eligible)&set(sample))
            if not symbols: raise ValueError('Smoke symbols unavailable')
        else: symbols=eligible
        symbols=sorted(set(symbols)|{'SPY'})
        print(f'Signal {cal[-1].date()} | next session {nxt.date()} | {len(symbols)} symbols | smoke={smoke}',flush=True)
        (out/'calendar.csv').write_text(pd.DataFrame({'date':cal}).to_csv(index=False))
        start,end=cal[0],cal[-1]+pd.Timedelta(days=1)
        query_end=sip_query_end(end,snapshot)
        close_row=next(row for row in rows if str(row['date'])==str(cal[-1].date()))
        signal_close=pd.Timestamp(f"{cal[-1].date()} {close_row['close']}",tz=NY)
        if query_end<signal_close: raise ValueError('SIP cutoff precedes signal close')
        print(f'SIP request end: {query_end.isoformat()} | snapshot: {snapshot.isoformat()}',flush=True)
        frames=[]; features=[]; coverage=[]; flags=[]
        for i in range(0,len(symbols),batch_size):
            batch=symbols[i:i+batch_size]
            b=merge_bars(fetch(s,batch,start,end,'all',query_end),fetch(s,batch,start,end,'raw',query_end),cal)
            fl=identity_flags(b); flags.append(fl)
            f=signal_features(b,cal)
            if not f.empty: features.append(f)
            frames.append(b)
            valid=b.loc[b.valid_bar].groupby('symbol').size(); last=b.loc[b.valid_bar&b.date.eq(cal[-1]),'symbol']
            counts=b.groupby('symbol').size()
            coverage.extend({'symbol':x,'bars':int(counts.get(x,0)),'valid_bars':int(valid.get(x,0)),'has_signal_bar':x in set(last)} for x in batch)
            print(f'Processed {min(i+batch_size,len(symbols))}/{len(symbols)}',flush=True)
    bars=pd.concat(frames,ignore_index=True); audit=pd.concat(flags,ignore_index=True)
    spy=bars.loc[bars.symbol.eq('SPY')&bars.valid_bar]
    if not pd.DatetimeIndex(spy.date.sort_values()).equals(cal): raise ValueError('SPY missing completed sessions')
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    audit.to_csv(out/'identity_flags.csv',index=False)
    if not features: raise ValueError('No eligible features')
    f=pd.concat(features,ignore_index=True)
    # Flagged securities excluded before cross-sectional ranking; no future data.
    f=f.loc[~f.symbol.isin(audit.symbol)].copy()
    if f.empty: raise ValueError('No eligible securities after identity screen')
    ranked=rank_features(f)
    ranked.to_csv(out/'latest_ranked_features.csv',index=False)
    bars.to_parquet(out/'recent_bars.parquet',index=False,compression='zstd')
    selected=pd.DataFrame(); status='smoke_complete' if smoke else 'cash_insufficient_candidates'
    if not smoke:
        selected=baskets(ranked)[PRIMARY].copy()
        if not selected.empty:
            cfg=PortfolioConfig(liquid_count=15,illiquid_count=5,liquid_allocation=.75)
            tails=validate_selection(selected,cfg)
            returns,adv=history_from_bars(bars,cal,tails.index,cal[-1],cfg.risk_window)
            np.testing.assert_allclose(adv.reindex(tails.index),selected.set_index('symbol').adv20.reindex(tails.index),rtol=1e-8,atol=.01)
            cov,mu,shrink=estimate_risk(returns,tails,cfg)
            returns.to_csv(out/'selected_returns.csv'); cov.to_csv(out/'selected_covariance.csv'); mu.rename('annual_mean').to_csv(out/'selected_expected_returns.csv')
            selected=selected.merge(assets[['symbol','id','exchange']],on='symbol',how='left',validate='one_to_one')
            selected['signal_date']=cal[-1]; selected['next_session']=nxt
            assert len(selected)==20 and selected.id.notna().all()
            assert selected.loc[selected['tail'].eq('illiquid'),'momentum60'].gt(0).all()
            assert selected.loc[selected['tail'].eq('illiquid'),'percentile'].between(.80,.95).all()
            assert np.isclose(selected.target_weight.sum(),1)
            status='live_signal_complete'
            print(selected[['symbol','tail','percentile','momentum60','raw_close','adv20']].to_string(index=False),flush=True)
    selected.to_csv(out/'signal_targets.csv',index=False)
    metadata=dict(status=status,mode='read_only',strategy=PRIMARY,smoke=bool(smoke),snapshot_utc=snapshot.tz_convert('UTC').isoformat(),signal_date=str(cal[-1].date()),next_session=str(nxt.date()),next_open=next_open.isoformat(),signal_is_for_future_session=bool(snapshot<next_open),calendar_sessions=len(cal),requested_symbols=len(symbols),eligible_symbols=len(ranked),selected_count=len(selected),identity_flagged_symbols=int(audit.symbol.nunique()),feed='sip',sip_request_end=query_end.isoformat(),sip_delay_minutes=SIP_DELAY_MINUTES,adjustment='all plus raw',orders_submitted=0,limitations=['Current active/tradable universe and prospective instrument/identity safety screens differ from historical universe.','Daily signal preview only: not the 10-session rebalance scheduler or an executable order.','Missing bars not forward-filled; full universe rank after all batches.','No verified point-in-time security master or corporate action payout reconstruction.'])
    (out/'completion.json').write_text(json.dumps(metadata,indent=2)); print(json.dumps(metadata,indent=2),flush=True)
    return metadata


def self_test():
    from unittest.mock import patch
    snapshot=pd.Timestamp('2026-12-07 22:20:00',tz=NY)
    end=pd.Timestamp('2026-12-08')
    cutoff=sip_query_end(end,snapshot)
    assert cutoff==pd.Timestamp('2026-12-07 22:00:00',tz=NY)
    assert sip_query_end(end,pd.Timestamp('2026-12-08 09:00',tz=NY))==pd.Timestamp('2026-12-07 23:59:59',tz=NY)
    with patch(__name__+'.get',return_value={'bars':{}}) as fake:
        for adjustment in ('all','raw'):
            fetch(None,['SPY'],pd.Timestamp('2026-06-16'),end,adjustment,cutoff)
        for call in fake.call_args_list:
            params=call.args[2]
            assert params['feed']=='sip' and pd.Timestamp(params['end'])==cutoff
    print('SIP CUTOFF SELF TEST PASSED (fixed delayed end, prior-day end, raw/adjusted consistency)',flush=True)
    cal=pd.bdate_range('2025-01-01',periods=122)
    rows=[{'date':str(x.date()),'open':'09:30','close':'16:00'} for x in cal]
    c,n,op,now=calendar_info(rows,pd.Timestamp(str(cal[-1].date())+' 10:00',tz=NY))
    assert len(c)==121 and c[-1]==cal[-2] and n==cal[-1]
    a=[dict(symbol=x,id=x,exchange='NASDAQ',**{'class':'us_equity'},status='active',tradable=True,name=name) for x,name in [('A','Common Stock'),('B','Warrants')]]
    assert screen_assets(a).set_index('symbol').loc['B','reason']=='instrument_name_screen'
    rng=np.random.default_rng(3); rows=[]
    for j in range(150):
        p=20*np.cumprod(1+np.abs(rng.normal(.0003,.001+j*.00002,121)))
        for date,price in zip(c,p): rows.append([f'S{j:03}',date,price,price,price,price,1e6,price,100])
    adj=pd.DataFrame(rows,columns=BAR_COLS); b=merge_bars(adj,adj,c)
    f=signal_features(b,c); ranked=rank_features(f); selected=baskets(ranked)[PRIMARY]
    cfg=PortfolioConfig(liquid_count=15,illiquid_count=5,liquid_allocation=.75)
    tails=validate_selection(selected,cfg)
    r,adv=history_from_bars(b,c,tails.index,c[-1]); assert r.shape==(60,20)
    np.testing.assert_allclose(adv,selected.set_index('symbol').adv20.reindex(adv.index))
    assert identity_flags(b).empty and len(selected)==20
    b2=b.loc[~((b.symbol=='S000')&(b.date==c[-2]))]; assert 'S000' not in set(signal_features(b2,c).symbol)
    print('LIVE DATA SELF TEST PASSED (calendar, screening, warmup, ranking, 15/5, risk history)',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path); p.add_argument('--smoke',action='store_true'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); return
    if a.out is None: p.error('--out is required')
    build(a.out,a.smoke)

if __name__=='__main__': main()
