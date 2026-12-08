"""Module 14: PAPER-only read-only account checks and initial MVO order preview.
No order submission, cancellation, reset, or live brokerage endpoints exist here.
Initial funding is capped at $100,000 of available cash; no leverage or shorts.
Existing positions/open orders block initial deployment. Later rebalancing needs
an explicit managed-position ledger and fresh execution-time validation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import math
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from .portfolio import PortfolioConfig, validate_selection, estimate_risk, optimize_portfolio

PAPER = 'https://paper-api.alpaca.markets'
PATHS = frozenset({'/v2/account','/v2/positions','/v2/orders','/v2/clock','/v2/assets'})
MODEL = 'Mean_Variance'
MAX_INITIAL_CAPITAL = 100_000.0
PRICE_BUFFER = .01
CFG = PortfolioConfig(liquid_count=15, illiquid_count=5, liquid_allocation=.75)


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paper_session():
    key, secret = os.getenv('ALPACA_API_KEY'), os.getenv('ALPACA_SECRET_KEY')
    require(key and secret, 'Set PAPER credentials through environment, never in source')
    s = requests.Session()
    s.headers.update({'APCA-API-KEY-ID': key, 'APCA-API-SECRET-KEY': secret})
    return s


def paper_get(s, path, params=None):
    require(path in PATHS, 'Only explicitly allowed PAPER GET paths')
    r = s.get(PAPER + path, params=params, timeout=60, allow_redirects=False)
    if r.status_code != 200:
        # Avoid response bodies or headers containing account identifiers/secrets.
        raise RuntimeError(f'Paper API GET {path} returned HTTP {r.status_code}')
    return r.json()


def read_account(s):
    account = paper_get(s, '/v2/account')
    positions = paper_get(s, '/v2/positions')
    orders = paper_get(s, '/v2/orders', {'status':'open','limit':500})
    clock = paper_get(s, '/v2/clock')
    assets = paper_get(s, '/v2/assets', {'status':'active','asset_class':'us_equity'})
    require(isinstance(account, dict) and isinstance(clock, dict), 'Malformed account/clock')
    require(all(isinstance(x,list) for x in (positions,orders,assets)), 'Malformed API response')
    return account,positions,orders,clock,assets


def account_budget(account, positions, orders, cap=MAX_INITIAL_CAPITAL):
    require(0 < cap <= MAX_INITIAL_CAPITAL and np.isfinite(cap), 'Initial capital cap must be <= $100,000')
    require(account.get('status')=='ACTIVE', 'Paper account is not ACTIVE')
    require(account.get('trading_blocked') is False and account.get('account_blocked') is False,
            'Account blocked or status unavailable')
    require(account.get('trade_suspended_by_user',False) is False, 'Trading suspended by user')
    require(account.get('currency')=='USD', 'USD account required')
    require(not positions, 'Initial preview requires empty dedicated paper account; existing positions will not be touched')
    require(not orders, 'Open orders exist; no plan generated until reviewed')
    values = {k:float(account[k]) for k in ('cash','equity','buying_power')}
    require(all(np.isfinite(v) and v>0 for v in values.values()), 'Invalid/nonpositive account balance')
    # Buying power is a further restriction, never an excuse to use margin.
    budget=min(cap,*values.values())
    require(budget>=1000,'Available unlevered paper capital below $1,000')
    return budget, values


def read_signal(directory):
    p=Path(directory)
    meta=json.loads((p/'completion.json').read_text())
    require(meta.get('status')=='live_signal_complete' and meta.get('mode')=='read_only'
            and meta.get('strategy')=='Momentum_Filter' and meta.get('smoke') is False
            and meta.get('feed')=='sip' and meta.get('orders_submitted')==0
            and meta.get('calendar_sessions')==121 and meta.get('selected_count')==20,
            'Not a completed full SIP signal')
    signal=pd.Timestamp(meta['signal_date']); nxt=pd.Timestamp(meta['next_session'])
    require(signal<nxt,'Invalid signal/next-session date')
    t=pd.read_csv(p/'signal_targets.csv',dtype={'symbol':str,'id':str})
    tails=validate_selection(t,CFG)
    require(t.id.notna().all() and t.id.is_unique and t.id.str.len().gt(0).all(),'Missing/duplicate asset IDs')
    require(pd.to_datetime(t.signal_date).eq(signal).all() and pd.to_datetime(t.next_session).eq(nxt).all(),'Target date mismatch')
    sat=t[t['tail'].eq('illiquid')]
    require(sat.percentile.between(.8,.95).all() and sat.momentum60.gt(0).all(),'Invalid satellite')
    require(np.isfinite(t[['raw_close','adv20','target_weight']].to_numpy()).all() and t.raw_close.ge(5).all()
            and t.adv20.ge(5_000_000).all() and np.allclose(t.target_weight,.05),'Invalid target inputs')
    returns=pd.read_csv(p/'selected_returns.csv',index_col=0,parse_dates=True)
    require(returns.shape==(60,20) and set(returns.columns)==set(tails.index)
            and returns.index[-1]==signal and np.isfinite(returns.to_numpy()).all(),'Invalid risk history')
    cov,mu,shrink=estimate_risk(returns,tails,CFG)
    stored_cov=pd.read_csv(p/'selected_covariance.csv',index_col=0).reindex(index=tails.index,columns=tails.index)
    stored_mu=pd.read_csv(p/'selected_expected_returns.csv',index_col=0)['annual_mean'].reindex(tails.index)
    np.testing.assert_allclose(cov,stored_cov,atol=1e-9,rtol=1e-7)
    np.testing.assert_allclose(mu,stored_mu,atol=1e-9,rtol=1e-7)
    return meta,t,cov,mu,shrink


def verify_freshness(meta, clock):
    now=pd.Timestamp(clock['timestamp'])
    opening=pd.Timestamp(meta['next_open'])
    next_open=pd.Timestamp(clock['next_open'])
    snapshot=pd.Timestamp(meta['snapshot_utc'])
    require(all(x.tzinfo is not None for x in (now,opening,next_open,snapshot)),'Clock timestamps must be timezone-aware')
    require(snapshot<=now<opening and clock.get('is_open') is False and next_open==opening,
            'Signal is no longer for the next unopened session; refresh live_data before planning')
    require(opening.tz_convert('America/New_York').date()==pd.Timestamp(meta['next_session']).date(),'Signal session mismatch')


def verify_assets(targets, assets):
    lookup={}
    for a in assets:
        sym=a.get('symbol')
        if sym in set(targets.symbol):
            require(sym not in lookup,'Duplicate broker symbol')
            lookup[sym]=a
    for row in targets.itertuples():
        a=lookup.get(row.symbol,{})
        require(a.get('id')==row.id and a.get('status')=='active' and a.get('tradable') is True
                and a.get('class')=='us_equity',f'Asset identity/tradability changed: {row.symbol}')


def round_plan(targets,weights,budget):
    """Preview integer shares with conservative 1% price buffer (not an order)."""
    d=targets[['symbol','tail','raw_close','adv20']].copy()
    d['target_weight']=d.symbol.map(weights)
    require(np.isfinite(d.target_weight).all() and d.target_weight.ge(-1e-8).all(),'Invalid optimized weights')
    require(d.target_weight.sum()<=1+1e-6 and d.target_weight.le(CFG.max_weight+1e-6).all(),'Invalid optimized exposure')
    d['target_weight']=d.target_weight.clip(lower=0)
    d['target_dollars']=budget*d.target_weight
    d['buffered_price']=np.ceil(d.raw_close*(1+PRICE_BUFFER)*100)/100
    d['proposed_qty']=np.floor(d.target_dollars/d.buffered_price).astype('int64')
    d['side']='buy'
    d['reference_notional']=d.proposed_qty*d.raw_close
    d['buffered_notional']=d.proposed_qty*d.buffered_price
    d['estimated_fee']=d.buffered_notional*CFG.fee_rate
    d['planned_reference_weight']=d.reference_notional/budget
    d['buffered_adv_fraction']=d.buffered_notional/d.adv20
    d['buffered_weight']=d.buffered_notional/budget
    reserved=float((d.buffered_notional+d.estimated_fee).sum())
    require(reserved<=budget+1e-6,'Plan exceeds cash budget')
    require(d.proposed_qty.ge(0).all() and d.buffered_adv_fraction.le(CFG.max_trade_adv+1e-9).all()
            and d.buffered_adv_fraction.le(CFG.max_position_adv+1e-9).all()
            and d.buffered_weight.le(CFG.max_weight+1e-6).all(),'Plan violates position/trade constraints')
    require(d.proposed_qty.gt(0).any(),'No executable whole-share quantities')
    return d, reserved


def build(signal_dir,out,cap=MAX_INITIAL_CAPITAL):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    require(not (out/'completion.json').exists(),'Use a fresh output directory')
    meta,t,cov,mu,shrink=read_signal(signal_dir)
    with paper_session() as s:
        account,positions,orders,clock,assets=read_account(s)
    budget,balances=account_budget(account,positions,orders,cap)
    verify_freshness(meta,clock)
    verify_assets(t,assets)
    adv=t.set_index('symbol').adv20
    allocation=optimize_portfolio(t,cov,mu,pd.Series(dtype=float),adv,budget,MODEL,CFG)
    require(allocation.accepted, f'Optimizer rejected: {allocation.status} {allocation.reason}')
    plan,reserved=round_plan(t,allocation.weights,budget)
    # Account IDs, credentials, raw broker payloads are intentionally omitted.
    checks={'paper_endpoint_only':True,'read_only':True,'empty_account':not positions,
            'no_open_orders':not orders,'fresh_signal':True,'asset_id_verified':True,
            'cash_only_budget':budget<=balances['cash'] and budget<=balances['equity'],
            'mvo_accepted':bool(allocation.accepted),'20_target_rows':len(plan)==20,
            'long_only_integer_qty':bool(plan.proposed_qty.ge(0).all()),
            'cash_budget':reserved<=budget+1e-6,'trade_cap':bool(plan.buffered_adv_fraction.le(.01+1e-9).all()),
            'position_cap':bool(plan.buffered_weight.le(.075+1e-6).all() and plan.buffered_adv_fraction.le(.05+1e-9).all())}
    require(all(checks.values()),'Validation failure')
    plan.to_csv(out/'order_preview.csv',index=False)
    alloc=pd.DataFrame([{'model':MODEL,'status':allocation.status,'solver':allocation.solver,**allocation.diagnostics}])
    alloc.to_csv(out/'allocation_summary.csv',index=False)
    # Use only strategy budget in export, not account-wide balance or account identifier.
    result=dict(status='paper_preview_complete',mode='paper_read_only',endpoint=PAPER,
                strategy='Momentum_Filter',model=MODEL,signal_date=meta['signal_date'],next_session=meta['next_session'],
                next_open=meta['next_open'],broker_timestamp=clock['timestamp'],initial_budget=budget,
                buffered_cash_required=reserved,estimated_remaining_budget=budget-reserved,
                proposed_orders=int(plan.proposed_qty.gt(0).sum()),orders_submitted=0,
                solver=allocation.solver,allocation_mode=allocation.diagnostics['allocation_mode'],
                covariance_shrinkage=shrink,signal_sha256=sha(Path(signal_dir)/'signal_targets.csv'),
                checks={k:bool(v) for k,v in checks.items()},
                limitations=['Read-only preview; no POST or order mutation.','Only empty dedicated paper accounts supported here.',
                             'Whole-share quantities and 1% buffered reference prices can differ from theoretical weights.',
                             'Not a fill guarantee; next-session fresh prices, state, authorization and execution checks required.',
                             'The 10-session scheduler and managed-holdings exits belong to the next module.'])
    (out/'completion.json').write_text(json.dumps(result,indent=2))
    print(plan[['symbol','tail','target_weight','raw_close','proposed_qty','buffered_notional']].round(6).to_string(index=False))
    print('\nALLOCATION\n'+alloc.round(6).to_string(index=False))
    print('\n'+json.dumps(result,indent=2))
    print(f"Passed: {sum(checks.values())}/{len(checks)}")
    return result


def self_test():
    from unittest.mock import Mock
    names=[f'L{i}' for i in range(15)]+[f'I{i}' for i in range(5)]
    t=pd.DataFrame({'symbol':names,'tail':['liquid']*15+['illiquid']*5,'id':names,'raw_close':np.linspace(10,700,20),'adv20':1e7})
    a=dict(status='ACTIVE',trading_blocked=False,account_blocked=False,currency='USD',cash='120000',equity='120000',buying_power='480000')
    budget,_=account_budget(a,[],[]); assert budget==100000
    budget2,_=account_budget({**a,'cash':'10000'},[],[]); assert budget2==10000
    for bad_positions,bad_orders in [([{'symbol':'X'}],[]),([], [{'id':'x'}])]:
        try: account_budget(a,bad_positions,bad_orders)
        except ValueError: pass
        else: raise AssertionError('Existing exposure not blocked')
    mock=Mock(); mock.get.return_value.status_code=200; mock.get.return_value.json.return_value={}
    paper_get(mock,'/v2/account'); assert mock.get.call_args.args[0]==PAPER+'/v2/account'
    assert mock.get.call_args.kwargs['allow_redirects'] is False
    try: paper_get(mock,'https://api.alpaca.markets/v2/orders')
    except ValueError: pass
    else: raise AssertionError('Unsafe destination accepted')
    assert mock.get.call_count==1
    opening='2026-12-08T09:30:00-05:00'
    meta={'next_open':opening,'next_session':'2026-12-08','snapshot_utc':'2026-12-08T03:21:00Z'}
    clock={'timestamp':'2026-12-08T03:30:00Z','next_open':opening,'is_open':False}
    verify_freshness(meta,clock)
    try: verify_freshness(meta,{**clock,'timestamp':opening})
    except ValueError: pass
    else: raise AssertionError('Stale plan accepted')
    assets=[{'symbol':n,'id':n,'class':'us_equity','status':'active','tradable':True} for n in names]
    verify_assets(t,assets)
    try: verify_assets(t,assets[:-1])
    except ValueError: pass
    else: raise AssertionError('Unverified asset accepted')
    weights=pd.Series(.0499,index=names); d,reserved=round_plan(t,weights,budget)
    assert reserved<=budget and len(d)==20
    print('PAPER SAFETY SELF TEST PASSED (GET allowlist, cash cap, account/asset checks, freshness, whole shares)')
    try: import cvxpy
    except ImportError:
        print('CVXPY unavailable: integration test skipped; run in Colab')
        return
    rng=np.random.default_rng(42)
    returns=pd.DataFrame(rng.normal(.0003,.01,(60,20)),index=pd.bdate_range('2025-01-01',periods=60),columns=names)
    cov,mu,_=estimate_risk(returns,validate_selection(t,CFG),CFG)
    result=optimize_portfolio(t,cov,mu,pd.Series(dtype=float),t.set_index('symbol').adv20,budget,MODEL,CFG)
    assert result.accepted
    plan,reserved=round_plan(t,result.weights,budget)
    assert reserved<=budget
    print('PAPER MVO INTEGRATION SELF TEST PASSED')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true'); p.add_argument('--signal-dir',type=Path)
    p.add_argument('--out',type=Path); p.add_argument('--capital',type=float,default=MAX_INITIAL_CAPITAL)
    a=p.parse_args()
    if a.self_test: self_test(); return
    if a.signal_dir is None or a.out is None: p.error('--signal-dir and --out required')
    build(a.signal_dir,a.out,a.capital)

if __name__=='__main__': main()
