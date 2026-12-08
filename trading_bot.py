"""Paper-only scheduled rebalance controller (Module 15).
Default is GET-only preview. Explicit --submit-paper AND ENABLE_PAPER_TRADING=YES
are required for order creation. Persistent PRIVATE journal and one runner required.
Uses DAY limit orders, not the historical open-fill or intraday execution lab.
"""
from __future__ import annotations
import argparse, hashlib, json, os, math, tempfile
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
from . import paper_trading as pt
from .portfolio import optimize_portfolio, history_from_bars

PAPER='https://paper-api.alpaca.markets'
NY='America/New_York'
TERMINAL={'filled','canceled','expired','rejected'}
RISK_BUFFER=.01

def need(ok,msg):
    if not bool(ok): raise RuntimeError(msg)

def atomic(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(dir=path.parent,prefix='.paper-')
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(data,f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name): os.unlink(name)

@contextmanager
def lock(path):
    p=Path(str(path)+'.lock'); p.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    try: yield
    finally: os.close(fd); p.unlink(missing_ok=True)

def enabled():
    return os.getenv('ENABLE_PAPER_TRADING')=='YES' and os.getenv('PAPER_KILL_SWITCH','OFF')=='OFF'

def get(s,path,params=None,missing=False):
    need(path in {'/v2/calendar','/v2/orders:by_client_order_id'},'GET path forbidden')
    r=s.get(PAPER+path,params=params,timeout=30,allow_redirects=False)
    if missing and r.status_code==404: return None
    need(r.status_code==200,f'PAPER GET {path}: HTTP {r.status_code}')
    return r.json()

def account_tag(a):
    need(bool(a.get('id')),'Missing account identifier')
    return hashlib.sha256(str(a['id']).encode()).hexdigest()

def validate_account(a):
    need(a.get('status')=='ACTIVE' and a.get('currency')=='USD' and a.get('trading_blocked') is False and a.get('account_blocked') is False and a.get('trade_suspended_by_user',False) is False,'Blocked or invalid paper account')
    cash=float(a['cash']); bp=float(a['buying_power'])
    need(np.isfinite(cash) and np.isfinite(bp) and cash>=0 and bp>=0,'Invalid account funds')
    return min(cash,bp)

def position_map(positions):
    d={}
    for p in positions:
        q=float(p['qty']); sym=p['symbol']
        need(p.get('side')=='long' and np.isfinite(q) and q>0 and q.is_integer() and sym not in d,'Unexpected short, fractional or duplicate position')
        d[sym]={'qty':int(q),'id':str(p['asset_id'])}
    return d

def session_rows(s,start,end):
    rows=get(s,'/v2/calendar',{'start':str(start),'end':str(end)})
    need(isinstance(rows,list) and len(rows)>0,'Calendar missing')
    dates=sorted(str(x['date']) for x in rows)
    need(len(dates)==len(set(dates)),'Duplicate calendar date')
    return rows,dates

def due_session(s,last):
    start=pd.Timestamp(last); end=start+pd.Timedelta(days=45)
    _,dates=session_rows(s,start.date(),end.date())
    after=[d for d in dates if d>str(start.date())]
    need(len(after)>=10,'Ten following sessions not available')
    return after[9]

def time_gate(s,meta,clock):
    """Allow next-session queue or same regular session; never stale next-day queue."""
    now=pd.Timestamp(clock['timestamp']).tz_convert(NY)
    opening=pd.Timestamp(meta['next_open']).tz_convert(NY)
    day=str(opening.date()); sig=str(meta['signal_date'])
    rows,dates=session_rows(s,sig,day)
    need(len(dates)>=2 and dates[-2:]==[sig,day],'Signal is not immediately prior session')
    row=next(x for x in rows if str(x['date'])==day)
    close=pd.Timestamp(f"{day} {row['close']}",tz=NY)
    expected_open=pd.Timestamp(f"{day} {row['open']}",tz=NY)
    need(opening==expected_open,'Calendar/open mismatch')
    prior=next(x for x in rows if str(x['date'])==sig)
    prior_close=pd.Timestamp(f"{sig} {prior['close']}",tz=NY)
    need(prior_close+pd.Timedelta(minutes=30)<=pd.Timestamp(meta['snapshot_utc'])<=now,'Invalid signal snapshot time')
    if now<opening:
        need(clock.get('is_open') is False and pd.Timestamp(clock['next_open'])==opening,'Not the next session')
        # Queue DAY orders after the previous regular close, before next opening.
        return 'queued_for_next_session'
    if opening<=now<close-pd.Timedelta(minutes=5) and clock.get('is_open') is True:
        return 'regular_session'
    return 'expired'

def cid(tag,day,sym,side):
    return 'dtl-paper-'+day.replace('-','')+'-'+hashlib.sha256(f'{tag}|{day}|{sym}|{side}'.encode()).hexdigest()[:24]

def verify_position_assets(positions,assets):
    lookup={a['symbol']:a for a in assets}
    for sym,p in positions.items():
        a=lookup.get(sym,{})
        need(a.get('id')==p['id'] and a.get('tradable') is True and a.get('status')=='active' and a.get('class')=='us_equity',f'Cannot verify managed asset {sym}')

def make_plan(signal_dir,account,positions,orders,assets,state,cap):
    meta,t,cov,mu,_=pt.read_signal(signal_dir); pt.verify_assets(t,assets)
    cash_limit=validate_account(account)
    need(not orders,'Open orders exist; no new plan')
    tag=account_tag(account); p=position_map(positions)
    if state is None:
        budget,_=pt.account_budget(account,positions,orders,cap)
        cash=budget
    else:
        need(state['account_tag']==tag and p==state['positions'],'Account or managed holdings mismatch; stop')
        cash=float(state['cash']); need(0<=cash<=cash_limit+1e-5,'Managed cash exceeds broker cash; review')
        verify_position_assets(p,assets)
    marks=t.set_index('symbol').raw_close.astype(float); adv=t.set_index('symbol').adv20.astype(float)
    outside=sorted(set(p)-set(marks.index))
    if outside:
        # Use the same prior-close history and prior-20 ADV, even if an exit is no longer eligible.
        bars=pd.read_parquet(Path(signal_dir)/'recent_bars.parquet',filters=[('symbol','in',outside)])
        bars['date']=pd.to_datetime(bars.date); cal=pd.to_datetime(pd.read_csv(Path(signal_dir)/'calendar.csv').date)
        date=pd.Timestamp(meta['signal_date'])
        flags=pd.read_csv(Path(signal_dir)/'identity_flags.csv')
        need(not set(outside)&set(flags.symbol),'Managed exit has identity flag')
        last=bars.loc[bars.date.eq(date)&bars.valid_bar.eq(True)].set_index('symbol')
        need(last.index.is_unique and set(last.index)==set(outside),'Missing valid exit mark')
        _,av=history_from_bars(bars,cal,outside,date,pt.CFG.risk_window)
        marks=pd.concat([marks,last.raw_close.astype(float)]); adv=pd.concat([adv,av])
    need(np.isfinite(marks).all() and marks.gt(0).all() and np.isfinite(adv).all() and adv.gt(0).all(),'Invalid managed marks or ADV')
    nav=cash+sum(q['qty']*marks[s] for s,q in p.items()); need(nav>0,'Invalid managed NAV')
    prev=pd.Series({s:q['qty']*marks[s]/nav for s,q in p.items()},dtype=float)
    result=optimize_portfolio(t,cov,mu,prev,adv,nav,pt.MODEL,pt.CFG)
    need(result.accepted,'MVO rejected')
    all_assets={a['symbol']:a for a in assets}; day=meta['next_session']; plan=[]
    for sym,w in result.weights.items():
        price=float(marks[sym]); volume=float(adv[sym]); existing=p.get(sym,{}).get('qty',0)
        upper=math.ceil(price*(1+RISK_BUFFER)*100)/100; lower=math.floor(price*(1-RISK_BUFFER)*100)/100
        need(lower>0,'Invalid limit price')
        # Use buffered share sizing; no increasing a legacy position above limits.
        target=max(0,int(math.floor(max(0,float(w))*nav/upper)))
        if target==existing: continue
        side='buy' if target>existing else 'sell'; qty=abs(target-existing)
        qty=min(qty,int(math.floor(.01*volume/upper)))
        if side=='buy':
            qty=min(qty,max(0,int(math.floor(min(.075*nav,.05*volume)/upper))-existing))
        else: qty=min(qty,existing)
        if not qty: continue
        plan.append(dict(symbol=sym,asset_id=str(all_assets[sym]['id']),side=side,qty=int(qty),limit_price=round(upper if side=='buy' else lower,2),reference_price=price,adv20=volume,target_weight=float(w),client_order_id=cid(tag,day,sym,side),attempted=False,skipped=False))
    plan.sort(key=lambda x:(x['side']!='sell',x['symbol']))
    # Initial preview uses identical sizing to Module 14, with estimated fee reserve.
    if not p: need(sum(o['qty']*o['limit_price']*1.001 for o in plan)<=cash+1e-5,'Initial orders exceed budget')
    return dict(account_tag=tag,cash=cash,positions=p,last_session=None if state is None else state['last_session'],pending=dict(meta={k:meta[k] for k in ('signal_date','next_session','next_open','snapshot_utc')},signal_hash=pt.sha(Path(signal_dir)/'signal_targets.csv'),nav=float(nav),orders=plan,buys_sized=False),version=1)

def observe(s,o):
    r=get(s,'/v2/orders:by_client_order_id',{'client_order_id':o['client_order_id']},missing=True)
    if r is None: return None
    need(r.get('client_order_id')==o['client_order_id'] and r.get('symbol')==o['symbol'] and r.get('side')==o['side'] and float(r['qty'])==o['qty'] and str(r.get('asset_id'))==o['asset_id'] and r.get('type')=='limit' and r.get('time_in_force')=='day' and abs(float(r['limit_price'])-o['limit_price'])<1e-6,'Broker order differs from intent')
    need(r.get('status')!='replaced','Order replaced outside controller')
    q=float(r.get('filled_qty') or 0); price=float(r.get('filled_avg_price') or 0)
    need(np.isfinite(q) and q.is_integer() and 0<=q<=o['qty'] and np.isfinite(price) and (q==0 or price>0),'Invalid fill')
    if q: need(price<=o['limit_price']+1e-6 if o['side']=='buy' else price>=o['limit_price']-1e-6,'Fill outside limit')
    return dict(status=str(r['status']),filled_qty=int(q),filled_avg_price=price)

def reconcile(s,st):
    p={k:dict(v) for k,v in st['positions'].items()}; cash=float(st['cash'])
    for o in st['pending']['orders']:
        r=observe(s,o) if o['attempted'] else None
        need(not o['attempted'] or r is not None,'Uncertain prior submission: stop, check paper order by client ID; never blind retry')
        o['observed']=r
        if not r: continue
        q=r['filled_qty']; amount=q*r['filled_avg_price']
        if o['side']=='buy':
            cash-=amount*1.001; p[o['symbol']]={'qty':p.get(o['symbol'],{}).get('qty',0)+q,'id':o['asset_id']}
        else:
            cash+=amount*.999; need(p.get(o['symbol'],{}).get('qty',0)>=q,'Sell exceeds owned shares')
            p[o['symbol']]['qty']-=q
    p={k:v for k,v in p.items() if v['qty']>0}
    need(cash>=-1e-5,'Managed cash negative')
    return p,max(0,cash)

def done(o):
    return o['skipped'] or (o.get('observed') or {}).get('status') in TERMINAL

def post(s,o,submit):
    need(submit and enabled(),'Paper submission disabled')
    payload=dict(symbol=o['symbol'],qty=str(o['qty']),side=o['side'],type='limit',time_in_force='day',limit_price=f"{o['limit_price']:.2f}",extended_hours=False,client_order_id=o['client_order_id'])
    # No redirects, no retries, no real brokerage endpoint, no market orders.
    r=s.post(PAPER+'/v2/orders',json=payload,timeout=30,allow_redirects=False)
    need(r.status_code in (200,201),f'Paper order POST HTTP {r.status_code}; stop and reconcile client ID')
    need(r.json().get('client_order_id')==o['client_order_id'],'Unexpected broker response; stop and reconcile')

def drive(s,st,path,submit):
    pending=st['pending']; plan=pending['orders']; meta=pending['meta']
    account,positions,open_orders,clock,assets=pt.read_account(s)
    need(account_tag(account)==st['account_tag'],'Wrong paper account')
    available=validate_account(account); actual=position_map(positions)
    allowed={o['client_order_id'] for o in plan if o['attempted']}
    need(all(x.get('client_order_id') in allowed for x in open_orders),'Unmanaged open order; stop')
    expected,cash=reconcile(s,st)
    need(expected==actual,'Managed position/fill reconciliation mismatch; wait or review')
    phase=time_gate(s,meta,clock)
    if not submit:
        return {'status':'paper_pending_read_only','phase':phase,'orders':plan,'submitted_this_run':0}
    need(enabled(),'Paper submission disabled')
    if phase=='expired':
        for o in plan:
            if not o['attempted']: o['skipped']=True
    sells=[o for o in plan if o['side']=='sell']; buys=[o for o in plan if o['side']=='buy']
    count=0
    if phase!='expired':
        lookup={a['symbol']:a for a in assets}
        for o in plan:
            if o['skipped'] or o['attempted']: continue
            a=lookup.get(o['symbol'],{})
            need(a.get('id')==o['asset_id'] and a.get('tradable') is True and a.get('status')=='active' and a.get('class')=='us_equity','Order asset no longer verified')
        if all(done(o) for o in sells) and not pending['buys_sized']:
            # Size purchases only after sales have reached terminal status. No margin.
            remaining=min(cash,available)
            for o in buys:
                need(not o['attempted'],'Unexpected buy before cash sizing')
                o['qty']=min(o['qty'],int(math.floor(remaining/(o['limit_price']*1.001))))
                if o['qty']<=0: o['skipped']=True
                remaining-=o['qty']*o['limit_price']*1.001
            pending['buys_sized']=True; atomic(path,st)
        active=buys if all(done(o) for o in sells) else sells
        if active is buys:
            obligation=sum((o['qty']-(o.get('observed') or {}).get('filled_qty',0))*o['limit_price']*1.001 for o in buys if not done(o))
            need(obligation<=cash+1e-5,'Unfilled buy obligations exceed managed cash')
        for o in active:
            if done(o) or o['attempted']: continue
            fresh=pt.paper_get(s,'/v2/clock')
            need(time_gate(s,meta,fresh)!='expired','Submission window closed')
            need(observe(s,o) is None,'Duplicate client ID exists; stop')
            if o['side']=='buy':
                fresh_account=pt.paper_get(s,'/v2/account')
                need(account_tag(fresh_account)==st['account_tag'] and validate_account(fresh_account)+1e-5>=o['qty']*o['limit_price']*1.001,'Insufficient current unlevered cash/buying power for order')
            o['attempted']=True; atomic(path,st) # write intent BEFORE network mutation
            post(s,o,submit); count+=1
    if all(done(o) for o in plan):
        st['positions']=expected; st['cash']=cash; st['last_session']=meta['next_session']; st['pending']=None
        st['last_orders']=plan; atomic(path,st)
        return {'status':'paper_cycle_reconciled','last_session':st['last_session'],'managed_cash':cash,'orders':plan,'submitted_this_run':count,'all_filled':all((o.get('observed') or {}).get('filled_qty',0)==o['qty'] and not o['skipped'] for o in plan)}
    atomic(path,st)
    return {'status':'paper_orders_pending','phase':phase,'orders':plan,'submitted_this_run':count}

def run(signal_dir,state_path,out,submit=False,capital=100000):
    state_path=Path(state_path); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    need(not submit or enabled(),'Set ENABLE_PAPER_TRADING=YES and PAPER_KILL_SWITCH=OFF explicitly')
    with lock(state_path),pt.paper_session() as s:
        st=json.loads(state_path.read_text()) if state_path.exists() else None
        account,positions,orders,clock,assets=pt.read_account(s); validate_account(account)
        if st is not None:
            need(st['account_tag']==account_tag(account),'State belongs to another paper account')
        if st is not None and st.get('pending'):
            result=drive(s,st,state_path,submit)
        else:
            need(signal_dir is not None,'Provide a validated current signal directory')
            meta=json.loads((Path(signal_dir)/'completion.json').read_text())
            phase=time_gate(s,meta,clock); need(phase!='expired','Signal execution session expired')
            day=meta['next_session']
            due=due_session(s,st['last_session']) if st and st.get('last_session') else day
            if day<due:
                need(position_map(positions)==st['positions'] and not orders,'Unexpected account change')
                result={'status':'not_due','next_rebalance_session':due,'submitted_this_run':0}
            else:
                plan=make_plan(signal_dir,account,positions,orders,assets,st,capital)
                if submit:
                    atomic(state_path,plan); result=drive(s,plan,state_path,True)
                else:
                    result={'status':'paper_bot_preview_complete','phase':phase,'next_rebalance_session':due,'managed_nav':plan['pending']['nav'],'orders':plan['pending']['orders'],'submitted_this_run':0}
        result.update(endpoint=PAPER,mode='paper_submit_enabled' if submit else 'paper_read_only')
        # Private execution state is not copied to the export directory.
        atomic(out/'completion.json',result)
        rows=result.get('orders',[])
        if rows:
            pd.DataFrame(rows).drop(columns=['asset_id','observed'],errors='ignore').to_csv(out/'order_intents.csv',index=False)
            print(pd.DataFrame(rows)[['symbol','side','qty','limit_price']].to_string(index=False))
        print(json.dumps({k:v for k,v in result.items() if k!='orders'},indent=2))
        return result

def self_test():
    from unittest.mock import Mock,patch
    assert cid('a','2026-12-08','X','buy')==cid('a','2026-12-08','X','buy')
    assert cid('a','2026-12-08','X','buy')!=cid('a','2026-12-08','X','sell')
    dates=pd.bdate_range('2026-12-08',periods=25).strftime('%Y-%m-%d')
    with patch(__name__+'.session_rows',return_value=([],list(dates))): assert due_session(None,dates[0])==dates[10]
    fake=Mock(); fake.post.return_value.status_code=200
    o=dict(symbol='X',asset_id='id',qty=10,side='buy',limit_price=10.1,client_order_id='dtl-test',attempted=True,skipped=False)
    with patch.dict(os.environ,{'ENABLE_PAPER_TRADING':'NO','PAPER_KILL_SWITCH':'OFF'}):
        try: post(fake,o,True)
        except RuntimeError: pass
        else: raise AssertionError('Disabled POST accepted')
    fake.post.assert_not_called()
    with patch.dict(os.environ,{'ENABLE_PAPER_TRADING':'YES','PAPER_KILL_SWITCH':'OFF'}):
        fake.post.return_value.json.return_value={'client_order_id':'dtl-test'}; post(fake,o,True)
    assert fake.post.call_args.args[0]==PAPER+'/v2/orders' and fake.post.call_args.kwargs['allow_redirects'] is False
    assert fake.post.call_args.kwargs['json']['type']=='limit'
    st=dict(positions={},cash=1000,pending={'orders':[o]})
    with patch(__name__+'.observe',return_value={'status':'filled','filled_qty':10,'filled_avg_price':10.0}):
        p,c=reconcile(None,st); assert p['X']['qty']==10 and abs(c-899.9)<1e-8
    with patch(__name__+'.observe',return_value=None):
        try: reconcile(None,st)
        except RuntimeError: pass
        else: raise AssertionError('Ambiguous POST not stopped')
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'state.json'; atomic(p,{'a':1}); assert json.loads(p.read_text())=={'a':1}
        with lock(p):
            try:
                with lock(p): pass
            except FileExistsError: pass
            else: raise AssertionError('Concurrent lock accepted')
    # Verify the controller creates no requests in dry run and reconciles a pending fill.
    account=dict(id='acct',status='ACTIVE',currency='USD',trading_blocked=False,account_blocked=False,cash='1000',buying_power='1000')
    asset={'symbol':'X','id':'id','tradable':True,'status':'active','class':'us_equity'}
    order={**o,'attempted':False}; st={'positions':{},'cash':1000.,'account_tag':account_tag(account),'pending':{'meta':{'next_session':'2026-12-08'},'orders':[order],'buys_sized':False}}
    with tempfile.TemporaryDirectory() as d, patch(__name__+'.pt.read_account',return_value=(account,[],[],{},[asset])), patch(__name__+'.time_gate',return_value='queued_for_next_session'), patch(__name__+'.post') as send, patch(__name__+'.observe',return_value=None), patch(__name__+'.pt.paper_get',side_effect=lambda s,p: account if p=='/v2/account' else {}), patch.dict(os.environ,{'ENABLE_PAPER_TRADING':'YES','PAPER_KILL_SWITCH':'OFF'}):
        path=Path(d)/'state.json'
        assert drive(None,st,path,False)['submitted_this_run']==0 and not path.exists()
        send.assert_not_called()
        result=drive(None,st,path,True); assert result['submitted_this_run']==1 and path.exists() and st['pending']['orders'][0]['attempted']
        send.assert_called_once()
    print('PAPER BOT SELF TEST PASSED (paper endpoint, opt-in, deterministic IDs, 10 sessions, fill ledger, uncertain POST, state lock, dry-run/submit lifecycle)')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); p.add_argument('--signal-dir',type=Path); p.add_argument('--state',type=Path); p.add_argument('--out',type=Path); p.add_argument('--capital',type=float,default=100000); p.add_argument('--submit-paper',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); return
    if a.state is None or a.out is None: p.error('--state and --out required')
    run(a.signal_dir,a.state,a.out,a.submit_paper,a.capital)
if __name__=='__main__': main()
