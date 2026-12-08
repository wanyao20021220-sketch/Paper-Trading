"""Module 17: paper-only orchestration, using the existing validated strategy.
Run from repository root. Existing private journal required: never silently
reinitialize after a lost state. Default read-only; --submit-paper and the
existing environment opt-in are both required for any mutation.
This runner does not install a scheduler or provide remote durable storage.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import tempfile
import pandas as pd
from src import live_data as ld, paper_trading as pt, trading_bot as bot

CAPITAL = 100000


def schedule_action(state, signal_day, phase, due):
    """Pending orders always take priority over new signals."""
    if state.get('pending') is not None:
        return 'reconcile_pending'
    if phase == 'expired':
        return 'outside_submission_window'
    if signal_day < due:
        return 'not_due'
    return 'build_signal'


def read_state(path):
    bot.need(path.is_file(), 'Private trading journal missing. Stop; do not initialize again.')
    state = json.loads(path.read_text())
    bot.need(state.get('version') == 1 and bool(state.get('account_tag'))
             and isinstance(state.get('positions'), dict)
             and 'cash' in state and 'pending' in state and 'last_session' in state,
             'Invalid private state schema')
    bot.need(state['pending'] is not None or bool(state['last_session']), 'Unknown trading history')
    return state


def inspect_schedule(s, state, clock):
    if state['pending'] is not None:
        return 'reconcile_pending', None, None
    now = pd.Timestamp(clock['timestamp']).tz_convert(bot.NY)
    today = now.date()
    rows, _ = bot.session_rows(s, today-pd.Timedelta(days=300), today+pd.Timedelta(days=45))
    cal, nxt, opening, snapshot = ld.calendar_info(rows, now)
    meta = dict(signal_date=str(cal[-1].date()), next_session=str(nxt.date()),
                next_open=opening.isoformat(), snapshot_utc=snapshot.isoformat())
    phase = bot.time_gate(s, meta, clock)
    due = bot.due_session(s, state['last_session'])
    return schedule_action(state, meta['next_session'], phase, due), meta, due


def run(state_path, out, submit=False):
    state_path = Path(state_path).resolve(); out = Path(out).resolve()
    bot.need(not submit or bot.enabled(), 'Explicit paper opt-in and inactive kill switch required')
    bot.need(out != state_path.parent and state_path not in out.parents, 'Output must be separate from state')
    out.mkdir(parents=True, exist_ok=True)
    bot.need(not (out/'completion.json').exists(), 'Use a fresh output directory')
    # Separate lock serializes orchestration. Never run the raw bot concurrently.
    with bot.lock(Path(str(state_path)+'.pipeline')):
        state = read_state(state_path)
        initial = state_path.read_bytes()
        with pt.paper_session() as s:
            account, positions, orders, clock, _ = pt.read_account(s)
            bot.validate_account(account)
            bot.need(bot.account_tag(account) == state['account_tag'], 'Paper account does not match journal')
            if state['pending'] is None:
                bot.need(bot.position_map(positions) == state['positions'] and not orders, 'Unexpected positions/open orders; review')
                bot.need(0 <= float(state['cash']) <= bot.validate_account(account)+1e-5, 'Managed cash mismatch')
            action, expected, due = inspect_schedule(s, state, clock)
        print('Pipeline action:', action, flush=True)
        result = {'status': 'pipeline_complete', 'paper_only': True,
                  'endpoint': bot.PAPER, 'mode': 'paper_enabled' if submit else 'read_only',
                  'action': action, 'submitted_this_run': 0, 'next_rebalance_session': due}
        if action == 'reconcile_pending':
            # No new scan or new cycle while a previous cycle is outstanding.
            bot.need(state_path.read_bytes()==initial, 'Journal changed during orchestration')
            r = bot.run(None, state_path, out/'bot', submit, CAPITAL)
            result.update(bot_status=r['status'], submitted_this_run=r['submitted_this_run'],
                          pending_session=state['pending']['meta']['next_session'])
            if r.get('last_session'):
                with pt.paper_session() as s:
                    result['next_rebalance_session']=bot.due_session(s,r['last_session'])
        elif action == 'build_signal':
            signal = out/'signal'
            ld.build(signal, smoke=False)
            meta, *_ = pt.read_signal(signal)
            bot.need(meta['next_session']==expected['next_session'] and meta['signal_date']==expected['signal_date'], 'Signal session changed during scan; stop')
            bot.need(state_path.read_bytes()==initial, 'Journal changed during scan; stop')
            r = bot.run(signal, state_path, out/'bot', submit, CAPITAL)
            result.update(bot_status=r['status'], submitted_this_run=r['submitted_this_run'],
                          signal_date=meta['signal_date'], execution_session=meta['next_session'])
        else:
            result['bot_status'] = action
        if not submit:
            bot.need(state_path.read_bytes()==initial and result['submitted_this_run']==0, 'Read-only invariant failed')
        result['state_changed'] = state_path.read_bytes()!=initial
        bot.atomic(out/'completion.json',result)
        print(json.dumps(result,indent=2),flush=True)
        return result


def self_test():
    from unittest.mock import patch, MagicMock
    st = dict(version=1, account_tag=bot.account_tag({'id':'fake'}), positions={}, cash=100000.,last_session='2026-12-08',pending=None)
    assert schedule_action(st,'2026-12-09','regular_session','2026-12-22')=='not_due'
    assert schedule_action(st,'2026-12-22','queued_for_next_session','2026-12-22')=='build_signal'
    assert schedule_action(st,'2026-12-22','expired','2026-12-22')=='outside_submission_window'
    pending={**st,'pending':{'meta':{'next_session':'2026-12-08'}}}
    assert schedule_action(pending,None,None,None)=='reconcile_pending'
    acct=dict(id='fake',status='ACTIVE',currency='USD',trading_blocked=False,account_blocked=False,cash='100000',buying_power='400000')
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'private'/'state.json'; o=Path(d)/'results'
        try: read_state(p)
        except RuntimeError: pass
        else: raise AssertionError('Missing state accepted')
        bot.atomic(p,pending); before=p.read_bytes()
        with patch.object(pt,'paper_session',return_value=MagicMock()),patch.object(pt,'read_account',return_value=(acct,[],[],{},[])),patch.object(bot,'run',return_value={'status':'paper_pending_read_only','submitted_this_run':0}) as r,patch.object(ld,'build') as b:
            result=run(p,o/'pending'); assert result['action']=='reconcile_pending' and not result['state_changed']
            r.assert_called_once_with(None,p.resolve(),(o/'pending'/'bot').resolve(),False,CAPITAL); b.assert_not_called(); assert p.read_bytes()==before
        bot.atomic(p,st)
        with patch.object(pt,'paper_session',return_value=MagicMock()),patch.object(pt,'read_account',return_value=(acct,[],[],{},[])),patch(__name__+'.inspect_schedule',return_value=('not_due',None,'2026-12-22')),patch.object(bot,'run') as r,patch.object(ld,'build') as b:
            result=run(p,o/'idle'); assert result['action']=='not_due' and not result['state_changed']; r.assert_not_called(); b.assert_not_called()
        meta={'signal_date':'2026-12-21','next_session':'2026-12-22'}
        with patch.object(pt,'paper_session',return_value=MagicMock()),patch.object(pt,'read_account',return_value=(acct,[],[],{},[])),patch(__name__+'.inspect_schedule',return_value=('build_signal',meta,'2026-12-22')),patch.object(pt,'read_signal',return_value=(meta,)),patch.object(bot,'run',return_value={'status':'paper_bot_preview_complete','submitted_this_run':0}) as r,patch.object(ld,'build') as b:
            result=run(p,o/'due'); assert result['action']=='build_signal' and not result['state_changed']; b.assert_called_once(); r.assert_called_once()
        with patch.dict(os.environ,{'ENABLE_PAPER_TRADING':'NO'}):
            try: run(p,o/'disabled',True)
            except RuntimeError: pass
            else: raise AssertionError('Unauthorized submit accepted')
    print('PIPELINE SELF TEST PASSED (pending first, idle, due, missing state, dry-run invariants, opt-in)')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true'); p.add_argument('--state',type=Path); p.add_argument('--out',type=Path); p.add_argument('--submit-paper',action='store_true')
    a=p.parse_args()
    if a.self_test: self_test(); return
    if a.state is None or a.out is None: p.error('--state and --out required')
    run(a.state,a.out,a.submit_paper)

if __name__=='__main__': main()
