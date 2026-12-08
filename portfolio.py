"""Module 5: constrained dual-tail portfolio allocation with CVXPY.

Reusable optimizer for backtest and paper-trading modules. The CLI runs a
signal-date diagnostic only; it does not simulate fills or submit orders.
All portfolio weights are fractions of PRE-TRADE NAV. Risk estimates use
only completed sessions through the signal date. Annualized arithmetic
means/variance are inputs, not realized performance or forecasts of alpha.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

DEFAULT_DATA = Path('/content/drive/MyDrive/Dual-Tail-Liquidity-Data/development')
MODELS = ('Equal_Weight', 'Min_Variance', 'Mean_Variance', 'L2', 'L1_L2', 'Cost_Aware_MVO')


@dataclass(frozen=True)
class PortfolioConfig:
    risk_window: int = 60
    annualization: int = 252
    mean_shrinkage: float = 0.90
    risk_aversion: float = 5.0
    lambda_l1: float = 0.005
    lambda_l2: float = 0.10
    max_weight: float = 0.075
    max_trade_adv: float = 0.01
    max_position_adv: float = 0.05
    fee_rate: float = 0.001
    # Fixed common investment fraction, reserving 20 bps of pretrade NAV.
    # Covers worst-case gross turnover at 10 bps per side without leverage.
    invested_fraction: float = 0.998
    tolerance: float = 1e-6
    holding_days: int = 10
    linear_eta: float = 0.1
    solver_verbose: bool = False
    # Defaults preserve V3. Pass 15, 5, .75 for the refined strategy.
    liquid_count: int = 10
    illiquid_count: int = 10
    liquid_allocation: float = 0.50

    @property
    def illiquid_allocation(self):
        return 1.0 - self.liquid_allocation

    @property
    def sleeve_targets(self):
        return self.invested_fraction * np.array([self.liquid_allocation, self.illiquid_allocation])

    def validate(self):
        if (not all(np.isfinite(v) for v in asdict(self).values())
            or not isinstance(self.liquid_count, (int, np.integer))
            or not isinstance(self.illiquid_count, (int, np.integer))
            or min(self.liquid_count, self.illiquid_count) < 1
            or not 0 < self.liquid_allocation < 1
            or self.holding_days <= 0 or self.linear_eta < 0
            or self.fee_rate >= 0.5
            or self.risk_window < 2 or self.annualization <= 0
            or not 0 <= self.mean_shrinkage <= 1
            or not 0 < self.invested_fraction <= 1
            or not 0 < self.max_weight <= 1
            or min(self.max_trade_adv, self.max_position_adv) <= 0
            or self.risk_aversion <= 0 or min(self.lambda_l1, self.lambda_l2, self.fee_rate) < 0
            or not 0 < self.tolerance <= 1e-4):
            raise ValueError('Invalid portfolio configuration')


@dataclass
class Allocation:
    weights: pd.Series
    accepted: bool
    status: str
    solver: str
    reason: str
    diagnostics: dict


def validate_selection(selected, config=PortfolioConfig()):
    """Validate configured sleeve counts; no ticker substitutions."""
    config.validate()
    d = selected[['symbol', 'tail']].copy()
    if d['symbol'].isna().any() or d['symbol'].duplicated().any():
        raise ValueError('Missing or duplicate selected symbol')
    if d['tail'].value_counts().to_dict() != {'liquid': config.liquid_count, 'illiquid': config.illiquid_count}:
        raise ValueError(f'Optimizer requires exactly {config.liquid_count} liquid and {config.illiquid_count} illiquid names')
    return d.set_index('symbol')['tail']


def estimate_risk(returns, tails, config=PortfolioConfig()):
    """60 synchronized daily returns, with no filling of missing prices.

    Caller must supply observations available at the signal close only.
    Returns labeled annualized covariance and shrunk arithmetic mean.
    Extreme observations are retained, not retrospectively winsorized.
    """
    config.validate()
    r = returns.reindex(columns=tails.index).tail(config.risk_window)
    if len(r) != config.risk_window or not np.isfinite(r.to_numpy()).all():
        raise ValueError('Incomplete synchronized return history for selected securities')
    if r.index.has_duplicates or not r.index.is_monotonic_increasing:
        raise ValueError('Return dates must be unique and increasing')
    if (r < -1).any().any():
        raise ValueError('Invalid return below -100%')
    # Shrink correlations, not heterogeneous dollar-market return variances.
    # Standardize using only the same signal-date historical window.
    x = r.to_numpy(dtype=float)
    centered = x - x.mean(axis=0)
    sigma = np.maximum(x.std(axis=0, ddof=1), 1e-8)
    z = centered / sigma
    lw = LedoitWolf().fit(z)
    corr = lw.covariance_
    # Normalize the shrunk covariance of standardized returns to correlation.
    # A zero-variance series has zero cross-correlation by construction.
    scale = np.sqrt(np.maximum(np.diag(corr), 1e-15))
    corr = corr / np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    cov = corr * np.outer(sigma, sigma) * config.annualization
    cov = (cov + cov.T) / 2
    vals, vecs = np.linalg.eigh(cov)
    cov = (vecs * np.maximum(vals, 1e-10)) @ vecs.T
    sample = r.mean() * config.annualization
    group = sample.groupby(tails).transform('mean')
    mu = (1-config.mean_shrinkage)*sample + config.mean_shrinkage*group
    return pd.DataFrame(cov, index=tails.index, columns=tails.index), mu, float(lw.shrinkage_)


def _diagnostics(weights, pretrade, tails, covariance, expected_returns, adv, aum, cfg):
    w = weights.reindex(pretrade.index, fill_value=0.0)
    delta = w - pretrade
    sw = w.reindex(tails.index, fill_value=0.0)
    exposure = float(w.sum())
    fee = float(delta.abs().sum() * cfg.fee_rate)
    participation = np.divide(delta.abs().to_numpy()*aum, adv.to_numpy(),
        out=np.where(delta.abs().to_numpy() <= cfg.tolerance, 0., np.inf),
        where=adv.to_numpy()>0)
    outside = float(w.drop(index=tails.index, errors='ignore').sum())
    # Risk forecasts are valid only if all holdings belong to the risk model.
    risk_ok = outside <= cfg.tolerance
    variance = float(sw @ covariance @ sw) if risk_ok else np.nan
    return {'invested_weight': exposure, 'liquid_weight': float(sw[tails.eq('liquid')].sum()),
            'illiquid_weight': float(sw[tails.eq('illiquid')].sum()),
            'outside_weight': outside, 'cash_after_estimated_fee': 1-exposure-fee,
            'max_weight': float(w.max()), 'gross_turnover': float(delta.abs().sum()),
            'estimated_fee_dollars': fee*aum, 'max_trade_adv_fraction': float(participation.max()),
            'hhi_risky': float((w/exposure).pow(2).sum()) if exposure > 0 else np.nan,
            'estimated_annual_volatility': float(np.sqrt(max(variance,0))) if risk_ok else np.nan,
            'estimated_annual_mean': float(sw @ expected_returns) if risk_ok else np.nan}


def optimize_portfolio(selected, covariance, expected_returns, previous_weights, adv,
                       aum, model='L1_L2', config=PortfolioConfig()):
    """Allocate on information available at the decision time.

    Equal_Weight is an unconstrained desired basket, not a solver result;
    execution must enforce cash, position and trade limits. Optimized models
    enforce prior-ADV capacity and fixed-fee budget. When exact sleeve targets
    cannot be reached, choose closest feasible sleeve totals first, then
    optimize weights at those totals. Exiting holdings are reduced by the
    maximum allowed amount. Unavoidable legacy cap excess is not increased.
    Residual outside holdings are included in budget/turnover/cost but not
    the selected-name risk model; full-portfolio risk diagnostics are NaN.
    Pass zero ADV for securities known to be unavailable at decision time.
    Execution must independently check tradability and actual cost funding.
    """
    cfg = config
    cfg.validate()
    tails = validate_selection(selected, cfg)
    if model not in MODELS:
        raise ValueError(f'Unknown allocation model: {model}')
    if not np.isfinite(aum) or aum <= 0:
        raise ValueError('NAV must be positive and finite')
    previous_weights = pd.Series(previous_weights, dtype=float)
    if previous_weights.index.has_duplicates or not np.isfinite(previous_weights).all():
        raise ValueError('Invalid pretrade weights')
    if (previous_weights < -cfg.tolerance).any() or previous_weights.sum() > 1+cfg.tolerance:
        raise ValueError('Pretrade holdings violate long-only/unlevered budget')
    previous_weights = previous_weights.clip(lower=0)
    names = tails.index.append(previous_weights[previous_weights>0].index.difference(tails.index))
    prev = previous_weights.reindex(names, fill_value=0.)
    adv = pd.Series(adv, dtype=float).reindex(names)
    adv = adv.where(np.isfinite(adv) & adv.gt(0), 0.)
    cov = covariance.reindex(index=tails.index, columns=tails.index)
    mu = expected_returns.reindex(tails.index)
    if not np.isfinite(cov.to_numpy()).all() or not np.isfinite(mu).all():
        raise ValueError('Missing covariance or expected returns')
    c = cov.to_numpy()
    if not np.allclose(c, c.T, atol=1e-8) or np.linalg.eigvalsh(c).min() < -1e-8:
        raise ValueError('Covariance must be symmetric positive semidefinite')
    n = len(tails)
    liquid = np.flatnonzero(tails.eq('liquid').to_numpy())
    illiquid = np.flatnonzero(tails.eq('illiquid').to_numpy())
    ideal = cfg.sleeve_targets
    old = prev.to_numpy()
    av = adv.to_numpy()
    trade_cap = cfg.max_trade_adv*av/aum
    position_cap = np.minimum(cfg.max_weight, cfg.max_position_adv*av[:n]/aum)
    low = np.maximum(0., old-trade_cap)
    high = old+trade_cap
    high[:n] = np.maximum(low[:n], np.minimum(high[:n],position_cap))
    # Old names must be reduced as far as the capacity permits, not forced
    # to disappear when they cannot be sold. Missing ADV => zero trade.
    high[n:] = low[n:]
    impact_coeff = np.divide(cfg.linear_eta*aum,av,out=np.zeros_like(av),where=av>0)
    def diagnostics(arr, allocation_mode, residual=0.):
        weights = pd.Series(arr,index=names,name='target_weight')
        diag = _diagnostics(weights,prev,tails,cov,mu,adv,aum,cfg)
        delta = arr-old
        impact = float(impact_coeff @ (delta**2))
        if np.any((av<=0)&(np.abs(delta)>cfg.tolerance)):
            impact = np.nan
        diag.update(allocation_mode=allocation_mode,
                    estimated_linear_impact_dollars=impact*aum,
                    estimated_linear_total_cost_dollars=impact*aum+diag['estimated_fee_dollars'],
                    cash_after_estimated_linear_cost=diag['cash_after_estimated_fee']-impact,
                    desired_liquid_weight=float(ideal[0]),
                    desired_illiquid_weight=float(ideal[1]),
                    liquid_target_gap=float(arr[liquid].sum()-ideal[0]),
                    illiquid_target_gap=float(arr[illiquid].sum()-ideal[1]),
                    selected_cap_excess=float(np.maximum(arr[:n]-position_cap,0).sum()),
                    max_constraint_residual=float(residual))
        return weights,diag
    def reject(status, solver, reason):
        weights,diag=diagnostics(old,'no_trade')
        return Allocation(weights,False,status,solver,reason,diag)
    if model == 'Equal_Weight':
        arr=np.zeros(len(names))
        arr[liquid]=ideal[0]/len(liquid)
        arr[illiquid]=ideal[1]/len(illiquid)
        weights,diag=diagnostics(arr,'desired_equal_weight')
        diag['max_constraint_residual']=float(max(0., np.max(low-arr), np.max(arr-high),
                                         arr.sum()+cfg.fee_rate*np.abs(arr-old).sum()-1))
        return Allocation(weights,True,'direct','none',
                          'Desired target only; execution enforces capacity and cash.',diag)

    import cvxpy as cp
    w=cp.Variable(len(names),name='weights')
    target=w[:n]
    delta=w-old
    turnover=cp.norm1(delta)
    variance=cp.quad_form(target,cp.psd_wrap(c))
    concentration=cp.sum_squares(target)
    # All models share the same feasible set. Realized impact is handled by
    # the execution layer; this budget reserves fixed fees only.
    constraints=[w>=low,w<=high,cp.sum(w)+cfg.fee_rate*turnover<=1]
    sleeve=cp.hstack([cp.sum(target[liquid]),cp.sum(target[illiquid])])
    h=cfg.holding_days/cfg.annualization
    utility=h*(mu.to_numpy()@target-cfg.risk_aversion/2*variance)
    quadratic=cp.sum(cp.multiply(impact_coeff,cp.square(delta)))
    if model=='Min_Variance':
        objective=cp.Minimize(variance)
    elif model=='Mean_Variance':
        objective=cp.Maximize(utility)
    elif model=='L2':
        objective=cp.Minimize(variance+cfg.lambda_l2*concentration)
    elif model=='L1_L2':
        objective=cp.Minimize(variance+cfg.lambda_l1*turnover+cfg.lambda_l2*concentration)
    else:
        objective=cp.Maximize(utility-cfg.fee_rate*turnover-quadratic)
    installed=cp.installed_solvers()
    statuses=[]
    def solve(obj, cons, totals=None):
        problem=cp.Problem(obj,cons)
        for solver in ('CLARABEL','OSQP','SCS'):
            if solver not in installed: continue
            try:
                problem.solve(solver=solver,verbose=cfg.solver_verbose)
            except cp.error.SolverError as exc:
                statuses.append(f'{solver}: {exc}'); continue
            statuses.append(f'{solver}: {problem.status}')
            if problem.status not in (cp.OPTIMAL,cp.OPTIMAL_INACCURATE) or w.value is None: continue
            arr=np.asarray(w.value,dtype=float).ravel()
            if not np.isfinite(arr).all(): continue
            arr=np.clip(arr,low,high) if np.max(np.maximum(low-arr,arr-high))<=cfg.tolerance else arr
            gaps=[0.,float(np.max(low-arr)),float(np.max(arr-high)),
                  float(arr.sum()+cfg.fee_rate*np.abs(arr-old).sum()-1)]
            if totals is not None:
                gaps.append(float(np.max(np.abs(np.array([arr[liquid].sum(),arr[illiquid].sum()])-totals))))
            violation=max(gaps)
            if violation>cfg.tolerance:
                statuses.append(f'post-solve violation={violation:.3g}'); continue
            return arr,str(problem.status),solver,violation
        return None
    # First try the configured desired sleeve totals.
    # If infeasible, use a separate convex feasibility projection; never
    # silently remove capacity or financing constraints to make it work.
    result=solve(objective,constraints+[sleeve==ideal],ideal)
    mode='optimized_exact_sleeves'
    if result is None:
        projection=solve(cp.Minimize(cp.sum_squares(sleeve-ideal)),constraints)
        if projection is None:
            return reject('no_trade','','; '.join(statuses) or 'No supported CVXPY solver installed')
        p=projection[0]
        totals=np.array([p[liquid].sum(),p[illiquid].sum()])
        result=solve(objective,constraints+[sleeve==totals],totals)
        mode='optimized_capacity_adjusted_sleeves'
        if result is None:
            return reject('no_trade',projection[2],'; '.join(statuses))
    arr,status,solver,violation=result
    weights,diag=diagnostics(arr,mode,violation)
    return Allocation(weights,True,status,solver,
                      '' if mode=='optimized_exact_sleeves' else 'Exact sleeves infeasible; closest feasible totals used.',diag)


def history_from_bars(bars, calendar, names, signal_date, risk_window=60):
    """Pure helper: only sessions ending at signal_date, with explicit gaps."""
    calendar = pd.DatetimeIndex(calendar).sort_values()
    signal_date = pd.Timestamp(signal_date)
    if calendar.has_duplicates or signal_date not in calendar:
        raise ValueError('Invalid calendar/signal date')
    dates = calendar[calendar <= signal_date][-(max(risk_window,20)+1):]
    if len(dates) < max(risk_window,20)+1:
        raise ValueError('Insufficient warmup for risk history')
    d = bars.copy()
    d['date'] = pd.to_datetime(d['date']).dt.normalize()
    d = d.loc[d['date'].isin(dates) & d['symbol'].isin(names)]
    if d.duplicated(['date','symbol']).any():
        raise ValueError('Duplicate symbol/date in market history')
    valid = d['valid_bar'].eq(True) & np.isfinite(d['close']) & d['close'].gt(0)
    valid &= np.isfinite(d['dollar_volume']) & d['dollar_volume'].gt(0)
    d = d.assign(close=d['close'].where(valid), dollar_volume=d['dollar_volume'].where(valid))
    def wide(col):
        return d.pivot(index='date',columns='symbol',values=col).reindex(index=dates,columns=names)
    close, dv = wide('close'), wide('dollar_volume')
    returns = (close/close.shift(1)-1).iloc[-risk_window:]
    # Identical to Module 3: exclude signal session from prior-20 ADV.
    adv = dv.iloc[-21:-1].mean().where(dv.iloc[-21:-1].count().eq(20))
    return returns, adv


def load_history(data_dir, calendar, names, signal_date, risk_window=60):
    """Read only relevant market partitions. Never use eligible-only prices."""
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir/'manifest.json').read_text())
    if manifest.get('smoke'):
        raise ValueError('Smoke test data are not valid for this diagnostic')
    lookup = {s:i//manifest['batch_size']+1 for i,s in enumerate(manifest['symbols'])}
    missing = set(names)-set(lookup)
    if missing:
        raise ValueError(f'Securities absent from market manifest: {sorted(missing)}')
    dates = pd.DatetimeIndex(calendar)
    dates = dates[dates <= pd.Timestamp(signal_date)][-(max(risk_window,20)+1):]
    if len(dates) < max(risk_window,20)+1:
        raise ValueError('Insufficient market history')
    groups = {}
    for s in names:
        groups.setdefault(lookup[s],[]).append(s)
    parts=[]
    for batch, syms in sorted(groups.items()):
        p = data_dir/'market_data'/f'batch_{batch:04d}.parquet'
        frame = pd.read_parquet(p,columns=['symbol','date','close','dollar_volume','valid_bar'])
        frame['date']=pd.to_datetime(frame['date'])
        parts.append(frame.loc[frame['symbol'].isin(syms) & frame['date'].isin(dates)])
    return history_from_bars(pd.concat(parts,ignore_index=True),calendar,names,signal_date,risk_window)


def run_preview(data_dir, output, aum=100_000, cfg=PortfolioConfig()):
    """Legacy CLI preview for V1, using its original selection directory.

    For the refined strategy use optimize_portfolio with PortfolioConfig(
    liquid_count=15, illiquid_count=5, liquid_allocation=.75).
    """
    if (cfg.liquid_count,cfg.illiquid_count,cfg.liquid_allocation)!=(10,10,.5):
        raise ValueError('Legacy preview requires 10/10, 50/50; use refined preview runner')
    data_dir, output = Path(data_dir), Path(output)
    liq, sel = data_dir/'liquidity', data_dir/'selection'
    lm, sm = liq/'completion.json', sel/'completion.json'
    meta = json.loads(sm.read_text())
    if meta.get('status') != 'selection_complete' or meta.get('primary_strategy') != 'Dual_Tail_10D':
        raise ValueError('Module 4 is incomplete or primary strategy changed')
    if meta['input_liquidity_sha256'] != hashlib.sha256(lm.read_bytes()).hexdigest():
        raise ValueError('Selection and liquidity files do not match')
    if json.loads((data_dir/'completion.json').read_text()).get('status')!='download_complete':
        raise ValueError('Module 2 incomplete')
    cal = pd.DatetimeIndex(pd.read_parquet(liq/'benchmark.parquet',columns=['date'])['date']).sort_values()
    latest = pd.read_csv(sel/'latest_dual_tail.csv',parse_dates=['date'])
    if latest['date'].nunique()!=1:
        raise ValueError('Latest preview must contain a single signal date')
    signal = pd.Timestamp(latest['date'].iloc[0])
    tails = validate_selection(latest)
    # The latest preview is not a scheduled or executed trade. Use the last
    # prior scheduled target only as an illustrative, not actual, pretrade state.
    old = pd.read_parquet(sel/'targets.parquet',columns=['strategy','signal_date','symbol','target_weight'],
                          filters=[('strategy','==','Dual_Tail_10D')])
    old['signal_date']=pd.to_datetime(old['signal_date'])
    old=old.loc[(old['strategy']=='Dual_Tail_10D') & (old['signal_date']<signal)]
    old_date=old['signal_date'].max()
    old=old.loc[old['signal_date'].eq(old_date)]
    prior = old.set_index('symbol')['target_weight']*cfg.invested_fraction
    if prior.empty:
        raise ValueError('No prior primary target for rebalance illustration')
    names=tails.index.append(prior.index.difference(tails.index))
    returns,adv=load_history(data_dir,cal,names,signal,cfg.risk_window)
    cov,mu,shrinkage=estimate_risk(returns,tails,cfg)
    # Verify the selected names' ADV matches the factor module.
    expected_adv=latest.set_index('symbol')['adv20'].reindex(tails.index)
    if not np.allclose(adv.reindex(tails.index),expected_adv,rtol=1e-8,atol=.01):
        raise ValueError('Prior ADV inconsistent with Module 3')
    output.mkdir(parents=True,exist_ok=True)
    (output/'completion.json').unlink(missing_ok=True)
    rows=[]; details=[]
    scenarios={'initial_cash':pd.Series(dtype=float),'illustrative_rebalance':prior}
    for scenario,previous in scenarios.items():
        for model in MODELS:
            result=optimize_portfolio(latest,cov,mu,previous,adv,aum,model,cfg)
            rows.append({'scenario':scenario,'model':model,'accepted':result.accepted,
                         'solver_status':result.status,'solver':result.solver,'reason':result.reason,
                         **result.diagnostics})
            for sym,weight in result.weights.items():
                details.append({'scenario':scenario,'model':model,'symbol':sym,
                    'tail':tails.get(sym,'exit'),'accepted':result.accepted,
                    'pretrade_weight':float(previous.get(sym,0.)), 'target_weight':float(weight),
                    'weight_change':float(weight-previous.get(sym,0.)),
                    'adv20':float(adv.get(sym,np.nan)), 'expected_annual_mean':float(mu.get(sym,np.nan))})
    summary=pd.DataFrame(rows); weights=pd.DataFrame(details)
    summary.to_csv(output/'optimization_summary.csv',index=False)
    weights.to_csv(output/'optimized_weights.csv',index=False)
    cov.to_csv(output/'covariance.csv'); returns.to_csv(output/'risk_returns.csv')
    risk=returns[tails.index].stack().rename('daily_return').reset_index()
    risk.columns=['date','symbol','daily_return']
    risk['absolute_return']=risk['daily_return'].abs()
    risk.sort_values('absolute_return',ascending=False).head(30).to_csv(output/'extreme_return_audit.csv',index=False)
    import matplotlib.pyplot as plt
    p=weights.loc[(weights['scenario']=='illustrative_rebalance') & weights['accepted']]
    if not p.empty:
        fig,ax=plt.subplots(figsize=(15,6))
        (p.pivot(index='symbol',columns='model',values='target_weight').reindex(tails.index)
           .reindex(columns=[m for m in MODELS if m in p['model'].unique()]).mul(100).plot.bar(ax=ax))
        ax.set(title='Dual-tail allocation — hypothetical rebalance at signal close',ylabel='Target weight (% of pretrade NAV)',xlabel='Security')
        ax.axhline(cfg.max_weight*100,ls='--',lw=1,label='Target cap'); ax.legend(); fig.tight_layout()
        fig.savefig(output/'optimized_weights.png',dpi=180); plt.close(fig)
    result_meta={'status':'portfolio_preview_complete','signal_date':str(signal.date()),
                 'illustrative_previous_signal_date':str(old_date.date()),'aum':aum,
                 'config':asdict(cfg),'covariance_shrinkage':shrinkage,
                 'covariance_estimator':'ledoit_wolf_standardized_correlation_rescaled',
                 'shrinkage_scope':'correlation, not marginal variances',
                 'risk_window_start':str(returns.index[0].date()),'risk_window_end':str(returns.index[-1].date()),
                 'accepted_solutions':int(summary['accepted'].sum()),'total_solutions':len(summary),
                 'selection_sha256':hashlib.sha256(sm.read_bytes()).hexdigest(),
                 'note':'Diagnostics only, no actual holdings, realized returns or orders. Equal weight is a desired target; accepted optimized allocations pass modeled constraints, not a fill guarantee. Previous weights are illustrative targets. Risk excludes unselected residual holdings; full portfolio risk is then unavailable.'}
    (output/'completion.json').write_text(json.dumps(result_meta,indent=2))
    cols=['scenario','model','accepted','solver_status','estimated_annual_volatility','hhi_risky','gross_turnover','estimated_fee_dollars','estimated_linear_impact_dollars','max_weight','liquid_weight','illiquid_weight','allocation_mode']
    print('\nPORTFOLIO OPTIMIZATION SUMMARY\n'+summary[cols].round(5).to_string(index=False))
    print('\nRISK INPUT AUDIT (largest absolute daily returns)\n'+risk.nlargest(8,'absolute_return').to_string(index=False))
    print('\n'+json.dumps(result_meta,indent=2))
    print('\nMODULE 5 PREVIEW COMPLETE:',output)
    if not summary['accepted'].all():
        print('WARNING: rejected allocations are NO-TRADE outcomes; review reason column.')


def self_test():
    """Offline synthetic checks. Run in Colab with CVXPY installed."""
    names=[f'L{i}' for i in range(10)]+[f'I{i}' for i in range(10)]
    selected=pd.DataFrame({'symbol':names,'tail':['liquid']*10+['illiquid']*10})
    tails=validate_selection(selected)
    rng=np.random.default_rng(42)
    dates=pd.bdate_range('2020-01-01',periods=60)
    r=pd.DataFrame(rng.normal(0, np.r_[np.linspace(.005,.03,10),np.linspace(.03,.12,10)],size=(60,20)),index=dates,columns=names)
    cfg=PortfolioConfig(); cov,mu,_=estimate_risk(r,tails,cfg)
    assert np.allclose(np.diag(cov), r.var(ddof=1).to_numpy()*cfg.annualization, rtol=1e-6, atol=1e-9)
    assert np.linalg.eigvalsh(cov).min() >= -1e-8
    assert np.diag(cov).max() > 10*np.diag(cov).min()
    adv=pd.Series(10_000_000.,index=names+['OLD'])
    prev=pd.Series(.048,index=names); prev.loc['OLD']=.02
    outputs={}
    for model in MODELS:
        x=optimize_portfolio(selected,cov,mu,prev,adv,100_000,model,cfg)
        assert x.accepted, (model,x.reason)
        assert abs(x.weights.sum()-cfg.invested_fraction)<1e-5
        assert abs(x.weights.loc[names[:10]].sum()-cfg.invested_fraction/2)<1e-5
        assert x.weights.max()<=cfg.max_weight+1e-6 and x.weights.min()>=0
        assert abs(x.weights['OLD'])<1e-6 and x.diagnostics['cash_after_estimated_fee']>=-1e-6
        outputs[model]=x
    assert outputs['Min_Variance'].diagnostics['estimated_annual_volatility'] <= outputs['Equal_Weight'].diagnostics['estimated_annual_volatility']+1e-5
    bad=adv.copy(); bad.loc['OLD']=0
    x=optimize_portfolio(selected,cov,mu,prev,bad,100_000,'L1_L2',cfg)
    assert x.accepted and abs(x.weights['OLD']-prev['OLD'])<1e-6
    assert x.diagnostics['outside_weight']>0 and np.isnan(x.diagnostics['estimated_annual_volatility'])
    tight=adv.copy(); tight.loc[names]=5000.
    x=optimize_portfolio(selected,cov,mu,pd.Series(dtype=float),tight,100_000,'Cost_Aware_MVO',cfg)
    assert x.accepted and x.diagnostics['allocation_mode']=='optimized_capacity_adjusted_sleeves'
    assert x.weights.sum()<.02 and x.weights.min()>=0
    ew=outputs['Equal_Weight']; assert ew.solver=='none' and ew.status=='direct'
    # On identical feasible sets, cost-aware MVO cannot have a lower
    # modeled net utility than the ordinary MVO solution (solver tolerance).
    h=cfg.holding_days/cfg.annualization
    def utility(a):
        w=a.weights.reindex(tails.index)
        return h*(float(mu@w)-cfg.risk_aversion/2*float(w@cov@w))-(a.diagnostics['estimated_linear_total_cost_dollars']/100000.)
    assert utility(outputs['Cost_Aware_MVO'])>=utility(outputs['Mean_Variance'])-1e-6
    # V4: compare all six models on refined sleeve sizes, including a
    # non-proportional allocation so equal-weight sleeve sizing is tested.
    for fraction in (.75,.65):
        cfg2=PortfolioConfig(liquid_count=15,illiquid_count=5,liquid_allocation=fraction)
        names2=[f'L{i}' for i in range(15)]+[f'I{i}' for i in range(5)]
        s2=pd.DataFrame({'symbol':names2,'tail':['liquid']*15+['illiquid']*5})
        tails2=validate_selection(s2,cfg2)
        r2=pd.DataFrame(rng.normal(0,np.r_[np.linspace(.005,.03,15),np.linspace(.03,.12,5)],size=(60,20)),index=dates,columns=names2)
        c2,mu2,_=estimate_risk(r2,tails2,cfg2)
        a2=pd.Series(10_000_000.,index=names2+['OLD'])
        p2=pd.Series(.048,index=names2); p2.loc['OLD']=.02
        for model in MODELS:
            result=optimize_portfolio(s2,c2,mu2,p2,a2,100_000,model,cfg2)
            assert result.accepted,(model,result.reason)
            assert np.allclose([result.weights.loc[names2[:15]].sum(),result.weights.loc[names2[15:]].sum()],cfg2.sleeve_targets,atol=1e-6)
            assert result.weights.min()>=-1e-8 and result.weights.max()<=cfg2.max_weight+1e-6
            assert abs(result.weights['OLD'])<1e-6
        a2.loc[names2]=5000.
        result=optimize_portfolio(s2,c2,mu2,pd.Series(dtype=float),a2,100_000,'L1_L2',cfg2)
        assert result.accepted and result.diagnostics['allocation_mode']=='optimized_capacity_adjusted_sleeves'
        assert result.weights.sum()<.02
    try:
        validate_selection(s2)
    except ValueError:
        pass
    else:
        raise AssertionError('V1 config must reject V2 basket')
    print('SELF TEST PASSED: six models, 10/10 and 15/5, configurable sleeves, budget, capacity and blocked exits.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=DEFAULT_DATA)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--aum',type=float,default=100_000)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--verbose-solver',action='store_true',help='Show actual CVXPY solver logs in preview')
    args=parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run_preview(args.data_dir,args.out or args.data_dir/'portfolio',args.aum,PortfolioConfig(solver_verbose=args.verbose_solver))


if __name__=='__main__':
    main()
