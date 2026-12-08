"""Module 3: causal daily liquidity features and cross-sectional ranks.

Input: Module 2's completed daily market dataset.
Output: year-partitioned eligible features, daily counts, SPY benchmark.
All signal features are known at the close of their stated date.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA = Path('/content/drive/MyDrive/Dual-Tail-Liquidity-Data/development')
MIN_PRICE = 5.0
MIN_ADV = 5_000_000.0
WINDOWS = (20, 60, 120)
WEIGHTS = (0.5, 0.3, 0.2)
COLS = ['symbol', 'date', 'open', 'close', 'raw_close',
        'dollar_volume', 'valid_bar']


def compute_features(frame, calendar):
    """Compute features for one symbol batch, on a common trading calendar."""
    d = frame.loc[frame['symbol'].ne('SPY'), COLS].copy()
    if d.empty:
        return pd.DataFrame()
    d['date'] = pd.to_datetime(d['date']).dt.normalize()
    if d.duplicated(['symbol', 'date']).any():
        raise ValueError('Duplicate symbol/date in input batch')
    symbols = sorted(d['symbol'].unique())

    def wide(column):
        return d.pivot(index='date', columns='symbol', values=column).reindex(
            index=calendar, columns=symbols)

    close = wide('close').astype(float)
    opening = wide('open').astype(float)
    raw_close = wide('raw_close').astype(float)
    dv = wide('dollar_volume').astype(float)
    valid = wide('valid_bar').eq(True)
    for x in (close, opening, raw_close, dv):
        valid &= np.isfinite(x) & x.gt(0)
    close = close.where(valid)
    opening = opening.where(valid)
    raw_close = raw_close.where(valid)
    dv = dv.where(valid)

    # Missing sessions remain NaN. No forward fill or gap-bridging.
    ret = close / close.shift(1) - 1
    ret = ret.where(np.isfinite(ret))
    amihud = (ret.abs() / dv) * 1e6
    amihud = amihud.where(np.isfinite(amihud))
    adv20 = dv.shift(1).rolling(20, min_periods=20).mean()
    illiq = {k: amihud.rolling(k, min_periods=k).mean() for k in WINDOWS}
    vol60 = ret.rolling(60, min_periods=60).std()

    eligible = valid & raw_close.ge(MIN_PRICE) & adv20.ge(MIN_ADV)
    for k in WINDOWS:
        eligible &= illiq[k].notna()
    # 120 consecutive valid returns imply 121 consecutive valid bars.
    i, j = np.where(eligible.to_numpy())
    result = pd.DataFrame({'date': calendar.to_numpy()[i],
                           'symbol': np.asarray(symbols)[j]})
    fields = {'open': opening, 'close': close, 'raw_close': raw_close,
              'dollar_volume': dv, 'ret': ret, 'amihud': amihud,
              'adv20': adv20, 'volatility60': vol60}
    fields.update({f'illiq{k}': illiq[k] for k in WINDOWS})
    for name, values in fields.items():
        result[name] = values.to_numpy()[i, j]
    return result


def rank_features(frame):
    """Rank AFTER combining all batches for the same calendar year."""
    d = frame.sort_values(['date', 'symbol']).reset_index(drop=True).copy()
    if d.duplicated(['date', 'symbol']).any():
        raise ValueError('Duplicate securities across batches')
    g = d.groupby('date', sort=False)
    d['eligible_count'] = g['symbol'].transform('size')
    d['score'] = 0.0
    for k, weight in zip(WINDOWS, WEIGHTS):
        name = f'rank{k}'
        d[name] = g[f'illiq{k}'].rank(method='average', pct=True)
        d['score'] += weight * d[name]
    # Alphabetical ticker breaks equal-score ties reproducibly.
    d['liquid_rank'] = d.groupby('date')['score'].rank(
        method='first', ascending=True).astype('int32')
    d['illiquid_rank'] = d.groupby('date')['score'].rank(
        method='first', ascending=False).astype('int32')
    return d


def run(data_dir, output):
    data_dir, output = Path(data_dir), Path(output)
    manifest_path = data_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    complete = json.loads((data_dir / 'completion.json').read_text())
    if complete['status'] != 'download_complete' or manifest['smoke']:
        raise ValueError('Use the completed full dataset, not smoke test data')
    symbols, batch_size = manifest['symbols'], manifest['batch_size']
    count = (len(symbols) + batch_size - 1) // batch_size
    parts = [data_dir / 'market_data' / f'batch_{i:04d}.parquet'
             for i in range(1, count + 1)]
    if not all(p.is_file() for p in parts):
        raise FileNotFoundError('One or more Module 2 batches are missing')
    if set(parts) != set((data_dir / 'market_data').glob('*.parquet')):
        raise ValueError('Unexpected extra market data batches')

    spy_part = parts[symbols.index('SPY') // batch_size]
    spy = pd.read_parquet(spy_part, filters=[('symbol', '==', 'SPY')], columns=COLS)
    spy['date'] = pd.to_datetime(spy['date']).dt.normalize()
    spy = spy.sort_values('date').reset_index(drop=True)
    if (spy.empty or spy['date'].duplicated().any()
            or not spy['valid_bar'].eq(True).all()
            or not (np.isfinite(spy[['open', 'close']]) & spy[['open', 'close']].gt(0)).all().all()):
        raise ValueError('Invalid SPY benchmark or trading calendar')
    calendar = pd.DatetimeIndex(spy['date'], name='date')
    print(f'Trading sessions: {len(calendar):,} | Input batches: {count}', flush=True)
    print(f'Calendar: {calendar[0].date()} to {calendar[-1].date()}', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'completion.json').unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(prefix='liquidity_') as temp:
        work = Path(temp)
        stage = work / 'stage'
        final = work / 'eligible_features'
        final.mkdir()
        # Stage 1: bounded memory, process each 100-symbol batch separately.
        for b, part in enumerate(parts, 1):
            bars = pd.read_parquet(part, columns=COLS)
            features = compute_features(bars, calendar)
            print(f'Batch {b}/{count}: {len(features):,} eligible rows', flush=True)
            if not features.empty:
                for year, group in features.groupby(features['date'].dt.year):
                    folder = stage / str(year)
                    folder.mkdir(parents=True, exist_ok=True)
                    group.to_parquet(folder / f'batch_{b:04d}.parquet', index=False)
            del bars, features

        # Stage 2: combine all stocks within a year before ranking.
        daily_counts = []
        total = 0
        all_names = set()
        preview = None
        for folder in sorted(stage.glob('*')):
            frame = pd.concat([pd.read_parquet(p) for p in sorted(folder.glob('*.parquet'))],
                              ignore_index=True)
            ranked = rank_features(frame)
            del frame
            ranked.to_parquet(final / f'year_{folder.name}.parquet',
                              index=False, compression='zstd')
            daily_counts.append(ranked.groupby('date').size())
            total += len(ranked)
            all_names.update(ranked['symbol'].unique())
            latest = ranked[ranked['date'].eq(ranked['date'].max())]
            preview = latest.loc[(latest['liquid_rank'] <= 10) |
                                 (latest['illiquid_rank'] <= 10)].sort_values('score')
            print(f'Ranked {folder.name}: {len(ranked):,} rows', flush=True)
            del ranked, latest
        if not daily_counts:
            raise ValueError('No stocks meet the pre-specified eligibility rules')
        counts = pd.concat(daily_counts).reindex(calendar, fill_value=0).astype(int)
        counts = counts.rename('eligible_count').to_frame()
        counts['has_20_candidates'] = counts['eligible_count'].ge(20)
        counts.to_csv(work / 'daily_universe.csv')
        spy.to_parquet(work / 'benchmark.parquet', index=False)
        preview.to_csv(work / 'latest_rank_preview.csv', index=False)
        # Write final outputs to persistent storage. Marker is written last.
        dest = output / 'eligible_features'
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(final, dest)
        for name in ['daily_universe.csv', 'benchmark.parquet', 'latest_rank_preview.csv']:
            shutil.copy2(work / name, output / name)

    summary = {'status': 'liquidity_complete', 'input_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
               'input_batches': count, 'trading_days': len(calendar),
               'eligible_stock_days': total, 'ever_eligible_symbols': len(all_names),
               'days_with_at_least_20': int(counts['has_20_candidates'].sum()),
               'mean_daily_eligible': float(counts['eligible_count'].mean()),
               'first_eligible_date': str(counts.index[counts['eligible_count'].gt(0)][0].date()),
               'windows': list(WINDOWS), 'weights': list(WEIGHTS),
               'min_price': MIN_PRICE, 'min_adv': MIN_ADV}
    (output / 'completion.json').write_text(json.dumps(summary, indent=2))
    print('\nLIQUIDITY SUMMARY\n' + json.dumps(summary, indent=2))
    print('\nLatest ranking preview:')
    print(preview[['symbol', 'score', 'liquid_rank', 'illiquid_rank', 'adv20']].to_string(index=False))
    print('\nMODULE 3 COMPLETE:', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    run(args.data_dir, args.out or args.data_dir / 'liquidity')


if __name__ == '__main__':
    main()
