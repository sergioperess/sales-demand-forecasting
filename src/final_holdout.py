"""Lesson 14: fixed-origin holdout. Copy to src/final_holdout.py.
Run --audit first; run --confirm only after freezing the decision.
Assumes the Lesson 11/12 four historical features and preprocessing.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
KEYS = ['date', 'store_nbr', 'family']
CAT = ['store_nbr', 'family', 'day_of_week', 'month']
NUM = ['sales_lag_15', 'sales_lag_28', 'sales_roll_mean_7_shift15', 'sales_roll_std_7_shift15']
FEATURES = CAT + NUM
START = pd.Timestamp('2017-08-01')
END = pd.Timestamp('2017-08-15')
ORIGIN = START - pd.Timedelta(days=1)
PARAMS = dict(n_estimators=30, max_depth=16, min_samples_leaf=10,
              max_features=0.5, max_samples=0.1, bootstrap=True,
              random_state=42, n_jobs=2)
NAME = 'random_forest_rf2'


def assert_keys(frame):
    assert frame[KEYS].notna().all().all(), 'Null key'
    assert not frame.duplicated(KEYS).any(), 'Duplicate key'


def historical_lookup(history, keys, offsets):
    lookup = history.set_index(KEYS)['sales']
    columns = []
    for offset in offsets:
        query = keys[KEYS].copy()
        query['date'] = query['date'] - pd.Timedelta(days=offset)
        columns.append(lookup.reindex(pd.MultiIndex.from_frame(query)).to_numpy())
    return np.column_stack(columns)


def build_features(history, keys, origin):
    assert history['date'].max() <= origin
    assert keys['date'].min() > origin
    assert keys['date'].max() <= origin + pd.Timedelta(days=15)
    out = keys[KEYS].copy().reset_index(drop=True)
    out['day_of_week'] = out['date'].dt.day_of_week
    out['month'] = out['date'].dt.month
    out['sales_lag_15'] = historical_lookup(history, out, [15])[:, 0]
    out['sales_lag_28'] = historical_lookup(history, out, [28])[:, 0]
    window = pd.DataFrame(historical_lookup(history, out, range(15, 22)))
    complete = window.notna().all(axis=1)
    out['sales_roll_mean_7_shift15'] = window.mean(axis=1).where(complete)
    out['sales_roll_std_7_shift15'] = window.std(axis=1, ddof=1).where(complete)
    return out


def seasonal_naive(history, keys):
    lookup = history.set_index(KEYS)['sales']
    h = (keys['date'] - ORIGIN).dt.days
    query = keys[KEYS].copy()
    query['date'] = ORIGIN - pd.to_timedelta((7-h) % 7, unit='D')
    pred = lookup.reindex(pd.MultiIndex.from_frame(query)).to_numpy(dtype=float)
    missing = np.isnan(pred)
    medians = history.groupby(['store_nbr', 'family'])['sales'].median()
    fallback = medians.reindex(pd.MultiIndex.from_frame(keys[['store_nbr','family']])).to_numpy()
    pred = np.where(missing, fallback, pred)
    pred = np.where(np.isnan(pred), history['sales'].median(), pred)
    assert np.isfinite(pred).all()
    return np.maximum(pred, 0), int(missing.sum())


def load_training():
    # The source file can contain August labels. Filter immediately and do not
    # inspect/use them during preparation, selection or feature construction.
    clean = pd.read_csv(ROOT/'data/processed/train_clean.csv', usecols=KEYS+['sales'], parse_dates=['date'])
    history = clean.loc[clean['date'] < START].copy()
    del clean
    train = pd.read_csv(ROOT/'data/processed/train_features.csv',
                        usecols=list(dict.fromkeys(KEYS+FEATURES+['sales'])), parse_dates=['date'])
    train = train.loc[train['date'] < START].copy()
    for frame in (history, train):
        assert_keys(frame)
        assert np.isfinite(frame['sales']).all() and frame['sales'].ge(0).all()
    assert not train.empty and history['date'].max() == ORIGIN
    # Rebuild the last validation window using only information at its origin.
    sample = train.loc[train['date'].between('2017-07-17','2017-07-31')].reset_index(drop=True)
    assert sample['date'].nunique() == 15
    old_origin = pd.Timestamp('2017-07-16')
    rebuilt = build_features(history.loc[history['date'] <= old_origin], sample[KEYS], old_origin)
    for name in ['day_of_week','month'] + NUM:
        assert np.allclose(sample[name].to_numpy(dtype=float), rebuilt[name].to_numpy(dtype=float),
                           rtol=1e-5, atol=1e-5, equal_nan=True), f'Feature mismatch: {name}. Stop and reuse the exact Lesson 6 recipe.'
    # Training keys/targets must match the cleaned development data.
    a = train[KEYS+['sales']].sort_values(KEYS).reset_index(drop=True)
    b = history[KEYS+['sales']].sort_values(KEYS).reset_index(drop=True)
    assert len(a) == len(b) and a[KEYS].equals(b[KEYS]), 'Training key mismatch; investigate'
    assert np.allclose(a['sales'], b['sales'], rtol=1e-7, atol=1e-7), 'Training targets differ'
    return history, train


def metrics(actual, forecast):
    error = forecast - actual
    absolute = np.abs(error)
    denominator = np.abs(actual).sum()
    return dict(MAE=absolute.mean(), RMSE=np.sqrt(np.mean(error**2)),
                WAPE_pct=100*absolute.sum()/denominator if denominator else np.nan,
                bias_pct=100*error.sum()/denominator if denominator else np.nan)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--audit', action='store_true')
    group.add_argument('--confirm', action='store_true')
    args = parser.parse_args()
    reports = ROOT/'reports'
    models = ROOT/'models'
    reports.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    outputs = [reports/'final_selection.json', reports/'holdout_results.csv', reports/'holdout_predictions.csv', models/'final_rf2.joblib']
    if args.confirm and any(p.exists() for p in outputs):
        raise RuntimeError('A final-run artifact already exists. Preserve it; investigate rather than overwriting the test.')
    history, train = load_training()
    series = history.loc[history['date'] == ORIGIN, ['store_nbr','family']].drop_duplicates()
    keys = pd.DataFrame({'date': pd.date_range(START, END)}).merge(series, how='cross')
    assert_keys(keys)
    future = build_features(history, keys, ORIGIN)
    assert len(future) == len(series)*15
    print('Feature parity audit: PASS; training rows:', len(train), 'forecast rows:', len(future))
    print('Future feature missing percentages:\n', future[FEATURES].isna().mean()*100)
    if args.audit:
        print('Audit only: no model training or holdout scoring.')
        return
    # Freeze the choice BEFORE scoring. --confirm indicates the user has reviewed
    # Lesson 13 diagnostics and accepted RF2 and the experimental tolerance.
    decision = dict(model=NAME, params=PARAMS, features=FEATURES,
                    origin=str(ORIGIN.date()), holdout_start=str(START.date()),
                    holdout_end=str(END.date()),
                    selection_reason='RF2: validation WAPE 14.546318%; within 0.1 pp of RF1; lower fit time. Provisional tolerance accepted by user.',
                    baseline='seasonal_naive_fixed_origin', clipping='max(prediction, 0)',
                    rolling='7 calendar dates from t-21 through t-15; min_periods=7; sample SD',
                    sklearn_version=sklearn.__version__, pandas_version=pd.__version__)
    outputs[0].write_text(json.dumps(decision, indent=2), encoding='utf-8')
    preprocessor = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), NUM),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                          ('encoder', OneHotEncoder(handle_unknown='ignore', dtype=np.float32))]), CAT)
    ])
    model = Pipeline([('preprocessor', preprocessor), ('model', RandomForestRegressor(**PARAMS))])
    start = time.perf_counter()
    model.fit(train[FEATURES], train['sales'])
    fit_sec = time.perf_counter()-start
    raw = model.predict(future[FEATURES])
    assert np.isfinite(raw).all()
    rf = np.maximum(raw, 0)
    baseline, fallback_count = seasonal_naive(history, future[KEYS])
    predictions = future[KEYS].copy()
    predictions['rf_prediction_raw'] = raw
    predictions[NAME] = rf
    predictions['seasonal_naive'] = baseline
    # Access test labels only after the model and baseline forecasts are fixed.
    actual = pd.read_csv(ROOT/'data/processed/train_clean.csv', usecols=KEYS+['sales'], parse_dates=['date'])
    actual = actual.loc[actual['date'].between(START,END)].copy()
    assert_keys(actual)
    paired = predictions.merge(actual, on=KEYS, how='outer', validate='one_to_one', indicator=True)
    assert paired['_merge'].eq('both').all(), 'Holdout keys differ from expected grid. Do not silently drop rows.'
    paired = paired.drop(columns='_merge')
    y = paired['sales'].to_numpy(dtype=float)
    assert np.isfinite(y).all() and (y >= 0).all() and y.sum() > 0
    rows = []
    for name, seconds, fallback in [('seasonal_naive', 0, fallback_count), (NAME,fit_sec,0)]:
        rows.append(dict(model=name, **metrics(y, paired[name].to_numpy()), records=len(y), training_time_sec=seconds, fallback_rows=fallback))
        paired[f'{name}_error'] = paired[name]-paired['sales']
    results = pd.DataFrame(rows)
    base = results.loc[results['model']=='seasonal_naive','WAPE_pct'].iloc[0]
    results['gain_vs_baseline_pct'] = (base-results['WAPE_pct'])/base*100 if base else np.nan
    paired['horizon_day'] = (paired['date']-ORIGIN).dt.days
    results.to_csv(outputs[1], index=False)
    paired.to_csv(outputs[2], index=False)
    joblib.dump(model, outputs[3], compress=3)
    print(results.to_string(index=False))
    print('Final test recorded. Do not tune or choose a different model based on these results.')


if __name__ == '__main__':
    main()
