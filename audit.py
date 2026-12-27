"""Leakage-aware evaluation of drug-shortage classification on frozen snapshots.
Usage: python3 audit.py fda|famhp   (reads data/, writes out/)"""
import sys, json, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from scipy.sparse import hstack, csr_matrix
SEEDS = range(5)

def clf(y, seed):
    return xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, n_jobs=2, random_state=seed,
                             scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1))

def vec(kind, mf=200):
    if kind == 'tfidf':
        return TfidfVectorizer(max_features=mf, ngram_range=(1, 2), sublinear_tf=True, min_df=2, stop_words='english')
    return CountVectorizer(max_features=mf, stop_words='english', min_df=2)

def design(S, T, tr, te, kind):
    P, Q = [], []
    for s in T.values():
        v = vec(kind).fit(s.iloc[tr]); P.append(v.transform(s.iloc[tr])); Q.append(v.transform(s.iloc[te]))
    if S is not None:
        P.append(csr_matrix(S.iloc[tr].values)); Q.append(csr_matrix(S.iloc[te].values))
    return hstack(P).tocsr(), hstack(Q).tocsr()

def oof(y, g, S, T, kind, seed, grouped=True):
    o = np.zeros(len(y))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(y, y, g) if grouped else \
         StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)
    for tr, te in cv:
        Xtr, Xte = design(S, T, tr, te, kind)
        o[te] = clf(y[tr], seed).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    return o

def table(y, g, cfgs, grouped=True):
    rows, avg = [], {}
    for name, (S, T, kind) in cfgs.items():
        os_ = [oof(y, g, S, T, kind, s, grouped) for s in SEEDS]
        a = [roc_auc_score(y, o) for o in os_]; p = [average_precision_score(y, o) for o in os_]
        rows.append((name, np.mean(a), np.std(a), np.mean(p), np.std(p))); avg[name] = np.mean(os_, axis=0)
        print(f'  {name:46s} AUC {np.mean(a):.3f}+-{np.std(a):.3f} PR {np.mean(p):.3f}', flush=True)
    return pd.DataFrame(rows, columns=['config', 'AUC', 'AUC_sd', 'PR_AUC', 'PR_sd']), avg

def paired(y, g, avg, pairs, n=1000, seed=0):
    ug = pd.unique(g); idx = {u: np.where(g == u)[0] for u in ug}; rng = np.random.default_rng(seed); out = []
    for a, b in pairs:
        da, dp = [], []
        for _ in range(n):
            ii = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
            if y[ii].min() == y[ii].max(): continue
            da.append(roc_auc_score(y[ii], avg[a][ii]) - roc_auc_score(y[ii], avg[b][ii]))
            dp.append(average_precision_score(y[ii], avg[a][ii]) - average_precision_score(y[ii], avg[b][ii]))
        out.append((a, b, np.mean(da), *np.percentile(da, [2.5, 97.5]), np.mean(dp), *np.percentile(dp, [2.5, 97.5])))
        print(f'  {a} - {b}: AUC {out[-1][2]:+.3f} [{out[-1][3]:+.3f},{out[-1][4]:+.3f}] PR {out[-1][5]:+.3f} [{out[-1][6]:+.3f},{out[-1][7]:+.3f}]', flush=True)
    return pd.DataFrame(out, columns=['a', 'b', 'dAUC', 'lo', 'hi', 'dPR', 'plo', 'phi'])

# ---------------- FDA ----------------
def fda():
    d = pd.read_csv('data/fda_snapshot_2026-12-16.csv'); raw = json.load(open('data/fda_raw_2026-12-16.json'))
    raw = [x for x in raw if x.get('availability') in ('Available', 'Unavailable')]
    assert len(raw) == len(d) and all(str(a['generic_name']).lower() == str(b).lower() for a, b in zip(raw, d.generic_name))
    post = pd.to_datetime([x['initial_posting_date'] for x in raw], format='%m/%d/%Y')
    y = d.label_binary.values.astype(int); g = d.generic_name.str.lower().values
    t = lambda c: d[c].fillna('').astype(str)
    base = pd.get_dummies(d[['dosage_form', 'route', 'product_type']].fillna('NA').astype(str)).astype(float)
    cat = pd.get_dummies(d[['therapeutic_category']].fillna('NA').astype(str)).astype(float)
    upd = pd.get_dummies(d[['update_type']].fillna('NA').astype(str)).astype(float)
    T = {'brand': t('brand_name'), 'company': t('company_name'), 'substance': t('substance_name')}
    S0 = pd.concat([base, cat], axis=1); S1 = pd.concat([base, cat, upd], axis=1)
    out = {}
    for tag, S in [('without_update_type', S0), ('with_update_type', S1)]:
        print('FDA grouped CV,', tag, flush=True)
        cfgs = {'struct': (S, {}, 'count'), 'text only (count)': (None, T, 'count'), 'text only (tfidf)': (None, T, 'tfidf'),
                'struct+text (count)': (S, T, 'count'), 'struct+text (tfidf)': (S, T, 'tfidf')}
        tb, avg = table(y, g, cfgs); tb.to_csv(f'out/fda_grouped_{tag}.csv', index=False)
        pr = paired(y, g, avg, [('struct+text (count)', 'struct'), ('struct+text (tfidf)', 'struct'), ('text only (tfidf)', 'text only (count)')])
        pr.to_csv(f'out/fda_paired_{tag}.csv', index=False)
    print('FDA protocols (struct+text count, with category, no update_type)', flush=True)
    rows = []
    for name, mode in [('A bootstrap then random split', 'A'), ('B random split', 'B'), ('C split then bootstrap train', 'C'),
                       ('D group split', 'D'), ('E chronological 80/20', 'E')]:
        res = []
        for s in (SEEDS if mode != 'E' else [0]):
            rng = np.random.default_rng(s); n = len(y); ix = np.arange(n)
            if mode == 'A':
                bs = rng.choice(n, n); tr_, te_ = train_test_split(np.arange(n), test_size=.2, random_state=s, stratify=y[bs]); tr, te = bs[tr_], bs[te_]
            elif mode == 'B': tr, te = train_test_split(ix, test_size=.2, random_state=s, stratify=y)
            elif mode == 'C':
                tr, te = train_test_split(ix, test_size=.2, random_state=s, stratify=y); tr = rng.choice(tr, len(tr))
            elif mode == 'D':
                tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(ix, y, g))
            else:
                o = np.argsort(post.values, kind='stable'); k = int(.8 * n); tr, te = o[:k], o[k:]
            P, Q = [], []
            for sr in T.values():
                v = vec('count').fit(sr.iloc[tr]); P.append(v.transform(sr.iloc[tr])); Q.append(v.transform(sr.iloc[te]))
            P.append(csr_matrix(S0.iloc[tr].values)); Q.append(csr_matrix(S0.iloc[te].values))
            p = clf(y[tr], s).fit(hstack(P).tocsr(), y[tr]).predict_proba(hstack(Q).tocsr())[:, 1]
            res.append((roc_auc_score(y[te], p), average_precision_score(y[te], p), f1_score(y[te], p > .5, average='macro')))
        r = np.array(res); rows.append((name, r[:, 0].mean(), r[:, 0].std(), r[:, 1].mean(), r[:, 2].mean(), len(res)))
        print(f'  {name:32s} AUC {r[:,0].mean():.3f}+-{r[:,0].std():.3f} PR {r[:,1].mean():.3f}', flush=True)
    pd.DataFrame(rows, columns=['protocol', 'AUC', 'AUC_sd', 'PR_AUC', 'F1_macro', 'n_runs']).to_csv('out/fda_protocols.csv', index=False)



def fda_extra():
    import shap
    from sklearn.metrics import brier_score_loss
    d = pd.read_csv('data/fda_snapshot_2026-12-16.csv'); raw = json.load(open('data/fda_raw_2026-12-16.json'))
    raw = [x for x in raw if x.get('availability') in ('Available', 'Unavailable')]
    post = pd.to_datetime([x['initial_posting_date'] for x in raw], format='%m/%d/%Y')
    y = d.label_binary.values.astype(int); g = d.generic_name.str.lower().values
    t = lambda c: d[c].fillna('').astype(str)
    base = pd.get_dummies(d[['dosage_form', 'route', 'product_type']].fillna('NA').astype(str)).astype(float)
    cat = pd.get_dummies(d[['therapeutic_category']].fillna('NA').astype(str)).astype(float)
    upd = pd.get_dummies(d[['update_type']].fillna('NA').astype(str)).astype(float)
    T = {'brand': t('brand_name'), 'company': t('company_name'), 'substance': t('substance_name')}
    # history features: only strictly earlier postings of the same company / generic
    H = pd.DataFrame(index=d.index)
    for key, col in [('company', d.company_name.fillna('').str.lower()), ('generic', pd.Series(g))]:
        cnt, gap = [], []
        for i in range(len(d)):
            m = (col.values == col.values[i]) & (post.values < post.values[i])
            cnt.append(m.sum()); gap.append((post[i] - post[m].max()).days if m.any() else -1)
        H[key + '_prior_n'] = cnt; H[key + '_gap_days'] = gap
    S0 = pd.concat([base, cat], axis=1); S0H = pd.concat([S0, H], axis=1); S1 = pd.concat([S0, upd], axis=1); S1H = pd.concat([S1, H], axis=1)
    cf = {'no update_type: struct+text': (S0, T), 'no update_type: struct+text+history': (S0H, T),
          'no update_type: struct+history': (S0H, {}), 'history only': (H, {}),
          'with update_type: struct+text': (S1, T), 'with update_type: struct+text+history': (S1H, T)}
    order = np.argsort(post.values, kind='stable'); n = len(y); rows = []
    for name, (S, TT) in cf.items():
        a, p = [], []
        for frac in (.6, .7, .8, .9):
            k = int(frac * n); tr, te = order[:k], order[k:]
            Xtr, Xte = design(S, TT, tr, te, 'count'); pr = clf(y[tr], 0).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
            a.append(roc_auc_score(y[te], pr)); p.append(average_precision_score(y[te], pr))
        gc = [roc_auc_score(y, oof(y, g, S, TT, 'count', s)) for s in SEEDS]
        rows.append((name, *a, np.mean(a), np.mean(p), np.mean(gc), np.std(gc)))
        print(f'  {name:40s} time-split AUC {np.round(a,3)} mean {np.mean(a):.3f} | grouped CV {np.mean(gc):.3f}+-{np.std(gc):.3f}', flush=True)
    pd.DataFrame(rows, columns=['config', 'a60', 'a70', 'a80', 'a90', 'mean_time_AUC', 'mean_time_PR', 'grouped_AUC', 'grouped_sd']).to_csv('out/fda_history.csv', index=False)
    print('FDA SHAP (struct+text, no update_type, grouped folds)', flush=True)
    acc = {}
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(y, y, g):
        P, Q, nm = [], [], []
        for k, sr in T.items():
            v = vec('count').fit(sr.iloc[tr]); P.append(v.transform(sr.iloc[tr])); Q.append(v.transform(sr.iloc[te])); nm += [k + ':' + w for w in v.get_feature_names_out()]
        P.append(csr_matrix(S0.iloc[tr].values)); Q.append(csr_matrix(S0.iloc[te].values)); nm += list(S0.columns)
        m = clf(y[tr], 0).fit(hstack(P).tocsr(), y[tr]); Xte = hstack(Q).tocsr()
        for a_, b_ in zip(nm, np.abs(shap.TreeExplainer(m).shap_values(Xte)).mean(0)): acc[a_] = acc.get(a_, 0) + b_ / 5
    sv = pd.Series(acc).sort_values(ascending=False); sv.to_csv('out/fda_shap_features.csv')
    grp = sv.groupby(lambda z: z.split(':')[0] if ':' in z else ('category' if z.startswith('therapeutic') else 'struct')).sum()
    grp = (grp / grp.sum()).round(3); grp.to_csv('out/fda_shap_groups.csv'); print(grp.to_string()); print(sv.head(12).round(3).to_string())
    print('FDA calibration (unweighted XGB, struct+text, no update_type)', flush=True)
    os_ = []
    for s in SEEDS:
        o = np.zeros(n)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(y, y, g):
            Xtr, Xte = design(S0, T, tr, te, 'count')
            o[te] = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, n_jobs=2, random_state=s).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        os_.append(o)
    o = np.mean(os_, axis=0); print(f'  Brier {np.mean([brier_score_loss(y, z) for z in os_]):.3f} (base rate {y.mean():.3f}, constant-prediction Brier {y.mean()*(1-y.mean()):.3f})')
    cal = pd.DataFrame({'p': o, 'y': y}).groupby(pd.qcut(o, 5, duplicates='drop'), observed=True).mean().round(3); cal.to_csv('out/fda_calibration.csv'); print(cal.to_string())

# ---------------- FAMHP ----------------
def famhp():
    d = pd.read_csv('data/famhp_snapshot_2026-12-16.csv')
    y = d.label.values.astype(int); g = d.substances_en.fillna('').str.lower().replace('', 'unknown').values
    t = lambda c: d[c].fillna('').astype(str)
    atc = pd.get_dummies(d[['atc_level1', 'atc_level2']].fillna('NA').astype(str)).astype(float)
    dates = pd.get_dummies(d[['start_year', 'start_month']].astype(str)).astype(float)
    Sd = pd.concat([atc, dates], axis=1)
    F = {'name': t('prescriptionName'), 'company': t('packCompanyName'), 'substance': t('substances_en'), 'atc name': t('atc_text')}
    R = dict(F, reason=t('notificationReason'))
    print('FAMHP random CV with dates (old protocol)', flush=True)
    tb, _ = table(y, g, {'struct': (Sd, {}, 'count'), 'struct+text tfidf': (Sd, R, 'tfidf'), 'struct+text count': (Sd, R, 'count')}, grouped=False)
    tb.to_csv('out/famhp_random_dates.csv', index=False)
    for tag, T in [('with_reason', R), ('static', F)]:
        print('FAMHP grouped CV, no dates,', tag, flush=True)
        cfgs = {'struct': (atc, {}, 'count'), 'text only (count)': (None, T, 'count'), 'struct+text (tfidf)': (atc, T, 'tfidf'),
                'struct+text (count)': (atc, T, 'count')}
        tb, avg = table(y, g, cfgs); tb.to_csv(f'out/famhp_grouped_{tag}.csv', index=False)
        pr = paired(y, g, avg, [('struct+text (tfidf)', 'struct'), ('struct+text (count)', 'struct'), ('struct+text (tfidf)', 'struct+text (count)')])
        pr.to_csv(f'out/famhp_paired_{tag}.csv', index=False)
    print('FAMHP field ablation (count, ATC struct, grouped)', flush=True)
    cf = {'struct only': (atc, {}, 'count')}
    for k in R: cf['+ ' + k + ' only'] = (atc, {k: R[k]}, 'count')
    cf['static all'] = (atc, F, 'count')
    for k in ['company', 'name']: cf['static minus ' + k] = (atc, {a: b for a, b in F.items() if a != k}, 'count')
    cf['all incl. reason'] = (atc, R, 'count')
    tb, _ = table(y, g, cf); tb.to_csv('out/famhp_ablation.csv', index=False)

def famhp_duration():
    """Replication of the published duration-regression pipeline, with the hyperparameters of our own earlier notebook
    (40 bag-of-words terms per text field, min_df 3, XGBoost depth 5, 500 trees, model seed 42)."""
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    from xgboost import XGBRegressor
    d = pd.read_csv('data/famhp_snapshot_2026-12-16.csv')
    sd_ = pd.to_datetime(d.startDate, errors='coerce', utc=True); pe = pd.to_datetime(d.presumedEndDate, errors='coerce', utc=True)
    dur = (pe - sd_).dt.days; dd = d.loc[dur.notna()].copy().reset_index(drop=True); y = dur[dur.notna()].values.astype(float)
    print('duration rows', len(dd), 'notification ids', dd.id.nunique(), 'company-level events', pd.Series((dd.startDate.astype(str) + '|' + dd.presumedEndDate.astype(str) + '|' + dd.packCompanyName.astype(str))).nunique(), 'substances', dd.substances_en.nunique(), 'median', np.median(y), flush=True)
    parts = {c: LabelEncoder().fit_transform(dd[c].fillna('unknown').astype(str)) for c in ['prescriptionName', 'packCompanyName', 'notificationStatus']}
    s = pd.to_datetime(dd.startDate, utc=True); parts['year'], parts['month'], parts['day'] = s.dt.year.values, s.dt.month.values, s.dt.day.values
    Xc = pd.DataFrame(parts)
    def bow(col, p):
        cv = CountVectorizer(max_features=40, min_df=3, stop_words='english'); m = cv.fit_transform(dd[col].fillna('').astype(str))
        return pd.DataFrame(m.toarray(), columns=[p + '_' + w for w in cv.get_feature_names_out()])
    Xf = pd.concat([Xc, bow('notificationReason', 'Reason'), bow('impactString', 'Impact')], axis=1)
    g_sub = dd.substances_en.fillna('').str.lower().replace('', 'unknown').values; g_evt = (dd.startDate.astype(str) + '|' + dd.presumedEndDate.astype(str) + '|' + dd.packCompanyName.astype(str)).values  # event = one company, same start and expected end date
    reg = lambda sd: XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.1, subsample=0.9, random_state=42, n_jobs=2, verbosity=0)
    sc = lambda a, b: (r2_score(a, b), mean_absolute_error(a, b), float(np.sqrt(mean_squared_error(a, b))))
    order = np.argsort(s.values, kind='stable'); n = len(y)
    def run(X, mode, seed):
        rng = np.random.default_rng(seed); ix = np.arange(n)
        if mode == 'A':
            idx = rng.integers(0, n, 11000); Xa, ya = X.iloc[idx].reset_index(drop=True), y[idx]
            tr, te = train_test_split(np.arange(11000), test_size=.2, random_state=seed, shuffle=True)
            return sc(ya[te], reg(seed).fit(Xa.iloc[tr], ya[tr]).predict(Xa.iloc[te]))
        if mode == 'C':
            tr, te = train_test_split(ix, test_size=.2, random_state=seed, shuffle=True); idx = rng.choice(tr, 8800, replace=True)
            return sc(y[te], reg(seed).fit(X.iloc[idx], y[idx]).predict(X.iloc[te]))
        if mode == 'B': tr, te = train_test_split(ix, test_size=.2, random_state=seed, shuffle=True)
        elif mode == 'D': tr, te = next(GroupShuffleSplit(1, test_size=.2, random_state=seed).split(X, y, g_sub))
        elif mode == 'G': tr, te = next(GroupShuffleSplit(1, test_size=.2, random_state=seed).split(X, y, g_evt))
        else: k = int(.8 * n); tr, te = order[:k], order[k:]
        return sc(y[te], reg(seed).fit(X.iloc[tr], y[tr]).predict(X.iloc[te]))
    protos = [('A bootstrap then random split (with text)', Xf, 'A'), ('A2 same, without Reason/Impact text', Xc, 'A'),
              ('B random split, no bootstrap', Xf, 'B'), ('C split first, bootstrap train only', Xf, 'C'),
              ('G group split by notification event', Xf, 'G'), ('D group split by active substance', Xf, 'D'),
              ('E chronological 80/20', Xf, 'E')]
    rows = []
    for name, X, mode in protos:
        r = np.array([run(X, mode, sd) for sd in (range(10) if mode != 'E' else [0])])
        rows.append((name, r[:, 0].mean(), r[:, 0].std(), r[:, 1].mean(), r[:, 2].mean(), len(r)))
        print(f'  {name:44s} R2 {r[:,0].mean():.3f}+-{r[:,0].std():.3f} MAE {r[:,1].mean():.1f} RMSE {r[:,2].mean():.1f}', flush=True)
    # baselines (predict training median / mean) under random and chronological split
    for tag in ['random', 'chronological']:
        out = []
        for sd in (range(10) if tag == 'random' else [0]):
            tr, te = train_test_split(np.arange(n), test_size=.2, random_state=sd) if tag == 'random' else (order[:int(.8*n)], order[int(.8*n):])
            out.append((sc(y[te], np.full(len(te), np.median(y[tr]))), sc(y[te], np.full(len(te), y[tr].mean()))))
        print(f'  baseline ({tag}) median: R2 {np.mean([o[0][0] for o in out]):.3f} MAE {np.mean([o[0][1] for o in out]):.1f}; mean: R2 {np.mean([o[1][0] for o in out]):.3f} MAE {np.mean([o[1][1] for o in out]):.1f}', flush=True)
    pd.DataFrame(rows, columns=['protocol', 'R2', 'R2_sd', 'MAE', 'RMSE', 'n_runs']).to_csv('out/famhp_duration.csv', index=False)

def famhp_extra():
    import shap
    from sklearn.metrics import brier_score_loss
    d = pd.read_csv('data/famhp_snapshot_2026-12-16.csv')
    y = d.label.values.astype(int); g = d.substances_en.fillna('').str.lower().replace('', 'unknown').values
    t = lambda c: d[c].fillna('').astype(str)
    atc = pd.get_dummies(d[['atc_level1', 'atc_level2']].fillna('NA').astype(str)).astype(float)
    F = {'name': t('prescriptionName'), 'company': t('packCompanyName'), 'substance': t('substances_en'), 'atc name': t('atc_text')}
    print('FAMHP SHAP (static text + ATC, no dates, no reason; grouped folds, seed 0)', flush=True)
    acc = {}
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(y, y, g):
        P, Q, nm = [], [], []
        for k, sr in F.items():
            v = vec('count').fit(sr.iloc[tr]); P.append(v.transform(sr.iloc[tr])); Q.append(v.transform(sr.iloc[te])); nm += [k + ':' + w for w in v.get_feature_names_out()]
        P.append(csr_matrix(atc.iloc[tr].values)); Q.append(csr_matrix(atc.iloc[te].values)); nm += list(atc.columns)
        m = clf(y[tr], 0).fit(hstack(P).tocsr(), y[tr]); Xte = hstack(Q).tocsr()
        for a_, b_ in zip(nm, np.abs(shap.TreeExplainer(m).shap_values(Xte)).mean(0)): acc[a_] = acc.get(a_, 0) + b_ / 5
    sv = pd.Series(acc).sort_values(ascending=False); sv.to_csv('out/famhp_shap_features.csv')
    grp = sv.groupby(lambda z: z.split(':')[0] if ':' in z else 'atc struct').sum(); grp = (grp / grp.sum()).round(3); grp.to_csv('out/famhp_shap_groups.csv')
    print(grp.to_string()); print(sv.head(12).round(3).to_string())
    print('FAMHP calibration (unweighted XGB, same features, grouped CV, 3 seeds)', flush=True)
    os_ = []
    for sd in range(3):
        o = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(y, y, g):
            Xtr, Xte = design(atc, F, tr, te, 'count')
            o[te] = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, n_jobs=2, random_state=sd).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        os_.append(o)
    o = np.mean(os_, axis=0)
    print(f'  AUC {np.mean([roc_auc_score(y, z) for z in os_]):.3f} PR-AUC {np.mean([average_precision_score(y, z) for z in os_]):.3f} Brier {np.mean([brier_score_loss(y, z) for z in os_]):.3f} (constant-prediction Brier {y.mean()*(1-y.mean()):.3f})')
    cal = pd.DataFrame({'p': o, 'y': y}).groupby(pd.qcut(o, 10, duplicates='drop'), observed=True).mean().round(3); cal.to_csv('out/famhp_calibration.csv'); print(cal.to_string())

def famhp_protocols():
    """Protocols A-D on the FAMHP status classification (same definitions as for FDA). Protocol E is not defined:
    every date field (start, creation, publication, last modification) is missing for ~60% of negative rows and for no positive row."""
    d = pd.read_csv('data/famhp_snapshot_2026-12-16.csv')
    y = d.label.values.astype(int); g = d.substances_en.fillna('').str.lower().replace('', 'unknown').values; n = len(y)
    t = lambda c: d[c].fillna('').astype(str)
    atc = pd.get_dummies(d[['atc_level1', 'atc_level2']].fillna('NA').astype(str)).astype(float)
    dates = pd.get_dummies(d[['start_year', 'start_month']].astype(str)).astype(float)
    F = {'name': t('prescriptionName'), 'company': t('packCompanyName'), 'substance': t('substances_en'), 'atc name': t('atc_text')}
    R = dict(F, reason=t('notificationReason'))
    sets = [('static: ATC + static text, no dates', atc, F), ('original-style: ATC + dates + text incl. reason', pd.concat([atc, dates], axis=1), R)]
    rows = []
    for fs, S, T in sets:
        print('FAMHP protocols,', fs, flush=True)
        for name, mode in [('A bootstrap then random split', 'A'), ('B random split', 'B'), ('C split then bootstrap train', 'C'), ('D group split by substance', 'D')]:
            res = []
            for s_ in SEEDS:
                rng = np.random.default_rng(s_); ix = np.arange(n)
                if mode == 'A':
                    bs = rng.choice(n, n); tr_, te_ = train_test_split(np.arange(n), test_size=.2, random_state=s_, stratify=y[bs]); tr, te = bs[tr_], bs[te_]
                elif mode == 'B': tr, te = train_test_split(ix, test_size=.2, random_state=s_, stratify=y)
                elif mode == 'C':
                    tr, te = train_test_split(ix, test_size=.2, random_state=s_, stratify=y); tr = rng.choice(tr, len(tr))
                else: tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=s_).split(ix, y, g))
                Xtr, Xte = design(S, T, tr, te, 'count')
                p = clf(y[tr], s_).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
                res.append((roc_auc_score(y[te], p), average_precision_score(y[te], p), y[te].mean(), len(set(g[te]) & set(g[tr])) / max(len(set(g[te])), 1)))
            r = np.array(res); rows.append((fs, name, r[:, 0].mean(), r[:, 0].std(), r[:, 1].mean(), r[:, 1].std(), r[:, 2].mean(), r[:, 3].mean()))
            print(f'  {name:32s} AUC {r[:,0].mean():.3f}+-{r[:,0].std():.3f} PR {r[:,1].mean():.3f}+-{r[:,1].std():.3f} test prev {r[:,2].mean():.3f} share of test substances also in train {r[:,3].mean():.2f}', flush=True)
    pd.DataFrame(rows, columns=['feature_set', 'protocol', 'AUC', 'AUC_sd', 'PR_AUC', 'PR_sd', 'test_prevalence', 'substance_overlap']).to_csv('out/famhp_protocols.csv', index=False)

def famhp_ties():
    """Sensitivity of the FAMHP duration result under protocol E (chronological 80/20) to the order of rows with identical start dates.
    Same features and model as famhp_duration; only the tie order inside the sort by start date changes."""
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    from xgboost import XGBRegressor
    d = pd.read_csv('data/famhp_snapshot_2026-12-16.csv')
    sd_ = pd.to_datetime(d.startDate, errors='coerce', utc=True); pe = pd.to_datetime(d.presumedEndDate, errors='coerce', utc=True)
    dur = (pe - sd_).dt.days; dd = d.loc[dur.notna()].copy().reset_index(drop=True); y = dur[dur.notna()].values.astype(float)
    parts = {c: LabelEncoder().fit_transform(dd[c].fillna('unknown').astype(str)) for c in ['prescriptionName', 'packCompanyName', 'notificationStatus']}
    s = pd.to_datetime(dd.startDate, utc=True); parts['year'], parts['month'], parts['day'] = s.dt.year.values, s.dt.month.values, s.dt.day.values
    Xc = pd.DataFrame(parts)
    def bow(col, p):
        cv = CountVectorizer(max_features=40, min_df=3, stop_words='english'); m = cv.fit_transform(dd[col].fillna('').astype(str))
        return pd.DataFrame(m.toarray(), columns=[p + '_' + w for w in cv.get_feature_names_out()])
    Xf = pd.concat([Xc, bow('notificationReason', 'Reason'), bow('impactString', 'Impact')], axis=1)
    n = len(y); k = int(.8 * n); sv = np.sort(s.values)
    print('duration rows', n, 'distinct start dates', s.nunique(), 'split index', k, 'last training date', str(sv[k - 1])[:10], 'first test date', str(sv[k])[:10],
          'rows sharing the first test date', int((s.values == sv[k]).sum()), flush=True)
    reg = lambda: XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.1, subsample=0.9, random_state=42, n_jobs=2, verbosity=0)
    def score(oo):
        tr, te = oo[:k], oo[k:]; p = reg().fit(Xf.iloc[tr], y[tr]).predict(Xf.iloc[te])
        return r2_score(y[te], p), mean_absolute_error(y[te], p), float(np.sqrt(mean_squared_error(y[te], p)))
    rows = [('file order (as in famhp_duration)',) + score(np.argsort(s.values, kind='stable')),
            ('reverse file order',) + score(np.lexsort((np.arange(n)[::-1], s.values)))]
    for sd in range(10):
        tie = np.random.default_rng(sd).random(n); rows.append((f'random tie order, seed {sd}',) + score(np.lexsort((tie, s.values))))
    out = pd.DataFrame(rows, columns=['tie_order', 'R2', 'MAE', 'RMSE']); out.to_csv('out/famhp_ties.csv', index=False)
    for r in rows: print(f'  {r[0]:38s} R2 {r[1]:.3f} MAE {r[2]:.1f} RMSE {r[3]:.1f}', flush=True)
    rr = out[out.tie_order.str.startswith('random')].R2
    print(f'  random tie orders: R2 min {rr.min():.3f} max {rr.max():.3f}', flush=True)

# ---------------- robustness: SHAP over seeds, second model families ----------------
def _fda_inputs():
    d = pd.read_csv('data/fda_snapshot_2026-12-16.csv'); raw = json.load(open('data/fda_raw_2026-12-16.json'))
    raw = [x for x in raw if x.get('availability') in ('Available', 'Unavailable')]
    post = pd.to_datetime([x['initial_posting_date'] for x in raw], format='%m/%d/%Y')
    y = d.label_binary.values.astype(int); g = d.generic_name.str.lower().values
    t = lambda c: d[c].fillna('').astype(str)
    base = pd.get_dummies(d[['dosage_form', 'route', 'product_type']].fillna('NA').astype(str)).astype(float)
    cat = pd.get_dummies(d[['therapeutic_category']].fillna('NA').astype(str)).astype(float)
    T = {'brand': t('brand_name'), 'company': t('company_name'), 'substance': t('substance_name')}
    return y, g, pd.concat([base, cat], axis=1), T, post

def _famhp_inputs():
    d = pd.read_csv('data/famhp_snapshot_2026-12-16.csv')
    y = d.label.values.astype(int); g = d.substances_en.fillna('').str.lower().replace('', 'unknown').values
    t = lambda c: d[c].fillna('').astype(str)
    atc = pd.get_dummies(d[['atc_level1', 'atc_level2']].fillna('NA').astype(str)).astype(float)
    F = {'name': t('prescriptionName'), 'company': t('packCompanyName'), 'substance': t('substances_en'), 'atc name': t('atc_text')}
    return y, g, atc, F

def shap_seeds():
    """SHAP group shares (share of mean |SHAP|) over five seeds (fold split and model seed), same settings as fda_extra / famhp_extra."""
    import shap
    res = {}
    y, g, S0, T, _ = _fda_inputs()
    grp_f = lambda z: z.split(':')[0] if ':' in z else ('category' if z.startswith('therapeutic') else 'struct')
    y2, g2, atc, F = _famhp_inputs()
    grp_m = lambda z: z.split(':')[0] if ':' in z else 'atc struct'
    for name, yy, gg, S, TT, fn in [('fda', y, g, S0, T, grp_f), ('famhp', y2, g2, atc, F, grp_m)]:
        rows = []
        for sd in SEEDS:
            acc = {}
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(yy, yy, gg):
                P, Q, nm = [], [], []
                for k, sr in TT.items():
                    v = vec('count').fit(sr.iloc[tr]); P.append(v.transform(sr.iloc[tr])); Q.append(v.transform(sr.iloc[te])); nm += [k + ':' + w for w in v.get_feature_names_out()]
                P.append(csr_matrix(S.iloc[tr].values)); Q.append(csr_matrix(S.iloc[te].values)); nm += list(S.columns)
                m = clf(yy[tr], sd).fit(hstack(P).tocsr(), yy[tr]); Xte = hstack(Q).tocsr()
                for a_, b_ in zip(nm, np.abs(shap.TreeExplainer(m).shap_values(Xte)).mean(0)): acc[a_] = acc.get(a_, 0) + b_ / 5
            sv = pd.Series(acc); gr = sv.groupby(fn).sum(); gr = gr / gr.sum(); rows.append(gr.rename(sd))
            print(f'  {name} seed {sd}: ' + ', '.join(f'{k} {v:.3f}' for k, v in gr.sort_values(ascending=False).items()), flush=True)
        tb = pd.concat(rows, axis=1); out = pd.DataFrame({'mean': tb.mean(1), 'sd': tb.std(1, ddof=0), 'min': tb.min(1), 'max': tb.max(1)}).sort_values('mean', ascending=False).round(3)
        out.to_csv(f'out/{name}_shap_groups_seeds.csv'); print(name, 'SHAP groups over 5 seeds'); print(out.to_string(), flush=True)
        print(f'  largest group per seed: {[tb[c].idxmax() for c in tb.columns]}', flush=True)

def _model(kind, y, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MaxAbsScaler
    if kind == 'logreg': return make_pipeline(MaxAbsScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000))
    return RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample', min_samples_leaf=1, n_jobs=2, random_state=seed)

def _oof_m(kind, y, g, S, T, seed):
    o = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(y, y, g):
        Xtr, Xte = design(S, T, tr, te, 'count'); o[te] = _model(kind, y[tr], seed).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    return o

def _protocols_m(kind, y, g, S, T, post=None):
    n = len(y); rows = []
    modes = [('A bootstrap then random split', 'A'), ('B random split', 'B'), ('C split then bootstrap train', 'C'), ('D group split', 'D')]
    if post is not None: modes.append(('E chronological 80/20', 'E'))
    for name, mode in modes:
        res = []
        for s in (SEEDS if mode != 'E' else [0]):
            rng = np.random.default_rng(s); ix = np.arange(n)
            if mode == 'A':
                bs = rng.choice(n, n); tr_, te_ = train_test_split(np.arange(n), test_size=.2, random_state=s, stratify=y[bs]); tr, te = bs[tr_], bs[te_]
            elif mode == 'B': tr, te = train_test_split(ix, test_size=.2, random_state=s, stratify=y)
            elif mode == 'C':
                tr, te = train_test_split(ix, test_size=.2, random_state=s, stratify=y); tr = rng.choice(tr, len(tr))
            elif mode == 'D': tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(ix, y, g))
            else:
                o = np.argsort(post.values, kind='stable'); k = int(.8 * n); tr, te = o[:k], o[k:]
            Xtr, Xte = design(S, T, tr, te, 'count')
            p = _model(kind, y[tr], s).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
            res.append((roc_auc_score(y[te], p), average_precision_score(y[te], p)))
        r = np.array(res); rows.append((name, r[:, 0].mean(), r[:, 0].std(), r[:, 1].mean()))
        print(f'    {name:32s} AUC {r[:,0].mean():.3f}+-{r[:,0].std():.3f} PR {r[:,1].mean():.3f}', flush=True)
    return rows

def second_models():
    """Main classification comparisons repeated with two other model families (L2 logistic regression, random forest):
    protocols A-D (E for FDA) and text versus structured features under grouped CV with paired group bootstrap."""
    y, g, S0, T, post = _fda_inputs(); y2, g2, atc, F = _famhp_inputs()
    prot, pair = [], []
    for kind in ['logreg', 'rf']:
        for ds, yy, gg, S, TT, po in [('FDA', y, g, S0, T, post), ('FAMHP', y2, g2, atc, F, None)]:
            print(f'{kind}, {ds}: protocols', flush=True)
            for r in _protocols_m(kind, yy, gg, S, TT, po): prot.append((kind, ds) + r)
            print(f'{kind}, {ds}: grouped CV, struct vs struct+text (5 seeds)', flush=True)
            os_ = {'struct': [_oof_m(kind, yy, gg, S, {}, s) for s in SEEDS], 'struct+text': [_oof_m(kind, yy, gg, S, TT, s) for s in SEEDS]}
            avg = {k: np.mean(v, axis=0) for k, v in os_.items()}
            a = {k: [roc_auc_score(yy, o) for o in v] for k, v in os_.items()}
            pr = paired(yy, gg, avg, [('struct+text', 'struct')])
            for k in a: print(f'    {k:12s} grouped AUC {np.mean(a[k]):.3f}+-{np.std(a[k]):.3f}', flush=True)
            pair.append((kind, ds, np.mean(a['struct']), np.mean(a['struct+text']), pr.dAUC[0], pr.lo[0], pr.hi[0]))
    pd.DataFrame(prot, columns=['model', 'dataset', 'protocol', 'AUC', 'AUC_sd', 'PR_AUC']).to_csv('out/second_models_protocols.csv', index=False)
    pd.DataFrame(pair, columns=['model', 'dataset', 'AUC_struct', 'AUC_struct_text', 'dAUC', 'lo', 'hi']).to_csv('out/second_models_text_vs_struct.csv', index=False)

if __name__ == '__main__':
    {'fda': fda, 'fda_extra': fda_extra, 'famhp': famhp, 'famhp_extra': famhp_extra, 'famhp_duration': famhp_duration, 'famhp_protocols': famhp_protocols, 'famhp_ties': famhp_ties,
     'shap_seeds': shap_seeds, 'second_models': second_models}[sys.argv[1]]()
