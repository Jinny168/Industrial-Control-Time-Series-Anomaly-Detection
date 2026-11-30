# -*- coding: utf-8 -*-
"""v3.0 因果压力测试：时标错位 -> 工控观测重索引 -> 行为侧伪残差/掩没。

设计要点
- 强交叉耦合因子模型：4 个潜在因子经 12x4 混合矩阵生成 12 维工控量，
  用于让“跨通道时间对齐”成为可观测的结构约束。
- T 干预：时标通道阶跃 + 对通道 1/4/8 按 1 个采样点重索引；
  这不是现场物理传播模型，而是“时间戳错位使同一行数据来自不同真实时刻”的合成因果通路。
- B 干预：在通道 1/4/8 注入同步脉冲，弱幅 0.3、强幅 2.0。
- 2x2 因子：N / T / B / T+B；4 个区块 x 5 个种子。
"""
import os, json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from . import detector as sd

N = 20000
D = 12
K = 4
N_TRAIN = 8000
N_CALIB = 4000
BLOCKS = [(12000, 12600), (13200, 13800), (14400, 15000), (15600, 16200)]
SHIFT_DIMS = [1, 4, 8]
SHIFT_OFF = [1, 1, 1]
B_DIMS = [1, 4, 8]
B_WEAK = 0.3
B_STRONG = 2.0
ALPHA = 0.10

# 固定因子耦合矩阵：谱半径压到 0.92
A_BASE = np.array([
    [0.86, 0.10, 0.04, 0.02],
    [0.06, 0.82, 0.10, 0.03],
    [0.03, 0.08, 0.84, 0.09],
    [0.02, 0.04, 0.10, 0.82],
])
A_BASE = A_BASE * 0.92 / max(abs(np.linalg.eigvals(A_BASE)))
W_FIXED = np.random.default_rng(42).normal(0, 1, (K, D))

def generate_factor_series(seed):
    rng = np.random.default_rng(seed)
    F = np.zeros((N, K)); F[0] = rng.normal(0, 1, K)
    for t in range(1, N):
        F[t] = A_BASE @ F[t - 1] + rng.normal(0, 0.25, K)
    W = W_FIXED
    X = F @ W + rng.normal(0, 0.05, (N, D))
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    return X

def reindex_block(Xs, s, e):
    Xb = Xs[s:e].copy()
    for d, off in zip(SHIFT_DIMS, SHIFT_OFF):
        idx = np.clip(np.arange(s, e) + off, 0, N - 1)
        Xb[:, d] = Xs[idx, d]
    Xs[s:e] = Xb

def add_behavior(Xs, s, e, amp):
    L = e - s
    tt = np.arange(L) / L
    pulse = amp * np.sin(2 * np.pi * 6 * tt)
    for d in B_DIMS:
        Xs[s:e, d] += pulse

def inject_timing(clk, cn0, pr, s, e):
    c, n, p = clk.copy(), cn0.copy(), pr.copy()
    c[s:e] += 8.0
    n[s:e] -= 6.0
    p[s:e] += 5.0
    return c, n, p

def fit_and_score(seed):
    rng = np.random.default_rng(seed + 1000)
    sd.rng = rng
    X = generate_factor_series(seed)
    clk, cn0, pr, base_std = sd.generate_timing_features()

    train_idx = np.arange(0, N_TRAIN)
    calib_idx = np.arange(N_TRAIN, N_TRAIN + N_CALIB)

    mu = X[train_idx].mean(0)
    sdv = X[train_idx].std(0) + 1e-9
    Z = (X - mu) / sdv
    pca = PCA(n_components=sd.PCA_COMP, random_state=seed).fit(Z[train_idx])
    rec = pca.inverse_transform(pca.transform(Z))
    beh = np.linalg.norm(Z - rec, axis=1)
    beh_n = beh / (beh[train_idx].std() + 1e-9)

    F_time = sd.build_timing_feature_matrix(clk, cn0, pr, train_idx, base_std)
    F = np.column_stack([beh_n, F_time])

    iso = IsolationForest(n_estimators=sd.N_EST, random_state=seed, n_jobs=-1).fit(F[train_idx])
    iso_b = IsolationForest(n_estimators=sd.N_EST, random_state=seed, n_jobs=-1).fit(beh_n[train_idx].reshape(-1, 1))
    iso_t = IsolationForest(n_estimators=sd.N_EST, random_state=seed, n_jobs=-1).fit(F_time[train_idx])

    S = -iso.decision_function(F)
    Sb = -iso_b.decision_function(beh_n.reshape(-1, 1))
    St = -iso_t.decision_function(F_time)
    q = sd.conformal_quantile(S[calib_idx], ALPHA)
    qb = sd.conformal_quantile(Sb[calib_idx], ALPHA)
    qt = sd.conformal_quantile(St[calib_idx], ALPHA)

    rows = []
    for bi, (s, e) in enumerate(BLOCKS):
        for cond in ['N', 'T', 'B_weak', 'TB_weak', 'B_strong', 'TB_strong']:
            Xs = X.copy()
            c, n, p = clk.copy(), cn0.copy(), pr.copy()
            is_t = cond.startswith('T')
            if is_t:
                c, n, p = inject_timing(c, n, p, s, e)
                reindex_block(Xs, s, e)
            if 'B_weak' in cond:
                add_behavior(Xs, s, e, B_WEAK)
            if 'B_strong' in cond:
                add_behavior(Xs, s, e, B_STRONG)

            Zs = (Xs - mu) / sdv
            rec_s = pca.inverse_transform(pca.transform(Zs))
            b_s = np.linalg.norm(Zs - rec_s, axis=1)
            b_sn = b_s / (beh[train_idx].std() + 1e-9)
            Ft_s = sd.build_timing_feature_matrix(c, n, p, train_idx, base_std)
            F_s = np.column_stack([b_sn, Ft_s])
            S_s = -iso.decision_function(F_s)
            Sb_s = -iso_b.decision_function(b_sn.reshape(-1, 1))
            St_s = -iso_t.decision_function(Ft_s)

            fb = S_s[s:e] > q
            bb = Sb_s[s:e] > qb
            tb = St_s[s:e] > qt
            lev, _ = sd.rule_layer(fb, bb, tb)
            rows.append(dict(
                seed=seed, block=bi, cond=cond,
                beh_alarm=float(bb.mean()),
                tim_alarm=float(tb.mean()),
                fused_alarm=float(fb.mean()),
                l3=float((lev == 3).mean()),
                beh_score=float(Sb_s[s:e].mean()),
                tim_score=float(St_s[s:e].mean()),
            ))
    return rows

def main(output_dir=None, seeds=None):
    if seeds is None:
        seeds = range(42, 47)
    out_dir = output_dir or os.environ.get("BEIDOU_OUT_DIR", "results/causal")
    os.makedirs(out_dir, exist_ok=True)
    all_rows = []
    for seed in seeds:
        rows = fit_and_score(seed)
        all_rows.extend(rows)
        print('seed', seed, 'done')
    out = {'rows': all_rows}
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # aggregate
    conds = ['N', 'T', 'B_weak', 'TB_weak', 'B_strong', 'TB_strong']
    agg = {}
    for c in conds:
        rs = [r for r in all_rows if r['cond'] == c]
        agg[c] = {k: round(float(np.mean([r[k] for r in rs])), 4)
                  for k in ['beh_alarm', 'tim_alarm', 'fused_alarm', 'l3', 'beh_score', 'tim_score']}
    print(json.dumps(agg, ensure_ascii=False, indent=2))
    print('weak incremental', round(agg['TB_weak']['beh_alarm'] - agg['T']['beh_alarm'], 4),
          'B-only', agg['B_weak']['beh_alarm'])
    print('strong incremental', round(agg['TB_strong']['beh_alarm'] - agg['T']['beh_alarm'], 4),
          'B-only', agg['B_strong']['beh_alarm'])
    print('pseudo', round(agg['T']['beh_alarm'] - agg['N']['beh_alarm'], 4))

if __name__ == '__main__':
    main()
