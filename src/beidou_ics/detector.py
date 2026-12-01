# -*- coding: utf-8 -*-
"""
仿真实验：融合北斗时间戳与保形置信度的工控时序异常检测方法
================================================================
可复现实验脚本（随机种子固定），产出真实测得的指标，不编造数字。

数据纪律声明：
  - 全部数据为脚本内显式参数合成的仿真数据；
  - 工控时序为稳定 VAR(1) 耦合过程 + 四类行为异常（含同窗相邻错位）；
  - 北斗授时可信特征为 AR 过程 + 三类时标异常 + 一类与行为窗口同步的时标拉偏；
  - 不来自任何真实油气现场，不含真实站场坐标与关键工艺参数。

运行：
  python scripts/run_main_experiment.py --seed 42
  # 可选后端（需 Python 3.11-3.12，见 requirements-backends.txt）
  python scripts/run_main_experiment.py --seed 42 \
      --pvalue-backend nonconform --rule-backend rtamt

参考路径只依赖 NumPy/SciPy/scikit-learn；nonconform 与 RTAMT 作为可选
薄适配层接入，不改变数据、模型或报告口径。
"""
import json
import os
import time
import numpy as np
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

from . import backends

# ============================================================
# 0. 全局配置（所有随机种子与参数显式固定，保证可复现）
# ============================================================
SEED = int(os.environ.get("SIM_SEED", "42"))
N = 20000                 # 总采样点数
D = 12                    # 工控传感器/执行器维度
D_T = 3                   # 北斗授时可信特征维度（时钟偏差/C-N0/伪距残差）
N_TRAIN = 8000            # 纯正常训练集
N_CALIB = 4000            # 纯正常保形校准集
ALPHA = 0.10              # 显著性水平 -> 1-alpha = 0.9 覆盖保证
N_EST = 200               # IsolationForest 树数
PCA_COMP = 11             # PCA 保留主成分数（12 -> 11，留 1 维残差）
K_CONSEC = 3              # STL 式规则：连续 k 拍越界确认
W_COOC = 10               # 时标异常与行为异常同现窗口（采样点）

rng = np.random.default_rng(SEED)

# ============================================================
# 1. 合成数据生成器
# ============================================================
def generate_industrial_series():
    """稳定 VAR(1) 耦合振荡 + 噪声，12 维。返回 (N,D) 数组。"""
    A = 0.85 * np.eye(D) + 0.03 * rng.standard_normal((D, D))
    rho = max(abs(np.linalg.eigvals(A)))
    A = A * (0.92 / rho)                      # 谱半径压到 0.92，保证稳定
    X = np.zeros((N, D))
    X[0] = rng.normal(0, 1, D)
    for t in range(1, N):
        X[t] = A @ X[t - 1] + rng.normal(0, 0.30, D)
    return X

# 行为异常注入参数（显式写出，合成数据）
BEHAVIOR_WINDOWS = [
    dict(kind="step",        start=4000,  end=4400,  dims=[2, 5],     amp=4.0,  desc="阶跃"),
    dict(kind="ramp",        start=9000,  end=9600,  dims=[7, 9],     amp=5.0,  desc="斜坡"),
    dict(kind="pulse_drift", start=15000, end=15400, dims=[0, 3, 10], amp=3.5,  desc="脉冲/漂移"),
    # 同窗双流窗口：行为流与时间流在同一区间分别注入，不构成因果传导
    dict(kind="coupled",     start=18000, end=18600, dims=[1, 4, 8],   amp=4.2,  desc="同窗相邻错位"),
]

def inject_behavior_anomalies(X):
    y = np.zeros(N, dtype=int)
    for w in BEHAVIOR_WINDOWS:
        s, e, amp = w["start"], w["end"], w["amp"]
        L = e - s
        for d in w["dims"]:
            if w["kind"] == "step":
                X[s:e, d] += amp
            elif w["kind"] == "ramp":
                X[s:e, d] += amp * np.linspace(0, 1, L)
            elif w["kind"] == "pulse_drift":
                tt = np.arange(L) / L
                X[s:e, d] += amp * np.sin(2 * np.pi * 8 * tt) + 0.5 * amp * tt
            elif w["kind"] == "coupled":
                # 以相邻采样点错位模拟时间戳失锚；独立注入，不代表时标因果传导
                # “同一时间戳下数据来自不同真实时刻”导致的相关结构破坏
                X[s:e, d] += amp * 0.5 * (X[s - 1:e - 1, d] - X[s:e, d])
        y[s:e] = 1
    return X, y

def generate_timing_features():
    """3 维北斗授时可信特征：时钟偏差 / C-N0 / 伪距残差。"""
    T = np.zeros((N, D_T))
    clk = np.zeros(N); cn0 = np.zeros(N); pr = np.zeros(N)
    s_clk, s_cn0, s_pr = 0.20, 0.50, 0.30
    clk[0] = 0.0; cn0[0] = 45.0; pr[0] = 0.0
    for t in range(1, N):
        clk[t] = 0.95 * clk[t - 1] + rng.normal(0, s_clk)
        cn0[t] = 45.0 + 0.80 * (cn0[t - 1] - 45.0) + rng.normal(0, s_cn0)
        pr[t] = 0.90 * pr[t - 1] + rng.normal(0, s_pr)
    return clk, cn0, pr, (s_clk, s_cn0, s_pr)

# 时标异常注入参数（显式写出，合成数据）
TIMING_WINDOWS = [
    dict(kind="step_pull",       start=6000,  end=6500,  desc="阶跃拉偏",
         params=dict(clk=6.0, cn0=-6.0, pr=5.0)),
    dict(kind="ramp_pull",       start=11000, end=11700, desc="斜坡拉偏",
         params=dict(clk_rate=7.0, pr_rate=4.0)),
    dict(kind="holdover_jitter", start=17000, end=17400, desc="守时切换抖动",
         params=dict(clk_mult=9.0, pr_mult=8.0)),
    # 同窗双流窗口 [18000,18600)：与行为注入同步的时标拉偏
    dict(kind="step_pull",       start=18000, end=18600, desc="同窗时标拉偏",
         params=dict(clk=7.0, cn0=-7.0, pr=6.0)),
]

def inject_timing_anomalies(clk, cn0, pr, base_std):
    y = np.zeros(N, dtype=int)
    s_clk, s_cn0, s_pr = base_std
    for w in TIMING_WINDOWS:
        st, en = w["start"], w["end"]
        L = en - st
        p = w["params"]
        if w["kind"] == "step_pull":
            clk[st:en] += p["clk"]
            cn0[st:en] += p["cn0"]
            pr[st:en] += p["pr"]
        elif w["kind"] == "ramp_pull":
            clk[st:en] += p["clk_rate"] * np.linspace(0, 1, L)
            pr[st:en] += p["pr_rate"] * np.linspace(0, 1, L)
            cn0[st:en] -= 2.0 * np.linspace(0, 1, L)
        elif w["kind"] == "holdover_jitter":
            clk[st:en] += rng.normal(0, s_clk * (p["clk_mult"] - 1), L)
            pr[st:en] += rng.normal(0, s_pr * (p["pr_mult"] - 1), L)
            cn0[st:en] += rng.normal(0, s_cn0 * 3, L)
        y[st:en] = 1
    return clk, cn0, pr, y

def build_timing_feature_matrix(clk, cn0, pr, train_idx, base_std):
    """由时标可信特征构造 6 维残差/变化率特征（用训练集统计量标准化）。"""
    s_clk, s_cn0, s_pr = base_std
    clk_c = np.median(clk[train_idx]); pr_c = np.median(pr[train_idx])
    cn0_c = np.median(cn0[train_idx])
    d_clk = np.abs(np.diff(clk, prepend=clk[0]))
    d_pr = np.abs(np.diff(pr, prepend=pr[0]))
    d_cn0 = np.abs(np.diff(cn0, prepend=cn0[0]))
    sd_dclk = np.std(d_clk[train_idx]) + 1e-9
    sd_dpr = np.std(d_pr[train_idx]) + 1e-9
    sd_dcn0 = np.std(d_cn0[train_idx]) + 1e-9
    F = np.column_stack([
        np.abs(clk - clk_c) / s_clk,
        np.abs(pr - pr_c) / s_pr,
        np.maximum(0.0, cn0_c - cn0) / s_cn0,
        d_clk / sd_dclk,
        d_pr / sd_dpr,
        d_cn0 / sd_dcn0,
    ])
    return F

# ============================================================
# 2. 公共工具：保形阈值、p 值、动态阈值、规则层、指标
# ============================================================
def conformal_quantile(scores_cal, alpha=ALPHA):
    """有限样本校正的保形阈值 q = quantile_{ceil((n+1)(1-alpha))/n}。"""
    n = len(scores_cal)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores_cal, level))

def conformal_pvalues(scores_cal, scores_test):
    """p_i = (1 + #{S_cal >= S_i}) / (n_cal + 1)，越小越异常。"""
    n = len(scores_cal)
    srt = np.sort(scores_cal)
    cnt_ge = n - np.searchsorted(srt, scores_test, side="left")
    return (1 + cnt_ge) / (n + 1)

def dynamic_threshold_kde(scores_cal, q_conf):
    """非参数动态阈值：保形阈值与 KDE 密度谷值的较大者（不削弱覆盖保证）。"""
    grid = np.linspace(np.quantile(scores_cal, 0.50),
                       np.quantile(scores_cal, 0.999), 300)
    try:
        kde = gaussian_kde(scores_cal)
        dens = kde(grid)
        valleys = [i for i in range(1, len(grid) - 1)
                   if dens[i] < dens[i - 1] and dens[i] < dens[i + 1]
                   and grid[i] > q_conf * 0.8]
        if valleys:
            return float(max(q_conf, grid[min(valleys, key=lambda i: dens[i])]))
    except Exception:
        pass
    return float(q_conf)

def rolling_any(flag, k):
    """连续 k 拍越界：滑动窗口和 >= k。"""
    c = np.concatenate([[0], np.cumsum(flag.astype(int))])
    n = len(flag)
    out = np.zeros(n, dtype=bool)
    out[k - 1:] = (c[k:] - c[:-k]) >= k
    return out

def rule_layer(fused_flag, beh_flag, tim_flag, k=K_CONSEC, w=W_COOC,
               backend="numpy"):
    """可审计规则层 -> L0..L3。

    默认 ``numpy`` 为向量化参考实现；``rtamt`` 用离散时间 STL 评估同一组
    公式，二者在 ``scripts/verify_backends.py`` 中逐点比对。
    """
    if backend == "rtamt":
        return backends.rtamt_rule_layer(fused_flag, beh_flag, tim_flag, k=k, w=w)
    if backend != "numpy":
        raise ValueError(f"unknown rule backend: {backend!r}")

    cons = rolling_any(fused_flag, k)
    c_b = np.concatenate([[0], np.cumsum(beh_flag.astype(int))])
    c_t = np.concatenate([[0], np.cumsum(tim_flag.astype(int))])
    n = len(fused_flag)
    any_b = np.zeros(n, dtype=bool); any_t = np.zeros(n, dtype=bool)
    any_b[w - 1:] = (c_b[w:] - c_b[:-w]) >= 1
    any_t[w - 1:] = (c_t[w:] - c_t[:-w]) >= 1
    cooc = fused_flag & any_b & any_t
    level = np.zeros(n, dtype=int)
    level[fused_flag] = 1
    level[cons] = 2
    level[cooc] = 3
    return level, dict(n_l1=int((level == 1).sum()),
                       n_l2=int((level == 2).sum()),
                       n_l3=int((level == 3).sum()),
                       n_cooc=int(cooc.sum()))

def detection_delay(idx_test, alarm, windows):
    """对每个异常区间计算首个确认告警相对起点的时延（采样点，1Hz 即秒）。"""
    delays = []
    for w in windows:
        mask = (idx_test >= w["start"]) & (idx_test < w["end"])
        pos = np.where(mask)[0]
        if pos.size == 0:
            continue
        hits = pos[alarm[pos]]
        if hits.size:
            delays.append(int(hits[0] - pos[0]))
    return delays

def evaluate(y, alarm, score, idx_test, windows):
    tp = int((alarm & (y == 1)).sum()); fp = int((alarm & (y == 0)).sum())
    tn = int((~alarm & (y == 0)).sum()); fn = int((~alarm & (y == 1)).sum())
    delays = detection_delay(idx_test, alarm, windows)
    return dict(
        auc=round(float(roc_auc_score(y, score)), 4),
        precision=round(float(precision_score(y, alarm, zero_division=0)), 4),
        recall=round(float(recall_score(y, alarm, zero_division=0)), 4),
        f1=round(float(f1_score(y, alarm, zero_division=0)), 4),
        far=round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
        tp=tp, fp=fp, tn=tn, fn=fn,
        detected_windows=len(delays), total_windows=len(windows),
        mean_delay_samples=round(float(np.mean(delays)), 2) if delays else None,
        max_delay_samples=int(max(delays)) if delays else None,
    )

# ============================================================
# 3. 主实验流程
# ============================================================
def main(output_dir=None, pvalue_backend="numpy", rule_backend="numpy"):
    """运行主实验并返回结果字典。

    ``pvalue_backend``: ``numpy``（参考实现）或 ``nonconform``。
    ``rule_backend``: ``numpy``（参考实现）或 ``rtamt``。
    可选后端只替换计算路径，不改变数据与模型；输出指标应与参考路径一致。
    """
    if pvalue_backend not in ("numpy", "nonconform"):
        raise ValueError(f"unknown p-value backend: {pvalue_backend!r}")
    if rule_backend not in ("numpy", "rtamt"):
        raise ValueError(f"unknown rule backend: {rule_backend!r}")

    out_dir = output_dir or os.environ.get("BEIDOU_OUT_DIR", "results/main")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    X, y_beh = inject_behavior_anomalies(generate_industrial_series())
    clk, cn0, pr, base_std = generate_timing_features()
    clk, cn0, pr, y_tim = inject_timing_anomalies(clk, cn0, pr, base_std)
    y = ((y_beh | y_tim)).astype(int)

    normal_idx = np.where(y == 0)[0]
    rng.shuffle(normal_idx)
    train_idx = np.sort(normal_idx[:N_TRAIN])
    calib_idx = np.sort(normal_idx[N_TRAIN:N_TRAIN + N_CALIB])
    test_norm = normal_idx[N_TRAIN + N_CALIB:]
    test_idx = np.sort(np.concatenate([test_norm, np.where(y == 1)[0]]))

    # --- 流 1：PCA 重构残差（工控时序） ---
    mu, sd = X[train_idx].mean(0), X[train_idx].std(0) + 1e-9
    Z = (X - mu) / sd
    pca = PCA(n_components=PCA_COMP, random_state=SEED).fit(Z[train_idx])
    rec = pca.inverse_transform(pca.transform(Z))
    beh_res = np.linalg.norm(Z - rec, axis=1)
    rs = beh_res[train_idx].std() + 1e-9
    beh_res_n = beh_res / rs

    # --- 流 2：时标可信特征残差/变化率 ---
    F_time = build_timing_feature_matrix(clk, cn0, pr, train_idx, base_std)

    # --- 双流拼接 + 单类分类器 ---
    F_fused = np.column_stack([beh_res_n, F_time])
    iso_fused = IsolationForest(n_estimators=N_EST, random_state=SEED,
                                n_jobs=-1).fit(F_fused[train_idx])
    iso_beh = IsolationForest(n_estimators=N_EST, random_state=SEED,
                              n_jobs=-1).fit(beh_res_n[train_idx].reshape(-1, 1))
    iso_tim = IsolationForest(n_estimators=N_EST, random_state=SEED,
                              n_jobs=-1).fit(F_time[train_idx])

    S = -iso_fused.decision_function(F_fused)      # 越大越异常
    S_beh = -iso_beh.decision_function(beh_res_n.reshape(-1, 1))
    S_tim = -iso_tim.decision_function(F_time)

    S_tr, S_cal, S_te = S[train_idx], S[calib_idx], S[test_idx]
    y_te = y[test_idx]

    # --- 保形校准 ---
    # p 值用于复核和报告；运行点仍由有限样本保形阈值给出，二者只在
    # 边界并列时可能相差一个点。
    q_conf = conformal_quantile(S_cal, ALPHA)
    if pvalue_backend == "nonconform":
        pvals = backends.nonconform_pvalues(S_cal, S[test_idx],
                                            alpha=ALPHA, seed=SEED)
    else:
        pvals = conformal_pvalues(S_cal, S[test_idx])
    cov_mask = (S[test_idx][y_te == 0] <= q_conf)
    coverage = round(float(cov_mask.mean()), 4)
    dyn_thr = dynamic_threshold_kde(S_cal, q_conf)

    # --- 各流门限（保形） ---
    q_beh = conformal_quantile(S_beh[calib_idx], ALPHA)
    q_tim = conformal_quantile(S_tim[calib_idx], ALPHA)

    fused_flag = S[test_idx] > dyn_thr
    beh_flag = S_beh[test_idx] > q_beh
    tim_flag = S_tim[test_idx] > q_tim

    level, rule_stat = rule_layer(fused_flag, beh_flag, tim_flag,
                                  backend=rule_backend)
    alarm_full = level >= 2

    results = {
        "experiment": "融合北斗时间戳与保形置信度的工控时序异常检测方法",
        "note": "全部数据为脚本内显式参数合成的仿真数据；不来自真实油气现场，不含真实站场坐标与关键参数。",
        "backend": dict(pvalues=pvalue_backend, rules=rule_backend),
        "config": dict(seed=SEED, N=N, D=D, D_timing=D_T, n_train=N_TRAIN,
                       n_calib=N_CALIB, alpha=ALPHA, coverage_target=1 - ALPHA,
                       n_estimators=N_EST, pca_components=PCA_COMP,
                       k_consec=K_CONSEC, w_cooc=W_COOC),
        "data": dict(
            behavior_windows=BEHAVIOR_WINDOWS,
            timing_windows=TIMING_WINDOWS,
            n_normal=int((y == 0).sum()), n_anomalous=int(y.sum()),
            n_train=len(train_idx), n_calib=len(calib_idx), n_test=len(test_idx),
            test_anomalous=int(y_te.sum())),
        "conformal": dict(
            q_conf=round(q_conf, 6), dyn_threshold=round(dyn_thr, 6),
            empirical_coverage=coverage, coverage_target=1 - ALPHA,
            n_p_lt_alpha=int((pvals <= ALPHA).sum())),
        "rule_layer": rule_stat,
        "main": evaluate(y_te, alarm_full, S[test_idx], test_idx,
                         BEHAVIOR_WINDOWS + TIMING_WINDOWS),
        "ablations": {},
        "runtime_sec": None,
    }

    # --- 消融 1：去掉时标特征 ---
    q_b = conformal_quantile(S_beh[calib_idx], ALPHA)
    flag_b = S_beh[test_idx] > q_b
    lev_b, _ = rule_layer(flag_b, flag_b, np.zeros_like(flag_b),
                          backend=rule_backend)
    results["ablations"]["w/o timing features"] = evaluate(
        y_te, lev_b >= 2, S_beh[test_idx], test_idx,
        BEHAVIOR_WINDOWS + TIMING_WINDOWS)

    # --- 消融 2：去掉保形校准（改用训练集分位数固定阈值） ---
    q_nocal = float(np.quantile(S_tr, 1 - ALPHA))
    flag_nc = S[test_idx] > q_nocal
    lev_nc, _ = rule_layer(flag_nc, beh_flag, tim_flag,
                           backend=rule_backend)
    results["ablations"]["w/o conformal calibration"] = evaluate(
        y_te, lev_nc >= 2, S[test_idx], test_idx,
        BEHAVIOR_WINDOWS + TIMING_WINDOWS)
    results["ablations"]["w/o conformal calibration"]["fixed_threshold"] = round(q_nocal, 6)

    # --- 消融 3：去掉规则层（单点越界即告警） ---
    results["ablations"]["w/o rule layer"] = evaluate(
        y_te, fused_flag, S[test_idx], test_idx,
        BEHAVIOR_WINDOWS + TIMING_WINDOWS)

    results["runtime_sec"] = round(time.time() - t0, 2)

    # --- 写出 JSON ---
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # --- 写出 Markdown ---
    write_markdown(results, out_dir)
    print(json.dumps({"main": results["main"],
                      "conformal": results["conformal"],
                      "ablations": results["ablations"],
                      "runtime_sec": results["runtime_sec"]},
                     ensure_ascii=False, indent=2))
    return results

def write_markdown(r, out_dir="results/main"):
    c = r["config"]; d = r["data"]; m = r["main"]; cf = r["conformal"]
    L = []
    A = L.append
    A("# 仿真实验结果（真实运行测得，非编造）\n")
    A(f"> 脚本：`scripts/run_main_experiment.py --seed {c['seed']}`　运行耗时：{r['runtime_sec']} s\n")
    A("> **数据纪律**：全部数据为脚本内显式参数合成的仿真数据；工控时序为稳定 VAR(1) 过程，")
    A("> 北斗授时可信特征为 AR 过程；异常均为合成注入。**不来自真实油气现场，")
    A("> 不含真实站场坐标与关键工艺参数。**\n")
    A("## 1. 方法与参数\n")
    A(f"- 采样点 N={c['N']}，工控维度 D={c['D']}，授时特征维数={c['D_timing']}")
    A(f"- 纯正常训练集 {c['n_train']}，纯正常保形校准集 {c['n_calib']}")
    A(f"- 显著性水平 α={c['alpha']}，目标覆盖 1−α={c['coverage_target']}")
    A(f"- PCA 主成分 {c['pca_components']}（12→11，保留 1 维重构残差）")
    A(f"- IsolationForest 树数 {c['n_estimators']}（双流融合/行为流/时标流各一）")
    A(f"- 规则层：连续 {c['k_consec']} 拍越界确认；时标与行为异常同现窗口 {c['w_cooc']} 点")
    b = r.get("backend", {})
    A(f"- 计算后端：p 值={b.get('pvalues', 'numpy')}，规则层={b.get('rules', 'numpy')}")
    A(f"- 数据分布：正常 {d['n_normal']}，异常 {d['n_anomalous']}，测试集 {d['n_test']}（其中异常 {d['test_anomalous']}）\n")
    A("## 2. 数据生成与注入参数（合成）\n")
    A("行为异常（12 维工控时序，幅值单位为标准差的倍数）：\n")
    A("| 类型 | 区间 | 维度 | 幅值 |")
    A("|---|---|---|---|")
    for w in BEHAVIOR_WINDOWS:
        A(f"| {w['desc']} | [{w['start']}, {w['end']}) | {w['dims']} | {w['amp']} |")
    A("\n时标异常（3 维授时可信特征：时钟偏差/C-N0/伪距残差）：\n")
    A("| 类型 | 区间 | 注入参数 |")
    A("|---|---|---|")
    for w in TIMING_WINDOWS:
        A(f"| {w['desc']} | [{w['start']}, {w['end']}) | {w['params']} |")
    A("\n基础噪声：时钟偏差 σ=0.20，C-N0 σ=0.50，伪距残差 σ=0.30；VAR(1) 谱半径 0.92。\n")
    A("## 3. 主要指标（真实测得）\n")
    A("| 指标 | 数值 |")
    A("|---|---|")
    for k, cn in [("auc", "AUC"), ("precision", "Precision"), ("recall", "Recall"),
                  ("f1", "F1"), ("far", "误报率 FAR"),
                  ("mean_delay_samples", "平均检测时延(采样点/秒)"),
                  ("max_delay_samples", "最大检测时延")]:
        A(f"| {cn} | {m[k]} |")
    A(f"| 混淆矩阵 | TP={m['tp']}, FP={m['fp']}, TN={m['tn']}, FN={m['fn']} |")
    A(f"| 检出异常区间 | {m['detected_windows']}/{m['total_windows']} |")
    A("\n## 4. 保形校准与规则层\n")
    A(f"- 保形阈值 q={cf['q_conf']}，KDE 自适应动态阈值={cf['dyn_threshold']}")
    A(f"- 正常测试样本实测覆盖率={cf['empirical_coverage']}（目标 {cf['coverage_target']}）")
    A(f"- p 值 ≤ α 的测试点数={cf['n_p_lt_alpha']}")
    A(f"- 规则层分布：L1={r['rule_layer']['n_l1']}，L2={r['rule_layer']['n_l2']}，"
      f"L3={r['rule_layer']['n_l3']}，同现={r['rule_layer']['n_cooc']}\n")
    A("## 5. 消融实验\n")
    A("| 配置 | AUC | F1 | Precision | Recall | FAR | 平均时延 |")
    A("|---|---|---|---|---|---|---|")
    A(f"| 完整方法 | {m['auc']} | {m['f1']} | {m['precision']} | {m['recall']} | {m['far']} | {m['mean_delay_samples']} |")
    for name, a in r["ablations"].items():
        A(f"| {name} | {a['auc']} | {a['f1']} | {a['precision']} | {a['recall']} | {a['far']} | {a['mean_delay_samples']} |")
    A("\n## 6. 可复现命令\n")
    A("```bash")
    A(f"python scripts/run_main_experiment.py --seed {c['seed']}")
    A("```\n")
    A("依赖：numpy 2.3.5 / pandas 2.3.3 / scipy 1.16.3 / scikit-learn 1.7.2；")
    A("可选：nonconform 2.1（保形 p 值）、RTAMT 0.4.10（STL 规则层）。")
    A("随机种子固定；在相同依赖版本与运行环境下可复现。\n")
    with open(os.path.join(out_dir, "metrics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))

if __name__ == "__main__":
    main()
