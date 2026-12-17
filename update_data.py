import os
import json
import time
import hmac
import base64
import hashlib
import argparse
import shutil
import tempfile

# 修复 Windows 中文路径下 curl_cffi 无法读取 certifi/cacert.pem (curl error 77)
try:
    import certifi

    _ca_path = certifi.where()
    if not _ca_path.isascii():
        _ascii_ca = os.path.join(tempfile.gettempdir(), "quant_cacert.pem")
        if not os.path.exists(_ascii_ca) or os.path.getsize(_ascii_ca) != os.path.getsize(_ca_path):
            shutil.copy2(_ca_path, _ascii_ca)
        os.environ["CURL_CA_BUNDLE"] = _ascii_ca
        os.environ["SSL_CERT_FILE"] = _ascii_ca
        os.environ["REQUESTS_CA_BUNDLE"] = _ascii_ca
except Exception:
    pass

import requests
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None

TERMINAL_URL = "https://feihongzhang.github.io/quant-exposure-terminal/"
ALERT_STATE_PATH = os.path.join("data", "alert_state.json")
BJT = timezone(timedelta(hours=8))

ALERT_CONFIG = {
    "gross_1d_threshold": 0.20,      # P0: Target Gross 单日变动 >= 20%
    "gross_5d_threshold": 0.30,      # P0: Target Gross 5日累计变动 >= 30%
    "s_raw_1d_threshold": 0.25,      # P1: 未平滑 S_raw 单日变动 >= 0.25
    "s_1d_threshold": 0.12,          # P1: 平滑 S 单日变动 >= 0.12
    "buffer_near_threshold": 0.12,   # P2: 逼近 15% 调仓缓冲线
    "cash_rv20_near_enter": 0.42,    # P2: S<0 时 RV20 逼近 45% 全现金触发线
    "cash_rv20_near_exit": 0.48,     # P2: 全现金模式下 RV20 回落接近 45% 解除线
    "cash_s_near_exit": -0.05,       # P2: 全现金模式下 S 接近 0 解除线
    "pat_expires_at": "2027-12-15",  # cron-job.org 所用 GitHub Fine-grained PAT 到期日
    "pat_warn_days": 14,             # 到期前 14 天内在所有飞书卡片顶部附带续期提醒
    "pat_urgent_days": 2,            # 最后 2 天即使无行情突变也单独触发飞书提醒
}

CONFIG = {
    "model_version": "v3.1",
    "start_date": "1999-03-10",
    "max_gross": 1.50,          # Gross 上限 150%
    "min_gross": 0.00,          # 灵活 Gross 下限 0%（允许极端混乱期全现金观望）
    "cash_mode_rv20": 0.45,     # 全现金触发线：共识转弱 (S<0) 且 20D 波动率 > 45%
    "max_net": 1.20,            # 强共识最高 Net +120%
    "min_net": -0.25,           # 共识瓦解最低 Net -25%
    "neutral_anchor_net": 0.45, # Long-Biased 偏多中枢：S=0 对应 +45% Net
    "score_full_scale": 0.65,   # S=±0.65 触及上下限，避免双曲正切末端钝化
    "target_vol_gross": 0.28,   # 独立 Gross 目标波动率 28%（仅由 RV20 驱动）
    "ema_span": 10,             # 综合共识得分 10 日 EMA 平滑
    "rebalance_buffer": 0.15,   # 15% Net 调仓缓冲区（年化换手约 1.8x）
    "margin_spread": 0.015,     # 杠杆融资点差（无风险利率 + 1.5%）
    "tx_cost": 0.0005,          # 单边交易滑点与冲击成本 5bp
}

CORE_TICKERS = ["QQQ", "^SOX", "^NDX", "^GSPC", "VWEHX", "VFITX", "^IRX", "^VIX"]
AUX_TICKERS = ["^VIX3M"]  # 2006-07 起有数据，仅作实盘辅助雷达，不截断 1999 回测


def map_net(s: float) -> float:
    """单一平滑非对称映射（零硬门控）：S=0 -> +45%，S=+0.65 -> +120%，S=-0.65 -> -25%"""
    anchor = CONFIG["neutral_anchor_net"]
    scale = CONFIG["score_full_scale"]
    if s >= 0.0:
        return anchor + min(1.0, s / scale) * (CONFIG["max_net"] - anchor)
    else:
        return max(CONFIG["min_net"], anchor + (s / scale) * (anchor - CONFIG["min_net"]))


def get_regime(s: float, cash_mode: bool = False) -> dict:
    if cash_mode:
        return {
            "label": "全现金观望（极端高波转弱）",
            "color": "#c084fc",
            "action": "共识转弱 (S<0) 叠加 20 日波动率 >45%：清仓至 Gross 0% / Net 0% 持币吃短债息，彻底避开多空双杀",
        }
    if s >= 0.35:
        return {
            "label": "强多头（主升浪共识）",
            "color": "#10b981",
            "action": "资金与趋势高度共振，高净多进攻，容忍常规洗盘",
        }
    elif s >= 0.00:
        return {
            "label": "温和偏多 / 震荡蓄势",
            "color": "#38bdf8",
            "action": "保持显著偏多配置，精选 AI/科技核心个股，减少折腾",
        }
    elif s >= -0.42:
        return {
            "label": "中性防御 / 共识转弱",
            "color": "#f59e0b",
            "action": "用 QQQ/MNQ 对冲多余 Beta，聚焦纯 Alpha 并关注下方辅助雷达",
        }
    else:
        return {
            "label": "确认熊市 / 共识瓦解",
            "color": "#ef4444",
            "action": "允许适度净空保护净值并严控 Gross；若 VIX/VIX3M 倒挂则勿追空",
        }


def calc_metrics(r: pd.Series, rf: pd.Series) -> dict:
    cum = (1 + r).cumprod()
    n_years = len(r) / 252.0
    cagr = float(cum.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else 0.0
    vol = float(r.std() * np.sqrt(252))
    rf_ann = float(rf.loc[r.index].mean() * 252)
    sharpe = float((r.mean() * 252 - rf_ann) / vol) if vol > 0 else 0.0
    dd = cum / cum.cummax() - 1
    mdd = float(dd.min())
    calmar = float(cagr / abs(mdd)) if mdd < 0 else 0.0
    return {
        "cagr": round(cagr, 4),
        "vol": round(vol, 4),
        "sharpe": round(sharpe, 2),
        "mdd": round(mdd, 4),
        "calmar": round(calmar, 2),
    }


def extract_major_rebalances(
    bt: pd.DataFrame, threshold: float = 0.25, cooldown_days: int = 20
) -> list:
    """
    扫描 5 日滚动 Net 变动超过 threshold (默认 25%) 的重大加仓/减仓事件，
    并设置 cooldown_days 避免同一波行情里连续几天重复记录。
    """
    net_5d_chg = bt["exec_net"] - bt["exec_net"].shift(5)
    events = []
    last_idx = -cooldown_days

    for i in range(5, len(bt)):
        chg = net_5d_chg.iloc[i]
        if pd.notna(chg) and abs(chg) >= threshold and (i - last_idx) >= cooldown_days:
            row = bt.iloc[i]
            prev_row = bt.iloc[i - 5]

            factor_contrib = {
                "科技长期趋势": 0.65 * row["score_trend"],
                "科技相对标普": 0.35 * row["score_lead"],
            }
            driver = max(factor_contrib, key=lambda k: abs(factor_contrib[k]))

            events.append(
                {
                    "date": bt.index[i].strftime("%Y-%m-%d"),
                    "action": "重大加仓" if chg > 0 else "重大减仓",
                    "net_before": round(float(prev_row["exec_net"]), 3),
                    "net_after": round(float(row["exec_net"]), 3),
                    "delta_net": round(float(chg), 3),
                    "gross_after": round(float(row["target_gross"]), 3),
                    "score_S": round(float(row["S"]), 2),
                    "main_driver": driver,
                }
            )
            last_idx = i

    return events


def _now_us_eastern(now_utc: datetime = None) -> datetime:
    """获取当前美东时间（优先使用 IANA America/New_York，无 tzdata 时按美国夏令时规则回退）"""
    now_utc = now_utc or datetime.now(timezone.utc)
    if ZoneInfo is not None:
        try:
            return now_utc.astimezone(ZoneInfo("America/New_York"))
        except Exception:
            pass
    y = now_utc.year
    mar1 = datetime(y, 3, 1, tzinfo=timezone.utc)
    dst_start = mar1 + timedelta(days=(6 - mar1.weekday()) % 7 + 7, hours=7)
    nov1 = datetime(y, 11, 1, tzinfo=timezone.utc)
    dst_end = nov1 + timedelta(days=(6 - nov1.weekday()) % 7, hours=6)
    offset = -4 if dst_start <= now_utc < dst_end else -5
    return now_utc.astimezone(timezone(timedelta(hours=offset)))


def drop_unclosed_intraday_row(
    core_df: pd.DataFrame, now_utc: datetime = None, allow_intraday: bool = False
) -> pd.DataFrame:
    """
    防盘中未收盘数据误报保护：
    若脚本因调度延迟落入美股交易时段（美东时间 < 16:15），yfinance 会返回当日盘中实时价，
    且 VWEHX/VFITX 共同基金当日净值尚未更新。默认自动剔除该盘中行，仅基于已正式收盘日计算与告警。
    """
    if allow_intraday or core_df.empty:
        return core_df
    now_et = _now_us_eastern(now_utc)
    today_et = now_et.date()
    while not core_df.empty:
        last_dt = core_df.index[-1].date()
        is_future = last_dt > today_et
        is_unclosed_today = last_dt == today_et and (now_et.hour, now_et.minute) < (16, 15)
        if is_future or is_unclosed_today:
            dropped = core_df.index[-1].strftime("%Y-%m-%d")
            core_df = core_df.iloc[:-1]
            prev_valid = core_df.index[-1].strftime("%Y-%m-%d") if not core_df.empty else "N/A"
            print(
                f"[Intraday Guard] 检测到未正式收盘的盘中行 {dropped}"
                f"（美东时间 {now_et.strftime('%Y-%m-%d %H:%M')} < 16:15），"
                f"已自动剔除，改用最近正式收盘日 {prev_valid}。"
            )
        else:
            break
    return core_df


def download_close_data(
    core_tickers: list, aux_tickers: list, start_date: str, allow_intraday: bool = False
) -> pd.DataFrame:
    all_tickers = core_tickers + aux_tickers
    raw = yf.download(
        all_tickers,
        start=start_date,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError("yfinance 未返回任何行情数据，请检查网络连接。")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            close = raw["Close"].copy()
        else:
            raise KeyError(f"下载数据中缺少 Close 字段，现有字段: {raw.columns.levels[0].tolist()}")
    else:
        close = raw[["Close"]].copy() if "Close" in raw.columns else raw.copy()

    missing = [t for t in all_tickers if t not in close.columns or close[t].dropna().empty]
    for t in missing:
        single = yf.download(t, start=start_date, auto_adjust=True, progress=False)
        if single is not None and not single.empty:
            s_close = single["Close"]
            if isinstance(s_close, pd.DataFrame):
                s_close = s_close.iloc[:, 0]
            close[t] = s_close

    still_missing = [t for t in core_tickers if t not in close.columns or close[t].dropna().empty]
    if still_missing:
        raise RuntimeError(f"以下核心标的数据下载失败: {still_missing}")

    close = close.sort_index()
    print("=== 各标的数据覆盖范围 ===")
    for t in all_tickers:
        if t in close.columns and not close[t].dropna().empty:
            s = close[t].dropna()
            print(f"  {t:7s}: {s.index[0].strftime('%Y-%m-%d')} ~ {s.index[-1].strftime('%Y-%m-%d')} ({len(s)} rows)")
        else:
            print(f"  {t:7s}: 缺失（仅辅助项）")

    # 严格以 QQQ 真实美股交易日历为基准，且不让 2006 年才起步的 ^VIX3M 截断 1999 回测
    qqq_dates = close["QQQ"].dropna().index
    core_df = close[core_tickers].ffill().loc[qqq_dates].dropna()
    for t in aux_tickers:
        if t in close.columns:
            core_df[t] = close[t].ffill().reindex(core_df.index)
        else:
            core_df[t] = np.nan
    core_df = drop_unclosed_intraday_row(core_df, allow_intraday=allow_intraday)
    return core_df


def build_radar_snapshot(close: pd.DataFrame, bench_idx: pd.Series) -> dict:
    """构建独立辅助决策雷达（不进入主公式，用于人工极端情况辅助加减仓）"""
    # 1. 信用利差代理：VWEHX (高收益债) / VFITX (中期美债) 偏离 120D 均线 (%)
    cr = close["VWEHX"] / close["VFITX"]
    cr_ma120 = cr.rolling(120).mean()
    cr_dev_series = (cr / cr_ma120 - 1.0).dropna()
    cr_cur = float(cr.iloc[-1])
    cr_ma_cur = float(cr_ma120.iloc[-1])
    cr_dev = float(cr_dev_series.iloc[-1])
    cr_chg20 = float(cr.pct_change(20).iloc[-1])
    cr_mean = float(cr_dev_series.mean())
    cr_std = float(cr_dev_series.std())
    cr_z = (cr_dev - cr_mean) / cr_std if cr_std > 0 else 0.0

    if cr_dev <= -0.015 or (cr_dev < 0 and cr_chg20 <= -0.01):
        cr_level, cr_label, cr_color = "danger", "红灯 · 信用显著收紧（系统性抽水预警）", "#ef4444"
        cr_hint = "信用市场已明显走弱，若主模型 Net 仍偏高，可考虑提前手动多降 15%~25% Net 并压低 Gross，严防 2008 式信贷收缩。"
    elif cr_dev < 0:
        cr_level, cr_label, cr_color = "warn", "黄灯 · 信用温和走弱（留意机构去风险）", "#f59e0b"
        cr_hint = "信用比率小幅低于 120 日均线，暂无需激进干预，若继续下行跌破 -1.5% 再考虑额外降仓。"
    else:
        cr_level, cr_label, cr_color = "ok", "绿灯 · 信用环境健康（Risk-On）", "#10b981"
        cr_hint = "高收益债相对国债位于 120 日均线上方，金融流动性正常；若刚经历大熊市后率先转绿，可增强右侧加仓信心。"

    # 2. 波动率期限结构：^VIX / ^VIX3M
    vix = close["^VIX"]
    vix3m = close["^VIX3M"]
    vix_term = vix / vix3m
    vt_valid = vix_term.dropna()
    vix_cur = float(vix.iloc[-1])
    vix3m_cur = float(vix3m.iloc[-1]) if pd.notna(vix3m.iloc[-1]) else None
    vt_cur = float(vix_term.iloc[-1]) if pd.notna(vix_term.iloc[-1]) else None
    vt_mean = float(vt_valid.mean()) if not vt_valid.empty else None
    vt_std = float(vt_valid.std()) if not vt_valid.empty else None
    vt_z = ((vt_cur - vt_mean) / vt_std) if (vt_cur is not None and vt_mean is not None and vt_std and vt_std > 0) else None

    ma50 = bench_idx.rolling(50).mean()
    above_ma50 = bool(bench_idx.iloc[-1] > ma50.iloc[-1])
    inv_series = vix_term > 1.03
    inv_recent_40d = bool(inv_series.iloc[-40:].any()) if vix_term.dropna().shape[0] >= 5 else False
    max_vt_40d = float(vix_term.iloc[-40:].max()) if vix_term.iloc[-40:].notna().any() else None

    if vt_cur is None:
        vt_level, vt_label, vt_color = "warn", "数据暂缺（^VIX3M 未返回）", "#94a3b8"
        vt_hint = "暂未获取到 ^VIX3M 数据，请以主模型信号与 VIX 绝对水位为准。"
    elif vt_cur >= 1.03:
        vt_level, vt_label, vt_color = "danger", "红灯 · 近月恐慌倒挂（严禁追空 / 控 Gross）", "#ef4444"
        vt_hint = "VIX/VIX3M ≥ 1.03 代表短期恐慌倒挂。实证显示倒挂后 60 日科技股平均反弹 +6.8%：此时应压低 Gross 防多空双杀，但切忌追空或新建净空头！"
    elif inv_recent_40d and vt_cur < 0.94 and above_ma50:
        vt_level, vt_label, vt_color = "ok", "绿灯 · 恐慌解除右侧加仓确认", "#10b981"
        vt_hint = "近 40 日出现过倒挂，现已回落至 <0.94 且价格站回 50 日均线！说明恐慌对冲盘出清，若当前 Net 低于 +65%，可考虑手动提前分批回补多头。"
    elif vt_cur >= 0.96:
        vt_level, vt_label, vt_color = "warn", "黄灯 · 短期避险升温（保持观察）", "#f59e0b"
        vt_hint = "期限结构偏平（0.96~1.03），市场情绪偏紧；按主模型指令执行即可，等待倒挂或明确回落信号。"
    else:
        vt_level, vt_label, vt_color = "normal", "正常 · 期限结构贴水（Contango 平静期）", "#38bdf8"
        vt_hint = "VIX 处于正常 Contango 状态（<0.96），无恐慌事件干扰，严格跟随主模型 2 因子信号即可。"

    return {
        "credit": {
            "ratio": round(cr_cur, 4),
            "ma120": round(cr_ma_cur, 4),
            "dev_pct": round(cr_dev, 4),
            "chg_20d_pct": round(cr_chg20, 4),
            "hist_mean_pct": round(cr_mean, 4),
            "hist_std_pct": round(cr_std, 4),
            "band_upper_pct": round(cr_mean + cr_std, 4),
            "band_lower_pct": round(cr_mean - cr_std, 4),
            "z_score": round(cr_z, 2),
            "level": cr_level,
            "label": cr_label,
            "color": cr_color,
            "hint": cr_hint,
        },
        "vix_term": {
            "vix": round(vix_cur, 2),
            "vix3m": round(vix3m_cur, 2) if vix3m_cur is not None else None,
            "ratio": round(vt_cur, 3) if vt_cur is not None else None,
            "max_40d": round(max_vt_40d, 3) if max_vt_40d is not None else None,
            "hist_mean": round(vt_mean, 3) if vt_mean is not None else None,
            "hist_std": round(vt_std, 3) if vt_std is not None else None,
            "band_upper": round(vt_mean + vt_std, 3) if (vt_mean is not None and vt_std is not None) else None,
            "band_lower": round(vt_mean - vt_std, 3) if (vt_mean is not None and vt_std is not None) else None,
            "z_score": round(vt_z, 2) if vt_z is not None else None,
            "inverted_recent_40d": inv_recent_40d,
            "above_ma50": above_ma50,
            "level": vt_level,
            "label": vt_label,
            "color": vt_color,
            "hint": vt_hint,
        },
    }


def _valuation_series_stats(series: pd.Series) -> dict:
    s = series.dropna()
    if len(s) == 0:
        return {}
    cur = float(s.iloc[-1])
    mean = float(s.mean())
    std = float(s.std())
    z = (cur - mean) / std if std > 0 else 0.0
    pct_rank = float((s <= cur).mean())
    return {
        "curr": round(cur, 2),
        "mean": round(mean, 2),
        "std": round(std, 2),
        "band_lower": round(max(0.0, mean - std), 2),
        "band_upper": round(mean + std, 2),
        "p10": round(float(s.quantile(0.10)), 2),
        "p50": round(float(s.median()), 2),
        "p90": round(float(s.quantile(0.90)), 2),
        "min": round(float(s.min()), 2),
        "max": round(float(s.max()), 2),
        "pct_rank": round(pct_rank, 4),
        "z_score": round(z, 2),
    }


def build_valuation_payload(
    close: pd.DataFrame,
    csv_path: str = "data/bloomberg_valuation.csv",
    display_start: str = "2016-01-01",
) -> dict:
    """
    基于 Bloomberg 周频盈利与价格底座（2011 至今），构建 NDX 与 SOX 双估值河道及多期限 P/E
    （LTM P/E、NTM P/E、5y CAPE trailing / n12m / n24m + NTM EPS 同比增速）。
    若 Yahoo Finance 最新收盘日期晚于 Bloomberg 底座日期，自动用最新收盘价 + 最近一期
    Bloomberg 一致预期 EPS 衔接实时估算点（并显性标注 EPS 截止日期）。
    """
    if not os.path.exists(csv_path):
        return None

    raw = pd.read_csv(csv_path, parse_dates=["date"]).sort_values("date").set_index("date")
    if raw.empty:
        return None

    bbg_as_of = raw.index[-1].strftime("%Y-%m-%d")
    live_ts = close.index[-1]
    live_date = live_ts.strftime("%Y-%m-%d")
    can_bridge = live_ts > raw.index[-1]

    specs = [
        {
            "key": "ndx",
            "name": "NDX（纳斯达克 100）",
            "short_name": "NDX",
            "bbg_ticker": "NDX Index",
            "yf_ticker": "^NDX",
            "river_multiples": [19, 23, 27],
            "river_multiples_by_basis": {
                "ntm_pe": [19, 23, 27],
                "ltm_pe": [22, 27, 32],
                "cape_tr": [28, 36, 44],
                "cape_12": [25, 31, 37],
                "cape_24": [22, 27, 31],
            },
        },
        {
            "key": "sox",
            "name": "SOX（费城半导体）",
            "short_name": "SOX",
            "bbg_ticker": "SOX Index",
            "yf_ticker": "^SOX",
            "river_multiples": [15, 19, 24],
            "river_multiples_by_basis": {
                "ntm_pe": [15, 19, 24],
                "ltm_pe": [15, 24, 33],
                "cape_tr": [23, 34, 45],
                "cape_12": [20, 27, 35],
                "cape_24": [17, 23, 28],
            },
        },
    ]

    result = {
        "source": "Bloomberg (PX_LAST / TRAIL_12M_EPS / BEST_EPS 1BF & 2BF)",
        "bbg_eps_as_of": bbg_as_of,
        "latest_price_date": live_date if can_bridge else bbg_as_of,
        "is_live_bridged": bool(can_bridge),
        "display_start": display_start,
        "indices": {},
    }

    for sp in specs:
        k = sp["key"]
        df = pd.DataFrame(
            {
                "px": pd.to_numeric(raw[f"{k}_px"], errors="coerce"),
                "ltm_eps": pd.to_numeric(raw[f"{k}_ltm_eps"], errors="coerce"),
                "ntm_eps": pd.to_numeric(raw[f"{k}_ntm_eps"], errors="coerce"),
                "n24m_eps": pd.to_numeric(raw[f"{k}_n24m_eps"], errors="coerce"),
                "bbg_pe": pd.to_numeric(raw[f"{k}_bbg_pe"], errors="coerce"),
            },
            index=raw.index,
        ).dropna(subset=["px", "ltm_eps", "ntm_eps"])

        # 严格在周频 Bloomberg 序列上计算 5y 滚动盈利均值与 YoY/13W 增速（避免日频衔接行导致 shift 错位）
        df["ltm_5y_avg"] = df["ltm_eps"].rolling(260, min_periods=200).mean()
        df["ltm_4y_avg"] = df["ltm_eps"].rolling(208, min_periods=160).mean()
        df["ltm_3y_avg"] = df["ltm_eps"].rolling(156, min_periods=120).mean()
        df["ntm_yoy"] = (df["ntm_eps"] / df["ntm_eps"].shift(52) - 1.0) * 100.0
        df["ltm_yoy"] = (df["ltm_eps"] / df["ltm_eps"].shift(52) - 1.0) * 100.0
        df["ntm_chg_13w"] = df["ntm_eps"] / df["ntm_eps"].shift(13) - 1.0
        weekly_ref = df.copy()

        # 计算 T-1 交易日估值快照（供顶部「每日变动」模块直接对比 T-1 → T）
        daily_diff = None
        if len(close) >= 2 and sp["yf_ticker"] in close.columns:
            prev_ts = close.index[-2]
            prev_px_yf = float(close.loc[prev_ts, sp["yf_ticker"]])
            curr_px_yf = float(close.loc[live_ts, sp["yf_ticker"]])
            eps_ts_prev = weekly_ref.index.asof(prev_ts)
            eps_ts_curr = weekly_ref.index.asof(live_ts)
            if pd.notna(eps_ts_prev) and pd.notna(eps_ts_curr):
                p_ntm_eps = float(weekly_ref.loc[eps_ts_prev, "ntm_eps"])
                c_ntm_eps = float(weekly_ref.loc[eps_ts_curr, "ntm_eps"])
                p_5y_eps = weekly_ref.loc[eps_ts_prev, "ltm_5y_avg"]
                c_5y_eps = weekly_ref.loc[eps_ts_curr, "ltm_5y_avg"]
                p_ntm_pe = prev_px_yf / p_ntm_eps if p_ntm_eps > 0 else None
                c_ntm_pe = curr_px_yf / c_ntm_eps if c_ntm_eps > 0 else None
                p_cape = prev_px_yf / float(p_5y_eps) if pd.notna(p_5y_eps) and float(p_5y_eps) > 0 else None
                c_cape = curr_px_yf / float(c_5y_eps) if pd.notna(c_5y_eps) and float(c_5y_eps) > 0 else None
                daily_diff = {
                    "prev_date": prev_ts.strftime("%Y-%m-%d"),
                    "curr_date": live_date,
                    "prev_px": round(prev_px_yf, 2),
                    "curr_px": round(curr_px_yf, 2),
                    "prev_ntm_pe": round(p_ntm_pe, 2) if p_ntm_pe is not None else None,
                    "curr_ntm_pe": round(c_ntm_pe, 2) if c_ntm_pe is not None else None,
                    "delta_ntm_pe": round(c_ntm_pe - p_ntm_pe, 2) if (p_ntm_pe is not None and c_ntm_pe is not None) else None,
                    "prev_cape_tr": round(p_cape, 2) if p_cape is not None else None,
                    "curr_cape_tr": round(c_cape, 2) if c_cape is not None else None,
                    "delta_cape_tr": round(c_cape - p_cape, 2) if (p_cape is not None and c_cape is not None) else None,
                }

        if can_bridge and sp["yf_ticker"] in close.columns:
            live_px = float(close.loc[live_ts, sp["yf_ticker"]])
            last_row = df.iloc[-1]
            # 衔接最新盘后收盘价，并沿用最近一期 Bloomberg 周频盈利与滚动均值
            scale_pe = live_px / float(last_row["px"]) if float(last_row["px"]) > 0 else 1.0
            df.loc[live_ts] = {
                "px": live_px,
                "ltm_eps": float(last_row["ltm_eps"]),
                "ntm_eps": float(last_row["ntm_eps"]),
                "n24m_eps": float(last_row["n24m_eps"]) if pd.notna(last_row["n24m_eps"]) else np.nan,
                "bbg_pe": float(last_row["bbg_pe"]) * scale_pe if pd.notna(last_row["bbg_pe"]) else np.nan,
                "ltm_5y_avg": float(last_row["ltm_5y_avg"]) if pd.notna(last_row["ltm_5y_avg"]) else np.nan,
                "ltm_4y_avg": float(last_row["ltm_4y_avg"]) if pd.notna(last_row["ltm_4y_avg"]) else np.nan,
                "ltm_3y_avg": float(last_row["ltm_3y_avg"]) if pd.notna(last_row["ltm_3y_avg"]) else np.nan,
                "ntm_yoy": float(last_row["ntm_yoy"]) if pd.notna(last_row["ntm_yoy"]) else np.nan,
                "ltm_yoy": float(last_row["ltm_yoy"]) if pd.notna(last_row["ltm_yoy"]) else np.nan,
                "ntm_chg_13w": float(last_row["ntm_chg_13w"]) if pd.notna(last_row["ntm_chg_13w"]) else np.nan,
            }

        # Multi-horizon valuation metrics (aligned with Fidelity Earnings & Valuation methodology)
        df["eps_cape_tr"] = df["ltm_5y_avg"]
        df["eps_cape_12"] = (4.0 * df["ltm_4y_avg"] + df["ntm_eps"]) / 5.0
        df["eps_cape_24"] = (3.0 * df["ltm_3y_avg"] + df["ntm_eps"] + df["n24m_eps"]) / 5.0
        df["ltm_pe"] = df["px"] / df["ltm_eps"]
        df["ntm_pe"] = df["px"] / df["ntm_eps"]
        df["n24m_pe"] = df["px"] / df["n24m_eps"]
        # 5y CAPE (trailing): Price / 5-year (260w) average LTM EPS
        df["cape_tr"] = df["px"] / df["eps_cape_tr"]
        # 5y CAPE (n12m): Price / average(4 trailing years LTM EPS + 1 forward year NTM EPS)
        df["cape_12"] = df["px"] / df["eps_cape_12"]
        # 5y CAPE (n24m): Price / average(3 trailing years LTM EPS + NTM EPS + N24M EPS)
        df["cape_24"] = df["px"] / df["eps_cape_24"]

        sub = df.loc[display_start:].copy()
        m_low, m_mid, m_high = sp["river_multiples"]

        ntm_st = _valuation_series_stats(sub["ntm_pe"])
        ltm_st = _valuation_series_stats(sub["ltm_pe"])
        ctr_st = _valuation_series_stats(sub["cape_tr"])
        c12_st = _valuation_series_stats(sub["cape_12"])
        c24_st = _valuation_series_stats(sub["cape_24"])

        cur = sub.iloc[-1]
        ntm_pct = ntm_st.get("pct_rank", 0.5)
        ctr_pct = ctr_st.get("pct_rank", 0.5)
        chg_13w = round(float(cur["ntm_chg_13w"]), 4) if pd.notna(cur["ntm_chg_13w"]) else 0.0
        yoy_val = round(float(cur["ntm_yoy"]), 1) if pd.notna(cur["ntm_yoy"]) else 0.0
        cur_ntm_pe = round(float(cur["ntm_pe"]), 1)
        cur_cape_tr = round(float(cur["cape_tr"]), 1) if pd.notna(cur["cape_tr"]) else 0.0

        if chg_13w <= -0.02:
            diag = {
                "level": "danger",
                "label": "盈利预期下修期（谨防杀盈利陷阱）",
                "color": "#ef4444",
                "summary": (
                    f"近 13 周 NTM EPS 预期下修 {chg_13w:+.1%}，河道斜率走弱；"
                    f"此时即便 NTM P/E 回落至 {cur_ntm_pe:.1f}x，仍需等待盈利预期企稳。"
                ),
            }
        elif ntm_pct <= 0.15 and ctr_pct >= 0.65:
            diag = {
                "level": "warn",
                "label": "前瞻极低估 · 周期 CAPE 偏高（预期兑现分歧期）",
                "color": "#f59e0b",
                "summary": (
                    f"NTM P/E 仅 {cur_ntm_pe:.1f}x（10 年 {ntm_pct*100:.1f}% 极低分位，10Y 均值 {ntm_st['mean']:.1f}x），"
                    f"且近 13 周 NTM EPS 仍上修 {chg_13w:+.1%}（YoY {yoy_val:+.0f}%）；"
                    f"但 5y CAPE (trailing) 仍在 {cur_cape_tr:.1f}x（{ctr_pct*100:.0f}% 分位），说明市场正在激烈定价「高盈利预期能否兑现」的分歧——"
                    f"若盈利不砍单则是极佳赔率坑，若后续下修则易触发周期回落。"
                ),
            }
        elif ntm_pct <= 0.20:
            diag = {
                "level": "ok",
                "label": "高赔率好球带（盈利向上 + 估值消化充分）",
                "color": "#10b981",
                "summary": (
                    f"NTM P/E 回落至 {cur_ntm_pe:.1f}x（10 年 {ntm_pct*100:.1f}% 分位），"
                    f"5y CAPE 同步消化至 {cur_cape_tr:.1f}x，且近 13 周盈利预期维持正斜率（{chg_13w:+.1%}），具备较强中长期安全边际。"
                ),
            }
        elif ntm_pct >= 0.80:
            diag = {
                "level": "danger",
                "label": "估值偏贵区间（安全边际收窄）",
                "color": "#f43f5e",
                "summary": (
                    f"NTM P/E 达 {cur_ntm_pe:.1f}x（10 年 {ntm_pct*100:.1f}% 高位），"
                    f"股价位于上沿河道附近，对业绩不及预期或利率波动的容错空间较低。"
                ),
            }
        else:
            diag = {
                "level": "normal",
                "label": "估值中性区间（跟随盈利斜率与主趋势）",
                "color": "#38bdf8",
                "summary": (
                    f"NTM P/E {cur_ntm_pe:.1f}x（10 年均值 {ntm_st['mean']:.1f}x，分位 {ntm_pct*100:.0f}%），"
                    f"近 13 周 NTM EPS 变动 {chg_13w:+.1%}，估值无极端错杀或泡沫，以主模型趋势纪律为主。"
                ),
            }

        def _rlist(s_col, ndigits=2):
            return [round(float(x), ndigits) if pd.notna(x) else None for x in s_col]

        result["indices"][k] = {
            "name": sp["name"],
            "short_name": sp["short_name"],
            "bbg_ticker": sp["bbg_ticker"],
            "river_multiples": sp["river_multiples"],
            "river_multiples_by_basis": sp["river_multiples_by_basis"],
            "latest": {
                "date": sub.index[-1].strftime("%Y-%m-%d"),
                "px": round(float(cur["px"]), 2),
                "ltm_eps": round(float(cur["ltm_eps"]), 2),
                "ntm_eps": round(float(cur["ntm_eps"]), 2),
                "n24m_eps": round(float(cur["n24m_eps"]), 2) if pd.notna(cur["n24m_eps"]) else None,
                "eps_cape_tr": round(float(cur["eps_cape_tr"]), 2) if pd.notna(cur["eps_cape_tr"]) else None,
                "eps_cape_12": round(float(cur["eps_cape_12"]), 2) if pd.notna(cur["eps_cape_12"]) else None,
                "eps_cape_24": round(float(cur["eps_cape_24"]), 2) if pd.notna(cur["eps_cape_24"]) else None,
                "ltm_pe": round(float(cur["ltm_pe"]), 2),
                "bbg_pe": round(float(cur["bbg_pe"]), 2) if pd.notna(cur["bbg_pe"]) else None,
                "ntm_pe": round(float(cur["ntm_pe"]), 2),
                "n24m_pe": round(float(cur["n24m_pe"]), 2) if pd.notna(cur["n24m_pe"]) else None,
                "cape_tr": round(float(cur["cape_tr"]), 2) if pd.notna(cur["cape_tr"]) else None,
                "cape_12": round(float(cur["cape_12"]), 2) if pd.notna(cur["cape_12"]) else None,
                "cape_24": round(float(cur["cape_24"]), 2) if pd.notna(cur["cape_24"]) else None,
                "ntm_yoy": round(yoy_val, 1),
                "ltm_yoy": round(float(cur["ltm_yoy"]), 1) if pd.notna(cur["ltm_yoy"]) else None,
                "ntm_chg_13w": round(chg_13w, 4),
            },
            "stats": {
                "ntm_pe": ntm_st,
                "ltm_pe": ltm_st,
                "cape_tr": ctr_st,
                "cape_12": c12_st,
                "cape_24": c24_st,
            },
            "diagnosis": diag,
            "daily_change": daily_diff,
            "series": {
                "dates": [d.strftime("%Y-%m-%d") for d in sub.index],
                "px": _rlist(sub["px"], 2),
                "ntm_eps": _rlist(sub["ntm_eps"], 2),
                "ltm_eps": _rlist(sub["ltm_eps"], 2),
                "eps_cape_tr": _rlist(sub["eps_cape_tr"], 2),
                "eps_cape_12": _rlist(sub["eps_cape_12"], 2),
                "eps_cape_24": _rlist(sub["eps_cape_24"], 2),
                "river_low": _rlist(sub["ntm_eps"] * m_low, 1),
                "river_mid": _rlist(sub["ntm_eps"] * m_mid, 1),
                "river_high": _rlist(sub["ntm_eps"] * m_high, 1),
                "ltm_pe": _rlist(sub["ltm_pe"], 2),
                "ntm_pe": _rlist(sub["ntm_pe"], 2),
                "cape_tr": _rlist(sub["cape_tr"], 2),
                "cape_12": _rlist(sub["cape_12"], 2),
                "cape_24": _rlist(sub["cape_24"], 2),
                "ntm_yoy": _rlist(sub["ntm_yoy"], 1),
                "ltm_yoy": _rlist(sub["ltm_yoy"], 1),
            },
        }

    return result


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def load_alert_state(path: str = None) -> dict:
    path = path or ALERT_STATE_PATH
    default_state = {
        "last_checked_date": None,
        "last_alert_date": None,
        "last_alert_fingerprint": None,
        "last_heartbeat_week": None,
        "recent_alerts": [],
    }
    if not os.path.exists(path):
        return default_state
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            default_state.update(data)
    except Exception as e:
        print(f"Warning: failed to load {path}, resetting alert state: {e}")
    return default_state


def save_alert_state(state: dict, path: str = None) -> None:
    path = path or ALERT_STATE_PATH
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def detect_signal_mutations(
    bt: pd.DataFrame,
    close: pd.DataFrame,
    bench_idx: pd.Series,
    curr_radar: dict,
) -> dict:
    """
    严格对比 T 日与 T-1 日（均基于本次完整回测序列，无状态漂移）的信号状态，
    输出 P0（必动级）/ P1（变盘级）/ P2（边界预警级）突变清单与对比快照。
    """
    curr_ts = bt.index[-1]
    prev_ts = bt.index[-2] if len(bt) >= 2 else bt.index[-1]
    curr_row = bt.iloc[-1]
    prev_row = bt.iloc[-2] if len(bt) >= 2 else bt.iloc[-1]
    prev_5d_row = bt.iloc[-6] if len(bt) >= 6 else bt.iloc[0]

    prev_radar = build_radar_snapshot(close.loc[:prev_ts], bench_idx.loc[:prev_ts])

    curr_date = curr_ts.strftime("%Y-%m-%d")
    prev_date = prev_ts.strftime("%Y-%m-%d")

    curr_s = float(curr_row["S"])
    prev_s = float(prev_row["S"])
    curr_s_raw = float(curr_row["S_raw"])
    prev_s_raw = float(prev_row["S_raw"])
    curr_rv20 = float(curr_row["rv20"])
    prev_rv20 = float(prev_row["rv20"])
    curr_cash = bool(curr_row["cash_mode"])
    prev_cash = bool(prev_row["cash_mode"])
    curr_exec_net = float(curr_row["exec_net"])
    prev_exec_net = float(prev_row["exec_net"])
    curr_target_net = float(curr_row["target_net"])
    curr_gross = float(curr_row["target_gross"])
    prev_gross = float(prev_row["target_gross"])
    prev_5d_gross = float(prev_5d_row["target_gross"])

    curr_regime = get_regime(curr_s, curr_cash)
    prev_regime = get_regime(prev_s, prev_cash)

    events = []

    # --- P0-1: 全现金模式切换 ---
    cash_toggled = curr_cash != prev_cash
    if cash_toggled:
        if curr_cash:
            events.append(
                {
                    "code": "cash_mode_enter",
                    "level": "P0",
                    "title": "全现金避险模式触发",
                    "detail": (
                        f"S={curr_s:+.2f} (<0) 且 RV20={curr_rv20:.1%} (>45%)，"
                        f"强制清仓至 Gross 0.0% / Net 0.0%（昨日 Net {prev_exec_net:+.1%} / Gross {prev_gross:.1%}）"
                    ),
                    "direction": "bearish",
                }
            )
        else:
            events.append(
                {
                    "code": "cash_mode_exit",
                    "level": "P0",
                    "title": "全现金模式解除（重新开仓）",
                    "detail": (
                        f"S={curr_s:+.2f}、RV20={curr_rv20:.1%} 退出极端高波转弱区，"
                        f"恢复 Exec Net {curr_exec_net:+.1%} / Target Gross {curr_gross:.1%}"
                    ),
                    "direction": "bullish",
                }
            )

    # --- P0-2: 正式触发调仓（突破 15% 缓冲或全现金强制归零/恢复） ---
    delta_net = curr_exec_net - prev_exec_net
    if abs(delta_net) >= 1e-6:
        action_title = "正式触发加仓" if delta_net > 0 else "正式触发减仓"
        events.append(
            {
                "code": "exec_net_rebalance",
                "level": "P0",
                "title": action_title,
                "detail": (
                    f"Exec Net {prev_exec_net:+.1%} → {curr_exec_net:+.1%}（变动 {delta_net:+.1%}，"
                    f"原始目标 {curr_target_net:+.1%}）"
                ),
                "direction": "bullish" if delta_net > 0 else "bearish",
            }
        )

    # --- P0-3: 目标总敞口大幅变动（非全现金切换时独立监测） ---
    delta_gross_1d = curr_gross - prev_gross
    delta_gross_5d = curr_gross - prev_5d_gross
    if not cash_toggled:
        if abs(delta_gross_1d) >= ALERT_CONFIG["gross_1d_threshold"]:
            events.append(
                {
                    "code": "gross_shift_1d",
                    "level": "P0",
                    "title": "目标杠杆单日大幅变动",
                    "detail": (
                        f"Target Gross {prev_gross:.1%} → {curr_gross:.1%}（单日 {delta_gross_1d:+.1%}，"
                        f"RV20 {prev_rv20:.1%} → {curr_rv20:.1%}）"
                    ),
                    "direction": "bullish" if delta_gross_1d > 0 else "bearish",
                }
            )
        elif abs(delta_gross_5d) >= ALERT_CONFIG["gross_5d_threshold"]:
            events.append(
                {
                    "code": "gross_shift_5d",
                    "level": "P0",
                    "title": "目标杠杆 5 日累计大幅调整",
                    "detail": (
                        f"Target Gross 近 5 日 {prev_5d_gross:.1%} → {curr_gross:.1%}（累计 {delta_gross_5d:+.1%}，"
                        f"当前 RV20 {curr_rv20:.1%}）"
                    ),
                    "direction": "bullish" if delta_gross_5d > 0 else "bearish",
                }
            )

    # --- P1-4: 市场状态（Regime）区间跃迁 ---
    if not cash_toggled and curr_regime["label"] != prev_regime["label"]:
        events.append(
            {
                "code": "regime_change",
                "level": "P1",
                "title": "市场状态区间跃迁",
                "detail": (
                    f"{prev_regime['label']} → {curr_regime['label']}（S: {prev_s:+.2f} → {curr_s:+.2f}）"
                ),
                "direction": "bullish" if curr_s > prev_s else "bearish",
            }
        )

    # --- P1-5: 信用利差辅助雷达变灯 ---
    prev_cr = prev_radar["credit"]
    curr_cr = curr_radar["credit"]
    if curr_cr["level"] != prev_cr["level"]:
        cr_dir = "bullish" if curr_cr["level"] == "ok" else ("bearish" if curr_cr["level"] == "danger" else "neutral")
        events.append(
            {
                "code": f"credit_radar_{prev_cr['level']}_to_{curr_cr['level']}",
                "level": "P1",
                "title": "信用利差雷达变灯",
                "detail": (
                    f"{prev_cr['label']} → {curr_cr['label']}（偏离120D: {prev_cr['dev_pct']:+.2%} → {curr_cr['dev_pct']:+.2%}）"
                ),
                "direction": cr_dir,
            }
        )

    # --- P1-6: VIX 期限结构辅助雷达变灯 ---
    prev_vt = prev_radar["vix_term"]
    curr_vt = curr_radar["vix_term"]
    if curr_vt["level"] != prev_vt["level"]:
        p_ratio = f"{prev_vt['ratio']:.3f}" if prev_vt["ratio"] is not None else "--"
        c_ratio = f"{curr_vt['ratio']:.3f}" if curr_vt["ratio"] is not None else "--"
        vt_dir = "bullish" if curr_vt["level"] == "ok" else ("bearish" if curr_vt["level"] == "danger" else "neutral")
        events.append(
            {
                "code": f"vix_radar_{prev_vt['level']}_to_{curr_vt['level']}",
                "level": "P1",
                "title": "VIX 期限结构雷达变灯",
                "detail": f"{prev_vt['label']} → {curr_vt['label']}（VIX/VIX3M: {p_ratio} → {c_ratio}）",
                "direction": vt_dir,
            }
        )

    # --- P1-7: 单日动量剧震 ---
    delta_s_raw = curr_s_raw - prev_s_raw
    delta_s = curr_s - prev_s
    if (
        abs(delta_s_raw) >= ALERT_CONFIG["s_raw_1d_threshold"]
        or abs(delta_s) >= ALERT_CONFIG["s_1d_threshold"]
    ):
        events.append(
            {
                "code": "momentum_shock",
                "level": "P1",
                "title": "单日动量剧烈波动",
                "detail": (
                    f"未平滑 S_raw {prev_s_raw:+.2f} → {curr_s_raw:+.2f} ({delta_s_raw:+.2f})；"
                    f"平滑 S {prev_s:+.2f} → {curr_s:+.2f} ({delta_s:+.2f})"
                ),
                "direction": "bullish" if delta_s_raw > 0 else "bearish",
            }
        )

    # --- P2-8: 逼近 15% 调仓缓冲线（前瞻预警） ---
    net_gap = curr_target_net - curr_exec_net
    if (
        not curr_cash
        and abs(delta_net) < 1e-6
        and abs(net_gap) >= ALERT_CONFIG["buffer_near_threshold"]
    ):
        events.append(
            {
                "code": "buffer_proximity",
                "level": "P2",
                "title": "逼近 15% 调仓缓冲线",
                "detail": (
                    f"目标 Net {curr_target_net:+.1%} vs 执行 Net {curr_exec_net:+.1%}（偏离 {net_gap:+.1%}，"
                    f"距触发调仓仅差 {max(0.0, CONFIG['rebalance_buffer'] - abs(net_gap)):.1%}）"
                ),
                "direction": "bullish" if net_gap > 0 else "bearish",
            }
        )

    # --- P2-9: 逼近全现金模式边界 ---
    if (
        not curr_cash
        and curr_s < 0
        and ALERT_CONFIG["cash_rv20_near_enter"] <= curr_rv20 <= CONFIG["cash_mode_rv20"]
    ):
        events.append(
            {
                "code": "cash_mode_near_enter",
                "level": "P2",
                "title": "逼近全现金避险触发线",
                "detail": f"当前 S={curr_s:+.2f} (<0) 且 RV20={curr_rv20:.1%}，接近 45.0% 全现金触发阈值",
                "direction": "bearish",
            }
        )
    elif curr_cash and (
        curr_rv20 <= ALERT_CONFIG["cash_rv20_near_exit"]
        or curr_s >= ALERT_CONFIG["cash_s_near_exit"]
    ):
        events.append(
            {
                "code": "cash_mode_near_exit",
                "level": "P2",
                "title": "逼近解除全现金模式",
                "detail": (
                    f"当前 S={curr_s:+.2f} / RV20={curr_rv20:.1%}，"
                    f"接近退出全现金观望（需 S≥0 或 RV20≤45.0%）"
                ),
                "direction": "bullish",
            }
        )

    level_rank = {"P0": 3, "P1": 2, "P2": 1}
    highest_level = "NONE"
    for ev in events:
        if highest_level == "NONE" or level_rank[ev["level"]] > level_rank[highest_level]:
            highest_level = ev["level"]

    notify_p2 = _env_flag("NOTIFY_P2", default=False)
    actionable_levels = {"P0", "P1", "P2"} if notify_p2 else {"P0", "P1"}
    actionable_events = [e for e in events if e["level"] in actionable_levels]

    fp_payload = {
        "date": curr_date,
        "events": sorted(f"{e['level']}:{e['code']}" for e in actionable_events),
    }
    fingerprint = hashlib.sha256(
        json.dumps(fp_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    prev_target_net = float(prev_row["target_net"])
    curr_qqq = float(close.loc[curr_ts, "QQQ"])
    prev_qqq = float(close.loc[prev_ts, "QQQ"])
    curr_sox = float(close.loc[curr_ts, "^SOX"])
    prev_sox = float(close.loc[prev_ts, "^SOX"])
    curr_ndx = float(close.loc[curr_ts, "^NDX"])
    prev_ndx = float(close.loc[prev_ts, "^NDX"])
    curr_spx = float(close.loc[curr_ts, "^GSPC"])
    prev_spx = float(close.loc[prev_ts, "^GSPC"])
    curr_vix = float(close.loc[curr_ts, "^VIX"])
    prev_vix = float(close.loc[prev_ts, "^VIX"])

    qqq_ret_1d = (curr_qqq / prev_qqq - 1.0) if prev_qqq > 0 else 0.0
    sox_ret_1d = (curr_sox / prev_sox - 1.0) if prev_sox > 0 else 0.0
    ndx_ret_1d = (curr_ndx / prev_ndx - 1.0) if prev_ndx > 0 else 0.0
    spx_ret_1d = (curr_spx / prev_spx - 1.0) if prev_spx > 0 else 0.0
    bench_ret_1d = float(curr_row["bench_ret"])

    return {
        "date": curr_date,
        "prev_date": prev_date,
        "highest_level": highest_level,
        "has_mutation": len(actionable_events) > 0,
        "event_count": len(events),
        "actionable_count": len(actionable_events),
        "fingerprint": fingerprint,
        "events": events,
        "market_1d": {
            "qqq_ret": round(qqq_ret_1d, 4),
            "sox_ret": round(sox_ret_1d, 4),
            "bench_ret": round(bench_ret_1d, 4),
            "ndx_ret": round(ndx_ret_1d, 4),
            "spx_ret": round(spx_ret_1d, 4),
            "vix_chg": round(curr_vix - prev_vix, 2),
        },
        "prev_snapshot": {
            "date": prev_date,
            "S": round(prev_s, 3),
            "S_raw": round(prev_s_raw, 3),
            "scores": {
                "trend": round(float(prev_row["score_trend"]), 3),
                "lead": round(float(prev_row["score_lead"]), 3),
            },
            "target_net": round(prev_target_net, 4),
            "exec_net": round(prev_exec_net, 4),
            "target_gross": round(prev_gross, 4),
            "realized_vol_20d": round(prev_rv20, 4),
            "cash_mode": prev_cash,
            "regime_label": prev_regime["label"],
            "qqq_price": round(prev_qqq, 2),
            "ndx_price": round(prev_ndx, 2),
            "vix": round(prev_vix, 2),
            "credit_level": prev_cr["level"],
            "credit_label": prev_cr["label"],
            "credit_dev_pct": prev_cr["dev_pct"],
            "vix_term_level": prev_vt["level"],
            "vix_term_label": prev_vt["label"],
            "vix_term_ratio": prev_vt["ratio"],
        },
    }


def _sign_feishu_payload(body: dict, secret: str) -> dict:
    """飞书自定义机器人开启「签名校验」时自动生成 timestamp + sign"""
    if not secret:
        return body
    timestamp = str(int(time.time()))
    string_to_sign = f"{timestamp}\n{secret}"
    hmac_code = hmac.new(
        string_to_sign.encode("utf-8"), digestmod=hashlib.sha256
    ).digest()
    signed = dict(body)
    signed["timestamp"] = timestamp
    signed["sign"] = base64.b64encode(hmac_code).decode("utf-8")
    return signed


def _get_pat_expiry_notice(now_bjt: datetime = None) -> dict:
    """检查外部定时任务 GitHub PAT 是否临近到期（默认提前 14 天提示，最后 2 天强提醒）"""
    exp_str = (os.getenv("PAT_EXPIRES_AT") or ALERT_CONFIG.get("pat_expires_at") or "").strip()
    if not exp_str:
        return None
    try:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
    except ValueError:
        return None

    now_bjt = now_bjt or datetime.now(BJT)
    days_left = (exp_date - now_bjt.date()).days
    warn_days = int(ALERT_CONFIG.get("pat_warn_days", 14))
    urgent_days = int(ALERT_CONFIG.get("pat_urgent_days", 2))
    if days_left > warn_days:
        return None

    gh_url = "https://github.com/settings/personal-access-tokens"
    cron_url = "https://console.cron-job.org"
    if days_left > 0:
        feishu_md = (
            f"🔑 **【GitHub Token 即将到期】**\n"
            f"cron-job.org 定时触发所用的 `quant-exposure-cron-trigger` 将于 **{exp_str}** 到期（剩余 **{days_left} 天**）。\n"
            f"请前往 [GitHub Token 设置页]({gh_url}) 点击 Regenerate 续期，并同步更新至 [cron-job.org]({cron_url})（约 20 秒）。"
        )
        plain_text = (
            f"🔑 [Token 到期提醒] quant-exposure-cron-trigger 将于 {exp_str} 到期（剩余 {days_left} 天），"
            f"请前往 {gh_url} 续期并更新至 {cron_url}"
        )
    else:
        feishu_md = (
            f"🚨 **【GitHub Token 今日/已到期】**\n"
            f"`quant-exposure-cron-trigger` 到期日为 **{exp_str}**（已剩 {days_left} 天），可能导致自动触发返回 401！\n"
            f"请立即前往 [GitHub Token 设置页]({gh_url}) 重新生成并更新至 [cron-job.org]({cron_url})。"
        )
        plain_text = (
            f"🚨 [Token 已到期] quant-exposure-cron-trigger 到期日为 {exp_str}，"
            f"请立即前往 {gh_url} 重新生成并更新至 {cron_url}"
        )

    return {
        "expires_at": exp_str,
        "days_left": days_left,
        "urgent": days_left <= urgent_days,
        "feishu_md": feishu_md,
        "plain_text": plain_text,
    }


def build_feishu_card(payload: dict, mode: str = "alert", now_bjt: datetime = None) -> dict:
    """构建飞书富文本交互卡片（支持 P0/P1 信号突变、周六心跳周报、通道测试、Token 到期提醒）"""
    latest = payload["latest"]
    radar = payload["radar"]
    monitor = payload["signal_monitor"]
    prev = monitor["prev_snapshot"]
    events = monitor["events"]
    highest = monitor["highest_level"]
    pat_notice = _get_pat_expiry_notice(now_bjt)

    cr = radar["credit"]
    vt = radar["vix_term"]
    vt_str = f"{vt['ratio']:.3f}" if vt["ratio"] is not None else "--"
    prev_vt_str = f"{prev['vix_term_ratio']:.3f}" if prev["vix_term_ratio"] is not None else "--"

    if mode == "test":
        title = f"🧪 [测试卡片] Tech/AI 量化敞口信号告警通道 ({latest['date']})"
        template = "turquoise"
    elif mode == "pat_expiry":
        title = f"🔑 [Token 续期提醒] GitHub 定时触发 Token 即将到期 ({latest['date']})"
        template = "red" if (pat_notice and pat_notice["days_left"] <= 0) else "orange"
    elif mode == "heartbeat":
        title = f"📡 [周报心跳] Tech/AI 量化敞口监测正常运行 ({latest['date']})"
        template = "orange" if pat_notice else "blue"
    elif highest == "P0":
        p0_dirs = {e["direction"] for e in events if e["level"] == "P0"}
        template = "green" if p0_dirs == {"bullish"} else "red"
        title = f"🚨 [P0 信号突变] Tech/AI 量化敞口终端 {CONFIG['model_version']} ({latest['date']})"
    else:
        title = f"⚠️ [P1 信号变盘] Tech/AI 量化敞口终端 {CONFIG['model_version']} ({latest['date']})"
        template = "orange"

    level_icon = {"P0": "🔴", "P1": "🟠", "P2": "🟡"}
    if events:
        event_lines = [
            f"{level_icon.get(e['level'], '•')} **[{e['level']}] {e['title']}**：{e['detail']}"
            for e in events
        ]
        events_md = "**【触发事件】**\n" + "\n".join(event_lines)
    elif mode == "test":
        events_md = (
            "**【通道验证】**\n"
            "✅ 飞书 Webhook 与富文本卡片渲染正常。以下展示最新交易日实盘状态快照："
        )
    elif mode == "pat_expiry":
        events_md = (
            "**【当前市场状态】**\n"
            "✅ 本交易日无新增 P0/P1 信号突变，本条消息专为提醒续期 GitHub Token 发送。"
        )
    else:
        events_md = (
            "**【本周状态】**\n"
            "✅ 本周监控脚本运行正常，最近交易日无新增 P0/P1 信号突变，保持现有敞口纪律即可。"
        )

    regime_diff = (
        f"{prev['regime_label']} → **{latest['regime']['label']}**"
        if prev["regime_label"] != latest["regime"]["label"]
        else f"**{latest['regime']['label']}**（维持）"
    )
    net_diff = (
        f"{prev['exec_net']:+.1%} → **{latest['exec_net']:+.1%}**"
        if abs(prev["exec_net"] - latest["exec_net"]) >= 1e-6
        else f"**{latest['exec_net']:+.1%}**（原始 {latest['target_net']:+.1%}）"
    )
    gross_diff = (
        f"{prev['target_gross']:.1%} → **{latest['target_gross']:.1%}**"
        if abs(prev["target_gross"] - latest["target_gross"]) >= 0.005
        else f"**{latest['target_gross']:.1%}**"
    )

    elements = []
    if pat_notice:
        elements.append({"tag": "div", "text": {"tag": "lark_md", "content": pat_notice["feishu_md"]}})
        elements.append({"tag": "hr"})
    elements.extend([
        {"tag": "div", "text": {"tag": "lark_md", "content": events_md}},
        {"tag": "hr"},
        {
            "tag": "div",
            "fields": [
                {
                    "is_short": False,
                    "text": {
                        "tag": "lark_md",
                        "content": f"**市场状态（{prev['date']} → {latest['date']}）**\n{regime_diff}",
                    },
                },
                {
                    "is_short": True,
                    "text": {
                        "tag": "lark_md",
                        "content": (
                            f"**综合共识得分 S**\n"
                            f"{prev['S']:+.2f} → **{latest['S']:+.2f}**（未平滑 {latest['S_raw']:+.2f}）"
                        ),
                    },
                },
                {
                    "is_short": True,
                    "text": {
                        "tag": "lark_md",
                        "content": (
                            f"**因子拆解**\n"
                            f"长期趋势 {latest['scores']['trend']:+.2f} ｜ 相对标普 {latest['scores']['lead']:+.2f}"
                        ),
                    },
                },
                {
                    "is_short": True,
                    "text": {
                        "tag": "lark_md",
                        "content": f"**🎯 Exec Net**\n{net_diff}",
                    },
                },
                {
                    "is_short": True,
                    "text": {
                        "tag": "lark_md",
                        "content": f"**⚖️ Target Gross（RV20 {latest['realized_vol_20d']:.1%}）**\n{gross_diff}",
                    },
                },
                {
                    "is_short": True,
                    "text": {
                        "tag": "lark_md",
                        "content": (
                            f"**📌 参考配比**\n"
                            f"Long {latest['target_long']:.1%} / Short {latest['target_short']:.1%}"
                        ),
                    },
                },
                {
                    "is_short": True,
                    "text": {
                        "tag": "lark_md",
                        "content": f"**QQQ / VIX**\n{latest['qqq_price']:.2f} / {latest['vix']:.2f}",
                    },
                },
            ],
        },
        {"tag": "hr"},
        {
            "tag": "div",
            "text": {
                "tag": "lark_md",
                "content": (
                    f"**🛰 独立辅助雷达**\n"
                    f"• 信用利差偏离120D：`{prev['credit_dev_pct']:+.2%}` → **`{cr['dev_pct']:+.2%}`**（{cr['label']}）\n"
                    f"• VIX / VIX3M：`{prev_vt_str}` → **`{vt_str}`**（{vt['label']}）\n"
                    f"**💡 操作指引**：{latest['regime']['action']}"
                ),
            },
        },
        {
            "tag": "action",
            "actions": [
                {
                    "tag": "button",
                    "text": {"tag": "plain_text", "content": "打开量化敞口终端查看图表"},
                    "type": "primary",
                    "url": TERMINAL_URL,
                }
            ],
        },
        {
            "tag": "note",
            "elements": [
                {
                    "tag": "plain_text",
                    "content": f"Model {CONFIG['model_version']} | Updated {payload['updated_at_utc']} | GitHub Cloud Sentinel",
                }
            ],
        },
    ])

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "template": template,
                "title": {"tag": "plain_text", "content": title},
            },
            "elements": elements,
        },
    }


def build_plain_text_message(payload: dict, mode: str = "alert", now_bjt: datetime = None) -> str:
    latest = payload["latest"]
    radar = payload["radar"]
    monitor = payload["signal_monitor"]
    prev = monitor["prev_snapshot"]
    events = monitor["events"]
    vt = radar["vix_term"]
    cr = radar["credit"]
    vt_str = f"{vt['ratio']:.3f}" if vt["ratio"] is not None else "--"
    pat_notice = _get_pat_expiry_notice(now_bjt)

    if mode == "test":
        header = f"🧪 [测试推送] Tech/AI 量化敞口终端 {CONFIG['model_version']} ({latest['date']})"
    elif mode == "pat_expiry":
        header = f"🔑 [Token 续期提醒] GitHub 定时触发 Token 即将到期 ({latest['date']})"
    elif mode == "heartbeat":
        header = f"📡 [周报心跳] Tech/AI 量化敞口监测正常运行 ({latest['date']})"
    else:
        header = f"🚨 [{monitor['highest_level']} 信号突变] Tech/AI 量化敞口终端 {CONFIG['model_version']} ({latest['date']})"

    lines = [header]
    if pat_notice:
        lines.append(pat_notice["plain_text"])
    if events:
        lines.append("【触发事件】")
        for e in events:
            lines.append(f"• [{e['level']}] {e['title']}：{e['detail']}")
    elif mode == "heartbeat":
        lines.append("• 本周无新增 P0/P1 信号突变，监控链路正常。")
    lines.extend(
        [
            "——————————————",
            f"状态：{prev['regime_label']} → {latest['regime']['label']}",
            f"综合共识得分 S：{prev['S']:+.2f} → {latest['S']:+.2f}（趋势 {latest['scores']['trend']:+.2f} / 相对 {latest['scores']['lead']:+.2f}）",
            f"🎯 Exec Net：{prev['exec_net']:+.1%} → {latest['exec_net']:+.1%}（原始 {latest['target_net']:+.1%}）",
            f"⚖️ Target Gross：{prev['target_gross']:.1%} → {latest['target_gross']:.1%}（RV20 {latest['realized_vol_20d']:.1%}）",
            f"📌 参考配比：Long {latest['target_long']:.1%} / Short {latest['target_short']:.1%}",
            "——————————————",
            f"🛰 信用利差偏离120D: {cr['dev_pct']:+.2%} ({cr['label']})",
            f"🛰 VIX/VIX3M: {vt_str} ({vt['label']})",
            f"🔗 终端看板：{TERMINAL_URL}",
        ]
    )
    return "\n".join(lines)


def _format_http_error(exc: Exception) -> str:
    """脱敏 HTTP 异常输出，避免在公开 CI 日志中泄露含 Webhook/Token 的完整 URL"""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return f"{type(exc).__name__} (HTTP {status})"
    return type(exc).__name__


def dispatch_channels(payload: dict, mode: str, dry_run: bool = False) -> bool:
    """发送通知到飞书富文本卡片（及可选 Telegram）；返回是否至少有一个通道推送成功"""
    feishu_url = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    feishu_secret = os.getenv("FEISHU_WEBHOOK_SECRET", "").strip()
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    feishu_body = build_feishu_card(payload, mode=mode)
    plain_msg = build_plain_text_message(payload, mode=mode)

    if dry_run:
        print(f"\n=== [DRY RUN] Notification mode={mode} ===")
        print(plain_msg)
        print("=== [DRY RUN] Feishu Card JSON ===")
        print(json.dumps(feishu_body, ensure_ascii=False, indent=2))
        return True

    sent_any = False

    if feishu_url:
        try:
            signed_body = _sign_feishu_payload(feishu_body, feishu_secret)
            resp = requests.post(feishu_url, json=signed_body, timeout=15)
            resp.raise_for_status()
            resp_json = resp.json() if resp.content else {}
            if resp_json.get("code", 0) == 0 or resp_json.get("StatusCode", 0) == 0:
                print(f"Feishu {mode} card sent successfully.")
                sent_any = True
            else:
                err_code = resp_json.get("code", resp_json.get("StatusCode"))
                err_msg = resp_json.get("msg", resp_json.get("StatusMessage"))
                print(f"Feishu push returned non-zero code: code={err_code}, msg={err_msg}")
        except Exception as e:
            print(f"Feishu push failed: {_format_http_error(e)}")
    else:
        print("FEISHU_WEBHOOK_URL not configured; skipping Feishu push.")

    if tg_token and tg_chat:
        try:
            resp = requests.post(
                f"https://api.telegram.org/bot{tg_token}/sendMessage",
                json={"chat_id": tg_chat, "text": plain_msg},
                timeout=15,
            )
            resp.raise_for_status()
            print(f"Telegram {mode} notification sent successfully.")
            sent_any = True
        except Exception as e:
            print(f"Telegram push failed: {_format_http_error(e)}")

    return sent_any


def send_notifications(
    payload: dict,
    test_alert: bool = False,
    force_notify: bool = False,
    force_heartbeat: bool = False,
    dry_run: bool = False,
):
    """事件驱动通知调度：P0/P1 突变立即推送（幂等防重）+ 周六心跳周报 + 测试模式"""
    state = load_alert_state()
    monitor = payload["signal_monitor"]
    latest_date = monitor["date"]
    fingerprint = monitor["fingerprint"]

    now_bjt = datetime.now(BJT)
    iso_year, iso_week, _ = now_bjt.isocalendar()
    current_week_key = f"{iso_year}-W{iso_week:02d}"
    is_saturday_bjt = now_bjt.weekday() == 5

    state["last_checked_date"] = latest_date

    # 1. 测试通道模式（不污染去重状态）
    if test_alert:
        print("Running in TEST_ALERT mode: dispatching test card...")
        dispatch_channels(payload, mode="test", dry_run=dry_run)
        return

    # 2. P0/P1 信号突变推送（幂等去重）
    if monitor["has_mutation"]:
        already_sent = (
            state.get("last_alert_date") == latest_date
            and state.get("last_alert_fingerprint") == fingerprint
        )
        # 始终记录审计日志（按 date+fingerprint 去重）
        recent = state.get("recent_alerts", [])
        if not any(
            r.get("date") == latest_date and r.get("fingerprint") == fingerprint
            for r in recent
        ):
            recent.append(
                {
                    "date": latest_date,
                    "highest_level": monitor["highest_level"],
                    "fingerprint": fingerprint,
                    "events": [
                        {"level": e["level"], "code": e["code"], "title": e["title"]}
                        for e in monitor["events"]
                    ],
                }
            )
            state["recent_alerts"] = recent[-30:]

        if already_sent and not force_notify:
            print(
                f"Signal mutation on {latest_date} (fp={fingerprint}) already alerted; skipping duplicate push."
            )
        else:
            print(
                f"Detected {monitor['highest_level']} signal mutation on {latest_date} "
                f"({monitor['actionable_count']} actionable event(s)); dispatching alert..."
            )
            if dispatch_channels(payload, mode="alert", dry_run=dry_run) and not dry_run:
                state["last_alert_date"] = latest_date
                state["last_alert_fingerprint"] = fingerprint
        if not dry_run:
            save_alert_state(state)
        return

    # 3. 周六早间心跳周报（确认云端哨兵存活；到期前 14 天会自动附带 Token 续期提醒）
    if is_saturday_bjt or force_heartbeat:
        if state.get("last_heartbeat_week") == current_week_key and not force_notify:
            print(f"Weekly heartbeat for {current_week_key} already sent; skipping.")
        else:
            print(f"Dispatching weekly Saturday heartbeat for {current_week_key}...")
            if dispatch_channels(payload, mode="heartbeat", dry_run=dry_run) and not dry_run:
                state["last_heartbeat_week"] = current_week_key
        if not dry_run:
            save_alert_state(state)
        return

    # 3.5 Token 到期前最后 2 天强提醒（即使无行情突变且非周六，每天提醒一次直到续期）
    pat_notice = _get_pat_expiry_notice(now_bjt)
    today_bjt_str = now_bjt.strftime("%Y-%m-%d")
    if pat_notice and pat_notice["urgent"]:
        if state.get("last_pat_urgent_date") == today_bjt_str and not force_notify:
            print(f"Urgent PAT expiry reminder for {today_bjt_str} already sent; skipping.")
        else:
            print(
                f"GitHub PAT expires on {pat_notice['expires_at']} "
                f"({pat_notice['days_left']} day(s) left); dispatching urgent reminder..."
            )
            if dispatch_channels(payload, mode="pat_expiry", dry_run=dry_run) and not dry_run:
                state["last_pat_urgent_date"] = today_bjt_str
        if not dry_run:
            save_alert_state(state)
        return

    # 4. 平静交易日：静默不打扰
    print(
        f"No actionable signal mutation on {latest_date} (highest={monitor['highest_level']}); staying silent."
    )
    if not dry_run:
        save_alert_state(state)


def main(
    test_alert: bool = False,
    force_notify: bool = False,
    force_heartbeat: bool = False,
    dry_run_alerts: bool = False,
    allow_intraday: bool = False,
):
    close = download_close_data(
        CORE_TICKERS, AUX_TICKERS, CONFIG["start_date"], allow_intraday=allow_intraday
    )

    ret_qqq = close["QQQ"].pct_change().fillna(0)
    ret_sox = close["^SOX"].pct_change().fillna(0)
    ret_bench = 0.70 * ret_qqq + 0.30 * ret_sox
    bench_idx = (1 + ret_bench).cumprod()
    rf_daily = (close["^IRX"] / 100.0).clip(lower=0) / 252.0
    spx = close["^GSPC"]

    df = pd.DataFrame(index=close.index)

    # 基础序列（严格无未来函数）
    ma50 = bench_idx.rolling(50).mean()
    ma200 = bench_idx.rolling(200).mean()
    rv20 = ret_bench.rolling(20).std() * np.sqrt(252)
    rv60 = ret_bench.rolling(60).std() * np.sqrt(252)
    rel_spx = bench_idx / spx
    rel_ma150 = rel_spx.rolling(150).mean()

    # ==========================================
    # v3.0 极简 2 因子市场共识打分（零门控、零冗余补丁）
    # ==========================================
    # 1. 绝对共识：科技长期趋势 (65%) = 200D 波动率归一化均线距离 + 50/200 结构
    vol_norm = rv60.clip(0.15, 0.55)
    z_ma200 = np.tanh((bench_idx / ma200 - 1) / (vol_norm * np.sqrt(200 / 252) * 0.75))
    z_cross = np.tanh((ma50 / ma200 - 1) * 10.0)
    df["score_trend"] = (0.60 * z_ma200 + 0.40 * z_cross).clip(-1, 1)

    # 2. 相对共识：科技相对标普 500 领导力 (35%)
    df["score_lead"] = np.tanh((rel_spx / rel_ma150 - 1) * 10.0).clip(-1, 1)

    # 综合共识得分 S（10 日 EMA 平滑）
    df["S_raw"] = (0.65 * df["score_trend"] + 0.35 * df["score_lead"]).clip(-1, 1)
    df["S"] = df["S_raw"].ewm(span=CONFIG["ema_span"], adjust=False).mean().clip(-1, 1)

    # ==========================================
    # 单一平滑 Net 映射 + 独立波动率 Gross 风控层 (v3.1 方案 D: 0%~150% + 全现金模式)
    # ==========================================
    df["raw_net"] = df["S"].apply(map_net)

    # Gross 仅由 20D 实现波动率目标法驱动（下限放开至 0%）
    vol_scalar = (CONFIG["target_vol_gross"] / rv20).clip(0.00, 1.00)
    base_gross = (CONFIG["max_gross"] * vol_scalar).clip(CONFIG["min_gross"], CONFIG["max_gross"])

    # 极端高波转弱全现金观望模式：当共识转弱 (S < 0) 且 20D 实现波动率 > 45% -> 强制 Gross=0%, Net=0%
    cash_mode_series = (df["S"] < 0.0) & (rv20 > CONFIG["cash_mode_rv20"])
    df["cash_mode"] = cash_mode_series
    df["target_gross"] = np.where(cash_mode_series, 0.0, base_gross)
    raw_net_eff = np.where(cash_mode_series, 0.0, df["raw_net"])
    df["target_net"] = np.clip(raw_net_eff, -df["target_gross"], df["target_gross"])

    # 15% 调仓缓冲区（全现金模式下强制归零，确保 |exec_net| <= target_gross=0）
    exec_net = [0.50]
    for i in range(1, len(df)):
        val = df["target_net"].iloc[i]
        cm = bool(cash_mode_series.iloc[i])
        if pd.isna(val):
            exec_net.append(exec_net[-1])
        elif cm:
            exec_net.append(0.0)
        elif abs(val - exec_net[-1]) >= CONFIG["rebalance_buffer"]:
            exec_net.append(float(val))
        else:
            exec_net.append(exec_net[-1])
    df["exec_net"] = exec_net
    # 确保逻辑上参考多空始终满足 Gross >= |exec_net|（若缓冲保留了旧 Net 且未触发全现金，显示上界）
    eff_gross_disp = np.where(cash_mode_series, 0.0, np.maximum(df["target_gross"], np.abs(df["exec_net"])))
    df["target_long"] = (eff_gross_disp + df["exec_net"]) / 2
    df["target_short"] = (eff_gross_disp - df["exec_net"]) / 2

    # ==========================================
    # 回测引擎（200 日均线预热后，严格 T-1 信号执行 T 日收益）
    # ==========================================
    df["rv20"] = rv20
    df["ma200_ready"] = ma200
    bt = df.dropna().copy()
    bt["bench_ret"] = ret_bench.loc[bt.index]
    bt["qqq_ret"] = ret_qqq.loc[bt.index]
    bt["rf"] = rf_daily.loc[bt.index]

    pos = bt["exec_net"].shift(1).fillna(0.5)
    turnover = pos.diff().abs().fillna(0)
    cash_weight = 1.0 - pos
    interest = np.where(
        cash_weight >= 0,
        cash_weight * bt["rf"],
        cash_weight * (bt["rf"] + CONFIG["margin_spread"] / 252.0),
    )
    bt["strat_ret"] = pos * bt["bench_ret"] + interest - turnover * CONFIG["tx_cost"]
    bt["strat_nav"] = (1 + bt["strat_ret"]).cumprod()
    bt["bench_nav"] = (1 + bt["bench_ret"]).cumprod()
    bt["qqq_nav"] = (1 + bt["qqq_ret"]).cumprod()
    bt["strat_dd"] = bt["strat_nav"] / bt["strat_nav"].cummax() - 1
    bt["bench_dd"] = bt["bench_nav"] / bt["bench_nav"].cummax() - 1

    annual_turnover = float(turnover.sum() / (len(bt) / 252.0))
    rebalance_count = int((turnover > 0).sum())
    net_short_pct = float((bt["exec_net"] < 0).mean())
    cash_mode_pct = float(bt["cash_mode"].mean())

    crises_def = [
        ("2000-2002 互联网泡沫", "2000-03-01", "2002-10-31"),
        ("2008 全球金融危机", "2007-11-01", "2009-03-09"),
        ("2018 Q4 加息缩表回调", "2018-10-01", "2018-12-24"),
        ("2020 疫情熔断", "2020-02-19", "2020-03-23"),
        ("2022 美联储加息熊市", "2021-12-27", "2022-11-03"),
        ("2025 Q1 关税冲击回调", "2025-02-19", "2025-04-08"),
        ("2023-至今 AI 周期", "2023-01-01", bt.index[-1].strftime("%Y-%m-%d")),
    ]
    crises_out = []
    for name, s_dt, e_dt in crises_def:
        sub = bt.loc[s_dt:e_dt]
        if len(sub) > 5:
            crises_out.append(
                {
                    "name": name,
                    "period": f"{s_dt[:7]} ~ {e_dt[:7]}",
                    "bench_ret": round(float((1 + sub["bench_ret"]).prod() - 1), 4),
                    "strat_ret": round(float((1 + sub["strat_ret"]).prod() - 1), 4),
                    "avg_net": round(float(sub["exec_net"].mean()), 4),
                }
            )

    major_events = extract_major_rebalances(bt, threshold=0.25, cooldown_days=20)
    radar_snapshot = build_radar_snapshot(close, bench_idx)
    signal_monitor = detect_signal_mutations(bt, close, bench_idx, radar_snapshot)
    valuation_payload = build_valuation_payload(close)

    bt_oos = bt.loc["2016-01-01":]
    oos_metrics = {
        "strategy": calc_metrics(bt_oos["strat_ret"], bt_oos["rf"]),
        "bench": calc_metrics(bt_oos["bench_ret"], bt_oos["rf"]),
        "qqq": calc_metrics(bt_oos["qqq_ret"], bt_oos["rf"]),
    }

    weekly = bt.groupby(bt.index.to_period("W-FRI")).tail(1)
    latest_row = bt.iloc[-1]
    latest_date = bt.index[-1].strftime("%Y-%m-%d")

    metrics_obj = {
        "qqq": calc_metrics(bt["qqq_ret"], bt["rf"]),
        "bench": calc_metrics(bt["bench_ret"], bt["rf"]),
        "strategy": calc_metrics(bt["strat_ret"], bt["rf"]),
    }

    # 供辅助雷达与核心 2 因子历史趋势图使用的对齐日频序列与统计
    cr_ratio_full = close["VWEHX"] / close["VFITX"]
    cr_dev_full = (cr_ratio_full / cr_ratio_full.rolling(120).mean() - 1.0) * 100.0
    vix_term_full = close["^VIX"] / close["^VIX3M"]

    tr_mean = float(bt["score_trend"].mean())
    tr_std = float(bt["score_trend"].std())
    tr_z = (float(latest_row["score_trend"]) - tr_mean) / tr_std if tr_std > 0 else 0.0

    ld_mean = float(bt["score_lead"].mean())
    ld_std = float(bt["score_lead"].std())
    ld_z = (float(latest_row["score_lead"]) - ld_mean) / ld_std if ld_std > 0 else 0.0

    payload = {
        "model_version": CONFIG["model_version"],
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "backtest_range": {
            "start": bt.index[0].strftime("%Y-%m-%d"),
            "end": latest_date,
            "trading_days": int(len(bt)),
            "annual_turnover": round(annual_turnover, 2),
            "rebalance_count": rebalance_count,
            "net_short_pct": round(net_short_pct, 4),
            "cash_mode_pct": round(cash_mode_pct, 4),
        },
        "latest": {
            "date": latest_date,
            "qqq_price": round(float(close["QQQ"].iloc[-1]), 2),
            "ndx_price": round(float(close["^NDX"].iloc[-1]), 2),
            "vix": round(float(close["^VIX"].iloc[-1]), 2),
            "realized_vol_20d": round(float(rv20.iloc[-1]), 4),
            "realized_vol_60d": round(float(rv60.iloc[-1]), 4),
            "S": round(float(latest_row["S"]), 3),
            "S_raw": round(float(latest_row["S_raw"]), 3),
            "scores": {
                "trend": round(float(latest_row["score_trend"]), 3),
                "lead": round(float(latest_row["score_lead"]), 3),
            },
            "factor_details": {
                "bench_vs_ma200_pct": round(float(bench_idx.iloc[-1] / ma200.iloc[-1] - 1.0), 4),
                "ma50_vs_ma200_pct": round(float(ma50.iloc[-1] / ma200.iloc[-1] - 1.0), 4),
                "rel_vs_ma150_pct": round(float(rel_spx.iloc[-1] / rel_ma150.iloc[-1] - 1.0), 4),
            },
            "factor_stats": {
                "trend": {
                    "hist_mean": round(tr_mean, 3),
                    "hist_std": round(tr_std, 3),
                    "band_upper": round(min(1.0, tr_mean + tr_std), 3),
                    "band_lower": round(max(-1.0, tr_mean - tr_std), 3),
                    "z_score": round(tr_z, 2),
                },
                "lead": {
                    "hist_mean": round(ld_mean, 3),
                    "hist_std": round(ld_std, 3),
                    "band_upper": round(min(1.0, ld_mean + ld_std), 3),
                    "band_lower": round(max(-1.0, ld_mean - ld_std), 3),
                    "z_score": round(ld_z, 2),
                },
            },
            "raw_net": round(float(latest_row["raw_net"]), 4),
            "target_net": round(float(latest_row["target_net"]), 4),
            "exec_net": round(float(latest_row["exec_net"]), 4),
            "target_gross": round(float(latest_row["target_gross"]), 4),
            "target_long": round(float(latest_row["target_long"]), 4),
            "target_short": round(float(latest_row["target_short"]), 4),
            "cash_mode": bool(latest_row["cash_mode"]),
            "regime": get_regime(float(latest_row["S"]), bool(latest_row["cash_mode"])),
        },
        "radar": radar_snapshot,
        "valuation": valuation_payload,
        "signal_monitor": signal_monitor,
        "metrics": metrics_obj,
        "oos_metrics": oos_metrics,
        "crises": crises_out,
        "major_events": major_events,
        "series": {
            "dates": [d.strftime("%Y-%m-%d") for d in weekly.index],
            "strat_nav": [round(float(x), 3) for x in weekly["strat_nav"]],
            "bench_nav": [round(float(x), 3) for x in weekly["bench_nav"]],
            "qqq_nav": [round(float(x), 3) for x in weekly["qqq_nav"]],
            "exec_net": [round(float(x * 100), 1) for x in weekly["exec_net"]],
            "strat_dd": [round(float(x * 100), 1) for x in weekly["strat_dd"]],
            "bench_dd": [round(float(x * 100), 1) for x in weekly["bench_dd"]],
        },
        "daily_net": {
            "dates": [d.strftime("%Y-%m-%d") for d in bt.index],
            "exec_net": [round(float(x * 100), 1) for x in bt["exec_net"]],
            "target_gross": [round(float(x * 100), 1) for x in bt["target_gross"]],
            "strat_nav": [round(float(x), 3) for x in bt["strat_nav"]],
            "ndx": [round(float(x), 1) for x in close.loc[bt.index, "^NDX"]],
            "S": [round(float(x), 2) for x in bt["S"]],
            "score_trend": [round(float(x), 3) for x in bt["score_trend"]],
            "score_lead": [round(float(x), 3) for x in bt["score_lead"]],
            "credit_dev": [
                round(float(x), 2) if pd.notna(x) else None for x in cr_dev_full.loc[bt.index]
            ],
            "vix_term": [
                round(float(x), 3) if pd.notna(x) else None for x in vix_term_full.loc[bt.index]
            ],
        },
    }

    os.makedirs("data", exist_ok=True)
    with open("data/latest_data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    print(
        f"\n=== {CONFIG['model_version']} 极简共识版 全周期绩效 ({bt.index[0].strftime('%Y-%m-%d')} ~ {latest_date}, 共 {len(bt)} 交易日) ==="
    )
    for label, key in [
        (f"量化敞口策略 {CONFIG['model_version']} (仅Beta)", "strategy"),
        ("科技+半导体基准 (70/30)", "bench"),
        ("QQQ (100% 满仓)", "qqq"),
    ]:
        m = metrics_obj[key]
        print(
            f"  {label:24s} | CAGR={m['cagr']:6.2%} | Vol={m['vol']:6.2%} | "
            f"Sharpe={m['sharpe']:5.2f} | MaxDD={m['mdd']:7.2%} | Calmar={m['calmar']:5.2f}"
        )
    print(f"  策略年化换手率: {annual_turnover:.2f}x | 总调仓次数: {rebalance_count} | Net<0 占比: {net_short_pct:.1%} | 全现金占比: {cash_mode_pct:.1%}")

    print("\n=== 样本外校验 (2016-01-01 ~ 至今) ===")
    for label, key in [
        (f"量化敞口策略 {CONFIG['model_version']} (OOS)", "strategy"),
        ("科技+半导体基准 (OOS)", "bench"),
        ("QQQ 满仓 (OOS)", "qqq"),
    ]:
        m = oos_metrics[key]
        print(
            f"  {label:24s} | CAGR={m['cagr']:6.2%} | Vol={m['vol']:6.2%} | "
            f"Sharpe={m['sharpe']:5.2f} | MaxDD={m['mdd']:7.2%} | Calmar={m['calmar']:5.2f}"
        )

    print("\n=== 关键历史周期对比 ===")
    for c in crises_out:
        print(
            f"  {c['name']:20s} | 基准: {c['bench_ret']:+7.1%} | 策略: {c['strat_ret']:+7.1%} | 平均Net: {c['avg_net']:+6.1%}"
        )

    print(f"\n=== 重大加减仓事件日志 (共 {len(major_events)} 次, 最近 12 次) ===")
    for ev in major_events[-12:]:
        print(
            f"  {ev['date']} | {ev['action']} | Net: {ev['net_before']:+5.0%} -> {ev['net_after']:+5.0%} "
            f"({ev['delta_net']:+5.0%}) | Gross: {ev['gross_after']:4.0%} | S={ev['score_S']:+.2f} | 主导: {ev['main_driver']}"
        )

    l = payload["latest"]
    cr_r = radar_snapshot["credit"]
    vt_r = radar_snapshot["vix_term"]
    print("\n=== 最新交易日仓位指令 ===")
    print(f"  日期: {l['date']} | 状态: {l['regime']['label']} | S={l['S']:+.3f} (未平滑: {l['S_raw']:+.3f})")
    print(f"  共识拆解 -> 长期趋势(65%): {l['scores']['trend']:+.3f} | 相对标普(35%): {l['scores']['lead']:+.3f}")
    print(
        f"  Target Net (执行): {l['exec_net']:+.1%} (原始目标: {l['target_net']:+.1%}) | "
        f"Target Gross: {l['target_gross']:.1%} | 参考配比: L {l['target_long']:.1%} / S {l['target_short']:.1%}"
    )
    print(
        f"  辅助雷达 -> 信用偏离120D: {cr_r['dev_pct']:+.2%} [{cr_r['label']}] | "
        f"VIX/VIX3M: {vt_r['ratio']} [{vt_r['label']}]"
    )
    print(
        f"\n=== 信号突变监测 ({signal_monitor['prev_date']} → {signal_monitor['date']}) ==="
    )
    print(
        f"  最高级别: {signal_monitor['highest_level']} | 可触发告警: {signal_monitor['has_mutation']} "
        f"| 事件数: {signal_monitor['event_count']} | 指纹: {signal_monitor['fingerprint']}"
    )
    for ev in signal_monitor["events"]:
        print(f"  [{ev['level']}] {ev['title']}：{ev['detail']}")
    print(f"\nSuccessfully generated data/latest_data.json for {latest_date} (model {CONFIG['model_version']})")

    send_notifications(
        payload,
        test_alert=test_alert,
        force_notify=force_notify,
        force_heartbeat=force_heartbeat,
        dry_run=dry_run_alerts,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Tech/AI 量化敞口终端数据更新与信号突变哨兵")
    parser.add_argument(
        "--test-alert",
        action="store_true",
        default=_env_flag("TEST_ALERT", False),
        help="发送飞书/Telegram 测试卡片验证通道（不修改去重状态）",
    )
    parser.add_argument(
        "--force-notify",
        action="store_true",
        default=_env_flag("FORCE_NOTIFY", False),
        help="忽略幂等去重状态，强制发送本次告警或心跳",
    )
    parser.add_argument(
        "--force-heartbeat",
        action="store_true",
        default=_env_flag("FORCE_HEARTBEAT", False),
        help="强制发送周报心跳卡片（无突变时生效）",
    )
    parser.add_argument(
        "--dry-run-alerts",
        action="store_true",
        default=_env_flag("DRY_RUN_ALERTS", False),
        help="仅打印通知卡片 JSON 与纯文本，不发送 HTTP 请求",
    )
    parser.add_argument(
        "--allow-intraday",
        action="store_true",
        default=_env_flag("ALLOW_INTRADAY", False),
        help="允许使用美股尚未正式收盘的盘中实时行（默认关闭，严格仅用收盘日）",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        test_alert=args.test_alert,
        force_notify=args.force_notify,
        force_heartbeat=args.force_heartbeat,
        dry_run_alerts=args.dry_run_alerts,
        allow_intraday=args.allow_intraday,
    )
