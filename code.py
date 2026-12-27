"""Single-file Fraud Segment Intelligence & Adaptive Multi-Agent ML Studio.
- Streams node-by-node live with LangGraph StateGraph (LLM-backed Strategist on every round).
- Deterministic cohort/rule mining + containment-aware greedy dedup + Critic segment gates.
- Dedicated Dashboard / Brief agent that assembles executive segment cards, methodology, & brief.
Run with:  streamlit run app.py
"""
from __future__ import annotations

import html
import json
import os
import re
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import classification_report, get_scorer
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from langgraph.graph import END, START, StateGraph
    HAS_LANGGRAPH = True
except Exception:
    HAS_LANGGRAPH = False

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).parent
REG_DIR = ROOT / "registries"
ss = st.session_state

DEFAULT_REGISTRIES = {
    "feature_registry": {
        "version": "1.2.0",
        "approved_columns": {},
        "blocked_columns": ["txn_id", "customer_id", "account_status", "cancellation_reason", "fraud_loss"],
        "notes": "Persists approved/blocked column decisions across runs.",
    },
    "policy_registry": {
        "version": "1.2.0",
        "default_ollama_model": "qwen2.5:3b",
        "default_gemini_model": "gemini-2.0-flash",
        "default_claude_model": "claude-sonnet-4-20250514",
        "target_score": 0.78,
        "max_rounds": 4,
        "overfit_gap_threshold": 0.12,
        "min_feature_importance": 0.002,
        "segment_min_txns": 25,
        "segment_min_fraud_loss": 250.0,
        "segment_max_overlap": 0.45,
    },
    "segment_registry": {
        "version": "1.2.0",
        "banned_rules": [],
        "rejected_segments": [],
        "weekly_history": [],
        "run_history": [],
    },
}

BRAINS = {
    "Rule-based (free, no model)": "heuristic",
    "Ollama (free, runs on this computer)": "ollama",
    "Claude API (paid)": "claude",
    "Gemini API (free tier available)": "gemini",
}


# ================================================================ Registries

def load_registry(name: str) -> dict[str, Any]:
    path = REG_DIR / f"{name}.json"
    default = DEFAULT_REGISTRIES.get(name, {})
    if not path.exists():
        return json.loads(json.dumps(default))
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        merged = json.loads(json.dumps(default))
        merged.update(data)
        return merged
    except Exception:
        return json.loads(json.dumps(default))


def save_registry(name: str, data: dict[str, Any]) -> Path:
    REG_DIR.mkdir(parents=True, exist_ok=True)
    path = REG_DIR / f"{name}.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


# ================================================================ Graph State

class PipelineState(TypedDict, total=False):
    df: pd.DataFrame
    target: str
    week_col: str | None
    selected_week: str | None
    amount_col: str | None
    loss_col: str | None

    task: str
    metric_name: str
    brain_kind: str
    model_name: str
    api_key: str
    user_feedback: str
    hitl_drop_columns: list[str]
    hitl_keep_columns: list[str]
    target_score: float
    max_rounds: int
    use_shap: bool
    run_dir: str

    min_fraud_rate: float
    min_fraud_loss: float
    min_txn_count: int
    max_overlap: float
    ranking_mode: Literal["dollar_first", "rate_fallback"]

    train_df: pd.DataFrame
    holdout_df: pd.DataFrame

    contract_status: Literal["pass", "warn", "block"]
    schema_report: dict[str, Any]
    scan_flags: list[dict[str, str]]

    plan: dict[str, Any]
    current_experiment: dict[str, Any]
    critic_diagnosis: dict[str, Any]
    repairs: list[str]

    round_num: int
    rework_count: int
    history: list[dict[str, Any]]
    best_entry: dict[str, Any]
    critic_verdict: Literal["pass", "revise"]
    naive_scores: dict[str, float]
    flow_events: list[dict[str, Any]]

    candidate_segments: list[dict[str, Any]]
    approved_segments: list[dict[str, Any]]
    rejected_segments: list[dict[str, Any]]

    top_segments: list[dict[str, Any]]
    dashboard_payload: dict[str, Any]
    final: dict[str, Any]
    brief_markdown: str
    agent_log: list[str]
    orchestrator_mode: str


# ================================================================ Data & Metrics

def make_fraud_demo_data(weeks: int = 6, seed: int = 42, n_per_week: int = 450) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[pd.DataFrame] = []
    channels = ["ach", "wire", "card_not_present", "p2p_instant"]
    amount_buckets = ["<100", "100_500", "500_2500", "2500+"]
    counterparty_types = ["new_payee", "repeat_merchant", "cross_border", "unverified_wallet"]
    velocity_flags = ["normal", "elevated_24h", "burst_1h"]
    dispute_flags = ["none", "prior_return", "chargeback_history"]

    for w in range(1, weeks + 1):
        week_label = f"2026-W{46 + w:02d}"
        n = n_per_week
        ch = rng.choice(channels, n, p=[0.30, 0.12, 0.36, 0.22])
        amt_b = rng.choice(amount_buckets, n, p=[0.35, 0.35, 0.20, 0.10])
        cp = rng.choice(counterparty_types, n, p=[0.24, 0.45, 0.16, 0.15])
        vel = rng.choice(velocity_flags, n, p=[0.70, 0.21, 0.09])
        disp = rng.choice(dispute_flags, n, p=[0.82, 0.12, 0.06])

        amt_map = {"<100": 55.0, "100_500": 260.0, "500_2500": 1350.0, "2500+": 4200.0}
        amount = np.round(np.array([amt_map[b] for b in amt_b]) * rng.lognormal(0.0, 0.35, n), 2)

        logit = (
            -3.3
            + np.where(ch == "p2p_instant", 0.95, 0.0)
            + np.where(ch == "wire", 0.65, 0.0)
            + np.where(cp == "new_payee", 0.85, 0.0)
            + np.where(cp == "cross_border", 0.70, 0.0)
            + np.where(vel == "burst_1h", 1.35, np.where(vel == "elevated_24h", 0.65, 0.0))
            + np.where(disp == "chargeback_history", 0.80, 0.0)
            + np.where(amt_b == "2500+", 0.55, 0.0)
        )
        if w == weeks:
            spike_mask = (ch == "p2p_instant") & (cp == "new_payee") & (vel == "burst_1h")
            logit = np.where(spike_mask, logit + 1.9, logit)

        prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -10, 10)))
        is_fraud = (rng.random(n) < prob).astype(int)
        fraud_loss = np.where(is_fraud == 1, np.round(amount * rng.uniform(0.55, 1.0, n), 2), 0.0)

        rows.append(pd.DataFrame({
            "txn_id": [f"T-{w}-{10000 + i}" for i in range(n)],
            "week": week_label,
            "channel": ch,
            "amount_bucket": amt_b,
            "counterparty_type": cp,
            "velocity_tier": vel,
            "dispute_history": disp,
            "amount": amount,
            "fraud_loss": fraud_loss,
            "is_fraud": is_fraud,
        }))
    return pd.concat(rows, ignore_index=True)


def make_demo_data(signal: bool = True, seed: int = 42, n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cust_id = [f"C-{10000 + i}" for i in range(n)]
    signup = pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    monthly_spend = np.round(rng.lognormal(4.2, 0.6, n), 2)
    support_tickets = rng.poisson(1.8, n)
    tenure_months = rng.integers(1, 60, n)
    plan = rng.choice(["basic", "pro", "enterprise"], size=n, p=[0.5, 0.35, 0.15])
    region = rng.choice(["north", "south", "east", "west"], size=n)
    constant_col = ["active"] * n

    if signal:
        logit = -1.4 + 0.018 * (monthly_spend - 90) + 0.55 * support_tickets - 0.045 * tenure_months + np.where(plan == "basic", 0.65, -0.35)
    else:
        logit = -0.7 + 0.003 * (monthly_spend - 90) + 0.12 * support_tickets + rng.normal(0, 1.0, n)

    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -10, 10)))
    churned = (rng.random(n) < prob).astype(int)
    cancellation_reason = np.where(churned == 1, rng.choice(["price", "support", "competitor"], n), "none")

    df = pd.DataFrame({
        "customer_id": cust_id,
        "signup_date": signup,
        "monthly_spend": monthly_spend,
        "support_tickets": support_tickets,
        "tenure_months": tenure_months,
        "plan_tier": plan,
        "region": region,
        "account_status": constant_col,
        "cancellation_reason": cancellation_reason,
        "churned": churned,
    })
    miss_idx = rng.choice(n, size=int(n * 0.05), replace=False)
    df.loc[miss_idx, "monthly_spend"] = np.nan
    return df


def infer_task(y: pd.Series) -> str:
    if y.dtype == object or str(y.dtype) == "category" or y.dtype == bool or y.nunique(dropna=True) <= 10:
        return "classification"
    return "regression"


def get_metric(task: str, y: pd.Series) -> str:
    if task == "regression":
        return "r2"
    return "roc_auc_ovr" if y.nunique(dropna=True) > 2 else "roc_auc"


def get_cv_splitter(task: str, y: pd.Series, max_splits: int = 5):
    if task == "classification":
        min_class = int(y.value_counts().min())
        n_splits = max(2, min(max_splits, min_class))
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    n_splits = max(2, min(max_splits, len(y) // 10))
    return KFold(n_splits=n_splits, shuffle=True, random_state=42)


def is_date_like(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if series.dtype != object:
        return False
    sample = series.dropna().astype(str).head(30)
    if sample.empty:
        return False
    return float(pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean()) >= 0.85


def profile_df(X: pd.DataFrame) -> dict[str, dict[str, Any]]:
    cols: dict[str, dict[str, Any]] = {}
    for c in X.columns:
        s = X[c]
        kind = "numeric" if pd.api.types.is_numeric_dtype(s) else ("date" if is_date_like(s) else "categorical")
        cols[c] = {
            "kind": kind,
            "dtype": str(s.dtype),
            "missing": float(s.isna().mean()),
            "unique": int(s.nunique(dropna=True)),
        }
    return cols


def apply_plan(df: pd.DataFrame, plan: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    for c in plan.get("date_columns", []):
        if c in out.columns:
            dt = pd.to_datetime(out[c], errors="coerce", format="mixed")
            out[f"{c}_year"] = dt.dt.year
            out[f"{c}_month"] = dt.dt.month
            out = out.drop(columns=[c])
    for feat in plan.get("features", []):
        name, left, op, right = feat["name"], feat["left"], feat["op"], feat["right"]
        if left in out.columns and right in out.columns:
            a = pd.to_numeric(out[left], errors="coerce")
            b = pd.to_numeric(out[right], errors="coerce")
            if op == "/":
                out[name] = a / b.replace(0, np.nan)
            elif op == "*":
                out[name] = a * b
            elif op == "+":
                out[name] = a + b
            elif op == "-":
                out[name] = a - b
    drops = [c for c in plan.get("drop_columns", []) if c in out.columns]
    return out.drop(columns=drops) if drops else out


def build_pipeline(X_prep: pd.DataFrame, task: str, experiment: dict[str, Any], impute: str = "median") -> Pipeline:
    num_cols = [c for c in X_prep.columns if pd.api.types.is_numeric_dtype(X_prep[c])]
    cat_cols = [c for c in X_prep.columns if c not in num_cols]
    transformers = []
    if num_cols:
        steps = [("imp", SimpleImputer(strategy=impute))]
        if experiment.get("scale", True):
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), num_cols))
    if cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_cols,
        ))
    prep = ColumnTransformer(transformers=transformers, remainder="drop")
    mname = experiment.get("model", "linear")
    params = experiment.get("params", {})
    if task == "classification":
        est = (
            RandomForestClassifier(random_state=42, n_jobs=-1, **params) if mname == "rf"
            else GradientBoostingClassifier(random_state=42, **params) if mname == "gb"
            else LogisticRegression(max_iter=1000, **params)
        )
    else:
        est = (
            RandomForestRegressor(random_state=42, n_jobs=-1, **params) if mname == "rf"
            else GradientBoostingRegressor(random_state=42, **params) if mname == "gb"
            else Ridge(**params)
        )
    return Pipeline([("prep", prep), ("model", est)])


def score_plan(plan: dict[str, Any], X: pd.DataFrame, y: pd.Series, task: str, experiment: dict[str, Any]) -> dict[str, Any]:
    Xp = apply_plan(X, plan)
    pipe = build_pipeline(Xp, task, experiment, impute=plan.get("numeric_impute", "median"))
    metric = get_metric(task, y)
    cv_split = get_cv_splitter(task, y, max_splits=5)
    cv = cross_validate(pipe, Xp, y, cv=cv_split, scoring=metric, return_train_score=True, error_score="raise")
    return {
        "cv": float(np.mean(cv["test_score"])),
        "train": float(np.mean(cv["train_score"])),
        "std": float(np.std(cv["test_score"])),
        "metric": metric,
    }


def call_llm_json(kind: str, model: str, key: str, prompt: str, retries: int = 2) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            if kind == "claude":
                import anthropic
                client = anthropic.Anthropic(api_key=key, max_retries=2)
                msg = client.messages.create(
                    model=model or "claude-sonnet-4-20250514",
                    max_tokens=1000,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            elif kind == "gemini":
                from google import genai
                client = genai.Client(api_key=key)
                resp = client.models.generate_content(model=model or "gemini-2.0-flash", contents=prompt)
                text = resp.text or ""
            elif kind == "ollama":
                import urllib.request
                payload = json.dumps({"model": model or "qwen2.5:3b", "prompt": prompt, "stream": False}).encode("utf-8")
                req = urllib.request.Request(
                    "http://localhost:11434/api/generate",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=180) as r:
                    text = json.loads(r.read().decode("utf-8")).get("response", "")
            else:
                raise ValueError(f"Unsupported LLM kind: {kind}")

            m = re.search(r"\{[\s\S]*\}", text)
            if not m:
                raise ValueError("Model did not return valid JSON.")
            return json.loads(m.group(0))
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(0.4)
    raise last_err or ValueError("LLM call failed.")


def add_event(events: list[dict[str, Any]], node: str, round_no: int, status: str, summary: str) -> list[dict[str, Any]]:
    return list(events) + [{
        "step": len(events) + 1,
        "node": node,
        "round": round_no,
        "status": status,
        "summary": summary,
        "ts": time.strftime("%H:%M:%S"),
    }]


# ================================================================ Cohort / Segment Discovery & Selection

def _slice_week_df(df: pd.DataFrame, week_col: str | None, selected_week: str | None) -> tuple[pd.DataFrame, str]:
    if week_col and week_col in df.columns and selected_week and selected_week != "ALL":
        sub = df[df[week_col].astype(str) == str(selected_week)].copy()
        if not sub.empty:
            return sub, str(selected_week)
    if week_col and week_col in df.columns:
        latest = str(df[week_col].dropna().astype(str).max())
        return df[df[week_col].astype(str) == latest].copy(), latest
    return df.copy(), "snapshot"


def mine_segment_candidates(
    df: pd.DataFrame,
    target: str,
    amount_col: str | None,
    loss_col: str | None,
    excluded_cols: set[str],
    max_candidates: int = 300,
) -> dict[str, Any]:
    """Mine 1/2/3-feature segment rules across ALL segmentable columns.

    Fixes vs v2: (1) no longer limited to the first 6 columns in file order,
    (2) numeric columns get quantile-bucket versions so amount/velocity/etc.
    can form segments, (3) candidates are kept by a balanced score
    (loss x lift, penalising giant segments) instead of raw dollars, so a
    65%-of-data segment cannot crowd out every tighter cohort.
    """
    work = df.copy()
    y = pd.to_numeric(work[target], errors="coerce").fillna(0)
    total_txns = max(len(work), 1)
    total_fraud_cnt = float((y > 0).sum())
    base_count_rate = total_fraud_cnt / total_txns

    if amount_col and amount_col in work.columns:
        amt = pd.to_numeric(work[amount_col], errors="coerce").fillna(0.0)
    else:
        amt = pd.Series(1.0, index=work.index)
    total_amount = max(float(amt.sum()), 1e-9)

    if loss_col and loss_col in work.columns:
        loss = pd.to_numeric(work[loss_col], errors="coerce").fillna(0.0)
        loss_source = loss_col
    else:
        loss = pd.Series(np.where(y > 0, amt, 0.0), index=work.index)
        loss_source = f"{target}*amount_proxy"
    total_loss = max(float(loss.sum()), 1e-9)
    base_dollar_rate = float(loss[y > 0].sum()) / total_amount

    skip_tokens = ("_id", "timestamp", "date", "ip_address", "merchant_name", "fraud_type", "chargeback", "balance", "old_", "new_")
    cat_cols: list[str] = []
    for c in work.columns:
        if c in excluded_cols or c == target or c == loss_col:
            continue
        if any(tok in c.lower() for tok in skip_tokens):
            continue
        nun = work[c].nunique(dropna=True)
        if 2 <= nun <= 30:
            cat_cols.append(c)
        elif pd.api.types.is_numeric_dtype(work[c]) and nun > 30:
            # Bucket numerics (amount, velocity, distance, ...) into quartiles
            try:
                bname = f"{c}_bucket"
                work[bname] = pd.qcut(
                    pd.to_numeric(work[c], errors="coerce").rank(method="first"),
                    q=4, labels=["Q1_low", "Q2", "Q3", "Q4_high"],
                ).astype(str)
                cat_cols.append(bname)
            except Exception:
                pass
    cat_cols = cat_cols[:18]

    candidates: list[dict[str, Any]] = []
    seen_rules: set[str] = set()

    def _eval_mask(mask: pd.Series, rule_str: str, features_used: list[str]) -> None:
        if rule_str in seen_rules:
            return
        idx = work.index[mask]
        cnt = int(len(idx))
        if cnt < 10 or cnt > 0.85 * total_txns:
            return
        fraud_cnt = int((y.loc[idx] > 0).sum())
        if fraud_cnt < 1:
            return
        seen_rules.add(rule_str)
        count_rate = fraud_cnt / cnt
        seg_loss = float(loss.loc[idx].sum())
        seg_amt = max(float(amt.loc[idx].sum()), 1e-9)
        lift = count_rate / max(base_count_rate, 1e-6)
        txn_share = cnt / total_txns
        # Balanced score: dollars matter, lift matters, giant segments are penalised
        score = seg_loss * (min(lift, 12.0) ** 0.5) / (1.0 + 2.0 * txn_share)
        candidates.append({
            "rule": rule_str,
            "features": features_used,
            "txn_count": cnt,
            "txn_share": txn_share,
            "fraud_count": fraud_cnt,
            "count_rate": count_rate,
            "dollar_rate": seg_loss / seg_amt,
            "fraud_loss": seg_loss,
            "loss_share": seg_loss / total_loss,
            "lift": lift,
            "score": score,
            "_row_indices": set(int(i) for i in idx),
            "_fraud_indices": set(int(i) for i in idx if y.loc[i] > 0),
        })

    series = {c: work[c].fillna("_NA_").astype(str) for c in cat_cols}
    for c in cat_cols:
        if series[c].nunique() > 30:
            continue
        for v in series[c].unique():
            _eval_mask(series[c] == v, f"{c} == '{v}'", [c])

    for i in range(len(cat_cols)):
        for j in range(i + 1, len(cat_cols)):
            c1, c2 = cat_cols[i], cat_cols[j]
            if series[c1].nunique() > 16 or series[c2].nunique() > 16:
                continue
            pairs = pd.DataFrame({"s1": series[c1], "s2": series[c2]}).value_counts().head(20).index
            for v1, v2 in pairs:
                _eval_mask((series[c1] == v1) & (series[c2] == v2),
                           f"{c1} == '{v1}' AND {c2} == '{v2}'", [c1, c2])

    # 3-feature rules: extend the strongest 2-feature candidates by one more condition
    top_pairs = sorted([c for c in candidates if len(c["features"]) == 2],
                       key=lambda d: d["score"], reverse=True)[:25]
    for cand in top_pairs:
        base_mask = work.index.isin(cand["_row_indices"])
        for c3 in cat_cols:
            if c3 in cand["features"] or series[c3].nunique() > 16:
                continue
            for v3 in series[c3].unique():
                _eval_mask(pd.Series(base_mask, index=work.index) & (series[c3] == v3),
                           f"{cand['rule']} AND {c3} == '{v3}'", cand["features"] + [c3])

    candidates.sort(key=lambda d: d["score"], reverse=True)
    return {
        "candidates": candidates[:max_candidates],
        "base_stats": {
            "total_txns": total_txns,
            "total_fraud_txns": int(total_fraud_cnt),
            "base_count_rate": base_count_rate,
            "base_dollar_rate": base_dollar_rate,
            "total_fraud_loss": float(loss.sum()),
            "loss_source": loss_source,
        },
    }


def select_executive_segments(
    candidates: list[dict[str, Any]],
    banned_rules: set[str],
    min_txn_count: int,
    min_fraud_loss: float,
    min_fraud_rate: float,
    max_overlap: float,
    ranking_mode: str,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Floors -> balanced ranking -> greedy dedup, in relaxing passes.

    Pass 1 is strict (lift>=1.8, segment <=40% of txns, overlap gate as set).
    Later passes relax lift/size/overlap so the executive surface fills to
    top_k cards instead of collapsing to one giant segment. A segment that
    is most of the dataset is never a theme, however many dollars it holds.
    """
    rejected: list[dict[str, Any]] = []
    pool: list[dict[str, Any]] = []
    for c in candidates:
        reasons: list[str] = []
        if c["rule"] in banned_rules:
            reasons.append("banned_by_registry")
        if c["txn_count"] < min_txn_count:
            reasons.append(f"txn_count<{min_txn_count}")
        if c["fraud_loss"] < min_fraud_loss:
            reasons.append(f"loss<${min_fraud_loss:.0f}")
        if c["count_rate"] < min_fraud_rate:
            reasons.append(f"rate<{min_fraud_rate:.1%}")
        if reasons:
            rejected.append({**{k: v for k, v in c.items() if not k.startswith("_")},
                             "reject_reason": ", ".join(reasons)})
        else:
            pool.append(c)
    if not pool and candidates:
        pool = [c for c in candidates if c["rule"] not in banned_rules and c["txn_count"] >= 10]

    if ranking_mode == "rate_fallback":
        pool.sort(key=lambda d: (d["lift"], d["fraud_loss"]), reverse=True)
    else:  # dollar_first, but balanced: dollars weighted by lift, size-penalised
        pool.sort(key=lambda d: d.get("score", d["fraud_loss"]), reverse=True)

    approved: list[dict[str, Any]] = []
    selected_sets: list[set[int]] = []
    selected_rules: set[str] = set()
    passes = [
        {"min_lift": 1.8, "max_share": 0.40, "overlap": min(max_overlap, 0.35)},
        {"min_lift": 1.3, "max_share": 0.55, "overlap": 0.55},
        {"min_lift": 1.0, "max_share": 0.70, "overlap": 0.75},
    ]
    for p in passes:
        for c in pool:
            if len(approved) >= top_k:
                break
            if c["rule"] in selected_rules:
                continue
            if c.get("lift", 0) < p["min_lift"] or c.get("txn_share", 0) > p["max_share"]:
                continue
            # Dedup on shared FRAUD rows: two themes explaining the same
            # fraud cases are one story, however different their volumes.
            idx_set = c.get("_fraud_indices") or c.get("_row_indices", set())
            overlap = 0.0
            if idx_set and selected_sets:
                overlap = max(len(idx_set & s) / max(len(idx_set | s), 1) for s in selected_sets)
            if overlap > p["overlap"]:
                continue
            selected_sets.append(idx_set)
            selected_rules.add(c["rule"])
            clean = {k: v for k, v in c.items() if not k.startswith("_")}
            clean["overlap_max"] = round(overlap, 3)
            approved.append(clean)
        if len(approved) >= top_k:
            break

    for c in pool:
        if c["rule"] not in selected_rules:
            rejected.append({**{k: v for k, v in c.items() if not k.startswith("_")},
                             "reject_reason": "not_selected_dedup_or_rank"})
    return approved, rejected


# ================================================================ Agent Nodes

def scan_columns(X: pd.DataFrame, y: pd.Series, task: str) -> list[dict[str, str]]:
    feat_reg = load_registry("feature_registry")
    blocked = set(feat_reg.get("blocked_columns", []))
    flags: list[dict[str, str]] = []
    n = max(len(X), 1)
    for c in X.columns:
        s = X[c]
        uniq = s.nunique(dropna=True)
        if c in blocked:
            flags.append({"column": c, "kind": "registry_block", "action": "drop", "detail": "Listed in feature_registry.json blocked_columns."})
        elif uniq <= 1:
            flags.append({"column": c, "kind": "constant", "action": "drop", "detail": "Single unique value."})
        elif s.dtype == object and uniq / n >= 0.95:
            flags.append({"column": c, "kind": "identifier", "action": "drop", "detail": f"{uniq}/{n} unique values."})
        elif any(tok in c.lower() for tok in ("cancel", "churn_reason", "fraud_loss", "chargeback_date", "outcome")):
            flags.append({"column": c, "kind": "leakage", "action": "drop", "detail": "Name suggests post-outcome info."})
        elif pd.api.types.is_numeric_dtype(s) and pd.api.types.is_numeric_dtype(y):
            corr = s.corr(y)
            if pd.notna(corr) and abs(float(corr)) >= 0.92:
                flags.append({"column": c, "kind": "leakage", "action": "drop", "detail": f"Extreme |corr|={abs(corr):.2f}."})
        elif task == "classification" and s.dtype == object and uniq <= 20:
            ct = pd.crosstab(s.fillna("_NA_"), y, normalize="index")
            if (ct.max(axis=1) >= 0.98).mean() >= 0.8:
                flags.append({"column": c, "kind": "leakage", "action": "drop", "detail": "Near-deterministic target predictor."})
    return flags


def puller_node(state: PipelineState) -> dict[str, Any]:
    df = state["df"]
    target = state["target"]
    logs = list(state.get("agent_log", []))
    events = list(state.get("flow_events", []))
    if target not in df.columns:
        msg = f"BLOCK: target '{target}' missing."
        logs.append(f"[puller] {msg}")
        events = add_event(events, "puller", 0, "BLOCK", msg)
        return {"contract_status": "block", "agent_log": logs, "flow_events": events}

    clean = df.dropna(subset=[target]).copy()
    task = infer_task(clean[target])
    metric_name = get_metric(task, clean[target])
    strat = clean[target] if (task == "classification" and clean[target].value_counts().min() >= 2) else None
    train, holdout = train_test_split(clean, test_size=0.2, random_state=42, stratify=strat)
    msg = f"Loaded {len(clean):,} rows -> train={len(train):,}, holdout={len(holdout):,}, task={task}, metric={metric_name}."
    logs.append(f"[puller] {msg}")
    events = add_event(events, "puller", 0, "OK", msg)
    return {
        "train_df": train.reset_index(drop=True),
        "holdout_df": holdout.reset_index(drop=True),
        "task": task,
        "metric_name": metric_name,
        "round_num": 0,
        "rework_count": 0,
        "history": [],
        "repairs": [],
        "critic_diagnosis": {},
        "agent_log": logs,
        "flow_events": events,
    }


def checker_node(state: PipelineState) -> dict[str, Any]:
    train = state["train_df"]
    target = state["target"]
    task = state["task"]
    X, y = train.drop(columns=[target]), train[target]
    prof = profile_df(X)
    flags = scan_columns(X, y, task)
    status: Literal["pass", "warn", "block"] = "warn" if flags else "pass"
    report = {
        "rows": len(X),
        "columns": len(X.columns),
        "profile": prof,
        "null_cols": [c for c, m in prof.items() if m["missing"] > 0],
    }
    msg = f"status={status}, flags={len(flags)}, null_cols={report['null_cols'] or 'none'}."
    logs = list(state.get("agent_log", [])) + [f"[checker] {msg}"]
    events = add_event(state.get("flow_events", []), "checker", 0, status.upper(), msg)
    return {"contract_status": status, "schema_report": report, "scan_flags": flags, "agent_log": logs, "flow_events": events}


def strategist_node(state: PipelineState) -> dict[str, Any]:
    train = state["train_df"]
    target = state["target"]
    X = train.drop(columns=[target])
    prof = state["schema_report"]["profile"]
    flags = state["scan_flags"]
    repairs = list(state.get("repairs", []))
    logs = list(state.get("agent_log", []))
    events = list(state.get("flow_events", []))
    round_num = state.get("round_num", 0)
    next_round = round_num + 1
    prev_plan = state.get("plan")
    diag = state.get("critic_diagnosis", {})
    history = state.get("history", [])
    kind = state["brain_kind"]

    hitl_drop = set(state.get("hitl_drop_columns", []))
    hitl_keep = set(state.get("hitl_keep_columns", []))
    valid = set(X.columns)

    if prev_plan and round_num > 0:
        plan = json.loads(json.dumps(prev_plan))
        action = diag.get("recommended_action", "try_nonlinear")
        weak_feat = diag.get("weakest_feature")
        gap = diag.get("gap", 0.0)
        nums = [c for c, m in prof.items() if m["kind"] == "numeric" and c not in plan["drop_columns"]]
        existing_fnames = {f["name"] for f in plan["features"]}

        if action == "regularize_and_prune":
            exp = {
                "name": f"GB regularized (d=2, lr=0.04) [r{next_round}]",
                "model": "gb",
                "params": {"n_estimators": 140, "learning_rate": 0.04, "max_depth": 2},
                "scale": False,
            }
            if weak_feat and weak_feat in valid and weak_feat not in plan["drop_columns"]:
                plan["drop_columns"].append(weak_feat)
                plan["rationale"] = f"Rework #{state.get('rework_count', 1)}: Pruned '{weak_feat}' and regularized GB (gap={gap:+.3f})."
            else:
                plan["rationale"] = f"Rework #{state.get('rework_count', 1)}: Switched to regularized GB (gap={gap:+.3f})."
        elif action == "add_interaction_and_boost":
            added = None
            if len(nums) >= 2:
                for i in range(len(nums)):
                    for j in range(i + 1, len(nums)):
                        fname = f"{nums[i]}_x_{nums[j]}"
                        if fname not in existing_fnames:
                            added = {"name": fname, "left": nums[i], "op": "*", "right": nums[j], "reason": "Added after Critic requested signal."}
                            plan["features"].append(added)
                            break
                    if added:
                        break
            exp = {
                "name": f"RF (180, d=10, leaf=3) [r{next_round}]" if round_num % 2 == 1 else f"GB (160, d=3, lr=0.05) [r{next_round}]",
                "model": "rf" if round_num % 2 == 1 else "gb",
                "params": {"n_estimators": 180, "max_depth": 10, "min_samples_leaf": 3} if round_num % 2 == 1 else {"n_estimators": 160, "learning_rate": 0.05, "max_depth": 3},
                "scale": False,
            }
            plan["rationale"] = f"Rework #{state.get('rework_count', 1)}: {'added ' + added['name'] if added else 'kept features'} + {exp['name']}."
        else:
            exp = {"name": f"GB (120, d=3, lr=0.05) [r{next_round}]", "model": "gb", "params": {"n_estimators": 120, "learning_rate": 0.05, "max_depth": 3}, "scale": False}
            plan["rationale"] = f"Rework #{state.get('rework_count', 1)}: Moved to nonlinear boosting."
    else:
        auto_drops = [f["column"] for f in flags if f["action"] == "drop"]
        drops = sorted((set(auto_drops) | hitl_drop) - hitl_keep)
        dates = [c for c, m in prof.items() if m["kind"] == "date" and c not in drops]
        nums = [c for c, m in prof.items() if m["kind"] == "numeric" and c not in drops]
        features = []
        if len(nums) >= 2:
            features.append({"name": f"{nums[0]}_per_{nums[1]}", "left": nums[0], "op": "/", "right": nums[1], "reason": "Ratio of top numeric columns."})
        plan = {
            "drop_columns": drops,
            "date_columns": sorted(set(dates)),
            "numeric_impute": "median",
            "features": features,
            "rationale": f"Initial plan: drop {len(drops)} col(s), expand {len(dates)} date col(s), add {len(features)} feature(s).",
        }
        exp = {"name": "Baseline linear [r1]", "model": "linear", "params": {}, "scale": True}

    source_label = "rules"
    if kind != "heuristic":
        compact_hist = [{"round": h["round"], "model": h["model"], "cv": round(h["cv"], 4), "gap": round(h["gap"], 4)} for h in history]
        prompt = (
            "Return ONLY JSON with keys: drop_columns (list[str]), date_columns (list[str]), "
            "numeric_impute ('median'|'mean'), features (list of {name,left,op,right,reason} op in ['+','-','*','/']), "
            "model ('linear'|'rf'|'gb'), rationale (str).\n"
            f"Round: {next_round}\nTask: {state['task']}\nTarget: {target}\n"
            f"Profile: {json.dumps(prof)}\nFlags: {json.dumps(flags)}\n"
            f"Diagnosis: {json.dumps(diag)}\nHistory: {json.dumps(compact_hist)}\n"
            f"User feedback: {state.get('user_feedback', '').strip()}"
        )
        try:
            raw = call_llm_json(kind, state["model_name"], state.get("api_key", ""), prompt)
            llm_drops = [c for c in raw.get("drop_columns", plan["drop_columns"]) if c in valid]
            plan = {
                "drop_columns": sorted((set(llm_drops) | hitl_drop) - hitl_keep),
                "date_columns": [c for c in raw.get("date_columns", plan["date_columns"]) if c in valid],
                "numeric_impute": raw.get("numeric_impute", "median") if raw.get("numeric_impute") in ("median", "mean") else "median",
                "features": [
                    f for f in raw.get("features", plan["features"])
                    if f.get("left") in valid and f.get("right") in valid and f.get("op") in ("+", "-", "*", "/") and f.get("name")
                ],
                "rationale": str(raw.get("rationale", plan["rationale"])),
            }
            chosen = raw.get("model", exp["model"])
            if chosen in ("linear", "rf", "gb"):
                params_map = {
                    "linear": {},
                    "rf": {"n_estimators": 180, "max_depth": 10, "min_samples_leaf": 3},
                    "gb": {"n_estimators": 140, "learning_rate": 0.04, "max_depth": 2 if diag.get("recommended_action") == "regularize_and_prune" else 3},
                }
                exp = {"name": f"{chosen.upper()} (LLM-selected) [r{next_round}]", "model": chosen, "params": params_map[chosen], "scale": chosen == "linear"}
            source_label = f"{kind} ({state['model_name']})"
        except Exception as e:
            repairs.append(f"Round {next_round} LLM fallback to rules ({type(e).__name__}: {e})")
            source_label = "rules fallback"

    tag = "PLAN" if round_num == 0 else "REWORK"
    logs.append(f"[strategist] Round {next_round} {tag} via {source_label}: {plan['rationale']}")
    events = add_event(events, "strategist", next_round, tag, f"Via {source_label}: {plan['rationale']}")
    return {"plan": plan, "current_experiment": exp, "repairs": repairs, "agent_log": logs, "flow_events": events}


def preprocess_node(state: PipelineState) -> dict[str, Any]:
    train = state["train_df"]
    target = state["target"]
    X, y = train.drop(columns=[target]), train[target]
    logs = list(state.get("agent_log", []))
    events = list(state.get("flow_events", []))
    r = state.get("round_num", 0) + 1
    out: dict[str, Any] = {}
    if "naive_scores" not in state:
        naive = score_plan(
            {"drop_columns": [], "date_columns": [], "features": [], "numeric_impute": "median"},
            X, y, state["task"], {"model": "linear", "params": {}, "scale": True},
        )
        out["naive_scores"] = naive
        msg = f"Unprepared baseline CV={naive['cv']:.3f} ({naive['metric']})."
    else:
        msg = f"Applied updated plan ({len(state['plan']['drop_columns'])} drops, {len(state['plan']['features'])} engineered features)."
    logs.append(f"[preprocess] {msg}")
    events = add_event(events, "preprocess", r, "OK", msg)
    out["agent_log"] = logs
    out["flow_events"] = events
    return out


def discovery_node(state: PipelineState) -> dict[str, Any]:
    r = state.get("round_num", 0) + 1
    exp = state["current_experiment"]
    train = state["train_df"]
    target = state["target"]
    X, y = train.drop(columns=[target]), train[target]
    plan = state["plan"]

    scores = score_plan(plan, X, y, state["task"], exp)
    gap = scores["train"] - scores["cv"]

    Xp = apply_plan(X, plan)
    weakest = None
    try:
        pipe = build_pipeline(Xp, state["task"], exp, impute=plan.get("numeric_impute", "median"))
        pipe.fit(Xp, y)
        perm = permutation_importance(pipe, Xp, y, n_repeats=3, random_state=42, scoring=scores["metric"])
        order = sorted(zip(Xp.columns, perm.importances_mean), key=lambda kv: kv[1])
        if order and order[0][1] <= 0.002 and order[0][0] in X.columns:
            weakest = order[0][0]
    except Exception:
        pass

    week_df, week_label = _slice_week_df(state["df"], state.get("week_col"), state.get("selected_week"))
    excluded = set(plan.get("drop_columns", [])) | {state.get("week_col") or ""}
    mined = mine_segment_candidates(
        week_df,
        target=target,
        amount_col=state.get("amount_col"),
        loss_col=state.get("loss_col"),
        excluded_cols=excluded,
    )

    entry = {
        "round": r,
        "model": exp["name"],
        "cv": scores["cv"],
        "train": scores["train"],
        "gap": gap,
        "dropped_count": len(plan["drop_columns"]),
        "feature_count": len(plan["features"]),
        "weakest_feature": weakest,
        "rationale": plan["rationale"],
        "critic_verdict": "",
        "critic_note": "",
        "plan": json.loads(json.dumps(plan)),
        "experiment": exp,
    }
    history = list(state.get("history", [])) + [entry]
    best = state.get("best_entry")
    if best is None or entry["cv"] > best["cv"] + 1e-4:
        best = entry

    msg = f"{exp['name']} -> CV={scores['cv']:.3f}, gap={gap:+.3f}; mined {len(mined['candidates'])} cohorts ({week_label})."
    logs = list(state.get("agent_log", [])) + [f"[discovery] Round {r}: {msg}"]
    events = add_event(state.get("flow_events", []), "discovery", r, "SCORED", msg)
    return {
        "round_num": r,
        "history": history,
        "best_entry": best,
        "candidate_segments": mined["candidates"],
        "dashboard_payload": {"week_label": week_label, "base_stats": mined["base_stats"]},
        "agent_log": logs,
        "flow_events": events,
    }


def critic_node(state: PipelineState) -> dict[str, Any]:
    policy = load_registry("policy_registry")
    seg_reg = load_registry("segment_registry")
    overfit_thr = float(policy.get("overfit_gap_threshold", 0.12))
    banned_rules = set(seg_reg.get("banned_rules", []))

    r = state["round_num"]
    history = [dict(h) for h in state["history"]]
    latest = history[-1]
    best = state["best_entry"]
    target_score = state["target_score"]
    max_rounds = state["max_rounds"]
    rework_count = state.get("rework_count", 0)
    logs = list(state.get("agent_log", []))
    events = list(state.get("flow_events", []))

    candidates = state.get("candidate_segments", [])
    min_txns = int(state.get("min_txn_count", policy.get("segment_min_txns", 25)))
    min_loss = float(state.get("min_fraud_loss", policy.get("segment_min_fraud_loss", 250.0)))
    min_rate = float(state.get("min_fraud_rate", 0.0))
    max_overlap = float(state.get("max_overlap", policy.get("segment_max_overlap", 0.45)))

    approved, rejected = select_executive_segments(
        candidates=candidates,
        banned_rules=banned_rules,
        min_txn_count=min_txns,
        min_fraud_loss=min_loss,
        min_fraud_rate=min_rate,
        max_overlap=max_overlap,
        ranking_mode=state.get("ranking_mode", "dollar_first"),
        top_k=5,
    )

    diagnosis: dict[str, Any] = {
        "gap": latest["gap"],
        "weakest_feature": latest.get("weakest_feature"),
        "recommended_action": "try_nonlinear",
    }

    if best["cv"] >= target_score:
        verdict: Literal["pass", "revise"] = "pass"
        status_tag = "PASS"
        note = f"Target reached! CV {best['cv']:.3f} >= {target_score:.2f}; {len(approved)} viable segments."
    elif r >= max_rounds:
        verdict = "pass"
        status_tag = "STOP"
        note = f"Hit max rounds ({max_rounds}). Best CV={best['cv']:.3f}; {len(approved)} viable segments."
    elif latest["gap"] > overfit_thr:
        verdict = "revise"
        rework_count += 1
        status_tag = "REVISE"
        diagnosis["recommended_action"] = "regularize_and_prune"
        note = f"Overfitting gap {latest['gap']:+.3f} > {overfit_thr:.2f}. Reworking."
    else:
        verdict = "revise"
        rework_count += 1
        status_tag = "REVISE"
        diagnosis["recommended_action"] = "add_interaction_and_boost"
        note = f"CV {latest['cv']:.3f} < {target_score:.2f}. Reworking."

    latest["critic_verdict"] = status_tag
    latest["critic_note"] = note
    logs.append(f"[critic] Round {r} {status_tag}: {note}")
    events = add_event(events, "critic", r, status_tag, note)

    return {
        "history": history,
        "rework_count": rework_count,
        "critic_verdict": verdict,
        "critic_diagnosis": diagnosis,
        "approved_segments": approved,
        "rejected_segments": rejected,
        "agent_log": logs,
        "flow_events": events,
    }


def brief_node(state: PipelineState) -> dict[str, Any]:
    logs = list(state.get("agent_log", []))
    events = list(state.get("flow_events", []))
    if state.get("contract_status") == "block":
        events = add_event(events, "brief", 0, "BLOCK", "Run blocked: missing target column.")
        return {"final": {}, "agent_log": logs, "flow_events": events}

    train, holdout, target, task = state["train_df"], state["holdout_df"], state["target"], state["task"]
    X_tr, y_tr = train.drop(columns=[target]), train[target]
    X_te, y_te = holdout.drop(columns=[target]), holdout[target]
    best = state["best_entry"]
    plan = best["plan"]
    metric = get_metric(task, y_tr)

    Xp_tr, Xp_te = apply_plan(X_tr, plan), apply_plan(X_te, plan)
    pipe = build_pipeline(Xp_tr, task, best["experiment"], impute=plan.get("numeric_impute", "median"))
    pipe.fit(Xp_tr, y_tr)
    test_score = float(get_scorer(metric)(pipe, Xp_te, y_te))

    perm = permutation_importance(pipe, Xp_te, y_te, n_repeats=5, random_state=42, scoring=metric)
    importance = sorted(
        [{"feature": c, "importance": float(v)} for c, v in zip(Xp_te.columns, perm.importances_mean)],
        key=lambda d: d["importance"],
        reverse=True,
    )

    shap_vals, shap_note = [], ""
    if state.get("use_shap"):
        try:
            import shap
            est = pipe.named_steps["model"]
            X_mat = pipe.named_steps["prep"].transform(Xp_te.head(150))
            names = list(pipe.named_steps["prep"].get_feature_names_out())
            sv = shap.Explainer(est, X_mat)(X_mat)
            mean_abs = np.abs(sv.values).mean(axis=0)
            if mean_abs.ndim > 1:
                mean_abs = mean_abs.mean(axis=-1)
            shap_vals = sorted([{"feature": n, "importance": float(v)} for n, v in zip(names, mean_abs)], key=lambda d: d["importance"], reverse=True)
        except Exception as e:
            shap_note = f"SHAP unavailable ({type(e).__name__}: {e})."

    per_class = []
    if task == "classification":
        rep = classification_report(y_te, pipe.predict(Xp_te), output_dict=True, zero_division=0)
        for k, v in rep.items():
            if isinstance(v, dict) and k not in ("macro avg", "weighted avg"):
                per_class.append({"class": k, "precision": v["precision"], "recall": v["recall"], "f1": v["f1-score"], "support": int(v["support"])})

    run_dir = Path(state["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model.joblib"
    joblib.dump(pipe, model_path)

    reworks = state.get("rework_count", 0)
    msg = f"Model fitted in {len(state['history'])} round(s); test {metric}={test_score:.3f}."
    logs.append(f"[brief] {msg}")
    events = add_event(events, "brief", len(state["history"]), "DONE", msg)

    return {
        "plan": plan,
        "final": {
            "cv": best["cv"],
            "test": test_score,
            "metric": metric,
            "best_round": best["round"],
            "rounds": len(state["history"]),
            "reworks": reworks,
            "target_reached": best["cv"] >= state["target_score"],
            "importance": importance,
            "shap": shap_vals,
            "shap_note": shap_note,
            "per_class": per_class,
            "model_path": str(model_path),
            "experiment": best["experiment"],
        },
        "agent_log": logs,
        "flow_events": events,
    }


def dashboard_node(state: PipelineState) -> dict[str, Any]:
    logs = list(state.get("agent_log", []))
    events = list(state.get("flow_events", []))
    if state.get("contract_status") == "block":
        events = add_event(events, "dashboard", 0, "BLOCK", "Skipped dashboard: blocked contract.")
        return {"top_segments": [], "brief_markdown": "# Run Blocked", "agent_log": logs, "flow_events": events}

    payload = dict(state.get("dashboard_payload", {}))
    base_stats = payload.get("base_stats", {})
    week_label = payload.get("week_label", "snapshot")
    approved = list(state.get("approved_segments", []))[:5]

    cards: list[dict[str, Any]] = []
    for idx, seg in enumerate(approved, start=1):
        why = (
            f"{seg['loss_share']:.1%} of fraud loss (${seg['fraud_loss']:,.0f}) at "
            f"{seg['count_rate']:.1%} count rate ({seg['lift']:.1f}x lift; dollar rate {seg['dollar_rate']:.1%})."
        )
        cards.append({**seg, "rank": idx, "why_it_matters": why})

    kind = state.get("brain_kind", "heuristic")
    if kind != "heuristic" and cards:
        try:
            compact_cards = [
                {
                    "rank": c["rank"],
                    "rule": c["rule"],
                    "fraud_loss": round(c["fraud_loss"], 2),
                    "loss_share": round(c["loss_share"], 4),
                    "count_rate": round(c["count_rate"], 4),
                }
                for c in cards
            ]
            prompt = (
                "Write concise 1-sentence executive 'why_it_matters' hooks for each fraud segment using ONLY the provided numbers. "
                "Return ONLY JSON: {\"hooks\": [{\"rank\": 1, \"why_it_matters\": \"...\"}]}\n"
                f"Week: {week_label}\nSegments: {json.dumps(compact_cards)}"
            )
            raw = call_llm_json(kind, state["model_name"], state.get("api_key", ""), prompt, retries=1)
            hook_map = {int(h["rank"]): str(h["why_it_matters"]) for h in raw.get("hooks", []) if "rank" in h and "why_it_matters" in h}
            for c in cards:
                if c["rank"] in hook_map and hook_map[c["rank"]].strip():
                    c["why_it_matters"] = hook_map[c["rank"]].strip()
        except Exception:
            pass

    final = state.get("final", {})
    top_loss_sum = sum(c["fraud_loss"] for c in cards)
    brief_lines = [
        f"# Executive Fraud Brief — {week_label}",
        f"- **Target / Task:** `{state['target']}` ({state['task']}) | **Metric:** `{final.get('metric', 'n/a')}`",
        f"- **Base count fraud rate:** {base_stats.get('base_count_rate', 0):.2%} | **Dollar-weighted rate:** {base_stats.get('base_dollar_rate', 0):.2%}",
        f"- **Total fraud loss ({week_label}):** ${base_stats.get('total_fraud_loss', 0):,.2f} (Top {len(cards)} cards capture ${top_loss_sum:,.2f})",
        f"- **Model CV / Test:** {final.get('cv', 0):.3f} / {final.get('test', 0):.3f} (Rounds: {final.get('rounds', 0)}, Reworks: {final.get('reworks', 0)})",
        "",
        "## Top Executive Segments",
    ]
    for c in cards:
        brief_lines.append(
            f"{c['rank']}. **{c['rule']}** — ${c['fraud_loss']:,.0f} "
            f"({c['loss_share']:.1%} share, {c['count_rate']:.1%} rate, {c['txn_count']} txns). {c['why_it_matters']}"
        )

    brief_md = "\n".join(brief_lines)

    seg_reg = load_registry("segment_registry")
    plan = state.get("plan", {})
    seg_reg.setdefault("run_history", []).append({
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "week": week_label,
        "target": state["target"],
        "best_model": state.get("best_entry", {}).get("model", ""),
        "cv": round(float(final.get("cv", 0.0)), 4),
        "test": round(float(final.get("test", 0.0)), 4),
        "top_segment_rules": [c["rule"] for c in cards],
        "dropped": plan.get("drop_columns", []),
    })
    seg_reg["run_history"] = seg_reg["run_history"][-30:]

    weekly_hist = [w for w in seg_reg.get("weekly_history", []) if w.get("week") != week_label]
    weekly_hist.append({
        "week": week_label,
        "total_fraud_loss": round(float(base_stats.get("total_fraud_loss", 0.0)), 2),
        "base_count_rate": round(float(base_stats.get("base_count_rate", 0.0)), 4),
        "base_dollar_rate": round(float(base_stats.get("base_dollar_rate", 0.0)), 4),
        "top_5_loss": round(float(top_loss_sum), 2),
        "top_rule": cards[0]["rule"] if cards else "none",
    })
    weekly_hist.sort(key=lambda d: d["week"])
    seg_reg["weekly_history"] = weekly_hist[-24:]
    save_registry("segment_registry", seg_reg)

    payload["ranking_mode"] = state.get("ranking_mode", "dollar_first")
    payload["filters"] = {
        "min_fraud_rate": state.get("min_fraud_rate", 0.0),
        "min_fraud_loss": state.get("min_fraud_loss", 0.0),
        "min_txn_count": state.get("min_txn_count", 25),
        "max_overlap": state.get("max_overlap", 0.45),
    }

    msg = f"Published {len(cards)} executive segment cards for {week_label}."
    logs.append(f"[dashboard] {msg}")
    events = add_event(events, "dashboard", len(state.get("history", [])), "PUBLISHED", msg)

    return {
        "top_segments": cards,
        "dashboard_payload": payload,
        "brief_markdown": brief_md,
        "agent_log": logs,
        "flow_events": events,
    }


def run_multi_agent_stream(
    initial_state: PipelineState,
    on_step: Callable[[str, dict[str, Any]], None] | None = None,
) -> PipelineState:
    state: dict[str, Any] = dict(initial_state)

    if HAS_LANGGRAPH:
        g = StateGraph(PipelineState)
        for name, fn in [
            ("puller", puller_node),
            ("checker", checker_node),
            ("strategist", strategist_node),
            ("preprocess", preprocess_node),
            ("discovery", discovery_node),
            ("critic", critic_node),
            ("brief", brief_node),
            ("dashboard", dashboard_node),
        ]:
            g.add_node(name, fn)

        g.add_edge(START, "puller")
        g.add_edge("puller", "checker")
        g.add_conditional_edges("checker", lambda s: "brief" if s.get("contract_status") == "block" else "strategist")
        g.add_edge("strategist", "preprocess")
        g.add_edge("preprocess", "discovery")
        g.add_edge("discovery", "critic")
        g.add_conditional_edges("critic", lambda s: "brief" if s.get("critic_verdict") == "pass" else "strategist")
        g.add_edge("brief", "dashboard")
        g.add_edge("dashboard", END)

        app = g.compile()
        for chunk in app.stream(initial_state, stream_mode="updates"):
            for node_name, patch in chunk.items():
                state.update(patch)
                if on_step:
                    on_step(node_name, state)
        state["orchestrator_mode"] = "LangGraph StateGraph"
        return state  # type: ignore[return-value]

    def _run_one(node_name: str, fn: Callable[[PipelineState], dict[str, Any]]) -> None:
        patch = fn(state)  # type: ignore[arg-type]
        state.update(patch)
        if on_step:
            on_step(node_name, state)

    _run_one("puller", puller_node)
    _run_one("checker", checker_node)
    if state.get("contract_status") != "block":
        while True:
            _run_one("strategist", strategist_node)
            _run_one("preprocess", preprocess_node)
            _run_one("discovery", discovery_node)
            _run_one("critic", critic_node)
            if state["critic_verdict"] == "pass":
                break
    _run_one("brief", brief_node)
    _run_one("dashboard", dashboard_node)
    state["orchestrator_mode"] = "Sequential Fallback (no langgraph)"
    return state  # type: ignore[return-value]


# ================================================================ Streamlit UI

def read_upload(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith(".parquet"):
        return pd.read_parquet(file)
    return pd.read_excel(file)


def api_key_for(kind: str) -> str:
    names = {"claude": ["ANTHROPIC_API_KEY"], "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"]}.get(kind, [])
    env_val = next((os.environ[n] for n in names if os.environ.get(n)), "")
    return env_val or ss.get(f"key_{kind}", "")


def format_flow_chain(events: list[dict[str, Any]]) -> str:
    parts = []
    for e in events:
        node = e["node"].capitalize()
        status = e["status"]
        if node == "Critic":
            parts.append(f"**Critic [{status}]**")
        elif node == "Strategist" and status == "REWORK":
            parts.append(f"**Strategist [R{e['round']} REWORK]**")
        else:
            parts.append(node)
    return " → ".join(parts)


def _rule_pills_html(rule: str) -> str:
    parts = [p.strip() for p in re.split(r"\s+AND\s+", rule) if p.strip()]
    pretty = []
    for part in parts:
        m = re.match(r"(.+?) == '(.+)'$", part)
        if m:
            field = m.group(1).replace("_bucket", "").replace("_", " ").title()
            value = m.group(2).replace("_", " ")
            pretty.append(f"{field}: {value}")
        else:
            pretty.append(part)
    return "".join(f'<span class="seg-pill">{html.escape(p)}</span>' for p in pretty)


st.set_page_config(page_title="Fraud Segment Intelligence v2", layout="wide")
st.markdown(
    """
    <style>
      .seg-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
        gap: 16px;
        margin: 8px 0 14px 0;
      }
      .seg-card {
        background: linear-gradient(160deg, #141b2a, #0f1420);
        border: 1px solid #263145;
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(0,0,0,.35);
        padding: 18px 20px;
        display: flex;
        flex-direction: column;
        gap: 12px;
      }
      .seg-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
      }
      .seg-rank {
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #7dd3fc;
      }
      .seg-overlap {
        font-size: 11px;
        padding: 2px 8px;
        border-radius: 999px;
        background: #1c2638;
        color: #cbd5e1;
        border: 1px solid #334155;
        white-space: nowrap;
      }
      .seg-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
      }
      .seg-pill {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 11.5px;
        padding: 3px 8px;
        border-radius: 6px;
        background: #0a0e16;
        color: #e2e8f0;
        border: 1px solid #263145;
      }
      .seg-kpi-row {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 8px;
      }
      .seg-loss {
        font-size: 26px;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.1;
      }
      .seg-share {
        font-size: 12.5px;
        font-weight: 600;
        color: #34d399;
      }
      .seg-bar {
        width: 100%;
        height: 6px;
        border-radius: 999px;
        background: #1e293b;
        overflow: hidden;
      }
      .seg-bar > span {
        display: block;
        height: 100%;
        background: linear-gradient(90deg, #38bdf8, #34d399);
      }
      .seg-meta {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 8px;
        padding-top: 8px;
        border-top: 1px solid #1f2937;
        font-size: 12px;
      }
      .seg-meta-label {
        color: #94a3b8;
        font-size: 10.5px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
      }
      .seg-meta-val {
        color: #e2e8f0;
        font-weight: 600;
        margin-top: 2px;
      }
      .seg-why {
        font-size: 13px;
        line-height: 1.45;
        color: #cbd5e1;
        margin: 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Fraud Segment Intelligence v2")
st.caption(
    "LangGraph multi-agent fraud discovery: LLM-backed Strategist rework loop, Critic segment gates, and Dashboard agent."
)

policy = load_registry("policy_registry")

with st.sidebar:
    st.header("1. Brain (Strategist & Narrator)")
    label = st.selectbox("Brain", list(BRAINS), key="brain")
    kind = BRAINS[label]
    model_name = policy.get("default_ollama_model", "qwen2.5:3b")
    if kind == "ollama":
        model_name = st.text_input("Ollama model", model_name, key="ollama_model")
    elif kind == "claude":
        model_name = st.text_input("Claude model", policy.get("default_claude_model", "claude-sonnet-4-20250514"))
        st.text_input("Anthropic API key", type="password", key="key_claude")
    elif kind == "gemini":
        model_name = st.text_input("Gemini model", policy.get("default_gemini_model", "gemini-2.0-flash"))
        st.text_input("Gemini API key", type="password", key="key_gemini")
    else:
        st.info("Deterministic rules (offline/cloud safe).")

    st.header("2. Data Source")
    upload = st.file_uploader("CSV, Excel or Parquet", type=["csv", "xlsx", "xls", "parquet"])
    if st.button("Load weekly fraud demo", type="primary"):
        ss.df, ss.data_name = make_fraud_demo_data(), "demo_weekly_fraud.csv"
        for k in ("pending_flags", "last_result"):
            ss.pop(k, None)
    if st.button("Load churn demo (signal)"):
        ss.df, ss.data_name = make_demo_data(signal=True), "demo_churn_signal.csv"
        for k in ("pending_flags", "last_result"):
            ss.pop(k, None)
    if upload is not None and ss.get("data_name") != upload.name:
        try:
            ss.df, ss.data_name = read_upload(upload), upload.name
            for k in ("pending_flags", "last_result"):
                ss.pop(k, None)
        except Exception as e:
            st.error(f"Could not read file: {e}")

    st.header("3. Critic & Executive Filters")
    target_score = st.slider("Critic target CV", 0.50, 0.98, float(policy.get("target_score", 0.78)), 0.01)
    max_rounds = st.slider("Max adaptive rounds", 1, 6, int(policy.get("max_rounds", 4)))
    ranking_mode = st.selectbox("Executive ranking", ["dollar_first", "rate_fallback"])
    min_txn_count = st.number_input("Min segment txns", min_value=5, max_value=500, value=int(policy.get("segment_min_txns", 25)))
    min_fraud_loss = st.number_input("Min segment fraud $", min_value=0.0, max_value=50000.0, value=float(policy.get("segment_min_fraud_loss", 250.0)), step=50.0)
    min_fraud_rate = st.slider("Min count fraud rate", 0.0, 0.50, 0.0, 0.01)
    max_overlap = st.slider("Max containment overlap", 0.10, 1.0, float(policy.get("segment_max_overlap", 0.45)), 0.05)
    use_shap = st.checkbox("Compute SHAP values (optional)", value=False)

if "df" not in ss:
    st.info("Load the weekly fraud demo or upload a dataset in the sidebar.")
    st.stop()

df = ss.df
cols = list(df.columns)
c1, c2, c3, c4, c5 = st.columns([2, 1.3, 1.3, 1.3, 1])
default_target = cols.index("is_fraud") if "is_fraud" in cols else (cols.index("churned") if "churned" in cols else len(cols) - 1)
target = c1.selectbox("Fraud / target column", cols, index=default_target)

week_opts = ["None"] + [c for c in cols if "week" in c.lower() or "date" in c.lower()]
week_col = c2.selectbox("Week column", week_opts, index=1 if "week" in cols else 0)
selected_week = "ALL"
if week_col != "None":
    weeks_avail = sorted(df[week_col].dropna().astype(str).unique().tolist())
    selected_week = c3.selectbox("Reporting week", weeks_avail, index=len(weeks_avail) - 1 if weeks_avail else 0)

amt_opts = ["None"] + [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
amount_col = c4.selectbox("Amount col", amt_opts, index=amt_opts.index("amount") if "amount" in amt_opts else 0)
loss_opts = ["Proxy (target*amount)"] + [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
loss_pick = c5.selectbox("Loss col", loss_opts, index=loss_opts.index("fraud_loss") if "fraud_loss" in loss_opts else 0)
loss_col = None if loss_pick == "Proxy (target*amount)" else loss_pick

feedback = st.text_input("Optional Strategist feedback", placeholder="e.g. prioritize p2p_instant velocity interactions")

if st.button("Step 1: Run Checker Scan (HITL Gate)", type="secondary"):
    clean = df.dropna(subset=[target])
    task = infer_task(clean[target])
    ss.pending_flags = scan_columns(clean.drop(columns=[target]), clean[target], task)
    ss.scan_target = target
    ss.pop("last_result", None)

hitl_drop: list[str] = []
hitl_keep: list[str] = []
save_to_reg = False
if "pending_flags" in ss and ss.get("scan_target") == target:
    flags = ss["pending_flags"]
    if flags:
        st.warning(f"HITL Pause: Checker flagged {len(flags)} column(s).")
        flagged_cols = [f["column"] for f in flags]
        st.dataframe(pd.DataFrame(flags), hide_index=True, use_container_width=True)
        hitl_drop = st.multiselect("Columns to DROP", options=flagged_cols, default=flagged_cols)
        hitl_keep = [c for c in flagged_cols if c not in hitl_drop]
    else:
        st.success("Checker found no ID, constant, or leakage flags.")
    save_to_reg = st.checkbox("Save drop/keep decisions to feature_registry.json", value=True)

if st.button("Step 2: Approve & Run Multi-Agent Loop", type="primary"):
    if save_to_reg:
        feat_reg = load_registry("feature_registry")
        feat_reg["blocked_columns"] = sorted((set(feat_reg.get("blocked_columns", [])) | set(hitl_drop)) - set(hitl_keep))
        for c in hitl_keep:
            feat_reg.setdefault("approved_columns", {})[c] = "keep_hitl_override"
        save_registry("feature_registry", feat_reg)

    stem = re.sub(r"[^A-Za-z0-9]+", "_", ss.get("data_name", "data"))
    run_dir = str(ROOT / "runs" / f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}")

    live_metrics = st.empty()
    live_chain = st.empty()
    with st.status("Running multi-agent flow live...", expanded=True) as status:
        live_feed = st.empty()

        def on_step(node_name: str, state_snap: dict[str, Any]) -> None:
            events = state_snap.get("flow_events", [])
            best = state_snap.get("best_entry")
            with live_metrics.container():
                lc1, lc2, lc3, lc4 = st.columns(4)
                lc1.metric("Active step", node_name.capitalize())
                lc2.metric("Rounds run", state_snap.get("round_num", 0))
                lc3.metric("Critic reworks", state_snap.get("rework_count", 0))
                lc4.metric("Best CV so far", f"{best['cv']:.3f}" if best else "—")
            live_chain.markdown(f"**Live path:** {format_flow_chain(events)}")
            live_feed.dataframe(pd.DataFrame(events), hide_index=True, use_container_width=True)
            status.update(label=f"Step {len(events)}: {node_name.capitalize()}", state="running")

        res = run_multi_agent_stream(
            {
                "df": df,
                "target": target,
                "week_col": None if week_col == "None" else week_col,
                "selected_week": selected_week,
                "amount_col": None if amount_col == "None" else amount_col,
                "loss_col": loss_col,
                "brain_kind": kind,
                "model_name": model_name,
                "api_key": api_key_for(kind),
                "user_feedback": feedback,
                "hitl_drop_columns": hitl_drop,
                "hitl_keep_columns": hitl_keep,
                "target_score": target_score,
                "max_rounds": max_rounds,
                "ranking_mode": ranking_mode,
                "min_txn_count": int(min_txn_count),
                "min_fraud_loss": float(min_fraud_loss),
                "min_fraud_rate": float(min_fraud_rate),
                "max_overlap": float(max_overlap),
                "use_shap": use_shap,
                "run_dir": run_dir,
            },
            on_step=on_step,
        )
        status.update(label=f"Done — {res['final']['rounds']} round(s), {len(res.get('top_segments', []))} top segments", state="complete", expanded=False)
    ss.last_result = res

if "last_result" not in ss:
    st.dataframe(df.head(15), use_container_width=True)
    st.stop()

res = ss.last_result
for r in res.get("repairs", []):
    st.warning(f"Automatic repair: {r}")

payload = res.get("dashboard_payload", {})
base_stats = payload.get("base_stats", {})
top_segments = res.get("top_segments", [])

# ================================================================ Top 5 Weekly Segments Dashboard
st.subheader(f"Top Fraud Segments — {payload.get('week_label', 'snapshot')}")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Fraud Loss", f"${base_stats.get('total_fraud_loss', 0):,.0f}")
k2.metric("Count Fraud Rate", f"{base_stats.get('base_count_rate', 0):.2%}")
k3.metric("Dollar-Weighted Rate", f"{base_stats.get('base_dollar_rate', 0):.2%}")
k4.metric("Top Cards Shown", len(top_segments))

if top_segments:
    cards_html = ['<div class="seg-grid">']
    for seg in top_segments:
        share_pct = max(0.0, min(100.0, float(seg.get("loss_share", 0.0)) * 100.0))
        overlap_pct = float(seg.get("overlap_max", 0.0)) * 100.0
        cards_html.append(
            f"""
            <div class="seg-card">
              <div class="seg-top">
                <span class="seg-rank">Segment #{seg['rank']}</span>
                <span class="seg-overlap">Overlap {overlap_pct:.0f}%</span>
              </div>
              <div class="seg-pills">{_rule_pills_html(seg['rule'])}</div>
              <div class="seg-kpi-row">
                <span class="seg-loss">${seg['fraud_loss']:,.0f}</span>
                <span class="seg-share">{share_pct:.1f}% of loss</span>
              </div>
              <div class="seg-bar"><span style="width:{share_pct:.1f}%"></span></div>
              <div class="seg-meta">
                <div><div class="seg-meta-label">Count Rate</div><div class="seg-meta-val">{seg['count_rate']:.1%} ({seg['lift']:.1f}x)</div></div>
                <div><div class="seg-meta-label">Dollar Rate</div><div class="seg-meta-val">{seg['dollar_rate']:.1%}</div></div>
                <div><div class="seg-meta-label">Volume</div><div class="seg-meta-val">{seg['txn_count']:,} txns</div></div>
                <div><div class="seg-meta-label">Fraud Cases</div><div class="seg-meta-val">{seg.get('fraud_count', 0)}</div></div>
              </div>
              <p class="seg-why">{html.escape(seg['why_it_matters'])}</p>
            </div>
            """
        )
    cards_html.append("</div>")
    # Strip indentation: indented HTML is treated by markdown as a code block
    st.markdown("".join(line.strip() for line in "".join(cards_html).splitlines()), unsafe_allow_html=True)

    ban_cols = st.columns(len(top_segments))
    for col, seg in zip(ban_cols, top_segments):
        with col:
            if st.button(f"Ban #{seg['rank']}", key=f"ban_{seg['rank']}_{seg['rule']}", use_container_width=True):
                seg_reg = load_registry("segment_registry")
                banned = set(seg_reg.get("banned_rules", []))
                banned.add(seg["rule"])
                seg_reg["banned_rules"] = sorted(banned)
                save_registry("segment_registry", seg_reg)
                st.toast(f"Banned #{seg['rank']} in segment_registry.json")
else:
    st.info("No segments cleared current floors/dedup. Lower min loss/txn/rate thresholds in the sidebar and re-run.")

with st.expander("Methodology & Rate Honesty"):
    st.write(
        f"- **Loss basis:** `{base_stats.get('loss_source', 'n/a')}` (count-based fraud rate vs. dollar-weighted loss rate are intentionally separated).\n"
        f"- **Ranking mode:** `{payload.get('ranking_mode', 'dollar_first')}` with containment-aware greedy de-duplication.\n"
        f"- **Filters:** `{json.dumps(payload.get('filters', {}))}`"
    )

# ================================================================ Supporting Tabs
final = res["final"]
tab_brief, tab_trends, tab_flow, tab_plan, tab_imp, tab_reg, tab_trace = st.tabs([
    "Executive Brief & Export",
    "Weekly Trends",
    "Flow & Rework Summary",
    "Plan & Flags",
    "Importance & SHAP",
    "Registries (Memory)",
    "Raw Agent Log",
])

with tab_brief:
    st.markdown(res["brief_markdown"])
    d1, d2, d3 = st.columns(3)
    if Path(final["model_path"]).exists():
        d1.download_button("Download model.joblib", Path(final["model_path"]).read_bytes(), "model.joblib")
    d2.download_button("Download best plan JSON", json.dumps(res["plan"], indent=2), "best_plan.json")
    d3.download_button("Download brief.md", res["brief_markdown"], "executive_brief.md")
    if res.get("rejected_segments"):
        st.subheader("Critic / Dedup Rejected Candidates")
        st.dataframe(pd.DataFrame(res["rejected_segments"]).head(15), hide_index=True, use_container_width=True)

with tab_trends:
    wh = load_registry("segment_registry").get("weekly_history", [])
    if wh:
        wdf = pd.DataFrame(wh).set_index("week")
        st.line_chart(wdf[["total_fraud_loss", "top_5_loss"]])
        st.dataframe(wdf, use_container_width=True)
    else:
        st.info("Run on weekly data to populate multi-week history.")

with tab_flow:
    events = res.get("flow_events", [])
    hist = res["history"]
    st.markdown(f"**Full path taken:** {format_flow_chain(events)}")
    for h in hist:
        verdict = h.get("critic_verdict", "")
        icon = "🟢" if verdict == "PASS" else ("🟠" if verdict == "REVISE" else "⚪")
        with st.expander(f"{icon} Round {h['round']} — {h['model']} | CV={h['cv']:.3f} | Critic: {verdict}", expanded=False):
            st.write(f"**Strategist:** {h['rationale']}")
            st.write(f"**Critic:** {h.get('critic_note', '—')}")
    st.dataframe(pd.DataFrame(events), hide_index=True, use_container_width=True)

with tab_plan:
    if res["scan_flags"]:
        st.dataframe(pd.DataFrame(res["scan_flags"]), hide_index=True, use_container_width=True)
    st.json(res["plan"])

with tab_imp:
    l, r = st.columns(2)
    with l:
        st.subheader("Permutation importance")
        if final["importance"]:
            st.bar_chart(pd.Series({d["feature"]: d["importance"] for d in final["importance"][:12]}))
    with r:
        st.subheader("SHAP values")
        if final["shap"]:
            st.bar_chart(pd.Series({d["feature"]: d["importance"] for d in final["shap"][:12]}))
        else:
            st.write(final["shap_note"] or "Enable SHAP in the sidebar to compute.")
    if final["per_class"]:
        st.dataframe(pd.DataFrame(final["per_class"]), hide_index=True, use_container_width=True)

with tab_reg:
    st.json(load_registry("feature_registry"))
    st.json(load_registry("policy_registry"))
    st.json(load_registry("segment_registry"))

with tab_trace:
    for line in res["agent_log"]:
        st.code(line, language="text")