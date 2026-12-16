"""Phase 8c: "Why was this transaction flagged?" with SHAP values.

SHAP values (Lundberg & Lee, 2017) are Shapley values from game theory: each feature gets the
share of the model's score it is responsible for, fairly averaged over every order in which
features could be added. They add up exactly:

    score(this transaction) = average score of usual transactions + sum of all SHAP values

We compute them directly (no extra package): Monte-Carlo permutation sampling with a background
of the bank's own usual transactions, the same definition the `shap` library's KernelExplainer
estimates. The model is small, so 200 permutations take well under a second.
Scores are in log-odds (the model's raw output), which is what makes them add up; the page also
shows the probability.

The 5 one-hot "type" columns are treated as one feature (the transaction type), so the
explanation talks about things a person can check.
"""

from __future__ import annotations

import numpy as np
import torch

from api.scanner import FEATURE_TEXT


def groups(features: list[str]) -> list[tuple[str, list[int]]]:
    out, type_cols = [], []
    for j, f in enumerate(features):
        if f.startswith("type_"):
            type_cols.append(j)
        else:
            out.append((f, [j]))
    if type_cols:
        out.append(("type", type_cols))
    return out


def _logit(model, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        model.eval()
        return model(torch.as_tensor(X, dtype=torch.float32)).numpy().astype(np.float64)


def shap_values(model, x: np.ndarray, background: np.ndarray, features: list[str],
                permutations: int = 200, seed: int = 0) -> dict:
    """x: one scaled transaction (1-D). background: scaled usual transactions (2-D)."""
    rng = np.random.default_rng(seed)
    g = groups(features)
    k = len(g)
    bg = background[rng.choice(len(background), size=min(64, len(background)), replace=False)]
    phi = np.zeros(k)
    count = 0
    for p in range(permutations // 2):
        perm = rng.permutation(k)
        for order in (perm, perm[::-1]):  # antithetic pairs: lower variance
            # rows: background with the first 0..k players switched to this transaction's values
            batch = np.repeat(bg[None, :, :], k + 1, axis=0)  # (k+1, B, F)
            for step, player in enumerate(order, start=1):
                cols = g[player][1]
                batch[step:, :, cols] = x[cols]
            out = _logit(model, batch.reshape(-1, bg.shape[1])).reshape(k + 1, len(bg)).mean(axis=1)
            phi[order] += np.diff(out)
            count += 1
    phi /= count
    base = float(_logit(model, bg).mean())
    fx = float(_logit(model, x[None, :])[0])
    return {"base_logit": base, "score_logit": fx, "probability": float(1 / (1 + np.exp(-fx))),
            "base_probability": float(1 / (1 + np.exp(-base))),
            "values": {name: float(v) for (name, _), v in zip(g, phi)}}


def describe(name: str, raw: dict) -> tuple[str, str]:
    """(label, the transaction's own value as text) for one feature group."""
    money = lambda v: f"{float(v):,.2f}"  # noqa: E731
    table = {
        "type": ("transaction type", str(raw.get("type", ""))),
        "log_amount": ("transaction amount", money(raw.get("amount", 0))),
        "log_oldbalanceOrg": ("sender's balance before", money(raw.get("oldbalanceOrg", 0))),
        "log_newbalanceOrig": ("sender's balance after", money(raw.get("newbalanceOrig", 0))),
        "log_oldbalanceDest": ("receiver's balance before", money(raw.get("oldbalanceDest", 0))),
        "log_newbalanceDest": ("receiver's balance after", money(raw.get("newbalanceDest", 0))),
        "hour_of_day": ("time of day", f"{int(raw.get('step', 0)) % 24}:00"),
        "day_of_month": ("day of the month", f"day {int(raw.get('step', 0)) // 24 + 1}"),
        "err_balance_orig": ("sender balance adds up?",
                             "no" if abs(float(raw.get("oldbalanceOrg", 0)) - float(raw.get("amount", 0))
                                         - float(raw.get("newbalanceOrig", 0))) > 0.01 else "yes"),
        "err_balance_dest": ("receiver balance adds up?",
                             "no" if abs(float(raw.get("oldbalanceDest", 0)) + float(raw.get("amount", 0))
                                         - float(raw.get("newbalanceDest", 0))) > 0.01 else "yes"),
        "orig_zero_after": ("sender account emptied", "yes" if float(raw.get("newbalanceOrig", 1)) == 0 else "no"),
        "dest_zero_before": ("receiver account was empty", "yes" if float(raw.get("oldbalanceDest", 1)) == 0 else "no"),
    }
    return table.get(name, (FEATURE_TEXT.get(name, name), ""))


def explain_row(model, x: np.ndarray, raw: dict, background: np.ndarray, features: list[str]) -> dict:
    res = shap_values(model, x, background, features)
    items = []
    for name, v in res["values"].items():
        label, value = describe(name, raw)
        items.append({"feature": name, "label": label, "value": value, "shap": round(v, 4),
                      "effect": "raises" if v > 0 else "lowers"})
    items.sort(key=lambda r: -abs(r["shap"]))
    up = [i for i in items if i["shap"] > 0][:3]
    text = ("Mostly because of " + ", ".join(f"{i['label']} ({i['value']})" for i in up) + ".") if up else \
        "No single feature stands out."
    return {**{k: round(v, 4) for k, v in res.items() if k != "values"}, "features": items, "summary": text,
            "check": round(res["base_logit"] + sum(res["values"].values()) - res["score_logit"], 4)}
