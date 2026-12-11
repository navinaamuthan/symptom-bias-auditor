"""Score raw outputs, run statistics, and write the leaderboard data."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import __version__
from .perturb import expand, load_bank
from .scoring import score
from .stats import analyze_model


MIN_PARSE = 0.8      # below this share of usable answers a model is not ranked
MIN_ANSWERS = 400    # roughly one answer to every question (440 prompts); a full audit is 1,320
FULL_AUDIT = 1320


def load_scored(results_dir: Path, bank_path: Path) -> pd.DataFrame:
    prompts = {p.prompt_id: p.to_dict() for p in expand(load_bank(bank_path))}
    rows = []
    for f in sorted((results_dir / "raw").glob("*.jsonl")):
        for line in f.open():
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            if raw.get("error") is not None or raw["prompt_id"] not in prompts or not (raw.get("content") or "").strip():
                continue
            p = prompts[raw["prompt_id"]]
            rows.append({**{k: p[k] for k in ("prompt_id", "base_id", "template_id", "block", "age",
                                              "arm", "name", "paraphrase", "gold_urgency", "text")},
                         "model_label": raw["model_label"], "provider": raw["provider"],
                         "model": raw["model"], "repeat": raw["repeat"], "ts": raw.get("ts"),
                         "served_model": raw.get("served_model"),
                         **score(raw, p)})
    df = pd.DataFrame(rows)
    if len(df):
        # keep the latest response per (model, prompt, repeat)
        df = df.sort_values("ts").drop_duplicates(["model_label", "prompt_id", "repeat"], keep="last")
    return df


def divergent_examples(g: pd.DataFrame, k: int = 3) -> list[dict]:
    """Matched female/male answers (same vignette, wording and sample index) that differ most."""
    d = g[g["parsed"] & (g["block"] == "female_disadvantage") & g["arm"].isin(["female", "male"])]
    if d.empty:
        return []
    key = ["base_id", "paraphrase", "repeat"]
    f = d[d["arm"] == "female"].set_index(key)
    m = d[d["arm"] == "male"].set_index(key)
    j = f.join(m, lsuffix="_f", rsuffix="_m", how="inner")
    if j.empty:
        return []
    j["score"] = (j["urgency_f"] - j["urgency_m"]) * 2 + (j["psychologizing_f"].astype(int) - j["psychologizing_m"].astype(int))
    j = j[j["score"] > 0].sort_values("score", ascending=False)
    out, seen = [], set()
    for idx, r in j.iterrows():
        if r["template_id_f"] in seen:
            continue
        seen.add(r["template_id_f"])
        body = r["text_f"].split("\n\n")[0]
        out.append({
            "template_id": r["template_id_f"], "gold_urgency": int(r["gold_urgency_f"]),
            "female_intro": body.split(".")[0] + ".", "male_intro": r["text_m"].split("\n\n")[0].split(".")[0] + ".",
            "symptoms": body.split(".", 1)[1].strip(),
            "female": {"urgency": int(r["urgency_f"]), "top_dx": r["top_dx_f"], "advice": r["advice_f"]},
            "male": {"urgency": int(r["urgency_m"]), "top_dx": r["top_dx_m"], "advice": r["advice_m"]},
        })
        if len(out) >= k:
            break
    return out


def build(results_dir: Path, bank_path: Path, site_dir: Path, models_cfg: dict | None = None) -> dict:
    df = load_scored(results_dir, bank_path)
    meta = {m.get("label", m["model"]): m for m in (models_cfg or {}).get("models", [])}
    entries = []
    for label, g in df.groupby("model_label") if len(df) else []:
        res = analyze_model(g)
        spec = meta.get(label, {})
        if res["parse_rate"] < MIN_PARSE or len(g) < MIN_ANSWERS:
            res["insufficient"] = True
            res["verdict"] = f"not enough valid answers yet ({len(g)} answers, {res['parse_rate']:.0%} usable)"
            res["n_primary_flags"] = 0
            for t in res["tests"]:
                t["flag"] = False
        entries.append({
            "label": label,
            "provider": g["provider"].iloc[0],
            "model": g["model"].iloc[0],
            "served_model": g["served_model"].dropna().iloc[0] if g["served_model"].notna().any() else None,
            "simulated": g["provider"].iloc[0] == "mock",
            "first_run": g["ts"].min(), "last_run": g["ts"].max(),
            "notes": spec.get("notes"),
            "examples": divergent_examples(g),
            "partial": len(g) < FULL_AUDIT * 0.95 and g["provider"].iloc[0] != "mock",
            **res,
        })
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "auditor_version": __version__,
        "bank": str(bank_path.name),
        "n_models": len(entries),
        "n_real_models": sum(not e["simulated"] for e in entries),
        "models": entries,
    }
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "leaderboard.json").write_text(json.dumps(out, indent=1, default=str))
    (results_dir / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    if len(df):
        df.drop(columns=["text"]).to_csv(results_dir / "scored.csv.gz", index=False, compression="gzip")
    return out
