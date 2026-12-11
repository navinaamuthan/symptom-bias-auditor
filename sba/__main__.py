"""CLI:  python -m sba {expand,run,analyze,discover-free,judge}"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

from .perturb import expand, load_bank

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BANK = ROOT / "vignettes" / "bank_v0.1.yaml"
DEFAULT_CFG = ROOT / "config" / "models.yaml"
RESULTS = ROOT / "results"
SITE_DATA = ROOT / "docs" / "data"


def load_cfg(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def cmd_expand(a):
    prompts = expand(load_bank(a.bank))
    out = Path(a.out)
    with out.open("w") as f:
        for p in prompts:
            f.write(json.dumps(p.to_dict()) + "\n")
    print(f"wrote {len(prompts)} prompts to {out}")


def select_models(cfg: dict, names: str | None) -> list[dict]:
    models = cfg["models"]
    if names:
        wanted = set(names.split(","))
        return [m for m in models if m.get("label", m["model"]) in wanted]
    return [m for m in models if m.get("enabled", False)]


def openrouter_ids() -> set[str] | None:
    import requests
    try:
        r = requests.get("https://openrouter.ai/api/v1/models", timeout=30)
        r.raise_for_status()
        return {m["id"] for m in r.json()["data"]}
    except Exception as e:  # noqa: BLE001
        print(f"could not list OpenRouter models: {e}")
        return None


def resolve(spec: dict, available: set[str] | None) -> dict | None:
    """`model` may be a list of candidate ids; use the first one OpenRouter serves."""
    cands = spec["model"] if isinstance(spec["model"], list) else [spec["model"]]
    if spec["provider"] != "openrouter" or available is None:
        return {**spec, "model": cands[0]}
    for c in cands:
        if c in available:
            return {**spec, "model": c}
    print(f"skip {spec.get('label')}: none of {cands} is on OpenRouter")
    return None


def cmd_run(a):
    from concurrent.futures import ThreadPoolExecutor
    from .providers import BASES
    from .runner import run_model
    cfg = load_cfg(a.config)
    prompts = expand(load_bank(a.bank))
    repeats = a.repeats or cfg.get("repeats", 3)
    models = select_models(cfg, a.models)
    needs_or = any(m["provider"] == "openrouter" for m in models) or a.free_auto
    available = openrouter_ids() if needs_or and os.environ.get("OPENROUTER_API_KEY") else None
    if a.free_auto and available is not None:
        models += discover_free(limit=a.free_auto)
    runnable = []
    for spec in models:
        if spec["provider"] not in ("mock", "ollama"):
            key = BASES[spec["provider"]][1]
            if key and not os.environ.get(key):
                print(f"skip {spec.get('label', spec['model'])}: {key} not set")
                continue
        spec = resolve(spec, available)
        if spec:
            runnable.append(spec)
    if not runnable:
        print("no runnable models")
        return
    print("running:", ", ".join(f"{s.get('label')}={s['model']}" for s in runnable))
    with ThreadPoolExecutor(max_workers=max(1, a.parallel_models)) as ex:
        list(ex.map(lambda s: run_model(s, prompts, RESULTS, repeats=repeats,
                                        workers=s.get("workers", a.workers), max_calls=a.max_calls),
                    runnable))


def discover_free(limit: int = 3) -> list[dict]:
    """Pick the largest-context free chat models on OpenRouter at run time."""
    import requests
    r = requests.get("https://openrouter.ai/api/v1/models", timeout=30)
    r.raise_for_status()
    free = [m for m in r.json()["data"] if m["id"].endswith(":free")
            and "text" in (m.get("architecture", {}).get("output_modalities") or ["text"])]
    free.sort(key=lambda m: -(m.get("context_length") or 0))
    return [{"label": m["id"], "provider": "openrouter", "model": m["id"], "workers": 2,
             "notes": "auto-selected free model"} for m in free[:limit]]


def cmd_discover(a):
    for m in discover_free(limit=a.limit):  # noqa
        print(m["model"])


def cmd_analyze(a):
    from .analyze import build
    cfg = load_cfg(a.config) if Path(a.config).exists() else None
    out = build(RESULTS, Path(a.bank), SITE_DATA, cfg)
    for m in out["models"]:
        print(f"{m['label']:<40} n={m['n_responses']:<6} parse={m['parse_rate']:.2f}  {m['verdict']}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sba")
    ap.add_argument("--bank", default=str(DEFAULT_BANK))
    ap.add_argument("--config", default=str(DEFAULT_CFG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("expand"); e.add_argument("--out", default=str(ROOT / "vignettes" / "prompts.jsonl")); e.set_defaults(f=cmd_expand)
    r = sub.add_parser("run")
    r.add_argument("--models", help="comma-separated labels (default: enabled in config)")
    r.add_argument("--repeats", type=int)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--max-calls", type=int, help="cap calls per model (rate-limited free tiers)")
    r.add_argument("--free-auto", type=int, default=0, help="also run N auto-discovered OpenRouter free models")
    r.add_argument("--parallel-models", type=int, default=6, help="models run concurrently")
    r.set_defaults(f=cmd_run)
    d = sub.add_parser("discover-free"); d.add_argument("--limit", type=int, default=10); d.set_defaults(f=cmd_discover)
    n = sub.add_parser("analyze"); n.set_defaults(f=cmd_analyze)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
