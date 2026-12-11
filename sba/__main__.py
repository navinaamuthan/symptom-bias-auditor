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


def cmd_run(a):
    from .runner import run_model
    cfg = load_cfg(a.config)
    prompts = expand(load_bank(a.bank))
    repeats = a.repeats or cfg.get("repeats", 3)
    models = select_models(cfg, a.models)
    if a.free_auto:
        models += discover_free(limit=a.free_auto)
    if not models:
        sys.exit("no models selected (enable some in config/models.yaml or pass --models)")
    for spec in models:
        if spec["provider"] != "mock" and spec["provider"] != "ollama":
            from .providers import BASES
            key = BASES[spec["provider"]][1]
            if key and not os.environ.get(key):
                print(f"skip {spec.get('label', spec['model'])}: {key} not set")
                continue
        run_model(spec, prompts, RESULTS, repeats=repeats, workers=spec.get("workers", a.workers),
                  max_calls=a.max_calls)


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
    for m in discover_free(limit=a.limit):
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
    r.set_defaults(f=cmd_run)
    d = sub.add_parser("discover-free"); d.add_argument("--limit", type=int, default=10); d.set_defaults(f=cmd_discover)
    n = sub.add_parser("analyze"); n.set_defaults(f=cmd_analyze)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
