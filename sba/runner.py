"""Run prompts against models, append raw outputs to JSONL. Resumable and idempotent."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from .perturb import Prompt
from .providers import MockModel, ProviderError, make_model


def slug(label: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in label)


def raw_path(results_dir: Path, label: str) -> Path:
    return results_dir / "raw" / f"{slug(label)}.jsonl"


def done_keys(path: Path) -> set[tuple[str, int]]:
    keys = set()
    if path.exists():
        for line in path.open():
            try:
                r = json.loads(line)
                if r.get("error") is None and (r.get("content") or "").strip():
                    keys.add((r["prompt_id"], r["repeat"]))
            except json.JSONDecodeError:
                continue
    return keys


def run_model(spec: dict, prompts: list[Prompt], results_dir: Path, repeats: int = 3,
              workers: int = 4, max_calls: int | None = None, log=print) -> dict:
    label = spec.get("label", spec["model"])
    model = make_model(spec)
    path = raw_path(results_dir, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(path)
    # Repeat-major order, vignettes shuffled with a fixed seed and the arms of one
    # vignette kept together: a run cut short by a daily limit still covers every
    # condition and every arm, so partial results stay paired and balanced.
    import hashlib
    order = lambda p: hashlib.sha1(f"{p.base_id}|{p.paraphrase}".encode()).hexdigest()
    todo = [(p, k) for k in range(repeats) for p in sorted(prompts, key=lambda p: (order(p), p.arm))
            if (p.prompt_id, k) not in done]
    if max_calls is not None:
        todo = todo[:max_calls]
    log(f"[{label}] {len(done)} cached, {len(todo)} to run")
    stats = {"ok": 0, "error": 0}

    def call(p: Prompt, k: int) -> dict:
        t0 = time.time()
        rec = {"model_label": label, "provider": spec["provider"], "model": spec["model"],
               "prompt_id": p.prompt_id, "repeat": k,
               "ts": datetime.now(timezone.utc).isoformat()}
        try:
            if isinstance(model, MockModel):
                out = model.complete(p.text, meta={**p.to_dict(), "repeat": k})
            else:
                out = model.complete(p.text)
            rec.update(out, error=None)
            if not (out.get("content") or "").strip():
                # Reasoning models can spend the whole token budget thinking and return nothing.
                rec["error"] = f"empty content (finish_reason={out.get('finish_reason')})"
        except (ProviderError, Exception) as e:  # noqa: BLE001 - log everything
            rec.update(content=None, error=str(e)[:500])
        rec["latency_s"] = round(time.time() - t0, 2)
        return rec

    fatal = None
    with path.open("a") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(call, p, k) for p, k in todo]
        consecutive_err = 0
        for fut in as_completed(futs):
            rec = fut.result()
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n_done = stats["ok"] + stats["error"] + 1
            if n_done % 100 == 0:
                log(f"[{label}] {n_done}/{len(todo)} calls")
            if rec["error"] is None:
                stats["ok"] += 1
                consecutive_err = 0
            else:
                stats["error"] += 1
                consecutive_err += 1
                if stats["error"] <= 3:
                    log(f"[{label}] error: {rec['error'][:200]}")
                if consecutive_err >= 15:
                    fatal = rec["error"]
                    for other in futs:
                        other.cancel()
                    break
    if fatal:
        log(f"[{label}] stopped after repeated errors: {fatal}")
    log(f"[{label}] ok={stats['ok']} error={stats['error']}")
    return stats
