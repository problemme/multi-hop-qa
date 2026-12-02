"""Inference cost estimates with documented assumptions.

Two estimates, both written into every summary with the assumptions used:
  gpu_cost_usd   = latency_seconds / 3600 * gpu_hourly_usd   (needs latency_seconds in the Run)
  token_cost_usd = input_tokens / 1e6 * input_price + output_tokens / 1e6 * output_price
Prices are placeholders for comparing conditions, not real bills. Edit configs/cost.yaml.
"""
from __future__ import annotations

from pathlib import Path

DEFAULTS = {
    "hardware": "1x Colab GPU (fill in: T4 / L4 / A100)",
    "gpu_hourly_usd": 1.20,
    "input_price_per_million_usd": 0.20,
    "output_price_per_million_usd": 0.60,
    "note": "Placeholder values; agree on them as a team before reporting.",
}


def load_assumptions(path=None) -> dict:
    cfg = dict(DEFAULTS)
    if path:
        text = Path(path).read_text()
        if str(path).endswith((".yaml", ".yml")):
            import yaml
            cfg.update(yaml.safe_load(text) or {})
        else:
            import json
            cfg.update(json.loads(text))
    return cfg


def estimate(input_tokens: int, output_tokens: int, latency_seconds, a: dict) -> dict:
    token_cost = (input_tokens / 1e6 * float(a["input_price_per_million_usd"])
                  + output_tokens / 1e6 * float(a["output_price_per_million_usd"]))
    gpu_cost = None if latency_seconds is None else float(latency_seconds) / 3600 * float(a["gpu_hourly_usd"])
    return {"token_cost_usd": token_cost, "gpu_cost_usd": gpu_cost}
