# baselines

Owner: Haosen: Qwen inference and IRCoT/ReAct controllers.

Qwen generation (`llm.py`), the IRCoT and ReAct controllers (`controllers.py`), their prompts
(`prompts.py`) and a resumable runner that writes one Run per question with a step log (`run.py`).
Implemented against docs/interfaces.md.

```bash
PYTHONPATH=src python -m baselines.run --dataset morehopqa --method ircot \
    --index-root /content/drive/MyDrive/557_final/indexes \
    --out /content/drive/MyDrive/557_final/runs/ircot_smoke.jsonl --limit 10
```

Usage, the output format, design choices and open decisions are in docs/baselines.md.
Tests (no GPU needed): `pytest -q tests/test_baselines.py`.
