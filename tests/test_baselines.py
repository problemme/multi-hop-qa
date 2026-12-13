"""Tests for the baselines module. No GPU or model download: the LLM is scripted.

    pytest -q tests/test_baselines.py
"""
import json

import pytest

from baselines import IRCoT, ReAct, ScriptedLLM, Step, Verdict
from baselines import prompts as P
from baselines.run import fake_llm, run_all

PASSAGES = {
    "d:a": ("Kam Heskin", "Kam Heskin played Paige Morgan in The Prince and Me."),
    "d:c": ("The Prince and Me", "The Prince and Me is a 2004 film directed by Martha Coolidge."),
    "d:b": ("Stanley Park", "A park in Blackpool designed by Thomas Mawson."),
}


class FakeRetriever:
    """Returns passages whose text shares a word with the query, in a fixed order."""

    def __init__(self):
        self.calls = []

    def retrieve(self, query, top_k=5, restrict_to=None, tag=None):
        self.calls.append({"query": query, "top_k": top_k, "restrict_to": restrict_to, "tag": tag})
        words = set(query.lower().replace(".", " ").split())
        hits = []
        for pid, (title, text) in PASSAGES.items():
            if restrict_to is not None and pid not in restrict_to:
                continue
            score = len(words & set(f"{title} {text}".lower().replace(".", " ").split()))
            if score:
                hits.append({"passage_id": pid, "document_id": pid, "title": title, "text": text,
                             "retrieval_score": float(score)})
        hits.sort(key=lambda h: (-h["retrieval_score"], h["passage_id"]))
        return hits[:top_k]


Q = {"qid": "q1", "question": "Who directed the 2004 film in which Kam Heskin plays Paige Morgan?",
     "oracle_doc_ids": ["d:a", "d:c"]}


def test_parsers():
    assert P.parse_ircot("So the answer is: Martha Coolidge.") == ("", "Martha Coolidge")
    assert P.parse_ircot("Kam Heskin starred in it. Then more.\nextra") == ("Kam Heskin starred in it.", None)
    assert P.parse_ircot("It cost 3.5 million dollars. Next.")[0] == "It cost 3.5 million dollars."
    assert P.parse_react("Thought: find film\nAction: Search[Kam Heskin film]") == ("find film", "search", "Kam Heskin film")
    assert P.parse_react("I know it.\nAction: Finish[Martha Coolidge.]") == ("I know it.", "finish", "Martha Coolidge")
    assert P.parse_react("just rambling")[1] == "invalid"
    # IRCoT: only the first line counts, and a cut-off conclusion is not an answer (job 80033).
    assert P.parse_ircot("Mawson designed it.  \nNext sentence: So the answer is: 4") == ("Mawson designed it.", None)
    assert P.parse_ircot("So the answer is") == ("", None)
    assert P.is_non_answer("Not found in the passages") and P.is_non_answer("not enough information")
    assert not P.is_non_answer("Nottingham") and not P.is_non_answer("no")
    # Prefix matches without a word boundary wrongly rejected real steps (Turing job 80194).
    for real in ("Natalie Wood played Susan Walker.", "Naples", "Nonetheless, it was 1901.", "N/A-class",
                 "Unknown Pleasures", "None of the Above (film)"):
        assert not P.is_non_answer(real), real
    for empty in ("N/A", "n/a.", "none", "None.", "unknown", "Not found in the passages."):
        assert P.is_non_answer(empty), empty
    # Format slips seen from qwen3 on Turing (job 80031): no "Action:" prefix, or "Search: q".
    assert P.parse_react("Finish[The drone]") == ("", "finish", "The drone")
    assert P.parse_react("Thought: done\nFinish[car]") == ("done", "finish", "car")
    assert P.parse_react("Need details.\nAction: Search: drone incident") == ("Need details.", "search", "drone incident")
    assert P.parse_react("Thought: x\nAction: Finish: 1961") == ("x", "finish", "1961")
    assert P.parse_final("Answer: 1961") == "1961"
    assert P.parse_final("So the answer is: yes") == "yes"
    assert P.parse_query('Query: "Prince and Me director"') == "Prince and Me director"
    assert P.clean_answer("John F.") == "John F."


def test_ircot_interleaves_retrieval():
    llm = ScriptedLLM(["Kam Heskin played Paige Morgan in The Prince and Me.",
                       "So the answer is: Martha Coolidge"])
    r = FakeRetriever()
    run = IRCoT(llm, r).run(Q)
    assert run.final_answer == "Martha Coolidge" and not run.abstained
    assert run.stop_reason == "answered" and run.method == "ircot"
    assert [s.answer for s in run.steps] == ["Kam Heskin played Paige Morgan in The Prince and Me."]
    # First query is the question; the second is the reasoning sentence.
    assert [c["query"] for c in r.calls] == [Q["question"], run.steps[0].answer]
    assert run.retrieval_calls == 2 and all(c["tag"] == "q1" for c in r.calls)
    assert run.input_tokens > 0 and run.output_tokens > 0
    assert run.model_revisions == {"scripted": "scripted"}
    json.dumps(run.to_dict())  # serialisable


def test_react_steps_and_finish():
    llm = ScriptedLLM([
        "Thought: Which film has Kam Heskin as Paige Morgan?\nAction: Search[Kam Heskin Paige Morgan]",
        "Kam Heskin played Paige Morgan in The Prince and Me.",
        "Thought: Who directed The Prince and Me?\nAction: Search[The Prince and Me director]",
        "The Prince and Me was directed by Martha Coolidge.",
        "Thought: Done.\nAction: Finish[Martha Coolidge]",
    ])
    run = ReAct(llm, FakeRetriever()).run(Q)
    assert run.final_answer == "Martha Coolidge"
    assert [s.query for s in run.steps] == ["Kam Heskin Paige Morgan", "The Prince and Me director"]
    assert run.steps[0].subquestion == "Which film has Kam Heskin as Paige Morgan?"
    assert "d:c" in run.steps[1].passage_ids
    assert run.retrieval_calls == 2
    # The second proposal sees the first accepted step.
    assert "Kam Heskin played Paige Morgan" in llm.calls[2][1]["content"]


def test_verifier_repair_then_accept():
    verdicts = [Verdict("insufficient_evidence", "no director mentioned"), Verdict("supported")]
    seen = []

    def verify(question, history, candidate, passages):
        seen.append(candidate.query)
        return verdicts.pop(0)

    llm = ScriptedLLM([
        "Thought: Who directed it?\nAction: Search[Stanley Park]",
        "Not found in the passages.",
        "Query: The Prince and Me 2004 film director",       # rewrite
        "The Prince and Me was directed by Martha Coolidge.",  # regenerated answer
        "Thought: Done.\nAction: Finish[Martha Coolidge]",
    ])
    run = ReAct(llm, FakeRetriever(), verifier=verify).run(Q)
    assert run.method == "react+verify"
    assert seen == ["Stanley Park", "The Prince and Me 2004 film director"]
    assert [s.answer for s in run.steps] == ["The Prince and Me was directed by Martha Coolidge."]
    assert run.final_answer == "Martha Coolidge"
    assert [e["type"] for e in run.trace].count("repair") == 1


def test_verifier_abstains_after_one_repair():
    llm = ScriptedLLM(["Paige Morgan is a park.", "Query: park", "Paige Morgan is still a park."])
    run = IRCoT(llm, FakeRetriever(), verifier=lambda *a: {"status": "contradicted", "feedback": "wrong"}).run(Q)
    assert run.abstained and run.final_answer == "" and run.stop_reason == "unsupported_step"
    assert run.steps == []  # rejected steps never enter the history
    assert sum(e["type"] == "verdict" for e in run.trace) == 2


def test_max_hops_forces_final_answer():
    llm = ScriptedLLM(["Fact one.", "Fact two.", "Answer: Martha Coolidge"])
    run = IRCoT(llm, FakeRetriever(), max_hops=2).run(Q)
    assert len(run.steps) == 2 and run.stop_reason == "max_hops"
    assert run.final_answer == "Martha Coolidge"


def test_non_answer_counts_as_abstention():
    llm = ScriptedLLM(["Thought: x\nAction: Finish[Not found in the passages]"])
    run = ReAct(llm, FakeRetriever()).run(Q)
    assert run.abstained and run.final_answer == "" and run.stop_reason == "answered_non_answer"


def test_stop_strings_cut_output():
    llm = ScriptedLLM(["Kam Heskin played Paige Morgan in The Prince and Me.\nSo the answer is: wrong",
                       "So the answer is: Martha Coolidge"])
    run = IRCoT(llm, FakeRetriever()).run(Q)
    assert run.final_answer == "Martha Coolidge" and len(run.steps) == 1


def test_react_stops_after_two_misses_and_shows_passages():
    llm = ScriptedLLM([
        "Thought: find it\nAction: Search[Kam Heskin]",
        "Not found in the passages.",
        "Thought: try another part\nAction: Search[Stanley Park]",
        "Not found in the passages.",
        "Answer: unknown",
    ])
    run = ReAct(llm, FakeRetriever()).run(Q)
    assert run.stop_reason == "misses_non_answer" and run.abstained
    assert run.retrieval_calls == 2
    # The proposal after the first miss sees what that search returned.
    assert "The last search found nothing useful" in llm.calls[2][1]["content"]
    assert "Kam Heskin played Paige Morgan" in llm.calls[2][1]["content"]
    assert "found nothing" not in llm.calls[0][1]["content"]


def test_article_scope_and_top_k():
    r = FakeRetriever()
    IRCoT(ScriptedLLM(["So the answer is: x"]), r, restrict_to_oracle=True, top_k=3).run(Q)
    assert r.calls[0]["restrict_to"] == ["d:a", "d:c"] and r.calls[0]["top_k"] == 3


def test_gold_fields_never_reach_prompts():
    leaky = {**Q, "answer": "SECRET-GOLD", "hops": [{"answer": "SECRET-GOLD"}]}
    llm = ScriptedLLM(lambda m: "So the answer is: x" if "step by step" in m[0]["content"] else "Action: Finish[x]")
    for cls in (IRCoT, ReAct):
        cls(llm, FakeRetriever()).run(leaky)
    assert not any("SECRET-GOLD" in m["content"] for call in llm.calls for m in call)


def test_run_all_writes_and_resumes(tmp_path):
    out = tmp_path / "runs.jsonl"
    qs = [Q, {**Q, "qid": "q2"}]
    extra = {"dataset": "toy", "code_commit": "abc"}
    stats = run_all(ReAct(fake_llm(), FakeRetriever()), qs, out, extra)
    assert stats["ran"] == 2
    stats = run_all(ReAct(fake_llm(), FakeRetriever()), qs, out, extra)
    assert stats["ran"] == 0  # both already present
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["question_id"] for r in rows] == ["q1", "q2"]
    assert rows[0]["abstained"] and rows[0]["final_answer"] == "" and rows[0]["config"]["dataset"] == "toy"
    assert rows[0]["code_commit"] == "abc"


def test_with_real_bm25_index(tmp_path):
    """End to end against a tiny index built by the retrieval module."""
    pytest.importorskip("scipy")
    from retrieval.build import DEFAULTS, build_one
    from retrieval.retriever import Retriever
    docs = [{"doc_id": pid, "title": t, "text": x, "source": "t", "meta": {}} for pid, (t, x) in PASSAGES.items()]
    build_one("toy", docs, [], {}, tmp_path / "toy", {}, DEFAULTS)
    r = Retriever(tmp_path / "toy")
    llm = ScriptedLLM(["Kam Heskin played Paige Morgan in The Prince and Me.",
                       "So the answer is: Martha Coolidge"])
    run = IRCoT(llm, r).run(Q)
    assert run.final_answer == "Martha Coolidge"
    assert "d:c" in run.steps[0].passage_ids or "d:c" in run.trace[-2]["passage_ids"]


@pytest.mark.parametrize("capabilities,expect_think", [(["completion", "thinking"], False), (["completion"], None)])
def test_ollama_sends_think_only_to_thinking_models(monkeypatch, capabilities, expect_think):
    from baselines.llm import OllamaLLM
    sent = []

    def fake_post(self, path, body):
        sent.append((path, body))
        if path == "/api/show":
            return {"digest": "abc", "capabilities": capabilities}
        return {"message": {"content": "So the answer is: 4"}, "prompt_eval_count": 10, "eval_count": 3}

    monkeypatch.setattr(OllamaLLM, "_post", fake_post)
    llm = OllamaLLM("qwen3.8:27b-q8")
    out = llm.complete([{"role": "user", "content": "q"}], max_new_tokens=8)
    chat = sent[-1][1]
    assert chat.get("think") == expect_think and ("think" in chat) == (expect_think is not None)
    assert out.text == "So the answer is: 4" and llm.revision == "abc"


def test_ollama_retries_server_errors_but_not_client_errors(monkeypatch):
    import io
    import urllib.error
    import urllib.request
    from baselines.llm import OllamaLLM
    replies = []

    def fake_urlopen(req, timeout=None):
        r = replies.pop(0)
        if isinstance(r, int):
            raise urllib.error.HTTPError(req.full_url, r, "err", {}, io.BytesIO(b""))
        return io.BytesIO(json.dumps(r).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    replies[:] = [500, {"digest": "abc"}, 503, 500,
                  {"message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1}]
    llm = OllamaLLM("m", retry_waits=(0, 0, 0))
    waits = []
    llm._sleep = waits.append
    assert llm.complete([{"role": "user", "content": "q"}]).text == "ok"
    assert waits == [0, 0] and not replies
    replies[:] = [500, 500, 500, 500]
    with pytest.raises(urllib.error.HTTPError):
        llm.complete([{"role": "user", "content": "q"}])
    replies[:] = [400, {"message": {"content": "never"}}]
    with pytest.raises(urllib.error.HTTPError):
        llm.complete([{"role": "user", "content": "q"}])
    assert len(replies) == 1


@pytest.mark.parametrize("raw, expected", [
    ("January 3, 1867", "1867-01-03"),
    ("27 June 1945", "1945-06-27"),
    ("9th October, 1901", "1901-10-09"),
    ("02 September 2023, 05:32", "2023-09-02 05:32"),
    ("September 2, 2023 at 4:32 PM", "2023-09-02 16:32"),
    ("42,636", "42636"),
    ("3+1+1+1+8+6+7 = 27", "27"),
    ("01100111", "1100111"),
    ("0", "0"),
    ("1867-01-03", "1867-01-03"),
    ("suspect in August 17", "suspect in August 17"),
    ("40 rifles", "40 rifles"),
    ("9,7", "9,7"),
    ("Theresa May", "Theresa May"),
])
def test_normalize_answer(raw, expected):
    assert P.normalize_answer(raw) == expected


def test_finish_normalizes_and_logs_raw_answer():
    run = IRCoT(ScriptedLLM(["So the answer is: January 3, 1867"]), FakeRetriever()).run(Q)
    assert run.final_answer == "1867-01-03"
    assert {"type": "normalize_answer", "raw": "January 3, 1867", "normalized": "1867-01-03"} in run.trace


def test_verified_react_keeps_unrepaired_non_answers_as_misses():
    """A hop that finds nothing is repaired, but a second miss does not abstain the whole run."""
    llm = ScriptedLLM([
        "Thought: find it\nAction: Search[Stanley Park]",
        "Not found in the passages.",
        "Query: Stanley Park designer",
        "Not found in the passages.",                       # still a miss after the repair
        "Thought: try the film\nAction: Search[The Prince and Me]",
        "The Prince and Me was directed by Martha Coolidge.",
        "Thought: done\nAction: Finish[Martha Coolidge]",
    ])

    def verify(question, history, candidate, passages):
        if P.is_non_answer(candidate.answer):
            return Verdict("insufficient_evidence", "Find a passage that answers this hop.")
        return Verdict("supported")

    run = ReAct(llm, FakeRetriever(), verifier=verify).run(Q)
    assert not run.abstained and run.final_answer == "Martha Coolidge"
    assert [s.answer for s in run.steps] == ["Not found in the passages.",
                                             "The Prince and Me was directed by Martha Coolidge."]
    assert [e["type"] for e in run.trace].count("repair") == 1
    assert [e["type"] for e in run.trace].count("unverified_miss") == 1


def test_verified_react_still_abstains_on_rejected_claims():
    llm = ScriptedLLM(["Thought: x\nAction: Search[Stanley Park]", "Stanley Park is a film.",
                       "Query: Stanley Park", "Stanley Park is still a film."])
    run = ReAct(llm, FakeRetriever(), verifier=lambda *a: Verdict("contradicted", "wrong")).run(Q)
    assert run.abstained and run.stop_reason == "unsupported_step" and run.steps == []


def test_verified_react_max_misses_matches_unverified():
    script = ["Thought: a\nAction: Search[Kam Heskin]", "Not found in the passages.", "Query: q1",
              "Not found in the passages.", "Thought: b\nAction: Search[Stanley Park]",
              "Not found in the passages.", "Query: q2", "Not found in the passages.", "Answer: unknown"]
    verify = lambda *a: Verdict("insufficient_evidence", "find it")  # noqa: E731
    run = ReAct(ScriptedLLM(script), FakeRetriever(), verifier=verify).run(Q)
    assert run.stop_reason == "misses_non_answer" and len(run.steps) == 2


def test_per_question_retriever():
    """MPR passes a function question -> retriever, since every user has their own index."""
    users = {"u0": FakeRetriever(), "u1": FakeRetriever()}
    controller = IRCoT(ScriptedLLM(["So the answer is: x"] * 2), lambda q: users[q["corpus"]])
    controller.run({**Q, "corpus": "u1"})
    assert not users["u0"].calls and len(users["u1"].calls) == 1


def test_mpr_runner_end_to_end(tmp_path):
    """baselines.run --dataset mpr: each question searches only its own user's index."""
    pytest.importorskip("scipy")
    from retrieval.build import DEFAULTS, build_one
    from retrieval.prepare import prepare_mpr
    from baselines.run import main

    root = tmp_path / "indexes"
    for user, fact in [(0, "Karen gives the Carousel toy."), (1, "Bob works at Orion Labs.")]:
        raw = tmp_path / f"question_answer_{user}.json"
        raw.write_text(json.dumps({
            "message": {"MG000000": fact},
            "qa": {"3": {"RC000000#03": {"question": f"Question for user {user}?", "answer": "2",
                                         "message": ["MG000000"], "fold_tag": 0}},
                   "2": {"RC000000#02": {"question": "Other hop count?", "answer": "1",
                                         "message": ["MG000000"], "fold_tag": 0}}},
        }))
        build_one(f"mpr_u{user}", *prepare_mpr(raw, user), root / f"mpr_u{user}", {}, DEFAULTS)
    out = tmp_path / "runs.jsonl"
    main(["--dataset", "mpr", "--method", "ircot", "--index-root", str(root), "--out", str(out),
          "--split", "dev", "--hops", "3", "--fake-llm", "--config", ""])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted(r["question_id"] for r in rows) == ["mpr:u0:RC000000#03", "mpr:u1:RC000000#03"]
    for row in rows:
        user = row["question_id"].split(":")[1]
        searched = [pid for e in row["trace"] if e["type"] == "retrieve" for pid in e["passage_ids"]]
        assert searched and all(pid.startswith(f"mpr:{user}:") for pid in searched)
        assert set(row["config"]["index_version"]) == {"mpr_u0", "mpr_u1"}
        assert row["config"]["hops"] == [3]


def test_first_sentence_splits_after_a_year():
    # Qwen4 (job 80471) wrote "... died on 17 January 1240. To determine the day ..." as one step.
    assert P.first_sentence("She died on 17 January 1240. To determine the day, I count.") == \
        "She died on 17 January 1240."
    assert P.first_sentence("It cost 3.5 million in 1998.") == "It cost 3.5 million in 1998."
    assert P.first_sentence("Route 66 is long.") == "Route 66 is long."


def test_react_asks_for_the_action_when_the_thought_was_cut_off():
    llm = ScriptedLLM([
        "Thought: I need the film where Kam Heskin plays Paige Morgan, then its director, then",
        "Action: Search[Kam Heskin Paige Morgan]",
        "Kam Heskin played Paige Morgan in The Prince and Me.",
        "Thought: Done.\nAction: Finish[The Prince and Me]",
    ])
    run = ReAct(llm, FakeRetriever()).run(Q)
    assert run.steps[0].query == "Kam Heskin Paige Morgan"
    assert run.final_answer == "The Prince and Me"
    assert llm.calls[1][-1]["content"] == P.ACTION_ONLY
    assert {"type": "action_retry", "action": "search"} in run.trace


def test_retrieval_matched_control_repairs_every_hop_without_a_verifier():
    llm = ScriptedLLM([
        "Thought: Which film?\nAction: Search[Kam Heskin]",
        "Kam Heskin played Paige Morgan in The Prince and Me.",
        "Query: Kam Heskin Paige Morgan film",
        "Kam Heskin played Paige Morgan in The Prince and Me, a 2004 film.",
        "Thought: Done.\nAction: Finish[The Prince and Me]",
    ])
    r = FakeRetriever()
    run = ReAct(llm, r, repair_all=True).run(Q)
    assert run.method == "react+rewrite"
    assert run.retrieval_calls == 2  # one search plus the control's extra one
    assert run.steps[0].answer.endswith("a 2004 film.")
    assert run.config["max_repairs_per_hop"] == 1
    assert run.to_dict()["repair_count"] == 1
    assert not any(e["type"] == "verdict" for e in run.trace)
    with pytest.raises(ValueError):
        ReAct(llm, r, verifier=lambda *a: Verdict("supported"), repair_all=True)


def test_control_keeps_a_found_answer_when_the_extra_search_finds_nothing():
    llm = ScriptedLLM([
        "Thought: Which film?\nAction: Search[Kam Heskin]",
        "Kam Heskin played Paige Morgan in The Prince and Me.",
        "Query: Paige Morgan actress film",
        "Not found in the passages.",
        "Thought: Done.\nAction: Finish[The Prince and Me]",
    ])
    run = ReAct(llm, FakeRetriever(), repair_all=True).run(Q)
    assert run.steps[0].answer == "Kam Heskin played Paige Morgan in The Prince and Me."
    assert any(e["type"] == "control_kept_original" for e in run.trace)
    assert run.final_answer == "The Prince and Me"


def test_runs_list_the_verifier_even_when_it_was_never_called():
    class Named:
        name, resolved_revision = "gemma-test", "abc123"

        def __call__(self, *a):
            return Verdict("supported")

    run = IRCoT(ScriptedLLM(["So the answer is: Martha Coolidge"]), FakeRetriever(), verifier=Named()).run(Q)
    assert run.model_revisions["gemma-test"] == "abc123"


def test_cli_overrides_and_control(tmp_path, monkeypatch):
    import baselines.run as R

    seen = {}
    monkeypatch.setattr(R, "run_all", lambda controller, qs, out, extra: seen.update(c=controller) or {})
    root = tmp_path / "idx"
    pytest.importorskip("scipy")
    from retrieval.build import DEFAULTS, build_one
    build_one("morehopqa", [{"doc_id": "d:a", "title": "Kam Heskin", "text": PASSAGES["d:a"][1],
                             "source": "morehopqa", "meta": {}}],
              [{"qid": "q1", "question": Q["question"], "dataset": "morehopqa", "split": None}],
              {}, root / "morehopqa", {}, DEFAULTS)
    R.main(["--dataset", "morehopqa", "--method", "react", "--index-root", str(root), "--out",
            str(tmp_path / "o.jsonl"), "--fake-llm", "--control", "--top-k", "10", "--max-hops", "8",
            "--max-misses", "3"])
    c = seen["c"]
    assert (c.top_k, c.max_hops, c.max_misses, c.label) == (10, 8, 3, "react+rewrite")
    with pytest.raises(SystemExit):
        R.main(["--dataset", "morehopqa", "--method", "react", "--index-root", str(root), "--out",
                str(tmp_path / "o.jsonl"), "--fake-llm", "--control", "--verifier", "gemma"])


def test_ollama_digest_must_match_the_pinned_one():
    from types import SimpleNamespace
    from baselines.run import check_ollama_digest
    cfg = {"ollama_digests": {"qwen4:x": "abc"}}
    assert check_ollama_digest(SimpleNamespace(name="qwen4:x", revision="abc"), cfg) is None
    assert "config pins abc" in check_ollama_digest(SimpleNamespace(name="qwen4:x", revision="zzz"), cfg)
    assert check_ollama_digest(SimpleNamespace(name="other", revision="zzz"), cfg) is None
    assert check_ollama_digest(SimpleNamespace(name="qwen4:x", revision="zzz"), {}) is None


def test_verifier_can_run_on_ollama(monkeypatch):
    from baselines.llm import OllamaLLM
    from baselines.run import load_verifier
    calls = []

    def fake_post(self, path, body):
        calls.append((self.name, path))
        if path == "/api/show":
            return {"digest": "g26", "capabilities": ["completion"]}
        return {"message": {"content": '{"status": "supported", "feedback": ""}'},
                "prompt_eval_count": 50, "eval_count": 9}

    monkeypatch.setattr(OllamaLLM, "_post", fake_post)
    cfg = {"verifier": "gemma4:26b", "verifier_backend": "ollama", "ollama_digests": {"gemma4:26b": "g26"}}
    v = load_verifier("gemma", cfg, "http://x:1")
    verdict = v("q", [], Step("", "q", "Night Harbor was directed by Elena Marsh.", ["p1"]),
                [{"passage_id": "p1", "text": "Night Harbor (2004) was directed by Elena Marsh."}])
    assert verdict.supported and verdict.checked_by == "model" and verdict.input_tokens == 50
    assert v.resolved_revision == "g26" and ("gemma4:26b", "/api/chat") in calls
    with pytest.raises(SystemExit):
        load_verifier("gemma", {**cfg, "ollama_digests": {"gemma4:26b": "other"}}, "http://x:1")


def test_reasoning_verifier_settings_reach_ollama(monkeypatch):
    from baselines.llm import OllamaLLM
    from baselines.run import load_verifier
    sent = []

    def fake_post(self, path, body):
        sent.append(body)
        if path == "/api/show":
            return {"digest": "oss", "capabilities": ["completion", "thinking"]}
        return {"message": {"content": '{"status": "supported", "feedback": ""}', "thinking": "..."},
                "prompt_eval_count": 40, "eval_count": 300}

    monkeypatch.setattr(OllamaLLM, "_post", fake_post)
    v = load_verifier("gemma", {"verifier": "gpt-oss:20b", "verifier_backend": "ollama", "verifier_think": "low",
                                "verifier_max_new_tokens": 1024}, "http://x:1")
    assert v.max_new_tokens == 1024
    verdict = v("q", [], Step("", "q", "Night Harbor was directed by Elena Marsh.", ["p1"]),
                [{"passage_id": "p1", "text": "Night Harbor was directed by Elena Marsh."}])
    assert verdict.supported and verdict.output_tokens == 300
    assert sent[-1]["think"] == "low" and sent[-1]["options"]["num_predict"] == 1024


def test_eval_config_pins_both_ollama_models():
    from pathlib import Path

    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "eval_mpr.yaml").read_text())
    assert cfg["verifier_backend"] == "ollama" and cfg["top_k"] == 10
    assert set(cfg["ollama_digests"]) == {"qwen4:35b-a3b-q4_K_M", cfg["verifier"]}
