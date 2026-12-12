"""Prompts and output parsers for the IRCoT and ReAct controllers.

The worked examples are written by hand and are not taken from MoreHopQA or MEQA,
so no evaluation question or answer leaks into the prompts. Tune prompts on dev questions only.

Every builder returns chat messages: [{"role": "system", ...}, {"role": "user", ...}].
"""
from __future__ import annotations

import re

from .types import Passage, Step

ANSWER_RULES = ("The final answer must be short: an entity, a number, a date, a word, or yes/no. "
                "If the answer appears in the passages, copy its exact words. Do not explain it. "
                "Write a full date as YYYY-MM-DD, and a date with a time as YYYY-MM-DD HH:MM (24-hour). "
                "Write numbers as plain digits without thousands separators. For a calculation, "
                "give only the result, not the working.")

# MEQA-style questions chain events ("what was seized after the raid?"). Without this rule the model
# answered about the most salient event instead of the one the question points to (Turing job 80035).
EVENT_RULE = ("If the question links events (after, before, because of, led to, when), first find the "
              "event it names, then the event related to it in that way, and answer about that second event.")


def format_passages(passages: list[Passage], max_chars: int = 1200) -> str:
    if not passages:
        return "(no passages)"
    lines = []
    for i, p in enumerate(passages, 1):
        title = p.get("title") or p.get("document_id", "")
        text = p["text"] if len(p["text"]) <= max_chars else p["text"][:max_chars] + " ..."
        lines.append(f"[{i}] {title}: {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------- IRCoT

IRCOT_SYSTEM = f"""You answer multi-hop questions by reasoning step by step over Wikipedia-style passages.
Each time, write only the NEXT single sentence of reasoning. State one fact from the passages, or one
calculation from facts already stated. When you can answer the question, write instead:
So the answer is: <answer>
{ANSWER_RULES} {EVENT_RULE}

Example
Question: In what year was the director of the film "Night Harbor" born?
Reasoning so far:
Night Harbor was directed by Elena Marsh.
Next sentence: Elena Marsh was born in 1961.
(and on the next turn)
Next sentence: So the answer is: 1961

Example
Question: What was seized after police raided the warehouse?
Reasoning so far:
Police raided a warehouse on Dock Street on Monday.
Next sentence: After the raid, officers seized 40 rifles from the warehouse.
(and on the next turn)
Next sentence: So the answer is: 40 rifles"""


def ircot_messages(question: str, history: list[Step], passages: list[Passage],
                   max_chars: int = 1200) -> list[dict]:
    so_far = "\n".join(s.answer for s in history) or "(none yet)"
    user = (f"Passages:\n{format_passages(passages, max_chars)}\n\n"
            f"Question: {question}\nReasoning so far:\n{so_far}\nNext sentence:")
    return [{"role": "system", "content": IRCOT_SYSTEM}, {"role": "user", "content": user}]


_FINAL = re.compile(r"so the (?:final )?answer is\s*[:\-]?\s*(.*)", re.IGNORECASE | re.DOTALL)


def parse_ircot(text: str) -> tuple[str, str | None]:
    """Return (sentence, final_answer). final_answer is None unless the model concluded."""
    # Only the first line counts: IRCoT takes one sentence per retrieval, even if the model wrote more.
    text = text.strip().removeprefix("Next sentence:").strip().split("\n")[0].strip()
    m = _FINAL.search(text)
    if m:
        # A fact and the conclusion on one line still ends the run; an empty answer (cut off) does not.
        return "", (clean_answer(m.group(1)) or None)
    return first_sentence(text), None


# ---------------------------------------------------------------- ReAct

REACT_SYSTEM = f"""You answer multi-hop questions by searching a passage collection one hop at a time.
Each turn, write one Thought saying what you need to find next, then one Action:
  Search[<short search query>]   to look something up
  Finish[<answer>]               when the steps so far answer the question
Keep the Thought to one sentence. Use Finish only when the answer follows from the steps so far.
{ANSWER_RULES} {EVENT_RULE}
If a search found nothing, search for a different part of the question instead of rephrasing the same search.

Example
Question: In what year was the director of the film "Night Harbor" born?
Steps so far: (none yet)
Thought: I need to find who directed Night Harbor.
Action: Search[Night Harbor film director]
(after the step "Night Harbor was directed by Elena Marsh")
Thought: I need Elena Marsh's year of birth.
Action: Search[Elena Marsh born]
(after the step "Elena Marsh was born in 1961")
Thought: The director was born in 1961.
Action: Finish[1961]

Example
Question: What was seized after police raided the warehouse?
Thought: I need to find the raid on the warehouse.
Action: Search[police raided warehouse]
(after the step "Police raided a warehouse on Dock Street on Monday")
Thought: I need what was seized after that raid.
Action: Search[seized after the warehouse raid]
(after the step "After the raid, officers seized 40 rifles from the warehouse")
Thought: The raid was followed by the seizure of 40 rifles.
Action: Finish[40 rifles]"""

# The Qwen4 pilot (job 80469) answered "Not found" on 66 hops, 59 of them with the right passage
# retrieved: the sub-question is the model's Thought, often broad ("find information about X and
# her mother"), and a strict "answer it or say not found" rule made it give up.
REACT_ANSWER_SYSTEM = """State the fact from the passages that best answers the sub-question, in one short
sentence, for example "Night Harbor was directed by Elena Marsh." If the sub-question asks for several
things, state the one the passages give. Use only the passages. Reply exactly "Not found in the
passages." only if no passage says anything about what the sub-question asks."""

ACTION_ONLY = "Now write only the Action line: Action: Search[<query>] or Action: Finish[<answer>]"


def format_history(history: list[Step]) -> str:
    if not history:
        return "(none yet)"
    return "\n".join(f"{i}. Thought: {s.subquestion}\n   Search: {s.query}\n   Found: {s.answer}"
                     for i, s in enumerate(history, 1))


def react_propose_messages(question: str, history: list[Step], last_passages: list[Passage] | None = None,
                           max_chars: int = 1200) -> list[dict]:
    """last_passages: shown after a search that found nothing, so the model can see what the
    collection does contain and change direction instead of rephrasing the same search."""
    seen = ""
    if last_passages:
        seen = f"The last search found nothing useful. It returned:\n{format_passages(last_passages, max_chars)}\n\n"
    user = f"{seen}Question: {question}\nSteps so far:\n{format_history(history)}\nThought:"
    return [{"role": "system", "content": REACT_SYSTEM}, {"role": "user", "content": user}]


def react_answer_messages(question: str, history: list[Step], subquestion: str,
                          passages: list[Passage], max_chars: int = 1200) -> list[dict]:
    user = (f"Passages:\n{format_passages(passages, max_chars)}\n\n"
            f"Main question (for context): {question}\nSteps so far:\n{format_history(history)}\n"
            f"Sub-question: {subquestion}\nAnswer:")
    return [{"role": "system", "content": REACT_ANSWER_SYSTEM}, {"role": "user", "content": user}]


# The model does not always follow the format exactly. Accepted forms (case-insensitive):
#   Action: Search[q]   Search[q]   Action: Search: q   (same for Finish)
_ACTION_BRACKET = re.compile(r"(?:Action\s*:\s*)?\b(Search|Finish)\s*\[(.*?)\]", re.IGNORECASE | re.DOTALL)
_ACTION_COLON = re.compile(r"Action\s*:\s*(Search|Finish)\s*:\s*(.+)", re.IGNORECASE)


def parse_react(text: str) -> tuple[str, str, str]:
    """Return (thought, action, argument); action is "search", "finish" or "invalid"."""
    text = text.strip()
    m = _ACTION_BRACKET.search(text) or _ACTION_COLON.search(text)
    thought = text[:m.start()] if m else text.split("\n")[0]
    thought = re.sub(r"^\s*Thought\s*:\s*", "", thought.strip(), flags=re.IGNORECASE).strip()
    if not m:
        return thought, "invalid", ""
    action, arg = m.group(1).lower(), m.group(2).strip().split("\n")[0].strip()
    if action == "finish":
        arg = clean_answer(arg)
    return thought, action, arg


def parse_step_answer(text: str) -> str:
    return first_sentence(text.strip().removeprefix("Answer:").strip())


# ---------------------------------------------------------------- shared

FINAL_SYSTEM = f"""Give the final answer to the question from the reasoning steps.
Reply in the form: Answer: <answer>
{ANSWER_RULES}"""


def final_answer_messages(question: str, history: list[Step]) -> list[dict]:
    steps = "\n".join(f"- {s.answer}" for s in history) or "(no steps)"
    user = f"Question: {question}\nReasoning steps:\n{steps}\nAnswer:"
    return [{"role": "system", "content": FINAL_SYSTEM}, {"role": "user", "content": user}]


def parse_final(text: str) -> str:
    text = text.strip()
    m = _FINAL.search(text)
    if m:
        return clean_answer(m.group(1))
    return clean_answer(re.sub(r"^Answer\s*:\s*", "", text, flags=re.IGNORECASE))


REWRITE_SYSTEM = """A reasoning step was rejected because the retrieved passages did not support it.
Write a better search query to find the missing evidence. Reply in the form: Query: <query>"""


def rewrite_messages(question: str, history: list[Step], candidate: Step, feedback: str) -> list[dict]:
    user = (f"Question: {question}\nAccepted steps:\n{format_history(history)}\n"
            f"Rejected step: {candidate.answer}\nPrevious query: {candidate.query}\n"
            f"Verifier feedback: {feedback or '(none)'}\nQuery:")
    return [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": user}]


def parse_query(text: str) -> str:
    line = text.strip().split("\n")[0]
    return re.sub(r"^Query\s*:\s*", "", line, flags=re.IGNORECASE).strip().strip('"')


# Phrases that say no answer was found. Short words ("unknown", "none", "n/a") count only as the whole
# answer, so titles like "Unknown Pleasures" or names like "Natalie" are not mistaken for them
# (a prefix match without word boundaries rejected real steps in Turing job 80194).
_NON_ANSWER_PHRASE = re.compile(
    r"^(not (found|mentioned|stated|specified|given|provided)|no (answer|information)|"
    r"not enough information|insufficient (information|evidence)|cannot be determined|"
    r"(the )?(passages|context) do(es)? not)\b", re.IGNORECASE)
_NON_ANSWER_WORD = re.compile(r"^(unknown|none|n/?a)[.!]?$", re.IGNORECASE)


def is_non_answer(answer: str) -> bool:
    """True for answers that say the model could not find one (counted as abstentions)."""
    a = answer.strip()
    return bool(_NON_ANSWER_PHRASE.match(a) or _NON_ANSWER_WORD.match(a))


def first_sentence(text: str) -> str:
    """The first line, cut after its first sentence end (but not inside numbers like 3.5 or initials)."""
    line = text.strip().split("\n")[0].strip()
    # A period after a digit ends a sentence only before a capital letter, so "died in 1240. To
    # determine ..." splits (Qwen4 job 80471) but "3.5" and "No. 5 is" do not.
    m = re.search(r"(?<!\b[A-Z])(?<!\d)[.!?](?=\s|$)|(?<=\d)\.(?=\s+[A-Z])", line)
    return line[:m.end()].strip() if m else line


def clean_answer(text: str) -> str:
    ans = text.strip().split("\n")[0].strip()
    ans = re.sub(r"^\*+|\*+$", "", ans).strip()
    if ans.endswith(".") and not re.search(r"\b[A-Z]\.$", ans):
        ans = ans[:-1]
    return ans.strip().strip('"').strip()


# ---------------------------------------------------------------- answer format

_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                         "august", "september", "october", "november", "december"], 1)}
_MONTH = r"(january|february|march|april|may|june|july|august|september|october|november|december)"
_TIME = r"(?:,?\s*(?:at\s+)?(\d{1,2}):(\d{2})\s*([ap]\.?m\.?)?)?"
_DATE_DMY = re.compile(rf"^(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MONTH},?\s+(\d{{4}}){_TIME}$", re.IGNORECASE)
_DATE_MDY = re.compile(rf"^{_MONTH}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}}){_TIME}$", re.IGNORECASE)
_RESULT = re.compile(r"^[^=]*[\d)]\s*[-+*/x×^()\d\s.]*=\s*([^=]+)$")
_THOUSANDS = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")


def _iso(day: str, month: str, year: str, hour: str | None, minute: str | None, ampm: str | None) -> str:
    out = f"{int(year):04d}-{_MONTHS[month.lower()]:02d}-{int(day):02d}"
    if hour is None:
        return out
    h = int(hour)
    if ampm:
        h = h % 12 + (12 if ampm.lower().startswith("p") else 0)
    return f"{out} {h:02d}:{minute}"


def normalize_answer(answer: str) -> str:
    """Put a final answer into the canonical form the datasets use.

    MoreHopQA golds are ISO dates (1867-01-03, 2023-09-02 16:32) and plain digits (43064, 1100111),
    but the model often wrote "January 3, 1867", "42,636", "3+1+8 = 12" or "01100111", which scored
    as wrong in the Qwen3.8 pilot (13 of 50 IRCoT answers). Only whole-answer patterns are rewritten,
    so free-text answers (MEQA spans such as "suspect in August 17") are left alone.
    """
    a = answer.strip()
    m = _RESULT.match(a)  # "3+1+1+8 = 13" -> "13"
    if m:
        a = m.group(1).strip()
    m = _DATE_DMY.match(a)
    if m:
        return _iso(m[1], m[2], m[3], m[4], m[5], m[6])
    m = _DATE_MDY.match(a)
    if m:
        return _iso(m[2], m[1], m[3], m[4], m[5], m[6])
    if _THOUSANDS.match(a):
        return a.replace(",", "")
    if re.fullmatch(r"0+\d+", a):  # leading zeros, e.g. an 8-bit "01100111" for gold "1100111"
        return a.lstrip("0")
    return a

