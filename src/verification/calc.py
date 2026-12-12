"""Check the calculation parts of a claim in code, before Gemma sees it.

Gemma (E2B) rejects correct calculations even when told they need no passage: in the fixed Qwen4
pilot (job 80476) it rejected ASCII codes, binary, letter counts, string reversal, date offsets and
plain arithmetic ("The passages do not contain information about the ASCII code of 'g'"), and called
"10 months before November 3, 1867 is January 3, 1867" wrong. These are exact operations, so code
checks them instead.

check_claim splits a claim into sentences and runs the checkers on each one:
- a wrong calculation makes the claim contradicted, with the correct value as feedback;
- a sentence that is only a calculation (plus the name it was taken from) is done;
- everything else is left for Gemma, with the checked results passed along as established facts.
Only patterns that parse without ambiguity are checked; anything else falls through to Gemma.
"""
from __future__ import annotations

import ast
import calendar
import operator
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

Q_OPEN, Q_CLOSE = "\"'‘“", "\"'’”"
# A quote mark right after a letter is an apostrophe ("Starr's"), not an opening quote.
QUOTED = rf"(?<!\w)[{Q_OPEN}]([^{Q_CLOSE}]+?)[.,!?]?[{Q_CLOSE}](?!\w)"
QCHAR = rf"(?<!\w)[{Q_OPEN}](\S)[{Q_CLOSE}]"
NUM = r"-?\d[\d,]*(?:\.\d+)?"
BITS = r"[01]{4,}(?:[ ,]+[01]{4,})*"


@dataclass
class Check:
    span: tuple[int, int]
    ok: bool
    fact: str  # the correct statement, used as feedback or as an established fact


@dataclass
class CalcResult:
    errors: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)   # calculations that were checked and correct
    rest: str = ""                                    # sentences still needing Gemma


# --- individual checkers: each yields Checks for one sentence ----------------------------------

def _ascii(s: str):
    pats = [
        rf"ASCII (?:code|value) (?:of|for) (?:the )?(?:\w+ ){{0,3}}{QCHAR},? (?:is|=) (\d+)",
        rf"{QCHAR},?[^.]{{0,40}}?(?:has|with) (?:an |the )?ASCII (?:code|value)(?: of)? (\d+)",
        rf"{QCHAR}[^.]{{0,20}}?\bASCII (?:code|value) (?:is )?(\d+)",
    ]
    seen = set()
    for pat in pats:
        for m in re.finditer(pat, s):
            if m.start() in seen:
                continue
            seen.add(m.start())
            ch, n = m.group(1), int(m.group(2))
            yield Check(m.span(), ord(ch) == n, f'The ASCII code of "{ch}" is {ord(ch)}.')


def _binary(s: str):
    for m in re.finditer(rf"{QUOTED}[^.]{{0,60}}?\bbinary(?: code| representation)?(?: is| of)?:? ({BITS})", s):
        word, groups = m.group(1), re.split(r"[ ,]+", m.group(2))
        right = " ".join(format(ord(c), "b") for c in word)
        ok = len(groups) == len(word) and all(int(g, 2) == ord(c) for g, c in zip(groups, word))
        yield Check(m.span(), ok, f'"{word}" in binary (ASCII) is {right}.')
    for m in re.finditer(r"\b(\d+) in binary is ([01]+)\b|binary (?:representation|code) of (\d+) is ([01]+)\b", s):
        n, bits = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        yield Check(m.span(), int(bits, 2) == int(n), f"{n} in binary is {int(n):b}.")


def _letter_count(s: str):
    pat = rf"{QUOTED},? (?:has|contains|is made up of|consists of|with|\()\s*(\d+) (unique |distinct )?letters"
    for m in re.finditer(pat, s):
        word, n, unique = m.group(1), int(m.group(2)), bool(m.group(3))
        letters = [c.lower() for c in word if c.isalpha()]
        right = len(set(letters)) if unique else len(letters)
        kind = "unique letters" if unique else "letters"
        yield Check(m.span(), right == n, f'"{word}" has {right} {kind}.')


def _reverse(s: str):
    pat = rf"\brevers(?:e|ed|al)(?: order)?(?: of)?(?: the letters in| the name| the word)? {QUOTED},? (?:is|gives|=) {QUOTED}"
    for m in re.finditer(pat, s, re.I):
        word, claimed = m.group(1), m.group(2)
        right = word[::-1]
        yield Check(m.span(), claimed.lower() == right.lower(), f'"{word}" reversed is "{right}".')


def _letter_position(s: str):
    for m in re.finditer(rf"{QCHAR} is the (\d+)(?:st|nd|rd|th) letter of the (?:English )?alphabet", s):
        ch, n = m.group(1), int(m.group(2))
        if ch.isalpha() and ch.isascii():
            right = ord(ch.lower()) - 96
            yield Check(m.span(), right == n, f'"{ch}" is letter {right} of the alphabet.')


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand)
    raise ValueError("unsupported expression")


UNIT = (r"(?:%|(?:kg|g|lbs?|tons?|km|m|cm|mm|meters?|metres?|miles?|USD|dollars?|euros?|EUR|days?|hours?|minutes?|"
        r"seconds?|weeks?|months?|years?|words?|pages?|people|persons?|rooms?|seats?|units?|items?|"
        r"points?|horsepower|hp|kWh|liters?|L|ml)\b)")


def _arith(s: str):
    num = r"\d[\d,]*(?:\.\d+)?"
    # MPR answers carry units ("= 100132 kg"); a unit after the result is part of the calculation.
    pat = rf"\(?{num}(?:\s*[-+×x*/÷−–]\s*\(?{num}\)?)+\)?\s*=\s*({NUM})(?:\s*{UNIT})?"
    for m in re.finditer(pat, s):
        expr = m.group(0).rsplit("=", 1)[0]  # the unit, if any, is after "="
        if "/" in expr and re.search(r"\d/\d+/\d", expr):  # a date like 02/14/1975
            continue
        py = (expr.replace(",", "").replace("×", "*").replace("x", "*").replace("÷", "/")
              .replace("−", "-").replace("–", "-"))
        try:
            value = _eval(ast.parse(py.strip(), mode="eval").body)
        except (SyntaxError, ValueError, ZeroDivisionError):
            continue
        claimed = float(m.group(1).replace(",", ""))
        shown = f"{value:g}" if isinstance(value, float) and value != int(value) else str(int(value))
        yield Check(m.span(), abs(value - claimed) < 1e-6, f"{expr.strip()} = {shown}.")


MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
_MONTH = "|".join(sorted((m for m in MONTHS), key=len, reverse=True))
DATE = (rf"(?:\d{{1,2}} (?:{_MONTH})\.?,? \d{{1,4}}"
        rf"|(?:{_MONTH})\.? \d{{1,2}},? \d{{1,4}}"
        rf"|\d{{4}}-\d{{2}}-\d{{2}})")


def _date(text: str) -> date | None:
    t = text.replace(",", "").replace(".", "").strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t):
            return date.fromisoformat(t)
        parts = t.split()
        if parts[0].isdigit():
            d, mo, y = int(parts[0]), MONTHS[parts[1].lower()], int(parts[2])
        else:
            mo, d, y = MONTHS[parts[0].lower()], int(parts[1]), int(parts[2])
        return date(y, mo, d)
    except (KeyError, ValueError, IndexError):
        return None


def _shift(d: date, n: int, unit: str) -> date | None:
    try:
        if unit.startswith("day"):
            return d + timedelta(days=n)
        if unit.startswith("week"):
            return d + timedelta(weeks=n)
        months = n * 12 if unit.startswith("year") else n
        y, m = divmod(d.month - 1 + months, 12)
        y += d.year
        return date(y, m + 1, min(d.day, calendar.monthrange(y, m + 1)[1]))
    except (ValueError, OverflowError):
        return None


def _fmt(d: date) -> str:
    return f"{d.day} {calendar.month_name[d.month]} {d.year}"


def _offset(m, start_text: str, claimed_text: str, n_text: str, unit: str, back: bool):
    start, claimed = _date(start_text), _date(claimed_text)
    n = int(n_text.replace(",", ""))
    right = _shift(start, -n if back else n, unit.lower()) if start else None
    if start and claimed and right:
        word = "before" if back else "after"
        yield Check(m.span(), right == claimed, f"{n_text} {unit} {word} {_fmt(start)} is {_fmt(right)}.")


_GIVES = r"(?:is|was|falls on|gives|giving|yields|results in|=)"


def _dates(s: str):
    # "N days after/before/from D is D" ("from" = after); "Subtracting N days from D" is handled below.
    pat = rf"\b(\d[\d,]*) (days?|weeks?|months?|years?) (after|before|from) ({DATE}),? {_GIVES} ({DATE})"
    for m in re.finditer(pat, s, re.I):
        if re.search(r"\b(?:add\w*|plus|subtract\w*|minus)\s*$", s[:m.start()], re.I):
            continue
        yield from _offset(m, m.group(4), m.group(5), m.group(1), m.group(2), m.group(3).lower() == "before")
    # "Adding N days to D gives D" / "Subtracting N days from D gives D"
    pat = rf"\b(add\w*|plus|subtract\w*|minus) (\d[\d,]*) (days?|weeks?|months?|years?) (?:to|from) ({DATE}),? {_GIVES} ({DATE})"
    for m in re.finditer(pat, s, re.I):
        back = m.group(1).lower().startswith(("subtract", "minus"))
        yield from _offset(m, m.group(4), m.group(5), m.group(2), m.group(3), back)
    between = [
        rf"\b(?:there are |there were )?(\d[\d,]*) days (?:between|from) ({DATE}) (?:and|to|until) ({DATE})",
        rf"\b(?:between|from) ({DATE}) (?:and|to|until) ({DATE}),? (?:there (?:are|were) |is |are |was )?(\d[\d,]*) days",
    ]
    for i, pat in enumerate(between):
        for m in re.finditer(pat, s, re.I):
            g = m.groups()
            n, a, b = (g[0], g[1], g[2]) if i == 0 else (g[2], g[0], g[1])
            da, db = _date(a), _date(b)
            if da and db:
                right = abs((db - da).days)
                yield Check(m.span(), right == int(n.replace(",", "")),
                            f"There are {right} days between {_fmt(da)} and {_fmt(db)}.")


CHECKERS = (_ascii, _binary, _letter_count, _reverse, _letter_position, _arith, _dates)


# --- claim level --------------------------------------------------------------------------------

_FILLER = set("""a an the so and which its it is are was has have had with of in on to that this
these those order letter letters character characters lowercase uppercase capital code value word
name string result therefore thus then giving gives give equals equal total sum product difference
first last middle full given family surname number digits digit when written converted as each
letter's ascii binary representation reversed reverse counting count unique distinct alphabet
alphabetical between from after before days months years weeks there were date""".split())

_NAME_PART = re.compile(
    r"((?:[A-Z][\w\-'’.]*\s+)*[A-Z][\w\-'’.]*?)['’]s? (?:first|last|middle|full|given|family|sur) ?name")


def _sentences(claim: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“‘])|(?<=[.!?][\"'”’])\s+(?=[A-Z0-9\"'“‘])", claim.strip())
    return [p for p in parts if p.strip()]


def _only_calculation(sentence: str, checks: list[Check]) -> bool:
    """True when nothing is left once the checked spans, quotes, filler and the source name are removed.

    "Ringo Starr's first name "Ringo" has 5 letters." is only a calculation: "Ringo" is part of the
    name it came from. "X's niece was Y, so the husband's first name "Charles" has 7 letters." is not.
    """
    rest = sentence
    for c in sorted(checks, key=lambda c: c.span[0], reverse=True):
        rest = rest[:c.span[0]] + " " + rest[c.span[1]:]
    quoted = [q.lower() for q in re.findall(QUOTED, sentence)]
    allowed = set()
    for m in _NAME_PART.finditer(rest):
        name = m.group(1)
        if any(q in name.lower() or name.lower() in q for q in quoted) or not quoted:
            allowed.update(w.lower() for w in re.findall(r"[\w\-]+", name))
    for q in quoted:
        allowed.update(re.findall(r"[\w\-]+", q))
    words = re.findall(r"[^\W\d_][\w\-]*", re.sub(r"['’]s\b", "", rest).lower())
    return all(w in _FILLER or w in allowed or w.rstrip("s") in allowed for w in words)


def check_claim(claim: str) -> CalcResult:
    result, rest = CalcResult(), []
    for sentence in _sentences(claim):
        checks = [c for check in CHECKERS for c in check(sentence)]
        result.errors += [c.fact for c in checks if not c.ok]
        result.facts += [c.fact for c in checks if c.ok]
        if not checks or not _only_calculation(sentence, checks):
            rest.append(sentence)
    result.rest = " ".join(rest)
    return result
