"""Code checks for calculation claims; every claim here is a step Gemma mis-judged in job 80476."""
import json

import pytest

from baselines import ScriptedLLM, Step
from verification import GemmaVerifier
from verification.calc import check_claim

PASSAGES = [{"passage_id": "p1", "text": "Ringo Starr married Barbara Bach.", "retrieval_score": 1}]


@pytest.mark.parametrize("claim", [
    'The lowercase letter "g" has an ASCII code of 103.',
    'The ASCII code of the lowercase letter "s" is 115.',
    "10 months before November 3, 1867 is January 3, 1867.",  # Gemma: "is January 24, 1867"
    "5 days after 26 February 1765 is 3 March 1765.",
    "The date 7 years before 27 June 1839 is 27 June 1832.",
    'Ringo Starr\'s first name "Ringo" has 5 letters.',
    'Mable Nelson\'s last name "Nelson" has 6 letters.',
    "The product of the digits of 2000 is 2 × 0 × 0 × 0 = 0.",
    "The difference is 4 - 2 = 2.",
    'The reverse of "Harold" is "dlorah."',
    "There are 10 days between 1 March 2020 and 11 March 2020.",
    "65 in binary is 1000001.",
    "Adding 61 days to May 20, 2023 gives July 20, 2023.",  # MPR pilot: Gemma said July 21
    "Subtracting 182 days from 2024-05-15 gives 2023-11-15.",
    "150 + 99982 = 100132 kg.",  # MPR pilot: Gemma said contradicted
    "200,000 - 199,900 = 100 USD.",
])
def test_correct_calculations_need_no_passage(claim):
    result = check_claim(claim)
    assert result.facts and not result.errors and result.rest == ""


@pytest.mark.parametrize(("claim", "fix"), [
    ('The reverse order of the letters in "Harold" is "Dlarah."', '"dloraH"'),
    # Qwen wrote g's code for the r: a real error that Gemma only called "insufficient".
    ('Gabriel-Elzéar Taschereau\'s first name in lowercase is "gabriel", and its binary code is '
     "1100111 1100001 1100010 1100111 1101001 1100101 1101100.", "1110010"),
    ('The lowercase letter "g" has an ASCII code of 104.', "103"),
    ("10 days after 25 February 2024 is 7 March 2024.", "6 March 2024"),  # leap year
    ("12 × 12 = 124.", "144"),
    ('"Nelson" has 7 letters.', "6 letters"),
    # MPR pilot: "from" after "Subtracting" goes backwards (the first version checked 13 November 2024).
    ("Subtracting 182 days from 2024-05-15 gives 2023-11-14.", "182 days before 15 May 2024 is 15 November 2023."),
])
def test_wrong_calculations_are_contradicted_with_the_right_value(claim, fix):
    result = check_claim(claim)
    assert result.errors and fix in " ".join(result.errors)


def test_world_facts_around_a_calculation_still_go_to_gemma():
    claim = ("Kalanipauahi's niece was Bernice Pauahi Bishop, who was married to Charles Kana'ina Bishop, "
             'so the husband\'s first name is "Charles" (7 letters).')
    result = check_claim(claim)
    assert result.facts == ['"Charles" has 7 letters.'] and "niece" in result.rest


@pytest.mark.parametrize("claim", [
    "Ringo Starr married Barbara Bach.",
    "Duchess Marie Gabrielle was born on 02/14/1975.",
    "Hancock County, Indiana is in the Eastern Time Zone (UTC-5).",
])
def test_claims_without_a_calculation_are_left_alone(claim):
    result = check_claim(claim)
    assert not result.facts and not result.errors and result.rest == claim


def test_verifier_skips_gemma_for_a_pure_calculation():
    backend = ScriptedLLM([])  # any Gemma call would fail
    v = GemmaVerifier(backend=backend)("q", [], Step("", "q", 'Ringo Starr\'s first name "Ringo" has 5 letters.', ["p1"]), PASSAGES)
    assert v.supported and v.checked_by == "code" and backend.calls == []


def test_verifier_rejects_a_wrong_calculation_in_code():
    backend = ScriptedLLM([])
    v = GemmaVerifier(backend=backend)("q", [], Step("", "q", '"Ringo" has 6 letters.', ["p1"]), PASSAGES)
    assert v.status == "contradicted" and "5 letters" in v.feedback and v.checked_by == "code"


def test_gemma_checks_the_rest_with_the_calculation_as_a_fact():
    backend = ScriptedLLM(['{"status":"supported","feedback":""}'])
    claim = 'Ringo Starr married Barbara Bach. "Barbara" has 7 letters.'
    v = GemmaVerifier(backend=backend)("q", [], Step("", "q", claim, ["p1"]), PASSAGES)
    prompt = json.loads(backend.calls[0][1]["content"])
    assert v.supported and v.checked_by == "model"
    assert prompt["claim"] == "Ringo Starr married Barbara Bach."
    assert prompt["established_facts"] == ['"Barbara" has 7 letters.']


def test_calculation_check_can_be_turned_off():
    backend = ScriptedLLM(['{"status":"insufficient_evidence","feedback":"No letter count."}'])
    v = GemmaVerifier(backend=backend, check_calculations=False)("q", [], Step("", "q", '"Ringo" has 5 letters.', ["p1"]), PASSAGES)
    assert v.status == "insufficient_evidence" and len(backend.calls) == 1
