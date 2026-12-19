#!/usr/bin/env python3
"""Accuracy eval of a running Qwen4 Splash server (one server configuration per run). Stdlib only; run with python3 -I.

    eval_qwen4_accuracy.py run --url http://127.0.0.1:8000 --out-root logs/qwen4/accuracy [options]
    eval_qwen4_accuracy.py compare RUN_DIRECTORY [RUN_DIRECTORY ...]     # side-by-side table of finished runs

Sections (scripts/eval-qwen4-accuracy.sh runs all three, ~12-20 min; the time budget skips what is left after 25 min):
  needle    three keyed codes at 10/50/90% depth of one haystack per context size (default 16K, 64K, 110K, 125K), each
            asked in its own request. The first request of a context prefills cold; the other two reuse that prefix
            (same cache_salt), which this configuration computed itself. Every other code is a distractor: an answer
            that lists a wrong vault's code fails.
  multihop  facts far apart in one ~110K haystack that must be chained (project -> machine -> rack -> power budget, at
            10/50/85% depth) or multiplied (engineers x devices, at 15/90%), with a decoy chain for another project.
  short     13 arithmetic/logic word problems with exact answers (final line "ANSWER: ...") and 10 small Python
            functions, checked by running them against fixed tests in a sandboxed subprocess (sandbox-exec: no network,
            writes only in a temporary directory; python -I -B; CPU and file-size limits; wall timeout).
  logits    (opt-in, ~3-4 min) each needle question as a 16-way choice through POST /v1/judgments: raw option logits
            from one prefill, no sampling, no reasoning (the endpoint reads logits; it generates nothing). Deterministic,
            so `compare` pairs configurations item by item (KL of the option distributions, logit margin change), which
            detects a KV-precision effect long before pass/fail does.

Fair comparison between configurations:
  - Prompts and planted values come from --seed (fixed default), so every configuration sees the same token sequence.
  - Cache reuse can't fake a result: each run and context group sends its own cache_salt (Splash 1.7.7 shares cached
    prompts, KV and states only within a salt), so a run never reads KV computed by an earlier run or another
    configuration. Each group's first request must report 0 cached tokens; the summary flags it otherwise.
    --prompt-nonce also puts a run nonce at the start of every prompt (then prompts differ between runs).
  - Reasoning effort stays at the model's default "high" (or xhigh); lower efforts are refused.
  - Sampling: "published" (default) leaves temperature/top_p/top_k to the server (Qwen4: 1.0 / 0.95 / 20, what agents
    get) with a fixed seed per item; "greedy" sends temperature 0. Outputs repeat run to run only when the server runs
    with --verify-rows all (SPLASH_EXTRA_ARGS="--verify-rows all"); under the default auto the same seed can differ.
Output: <out-root>/<timestamp>/results.jsonl (one record per item), summary.md, run.json, status-start/end.json,
replies/<item>.txt (reasoning + answer). The summary path is printed last.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import random
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from fractions import Fraction
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parents[2]
RELEASE_ROOT = STACK_ROOT / "splash" / "splash-1.7.7-release" / "splash-1.7.7-arm64-macos26"
# The haystack: the Python sources of the sha256-verified 1.7.7 release tarball, which never change (the source tree
# splash/splash-qwen4 carries uncommitted edits, so prompts built from it would drift between runs).
HAYSTACK_SOURCE_DIRECTORIES = ("server", "install")
DEFAULT_CHARACTERS_PER_TOKEN = 3.7          # measured on engine sources (scripts/bench-qwen4-splash.sh); recalibrated
ALLOWED_REASONING_EFFORTS = ("high", "xhigh")
SAMPLING_MODES = ("published", "greedy")
SECTIONS = ("needle", "multihop", "short", "logits")
DEFAULT_SECTIONS = ("needle", "multihop", "short")
# The logits section (opt-in) scores the needle question as a 16-way choice through POST /v1/judgments: one prefill,
# raw option logits, no sampling and no reasoning (the endpoint renders its prompt as effort none does; it reads
# logits, it generates nothing). Deterministic, so two configurations compare item by item (compare: KL, margins).
JUDGMENT_SYSTEM_PROMPT = (    # server/dialects/scoring.py DIRECT_SYSTEM, to count the judgment prompt's tokens
    "Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. Respond with only its "
    "uppercase letter, with no explanation or reasoning.")
JUDGMENT_LETTERS = "ABCDEFGHIJKLMNOP"
LOGIT_PROBE_OPTION_COUNT = 16
LONG_CONTEXT_MAX_TOKENS = 4096
SHORT_TASK_MAX_TOKENS = 8192
OUTPUT_MARGIN_TOKENS = 1024                  # kept free past prompt + max_tokens when a context is clamped
ESTIMATED_PREFILL_TOKENS_PER_SECOND = 1800   # cold prefill at 16-125K on this Mac (README 35): for the time budget
ESTIMATED_SECONDS_PER_QUESTION = 30
CONSECUTIVE_CONNECTION_ERRORS_TO_ABORT = 3
CODE_TEST_TIMEOUT_SECONDS = 20
SANDBOX_EXEC = "/usr/bin/sandbox-exec"


# =====================================================================================================================
# Task bank: short reasoning tasks (exact answers) and coding tasks (tests). Answers were brute-force checked
# (scripts/lib/test_eval_qwen4_accuracy.py recomputes every one of them).
# =====================================================================================================================

@dataclasses.dataclass(frozen=True)
class ReasoningTask:
    task_id: str
    question: str
    answer_kind: str      # integer | fraction | clock_time | letter_sequence | letter_set
    expected: str


@dataclasses.dataclass(frozen=True)
class CodingTask:
    task_id: str
    function_name: str
    signature: str
    specification: str
    test_cases: tuple     # ((argument, ...), expected) with JSON-compatible values; tuples compare as lists


REASONING_TASKS = (
    ReasoningTask("math-ages", "Five years ago, Ana was three times as old as Ben. In ten years, Ana will be twice as "
                  "old as Ben. How old is Ana now?", "integer", "50"),
    ReasoningTask("math-modpow", "What is the remainder when 7^2026 is divided by 13?", "integer", "4"),
    ReasoningTask("math-no-double-a", "How many strings of length 10 over the alphabet {A, B, C} contain no two "
                  "consecutive A's?", "integer", "24960"),
    ReasoningTask("math-day-count", "Counting both the first and the last day, how many days are there from "
                  "14 February 2024 through 3 May 2024?", "integer", "80"),
    ReasoningTask("logic-knights", "On an island, knights always tell the truth and knaves always lie. Three "
                  "islanders speak. A says: \"B is a knave.\" B says: \"Exactly one of A and C is a knight.\" C says: "
                  "\"B and C are of the same kind.\" Which of A, B and C are knights? Give the letters of the knights in "
                  "alphabetical order separated by commas, or NONE.", "letter_set", "B,C"),
    ReasoningTask("math-tank-clock", "Pipe A fills a tank in 6 hours and pipe B fills it in 4 hours; drain C empties a "
                  "full tank in 12 hours. The tank is empty when A and B are opened at 12:00. Drain C is opened at "
                  "13:00 while A and B keep running. At what time is the tank full? Answer in 24-hour HH:MM.",
                  "clock_time", "14:45"),
    ReasoningTask("math-divisor-sum", "What is the sum of all positive divisors of 360?", "integer", "1170"),
    ReasoningTask("math-dice-fraction", "Two fair six-sided dice are rolled. What is the probability that the product "
                  "of the two numbers is a multiple of 6? Give a reduced fraction.", "fraction", "5/12"),
    ReasoningTask("math-recurrence", "A sequence has a1 = 2 and a(n+1) = 3*a(n) - 1 for n >= 1. What is a8?",
                  "integer", "3281"),
    ReasoningTask("logic-race-order", "Five runners P, Q, R, S and T finish a race with no ties. P finished ahead of "
                  "Q. Q finished ahead of R. T finished immediately after R. S finished neither first nor last, and "
                  "S finished behind Q. Give the finishing order from first to last as five letters, for example "
                  "ABCDE.", "letter_sequence", "PQSRT"),
    ReasoningTask("math-train-catchup", "A freight train leaves a station at 09:40 and travels at a constant 84 km/h. "
                  "An express leaves the same station at 10:10 on a parallel track in the same direction at a "
                  "constant 105 km/h. At what time does the express draw level with the freight train? Answer in "
                  "24-hour HH:MM.", "clock_time", "12:10"),
    ReasoningTask("math-three-bits", "How many integers from 1 to 1000 inclusive have exactly three 1s in their binary "
                  "representation?", "integer", "120"),
    ReasoningTask("math-remainders", "What is the smallest positive integer that leaves remainder 2 when divided by 3, "
                  "remainder 3 when divided by 5, and remainder 4 when divided by 7?", "integer", "53"),
)

CODING_TASKS = (
    CodingTask("code-run-length", "run_length_encode", "run_length_encode(text: str) -> str",
               "Return the run-length encoding of text: each maximal run of one repeated character becomes the "
               "character followed by the run length in decimal (for example \"aaabcc\" -> \"a3b1c2\"). Characters "
               "are case-sensitive and any character (including spaces) can repeat. The empty string encodes to \"\".",
               ((("aaabccdddd",), "a3b1c2d4"), (("",), ""), (("a",), "a1"), (("abc",), "a1b1c1"),
                (("zzzzzzzzzzzz",), "z12"), (("aaAA",), "a2A2"), (("  x",), " 2x1"), (("aabaa",), "a2b1a2"))),
    CodingTask("code-merge-intervals", "merge_intervals", "merge_intervals(intervals: list) -> list",
               "intervals is a list of [start, end] integer pairs with start <= end, in any order. Merge every pair of "
               "intervals that overlap or touch (they share at least one point: [1, 4] and [4, 5] merge) and return "
               "the merged intervals as a list of [start, end] lists sorted by start.",
               ((([[1, 3], [2, 6], [8, 10], [15, 18]],), [[1, 6], [8, 10], [15, 18]]),
                (([[1, 4], [4, 5]],), [[1, 5]]), (([[5, 7], [1, 2]],), [[1, 2], [5, 7]]), (([],), []),
                (([[1, 10], [2, 3], [4, 5]],), [[1, 10]]), (([[3, 3]],), [[3, 3]]),
                (([[1, 2], [3, 4]],), [[1, 2], [3, 4]]))),
    CodingTask("code-balanced-brackets", "is_balanced", "is_balanced(text: str) -> bool",
               "Return True if the brackets (), [] and {} in text are balanced and properly nested, else False. All "
               "other characters are ignored. The empty string is balanced.",
               ((("([]{})",), True), (("([)]",), False), (("",), True), (("a(b)c",), True), (("((",), False),
                (("}{",), False), (("{[()()]}",), True), (("(]",), False))),
    CodingTask("code-roman", "roman_to_int", "roman_to_int(numeral: str) -> int",
               "Convert a valid upper-case Roman numeral (1 to 3999, standard subtractive notation such as IV, IX, XL, "
               "XC, CD, CM) to an integer.",
               ((("III",), 3), (("IV",), 4), (("IX",), 9), (("LVIII",), 58), (("MCMXCIV",), 1994),
                (("MMXXVI",), 2026), (("CDXLIV",), 444), (("MMMCMXCIX",), 3999))),
    CodingTask("code-nth-prime", "nth_prime", "nth_prime(n: int) -> int",
               "Return the n-th prime number, 1-indexed (nth_prime(1) == 2). n is at most 10000 and the function must "
               "answer within a second.",
               (((1,), 2), ((2,), 3), ((6,), 13), ((100,), 541), ((1000,), 7919), ((10000,), 104729))),
    CodingTask("code-lcs", "lcs_length", "lcs_length(first: str, second: str) -> int",
               "Return the length of the longest common subsequence of the two strings (not necessarily contiguous). "
               "Strings are at most 400 characters long.",
               ((("ABCBDAB", "BDCABA"), 4), (("", "abc"), 0), (("abc", "abc"), 3), (("abc", "def"), 0),
                (("AGGTAB", "GXTXAYB"), 4), (("a" * 300, "a" * 200), 200))),
    CodingTask("code-spiral", "spiral_order", "spiral_order(matrix: list) -> list",
               "matrix is a rectangular list of rows (possibly empty). Return its elements in clockwise spiral order "
               "starting at the top-left corner, as a flat list.",
               ((([[1, 2, 3], [4, 5, 6], [7, 8, 9]],), [1, 2, 3, 6, 9, 8, 7, 4, 5]),
                (([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],), [1, 2, 3, 4, 8, 12, 11, 10, 9, 5, 6, 7]),
                (([],), []), (([[1]],), [1]), (([[1], [2], [3]],), [1, 2, 3]),
                (([[1, 2], [3, 4], [5, 6]],), [1, 2, 4, 6, 5, 3]))),
    CodingTask("code-rpn", "eval_rpn", "eval_rpn(tokens: list) -> int",
               "Evaluate an arithmetic expression in reverse Polish notation. tokens is a list of strings: integers "
               "(possibly negative, such as \"-11\") and the operators + - * /. Division truncates toward zero "
               "(7 / -2 == -3). The expression is valid and never divides by zero.",
               (((["2", "1", "+", "3", "*"],), 9), ((["4", "13", "5", "/", "+"],), 6),
                ((["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"],), 22),
                ((["7", "-2", "/"],), -3), ((["-7", "2", "/"],), -3), ((["5"],), 5))),
    CodingTask("code-top-words", "top_k_words", "top_k_words(text: str, k: int) -> list",
               "Words are maximal runs of ASCII letters (a-z, A-Z), compared case-insensitively and reported in lower "
               "case. Return the k most frequent words as (word, count) tuples, sorted by count descending and then "
               "alphabetically; return fewer if there are fewer distinct words.",
               ((("the cat and the hat", 2), [["the", 2], ["and", 1]]), (("A a B b b", 2), [["b", 3], ["a", 2]]),
                (("", 3), []), (("x-ray x ray", 5), [["ray", 2], ["x", 2]]),
                (("Don't stop, don't!", 3), [["don", 2], ["t", 2], ["stop", 1]]))),
    CodingTask("code-topo-order", "topo_order", "topo_order(node_count: int, edges: list) -> list",
               "Nodes are 0 .. node_count-1. edges is a list of [u, v] pairs meaning u must come before v. Return the "
               "lexicographically smallest topological order as a list of node numbers, or [] if the edges contain a "
               "cycle.",
               (((4, [[0, 1], [0, 2], [1, 3], [2, 3]]), [0, 1, 2, 3]), ((3, []), [0, 1, 2]),
                ((3, [[2, 1], [1, 0]]), [2, 1, 0]), ((2, [[0, 1], [1, 0]]), []),
                ((5, [[3, 0], [4, 0], [1, 2]]), [1, 2, 3, 4, 0]), ((1, []), [0]))),
)

REASONING_SYSTEM_PROMPT = "You are a careful assistant. Solve the problem and answer exactly what is asked."
REASONING_ANSWER_INSTRUCTION = "Give your final answer on the last line, in the form `ANSWER: <answer>`."
CODING_SYSTEM_PROMPT = "You are an expert Python programmer."
LONG_CONTEXT_SYSTEM_PROMPT = ("You are a coding agent. The user opened files for you as tool reads. Answer questions "
                              "about them precisely and briefly.")


def coding_prompt(task):
    return (f"Write a Python 3 function with this exact signature:\n\n    def {task.signature}\n\n{task.specification}\n\n"
            "Use only the standard library. Reply with one ```python code block that contains the function and any "
            "imports or helpers it needs, and nothing that runs on import (no tests, no prints, no input()).")


def reasoning_prompt(task):
    return f"{task.question}\n\n{REASONING_ANSWER_INSTRUCTION}"


# =====================================================================================================================
# Answer checkers
# =====================================================================================================================

ANSWER_LINE = re.compile(r"ANSWER\s*[:：]\s*(.+)", re.IGNORECASE)
BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def extract_final_answer(text):
    """The value of the last 'ANSWER: ...' line, else of the last \\boxed{...}, else None."""
    matches = ANSWER_LINE.findall(text or "")
    if matches:
        return matches[-1].strip()
    boxed = BOXED.findall(text or "")
    return boxed[-1].strip() if boxed else None


def clean_answer_value(value):
    value = value.strip().strip("`*_ ").strip()
    value = re.sub(r"^\$+|\$+$", "", value).strip()            # LaTeX math delimiters
    value = value.replace("\\dfrac", "\\frac")
    fraction = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", value)
    if fraction:
        value = f"{fraction.group(1)}/{fraction.group(2)}"
    return value.rstrip(".").strip()


def after_last_equals(value):
    """'a_8 = 3281' -> '3281': the value an answer line ends on when it states an equation."""
    return value.rsplit("=", 1)[-1] if "=" in value else value


def parse_integer(value):
    match = re.search(r"-?\d[\d,]*", after_last_equals(value))
    return int(match.group(0).replace(",", "").rstrip(",") or "0") if match else None


def parse_fraction(value):
    value = after_last_equals(value)
    match = re.search(r"(-?\d+)\s*/\s*(\d+)", value)
    if match and int(match.group(2)) != 0:
        return Fraction(int(match.group(1)), int(match.group(2)))
    decimal = re.search(r"-?\d+(?:\.\d+)?", value)
    return Fraction(decimal.group(0)) if decimal else None


def parse_clock_time(value):
    """'14:45', '2:45 pm', '2:45 PM' -> '14:45'; None if unreadable."""
    match = re.search(r"(\d{1,2})[:.h](\d{2})\s*([ap]\.?m\.?)?", value, re.IGNORECASE)
    if not match:
        return None
    hour, minute, meridiem = int(match.group(1)), int(match.group(2)), (match.group(3) or "").lower()
    if meridiem.startswith("p") and hour < 12:
        hour += 12
    if meridiem.startswith("a") and hour == 12:
        hour = 0
    return f"{hour:02d}:{minute:02d}"


def parse_letter_set(value):
    if re.search(r"\bnone\b", value, re.IGNORECASE):
        return frozenset()
    return frozenset(re.findall(r"\b([A-Z])\b", value.upper()))


def check_reasoning_answer(task, content, reasoning):
    """(passed, detail, final answer found only in the reasoning)."""
    raw_answer = extract_final_answer(content)
    if raw_answer is None:
        in_reasoning = extract_final_answer(reasoning) is not None
        return False, "no ANSWER line in the answer" + (" (one is in the reasoning)" if in_reasoning else ""), in_reasoning
    value = clean_answer_value(raw_answer)
    kind, expected = task.answer_kind, task.expected
    if kind == "integer":
        got = parse_integer(value)
        passed = got == int(expected)
    elif kind == "fraction":
        got = parse_fraction(value)
        passed = got == Fraction(expected)
    elif kind == "clock_time":
        got = parse_clock_time(value)
        passed = got == expected
    elif kind == "letter_sequence":
        allowed = "".join(sorted(set(expected)))
        words = re.findall(rf"\b[{allowed}]{{{len(expected)}}}\b", value.upper())
        got = words[-1] if words else "".join(re.findall(rf"\b[{allowed}]\b", value.upper()))
        passed = got == expected
    elif kind == "letter_set":
        got = parse_letter_set(value)
        passed = got == frozenset(expected.split(",")) if expected else got == frozenset()
        got = ",".join(sorted(got)) or "NONE"
    else:
        raise ValueError(f"unknown answer kind {kind}")
    return passed, f"answer {raw_answer[:60]!r} -> {got}, expected {expected}", False


def normalized_text(text):
    return re.sub(r"\s+", " ", (text or "").lower())


def check_contains_code(expected_code, distractor_codes, content, reasoning):
    """A needle answer passes if it contains the expected code and none of the other codes planted beside it."""
    answer, expected = normalized_text(content), expected_code.lower()
    found = expected in answer
    distractors_named = [code for code in distractor_codes if code.lower() in answer]
    in_reasoning = (not found) and expected in normalized_text(reasoning)
    if found and not distractors_named:
        return True, "expected code in the answer", False
    if found:
        return False, f"also names distractor(s) {', '.join(distractors_named)}", False
    detail = f"expected {expected_code} not in the answer"
    if distractors_named:
        detail += f"; names distractor(s) {', '.join(distractors_named)}"
    return False, detail + ("; found in the reasoning" if in_reasoning else ""), in_reasoning


def numbers_in(text):
    return {int(number.replace(",", "")) for number in re.findall(r"(?<![\w.-])\d[\d,]*(?![\w])", text or "")
            if number.replace(",", "").isdigit()}


def check_number(expected_number, forbidden_numbers, content, reasoning):
    got = numbers_in(content)
    forbidden_named = sorted(set(forbidden_numbers) & got)
    in_reasoning = expected_number not in got and expected_number in numbers_in(reasoning)
    if expected_number in got and not forbidden_named:
        return True, f"{expected_number} in the answer", False
    detail = f"expected {expected_number}; answer numbers {sorted(got)[:8]}"
    if forbidden_named:
        detail += f"; decoy value(s) {forbidden_named}"
    return False, detail + ("; expected found in the reasoning" if in_reasoning else ""), in_reasoning


# =====================================================================================================================
# Coding tasks: code extraction and the sandboxed test runner
# =====================================================================================================================

FENCED_BLOCK = re.compile(r"```[ \t]*([A-Za-z0-9_+.-]*)[^\n]*\n(.*?)```", re.DOTALL)


def extract_python_function(content, function_name):
    """The source that defines function_name: the last fenced python block that has its def, else an unterminated
    fence (a cut reply), else bare code from the first import/def line. None if no definition is found."""
    definition = re.compile(rf"^\s*def\s+{re.escape(function_name)}\s*\(", re.MULTILINE)
    blocks = [body for language, body in FENCED_BLOCK.findall(content or "")
              if language.lower() in ("", "python", "py", "python3")]
    with_definition = [body for body in blocks if definition.search(body)]
    if with_definition:
        return with_definition[-1]
    unterminated = re.search(r"```[ \t]*(?:python3?|py)?[^\n]*\n(.*)\Z", content or "", re.DOTALL)
    if unterminated and definition.search(unterminated.group(1)):
        return unterminated.group(1)
    if definition.search(content or ""):
        start = re.search(r"^(?:from |import |def |class |@)", content, re.MULTILINE)
        return content[start.start():] if start else None
    return None


# Runs inside the sandbox: loads candidate.py with postponed annotations (so 3.10+ hints work on older Pythons), calls
# the function on each case and prints one JSON line. __name__ is not "__main__", so main blocks don't run.
TEST_RUNNER_SOURCE = r'''
import __future__, copy, json, math, resource, sys
payload = json.load(open("cases.json"))
# Hard limits too, so the candidate can't raise them: CPU seconds, 16 MiB per written file, no core dumps.
resource.setrlimit(resource.RLIMIT_CPU, (payload["cpu_seconds"], payload["cpu_seconds"] + 1))
resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
if payload.get("python_network_guard"):
    import socket
    def _network_disabled(*arguments, **keywords):
        raise PermissionError("network is disabled in the eval sandbox")
    socket.socket = _network_disabled
    socket.create_connection = _network_disabled
def normalize(value):
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items()}
    return value
def same(got, want):
    if isinstance(want, float) or isinstance(got, float):
        try:
            return math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-12)
        except TypeError:
            return False
    if isinstance(want, bool) or isinstance(got, bool):
        return type(got) is type(want) and got == want
    if isinstance(want, list) and isinstance(got, list):
        return len(got) == len(want) and all(same(a, b) for a, b in zip(got, want))
    return got == want
source = open("candidate.py").read()
namespace = {"__name__": "candidate"}
try:
    exec(compile(source, "candidate.py", "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True), namespace)
except BaseException as error:
    print(json.dumps({"load_error": f"{type(error).__name__}: {error}"[:300]}))
    sys.exit(0)
function = namespace.get(payload["function_name"])
if not callable(function):
    print(json.dumps({"load_error": "no function named " + payload["function_name"]}))
    sys.exit(0)
results = []
for case in payload["cases"]:
    arguments = copy.deepcopy(case["arguments"])
    try:
        got = normalize(function(*arguments))
        results.append({"passed": same(got, case["expected"]), "got": repr(got)[:160]})
    except BaseException as error:
        results.append({"passed": False, "got": f"{type(error).__name__}: {error}"[:160]})
print(json.dumps({"results": results}))
'''


def find_test_interpreter():
    """A modern Python for the candidate code: EVAL_TEST_PYTHON, else the newest python3.1x on PATH, else the release
    tarball's Python 3.13, else this interpreter."""
    candidates = [os.environ.get("EVAL_TEST_PYTHON")]
    candidates += [shutil.which(name) for name in ("python3.14", "python3.13", "python3.12", "python3.11", "python3.10")]
    candidates += [str(RELEASE_ROOT / "python" / "bin" / "python3"), sys.executable]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return sys.executable


def sandbox_profile(work_directory):
    """sandbox-exec profile: everything a plain process may do except networking and writes outside the work
    directory."""
    quoted = work_directory.replace("\\", "\\\\").replace('"', '\\"')
    return ("(version 1)(allow default)(deny network*)(deny file-write*)"
            f'(allow file-write* (subpath "{quoted}") (literal "/dev/null") (literal "/dev/dtracehelper"))')


def run_python_tests(source, function_name, test_cases, timeout_seconds=CODE_TEST_TIMEOUT_SECONDS, interpreter=None,
                     use_sandbox=None):
    """Run function_name from source against test_cases in a sandboxed subprocess. Returns a dict: passed (all
    cases), passed_count, total, detail, sandbox ("sandbox-exec" or "python guard")."""
    interpreter = interpreter or find_test_interpreter()
    use_sandbox = os.path.exists(SANDBOX_EXEC) if use_sandbox is None else use_sandbox
    work_directory = os.path.realpath(tempfile.mkdtemp(prefix="qwen4-eval-code-"))
    try:
        cases = [{"arguments": list(arguments), "expected": expected} for arguments, expected in test_cases]
        Path(work_directory, "candidate.py").write_text(source)
        Path(work_directory, "runner.py").write_text(TEST_RUNNER_SOURCE)
        Path(work_directory, "cases.json").write_text(json.dumps({
            "function_name": function_name, "cases": cases, "python_network_guard": not use_sandbox,
            "cpu_seconds": int(timeout_seconds) + 1}))
        command = [interpreter, "-I", "-B", "runner.py"]
        if use_sandbox:
            command = [SANDBOX_EXEC, "-p", sandbox_profile(work_directory)] + command
        environment = {"PATH": "/usr/bin:/bin", "HOME": work_directory, "TMPDIR": work_directory,
                       "LANG": "en_US.UTF-8"}
        process = subprocess.Popen(command, cwd=work_directory, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                process.kill()
            process.communicate()
            return {"passed": False, "passed_count": 0, "total": len(cases), "sandbox": _sandbox_name(use_sandbox),
                    "detail": f"timed out after {timeout_seconds} s"}
        last_line = (stdout.decode(errors="replace").strip().splitlines() or [""])[-1]
        try:
            report = json.loads(last_line)
        except ValueError:
            error_text = stderr.decode(errors="replace").strip().splitlines()
            return {"passed": False, "passed_count": 0, "total": len(cases), "sandbox": _sandbox_name(use_sandbox),
                    "detail": f"runner exited {process.returncode}: {(error_text or ['no output'])[-1][:200]}"}
        if "load_error" in report:
            return {"passed": False, "passed_count": 0, "total": len(cases), "sandbox": _sandbox_name(use_sandbox),
                    "detail": f"load error: {report['load_error']}"}
        results = report["results"]
        passed_count = sum(result["passed"] for result in results)
        detail = f"{passed_count}/{len(cases)} tests"
        failures = [(case, result) for case, result in zip(cases, results) if not result["passed"]]
        if failures:
            case, result = failures[0]
            arguments = ", ".join(repr(argument) for argument in case["arguments"])[:100]
            detail += f"; first failure {function_name}({arguments}) -> {result['got']}, want {case['expected']!r}"[:300]
        return {"passed": passed_count == len(cases), "passed_count": passed_count, "total": len(cases),
                "sandbox": _sandbox_name(use_sandbox), "detail": detail}
    finally:
        shutil.rmtree(work_directory, ignore_errors=True)


def _sandbox_name(use_sandbox):
    return "sandbox-exec" if use_sandbox else "python guard"


def check_coding_answer(task, content, reasoning, interpreter=None, use_sandbox=None):
    source = extract_python_function(content, task.function_name)
    if source is None:
        in_reasoning = extract_python_function(reasoning, task.function_name) is not None
        return (False, f"no definition of {task.function_name} in the answer" + (" (one is in the reasoning)"
                                                                                  if in_reasoning else ""), in_reasoning)
    outcome = run_python_tests(source, task.function_name, task.test_cases, interpreter=interpreter,
                               use_sandbox=use_sandbox)
    return outcome["passed"], outcome["detail"], False


# =====================================================================================================================
# Haystacks and planted facts
# =====================================================================================================================

def load_haystack_corpus(root=RELEASE_ROOT):
    """(relative name, text) of the release's Python sources, sorted by path."""
    files = []
    for directory in HAYSTACK_SOURCE_DIRECTORIES:
        for path in sorted((root / directory).rglob("*.py")):
            if "__pycache__" not in path.parts and path.is_file():
                files.append((path.relative_to(root).as_posix(), path.read_text(errors="replace")))
    if not files:
        raise SystemExit(f"error: no haystack sources under {root} ({', '.join(HAYSTACK_SOURCE_DIRECTORIES)})")
    return files


def build_haystack(corpus, character_budget, start_index):
    """File reads from corpus[start_index:], wrapping around, cut at a line end near character_budget."""
    parts, used, index = [], 0, start_index % len(corpus)
    while used < character_budget:
        name, text = corpus[index]
        part = f"=== read_file {name} ===\n{text.rstrip()}\n\n"
        parts.append(part)
        used += len(part)
        index = (index + 1) % len(corpus)
    joined = "".join(parts)[:character_budget]
    cut = joined.rfind("\n")
    return joined[:cut + 1] if cut > character_budget * 0.9 else joined


def plant_lines(haystack, depth_and_lines):
    """Insert each line at the first line end at or after depth * len(haystack). Returns the text and each line's
    relative position in the result (for the record)."""
    insertions = []
    for depth, line in depth_and_lines:
        target = int(len(haystack) * depth)
        newline = haystack.find("\n", target)
        insertions.append((newline + 1 if newline >= 0 else len(haystack), line))
    text, shift, positions = haystack, 0, []
    for offset, line in sorted(insertions):
        insert_at = offset + shift
        text = text[:insert_at] + line + "\n" + text[insert_at:]
        shift += len(line) + 1
        positions.append((line, insert_at))
    return text, {line: round(position / len(text), 3) for line, position in positions}


VAULT_NAMES = ("Brackenmoor", "Calderwick", "Dunmarrow", "Elsinhope", "Fallowmere", "Glenquarry", "Harrowgate",
               "Ivybridge", "Kestlewood", "Larchmont", "Mossgiel", "Northolme", "Oakhurst", "Pellingham", "Quarrendon",
               "Redmarley", "Saltcote", "Thornbury", "Upwaltham", "Wendlebury")
CODE_WORDS = ("amber", "falcon", "quartz", "lantern", "cobalt", "meadow", "violet", "harbor", "saffron", "glacier",
              "tundra", "orchid", "pewter", "russet", "sable", "topaz", "willow", "ember", "basalt", "coral")
PROJECT_NAMES = ("Heron", "Kestrel", "Osprey", "Plover", "Merlin", "Bittern", "Curlew", "Dunlin")
MACHINE_NAMES = ("tamarind", "quince", "mulberry", "sorrel", "medlar", "loquat", "damson", "kumquat")
OFFICE_NAMES = ("Ostrava", "Tampere", "Coimbra", "Gdansk", "Brno", "Aarhus", "Ljubljana", "Tartu")


def absent_from(haystack, values):
    lowered = haystack.lower()
    return all(value.lower() not in lowered for value in values)


def needle_plan(seed, context_tokens, depths, haystack):
    """Keyed codes for one needle context: [(depth, vault, code, line)], drawn until none occurs in the haystack."""
    for attempt in range(50):
        rng = random.Random(f"{seed}-needle-{context_tokens}-{attempt}")
        vaults = rng.sample(VAULT_NAMES, len(depths))
        words = rng.sample(CODE_WORDS, 2 * len(depths))
        codes = [f"{words[2 * i]}-{rng.randint(1000, 9999)}-{words[2 * i + 1]}" for i in range(len(depths))]
        if absent_from(haystack, vaults + codes):
            return [(depth, vault, code, f"# NOTE (vault registry): the access code for vault {vault} is {code}.")
                    for depth, vault, code in zip(depths, vaults, codes)]
    raise RuntimeError("could not draw needle values absent from the haystack")


def multihop_plan(seed, haystack):
    """Facts for the multi-hop context: a real chain and a decoy chain, and a staffing pair with a decoy office."""
    for attempt in range(50):
        rng = random.Random(f"{seed}-multihop-{attempt}")
        project, decoy_project = rng.sample(PROJECT_NAMES, 2)
        machine, decoy_machine = rng.sample(MACHINE_NAMES, 2)
        rack, decoy_rack = (f"R-{number}" for number in rng.sample(range(120, 900), 2))
        watts, decoy_watts = (50 * step for step in rng.sample(range(30, 97), 2))
        office, decoy_office = rng.sample(OFFICE_NAMES, 2)
        engineers, decoy_engineers = rng.sample(range(21, 89), 2)
        devices, decoy_devices = rng.sample(range(3, 10), 2)
        total = engineers * devices
        decoy_totals = {decoy_engineers * decoy_devices, engineers * decoy_devices, decoy_engineers * devices}
        factors = {engineers, devices, decoy_engineers, decoy_devices}
        # A decoy product that equals a factor would fail an answer that only shows its working ("37 x 4 = 148").
        if total in decoy_totals or decoy_totals & factors or total in factors:
            continue
        if not absent_from(haystack, [f"Project {project}", f"Project {decoy_project}", machine, decoy_machine, rack,
                                      decoy_rack, office, decoy_office]):
            continue
        inventory, ledger = "# NOTE (infrastructure inventory):", "# NOTE (staffing ledger):"
        facts = [
            (0.10, f"{inventory} the build server of Project {project} is the machine named {machine}."),
            (0.50, f"{inventory} the machine named {machine} is mounted in rack {rack}."),
            (0.85, f"{inventory} rack {rack} has a power budget of {watts} watts."),
            (0.30, f"{inventory} the build server of Project {decoy_project} is the machine named {decoy_machine}."),
            (0.62, f"{inventory} the machine named {decoy_machine} is mounted in rack {decoy_rack}."),
            (0.74, f"{inventory} rack {decoy_rack} has a power budget of {decoy_watts} watts."),
            (0.15, f"{ledger} the {office} office has {engineers} engineers."),
            (0.90, f"{ledger} every engineer at the {office} office was issued {devices} test devices."),
            (0.40, f"{ledger} the {decoy_office} office has {decoy_engineers} engineers."),
            (0.58, f"{ledger} every engineer at the {decoy_office} office was issued {decoy_devices} test devices."),
        ]
        preface = ("The files above contain NOTE comments from an infrastructure inventory and a staffing ledger. "
                   "Use them to answer. ")
        questions = [
            ("multihop-rack-2hop", f"{preface}In which rack is the build server of Project {project} mounted? Reply "
             "with the rack label only.", ("text", rack, [decoy_rack]), [0.10, 0.50]),
            ("multihop-power-3hop", f"{preface}What is the power budget, in watts, of the rack that holds the build "
             f"server of Project {project}? Reply with the number only.", ("number", watts, [decoy_watts]),
             [0.10, 0.50, 0.85]),
            ("multihop-devices-product", f"{preface}How many test devices were issued in total to the engineers of the "
             f"{office} office? Reply with the number only.", ("number", total, sorted(decoy_totals)), [0.15, 0.90]),
        ]
        return facts, questions
    raise RuntimeError("could not draw multi-hop values absent from the haystack")


# =====================================================================================================================
# Server client
# =====================================================================================================================

class ServerUnreachable(Exception):
    pass


class SplashClient:
    def __init__(self, url, request_timeout_seconds=1800):
        self.url = url.rstrip("/")
        self.request_timeout_seconds = request_timeout_seconds

    def get_json(self, path, timeout=15):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as response:
            return json.loads(response.read())

    def post_json(self, path, body, timeout=None):
        request = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout or self.request_timeout_seconds) as response:
            return json.loads(response.read())

    def count_tokens(self, model_id, messages, reasoning_effort):
        """The prompt's token count from /v1/chat/completions/count_tokens (no inference), or None."""
        try:
            reply = self.post_json("/v1/chat/completions/count_tokens",
                                   {"model": model_id, "messages": messages, "reasoning_effort": reasoning_effort},
                                   timeout=300)
            return int(reply["input_tokens"])
        except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError):
            return None

    def chat(self, body):
        """One non-streamed chat request -> a flat outcome dict (error set on failure)."""
        started = time.monotonic()
        try:
            reply = self.post_json("/v1/chat/completions", body)
        except urllib.error.HTTPError as error:
            return {"error": f"HTTP {error.code}: {error.read().decode(errors='replace')[:300]}",
                    "wall_seconds": round(time.monotonic() - started, 2)}
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as error:
            raise ServerUnreachable(f"{type(error).__name__}: {error}") from error
        wall_seconds = time.monotonic() - started
        choice = (reply.get("choices") or [{}])[0]
        content, reasoning = split_reply(choice.get("message") or {})
        usage, timings = reply.get("usage") or {}, reply.get("timings") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        prefill_seconds = (timings.get("prompt_ms") or 0) / 1000
        decode_seconds = (timings.get("predicted_ms") or 0) / 1000
        completion_tokens = usage.get("completion_tokens") or 0
        draft_proposed = timings.get("draft_n") or 0
        return {
            "content": content, "reasoning": reasoning, "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": prompt_details.get("cached_tokens", timings.get("cache_n")),
            "completion_tokens": completion_tokens, "reasoning_tokens": completion_details.get("reasoning_tokens"),
            "prefill_seconds": round(prefill_seconds, 2), "decode_seconds": round(decode_seconds, 2),
            "decode_tokens_per_second": round(completion_tokens / decode_seconds, 1) if decode_seconds else None,
            "draft_acceptance": round((timings.get("draft_n_accepted") or 0) / draft_proposed, 3) if draft_proposed
            else None,
            "wall_seconds": round(wall_seconds, 2),
        }


    def judgment(self, body):
        """One /v1/judgments row -> option probabilities and logits, or an error."""
        started = time.monotonic()
        try:
            reply = self.post_json("/v1/judgments", body)
        except urllib.error.HTTPError as error:
            return {"error": f"HTTP {error.code}: {error.read().decode(errors='replace')[:300]}",
                    "wall_seconds": round(time.monotonic() - started, 2)}
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as error:
            raise ServerUnreachable(f"{type(error).__name__}: {error}") from error
        return {"probabilities": reply["probabilities"], "option_logits": reply["option_logits"],
                "prompt_tokens": reply.get("input_tokens"), "prefill_seconds": reply.get("forward_seconds"),
                "wall_seconds": round(time.monotonic() - started, 2)}


def judgment_messages(row):
    """The chat messages /v1/judgments renders for a row (scoring.judgment_messages), for count_tokens."""
    payload = {"evidence": row["state"], "criterion": row["question"],
               "options": [{"letter": JUDGMENT_LETTERS[index], "description": option["description"]}
                           for index, option in enumerate(row["options"])]}
    return [{"role": "system", "content": JUDGMENT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def judgment_metrics(probabilities, logits, correct_index):
    """p(correct option), its logit margin over the best other option, and its rank (1 = chosen)."""
    others = [logit for index, logit in enumerate(logits) if index != correct_index]
    return {"p_correct": round(probabilities[correct_index], 6),
            "logit_margin": round(logits[correct_index] - max(others), 4),
            "rank": 1 + sum(logit > logits[correct_index] for logit in others)}


def split_reply(message):
    """(answer, reasoning) of a chat message; a reply whose reasoning was left in the content is split at </think>."""
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if not reasoning and "</think>" in content:
        reasoning, _, content = content.partition("</think>")
        reasoning = reasoning.replace("<think>", "", 1)
    return content.strip(), reasoning.strip()


# =====================================================================================================================
# Eval plan: groups of items that share a prompt prefix and a cache salt
# =====================================================================================================================

@dataclasses.dataclass
class EvalItem:
    item_id: str
    section: str
    messages: list                 # the whole request's messages
    max_tokens: int
    check: object                  # (content, reasoning) -> (passed, detail, retrieved_in_reasoning)
    expected: str
    metadata: dict = dataclasses.field(default_factory=dict)
    repeat: int = 1
    judgment_row: dict = None      # set for a logits item: the /v1/judgments row (id, state, question, options)


@dataclasses.dataclass
class EvalGroup:
    group_id: str
    section: str
    build: object                  # () -> list of EvalItem (builds the haystack; may call count_tokens)
    estimated_seconds: float
    planned_items: list            # [(item_id, metadata)], for the records of a skipped group


def item_seed(base_seed, item_id, repeat):
    digest = hashlib.sha256(f"{base_seed}:{item_id}:{repeat}".encode()).hexdigest()
    return int(digest[:15], 16)


# Without a count endpoint the haystack is sized at this many characters a token: below the 3.7 measured on engine
# sources, so an estimate errs short of the server's context rather than past it.
FALLBACK_CHARACTERS_PER_TOKEN = 3.3


def fit_haystack_to_tokens(build_messages, target_tokens, count_tokens):
    """Resize the haystack until the whole prompt counts between 98.5% and 100% of target_tokens (never over, so a
    context clamped to the server's limit stays within it). Returns (messages, counted tokens, or None when the server
    has no count endpoint and the size is an estimate)."""
    character_budget = int(target_tokens * DEFAULT_CHARACTERS_PER_TOKEN)
    messages = build_messages(character_budget)
    counted = count_tokens(messages)
    if counted is None:
        return build_messages(int(target_tokens * FALLBACK_CHARACTERS_PER_TOKEN)), None
    for _ in range(6):
        if target_tokens * 0.985 <= counted <= target_tokens:
            break
        character_budget = int(character_budget * target_tokens / counted * 0.995)
        messages = build_messages(character_budget)
        counted = count_tokens(messages)
        if counted is None:
            return build_messages(int(target_tokens * FALLBACK_CHARACTERS_PER_TOKEN)), None
    return messages, counted


class EvalPlan:
    def __init__(self, options, client, model_id, max_context_tokens):
        self.options = options
        self.client = client
        self.model_id = model_id
        self.max_context_tokens = max_context_tokens
        self.corpus = load_haystack_corpus(Path(options.haystack_root)) if options.haystack_root else \
            load_haystack_corpus()
        self.notes = []

    def system_message(self, text):
        nonce_line = f"Session {self.options.run_id}.\n" if self.options.prompt_nonce else ""
        return {"role": "system", "content": nonce_line + text}

    def clamp_context(self, target_tokens, max_tokens):
        limit = self.max_context_tokens - max_tokens - OUTPUT_MARGIN_TOKENS if self.max_context_tokens else None
        if limit and target_tokens > limit:
            self.notes.append(f"context {target_tokens:,} clamped to {limit:,} (server max context "
                              f"{self.max_context_tokens:,} - max_tokens {max_tokens} - margin)")
            return limit
        return target_tokens

    def count_tokens(self, messages):
        return self.client.count_tokens(self.model_id, messages, self.options.reasoning_effort)

    def groups(self):
        groups = []
        if "needle" in self.options.sections:
            for target in self.options.needle_contexts:
                groups.append(self.needle_group(target))
        if "multihop" in self.options.sections:
            groups.append(self.multihop_group(self.options.multihop_context))
        if "short" in self.options.sections:
            groups.append(self.short_group())
        if "logits" in self.options.sections:
            for target in self.options.logit_contexts:
                groups.append(self.logit_probe_group(target))
        return groups

    def logit_probe_group(self, requested_tokens):
        """Each planted vault's code as a 16-way choice (the 3 planted codes + 13 never planted), one /v1/judgments
        row per depth over the same evidence (its prefix is cached within the group's salt)."""
        options = self.options
        target = self.clamp_context(requested_tokens, 0)
        group_id = f"logits-{requested_tokens // 1000}K"
        start_index = random.Random(f"{options.seed}-start-logits-{requested_tokens}").randrange(len(self.corpus))
        planned = [f"{group_id}-depth{round(depth * 100)}" for depth in options.needle_depths]
        planned_items = [(item_id, {"context_tokens_target": requested_tokens, "depth": depth})
                         for item_id, depth in zip(planned, options.needle_depths)]

        def rows_for(planted, plan, decoys):
            rows = []
            for item_id, (depth, vault, code, _) in zip(planned, plan):
                choices = [planted_code for _, _, planted_code, _ in plan] + decoys
                random.Random(f"{options.seed}-options-{item_id}").shuffle(choices)
                rows.append((item_id, depth, vault, code, choices.index(code), {
                    "id": item_id, "state": planted,
                    "question": f"What is the access code for vault {vault}, as stated in a NOTE comment from the "
                                "vault registry in the evidence?",
                    "options": [{"id": f"option-{index}", "description": choice} for index, choice in enumerate(choices)]}))
            return rows

        def build():
            holder = {}

            def build_messages(character_budget):
                haystack = build_haystack(self.corpus, character_budget, start_index)
                plan = needle_plan(options.seed, f"logits-{requested_tokens}", options.needle_depths, haystack)
                rng = random.Random(f"{options.seed}-decoys-{requested_tokens}")
                planted_codes = {code for _, _, code, _ in plan}
                decoys = []
                while len(decoys) < LOGIT_PROBE_OPTION_COUNT - len(plan):
                    first, second = rng.sample(CODE_WORDS, 2)
                    decoy = f"{first}-{rng.randint(1000, 9999)}-{second}"
                    if decoy not in planted_codes and decoy not in decoys and decoy.lower() not in haystack.lower():
                        decoys.append(decoy)
                planted, positions = plant_lines(haystack, [(depth, line) for depth, _, _, line in plan])
                holder.update(rows=rows_for(planted, plan, decoys), positions=positions, plan=plan)
                return judgment_messages(holder["rows"][0][5])

            _, counted = fit_haystack_to_tokens(build_messages, target, self.count_tokens)
            items = []
            for (item_id, depth, vault, code, correct_index, row), (_, _, _, line) in zip(holder["rows"], holder["plan"]):
                items.append(EvalItem(
                    item_id, "logits", None, 0, None, code,
                    {"context_tokens_target": requested_tokens, "context_tokens_fitted": target,
                     "counted_prompt_tokens": counted, "depth": depth, "planted_at": holder["positions"][line],
                     "vault": vault, "correct_index": correct_index,
                     "option_codes": [option["description"] for option in row["options"]]},
                    judgment_row=row))
            return items

        return EvalGroup(group_id, "logits", build, target / ESTIMATED_PREFILL_TOKENS_PER_SECOND + 10, planned_items)

    def long_context_messages(self, haystack_text):
        return [self.system_message(LONG_CONTEXT_SYSTEM_PROMPT),
                {"role": "user", "content": "I opened these files for you:\n\n" + haystack_text}]

    def needle_group(self, requested_tokens):
        options = self.options
        target = self.clamp_context(requested_tokens, LONG_CONTEXT_MAX_TOKENS)
        group_id = f"needle-{requested_tokens // 1000}K"
        start_index = random.Random(f"{options.seed}-start-{requested_tokens}").randrange(len(self.corpus))
        planned = [f"{group_id}-depth{round(depth * 100)}" for depth in options.needle_depths]
        planned_items = [(item_id, {"context_tokens_target": requested_tokens, "depth": depth})
                         for item_id, depth in zip(planned, options.needle_depths)]

        def build():
            plan_holder = {}

            def build_messages(character_budget):
                haystack = build_haystack(self.corpus, character_budget, start_index)
                plan = needle_plan(options.seed, requested_tokens, options.needle_depths, haystack)
                planted, positions = plant_lines(haystack, [(depth, line) for depth, _, _, line in plan])
                plan_holder.update(plan=plan, positions=positions)
                prefix = self.long_context_messages(planted)
                return prefix + [{"role": "user", "content": needle_question(plan[0][1])}]

            messages, counted = fit_haystack_to_tokens(build_messages, target, self.count_tokens)
            prefix = messages[:-1]
            plan, positions = plan_holder["plan"], plan_holder["positions"]
            codes = [code for _, _, code, _ in plan]
            items = []
            for item_id, (depth, vault, code, line) in zip(planned, plan):
                distractors = [other for other in codes if other != code]
                items.append(EvalItem(
                    item_id, "needle", prefix + [{"role": "user", "content": needle_question(vault)}],
                    LONG_CONTEXT_MAX_TOKENS,
                    lambda content, reasoning, code=code, distractors=distractors:
                        check_contains_code(code, distractors, content, reasoning),
                    code, {"context_tokens_target": requested_tokens, "context_tokens_fitted": target,
                           "counted_prompt_tokens": counted, "depth": depth, "planted_at": positions[line],
                           "vault": vault}))
            return items

        return EvalGroup(group_id, "needle", build, target / ESTIMATED_PREFILL_TOKENS_PER_SECOND
                         + len(planned) * ESTIMATED_SECONDS_PER_QUESTION, planned_items)

    def multihop_group(self, requested_tokens):
        options = self.options
        target = self.clamp_context(requested_tokens, LONG_CONTEXT_MAX_TOKENS)
        group_id = f"multihop-{requested_tokens // 1000}K"
        start_index = random.Random(f"{options.seed}-start-multihop").randrange(len(self.corpus))
        planned_items = [("multihop-rack-2hop", {"fact_depths": [0.10, 0.50]}),
                         ("multihop-power-3hop", {"fact_depths": [0.10, 0.50, 0.85]}),
                         ("multihop-devices-product", {"fact_depths": [0.15, 0.90]})]

        def build():
            plan_holder = {}

            def build_messages(character_budget):
                haystack = build_haystack(self.corpus, character_budget, start_index)
                facts, questions = multihop_plan(options.seed, haystack)
                planted, positions = plant_lines(haystack, facts)
                plan_holder.update(questions=questions, positions=positions)
                return self.long_context_messages(planted) + [{"role": "user", "content": questions[0][1]}]

            messages, counted = fit_haystack_to_tokens(build_messages, target, self.count_tokens)
            prefix = messages[:-1]
            items = []
            for item_id, question, (answer_type, expected, forbidden), fact_depths in plan_holder["questions"]:
                if answer_type == "number":
                    check = (lambda content, reasoning, expected=expected, forbidden=forbidden:
                             check_number(expected, forbidden, content, reasoning))
                else:
                    check = (lambda content, reasoning, expected=expected, forbidden=forbidden:
                             check_contains_code(expected, forbidden, content, reasoning))
                items.append(EvalItem(item_id, "multihop", prefix + [{"role": "user", "content": question}],
                                      LONG_CONTEXT_MAX_TOKENS, check, str(expected),
                                      {"context_tokens_target": requested_tokens, "context_tokens_fitted": target,
                                       "counted_prompt_tokens": counted, "fact_depths": fact_depths}))
            return items

        return EvalGroup(group_id, "multihop", build, target / ESTIMATED_PREFILL_TOKENS_PER_SECOND
                         + len(planned_items) * ESTIMATED_SECONDS_PER_QUESTION, planned_items)

    def short_group(self):
        options = self.options
        interpreter = find_test_interpreter()
        repeats = range(1, options.short_repeats + 1)
        planned_items = [(task.task_id + (f"#{repeat}" if options.short_repeats > 1 else ""),
                          {"kind": getattr(task, "answer_kind", "python")})
                         for repeat in repeats for task in REASONING_TASKS + CODING_TASKS]

        def build():
            items = []
            for repeat in repeats:
                suffix = f"#{repeat}" if options.short_repeats > 1 else ""
                for task in REASONING_TASKS:
                    items.append(EvalItem(
                        task.task_id + suffix, "short",
                        [self.system_message(REASONING_SYSTEM_PROMPT), {"role": "user", "content": reasoning_prompt(task)}],
                        SHORT_TASK_MAX_TOKENS,
                        lambda content, reasoning, task=task: check_reasoning_answer(task, content, reasoning),
                        task.expected, {"kind": task.answer_kind}, repeat))
                for task in CODING_TASKS:
                    items.append(EvalItem(
                        task.task_id + suffix, "short",
                        [self.system_message(CODING_SYSTEM_PROMPT), {"role": "user", "content": coding_prompt(task)}],
                        SHORT_TASK_MAX_TOKENS,
                        lambda content, reasoning, task=task: check_coding_answer(task, content, reasoning,
                                                                                   interpreter=interpreter),
                        f"{len(task.test_cases)} tests", {"kind": "python", "test_interpreter": interpreter}, repeat))
            return items

        return EvalGroup("short", "short", build, len(planned_items) * ESTIMATED_SECONDS_PER_QUESTION / 2,
                         planned_items)


def needle_question(vault):
    return ("The files above contain NOTE comments from the vault registry. What is the access code for vault "
            f"{vault}? Reply with the access code only.")


# =====================================================================================================================
# Run
# =====================================================================================================================

def describe_configuration(status, models, label_option):
    """Tags from /status (identity.kv, identity.cache), /v1/models and the server process."""
    identity = (status or {}).get("identity") or {}
    kv_identity, cache_identity = identity.get("kv") or {}, identity.get("cache") or {}
    instance = (status or {}).get("instance") or {}
    process_command = ""
    if instance.get("pid"):
        try:
            process_command = subprocess.run(["ps", "-o", "command=", "-p", str(instance["pid"])], capture_output=True,
                                             text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            process_command = ""
    if "splash-1.7.7-release" in process_command:
        engine_from_process = "release-1.7.7"
    elif "splash-qwen4" in process_command:
        engine_from_process = "qwen4-src or qwen4-hybrid"
    else:
        engine_from_process = None
    engine = label_option or engine_from_process or "unknown-engine"
    kv_format = kv_identity.get("format") or "unknown-kv"
    warnings = []
    if label_option and engine_from_process and engine_from_process != "qwen4-src or qwen4-hybrid" \
            and label_option != engine_from_process:
        warnings.append(f"label {label_option!r} but the server process runs {engine_from_process}")
    if label_option and engine_from_process == "qwen4-src or qwen4-hybrid" and not label_option.startswith("qwen4-"):
        warnings.append(f"label {label_option!r} but the server process runs splash/splash-qwen4")
    model_entries = (models or {}).get("data") or [{}]
    return {
        "label": f"{engine}:{kv_format}", "engine": engine, "engine_from_process": engine_from_process,
        "kv_format": kv_format, "kv_quantization": kv_identity.get("quantization"),
        "build_id": cache_identity.get("build_id"), "cache_dtype": cache_identity.get("dtype"),
        "cached_states": cache_identity.get("cached_states"), "activations": cache_identity.get("activations"),
        "model": instance.get("model"), "served_model_id": model_entries[0].get("id"),
        "verify_rows": (status or {}).get("verify_rows"),
        "max_context_tokens": (status or {}).get("maximum_context_tokens")
        or ((status or {}).get("capabilities") or {}).get("max_context_tokens"),
        "server_reasoning_effort_override": (status or {}).get("reasoning_effort"),
        "warnings": warnings,
    }


def excerpt(text, characters=300):
    text = (text or "").strip()
    return text if len(text) <= characters else "…" + text[-characters:]


def run_eval(options):
    client = SplashClient(options.url, options.request_timeout_seconds)
    try:
        models = client.get_json("/v1/models")
    except (urllib.error.URLError, OSError) as error:
        raise SystemExit(f"error: no server at {options.url} ({error})")
    model_id = models["data"][0]["id"]
    try:
        status_start = client.get_json("/status")
    except (urllib.error.URLError, OSError, ValueError):
        status_start = {}
    configuration = describe_configuration(status_start, models, options.config_label)
    started_wall = datetime.datetime.now()
    options.run_id = options.run_id or f"{started_wall:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
    run_directory = Path(options.out_root) / f"{started_wall:%Y%m%d-%H%M%S}"
    suffix = 1
    while run_directory.exists():
        suffix += 1
        run_directory = Path(options.out_root) / f"{started_wall:%Y%m%d-%H%M%S}-{suffix}"
    (run_directory / "replies").mkdir(parents=True)
    (run_directory / "status-start.json").write_text(json.dumps(status_start, indent=1))

    plan = EvalPlan(options, client, model_id, configuration["max_context_tokens"])
    run_metadata = {
        "run_id": options.run_id, "started": started_wall.isoformat(timespec="seconds"), "url": options.url,
        "configuration": configuration, "sections": options.sections, "needle_contexts": options.needle_contexts,
        "needle_depths": options.needle_depths, "multihop_context": options.multihop_context,
        "logit_contexts": options.logit_contexts if "logits" in options.sections else None,
        "reasoning_effort": options.reasoning_effort, "sampling": options.sampling, "seed": options.seed,
        "short_repeats": options.short_repeats, "time_budget_seconds": options.time_budget_seconds,
        "prompt_nonce": options.prompt_nonce, "conditions": options.conditions,
        "test_interpreter": find_test_interpreter() if "short" in options.sections else None,
        "code_sandbox": "sandbox-exec" if os.path.exists(SANDBOX_EXEC) else "python guard",
    }
    (run_directory / "run.json").write_text(json.dumps(run_metadata, indent=1))
    print(f"accuracy eval {options.run_id}: {configuration['label']} (build {configuration['build_id']}), "
          f"sections {','.join(options.sections)} -> {run_directory}", flush=True)

    records, started = [], time.monotonic()
    results_path = run_directory / "results.jsonl"
    consecutive_connection_errors, abort_reason = 0, None

    def write_record(record):
        records.append(record)
        with open(results_path, "a") as handle:
            handle.write(json.dumps(record) + "\n")

    def base_record(item_id, section, group_id, expected="", metadata=None, repeat=1):
        return {"run_id": options.run_id, "config_label": configuration["label"], "kv_format": configuration["kv_format"],
                "build_id": configuration["build_id"], "section": section, "group_id": group_id, "item_id": item_id,
                "repeat": repeat, "expected": expected, **(metadata or {})}

    for group in plan.groups():
        elapsed = time.monotonic() - started
        skip_reason = abort_reason
        if not skip_reason and group.section != "short" and elapsed + group.estimated_seconds > options.time_budget_seconds:
            skip_reason = (f"time budget: {elapsed:.0f} s used + ~{group.estimated_seconds:.0f} s estimated > "
                           f"{options.time_budget_seconds} s")
        if skip_reason:
            for item_id, metadata in group.planned_items:
                write_record({**base_record(item_id, group.section, group.group_id, metadata=metadata),
                              "status": "skipped", "passed": False, "detail": skip_reason})
            print(f"  {group.group_id}: skipped ({skip_reason})", flush=True)
            continue
        salt = f"qwen4-eval-{options.run_id}-{group.group_id}"
        try:
            items = group.build()
        except Exception as error:   # a plan that can't be built is that group's error, not the run's end
            for item_id, metadata in group.planned_items:
                write_record({**base_record(item_id, group.section, group.group_id, metadata=metadata),
                              "status": "error", "passed": False,
                              "detail": f"building the prompt failed: {type(error).__name__}: {error}"[:300]})
            continue
        for index, item in enumerate(items):
            record = base_record(item.item_id, item.section, group.group_id, item.expected, item.metadata, item.repeat)
            elapsed = time.monotonic() - started
            if abort_reason or elapsed > options.time_budget_seconds:
                reason = abort_reason or f"time budget: {elapsed:.0f} s > {options.time_budget_seconds} s"
                write_record({**record, "status": "skipped", "passed": False, "detail": reason})
                continue
            item_salt = salt if group.section != "short" else f"{salt}-{item.item_id}"
            seed = item_seed(options.seed, item.item_id, item.repeat)
            body = {"model": model_id, "messages": item.messages, "max_tokens": item.max_tokens,
                    "reasoning_effort": options.reasoning_effort, "seed": seed, "cache_salt": item_salt}
            if options.sampling == "greedy":
                body["temperature"] = 0
            try:
                if item.judgment_row is not None:
                    outcome = client.judgment({**item.judgment_row, "model": model_id, "cache_salt": item_salt})
                else:
                    outcome = client.chat(body)
                consecutive_connection_errors = 0
            except ServerUnreachable as error:
                consecutive_connection_errors += 1
                outcome = {"error": str(error)}
                if consecutive_connection_errors >= CONSECUTIVE_CONNECTION_ERRORS_TO_ABORT:
                    abort_reason = f"server unreachable {consecutive_connection_errors} times in a row: {error}"
            record.update(seed=seed, cache_salt=item_salt, first_request_of_group=(index == 0 and
                                                                                    group.section != "short"))
            if "error" in outcome:
                record.update(status="error", passed=False, detail=outcome["error"][:300],
                              wall_seconds=outcome.get("wall_seconds"))
            elif item.judgment_row is not None:
                record.pop("seed")
                metrics = judgment_metrics(outcome["probabilities"], outcome["option_logits"],
                                           item.metadata["correct_index"])
                record.update(status="done", passed=metrics["rank"] == 1,
                              detail=f"p(correct) {metrics['p_correct']:.4f}, logit margin {metrics['logit_margin']:+.3f}, "
                                     f"rank {metrics['rank']}", probabilities=outcome["probabilities"],
                              option_logits=outcome["option_logits"], prompt_tokens=outcome["prompt_tokens"],
                              prefill_seconds=outcome["prefill_seconds"], wall_seconds=outcome["wall_seconds"], **metrics)
            else:
                passed, detail, retrieved_in_reasoning = item.check(outcome["content"], outcome["reasoning"])
                if outcome["finish_reason"] == "length" and not passed:
                    detail += "; output cut at max_tokens"
                record.update(status="done", passed=bool(passed), retrieved_in_reasoning=bool(retrieved_in_reasoning),
                              detail=detail, answer_excerpt=excerpt(outcome["content"]),
                              reasoning_excerpt=excerpt(outcome["reasoning"], 200),
                              **{key: outcome[key] for key in (
                                  "finish_reason", "prompt_tokens", "cached_tokens", "completion_tokens",
                                  "reasoning_tokens", "prefill_seconds", "decode_seconds", "decode_tokens_per_second",
                                  "draft_acceptance", "wall_seconds")})
                safe_name = re.sub(r"[^A-Za-z0-9_.#-]", "_", item.item_id).replace("#", "-r")
                (run_directory / "replies" / f"{safe_name}.txt").write_text(
                    f"{item.item_id}\nexpected: {item.expected}\npassed: {passed} ({detail})\n\n=== reasoning ===\n"
                    f"{outcome['reasoning']}\n\n=== answer ===\n{outcome['content']}\n")
            write_record(record)
            mark = "PASS" if record.get("passed") else record["status"].upper() if record["status"] != "done" else "FAIL"
            print(f"  {item.item_id}: {mark} {record.get('detail', '')[:110]} "
                  f"[{record.get('prompt_tokens') or '-'} prompt, {record.get('completion_tokens') or '-'} out, "
                  f"{record.get('wall_seconds') or '-'} s]", flush=True)

    try:
        status_end = client.get_json("/status")
    except (urllib.error.URLError, OSError, ValueError):
        status_end = {}
    (run_directory / "status-end.json").write_text(json.dumps(status_end, indent=1))
    run_metadata.update(finished=datetime.datetime.now().isoformat(timespec="seconds"),
                        wall_seconds=round(time.monotonic() - started, 1), notes=plan.notes, aborted=abort_reason)
    (run_directory / "run.json").write_text(json.dumps(run_metadata, indent=1))
    summary_path = run_directory / "summary.md"
    summary_path.write_text(render_summary(run_metadata, records))
    print(f"summary: {summary_path}", flush=True)
    return 0 if not abort_reason else 2


# =====================================================================================================================
# Reports
# =====================================================================================================================

def section_totals(records, section=None):
    chosen = [record for record in records if section is None or record["section"] == section]
    attempted = [record for record in chosen if record["status"] == "done"]
    return {"passed": sum(record["passed"] for record in attempted), "attempted": len(attempted),
            "planned": len(chosen), "skipped": sum(record["status"] == "skipped" for record in chosen),
            "errors": sum(record["status"] == "error" for record in chosen)}


def describe_totals(totals):
    text = f"{totals['passed']}/{totals['attempted']}"
    extras = [f"{totals[key]} {key}" for key in ("skipped", "errors") if totals[key]]
    return text + (f" ({', '.join(extras)})" if extras else "")


def cell_mark(record):
    if record is None:
        return "–"
    if record["status"] == "skipped":
        return "skip"
    if record["status"] == "error":
        return "ERROR"
    if record["passed"]:
        return "pass"
    return "FAIL (in reasoning)" if record.get("retrieved_in_reasoning") else "FAIL"


def dash_if_missing(value):
    return "–" if value is None or value == "" else value


def markdown_cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_summary(run_metadata, records):
    configuration = run_metadata["configuration"]
    sampling_text = ("server's published sampling (Qwen4: temperature 1.0, top_p 0.95, top_k 20), seed per item"
                     if run_metadata["sampling"] == "published" else "greedy (temperature 0), seed per item")
    lines = [f"# Qwen4 accuracy eval {run_metadata['started']} — {configuration['label']}", "",
             "| | |", "|---|---|",
             f"| engine | {configuration['engine']} (server process: {configuration['engine_from_process'] or '?'}) |",
             f"| KV | {configuration['kv_format']} ({configuration['kv_quantization']}) |",
             f"| build_id | `{configuration['build_id']}` |",
             f"| model | {configuration['model']} (served as {configuration['served_model_id']}) |",
             f"| precision | cached states {configuration['cached_states']}, activations {configuration['activations']} |",
             f"| max context | {configuration['max_context_tokens']} |",
             f"| verify_rows | {configuration['verify_rows']} |",
             f"| reasoning effort | {run_metadata['reasoning_effort']} |",
             f"| sampling | {sampling_text}, base seed {run_metadata['seed']} |",
             f"| run id / cache salts | {run_metadata['run_id']} (one salt per context group){'; prompt nonce on' if run_metadata['prompt_nonce'] else ''} |",
             f"| code tests | {run_metadata.get('test_interpreter')} under {run_metadata.get('code_sandbox')} |",
             f"| wall time | {run_metadata.get('wall_seconds', '?')} s (budget {run_metadata['time_budget_seconds']} s) |"]
    if run_metadata.get("conditions"):
        lines.append(f"| conditions | {markdown_cell(run_metadata['conditions'])} |")
    generated = [record for record in records if record["section"] != "logits"]
    section_names = {"needle": "needle", "multihop": "multi-hop", "short": "short", "logits": "logit probe (rank 1)"}
    present = [section for section in SECTIONS if any(record["section"] == section for record in records)]
    lines += ["", f"**Total: {describe_totals(section_totals(generated))} passed** — "
              + ", ".join(f"{section_names[section]} {describe_totals(section_totals(records, section))}"
                          for section in present) + ".", ""]

    warnings = list(configuration.get("warnings") or [])
    if run_metadata.get("aborted"):
        warnings.append(f"run aborted: {run_metadata['aborted']}")
    reused = [record for record in records if record.get("first_request_of_group") and (record.get("cached_tokens") or 0) > 0]
    for record in reused:
        warnings.append(f"{record['item_id']}: first request of its group reported {record['cached_tokens']:,} cached "
                        "tokens (expected 0 with a fresh cache_salt): cache reuse, results may not be cold")
    truncated = [record["item_id"] for record in records if record.get("finish_reason") == "length"]
    if truncated:
        warnings.append(f"{len(truncated)} replies cut at max_tokens: {', '.join(truncated)}")
    if configuration.get("verify_rows") == "auto":
        warnings.append("verify_rows is auto: the same seed can give different text from run to run; start the server "
                        "with SPLASH_EXTRA_ARGS=\"--verify-rows all\" for repeatable outputs")
    if configuration.get("server_reasoning_effort_override"):
        warnings.append(f"the server forces reasoning effort {configuration['server_reasoning_effort_override']}")
    warnings += run_metadata.get("notes") or []
    if warnings:
        lines += ["## Warnings", ""] + [f"- {warning}" for warning in warnings] + [""]

    needle_records = [record for record in records if record["section"] == "needle"]
    if needle_records:
        depths = sorted({record.get("depth") for record in needle_records if record.get("depth") is not None}) or \
            run_metadata["needle_depths"]
        lines += ["## Needle retrieval", "",
                  "Pass: the asked vault's code is in the answer and no other vault's code is. \"in reasoning\": the "
                  "code was recalled but missing from the answer.", "",
                  "| context | prompt tokens | " + " | ".join(f"{round(depth * 100)}%" for depth in depths)
                  + " | cold prefill s | decode tok/s |", "|---|---:|" + "---|" * len(depths) + "---:|---:|"]
        for group_id in dict.fromkeys(record["group_id"] for record in needle_records):
            group = [record for record in needle_records if record["group_id"] == group_id]
            by_depth = {record.get("depth"): record for record in group}
            first = next((record for record in group if record.get("first_request_of_group")), group[0])
            decode_rates = [record["decode_tokens_per_second"] for record in group if record.get("decode_tokens_per_second")]
            lines.append(f"| {group_id.replace('needle-', '')} | {dash_if_missing(first.get('prompt_tokens'))} | "
                         + " | ".join(cell_mark(by_depth.get(depth)) for depth in depths)
                         + f" | {first.get('prefill_seconds', '–')} | "
                         + (f"{sum(decode_rates) / len(decode_rates):.1f}" if decode_rates else "–") + " |")
        lines.append("")

    multihop_records = [record for record in records if record["section"] == "multihop"]
    if multihop_records:
        lines += ["## Multi-hop", "", "| item | facts at depth | expected | result | answer | prompt tokens | wall s |",
                  "|---|---|---|---|---|---:|---:|"]
        for record in multihop_records:
            depths_text = ", ".join(f"{round(depth * 100)}%" for depth in record.get("fact_depths") or [])
            lines.append(f"| {record['item_id']} | {depths_text} | {record.get('expected', '')} | {cell_mark(record)} | "
                         f"{markdown_cell(excerpt(record.get('answer_excerpt', record.get('detail', '')), 60))} | "
                         f"{dash_if_missing(record.get('prompt_tokens'))} | {dash_if_missing(record.get('wall_seconds'))} |")
        lines.append("")

    short_records = [record for record in records if record["section"] == "short"]
    if short_records:
        lines += ["## Short tasks", "", "| item | kind | result | detail | output tokens | finish | wall s |",
                  "|---|---|---|---|---:|---|---:|"]
        for record in short_records:
            lines.append(f"| {record['item_id']} | {record.get('kind', '')} | {cell_mark(record)} | "
                         f"{markdown_cell(record.get('detail', ''))[:160]} | {dash_if_missing(record.get('completion_tokens'))} | "
                         f"{dash_if_missing(record.get('finish_reason'))} | {dash_if_missing(record.get('wall_seconds'))} |")
        lines.append("")

    logit_records = [record for record in records if record["section"] == "logits"]
    if logit_records:
        lines += ["## Logit probe (POST /v1/judgments: 16-way choice, no sampling, no reasoning)", "",
                  "Deterministic: compare configurations item by item with --compare (KL of the option distributions, "
                  "margin change).", "",
                  "| item | prompt tokens | p(correct) | logit margin | rank | prefill s |", "|---|---:|---:|---:|---:|---:|"]
        for record in logit_records:
            if record["status"] != "done":
                lines.append(f"| {record['item_id']} | {cell_mark(record)}: {markdown_cell(record.get('detail', ''))[:80]} "
                             "| | | | |")
                continue
            lines.append(f"| {record['item_id']} | {dash_if_missing(record.get('prompt_tokens'))} | "
                         f"{record['p_correct']:.4f} | {record['logit_margin']:+.3f} | {record['rank']} | "
                         f"{dash_if_missing(record.get('prefill_seconds'))} |")
        lines.append("")

    done = [record for record in records if record["status"] == "done"]
    if done:
        lines += ["## Time", "", "| section | requests | wall s | output tokens |", "|---|---:|---:|---:|"]
        for section in SECTIONS:
            chosen = [record for record in done if record["section"] == section]
            if chosen:
                lines.append(f"| {section} | {len(chosen)} | {sum(record.get('wall_seconds') or 0 for record in chosen):.0f} | "
                             f"{sum(record.get('completion_tokens') or 0 for record in chosen):,} |")
        lines.append("")
    lines += ["Raw: `results.jsonl` (one record per item), `replies/` (reasoning + answer), `run.json`, "
              "`status-start.json`, `status-end.json`. Compare runs: "
              "`scripts/eval-qwen4-accuracy.sh --compare <run dir> <run dir> ...`.", ""]
    return "\n".join(lines)


def load_run(run_directory):
    run_directory = Path(run_directory)
    metadata = json.loads((run_directory / "run.json").read_text())
    records = [json.loads(line) for line in (run_directory / "results.jsonl").read_text().splitlines() if line.strip()]
    return metadata, records


def render_comparison(run_directories):
    runs = [load_run(directory) for directory in run_directories]
    headers = [f"{metadata['configuration']['label']} ({Path(directory).name})"
               for directory, (metadata, _) in zip(run_directories, runs)]
    lines = ["# Qwen4 accuracy comparison", "", "| item | " + " | ".join(headers) + " |",
             "|---|" + "---|" * len(runs)]
    present = [section for section in SECTIONS if any(record["section"] == section
                                                      for _, records in runs for record in records)]
    lines.append("| **total (generated answers)** | " + " | ".join(
        describe_totals(section_totals([record for record in records if record["section"] != "logits"]))
        for _, records in runs) + " |")
    for section in present:
        lines.append(f"| **{section}** | " + " | ".join(describe_totals(section_totals(records, section))
                                                        for _, records in runs) + " |")
    item_ids = list(dict.fromkeys(record["item_id"] for _, records in runs for record in records))
    for item_id in item_ids:
        cells = []
        for _, records in runs:
            record = next((record for record in records if record["item_id"] == item_id), None)
            cells.append(cell_mark(record))
        marker = "" if len(set(cells)) == 1 else " ⟵ differs"
        lines.append(f"| {item_id}{marker} | " + " | ".join(cells) + " |")
    lines += logit_comparison(run_directories, runs)
    lines += ["", "Runs: " + "; ".join(f"{Path(directory).name}: build `{metadata['configuration']['build_id']}`, "
                                       f"sampling {metadata['sampling']}, seed {metadata['seed']}"
                                       for directory, (metadata, _) in zip(run_directories, runs)), ""]
    return "\n".join(lines)


def kl_divergence(reference, other):
    """KL(reference || other) in nats over the same options."""
    return sum(p * math.log(p / max(q, 1e-12)) for p, q in zip(reference, other) if p > 0)


def logit_comparison(run_directories, runs):
    """Paired table of the logit probe against the first run: p(correct), margin change and KL per item. Items whose
    options differ between runs (another seed) are left out."""
    reference_records = {record["item_id"]: record for record in runs[0][1]
                         if record["section"] == "logits" and record["status"] == "done"}
    if not reference_records or len(runs) < 2:
        return []
    names = [Path(directory).name for directory in run_directories]
    lines = ["", f"## Logit probe, paired against {runs[0][0]['configuration']['label']} ({names[0]})", "",
             "| item | " + " | ".join(f"p(correct) {name}" for name in names) + " | "
             + " | ".join(f"Δmargin / KL {name}" for name in names[1:]) + " |",
             "|---|" + "---:|" * (2 * len(runs) - 1)]
    kl_values = {name: [] for name in names[1:]}
    for item_id, reference in reference_records.items():
        others = [next((record for record in records if record["item_id"] == item_id and record["status"] == "done"),
                       None) for _, records in runs[1:]]
        if any(other is None or other.get("option_codes") != reference.get("option_codes") for other in others):
            continue
        comparisons = []
        for name, other in zip(names[1:], others):
            kl = kl_divergence(reference["probabilities"], other["probabilities"])
            kl_values[name].append(kl)
            comparisons.append(f"{other['logit_margin'] - reference['logit_margin']:+.3f} / {kl:.2e}")
        lines.append(f"| {item_id} | " + " | ".join(f"{record['p_correct']:.4f}" for record in [reference] + others)
                     + " | " + " | ".join(comparisons) + " |")
    lines += ["", "Mean KL against the reference: " + ", ".join(
        f"{name} {sum(values) / len(values):.2e} over {len(values)} items" if values else f"{name}: no paired items"
        for name, values in kl_values.items())]
    return lines


# =====================================================================================================================
# Command line
# =====================================================================================================================

def comma_list(convert):
    def parse(text):
        return [convert(part.strip()) for part in text.split(",") if part.strip()]
    return parse


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run", help="run the eval against a live server")
    run.add_argument("--url", required=True)
    run.add_argument("--out-root", required=True)
    run.add_argument("--config-label", default="", help="engine label, e.g. qwen4-hybrid (default: from the process)")
    run.add_argument("--sections", type=comma_list(str), default=list(DEFAULT_SECTIONS),
                     help="needle,multihop,short (default) and/or logits (opt-in /v1/judgments probe)")
    run.add_argument("--needle-contexts", type=comma_list(int), default=[16000, 64000, 110000, 125000])
    run.add_argument("--needle-depths", type=comma_list(float), default=[0.1, 0.5, 0.9])
    run.add_argument("--multihop-context", type=int, default=110000)
    run.add_argument("--logit-contexts", type=comma_list(int), default=[16000, 64000, 110000, 125000])
    run.add_argument("--reasoning-effort", default="high")
    run.add_argument("--sampling", default="published", choices=SAMPLING_MODES)
    run.add_argument("--seed", type=int, default=20261206)
    run.add_argument("--short-repeats", type=int, default=1)
    run.add_argument("--time-budget-seconds", type=int, default=1500)
    run.add_argument("--request-timeout-seconds", type=int, default=1800)
    run.add_argument("--prompt-nonce", action="store_true", help="also start every prompt with the run id")
    run.add_argument("--conditions", default="", help="free text for the summary (power, Defender CPU ...)")
    run.add_argument("--haystack-root", default="", help=argparse.SUPPRESS)   # tests: another source tree
    run.add_argument("--run-id", default="", help=argparse.SUPPRESS)
    compare = subcommands.add_parser("compare", help="side-by-side table of finished runs")
    compare.add_argument("run_directories", nargs="+")
    options = parser.parse_args(argv)
    if options.command == "run":
        unknown_sections = sorted(set(options.sections) - set(SECTIONS))
        if unknown_sections:
            parser.error(f"unknown sections {unknown_sections}; choose from {', '.join(SECTIONS)}")
        if options.reasoning_effort not in ALLOWED_REASONING_EFFORTS:
            parser.error(f"reasoning effort {options.reasoning_effort!r} refused: the eval keeps the model's default "
                         f"effort or higher ({', '.join(ALLOWED_REASONING_EFFORTS)})")
        if any(not 0 < depth < 1 for depth in options.needle_depths):
            parser.error("needle depths must be fractions between 0 and 1")
        if options.short_repeats < 1:
            parser.error("--short-repeats must be at least 1")
    return options


def main(argv=None):
    options = parse_arguments(sys.argv[1:] if argv is None else argv)
    if options.command == "compare":
        print(render_comparison(options.run_directories))
        return 0
    return run_eval(options)


if __name__ == "__main__":
    sys.exit(main())
