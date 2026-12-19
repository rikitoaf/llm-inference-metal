#!/usr/bin/env python3
"""Offline tests of scripts/lib/eval_qwen4_accuracy.py: no model server, no GPU. A fake Splash (stdlib HTTP server on
127.0.0.1, ephemeral port) answers /v1/models, /status, count_tokens and chat requests from the prompt text, with
planted failures that the eval must catch.

    python3 -I scripts/lib/test_eval_qwen4_accuracy.py        # or: scripts/eval-qwen4-accuracy.sh --self-test
"""
from __future__ import annotations

import datetime
import itertools
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import unittest
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_qwen4_accuracy as accuracy  # noqa: E402

HAS_SANDBOX = os.path.exists(accuracy.SANDBOX_EXEC)

# ------------------------------------------------------------------------------------------------ reference answers

def knights_answer():
    claims = {"A": lambda a, b, c: not b, "B": lambda a, b, c: a != c, "C": lambda a, b, c: b == c}
    solutions = [kinds for kinds in itertools.product([True, False], repeat=3)
                 if all(claims[name](*kinds) == kind for name, kind in zip("ABC", kinds))]
    assert len(solutions) == 1, solutions
    return ",".join(name for name, kind in zip("ABC", solutions[0]) if kind)


def race_answer():
    orders = []
    for order in itertools.permutations("PQRST"):
        position = {runner: index for index, runner in enumerate(order)}
        if (position["P"] < position["Q"] < position["R"] and position["T"] == position["R"] + 1
                and position["S"] not in (0, 4) and position["S"] > position["Q"]):
            orders.append("".join(order))
    assert len(orders) == 1, orders
    return orders[0]


def clock_after(start_hour, start_minute, hours):
    minutes = start_hour * 60 + start_minute + hours * 60
    assert minutes.denominator == 1
    return f"{int(minutes) // 60:02d}:{int(minutes) % 60:02d}"


def tank_answer():
    filled_by_one_pm = Fraction(1, 6) + Fraction(1, 4)
    hours_after = (1 - filled_by_one_pm) / (Fraction(1, 6) + Fraction(1, 4) - Fraction(1, 12))
    return clock_after(13, 0, hours_after)


def train_answer():
    head_start_km = 84 * Fraction(30, 60)
    return clock_after(10, 10, head_start_km / (105 - 84))


RECOMPUTED_ANSWERS = {
    "math-ages": lambda: str(next(a for a in range(1, 150) for b in range(1, 150)
                                  if a - 5 == 3 * (b - 5) and a + 10 == 2 * (b + 10))),
    "math-modpow": lambda: str(pow(7, 2026, 13)),
    "math-no-double-a": lambda: str(sum("AA" not in "".join(word) for word in itertools.product("ABC", repeat=10))),
    "math-day-count": lambda: str((datetime.date(2024, 5, 3) - datetime.date(2024, 2, 14)).days + 1),
    "logic-knights": knights_answer,
    "math-tank-clock": tank_answer,
    "math-divisor-sum": lambda: str(sum(d for d in range(1, 361) if 360 % d == 0)),
    "math-dice-fraction": lambda: str(Fraction(sum(a * b % 6 == 0 for a in range(1, 7) for b in range(1, 7)), 36)),
    "math-recurrence": lambda: str(__import__("functools").reduce(lambda value, _: 3 * value - 1, range(7), 2)),
    "logic-race-order": race_answer,
    "math-train-catchup": train_answer,
    "math-three-bits": lambda: str(sum(bin(n).count("1") == 3 for n in range(1, 1001))),
    "math-remainders": lambda: str(min(n for n in range(1, 1000) if n % 3 == 2 and n % 5 == 3 and n % 7 == 4)),
}

REFERENCE_SOLUTIONS = {
    "code-run-length": '''
def run_length_encode(text: str) -> str:
    if not text:
        return ""
    parts, current, count = [], text[0], 1
    for character in text[1:]:
        if character == current:
            count += 1
        else:
            parts.append(f"{current}{count}")
            current, count = character, 1
    parts.append(f"{current}{count}")
    return "".join(parts)
''',
    "code-merge-intervals": '''
def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
''',
    "code-balanced-brackets": '''
def is_balanced(text: str) -> bool:
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    for character in text:
        if character in "([{":
            stack.append(character)
        elif character in pairs and (not stack or stack.pop() != pairs[character]):
            return False
    return not stack
''',
    "code-roman": '''
def roman_to_int(numeral: str) -> int:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for index, character in enumerate(numeral):
        value = values[character]
        if index + 1 < len(numeral) and values[numeral[index + 1]] > value:
            total -= value
        else:
            total += value
    return total
''',
    "code-nth-prime": '''
def nth_prime(n: int) -> int:
    limit = 16
    while True:
        sieve = bytearray([1]) * (limit + 1)
        sieve[0:2] = b"\\x00\\x00"
        for p in range(2, int(limit ** 0.5) + 1):
            if sieve[p]:
                sieve[p * p::p] = bytearray(len(range(p * p, limit + 1, p)))
        primes = [i for i, flag in enumerate(sieve) if flag]
        if len(primes) >= n:
            return primes[n - 1]
        limit *= 2
''',
    "code-lcs": '''
def lcs_length(first: str, second: str) -> int:
    previous = [0] * (len(second) + 1)
    for a in first:
        current = [0]
        for j, b in enumerate(second):
            current.append(previous[j] + 1 if a == b else max(previous[j + 1], current[j]))
        previous = current
    return previous[-1]
''',
    "code-spiral": '''
def spiral_order(matrix: list[list[int]]) -> list[int]:
    result = []
    if not matrix:
        return result
    top, bottom, left, right = 0, len(matrix) - 1, 0, len(matrix[0]) - 1
    while top <= bottom and left <= right:
        result += [matrix[top][column] for column in range(left, right + 1)]
        top += 1
        result += [matrix[row][right] for row in range(top, bottom + 1)]
        right -= 1
        if top <= bottom:
            result += [matrix[bottom][column] for column in range(right, left - 1, -1)]
            bottom -= 1
        if left <= right:
            result += [matrix[row][left] for row in range(bottom, top - 1, -1)]
            left += 1
    return result
''',
    "code-rpn": '''
def eval_rpn(tokens: list[str]) -> int:
    stack = []
    for token in tokens:
        if token in ("+", "-", "*", "/"):
            b, a = stack.pop(), stack.pop()
            if token == "+":
                stack.append(a + b)
            elif token == "-":
                stack.append(a - b)
            elif token == "*":
                stack.append(a * b)
            else:
                quotient = abs(a) // abs(b)
                stack.append(quotient if (a >= 0) == (b >= 0) else -quotient)
        else:
            stack.append(int(token))
    return stack[0]
''',
    "code-top-words": '''
import re
from collections import Counter

def top_k_words(text: str, k: int) -> list[tuple[str, int]]:
    counts = Counter(word.lower() for word in re.findall(r"[A-Za-z]+", text))
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:k]
''',
    "code-topo-order": '''
import heapq

def topo_order(node_count: int, edges: list[list[int]]) -> list[int] | None:
    indegree, adjacency = [0] * node_count, [[] for _ in range(node_count)]
    for u, v in edges:
        adjacency[u].append(v)
        indegree[v] += 1
    ready = [node for node in range(node_count) if indegree[node] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        node = heapq.heappop(ready)
        order.append(node)
        for successor in adjacency[node]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                heapq.heappush(ready, successor)
    return order if len(order) == node_count else []
''',
}

BROKEN_SOLUTIONS = {   # plausible bugs each test set must catch
    "code-run-length": "def run_length_encode(text):\n    return ''.join(f'{c}{text.count(c)}' for c in dict.fromkeys(text))\n",
    "code-merge-intervals": ("def merge_intervals(intervals):\n    merged = []\n    for s, e in sorted(intervals):\n"
                             "        if merged and s < merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], e)\n"
                             "        else:\n            merged.append([s, e])\n    return merged\n"),
    "code-balanced-brackets": "def is_balanced(text):\n    return text.count('(') == text.count(')') and text.count('[') == text.count(']')\n",
    "code-roman": "def roman_to_int(numeral):\n    v = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}\n    return sum(v[c] for c in numeral)\n",
    "code-nth-prime": "def nth_prime(n):\n    return [2, 3, 5, 7, 11, 13][n - 1] if n <= 6 else 0\n",
    "code-lcs": "def lcs_length(a, b):\n    return len(set(a) & set(b))\n",
    "code-spiral": "def spiral_order(matrix):\n    return [x for row in matrix for x in row]\n",
    "code-rpn": REFERENCE_SOLUTIONS["code-rpn"].replace("quotient if (a >= 0) == (b >= 0) else -quotient", "a // b"),
    "code-top-words": ("import collections\ndef top_k_words(text, k):\n"
                       "    return collections.Counter(text.lower().split()).most_common(k)\n"),
    "code-topo-order": "def topo_order(node_count, edges):\n    return list(range(node_count))\n",
}


# ------------------------------------------------------------------------------------------------ fake Splash server

class FakeSplash:
    """Answers like a Splash 1.7.7 server would, from the prompt text. Planted failures (what the eval must catch):
    needle, larger context: the 90%-depth vault answers another vault's code; smaller context: the 50%-depth code is
    only in the reasoning of a reply cut at max_tokens. Multi-hop: the power question answers the decoy rack's watts.
    Short tasks: from short_replies (keyed by the user prompt)."""

    JUDGMENT_FIELDS = {"id", "state", "question", "options", "model", "timeout", "priority", "cache_salt"}

    def __init__(self, short_replies, report_cache_on_first_request=False, judgment_logit_shift=0.0):
        self.short_replies = short_replies
        self.report_cache_on_first_request = report_cache_on_first_request
        self.judgment_logit_shift = judgment_logit_shift
        self.requests = []
        self.salts_seen = set()
        self.lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *arguments):
                pass

            def reply(self, payload, code=200):
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/v1/models":
                    self.reply({"object": "list", "data": [{"id": "fake-qwen4"}]})
                elif self.path == "/status":
                    self.reply({"maximum_context_tokens": 131072, "verify_rows": "auto", "reasoning_effort": None,
                                "identity": {"kv": {"format": "turbo-int4",
                                                    "quantization": "turbo_int4_wht256_clipped_least_squares"},
                                             "cache": {"build_id": "src-fake", "cached_states": "int8",
                                                       "activations": "bf16"}},
                                "instance": {"model": "fake/Qwen4-35B-A3B", "pid": os.getpid()}})
                else:
                    self.reply({"error": "not found"}, 404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/v1/chat/completions/count_tokens":
                    self.reply({"input_tokens": fake.token_count(body["messages"])})
                elif self.path == "/v1/chat/completions":
                    self.reply(fake.chat(body))
                elif self.path == "/v1/judgments":
                    unknown = sorted(set(body) - FakeSplash.JUDGMENT_FIELDS)   # the real endpoint's whitelist
                    if unknown or not 2 <= len(body["options"]) <= 16:
                        self.reply({"error": f"unsupported fields: {unknown}"}, 400)
                    else:
                        self.reply(fake.judgment(body))
                else:
                    self.reply({"error": "not found"}, 404)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    @staticmethod
    def token_count(messages):
        return int(sum(len(message["content"]) for message in messages) / 3.5) + 20

    def chat(self, body):
        with self.lock:
            self.requests.append(body)
            salt = body.get("cache_salt")
            seen = salt in self.salts_seen
            self.salts_seen.add(salt)
        content, reasoning, finish_reason = self.answer(body["messages"])
        prompt_tokens = self.token_count(body["messages"])
        cached_tokens = prompt_tokens - 40 if seen or self.report_cache_on_first_request else 0
        completion_tokens = (len(content) + len(reasoning)) // 4 + 1
        return {"choices": [{"message": {"role": "assistant", "content": content, "reasoning_content": reasoning},
                             "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                          "prompt_tokens_details": {"cached_tokens": cached_tokens},
                          "completion_tokens_details": {"reasoning_tokens": len(reasoning) // 4}},
                "timings": {"prompt_ms": 5.0, "predicted_ms": 10.0, "draft_n": 10, "draft_n_accepted": 4}}

    def judgment(self, body):
        """Option logits: the asked vault's code 4 (+ shift), others 0; in a context over 5000 tokens the 90%-depth
        question puts another planted code at 5 (a planted rank-2 result)."""
        with self.lock:
            self.requests.append(body)
        state, descriptions = body["state"], [option["description"] for option in body["options"]]
        vault = re.search(r"access code for vault (\w+),", body["question"]).group(1)
        match = re.search(rf"access code for vault {vault} is ([\w-]+)\.", state)
        logits = [0.0] * len(descriptions)
        logits[descriptions.index(match.group(1))] = 4.0 + self.judgment_logit_shift
        if len(state) / 3.5 > 5000 and match.start() / len(state) > 0.8:
            other = next(code for code in re.findall(r"access code for vault \w+ is ([\w-]+)\.", state)
                         if code != match.group(1))
            logits[descriptions.index(other)] = 5.0
        total = sum(2.718281828459045 ** logit for logit in logits)
        return {"id": body["id"], "probabilities": [2.718281828459045 ** logit / total for logit in logits],
                "option_logits": logits, "input_tokens": int(len(json.dumps(state)) / 3.5), "forward_seconds": 0.01,
                "total_seconds": 0.02, "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1}}

    def answer(self, messages):
        question = messages[-1]["content"]
        context = "\n".join(message["content"] for message in messages[:-1])
        vault = re.search(r"access code for vault (\w+)\?", question)
        if vault:
            match = re.search(rf"access code for vault {vault.group(1)} is ([\w-]+)\.", context)
            code, depth = match.group(1), match.start() / len(context)
            if len(context) / 3.5 > 5000 and depth > 0.8:
                other = next(found for found in re.findall(r"access code for vault \w+ is ([\w-]+)\.", context)
                             if found != code)
                return other, "I think it is this one.", "stop"
            if len(context) / 3.5 < 5000 and 0.4 < depth < 0.6:
                return "", f"Searching the NOTE comments ... the code is {code}, so I", "length"
            return code, "Found the vault registry NOTE.", "stop"
        if "build server of Project" in question:
            project = re.search(r"build server of Project (\w+)", question).group(1)
            machines = dict(re.findall(r"build server of Project (\w+) is the machine named (\w+)\.", context))
            racks = dict(re.findall(r"machine named (\w+) is mounted in rack (R-\d+)\.", context))
            watts = dict(re.findall(r"rack (R-\d+) has a power budget of (\d+) watts\.", context))
            rack = racks[machines[project]]
            if "In which rack" in question:
                return f"Rack {rack}", "Project -> machine -> rack.", "stop"
            decoy_rack = next(other for other in watts if other != rack)
            return watts[decoy_rack], "Picked the wrong rack.", "stop"
        if "test devices" in question:
            office = re.search(r"engineers of the (\w+) office", question).group(1)
            engineers = int(re.search(rf"the {office} office has (\d+) engineers", context).group(1))
            devices = int(re.search(rf"engineer at the {office} office was issued (\d+) test devices", context).group(1))
            return f"{engineers} x {devices} = {engineers * devices}", "Multiply.", "stop"
        content, reasoning = self.short_replies[question]
        return content, reasoning, "stop"


def build_short_replies():
    """Correct replies, except: math-modpow (wrong value), math-three-bits (ANSWER only in the reasoning), code-rpn
    (floor-division bug). Others use formats the checkers must accept."""
    replies = {}
    special_formats = {"math-tank-clock": "ANSWER: 2:45 pm", "logic-knights": "ANSWER: **B and C**",
                       "math-dice-fraction": "ANSWER: $\\frac{5}{12}$", "math-recurrence": "ANSWER: a_8 = 3281",
                       "logic-race-order": "ANSWER: P, Q, S, R, T", "math-no-double-a": "ANSWER: 24,960."}
    for task in accuracy.REASONING_TASKS:
        prompt = accuracy.reasoning_prompt(task)
        if task.task_id == "math-modpow":
            replies[prompt] = ("7^12 = 1 mod 13, so 7^2026 = 7^10 = 9.\n\nANSWER: 9", "Fermat.")
        elif task.task_id == "math-three-bits":
            replies[prompt] = ("", "C(10,3) - 0 = 120 ... ANSWER: 120")
        else:
            replies[prompt] = (f"Working it out.\n\n{special_formats.get(task.task_id, 'ANSWER: ' + task.expected)}",
                               "Reasoning.")
    for task in accuracy.CODING_TASKS:
        prompt = accuracy.coding_prompt(task)
        source = BROKEN_SOLUTIONS[task.task_id] if task.task_id == "code-rpn" else REFERENCE_SOLUTIONS[task.task_id]
        if task.task_id == "code-spiral":
            content = ("Here is the idea:\n```\nright, down, left, up\n```\nand the code:\n```python\n" + source
                       + "```\nThis runs in O(n).")
        else:
            content = f"```python\n{source}```"
        replies[prompt] = (content, "Plan the function.")
    return replies


def synthetic_corpus_root():
    """A stand-in for the release's Python sources when the tarball is not unpacked here."""
    root = Path(tempfile.mkdtemp(prefix="qwen4-eval-corpus-"))
    for directory in accuracy.HAYSTACK_SOURCE_DIRECTORIES:
        (root / directory).mkdir()
        for index in range(30):
            lines = [f"def function_{index}_{line}(value):\n    return value * {line} + {index}\n" for line in range(120)]
            (root / directory / f"module_{index:02d}.py").write_text("".join(lines))
    return root


def haystack_root():
    if (accuracy.RELEASE_ROOT / "server").is_dir():
        return accuracy.RELEASE_ROOT, None
    root = synthetic_corpus_root()
    return root, root


# ------------------------------------------------------------------------------------------------ tests

class AnswerBankTest(unittest.TestCase):
    def test_every_reasoning_answer_is_recomputed(self):
        self.assertEqual(sorted(RECOMPUTED_ANSWERS), sorted(task.task_id for task in accuracy.REASONING_TASKS))
        for task in accuracy.REASONING_TASKS:
            with self.subTest(task=task.task_id):
                self.assertEqual(RECOMPUTED_ANSWERS[task.task_id](), task.expected)

    def test_bank_size_and_unique_ids(self):
        identifiers = [task.task_id for task in accuracy.REASONING_TASKS + accuracy.CODING_TASKS]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertTrue(15 <= len(identifiers) <= 25, len(identifiers))


class CheckerTest(unittest.TestCase):
    def task(self, task_id):
        return next(task for task in accuracy.REASONING_TASKS if task.task_id == task_id)

    def check(self, task_id, content, reasoning=""):
        return accuracy.check_reasoning_answer(self.task(task_id), content, reasoning)

    def test_answer_formats_accepted(self):
        accepted = [("math-no-double-a", "ANSWER: 24,960"), ("math-no-double-a", "**ANSWER:** 24960."),
                    ("math-recurrence", "ANSWER: $a_8 = 3281$"), ("math-recurrence", "so \\boxed{3281}"),
                    ("math-ages", "ANSWER: 50 years old"), ("math-divisor-sum", "ANSWER: 1170 (sum of divisors of 360)"),
                    ("math-dice-fraction", "ANSWER: 5/12"), ("math-dice-fraction", "ANSWER: \\dfrac{5}{12}"),
                    ("math-dice-fraction", "ANSWER: 15/36 = 5/12"), ("math-tank-clock", "ANSWER: 14:45"),
                    ("math-tank-clock", "ANSWER: 2:45 PM"), ("logic-knights", "ANSWER: B, C"),
                    ("logic-knights", "Answer: B and C"), ("logic-race-order", "ANSWER: PQSRT"),
                    ("logic-race-order", "ANSWER: The order is PQSRT"), ("logic-race-order", "ANSWER: P > Q > S > R > T"),
                    ("math-train-catchup", "ANSWER: 12:10"), ("math-modpow", "first ANSWER: 9\nfinal ANSWER: 4")]
        for task_id, content in accepted:
            with self.subTest(task=task_id, content=content):
                passed, detail, _ = self.check(task_id, content)
                self.assertTrue(passed, detail)

    def test_wrong_or_missing_answers_rejected(self):
        rejected = [("math-no-double-a", "ANSWER: 24961"), ("math-dice-fraction", "ANSWER: 0.4167"),
                    ("math-tank-clock", "ANSWER: 14:40"), ("logic-knights", "ANSWER: A, B, C"),
                    ("logic-knights", "ANSWER: NONE"), ("logic-race-order", "ANSWER: PQRST"),
                    ("math-modpow", "The remainder is 4.")]
        for task_id, content in rejected:
            with self.subTest(task=task_id, content=content):
                self.assertFalse(self.check(task_id, content)[0])

    def test_answer_only_in_reasoning_is_flagged(self):
        passed, detail, in_reasoning = self.check("math-modpow", "", "so ANSWER: 4")
        self.assertFalse(passed)
        self.assertTrue(in_reasoning)
        self.assertIn("reasoning", detail)

    def test_needle_code_check(self):
        self.assertTrue(accuracy.check_contains_code("amber-1234-falcon", ["cobalt-5555-sable"],
                                                     "The code is `Amber-1234-Falcon`.", "")[0])
        passed, detail, _ = accuracy.check_contains_code("amber-1234-falcon", ["cobalt-5555-sable"],
                                                         "amber-1234-falcon or cobalt-5555-sable", "")
        self.assertFalse(passed)
        self.assertIn("distractor", detail)
        passed, _, in_reasoning = accuracy.check_contains_code("amber-1234-falcon", [], "", "it is amber-1234-falcon")
        self.assertFalse(passed)
        self.assertTrue(in_reasoning)

    def test_number_check(self):
        self.assertTrue(accuracy.check_number(3250, [2750], "3,250 watts (rack R-417)", "")[0])
        self.assertTrue(accuracy.check_number(148, [156, 111], "37 x 4 = 148", "")[0])
        self.assertFalse(accuracy.check_number(3250, [2750], "2750", "")[0])
        self.assertFalse(accuracy.check_number(3250, [2750], "3250 or 2750", "")[0])
        self.assertFalse(accuracy.check_number(417, [], "rack R-417", "")[0])   # a label is not a number

    def test_split_reply(self):
        self.assertEqual(accuracy.split_reply({"content": "<think>plan</think>\nanswer"}), ("answer", "plan"))
        self.assertEqual(accuracy.split_reply({"content": "answer", "reasoning_content": "plan"}), ("answer", "plan"))
        self.assertEqual(accuracy.split_reply({"content": None, "reasoning_content": "cut"}), ("", "cut"))


class CodeExtractionTest(unittest.TestCase):
    def test_fenced_block_with_the_definition_wins(self):
        content = "```\nidea\n```\n```python\nimport re\ndef f(x):\n    return x\n```\n```python\nprint(f(1))\n```"
        self.assertEqual(accuracy.extract_python_function(content, "f"), "import re\ndef f(x):\n    return x\n")

    def test_unterminated_and_bare_code(self):
        self.assertIn("def f(", accuracy.extract_python_function("```python\ndef f(x):\n    return x", "f"))
        self.assertTrue(accuracy.extract_python_function("Sure.\nimport math\ndef f(x):\n    return 1", "f")
                        .startswith("import math"))

    def test_missing_definition(self):
        self.assertIsNone(accuracy.extract_python_function("```python\ndef g(x):\n    return x\n```", "f"))
        passed, detail, in_reasoning = accuracy.check_coding_answer(accuracy.CODING_TASKS[0], "no code",
                                                                    "def run_length_encode(t): ...")
        self.assertFalse(passed)
        self.assertTrue(in_reasoning)


class SandboxRunnerTest(unittest.TestCase):
    def test_reference_solutions_pass_every_test(self):
        for task in accuracy.CODING_TASKS:
            with self.subTest(task=task.task_id):
                outcome = accuracy.run_python_tests(REFERENCE_SOLUTIONS[task.task_id], task.function_name,
                                                    task.test_cases)
                self.assertTrue(outcome["passed"], outcome["detail"])

    def test_broken_solutions_fail(self):
        for task in accuracy.CODING_TASKS:
            with self.subTest(task=task.task_id):
                outcome = accuracy.run_python_tests(BROKEN_SOLUTIONS[task.task_id], task.function_name, task.test_cases)
                self.assertFalse(outcome["passed"], outcome["detail"])
                self.assertIn("first failure", outcome["detail"])

    def test_modern_type_hints_load_on_the_oldest_python(self):
        source = "def f(x: int | None) -> list[int] | None:\n    return [x]\n"
        outcome = accuracy.run_python_tests(source, "f", (((1,), [1]),), interpreter=sys.executable)
        self.assertTrue(outcome["passed"], outcome["detail"])

    def test_load_errors_and_timeouts(self):
        outcome = accuracy.run_python_tests("def f(:\n", "f", (((1,), 1),))
        self.assertIn("load error", outcome["detail"])
        outcome = accuracy.run_python_tests("def f(x):\n    while True:\n        pass\n", "f", (((1,), 1),),
                                            timeout_seconds=3)
        self.assertFalse(outcome["passed"])
        self.assertIn("timed out", outcome["detail"])
        outcome = accuracy.run_python_tests("def g(x):\n    return x\n", "f", (((1,), 1),))
        self.assertIn("no function named f", outcome["detail"])

    def network_probe_source(self, port):
        return (f"import socket\ndef probe():\n    try:\n        socket.create_connection(('127.0.0.1', {port}), 2)"
                ".close()\n        return 'open'\n    except Exception:\n        return 'blocked'\n")

    def test_network_is_blocked(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        try:
            source = self.network_probe_source(listener.getsockname()[1])
            namespace = {}
            exec(source, namespace)
            self.assertEqual(namespace["probe"](), "open")             # control: the probe works unconfined
            modes = [False] + ([True] if HAS_SANDBOX else [])
            for use_sandbox in modes:
                with self.subTest(sandbox=use_sandbox):
                    outcome = accuracy.run_python_tests(source, "probe", (((), "blocked"),), use_sandbox=use_sandbox)
                    self.assertTrue(outcome["passed"], outcome["detail"])
        finally:
            listener.close()

    @unittest.skipUnless(HAS_SANDBOX, "needs /usr/bin/sandbox-exec")
    def test_writes_outside_the_work_directory_are_blocked(self):
        outside = Path(tempfile.mkdtemp(prefix="qwen4-eval-outside-"))
        try:
            target = outside / "escaped.txt"
            source = (f"def write():\n    try:\n        open({str(target)!r}, 'w').write('x')\n        return 'written'\n"
                      "    except OSError:\n        return 'blocked'\n")
            outcome = accuracy.run_python_tests(source, "write", (((), "blocked"),))
            self.assertTrue(outcome["passed"], outcome["detail"])
            self.assertFalse(target.exists())
            local = "def write():\n    open('local.txt', 'w').write('x')\n    return 'ok'\n"
            self.assertTrue(accuracy.run_python_tests(local, "write", (((), "ok"),))["passed"])
        finally:
            shutil.rmtree(outside, ignore_errors=True)


class HaystackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root, cls.cleanup = haystack_root()
        cls.corpus = accuracy.load_haystack_corpus(cls.root)

    @classmethod
    def tearDownClass(cls):
        if cls.cleanup:
            shutil.rmtree(cls.cleanup, ignore_errors=True)

    def test_planted_lines_land_at_their_depths(self):
        haystack = accuracy.build_haystack(self.corpus, 200_000, 3)
        self.assertLessEqual(len(haystack), 200_000)
        plan = accuracy.needle_plan(7, 50_000, [0.1, 0.5, 0.9], haystack)
        for _, vault, code, _ in plan:
            self.assertNotIn(code, haystack)
            self.assertNotIn(vault.lower(), haystack.lower())
        planted, positions = accuracy.plant_lines(haystack, [(depth, line) for depth, _, _, line in plan])
        for depth, _, _, line in plan:
            self.assertEqual(planted.count(line), 1)
            self.assertAlmostEqual(positions[line], depth, delta=0.02)
            self.assertAlmostEqual(planted.index(line) / len(planted), depth, delta=0.02)
            self.assertEqual(planted[planted.index(line) - 1], "\n")    # on a line of its own
        self.assertEqual(plan, accuracy.needle_plan(7, 50_000, [0.1, 0.5, 0.9], haystack))   # deterministic

    def test_multihop_facts_imply_the_answers(self):
        haystack = accuracy.build_haystack(self.corpus, 300_000, 11)
        facts, questions = accuracy.multihop_plan(20261206, haystack)
        text = "\n".join(line for _, line in facts)
        project = re.search(r"build server of Project (\w+)", questions[0][1]).group(1)
        machine = re.search(rf"Project {project} is the machine named (\w+)", text).group(1)
        rack = re.search(rf"machine named {machine} is mounted in rack (R-\d+)", text).group(1)
        watts = int(re.search(rf"rack {rack} has a power budget of (\d+) watts", text).group(1))
        office = re.search(r"engineers of the (\w+) office", questions[2][1]).group(1)
        engineers = int(re.search(rf"the {office} office has (\d+) engineers", text).group(1))
        devices = int(re.search(rf"engineer at the {office} office was issued (\d+) test devices", text).group(1))
        self.assertEqual(questions[0][2][1], rack)
        self.assertEqual(questions[1][2][1], watts)
        self.assertEqual(questions[2][2][1], engineers * devices)
        for _, _, (_, expected, forbidden), _ in questions:
            self.assertNotIn(expected, forbidden)

    def test_fit_converges_below_the_target(self):
        def build_messages(character_budget):
            return [{"role": "user", "content": accuracy.build_haystack(self.corpus, character_budget, 0)}]
        for target in (3000, 20000, 125000):
            with self.subTest(target=target):
                _, counted = accuracy.fit_haystack_to_tokens(build_messages, target, FakeSplash.token_count)
                self.assertTrue(target * 0.985 <= counted <= target, counted)
        messages, counted = accuracy.fit_haystack_to_tokens(build_messages, 20000, lambda messages: None)
        self.assertIsNone(counted)
        self.assertLessEqual(len(messages[0]["content"]), 20000 * accuracy.FALLBACK_CHARACTERS_PER_TOKEN)


class EndToEndTest(unittest.TestCase):
    """The whole run against the fake server: records, planted failures, salts, seeds, summary, compare."""

    @classmethod
    def setUpClass(cls):
        cls.root, cls.cleanup = haystack_root()
        cls.out_root = Path(tempfile.mkdtemp(prefix="qwen4-eval-runs-"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out_root, ignore_errors=True)
        if cls.cleanup:
            shutil.rmtree(cls.cleanup, ignore_errors=True)

    def run_eval(self, fake, *extra):
        arguments = ["run", "--url", fake.url, "--out-root", str(self.out_root), "--config-label", "qwen4-hybrid",
                     "--needle-contexts", "3000,8000", "--multihop-context", "6000", "--haystack-root", str(self.root),
                     *extra]
        exit_code = accuracy.main(arguments)
        run_directory = max(self.out_root.iterdir(), key=lambda path: path.stat().st_mtime)
        records = [json.loads(line) for line in (run_directory / "results.jsonl").read_text().splitlines()]
        return exit_code, run_directory, records

    def test_full_run_catches_the_planted_failures(self):
        fake = FakeSplash(build_short_replies())
        try:
            exit_code, run_directory, records = self.run_eval(fake)
        finally:
            fake.close()
        self.assertEqual(exit_code, 0)
        by_id = {record["item_id"]: record for record in records}
        self.assertEqual(len(records), 2 * 3 + 3 + len(accuracy.REASONING_TASKS) + len(accuracy.CODING_TASKS))
        self.assertTrue(all(record["status"] == "done" for record in records))
        failures = sorted(item_id for item_id, record in by_id.items() if not record["passed"])
        self.assertEqual(failures, sorted(["needle-3K-depth50", "needle-8K-depth90", "multihop-power-3hop",
                                           "math-modpow", "math-three-bits", "code-rpn"]))
        self.assertTrue(by_id["needle-3K-depth50"]["retrieved_in_reasoning"])
        self.assertIn("cut at max_tokens", by_id["needle-3K-depth50"]["detail"])
        self.assertIn("distractor", by_id["needle-8K-depth90"]["detail"])
        self.assertTrue(by_id["math-three-bits"]["retrieved_in_reasoning"])
        # Context sizes fitted from count_tokens, configuration tags from /status.
        self.assertTrue(2955 <= by_id["needle-3K-depth10"]["counted_prompt_tokens"] <= 3000)
        self.assertEqual(by_id["needle-3K-depth10"]["config_label"], "qwen4-hybrid:turbo-int4")
        self.assertEqual(by_id["needle-3K-depth10"]["build_id"], "src-fake")
        # Requests: effort high, published sampling (no temperature), a seed each, one salt per long-context group,
        # cold first request of each group, cached prefix for the others.
        self.assertTrue(all(body["reasoning_effort"] == "high" and "temperature" not in body and
                            isinstance(body["seed"], int) for body in fake.requests))
        needle_salts = {record["cache_salt"] for record in records if record["group_id"] == "needle-8K"}
        self.assertEqual(len(needle_salts), 1)
        all_group_salts = {record["cache_salt"] for record in records if record["section"] != "short"}
        self.assertEqual(len(all_group_salts), 3)
        self.assertEqual(by_id["needle-8K-depth10"]["cached_tokens"], 0)
        self.assertGreater(by_id["needle-8K-depth50"]["cached_tokens"], 0)
        summary = (run_directory / "summary.md").read_text()
        self.assertIn("**Total: 26/32 passed**", summary)
        self.assertIn("qwen4-hybrid:turbo-int4", summary)
        self.assertIn("FAIL (in reasoning)", summary)
        self.assertNotIn("cache reuse", summary)
        self.assertTrue((run_directory / "replies" / "code-rpn.txt").exists())
        comparison = accuracy.render_comparison([str(run_directory), str(run_directory)])
        self.assertIn("| **total (generated answers)** | 26/32 | 26/32 |", comparison)

    def test_greedy_mode_and_repeats(self):
        fake = FakeSplash(build_short_replies())
        try:
            _, _, records = self.run_eval(fake, "--sections", "short", "--sampling", "greedy", "--short-repeats", "2")
        finally:
            fake.close()
        self.assertEqual(len(records), 2 * (len(accuracy.REASONING_TASKS) + len(accuracy.CODING_TASKS)))
        self.assertTrue(all(body.get("temperature") == 0 for body in fake.requests))
        first, second = (next(record for record in records if record["item_id"] == f"math-ages#{repeat}")
                         for repeat in (1, 2))
        self.assertNotEqual(first["seed"], second["seed"])

    def test_time_budget_skips_and_cache_reuse_is_flagged(self):
        fake = FakeSplash(build_short_replies(), report_cache_on_first_request=True)
        try:
            _, run_directory, records = self.run_eval(fake, "--time-budget-seconds", "0")
            self.assertTrue(all(record["status"] == "skipped" for record in records))
            self.assertEqual(fake.requests, [])
            _, run_directory, records = self.run_eval(fake, "--sections", "needle", "--needle-contexts", "3000")
        finally:
            fake.close()
        self.assertIn("cache reuse", (run_directory / "summary.md").read_text())

    def test_logit_probe_and_paired_comparison(self):
        run_directories = []
        for shift in (0.0, -1.0):
            fake = FakeSplash(build_short_replies(), judgment_logit_shift=shift)
            try:
                exit_code, run_directory, records = self.run_eval(fake, "--sections", "logits",
                                                                  "--logit-contexts", "3000,8000")
            finally:
                fake.close()
            self.assertEqual(exit_code, 0)
            run_directories.append(str(run_directory))
            self.assertEqual(len(records), 6)
            self.assertTrue(all(record["status"] == "done" for record in records), records)
            self.assertTrue(all(set(body) <= FakeSplash.JUDGMENT_FIELDS for body in fake.requests))
            self.assertEqual(len({body["cache_salt"] for body in fake.requests if "8K" in body["id"]}), 1)
            by_id = {record["item_id"]: record for record in records}
            self.assertEqual(by_id["logits-8K-depth90"]["rank"], 2)                  # the planted rank-2 result
            self.assertFalse(by_id["logits-8K-depth90"]["passed"])
            self.assertTrue(by_id["logits-3K-depth50"]["passed"])
            self.assertEqual(len(set(by_id["logits-3K-depth10"]["option_codes"])), 16)
            self.assertEqual(by_id["logits-3K-depth10"]["option_codes"][by_id["logits-3K-depth10"]["correct_index"]],
                             by_id["logits-3K-depth10"]["expected"])
            self.assertTrue(2900 <= by_id["logits-3K-depth10"]["counted_prompt_tokens"] <= 3000)
        summary = (Path(run_directories[0]) / "summary.md").read_text()
        self.assertIn("## Logit probe", summary)
        self.assertIn("logit probe (rank 1) 5/6", summary)
        comparison = accuracy.render_comparison(run_directories)
        self.assertIn("paired against", comparison)
        self.assertIn("-1.000 /", comparison)                                     # margin change of the shift
        mean_kl = float(re.search(r"Mean KL against the reference: \S+ ([0-9.e+-]+)", comparison).group(1))
        self.assertGreater(mean_kl, 0)
        self.assertEqual(accuracy.render_comparison(run_directories[:1] * 2).count("+0.000 / 0.00e+00"), 6)

    def test_lower_effort_is_refused(self):
        with self.assertRaises(SystemExit):
            accuracy.parse_arguments(["run", "--url", "u", "--out-root", "o", "--reasoning-effort", "low"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
