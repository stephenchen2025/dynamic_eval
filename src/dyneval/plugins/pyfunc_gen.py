"""Model-free generators for ``pyfunc`` refresh.

Two sources of genuinely new items, both deterministic given an RNG:

* **Input generators** (``INPUT_GENS``) for every seed task: fresh visible and
  hidden test inputs each round. Expected values come from running the
  reference solution, so no model or human labelling is involved.
* **Parameterised task families** (``FAMILIES``): each family is a task
  template with sampled constants (divisors, shift, base, window, separators,
  output format). The canonical instance uses the famous constants (3/5
  Fizz/Buzz, ROT13, binary, ...) that are most likely to be memorised;
  resampling produces a task with different correct outputs, in the spirit of
  GSM-Symbolic's templates. Because resampled constants can also change
  difficulty, each family's resampling shift is estimated in calibration.
"""
from __future__ import annotations

import random
import string
from typing import Any, Callable

# ---- shared vocabularies ---------------------------------------------------------------
WORDS = ["alpha", "beta", "gamma", "delta", "river", "stone", "cloud", "tiger", "maple", "orbit",
         "pixel", "quartz", "ember", "lotus", "nova", "cedar", "harbor", "signal", "vector", "matrix",
         "the", "a", "and", "of", "to", "in", "on", "it"]
LABELS = ["Fizz", "Buzz", "Ping", "Pong", "Zap", "Bop", "Tick", "Tock", "Hop", "Skip"]
KEYS = ["id", "page", "limit", "size", "x", "y", "n", "k", "q", "v"]


def _words(rng: random.Random, lo: int, hi: int) -> list[str]:
    return [rng.choice(WORDS) for _ in range(rng.randint(lo, hi))]


def _sentence(rng: random.Random, lo: int = 0, hi: int = 8) -> str:
    out = []
    for w in _words(rng, lo, hi):
        r = rng.random()
        w = w.upper() if r < 0.15 else w.capitalize() if r < 0.35 else w
        if rng.random() < 0.25:
            w += rng.choice([",", "!", "?", ".", "'s", "-"])
        out.append(w)
    return " ".join(out)


def to_roman(n: int) -> str:
    table = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"),
             (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, r in table:
        while n >= v:
            out += r
            n -= v
    return out


def _balanced(rng: random.Random, depth: int = 0) -> str:
    if depth > 3 or rng.random() < 0.3:
        return rng.choice(["", "a", "b"])
    o, c = rng.choice([("(", ")"), ("[", "]"), ("{", "}")])
    return o + _balanced(rng, depth + 1) + c + _balanced(rng, depth + 1)


def _nested(rng: random.Random, depth: int = 0) -> list:
    out: list = []
    for _ in range(rng.randint(0, 3)):
        if depth < 3 and rng.random() < 0.35:
            out.append(_nested(rng, depth + 1))
        else:
            out.append(rng.randint(0, 9))
    return out


def _runs(rng: random.Random, alphabet: str = "abc1") -> str:
    return "".join(rng.choice(alphabet) * rng.randint(1, 4) for _ in range(rng.randint(0, 5)))


def _duration(rng: random.Random) -> str:
    parts = []
    for unit in "hms":
        if rng.random() < 0.5:
            parts.append(f"{rng.randint(0, 99)}{unit}")
    return "".join(parts)


def _palindromeish(rng: random.Random) -> str:
    if rng.random() < 0.5:
        half = "".join(rng.choice("abcde ,.!'") for _ in range(rng.randint(0, 6)))
        mid = rng.choice(["", rng.choice("xyz")])
        s = half + mid + half[::-1]
        return "".join(ch.upper() if rng.random() < 0.3 else ch for ch in s)
    return "".join(rng.choice("abcdeAB ,!") for _ in range(rng.randint(0, 9)))


# Each generator returns the argument list for one call.
INPUT_GENS: dict[str, Callable[[random.Random], list]] = {
    "reverse_words": lambda r: [rng_join(r, _words(r, 1, 6))],
    "is_palindrome": lambda r: [_palindromeish(r)],
    "fizzbuzz": lambda r: [r.randint(0, 30)],
    "second_largest": lambda r: [[r.randint(-10, 10) for _ in range(r.randint(0, 7))]],
    "run_length_encode": lambda r: [_runs(r)],
    "merge_intervals": lambda r: [[[s, s + r.randint(0, 6)] for s in (r.randint(0, 20) for _ in range(r.randint(0, 5)))]],
    "roman_to_int": lambda r: [to_roman(r.randint(1, 3999))],
    "int_to_roman": lambda r: [r.randint(1, 3999)],
    "balanced_brackets": lambda r: [_balanced(r) if r.random() < 0.5 else
                                    "".join(r.choice("()[]{}ab") for _ in range(r.randint(0, 8)))],
    "flatten": lambda r: [_nested(r)],
    "gcd_list": lambda r: (lambda g: [[g * r.randint(1, 20) for _ in range(r.randint(1, 4))]])(r.randint(1, 12)),
    "is_prime": lambda r: [r.randint(-3, 5000)],
    "digit_root": lambda r: [r.randint(0, 10**9)],
    "parse_duration": lambda r: [_duration(r)],
    "longest_common_prefix": lambda r: (lambda p: [[] if r.random() < 0.1 else
                                                   [p + "".join(r.choice("xyz") for _ in range(r.randint(0, 3)))
                                                    for _ in range(r.randint(1, 4))]])(
        "".join(r.choice("ab") for _ in range(r.randint(0, 4)))),
    "matrix_transpose": lambda r: (lambda rows, cols: [[[r.randint(0, 9) for _ in range(cols)] for _ in range(rows)]])(
        r.randint(1, 4), r.randint(1, 4)),
    "count_unique_words": lambda r: [_sentence(r)],
    "slugify": lambda r: [_sentence(r, 1, 6)],
    "word_frequencies": lambda r: [_sentence(r)],
    "longest_word": lambda r: [_sentence(r)],
}


def rng_join(rng: random.Random, words: list[str]) -> str:
    seps = [" ", " ", "  ", "\t", " \n "]
    lead = rng.choice(["", "", " ", "  "])
    tail = rng.choice(["", "", " ", "\n"])
    return lead + "".join(w + (rng.choice(seps) if i < len(words) - 1 else "") for i, w in enumerate(words)) + tail


# ---- parameterised families ------------------------------------------------------------

class Family:
    """A task template with sampled constants. ``reference`` is generated code;
    ``doc`` must describe exactly what the reference does."""
    id: str
    params: list[str]
    tags: list[str]
    difficulty: float
    default: dict[str, Any]

    def sample(self, rng: random.Random) -> dict[str, Any]: ...
    def doc(self, fp: dict) -> str: ...
    def reference(self, fp: dict) -> str: ...
    def gen(self, rng: random.Random, fp: dict) -> list: ...
    def edge(self, fp: dict) -> list[list]: ...


class DivisorWords(Family):
    id, params, tags, difficulty = "divisor_words", ["n"], ["family", "lists"], -1.0
    default = {"a": 3, "b": 5, "w1": "Fizz", "w2": "Buzz"}

    def sample(self, rng):
        while True:
            a, b = sorted(rng.sample(range(2, 10), 2))
            if b % a:
                break
        w1, w2 = rng.sample(LABELS, 2)
        return {"a": a, "b": b, "w1": w1, "w2": w2}

    def doc(self, fp):
        return (f"Return a list of strings for the integers 1..n: '{fp['w1']}{fp['w2']}' for multiples of both "
                f"{fp['a']} and {fp['b']}, '{fp['w1']}' for other multiples of {fp['a']}, '{fp['w2']}' for other "
                f"multiples of {fp['b']}, and the number itself (as a string) otherwise.")

    def reference(self, fp):
        return ("def divisor_words(n):\n    out = []\n    for i in range(1, n + 1):\n"
                f"        s = ({fp['w1']!r} if i % {fp['a']} == 0 else '') + ({fp['w2']!r} if i % {fp['b']} == 0 else '')\n"
                "        out.append(s or str(i))\n    return out\n")

    def gen(self, rng, fp):
        return [rng.randint(fp["b"], min(60, max(fp["b"] + 1, 2 * fp["a"] * fp["b"])))]

    def edge(self, fp):
        return [[0], [fp["a"] * fp["b"]]]


class ShiftCipher(Family):
    id, params, tags, difficulty = "shift_cipher", ["text"], ["family", "strings"], -0.5
    default = {"shift": 13, "direction": "forward"}

    def sample(self, rng):
        return {"shift": rng.randint(1, 25), "direction": rng.choice(["forward", "backward"])}

    def doc(self, fp):
        return (f"Shift every ASCII letter in `text` {fp['shift']} places {fp['direction']} in the alphabet, wrapping "
                "around at the ends and keeping its case. Leave every other character unchanged.")

    def reference(self, fp):
        k = fp["shift"] if fp["direction"] == "forward" else -fp["shift"]
        return ("def shift_cipher(text):\n    out = []\n    for c in text:\n"
                f"        if 'a' <= c <= 'z':\n            out.append(chr((ord(c) - 97 + ({k})) % 26 + 97))\n"
                f"        elif 'A' <= c <= 'Z':\n            out.append(chr((ord(c) - 65 + ({k})) % 26 + 65))\n"
                "        else:\n            out.append(c)\n    return ''.join(out)\n")

    def gen(self, rng, fp):
        return [_sentence(rng, 1, 5) + rng.choice(["", " 42", "!", " z-A"])]

    def edge(self, fp):
        return [[""], ["Zz-Aa 09!"]]


class ToBase(Family):
    id, params, tags, difficulty = "to_base", ["n"], ["family", "math"], 0.0
    default = {"base": 2, "upper": True}

    def sample(self, rng):
        return {"base": rng.choice([b for b in range(2, 17) if b != 10]), "upper": rng.random() < 0.5}

    def doc(self, fp):
        b = fp["base"]
        digits = (f"the digits 0-{b - 1}" if b <= 10 else
                  f"the digits 0-9 followed by {'uppercase' if fp['upper'] else 'lowercase'} letters for the values 10 and up")
        return (f"Return the base-{b} representation of the non-negative integer `n` as a string, using {digits}, "
                "with no prefix and no leading zeros; 0 is written '0'.")

    def reference(self, fp):
        digits = "0123456789ABCDEF" if fp["upper"] else "0123456789abcdef"
        return (f"def to_base(n):\n    if n == 0:\n        return '0'\n    out = ''\n    while n:\n"
                f"        out = {digits!r}[n % {fp['base']}] + out\n        n //= {fp['base']}\n    return out\n")

    def gen(self, rng, fp):
        return [rng.choice([rng.randint(0, 50), rng.randint(0, 10**6)])]

    def edge(self, fp):
        return [[0], [fp["base"]], [fp["base"] ** 2 - 1]]


class WindowStat(Family):
    id, params, tags, difficulty = "window_stat", ["nums"], ["family", "lists"], 0.0
    default = {"w": 3, "agg": "sum"}

    def sample(self, rng):
        return {"w": rng.randint(2, 5), "agg": rng.choice(["sum", "max", "min"])}

    def doc(self, fp):
        return (f"Return a list with the {fp['agg']} of every window of {fp['w']} consecutive elements of the list "
                f"`nums`, in order. If `nums` has fewer than {fp['w']} elements, return an empty list.")

    def reference(self, fp):
        return (f"def window_stat(nums):\n    return [{fp['agg']}(nums[i:i + {fp['w']}]) "
                f"for i in range(len(nums) - {fp['w']} + 1)]\n")

    def gen(self, rng, fp):
        return [[rng.randint(-20, 20) for _ in range(rng.randint(fp["w"], 10))]]

    def edge(self, fp):
        return [[[]], [list(range(fp["w"] - 1))]]


class ParsePairs(Family):
    id, params, tags, difficulty = "parse_pairs", ["text"], ["family", "parsing"], 0.5
    default = {"pair_sep": "&", "kv_sep": "="}

    def sample(self, rng):
        return {"pair_sep": rng.choice([";", ",", "&", "|"]), "kv_sep": rng.choice(["=", ":"])}

    def doc(self, fp):
        return (f"`text` holds key{fp['kv_sep']}value pairs separated by '{fp['pair_sep']}', where every value is an "
                "integer. Return a dict mapping each key to its integer value. Skip empty pairs; if a key appears "
                "more than once, the last value wins.")

    def reference(self, fp):
        return (f"def parse_pairs(text):\n    out = {{}}\n    for part in text.split({fp['pair_sep']!r}):\n"
                f"        if not part:\n            continue\n        k, v = part.split({fp['kv_sep']!r}, 1)\n"
                "        out[k] = int(v)\n    return out\n")

    def gen(self, rng, fp):
        parts = []
        for _ in range(rng.randint(0, 5)):
            parts.append("" if rng.random() < 0.15 else f"{rng.choice(KEYS)}{fp['kv_sep']}{rng.randint(-99, 999)}")
        return [fp["pair_sep"].join(parts)]

    def edge(self, fp):
        return [[""], [f"a{fp['kv_sep']}1{fp['pair_sep']}{fp['pair_sep']}a{fp['kv_sep']}2"]]


class EncodeRuns(Family):
    id, params, tags, difficulty = "encode_runs", ["s"], ["family", "strings"], 0.0
    default = {"order": "char_count", "sep": ""}

    def sample(self, rng):
        return {"order": rng.choice(["char_count", "count_char"]), "sep": rng.choice(["", "-", ",", " "])}

    def _example(self, fp):
        g = ["a2", "b1"] if fp["order"] == "char_count" else ["2a", "1b"]
        return fp["sep"].join(g)

    def doc(self, fp):
        part = "the character followed by k" if fp["order"] == "char_count" else "k followed by the character"
        join = f"joined with {fp['sep']!r}" if fp["sep"] else "concatenated with nothing in between"
        return (f"Run-length encode `s`: each maximal run of one character repeated k times becomes {part}, and the "
                f"encoded runs are {join}. For example 'aab' becomes {self._example(fp)!r}.")

    def reference(self, fp):
        fmt = "s[i] + str(j - i)" if fp["order"] == "char_count" else "str(j - i) + s[i]"
        return ("def encode_runs(s):\n    groups = []\n    i = 0\n    while i < len(s):\n        j = i\n"
                "        while j < len(s) and s[j] == s[i]:\n            j += 1\n"
                f"        groups.append({fmt})\n        i = j\n    return {fp['sep']!r}.join(groups)\n")

    def gen(self, rng, fp):
        return [_runs(rng, "abcxyz")]

    def edge(self, fp):
        return [[""], ["z"]]


FAMILIES: dict[str, Family] = {f.id: f for f in (DivisorWords(), ShiftCipher(), ToBase(), WindowStat(),
                                                    ParsePairs(), EncodeRuns())}


def fresh_inputs(gen: Callable[[random.Random], list], rng: random.Random, n: int,
                 avoid: set[str] | None = None, max_tries: int = 200) -> list[list]:
    """``n`` distinct argument lists, avoiding any whose repr is in ``avoid``."""
    seen = set(avoid or ())
    out: list[list] = []
    tries = 0
    while len(out) < n and tries < max_tries:
        tries += 1
        args = gen(rng)
        key = repr(args)
        if key in seen:
            continue
        seen.add(key)
        out.append(args)
    return out


# ---- combinatorial surface pools (for renames) -------------------------------------------
NAME_ADJ = ["raw", "input", "given", "src", "user", "first", "target", "current", "base", "in"]
NAME_NOUN = ["value", "data", "items", "seq", "arg", "obj", "payload", "record", "entry", "source", "sample", "blob"]
FUNC_VERB = ["compute", "process", "handle", "evaluate", "resolve", "derive", "build", "transform"]
FUNC_NOUN = ["result", "answer", "output", "value", "response"]


def identifier_pool() -> list[str]:
    return [f"{a}_{n}" for a in NAME_ADJ for n in NAME_NOUN] + list(NAME_NOUN)


def function_pool() -> list[str]:
    return [f"{v}_{n}" for v in FUNC_VERB for n in FUNC_NOUN]


assert all(s.isidentifier() for s in identifier_pool() + function_pool())
assert not (set(string.ascii_letters) & set(identifier_pool()))
