"""Compare Quranic roots (3- and 4-letter) with 3- and 4-letter tokens in our BPE vocab.

Matching is done two ways:
  exact      - token letters == root letters
  normalized - hamza/alef variants unified (أ إ آ ٱ ء ؤ ئ -> ا/و/ي seats collapsed), ى -> ي
Tokens are stripped of their leading space (word-start marker) before comparison.
"""
import json
import re
from collections import Counter
from pathlib import Path

VOCAB = Path("tokenizer_simple_clean/vocab.json")
ROOTS = Path("data/quran_roots.json")
REPORT = Path("data/root_vs_vocab.json")

ARABIC_LETTERS = re.compile(r"^[\u0621-\u064A\u0671]+$")
DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ء": "ا",
                      "ؤ": "ا", "ئ": "ا", "ى": "ي"})


def norm(s):
    return DIACRITICS.sub("", s).translate(NORM)


vocab = json.loads(VOCAB.read_text(encoding="utf-8"))
roots = json.loads(ROOTS.read_text(encoding="utf-8"))

# vocab tokens: letters only, record whether they start a word (leading space)
tokens = {}
for tid, s in vocab.items():
    core = s.lstrip(" ")
    if core and ARABIC_LETTERS.match(core):
        tokens.setdefault(core, []).append((int(tid), s.startswith(" ")))

result = {}
for n in (3, 4):
    toks = {t: v for t, v in tokens.items() if len(t) == n}
    rts = {r: d for r, d in roots.items() if len(r) == n}
    norm_roots = {}
    for r in rts:
        norm_roots.setdefault(norm(r), []).append(r)

    exact = sorted(set(toks) & set(rts), key=lambda r: -rts[r]["count"])
    normalized = {t: norm_roots[norm(t)] for t in toks
                  if t not in rts and norm(t) in norm_roots}
    non_root = sorted(t for t in toks if t not in rts and t not in normalized)
    # roots appearing anywhere inside any vocab token (e.g. 'علم' inside ' العلم')
    inside = [r for r in rts if any(r in t for t in tokens)]

    result[n] = {
        "vocab_tokens": len(toks),
        "roots": len(rts),
        "exact_matches": exact,
        "normalized_matches": normalized,
        "non_root_tokens": non_root,
        "roots_inside_any_token": len(inside),
    }

    m = len(exact) + len(normalized)
    print(f"\n=== {n}-letter ===")
    print(f"vocab tokens: {len(toks)}   roots: {len(rts)}")
    print(f"tokens that ARE a root: exact {len(exact)} + normalized {len(normalized)} = {m}"
          f"  ({m / max(len(toks), 1):.1%} of tokens, {m / len(rts):.1%} of roots)")
    print(f"tokens that are NOT a root: {len(non_root)}")
    print(f"roots found inside some token (any length): {len(inside)} ({len(inside)/len(rts):.1%})")
    print("exact matches:", " ".join(exact))
    if normalized:
        print("normalized:", " ".join(f"{t}~{'/'.join(r)}" for t, r in normalized.items()))
    print("non-root examples:", " ".join(non_root[:40]))

    covered_freq = sum(rts[r]["count"] for r in exact) + \
        sum(rts[r]["count"] for rs in normalized.values() for r in rs)
    total_freq = sum(d["count"] for d in rts.values())
    print(f"matched roots cover {covered_freq:,}/{total_freq:,} root occurrences "
          f"({covered_freq / total_freq:.1%})")

length_dist = Counter(len(t) for t in tokens)
print("\nvocab Arabic-letter tokens by length:", dict(sorted(length_dist.items())))
REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
