"""Build an Arabic root dictionary from the Quranic Arabic Corpus morphology
(mustafa0x/quran-morphology, a corrected version of corpus.quran.com v0.4).

Input line format:  sura:aya:word:segment <TAB> form <TAB> POS <TAB> features
   e.g.  1:1:3:2  رَّحْمَٰنِ  N  ROOT:رحم|LEM:رَحْمٰن|MS|GEN|ADJ

Output: data/quran_roots.json
   { root: {"count": occurrences, "lemmas": {lemma: count}, "forms": [...]} }
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path("data/quran-morphology.txt")
OUT = Path("data/quran_roots.json")

roots = defaultdict(lambda: {"count": 0, "lemmas": Counter(), "forms": set()})
segments = rooted_segments = 0
words, rooted_words = set(), set()

for line in SRC.read_text(encoding="utf-8").splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    loc, form, _pos, feats = line.split("\t")
    word_id = loc.rsplit(":", 1)[0]
    segments += 1
    words.add(word_id)
    f = dict(x.split(":", 1) for x in feats.split("|") if ":" in x)
    if "ROOT" not in f:
        continue
    rooted_segments += 1
    rooted_words.add(word_id)
    r = roots[f["ROOT"]]
    r["count"] += 1
    if "LEM" in f:
        r["lemmas"][f["LEM"]] += 1
    r["forms"].add(form)

out = {
    root: {"count": d["count"],
           "lemmas": dict(d["lemmas"].most_common()),
           "forms": sorted(d["forms"])}
    for root, d in sorted(roots.items(), key=lambda kv: -kv[1]["count"])
}
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

lemmas = {l for d in out.values() for l in d["lemmas"]}
by_len = Counter(len(r) for r in out)
print(f"segments: {segments:,}  words: {len(words):,}")
print(f"words with a root: {len(rooted_words):,} ({len(rooted_words)/len(words):.1%})")
print(f"\nUNIQUE ROOTS: {len(out):,}")
print("by root length:", dict(sorted(by_len.items())))
print(f"lemmas derived from roots: {len(lemmas):,}")
print(f"roots occurring once (hapax): {sum(d['count'] == 1 for d in out.values())}")
print("\ntop 10 roots:")
for root, d in list(out.items())[:10]:
    print(f"  {root}  {d['count']:5d}  {list(d['lemmas'])[:4]}")
