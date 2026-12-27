"""Build a morphology-aware Arabic vocabulary and tokenizer driven by our Quran corpus.

No BPE is used. The vocabulary combines:
  1. Special tokens: <pad>, <unk>, <bos>, <eos>
  2. Whitespace: space (' ') and newline ('\\n')
  3. Core Arabic alphabet (36 letters)
  4. All 1,651 Quranic roots from data/quran_roots.json (ROOT:<root>)
  5. Quranic morphological prefixes (PREF:<str>)
  6. Quranic morphological suffixes (SUFF:<str>)
  7. Unrooted function words/particles (FUNC:<str>, len >= 2)
  8. Root-slot morphological templates (PAT:<tpl>) derived from quran-morphology.txt

Usage:
    python morph_tokenizer.py --out tokenizer_morph
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path("data")
UTHMANI_PATH = DATA_DIR / "quran-uthmani.txt"
SIMPLE_CLEAN_PATH = DATA_DIR / "quran-simple-clean (1).txt"
MORPH_PATH = DATA_DIR / "quran-morphology.txt"
ROOTS_PATH = DATA_DIR / "quran_roots.json"

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
WHITESPACE_TOKENS = [" ", "\n"]
ARABIC_ALPHABET = list("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىي")  # 36 core letters

WAQF_RE = re.compile(r"[\u06D6-\u06ED\u06DE\u06E9]+")
WAQF_FULL_RE = re.compile(r"^[\u06D6-\u06ED\u06DE\u06E9]+$")
DIAC_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640\u06DF\u06E0\u06E2\u06E5\u06E6\u06EA-\u06ED\u0653\u0654\u0655]")
BASMALA = ["بسم", "الله", "الرحمن", "الرحيم"]
SKEL_TRANS = str.maketrans("أإآؤئءىة", "اااااايه")
CHUNK_RE = re.compile(r"\S+|\s+")


def uth_to_clean_guess(s):
    s = s.replace("وٰ", "ا").replace("ىٰ", "ى").replace("ٰ", "ا").replace("ٱ", "ا").replace("ـ", "")
    s = s.replace("ءَا", "آ").replace("ـَٔا", "آ").replace("ءا", "آ")
    return DIAC_RE.sub("", s)


def skel(s):
    return uth_to_clean_guess(s).translate(SKEL_TRANS)


def make_template(stem, root):
    """Align root letters to stem via LCS DP, replacing matched positions with {1}..{k}."""
    m, n = len(stem), len(root)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            if stem[i] == root[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    i = j = 0
    out = []
    while i < m:
        if j < n and stem[i] == root[j] and dp[i][j] == 1 + dp[i + 1][j + 1]:
            out.append(f"{{{j + 1}}}")
            i += 1
            j += 1
        elif j < n and dp[i][j] == dp[i][j + 1]:
            j += 1
        else:
            out.append(stem[i])
            i += 1
    return "".join(out)


def apply_template(root, tpl):
    out = tpl
    for idx, ch in enumerate(root, 1):
        out = out.replace(f"{{{idx}}}", ch)
    return out


def decode_pieces(pieces, skip_special_tokens=True):
    """Reconstruct surface text from a sequence of token strings."""
    out = []
    i = 0
    n = len(pieces)
    specials = {"<pad>", "<bos>", "<eos>"}
    while i < n:
        tok = pieces[i]
        if skip_special_tokens and tok in specials:
            i += 1
            continue
        if tok.startswith("ROOT:"):
            root = tok[5:]
            if i + 1 < n and pieces[i + 1].startswith("PAT:"):
                out.append(apply_template(root, pieces[i + 1][4:]))
                i += 2
            else:
                out.append(root)
                i += 1
        elif tok.startswith("PREF:"):
            out.append(tok[5:])
            i += 1
        elif tok.startswith("SUFF:"):
            out.append(tok[5:])
            i += 1
        elif tok.startswith("FUNC:"):
            out.append(tok[5:])
            i += 1
        elif tok.startswith("PAT:"):
            out.append(tok[4:])
            i += 1
        else:
            out.append(tok)
            i += 1
    return "".join(out)


def load_quran_sources():
    uth_keys = []
    uth = {}
    for line in UTHMANI_PATH.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        s, a, txt = line.split("|", 2)
        key = (int(s), int(a))
        uth_keys.append(key)
        uth[key] = txt.strip()

    simp_lines = [
        line.strip()
        for line in SIMPLE_CLEAN_PATH.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if len(simp_lines) != len(uth_keys):
        raise ValueError(f"Line count mismatch: simple={len(simp_lines)} vs uthmani={len(uth_keys)}")
    simp = dict(zip(uth_keys, simp_lines))

    morph = defaultdict(lambda: defaultdict(list))
    for line in MORPH_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        loc, form, pos, feats = line.split("\t")
        s, a, w, _seg = map(int, loc.split(":"))
        morph[(s, a)][w].append((form, pos, feats))

    roots_json = json.loads(ROOTS_PATH.read_text(encoding="utf-8"))
    return uth_keys, uth, simp, morph, roots_json


def verify_uthmani_alignment(uth_keys, uth, morph):
    exact_v = no_waqf_v = char_id = total_w = 0
    for key in uth_keys:
        m_words = ["".join(f for f, _, _ in morph[key][w]) for w in sorted(morph[key])]
        u_raw = uth[key].split()
        u_words = [w for w in u_raw if not WAQF_FULL_RE.match(w)]
        if len(u_raw) == len(m_words):
            exact_v += 1
        if len(u_words) == len(m_words):
            no_waqf_v += 1
            for mw, uw in zip(m_words, u_words):
                total_w += 1
                if mw == uw:
                    char_id += 1
    return {
        "total_verses": len(uth_keys),
        "uthmani_raw_verse_matches": exact_v,
        "uthmani_nowaqf_verse_matches": no_waqf_v,
        "uthmani_aligned_word_identity": char_id,
        "uthmani_aligned_word_total": total_w,
    }


def parse_segs(segs):
    prefs, stems, suffs = [], [], []
    for form, pos, feats in segs:
        parts = feats.split("|")
        tags = set(parts)
        fdict = {x.split(":", 1)[0]: x.split(":", 1)[1] for x in parts if ":" in x}
        if "PREF" in tags:
            prefs.append((form, pos, fdict, tags))
        elif "SUFF" in tags:
            suffs.append((form, pos, fdict, tags))
        else:
            stems.append((form, pos, fdict, tags))
    return prefs, stems, suffs


def align_verse(s_words, m_words):
    """Monotone DP alignment between simple-clean words and morphology word entries."""
    n, m = len(s_words), len(m_words)
    if n == m:
        return [([s_words[i]], [m_words[i]]) for i in range(n)]

    s_sk = [skel(w) for w in s_words]
    m_sk = [skel("".join(f for f, _, _ in segs)) for segs in m_words]

    def sim(a, b):
        if a == b:
            return 0
        la, lb = len(a), len(b)
        if abs(la - lb) > 4:
            return 10 + abs(la - lb)
        prev = list(range(lb + 1))
        for i, ca in enumerate(a, 1):
            cur = [i] + [0] * lb
            for j, cb in enumerate(b, 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            prev = cur
        return prev[lb]

    inf = 10**9
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    bt = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if dp[i][j] == inf:
                continue
            if i < n and j < m:
                c = dp[i][j] + sim(s_sk[i], m_sk[j])
                if c < dp[i + 1][j + 1]:
                    dp[i + 1][j + 1] = c
                    bt[i + 1][j + 1] = (1, 1)
            if i + 1 < n and j < m:
                c = dp[i][j] + sim(s_sk[i] + s_sk[i + 1], m_sk[j]) + 1
                if c < dp[i + 2][j + 1]:
                    dp[i + 2][j + 1] = c
                    bt[i + 2][j + 1] = (2, 1)
            if i < n and j + 1 < m:
                c = dp[i][j] + sim(s_sk[i], m_sk[j] + m_sk[j + 1]) + 1
                if c < dp[i + 1][j + 2]:
                    dp[i + 1][j + 2] = c
                    bt[i + 1][j + 2] = (1, 2)

    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        di, dj = bt[i][j]
        pairs.append((s_words[i - di:i], m_words[j - dj:j]))
        i -= di
        j -= dj
    pairs.reverse()
    return pairs


def split_surface_by_morph(sw, segs):
    """Map simple-clean surface word sw onto (prefix strings, stem string, suffix strings, root)."""
    prefs, stems, suffs = parse_segs(segs)
    rem = sw
    pref_strs = []
    for form, _pos, fdict, _tags in prefs:
        g = uth_to_clean_guess(form)
        if g == "ال" and rem.startswith("ال") and len(rem) > 2:
            pref_strs.append("ال")
            rem = rem[2:]
        elif g == "ل" and rem.startswith("لل") and fdict.get("LEM") == "ل" and len(rem) > 1:
            pref_strs.append("ل")
            rem = rem[1:]
        elif g == "ال" and pref_strs and pref_strs[-1] == "ل" and rem.startswith("ل") and len(rem) > 1:
            pref_strs.append("ل")
            rem = rem[1:]
        elif g and rem.startswith(g) and len(rem) > len(g):
            pref_strs.append(g)
            rem = rem[len(g):]
        elif len(g) == 1 and len(rem) > 1 and skel(rem[0]) == skel(g):
            pref_strs.append(rem[0])
            rem = rem[1:]
        else:
            return None

    suff_strs = []
    for form, _pos, _fdict, _tags in reversed(suffs):
        g = uth_to_clean_guess(form)
        if not g:
            continue
        cands = [g] + ([g.replace("ى", "ي")] if "ى" in g else [])
        matched = next((c for c in cands if rem.endswith(c) and len(rem) > len(c)), None)
        if matched:
            suff_strs.append(matched)
            rem = rem[:-len(matched)]
        else:
            return None
    suff_strs.reverse()

    if not rem:
        return None
    root = next((fdict["ROOT"] for _, _, fdict, _ in stems if "ROOT" in fdict), None)
    return tuple(pref_strs), rem, tuple(suff_strs), root


def build_pieces(pref_strs, stem_str, suff_strs, root):
    pieces = [f"PREF:{p}" for p in pref_strs]
    if root is not None:
        pieces.append(f"ROOT:{root}")
        tpl = make_template(stem_str, root)
        if tpl not in ("{1}{2}{3}", "{1}{2}{3}{4}"):
            pieces.append(f"PAT:{tpl}")
    else:
        if len(stem_str) >= 2:
            pieces.append(f"FUNC:{stem_str}")
        else:
            pieces.append(stem_str)
    pieces.extend(f"SUFF:{s}" for s in suff_strs)
    return tuple(pieces)


def token_category(tok):
    if tok in SPECIAL_TOKENS:
        return "SPECIAL"
    if tok in WHITESPACE_TOKENS:
        return "WS"
    if len(tok) == 1:
        return "ALPHA"
    if ":" in tok:
        return tok.split(":", 1)[0]
    return "OTHER"


class MorphTokenizer:
    def __init__(self, vocab, lexicon, roots, meta=None):
        self.vocab = dict(vocab)
        self.tok2id = {s: i for i, s in self.vocab.items()}
        self.lexicon = dict(lexicon)
        self.roots = set(roots)
        self.meta = dict(meta or {})

    def encode_pieces(self, text, add_special_tokens=False):
        pieces = []
        if add_special_tokens:
            pieces.append("<bos>")
        for chunk in CHUNK_RE.findall(text):
            if chunk[0].isspace():
                for ch in chunk:
                    pieces.append(ch if ch in self.tok2id else "<unk>")
            elif chunk in self.lexicon and all(p in self.tok2id for p in self.lexicon[chunk]):
                pieces.extend(self.lexicon[chunk])
            elif f"ROOT:{chunk}" in self.tok2id:
                pieces.append(f"ROOT:{chunk}")
            else:
                for ch in chunk:
                    pieces.append(ch if ch in self.tok2id else "<unk>")
        if add_special_tokens:
            pieces.append("<eos>")
        return pieces

    def encode(self, text, add_special_tokens=False):
        unk_id = self.tok2id["<unk>"]
        return [self.tok2id.get(p, unk_id) for p in self.encode_pieces(text, add_special_tokens)]

    def decode(self, ids, skip_special_tokens=True):
        pieces = [self.vocab[i] for i in ids]
        return decode_pieces(pieces, skip_special_tokens=skip_special_tokens)

    def save(self, out_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "vocab.json").write_text(
            json.dumps({str(i): s for i, s in self.vocab.items()}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        (out_dir / "vocab.txt").write_text(
            "\n".join(f"{i}\t{s!r}\t{token_category(s)}" for i, s in self.vocab.items()) + "\n",
            encoding="utf-8",
        )
        (out_dir / "lexicon.json").write_text(
            json.dumps(self.lexicon, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        (out_dir / "meta.json").write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, out_dir):
        out_dir = Path(out_dir)
        raw_vocab = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))
        vocab = {int(i): s for i, s in raw_vocab.items()}
        lexicon = json.loads((out_dir / "lexicon.json").read_text(encoding="utf-8"))
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        roots = {s[5:] for s in vocab.values() if s.startswith("ROOT:")}
        return cls(vocab, lexicon, roots, meta)


def build_morph_tokenizer(min_pat_freq=1, min_func_freq=1):
    uth_keys, uth, simp, morph, roots_json = load_quran_sources()
    uth_stats = verify_uthmani_alignment(uth_keys, uth, morph)

    word_decomps = defaultdict(Counter)
    aligned_1to1 = ok_split = fail_split = split_2to1 = split_1to2 = 0

    for key in uth_keys:
        m_list = [morph[key][w] for w in sorted(morph[key])]
        s_list = [w for w in WAQF_RE.sub("", simp[key]).split() if w]
        if key[1] == 1 and key[0] not in (1, 9) and s_list[:4] == BASMALA:
            s_list = s_list[4:]

        for sws, mws in align_verse(s_list, m_list):
            if len(sws) == 1 and len(mws) == 1:
                aligned_1to1 += 1
                res = split_surface_by_morph(sws[0], mws[0])
                if res is not None:
                    pieces = build_pieces(*res)
                    if decode_pieces(pieces) == sws[0]:
                        ok_split += 1
                        word_decomps[sws[0]][pieces] += 1
                    else:
                        fail_split += 1
                else:
                    fail_split += 1
            elif len(sws) == 2 and len(mws) == 1:
                split_2to1 += 1
                segs = mws[0]
                if len(segs) >= 2 and "PREF" in segs[0][2].split("|"):
                    p0 = build_pieces((), sws[0], (), None)
                    if decode_pieces(p0) == sws[0]:
                        word_decomps[sws[0]][p0] += 1
                    res = split_surface_by_morph(sws[1], segs[1:])
                    if res is not None:
                        p1 = build_pieces(*res)
                        if decode_pieces(p1) == sws[1]:
                            word_decomps[sws[1]][p1] += 1
            else:
                split_1to2 += 1

    # Pick most frequent valid decomposition per simple-clean word, then tally token frequencies
    lexicon = {}
    pref_c, suff_c, func_c, pat_c = Counter(), Counter(), Counter(), Counter()
    for word, counts in word_decomps.items():
        best_pieces, _ = counts.most_common(1)[0]
        lexicon[word] = list(best_pieces)
        freq = sum(counts.values())
        for p in best_pieces:
            if p.startswith("PREF:"):
                pref_c[p] += freq
            elif p.startswith("SUFF:"):
                suff_c[p] += freq
            elif p.startswith("FUNC:"):
                func_c[p] += freq
            elif p.startswith("PAT:"):
                pat_c[p] += freq

    # Assemble ordered vocabulary
    ordered_roots = [
        f"ROOT:{r}"
        for r, _d in sorted(roots_json.items(), key=lambda kv: (-kv[1]["count"], kv[0]))
    ]
    ordered_prefs = [p for p, _ in pref_c.most_common()]
    ordered_suffs = [s for s, _ in suff_c.most_common()]
    ordered_funcs = [f for f, c in func_c.most_common() if c >= min_func_freq]
    ordered_pats = [p for p, c in pat_c.most_common() if c >= min_pat_freq]

    sections = [
        ("SPECIAL", SPECIAL_TOKENS),
        ("WS", WHITESPACE_TOKENS),
        ("ALPHA", ARABIC_ALPHABET),
        ("ROOT", ordered_roots),
        ("PREF", ordered_prefs),
        ("SUFF", ordered_suffs),
        ("FUNC", ordered_funcs),
        ("PAT", ordered_pats),
    ]

    vocab = {}
    ranges = {}
    idx = 0
    for name, items in sections:
        start = idx
        for item in items:
            if item in vocab.values():
                raise ValueError(f"Duplicate token {item!r} in section {name}")
            vocab[idx] = item
            idx += 1
        ranges[name] = {"start": start, "end": idx, "count": idx - start}

    # Prune lexicon entries whose PAT:/FUNC: was filtered out by min_*_freq
    tok_set = set(vocab.values())
    filtered_lexicon = {w: ps for w, ps in sorted(lexicon.items()) if all(p in tok_set for p in ps)}

    clean_verses = [re.sub(r" {2,}", " ", WAQF_RE.sub("", simp[k])).strip() for k in uth_keys]
    clean_corpus = "\n".join(clean_verses) + "\n"

    meta = {
        "vocab_size": len(vocab),
        "min_pat_freq": min_pat_freq,
        "min_func_freq": min_func_freq,
        "ranges": ranges,
        "lexicon_words": len(filtered_lexicon),
        "alignment": {
            **uth_stats,
            "simple_1to1_aligned": aligned_1to1,
            "simple_1to1_split_ok": ok_split,
            "simple_1to1_split_fail": fail_split,
            "simple_2to1_aligned": split_2to1,
            "simple_1to2_aligned": split_1to2,
        },
    }
    tok = MorphTokenizer(vocab, filtered_lexicon, set(roots_json.keys()), meta)
    return tok, clean_corpus, clean_verses


def main():
    ap = argparse.ArgumentParser(description="Build Quran morphology-aware Arabic vocabulary & tokenizer.")
    ap.add_argument("--out", type=Path, default=Path("tokenizer_morph"))
    ap.add_argument("--min-pat-freq", type=int, default=1)
    ap.add_argument("--min-func-freq", type=int, default=1)
    args = ap.parse_args()

    tok, clean_corpus, clean_verses = build_morph_tokenizer(
        min_pat_freq=args.min_pat_freq,
        min_func_freq=args.min_func_freq,
    )
    tok.save(args.out)
    reloaded = MorphTokenizer.load(args.out)

    # Verify all 1,651 roots are present
    roots_json = json.loads(ROOTS_PATH.read_text(encoding="utf-8"))
    missing_roots = set(roots_json.keys()) - reloaded.roots
    assert not missing_roots, f"Missing roots: {missing_roots}"

    # Verify exact round-trip and zero <unk> on full simple-clean Quran (waqf-stripped)
    ids = reloaded.encode(clean_corpus)
    decoded = reloaded.decode(ids)
    assert decoded == clean_corpus, "Round-trip failed on Quran corpus!"
    unk_id = reloaded.tok2id["<unk>"]
    unk_count = sum(1 for i in ids if i == unk_id)
    assert unk_count == 0, f"Found {unk_count} <unk> tokens in Quran corpus!"

    # Verify fallback round-trip on OOV Arabic sentence
    oov_text = "يتعلم الطالب اللغة العربية ويستخرج الجذور الثلاثية والرباعية"
    oov_ids = reloaded.encode(oov_text)
    assert reloaded.decode(oov_ids) == oov_text, "Round-trip failed on OOV Arabic sentence!"
    assert unk_id not in oov_ids, "Unexpected <unk> in OOV Arabic sentence!"

    # Compute encoding breakdown across Quran words
    words = clean_corpus.split()
    morph_words = root_direct_words = char_fallback_words = 0
    for w in words:
        if w in reloaded.lexicon:
            morph_words += 1
        elif f"ROOT:{w}" in reloaded.tok2id:
            root_direct_words += 1
        else:
            char_fallback_words += 1

    al = reloaded.meta["alignment"]
    print("=== Quran-to-Morphology Alignment ===")
    print(f"Uthmani vs morphology: {al['uthmani_nowaqf_verse_matches']}/{al['total_verses']} verses, "
          f"{al['uthmani_aligned_word_identity']:,}/{al['uthmani_aligned_word_total']:,} "
          f"({al['uthmani_aligned_word_identity']/al['uthmani_aligned_word_total']:.2%}) exact words")
    print(f"Simple-clean 1-to-1 split: {al['simple_1to1_split_ok']:,}/{al['simple_1to1_aligned']:,} "
          f"({al['simple_1to1_split_ok']/al['simple_1to1_aligned']:.2%}), 2-to-1 splits: {al['simple_2to1_aligned']}")

    print(f"\n=== Vocabulary ({reloaded.meta['vocab_size']:,} tokens) ===")
    for name, r in reloaded.meta["ranges"].items():
        print(f"  {name:8s}: {r['count']:4d}  (IDs {r['start']}..{r['end']-1})")
    print(f"  lexicon entries: {reloaded.meta['lexicon_words']:,} unique words")

    print("\n=== Full-Quran Round-Trip & Compression ===")
    print(f"Round-trip exact: True | <unk> tokens: {unk_count}")
    print(f"Words: {len(words):,} -> morph lexicon: {morph_words:,} ({morph_words/len(words):.2%}), "
          f"root direct: {root_direct_words:,}, char fallback: {char_fallback_words:,}")
    print(f"Total tokens (incl. spaces/newlines): {len(ids):,} | "
          f"{len(ids)/len(words):.2f} tokens/word | {len(clean_corpus)/len(ids):.2f} chars/token")
    print(f"OOV test round-trip exact: True ({len(oov_ids)} tokens): {reloaded.encode_pieces(oov_text)}")

    print("\n=== Sample Verses (1:1 - 1:4) ===")
    for idx in range(4):
        v = clean_verses[idx]
        v_pieces = reloaded.encode_pieces(v)
        v_ids = reloaded.encode(v)
        print(f"1:{idx+1} {v}")
        print(f"    pieces: {v_pieces}")
        print(f"    ids:    {v_ids}")


if __name__ == "__main__":
    main()
