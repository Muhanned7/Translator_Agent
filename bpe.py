"""Arabic-only character-level BPE tokenizer trained on the Quran (Tanzil text).

The base vocabulary contains NO Latin letters. It is:
  * every assigned character in the Arabic Unicode blocks
    (letters, diacritics/tashkeel, Quranic annotation marks, Arabic-Indic digits ٠-٩,
     Arabic punctuation ، ؛ ؟ ...)
  * ASCII digits 0-9
  * ASCII punctuation / special characters  !"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~
  * whitespace: space, newline, tab
  * <unk> for anything else (e.g. Latin letters, which are also stripped from the input)

Usage:
    python bpe.py --vocab-size 1024 --input data/quran-uthmani.txt --out tokenizer
"""
import argparse
import json
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path

DATA = Path("data")
RAW = DATA / "quran-uthmani.txt"      # Tanzil format: sura|aya|text  (or plain lines)
CLEAN = DATA / "quran.txt"            # pure Arabic text, one verse per line
OUT = Path("tokenizer")

UNK = "<unk>"
ARABIC_RANGES = [
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),  # Arabic Supplement
    (0x08A0, 0x08FF),  # Arabic Extended-A (some Quranic marks)
    (0xFD3E, 0xFD3F),  # ornate parentheses ﴾ ﴿
]
LATIN = re.compile(r"[A-Za-z]")

# Pre-tokenize: a word with its optional leading space, or a run of other whitespace.
# Merges never cross these chunk boundaries (GPT-2 style).
SPLIT = re.compile(r" ?\S+|\s+")


def base_alphabet():
    chars = []
    for lo, hi in ARABIC_RANGES:
        for cp in range(lo, hi + 1):
            c = chr(cp)
            if unicodedata.category(c) != "Cn":        # skip unassigned code points
                chars.append(c)
    chars += list(string.digits) + list(string.punctuation) + [" ", "\n", "\t"]
    return [UNK] + list(dict.fromkeys(chars))


def extract_text(raw, clean):
    """Handles Tanzil 'sura|aya|text' and plain one-verse-per-line formats;
    skips '#' license/comment lines and blanks; strips Latin letters."""
    verses = []
    for line in raw.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("|", 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            line = parts[2].strip()
        line = re.sub(r" {2,}", " ", LATIN.sub("", line)).strip()
        if line:
            verses.append(line)
    clean.write_text("\n".join(verses) + "\n", encoding="utf-8")
    return verses


def get_pairs(words):
    stats = Counter()
    for word, freq in words.items():
        for pair in zip(word, word[1:]):
            stats[pair] += freq
    return stats


def merge_word(word, pair, idx):
    out, i = [], 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            out.append(idx)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class BPE:
    def __init__(self):
        alphabet = base_alphabet()
        self.vocab = dict(enumerate(alphabet))            # id -> string
        self.char2id = {c: i for i, c in self.vocab.items()}
        self.n_base = len(alphabet)
        self.merges = {}                                  # (a, b) -> new id

    def _to_ids(self, s):
        unk = self.char2id[UNK]
        return [self.char2id.get(c, unk) for c in s]

    def train(self, text, vocab_size, verbose=True):
        chunks = Counter(SPLIT.findall(text))
        words = Counter({tuple(self._to_ids(c)): f for c, f in chunks.items()})
        for idx in range(self.n_base, vocab_size):
            stats = get_pairs(words)
            if not stats:
                break
            pair, count = stats.most_common(1)[0]
            self.merges[pair] = idx
            self.vocab[idx] = self.vocab[pair[0]] + self.vocab[pair[1]]
            new_words = Counter()
            for w, f in words.items():
                new_words[merge_word(w, pair, idx) if len(w) > 1 else w] += f
            words = new_words
            n = idx - self.n_base + 1
            if verbose and n % 100 == 0:
                print(f"merge {n:5d}: {pair} -> {idx} {self.vocab[idx]!r} ({count})")

    def _encode_chunk(self, ids):
        while len(ids) >= 2:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = list(merge_word(ids, pair, self.merges[pair]))
        return ids

    def encode(self, text):
        ids = []
        for chunk in SPLIT.findall(text):
            ids.extend(self._encode_chunk(self._to_ids(chunk)))
        return ids

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    def save(self, d):
        d.mkdir(exist_ok=True)
        (d / "merges.json").write_text(json.dumps(
            [[a, b, i] for (a, b), i in self.merges.items()]), encoding="utf-8")
        (d / "vocab.json").write_text(json.dumps(
            {i: s for i, s in self.vocab.items()}, ensure_ascii=False, indent=0),
            encoding="utf-8")
        (d / "vocab.txt").write_text("\n".join(
            f"{i}\t{s!r}" for i, s in self.vocab.items()), encoding="utf-8")

    @classmethod
    def load(cls, d):
        t = cls()
        for a, b, i in json.loads((d / "merges.json").read_text(encoding="utf-8")):
            t.merges[(a, b)] = i
            t.vocab[i] = t.vocab[a] + t.vocab[b]
        return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=1024)
    ap.add_argument("--input", type=Path, default=RAW, help="raw Tanzil text file")
    ap.add_argument("--clean", type=Path, default=CLEAN, help="where to write pure text")
    ap.add_argument("--out", type=Path, default=OUT, help="tokenizer output dir")
    args = ap.parse_args()

    verses = extract_text(args.input, args.clean)
    text = args.clean.read_text(encoding="utf-8")
    print(f"verses: {len(verses)}  chars: {len(text):,}  bytes: {len(text.encode()):,}  "
          f"words: {len(text.split()):,}")

    tok = BPE()
    missing = sorted(set(text) - set(tok.char2id))
    print(f"base alphabet: {tok.n_base} symbols  "
          f"(corpus chars not covered: {[f'U+{ord(c):04X}' for c in missing] or 'none'})")
    tok.train(text, args.vocab_size)
    tok.save(args.out)

    latin = [i for i, s in tok.vocab.items() if s != UNK and LATIN.search(s)]
    assert not latin, f"Latin letters found in vocab: {latin}"

    ids = tok.encode(text)
    assert tok.decode(ids) == text, "round-trip failed"
    n_bytes = len(text.encode("utf-8"))
    print(f"\nvocab size: {len(tok.vocab)}  merges: {len(tok.merges)}  Latin tokens: 0")
    print(f"tokens: {len(ids):,}  compression: {n_bytes / len(ids):.2f} bytes/token  "
          f"{len(text) / len(ids):.2f} chars/token  {len(ids) / len(text.split()):.2f} tokens/word")

    sample = verses[0]
    sids = tok.encode(sample)
    print(f"\nsample: {sample}\nids: {sids}")
    print("pieces:", [tok.vocab[i] for i in sids])


if __name__ == "__main__":
    main()
