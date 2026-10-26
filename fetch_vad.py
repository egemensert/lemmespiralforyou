"""Download the NRC VAD Lexicon (v1) and keep the valence/arousal/dominance of the emotion card's
words in data/nrc_vad/words.csv. The lexicon's terms forbid redistributing it, so it is fetched
here and git-ignored, never committed (https://saifmohammad.com/WebPages/nrc-vad.html).

    python fetch_vad.py
"""

import csv
import io
import zipfile
from pathlib import Path

import httpx

from vocab import EMOTION_WORDS

URL = "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon.zip"
OUT = Path(__file__).parent / "data" / "nrc_vad"
EXTRA = ["relaxed", "peaceful", "tired", "bored", "excited", "curious"]   # the week-5 card additions


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    archive = zipfile.ZipFile(io.BytesIO(httpx.get(URL, follow_redirects=True, timeout=120).content))
    name = next(n for n in archive.namelist() if n.endswith("NRC-VAD-Lexicon.txt") and "__MACOSX" not in n)
    lexicon = {}
    for line in archive.read(name).decode().splitlines():
        parts = line.split("\t")
        if len(parts) == 4 and parts[0] != "Word":
            lexicon[parts[0]] = parts[1:]
    words = list(dict.fromkeys(EMOTION_WORDS + EXTRA))
    with open(OUT / "words.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["word", "valence", "arousal", "dominance"])
        for word in words:
            if word in lexicon:
                w.writerow([word, *lexicon[word]])
    missing = [x for x in words if x not in lexicon]
    print(f"{len(words) - len(missing)} words → {OUT / 'words.csv'}; not in the lexicon: {', '.join(missing) or 'none'}")


if __name__ == "__main__":
    main()
