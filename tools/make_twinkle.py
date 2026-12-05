"""Twinkle, Twinkle, Little Star - bilingual demo score (EN verse + VI verse).

Melody: French folk tune "Ah! vous dirai-je, maman" (published 1761) - public domain.
English text: Jane Taylor, "The Star" (1806) - public domain.
Vietnamese text (verse 2): ORIGINAL lyrics written for Bob & Ana (2026-12-05),
one syllable per note - not a translation of any existing Vietnamese version.
Melody cross-checked against PDMX CC0/Public-Domain editions (studio.py crosscheck).
"""
import sys
from pathlib import Path
from music21 import stream, note, meter, key, harmony, metadata

MEL = "C4 C4 G4 G4 A4 A4 G4:h F4 F4 E4 E4 D4 D4 C4:h G4 G4 F4 F4 E4 E4 D4:h G4 G4 F4 F4 E4 E4 D4:h C4 C4 G4 G4 A4 A4 G4:h F4 F4 E4 E4 D4 D4 C4:h".split()
EN = "Twin- -kle twin- -kle lit- -tle star, How I won- -der what you are. Up a- -bove the world so high, Like a dia- -mond in the sky. Twin- -kle twin- -kle lit- -tle star, How I won- -der what you are.".split()
VI = "Lấp lánh lấp lánh ngôi sao xinh, Trên cao soi sáng cho bé mình. Bé ơi nhắm mắt ngủ thật ngoan, Sao vàng thức với vầng trăng tròn. Lấp lánh lấp lánh ngôi sao xinh, Chúc bé ngủ ngon giấc an lành.".split()
CH = ['C', None, 'F', 'C', 'F', 'C', 'G', 'C', 'C', 'F', 'C', 'G', 'C', 'F', 'C', 'G', 'C', None, 'F', 'C', 'F', 'C', 'G', 'C']  # one per half bar

def parts(tok):
    b, e = tok.endswith('-'), tok.startswith('-')
    return tok.strip('-'), ('middle' if b and e else 'begin' if b else 'end' if e else 'single')

def build():
    assert len(MEL) == len(EN) == len(VI) == 42, (len(MEL), len(EN), len(VI))
    s = stream.Score(); s.metadata = metadata.Metadata(); s.metadata.title = 'Twinkle, Twinkle, Little Star (EN + VI)'
    p = stream.Part(id='P1'); p.partName = 'Voice'
    m = None; off = 0.0; bar = 0; half = 0
    for i, tok in enumerate(MEL):
        pitch, _, d = tok.partition(':'); ql = 2.0 if d == 'h' else 1.0
        if m is None or off >= 4.0:
            if m is not None: p.append(m)
            bar += 1; m = stream.Measure(number=bar); off = 0.0
            if bar == 1:
                m.append(meter.TimeSignature('4/4')); m.append(key.KeySignature(0))
        if off in (0.0, 2.0):
            sym = CH[half]; half += 1
            if sym: m.insert(off, harmony.ChordSymbol(sym))
        n = note.Note(pitch, quarterLength=ql)
        for num, lyr in ((1, EN[i]), (2, VI[i])):
            t, syl = parts(lyr) if num == 1 else (lyr, 'single')
            n.addLyric(t, lyricNumber=num, applyRaw=True); n.lyrics[-1].syllabic = syl
        m.insert(off, n); off += ql
    p.append(m); s.insert(0, p)
    return s

if __name__ == '__main__':
    out = Path(sys.argv[1]); build().write('musicxml', fp=str(out)); print(out)
