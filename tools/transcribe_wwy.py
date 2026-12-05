"""Manual transcription of Duyen's lead sheet "We Wish You A Merry Christmas"
(image received 2026-12-05, 3/4, C major, 18 bars, 3 verse lines + refrain).

Every note below was read off the sheet bar by bar.  Format per note:
    pitch duration lyrics [flags]
pitch: scientific name (C5, B4) or 'r' for a rest
duration: q quarter, e eighth, h half, h. dotted half
lyrics: v1|v2|v3 ; 'Mer-' = syllable begins a word, '-ry' = ends a word,
        '_' = melisma (hold the previous syllable), '' = no lyric in that verse
flags: st = staccato dot printed on the sheet
Chords are written as (beat, symbol) per bar, exactly as printed.

Editorial decisions (documented, melody untouched):
  * bar 13 beat 3: sheet prints "you kin"; the traditional public-domain text
    is "your kin" -> typo corrected to "your".
  * bar 9 has no chord symbol on the sheet; accompaniment uses C (the
    resolution) instead of holding G7.  Melody note unchanged.
"""
import sys
from pathlib import Path
from music21 import stream, note, meter, key, harmony, articulations, metadata, bar

BARS = [
 # bar 1
 ([('r','q',''),('r','q',''),('G4','q','We|Oh,|We')], [(3,'C')]),
 ([('C5','q','wish|bring|won\'t'),('C5','e','you|us|go'),('D5','e','a|a|un-'),('C5','e','Mer-|fig-|-til'),('B4','e','-ry|-gy|we')], []),
 ([('A4','q','Christ-|pud-|get'),('A4','q','-mas.|-ding.|some.','st'),('A4','q','We|Oh,|We','st')], [(1,'F')]),
 ([('D5','q','wish|bring|won\'t'),('D5','e','you|us|go'),('E5','e','a|a|un-'),('D5','e','Mer-|fig-|-til'),('C5','e','-ry|-gy|we')], [(1,'Dm')]),
 # bar 5
 ([('B4','q','Christ-|pud-|get'),('G4','q','-mas.|-ding.|some.','st'),('G4','q','We|Oh,|We','st')], [(1,'G')]),
 ([('E5','q','wish|bring|won\'t'),('E5','e','you|us|go'),('F5','e','a|a|un-'),('E5','e','Mer-|fig-|-til'),('D5','e','-ry|-gy|we')], [(1,'E7')]),
 ([('C5','q','Christ-|pud-|get'),('A4','q','-mas|-ding|some,'),('G4','e','and|and|so'),('G4','e','a|a|_')], [(1,'Am'),(3,'C')]),
 ([('A4','q','Hap-|cup|bring'),('D5','q','-py|of|it','st'),('B4','q','New|good|out','st')], [(1,'F'),(2,'G7')]),
 ([('C5','h.','Year|cheer|here')], [(1,'C')]),
 # bar 10 refrain (lyrics printed once -> verse 1 line)
 ([('r','h',''),('G4','q','Good')], [(1,'C'),(3,'G')]),
 ([('C5','q','tid-'),('C5','q','-ings'),('C5','q','we')], [(1,'C')]),
 ([('B4','h','bring'),('B4','q','to')], [(1,'G')]),
 ([('C5','q','you'),('B4','q','and'),('A4','q','your')], [(1,'Am'),(3,'D7')]),
 ([('G4','h','kin'),('D5','q','Good')], [(1,'G')]),
 # bar 15
 ([('E5','q','tid-'),('D5','q','-ings'),('C5','q','for')], [(1,'C'),(3,'Am')]),
 ([('G5','q','Christ-'),('G4','q','-mas'),('G4','e','and'),('G4','e','a')], [(1,'G'),(2,'G7'),(3,'C')]),
 ([('A4','q','Hap-'),('D5','q','-py'),('B4','q','New')], [(1,'F'),(2,'Dm7'),(3,'G7')]),
 ([('C5','h','Year.'),('r','q','')], [(1,'C')]),
]
QL = {'q':1.0,'e':0.5,'h':2.0,'h.':3.0}

def lyric_parts(token):
    """'Mer-' -> ('Mer','begin'); '-ry' -> ('ry','end'); '-til' etc."""
    if token in ('', '_'): return None
    b, e = token.endswith('-'), token.startswith('-')
    text = token.strip('-')
    syl = 'middle' if (b and e) else 'begin' if b else 'end' if e else 'single'
    return text, syl

def build():
    s = stream.Score(); s.metadata = metadata.Metadata()
    s.metadata.title = 'We Wish You a Merry Christmas'
    s.metadata.composer = 'Traditional (English West Country carol)'
    p = stream.Part(id='P1'); p.partName = 'Voice'
    for i, (notes, chords) in enumerate(BARS, start=1):
        m = stream.Measure(number=i)
        if i == 1:
            m.append(meter.TimeSignature('3/4')); m.append(key.KeySignature(0))
        off = 0.0
        for item in notes:
            pitch, d, lyr = item[:3]; flags = item[3] if len(item) > 3 else ''
            n = note.Rest(quarterLength=QL[d]) if pitch == 'r' else note.Note(pitch, quarterLength=QL[d])
            if pitch != 'r':
                for vi, tok in enumerate(lyr.split('|'), start=1):
                    if tok == '_':
                        continue  # melisma: no new syllable for this verse
                    lp = lyric_parts(tok)
                    if lp:
                        n.addLyric(lp[0], lyricNumber=vi, applyRaw=True)
                        n.lyrics[-1].syllabic = lp[1]
                if 'st' in flags: n.articulations.append(articulations.Staccato())
            m.insert(off, n); off += QL[d]
        for beat, sym in chords:
            m.insert(float(beat - 1), harmony.ChordSymbol(sym))
        if i == 9: m.rightBarline = bar.Repeat(direction='end')
        if i == 18: m.rightBarline = bar.Repeat(direction='end')
        p.append(m)
    s.insert(0, p)
    return s

if __name__ == '__main__':
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'score.musicxml')
    build().write('musicxml', fp=str(out)); print(out)
