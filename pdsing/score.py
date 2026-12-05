"""Score loading, form expansion and locking.

A *score* is read note-for-note from MusicXML / MXL / ABC (via music21) and
turned into a plain, hashable dictionary.  Nothing is quantised, transposed,
re-harmonised or "improved": if the file cannot be represented exactly the
loader raises instead of guessing.
"""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

PPQ = 480
STEP_PC = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


class ScoreError(ValueError):
    pass


def require(cond, msg):
    if not cond:
        raise ScoreError(msg)


def to_ticks(ql) -> int:
    v = F(ql).limit_denominator(1920) * PPQ
    require(v.denominator == 1, f'Rhythm {ql} exceeds tick resolution')
    return int(v)


def digest(obj: dict) -> str:
    body = {k: v for k, v in obj.items() if k != 'lock_sha256'}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


# ---------------------------------------------------------------- loading

def load_score(path, part_id=None, bpm=None) -> dict:
    """Read a single-voice melody part with all lyric verses, chord symbols,
    articulations and meter.  Ties are merged into one sung note."""
    from music21 import converter, harmony, note, chord, meter, tempo, key, bar

    path = Path(path)
    sc = converter.parse(str(path))
    parts = list(sc.parts) if hasattr(sc, 'parts') and len(sc.parts) else [sc]
    if part_id is None:
        require(len(parts) >= 1, 'No parts found')
        part = parts[0]
    else:
        cand = [p for p in parts if p.id == part_id or (p.partName or '') == part_id]
        require(cand, f'Part {part_id} not found; parts: {[p.id for p in parts]}')
        part = cand[0]

    flat = part.flatten()
    meters = [{'tick': to_ticks(ts.offset), 'beats': ts.numerator, 'beat_type': ts.denominator}
              for ts in flat.getElementsByClass(meter.TimeSignature)]
    require(meters and meters[0]['tick'] == 0, 'Score has no starting time signature')
    keys = [{'tick': to_ticks(k.offset), 'fifths': k.sharps} for k in flat.getElementsByClass(key.KeySignature)]
    tempos = [{'tick': to_ticks(t.offset), 'bpm': float(t.getQuarterBPM())}
              for t in flat.getElementsByClass(tempo.MetronomeMark) if t.getQuarterBPM()]
    if bpm is not None:
        require(0 < bpm <= 400, 'Invalid BPM')
        tempos = [{'tick': 0, 'bpm': float(bpm), 'source': 'production choice (not printed on sheet)'}]
    require(tempos and tempos[0]['tick'] == 0,
            'No tempo printed in the score: pass an explicit --bpm and record why')

    # chord symbols (exactly as printed)
    chords = []
    for cs in flat.getElementsByClass(harmony.ChordSymbol):
        chords.append({'tick': to_ticks(cs.offset), 'symbol': cs.figure,
                       'pitches': sorted({p.midi for p in cs.pitches}),
                       'measure': cs.measureNumber})
    chords.sort(key=lambda c: c['tick'])

    notes, measures = [], {}
    for m in part.getElementsByClass('Measure'):
        measures[m.number] = {'tick': to_ticks(m.offset), 'length': to_ticks(m.barDuration.quarterLength),
                              'repeat_end': isinstance(m.rightBarline, bar.Repeat) and m.rightBarline.direction == 'end',
                              'repeat_start': isinstance(m.leftBarline, bar.Repeat) and m.leftBarline.direction == 'start'}
        real = sum(e.quarterLength for e in m.notesAndRests if not e.duration.isGrace)
        if m.number == 0 or (m.paddingLeft or 0) > 0:
            pass  # anacrusis bar
        else:
            require(abs(real - m.barDuration.quarterLength) < 1e-6 or m is part.getElementsByClass('Measure')[-1],
                    f'Measure {m.number}: notes fill {real} beats, bar needs {m.barDuration.quarterLength}')

    tie_open = None
    for el in flat.notesAndRests:
        if el.duration.isGrace:
            raise ScoreError(f'Grace note in measure {el.measureNumber}: not supported (would add ornaments)')
        if isinstance(el, chord.Chord) and not isinstance(el, harmony.ChordSymbol):
            raise ScoreError(f'Chord (double stop) in melody part, measure {el.measureNumber}')
        if isinstance(el, harmony.ChordSymbol):
            continue
        tick, dur = to_ticks(el.offset), to_ticks(el.quarterLength)
        if isinstance(el, note.Rest):
            tie_open = None
            continue
        lyr = {}
        for ly in el.lyrics:
            num = str(ly.number or 1)
            lyr[num] = {'text': ly.text, 'syllabic': ly.syllabic or 'single'}
        arts = [a.__class__.__name__.lower() for a in el.articulations]
        rec = {'tick': tick, 'duration': dur, 'midi': int(el.pitch.midi), 'name': el.nameWithOctave,
               'measure': el.measureNumber, 'lyrics': lyr, 'articulations': arts}
        if tie_open is not None and el.tie is not None and el.tie.type in ('stop', 'continue') \
                and tie_open['midi'] == rec['midi'] and tie_open['tick'] + tie_open['duration'] == tick:
            tie_open['duration'] += dur          # tied note: one longer sung note
            cur = tie_open
        else:
            notes.append(rec)
            cur = rec
        tie_open = cur if (el.tie is not None and el.tie.type in ('start', 'continue')) else None
    require(notes, 'No melody notes found')
    end_tick = max(m['tick'] + m['length'] for m in measures.values())
    title = (sc.metadata.title if sc.metadata and sc.metadata.title else path.stem)
    score = {'title': title, 'source_file': path.name, 'ppq': PPQ, 'end_tick': end_tick,
             'meter': meters, 'key': keys, 'tempo': tempos, 'harmony': chords,
             'measures': {str(k): v for k, v in sorted(measures.items())}, 'notes': notes}
    score['lock_sha256'] = digest(score)
    return score


# ---------------------------------------------------------------- form

def parse_range(r: str):
    a, _, b = str(r).partition('-')
    return int(a), int(b or a)


def expand_form(score: dict, form: list[dict] | None, lead_in_bars: int = 0, transpose: int = 0) -> dict:
    """Unroll the score into a performance timeline.

    form: [{"measures": "1-9", "verse": 1, "label": "verse 1", "voice": "child"}, ...]
    Each section copies those bars verbatim; only the lyric line changes.
    transpose: whole-song key change in semitones (every note and chord moves
    by the same interval, so the melody's intervals and rhythm are unchanged).
    """
    meas = score['measures']
    if not form:
        first, last = min(map(int, meas)), max(map(int, meas))
        form = [{'measures': f'{first}-{last}', 'verse': 1, 'label': 'whole song'}]
    bar_len = score['meter'][0]['beats'] * PPQ * 4 // score['meter'][0]['beat_type']
    out_notes, out_chords, sections = [], [], []
    cursor = lead_in_bars * bar_len
    for si, sec in enumerate(form):
        a, b = parse_range(sec['measures'])
        require(str(a) in meas and str(b) in meas, f'Section {sec} outside score')
        t0 = meas[str(a)]['tick']; t1 = meas[str(b)]['tick'] + meas[str(b)]['length']
        shift = cursor - t0
        verse = str(sec.get('verse', 1))
        for n in score['notes']:
            if t0 <= n['tick'] < t1:
                ly = n['lyrics'].get(verse)
                if ly is None and sec.get('lyric_fallback_verse1', True) and len(n['lyrics']) == 1 and '1' in n['lyrics']:
                    ly = n['lyrics']['1']   # refrain printed once under verse 1
                out_notes.append({**{k: v for k, v in n.items() if k != 'lyrics'},
                                  'midi': n['midi'] + transpose, 'written_midi': n['midi'],
                                  'tick': n['tick'] + shift, 'score_tick': n['tick'],
                                  'lyric': ly['text'] if ly else None,
                                  'syllabic': ly['syllabic'] if ly else None,
                                  'section': si, 'voice': sec.get('voice'),
                                  'instrumental': bool(sec.get('instrumental')),
                                  'lang': sec.get('lang', 'en')})
        # chords: include the chord sounding at section start
        active = [c for c in score['harmony'] if c['tick'] <= t0]
        if active and not any(c['tick'] == t0 for c in score['harmony']):
            out_chords.append({**_tr_chord(active[-1], transpose), 'tick': cursor})
        for c in score['harmony']:
            if t0 <= c['tick'] < t1:
                out_chords.append({**_tr_chord(c, transpose), 'tick': c['tick'] + shift})
        sections.append({'label': sec.get('label', f'section {si+1}'), 'measures': sec['measures'],
                         'verse': verse, 'start_tick': cursor, 'end_tick': cursor + (t1 - t0),
                         'voice': sec.get('voice'), 'lang': sec.get('lang', 'en'),
                         'instrumental': bool(sec.get('instrumental'))})
        cursor += t1 - t0
    return {'notes': out_notes, 'harmony': out_chords, 'sections': sections, 'transpose': transpose,
            'end_tick': cursor, 'bar_ticks': bar_len, 'lead_in_ticks': lead_in_bars * bar_len}


def _tr_chord(c: dict, n: int) -> dict:
    if not n:
        return c
    from music21 import harmony
    sym = harmony.ChordSymbol(c['symbol']).transpose(n).figure
    return {**c, 'symbol': sym, 'written_symbol': c['symbol'], 'pitches': [p + n for p in c['pitches']]}


def tick_to_sec(tick: int, tempos: list[dict]) -> float:
    """Tempo-map aware conversion (score tempo list, ticks at PPQ)."""
    sec, prev_t, bpm = 0.0, 0, tempos[0]['bpm']
    for t in tempos[1:]:
        if t['tick'] >= tick:
            break
        sec += (t['tick'] - prev_t) / PPQ * 60 / bpm
        prev_t, bpm = t['tick'], t['bpm']
    return sec + (tick - prev_t) / PPQ * 60 / bpm


def syllables(perf: dict) -> list[dict]:
    """Group performed notes into sung syllables.

    A note carrying a lyric starts a syllable; following notes without a
    lyric (melisma / slur continuation) extend it with their own pitch.
    A rest always ends the syllable.  Raises if a phrase starts without text.
    """
    out = []
    prev_end = None
    for n in perf['notes']:
        if n.get('instrumental'):
            prev_end = None
            continue
        contiguous = prev_end is not None and prev_end == n['tick']
        if n['lyric']:
            out.append({'text': n['lyric'], 'syllabic': n['syllabic'], 'notes': [n],
                        'voice': n.get('voice'), 'lang': n.get('lang', 'en'), 'section': n['section']})
        else:
            require(out and contiguous, f"Note {n['name']} in measure {n['measure']} has no lyric and "
                                        'does not continue a syllable (check the verse number)')
            out[-1]['notes'].append(n)
        prev_end = n['tick'] + n['duration']
    return out


def words_from_syllables(syls: list[dict]) -> list[list[int]]:
    """Indices of syllables grouped into words using MusicXML syllabic."""
    words, cur = [], []
    for i, s in enumerate(syls):
        cur.append(i)
        if s['syllabic'] in ('single', 'end', None):
            words.append(cur); cur = []
    if cur:
        words.append(cur)
    return words
