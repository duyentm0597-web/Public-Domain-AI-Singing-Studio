"""Standard MIDI export (type 1) with lyrics, plus a reader used to verify
that the exported melody is note-for-note the locked score."""
from __future__ import annotations

from pathlib import Path

import mido

from .score import PPQ


def write_midi(path: Path, perf: dict, score: dict, events: dict, timelines: dict):
    mf = mido.MidiFile(type=1, ticks_per_beat=PPQ, charset='utf-8')  # UTF-8 lyrics (Vietnamese)
    meta = mido.MidiTrack(); mf.tracks.append(meta)
    meta.append(mido.MetaMessage('track_name', name=score.get('title', 'song'), time=0))
    m = score['meter'][0]
    meta.append(mido.MetaMessage('time_signature', numerator=m['beats'], denominator=m['beat_type'], time=0))
    if score.get('key'):
        names = {-1: 'F', 0: 'C', 1: 'G', 2: 'D', 3: 'A', -2: 'Bb', -3: 'Eb', 4: 'E', -4: 'Ab', 5: 'B', -5: 'Db'}
        meta.append(mido.MetaMessage('key_signature', key=names.get(((score['key'][0]['fifths'] + 7 * perf.get('transpose', 0) + 6) % 12) - 6, 'C'), time=0))
    last = 0
    for t in score['tempo']:
        meta.append(mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(t['bpm']), time=t['tick'] - last)); last = t['tick']

    def track(name, program, channel, notes, lyrics=None):
        tr = mido.MidiTrack(); mf.tracks.append(tr)
        tr.append(mido.MetaMessage('track_name', name=name, time=0))
        if channel != 9:
            tr.append(mido.Message('program_change', program=program, channel=channel, time=0))
        ev = []
        for (tk, p, d) in notes:
            ev.append((tk, 1, mido.Message('note_on', note=p, velocity=90, channel=channel)))
            ev.append((tk + d, 0, mido.Message('note_off', note=p, velocity=0, channel=channel)))
        for (tk, text) in (lyrics or []):
            ev.append((tk, 2, mido.MetaMessage('lyrics', text=text)))
        ev.sort(key=lambda e: (e[0], e[1]))
        cur = 0
        for tk, _, msg in ev:
            msg.time = tk - cur; cur = tk
            tr.append(msg)

    sung = [n for n in perf['notes'] if not n.get('instrumental')]
    lyr = []
    for n in sung:
        if n.get('lyric'):
            txt = n['lyric'] + ('-' if n.get('syllabic') in ('begin', 'middle') else ' ')
            lyr.append((n['tick'], txt))
    track('Melody (score, sung)', 53, 0, [(n['tick'], n['midi'], n['duration']) for n in sung], lyr)
    track('Glockenspiel', 9, 1, events['glock'])
    track('Chords', 4, 2, events['chords'])
    track('Bass', 33, 3, events['bass'])
    track('Percussion', 0, 9, events['drums'])
    mf.save(str(path))


def read_melody(path: Path) -> list[tuple]:
    mf = mido.MidiFile(str(path), charset='utf-8')
    tr = next(t for t in mf.tracks if any(getattr(m, 'name', '') == 'Melody (score, sung)' for m in t))
    now, on, out = 0, {}, []
    for msg in tr:
        now += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            on[msg.note] = now
        elif msg.type in ('note_off', 'note_on'):
            if msg.note in on:
                st = on.pop(msg.note)
                out.append((st, msg.note, now - st))
    return sorted(out)
