"""Automatic accompaniment from the score's chord symbols.

* Uses the chord symbols printed on the sheet, exactly where they are
  printed.  If a score has none, `auto_harmonize` picks diatonic triads that
  best fit the melody (marked "auto" in the licence/provenance file).
* The melody itself is never altered; the optional glockenspiel doubles the
  written notes (same pitch, same rhythm) to help children sing along.
* Every sound is synthesised here in numpy (Karplus-Strong plucks, additive
  bells, noise percussion): no third-party samples or SoundFonts, so the
  accompaniment has no licence dependencies.
"""
from __future__ import annotations

import numpy as np

from .score import PPQ, tick_to_sec

SR = 44100
PC = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# ------------------------------------------------------------ instruments

_PLUCK = {}


def pluck(freq, dur, bright=0.5, sr=SR, rng=None):
    """Karplus-Strong plucked string (ukulele / guitar-ish), cached per pitch."""
    key = (round(freq, 2), round(dur, 2), bright)
    if key in _PLUCK:
        return _PLUCK[key]
    rng = np.random.default_rng(int(freq * 100) % 9973)
    n = int(dur * sr)
    p = max(2, int(sr / freq))
    buf = rng.uniform(-1, 1, p)
    # soften the excitation
    for _ in range(int(3 * (1 - bright)) + 1):
        buf = 0.5 * (buf + np.roll(buf, 1))
    out = np.zeros(n)
    decay = 0.996
    idx = 0
    b = buf.copy()
    for i in range(n):
        out[i] = b[idx]
        nxt = (idx + 1) % p
        b[idx] = decay * 0.5 * (b[idx] + b[nxt])
        idx = nxt
    env = np.minimum(1, np.linspace(0, 40, n))
    _PLUCK[key] = out * env
    return _PLUCK[key]


def bell(freq, dur, sr=SR):
    """Glockenspiel: inharmonic partials, fast decay."""
    t = np.arange(int(dur * sr)) / sr
    y = (np.sin(2 * np.pi * freq * t) * np.exp(-t * 3.5) +
         0.45 * np.sin(2 * np.pi * freq * 2.76 * t) * np.exp(-t * 7) +
         0.2 * np.sin(2 * np.pi * freq * 5.40 * t) * np.exp(-t * 12))
    att = np.minimum(1, t / 0.002)
    return y * att


def epiano(freq, dur, sr=SR):
    """Soft FM electric piano for chord pads."""
    t = np.arange(int(dur * sr)) / sr
    mod = 1.2 * np.exp(-t * 4) * np.sin(2 * np.pi * freq * 1.0 * t)
    y = np.sin(2 * np.pi * freq * t + mod) * np.exp(-t * 1.6)
    y += 0.15 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t * 3)
    rel = np.minimum(1, (dur - t) / 0.04)
    return y * np.minimum(1, t / 0.004) * np.clip(rel, 0, 1)


def bass(freq, dur, sr=SR):
    t = np.arange(int(dur * sr)) / sr
    y = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t) * np.exp(-t * 6)
    env = np.minimum(1, t / 0.005) * np.exp(-t * 2.2)
    rel = np.clip((dur - t) / 0.03, 0, 1)
    return y * env * rel


def kick(sr=SR):
    t = np.arange(int(0.25 * sr)) / sr
    f = 50 + 90 * np.exp(-t * 35)
    return np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 14)


def shaker(rng, sr=SR):
    n = int(0.06 * sr)
    x = rng.normal(0, 1, n)
    x = np.diff(np.concatenate([[0], x]))        # high-pass
    t = np.arange(n) / sr
    return x * np.exp(-t * 60) * 0.5


def sleigh(rng, sr=SR):
    n = int(0.18 * sr)
    t = np.arange(n) / sr
    y = np.zeros(n)
    for f in (5100, 6300, 7400, 8800):
        y += np.sin(2 * np.pi * (f + rng.uniform(-80, 80)) * t + rng.uniform(0, 6))
    y *= rng.normal(1, 0.3, n)
    return y * np.exp(-t * 22) * 0.12


def clap(rng, sr=SR):
    n = int(0.15 * sr)
    t = np.arange(n) / sr
    x = np.diff(np.concatenate([[0], rng.normal(0, 1, n)]))
    env = np.exp(-t * 30) * (1 + 0.6 * (np.sin(2 * np.pi * 90 * t) > 0))
    return x * env * 0.35


def add(buf, sig, t0, gain=1.0, pan=0.0):
    i = int(round(t0 * SR))
    if i < 0:
        sig = sig[-i:]; i = 0
    j = min(buf.shape[1], i + len(sig))
    if j <= i:
        return
    l = np.cos((pan + 1) * np.pi / 4); r = np.sin((pan + 1) * np.pi / 4)
    buf[0, i:j] += gain * l * sig[:j - i]
    buf[1, i:j] += gain * r * sig[:j - i]


# ------------------------------------------------------------ harmony

def auto_harmonize(perf: dict, key_fifths: int = 0, per_bar: int = 1) -> list[dict]:
    """Choose I/ii/IV/V/vi triads that cover the melody best (strong beats
    weighted).  Used only when the sheet has no chord symbols."""
    tonic = (7 * key_fifths) % 12
    degrees = [(0, 'maj'), (2, 'min'), (5, 'maj'), (7, 'maj'), (9, 'min')]
    names = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
    bar = perf['bar_ticks']
    out = []
    for b0 in range(0, perf['end_tick'], bar // per_bar):
        b1 = b0 + bar // per_bar
        w = np.zeros(12)
        for n in perf['notes']:
            ov = min(b1, n['tick'] + n['duration']) - max(b0, n['tick'])
            if ov > 0:
                w[n['midi'] % 12] += ov * (2 if n['tick'] == b0 else 1)
        if w.sum() == 0:
            continue
        best = None
        for deg, q in degrees:
            root = (tonic + deg) % 12
            tri = [root, (root + (4 if q == 'maj' else 3)) % 12, (root + 7) % 12]
            sc = sum(w[p] for p in tri) - 0.5 * sum(w[p] for p in range(12) if p not in tri) + (0.1 if deg in (0, 7) else 0)
            if best is None or sc > best[0]:
                best = (sc, root, q)
        _, root, q = best
        sym = names[root] + ('' if q == 'maj' else 'm')
        pitches = [48 + root, 48 + (root + (4 if q == 'maj' else 3)) % 12 + (12 if (root + (4 if q == 'maj' else 3)) % 12 < root else 0),
                   48 + (root + 7) % 12 + (12 if (root + 7) % 12 < root else 0)]
        if out and out[-1]['symbol'] == sym:
            continue
        out.append({'tick': b0, 'symbol': sym, 'pitches': pitches, 'auto': True})
    return out


def voice_chord(pitches: list[int], center: int = 64) -> list[int]:
    """Close-position voicing around `center` (pitch classes from the symbol)."""
    pcs = sorted({p % 12 for p in pitches})
    v = []
    for pc in pcs:
        cand = [pc + 12 * o for o in range(3, 7)]
        v.append(min(cand, key=lambda x: abs(x - center)))
    return sorted(v)


def chord_root(ch: dict) -> int:
    sym = ch['symbol']
    r = PC[sym[0].upper()] + (1 if len(sym) > 1 and sym[1] == '#' else -1 if len(sym) > 1 and sym[1] in 'b-' else 0)
    if '/' in sym:  # slash chord bass
        b = sym.split('/')[-1]
        r = PC[b[0].upper()] + (1 if len(b) > 1 and b[1] == '#' else -1 if len(b) > 1 and b[1] in 'b-' else 0)
    return r % 12


# ------------------------------------------------------------ arrangement

STYLES = {
    # gains per layer
    'upbeat': {'bass': 0.42, 'chords': 0.30, 'pluck': 0.22, 'glock': 0.16, 'kick': 0.4, 'clap': 0.25, 'shaker': 0.18, 'sleigh': 0.0},
    'christmas': {'bass': 0.42, 'chords': 0.30, 'pluck': 0.22, 'glock': 0.18, 'kick': 0.35, 'clap': 0.2, 'shaker': 0.0, 'sleigh': 0.55},
    'gentle': {'bass': 0.45, 'chords': 0.32, 'pluck': 0.15, 'glock': 0.14, 'kick': 0.0, 'clap': 0.0, 'shaker': 0.0, 'sleigh': 0.0},
}


def arrange(perf: dict, score: dict, style: str = 'upbeat', glock_melody: bool = True,
            instrumental_sections=(), outro_bars: int = 1, seed: int = 3):
    """Returns (stereo float array, events list for MIDI export)."""
    rng = np.random.default_rng(seed)
    g = STYLES[style]
    tempos = score['tempo']
    meter = score['meter'][0]
    beat_ticks = PPQ * 4 // meter['beat_type']
    beats = meter['beats']
    bar = perf['bar_ticks']
    end_tick = perf['end_tick'] + outro_bars * bar
    total = tick_to_sec(end_tick, tempos) + 3
    buf = np.zeros((2, int(total * SR)))
    chords = sorted(perf['harmony'], key=lambda c: c['tick']) or auto_harmonize(perf, score['key'][0]['fifths'] if score['key'] else 0)
    events = {'chords': [], 'bass': [], 'drums': [], 'glock': []}

    def chord_at(tick):
        cur = None
        for c in chords:
            if c['tick'] <= tick:
                cur = c
            else:
                break
        return cur

    start = 0
    for b0 in range(start, end_tick, bar):
        is_outro = b0 >= perf['end_tick']
        for bi in range(beats):
            tk = b0 + bi * beat_ticks
            t = tick_to_sec(tk, tempos)
            dur = tick_to_sec(tk + beat_ticks, tempos) - t
            ch = chord_at(tk) if not is_outro else (chords[-1] if chords else None)
            if is_outro and bi > 0:
                continue
            if ch is None:
                continue
            root = chord_root(ch)
            voicing = voice_chord(ch['pitches'], 64)
            if bi == 0 or is_outro:
                bn = 36 + root if 36 + root <= 45 else 24 + root
                bl = dur * (beats if is_outro else (1.6 if beats == 3 else 1.0))
                add(buf, bass(hz(bn), bl), t, g['bass'])
                events['bass'].append((tk, bn, int(bl / dur * beat_ticks)))
                if g['kick']:
                    add(buf, kick(), t, g['kick']); events['drums'].append((tk, 36, beat_ticks // 4))
            elif beats == 4 and bi == 2:
                bn = 36 + (root + 7) % 12
                add(buf, bass(hz(bn), dur), t, g['bass'] * 0.8)
                events['bass'].append((tk, bn, beat_ticks))
            # chords: waltz "oom-pah-pah" (beats 2,3) / backbeat in 4
            if (beats == 3 and bi in (1, 2)) or (beats != 3 and bi in (1, 3)) or is_outro:
                cl = dur * (0.9 if not is_outro else beats * 1.5)
                for p in voicing:
                    add(buf, epiano(hz(p), cl), t, g['chords'] / len(voicing) * 1.6, pan=-0.25)
                    events['chords'].append((tk, p, int(cl / dur * beat_ticks)))
                # strummed pluck, slight strum delay
                for k, p in enumerate(voicing + [voicing[0] + 12]):
                    add(buf, pluck(hz(p), min(cl, 1.2), 0.6, rng=rng), t + 0.012 * k, g['pluck'] / 4, pan=0.35)
                if g['clap'] and not is_outro and ((beats == 3 and bi == 1) or (beats != 3 and bi in (1, 3))):
                    add(buf, clap(rng), t, g['clap'], pan=0.1); events['drums'].append((tk, 39, beat_ticks // 4))
            if g['shaker'] and not is_outro:
                for h in (0, 0.5):
                    add(buf, shaker(rng), t + h * dur, g['shaker'] * (1 if h else 0.6), pan=0.4)
            if g['sleigh'] and not is_outro:
                add(buf, sleigh(rng), t, g['sleigh'] * (1.0 if bi == 0 else 0.7), pan=0.45)
                add(buf, sleigh(rng), t + 0.5 * dur, g['sleigh'] * 0.5, pan=0.45)
                events['drums'].append((tk, 83, beat_ticks // 4))
    # glockenspiel doubles the written melody exactly (same notes, same rhythm);
    # in instrumental sections (intro) it carries the melody alone, louder
    for n in perf['notes']:
        inst = n.get('instrumental')
        if not (glock_melody or inst):
            continue
        t0 = tick_to_sec(n['tick'], tempos); t1 = tick_to_sec(n['tick'] + n['duration'], tempos)
        add(buf, bell(hz(n['midi'] + 12), min(1.5, t1 - t0 + 0.4)), t0, g['glock'] * (2.4 if inst else 1), pan=-0.1)
        events['glock'].append((n['tick'], n['midi'] + 12, n['duration']))
    return buf, events, chords
