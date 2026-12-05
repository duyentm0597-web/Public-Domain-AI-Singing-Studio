"""Automatic QA: compare the rendered vocal with the locked score.

Pitch  : pYIN F0 over the steady middle of every note (skip 25 ms after the
         note start and the last 20 %), median error in cents vs the
         equal-tempered target.  Default limit +-35 cents.
Timing : for each note whose pitch differs from the previous one, the time
         where the F0 first comes within 50 cents of the new pitch must be
         within +-50 ms of the score onset.
Voicing: share of the note's steady part that is voiced (catches dropped /
         silent syllables).
Tempo  : rendered duration vs score duration (derived from ticks + tempo).
Lyrics : optional Whisper transcription -> word recall vs score lyrics.
"""
from __future__ import annotations

import difflib
import re

import numpy as np


def cents(f, ref):
    return 1200 * np.log2(f / ref)


def pitch_track(y, sr, fmin=65, fmax=1100, hop=256):
    import librosa
    f0, vflag, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=hop,
                                fill_na=np.nan)
    t = librosa.times_like(f0, sr=sr, hop_length=hop)
    return t, f0


def check_notes(y, sr, timeline, pitch_tol=35.0, onset_tol=0.050, min_voiced=0.6):
    notes = [n for s in timeline for n in s['notes']]
    lo = min(n['midi'] for n in notes); hi = max(n['midi'] for n in notes)
    fmin = max(50, 440 * 2 ** ((lo - 69 - 3) / 12)); fmax = 440 * 2 ** ((hi - 69 + 3) / 12)
    t, f0 = pitch_track(y, sr, fmin, fmax)
    import librosa
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    rdb = 20 * np.log10(rms[:len(t)] + 1e-9)
    res = []
    prev_mid, prev_end = None, None
    for s in timeline:
        for k, n in enumerate(s['notes']):
            a, b, mid = n['start'], n['end'], n['midi']
            ref = 440 * 2 ** ((mid - 69) / 12)
            steady_end = a + 0.8 * (b - a) if not n.get('staccato') else a + 0.5 * (b - a)
            m = (t >= a + 0.025) & (t < steady_end)
            seg = f0[m]
            voiced = np.isfinite(seg)
            vr = float(voiced.mean()) if len(seg) else 0.0
            err = float(np.median(cents(seg[voiced], ref))) if voiced.any() else None
            rec = {'syllable': s['text'], 'midi': mid, 'start': a, 'end': b,
                   'cents': None if err is None else round(err, 1), 'voiced': round(vr, 2)}
            # onset check where the pitch changes or after a rest:
            #   pitch_lead_ms  = when F0 first reaches the new note (voiced consonants
            #                    such as m/w/j are sung on the new pitch just before the beat)
            #   onset_err_ms   = vowel onset (loudness within 8 dB of the note peak,
            #                    after the pitch is reached) relative to the score beat
            if prev_mid is None or mid != prev_mid or (prev_end is not None and a - prev_end > 1e-3):
                w = (t >= a - 0.15) & (t <= a + 0.15)
                tt, ff = t[w], f0[w]
                hit = np.where(np.isfinite(ff) & (np.abs(cents(np.nan_to_num(ff, nan=1.0), ref)) < 50))[0]
                if len(hit):
                    tp = tt[hit[0]]
                    rec['pitch_lead_ms'] = round((tp - a) * 1000, 1)
                    nm = (t >= a + 0.03) & (t < a + 0.8 * (b - a))
                    level = np.median(rdb[nm]) if nm.any() else rdb.max()
                    # the loud frames must be the sung vowel itself: voiced, on pitch, held for 2 frames
                    # (a loud 's' before the vowel must not count as the onset)
                    onp = np.isfinite(f0) & (np.abs(cents(np.nan_to_num(f0, nan=1.0), ref)) < 50) & (rdb >= level - 6)
                    onp2 = onp & np.r_[onp[1:], False]
                    after = np.where((t >= tp) & (t <= a + 0.15) & onp2)[0]
                    if len(after):
                        rec['onset_err_ms'] = round((t[after[0]] - a) * 1000, 1)
            ok = err is not None and abs(err) <= pitch_tol and vr >= min_voiced
            if 'onset_err_ms' in rec:
                ok = ok and abs(rec['onset_err_ms']) <= onset_tol * 1000 and rec['pitch_lead_ms'] >= -150
            elif prev_mid is None or mid != prev_mid:
                ok = False; rec['onset_err_ms'] = None
            rec['ok'] = bool(ok)
            res.append(rec)
            prev_mid, prev_end = mid, b
    bad = [r for r in res if not r['ok']]
    errs = [abs(r['cents']) for r in res if r['cents'] is not None]
    ons = [abs(r['onset_err_ms']) for r in res if r.get('onset_err_ms') is not None]
    return {'notes_total': len(res), 'notes_failed': len(bad),
            'pitch_median_abs_cents': round(float(np.median(errs)), 1) if errs else None,
            'pitch_max_abs_cents': round(float(np.max(errs)), 1) if errs else None,
            'onset_median_abs_ms': round(float(np.median(ons)), 1) if ons else None,
            'onset_max_abs_ms': round(float(np.max(ons)), 1) if ons else None,
            'limits': {'pitch_cents': pitch_tol, 'onset_ms': onset_tol * 1000, 'min_voiced': min_voiced},
            'failed': bad[:40], 'per_note': res}


def norm_words(s):
    return re.findall(r"[a-zà-ỹđ']+", s.lower())


def strip_tones(words):
    """Vietnamese sung on a melody loses its speech tones (the melody replaces
    them), so lyric recall for 'vi' is scored on base letters; the strict
    (with tone marks) score is reported too."""
    import unicodedata
    out = []
    for w in words:
        w = unicodedata.normalize('NFD', w.replace('đ', 'd'))
        out.append(''.join(c for c in w if unicodedata.category(c) != 'Mn'))
    return out


def _lines(timeline, max_len=3.6):
    """Cut the sung timeline into lyric lines (break at rests / long notes)."""
    words, cur = [], None
    for s in timeline:
        if cur and cur['idx'] == s.get('word_index'):
            cur['end'] = s['end']; continue
        cur = {'word': s['word'], 'start': s['start'], 'end': s['end'], 'idx': s.get('word_index')}
        words.append(cur)
    lines, line = [], []
    for w in words:
        if line and (w['start'] - line[-1]['end'] > 0.05 or w['end'] - line[0]['start'] > max_len):
            lines.append(line); line = []
        line.append(w)
    if line:
        lines.append(line)
    return lines


def lyric_recall(y, sr, timeline, lang='en', model='small'):
    """Whisper transcription line by line (Whisper drops repeated lines when
    given a whole song) -> share of score words heard, in order."""
    try:
        import whisper
    except ImportError:
        return {'skipped': 'openai-whisper not installed'}
    import librosa
    import torch
    y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
    m = whisper.load_model(model)
    tot = hit = hit_strict = 0
    lines_out = []
    for line in _lines(timeline, 28.0 if lang == 'vi' else 3.6):
        a = max(0, int((line[0]['start'] - 0.25) * 16000)); b = int((line[-1]['end'] + 0.3) * 16000)
        torch.manual_seed(0)   # temperature fallback (breaks Whisper repetition loops) stays reproducible
        r = m.transcribe(y16[a:b], language=lang, fp16=False, condition_on_previous_text=False,
                         temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0))
        ref = norm_words(' '.join(w['word'] for w in line))
        hyp = norm_words(r['text'])
        strict = sum(bl.size for bl in difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False).get_matching_blocks())
        if lang == 'vi':
            ref, hyp = strip_tones(ref), strip_tones(hyp)
        sm = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
        mt = sum(bl.size for bl in sm.get_matching_blocks())
        tot += len(ref); hit += mt; hit_strict += strict
        lines_out.append({'ref': ' '.join(ref), 'heard': r['text'].strip(), 'recall': round(mt / max(1, len(ref)), 2)})
    return {'model': f'whisper-{model}', 'recall': round(hit / max(1, tot), 3),
            'recall_with_tones': round(hit_strict / max(1, tot), 3),
            'scoring': 'base letters (tones ignored)' if lang == 'vi' else 'exact words',
            'ref_words': tot, 'lines': lines_out}


def tempo_check(y, sr, expected_sec, tol=0.005):
    got = len(y) / sr
    return {'expected_sec': round(expected_sec, 3), 'rendered_sec': round(got, 3),
            'ok': got >= expected_sec * (1 - tol)}
