"""End-to-end: song.json -> locked score -> vocals -> QA -> accompaniment -> exports."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np
import soundfile as sf

from . import __version__
from .score import load_score, expand_form, tick_to_sec
from .singer import render_voice
from .accomp import arrange, SR
from .qa import check_notes, lyric_recall, tempo_check
from . import voices as V
from .midi import write_midi, read_melody

CHOIR = ['child_girl_en', 'child_boy_en', 'female_en', 'female2_en']
CHOIR_VI = ['child_girl_vi', 'female_vi']


def voice_list(spec: str | None, lang: str, default: str) -> list[str]:
    spec = spec or default
    if spec == 'choir':
        return CHOIR_VI if lang == 'vi' else CHOIR
    return spec.split('+')


def reverb(x: np.ndarray, sr=SR, mix=0.16, seed=1):
    """Small-room reverb from a synthetic exponentially decaying noise IR."""
    from scipy.signal import fftconvolve
    rng = np.random.default_rng(seed)
    n = int(1.1 * sr)
    t = np.arange(n) / sr
    ir = rng.normal(0, 1, (2, n)) * np.exp(-t * 6.5)
    ir[:, :int(0.012 * sr)] = 0
    ir /= np.sqrt((ir ** 2).sum(axis=1, keepdims=True))
    wet = np.stack([fftconvolve(x[c], ir[c])[:x.shape[1]] for c in range(2)])
    return (1 - mix) * x + mix * wet


def loudnorm(src: Path, dst: Path, lufs=-14.0, mp3=False):
    args = ['ffmpeg', '-y', '-loglevel', 'error', '-i', str(src), '-af', f'loudnorm=I={lufs}:TP=-1.0:LRA=11',
            '-ar', '44100']
    args += (['-codec:a', 'libmp3lame', '-b:a', '320k'] if mp3 else ['-c:a', 'pcm_s16le'])
    subprocess.run(args + [str(dst)], check=True)


def run(song_dir: Path, out_dir: Path, cache: Path, lyrics_check=True, force=False, whisper_model='small',
        only_sections=None, log=print):
    t_start = time.time()
    song = json.loads((song_dir / 'song.json').read_text(encoding='utf8'))
    score = load_score(song_dir / song['score'], part_id=song.get('part'), bpm=song['tempo']['bpm'])
    if song.get('locked_sha256') and song['locked_sha256'] != score['lock_sha256']:
        raise SystemExit(f"Score changed since it was reviewed (lock {score['lock_sha256'][:12]} != "
                         f"{song['locked_sha256'][:12]}). Re-review the transcription, then update song.json.")
    form = song.get('form')
    if only_sections:
        form = [form[i] for i in only_sections]
    perf = expand_form(score, form, song.get('lead_in_bars', 0), int(song.get('transpose', 0)))
    default_voice = song.get('default_voice', 'child_girl_en')
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- voices
    sections = perf['sections']
    lanes: dict[str, list[int]] = {}
    for i, sec in enumerate(sections):
        if sec.get('instrumental'):
            continue
        for v in voice_list(sec.get('voice'), sec.get('lang', 'en'), default_voice):
            lanes.setdefault(v, []).append(i)
    stems, qa, timelines = {}, {}, {}
    for vid, secs in lanes.items():
        vinfo = V.resolve(vid)
        sub = dict(perf); sub['notes'] = [n for n in perf['notes'] if n['section'] in secs and not n.get('instrumental')]
        lo = min(n['midi'] for n in sub['notes']) + 12 * vinfo.get('octave', 0)
        hi = max(n['midi'] for n in sub['notes']) + 12 * vinfo.get('octave', 0)
        if lo < vinfo['range'][0] or hi > vinfo['range'][1]:
            raise SystemExit(f'{vid}: song range {lo}-{hi} outside voice range {vinfo["range"]}; '
                             'choose another voice (the melody is never transposed automatically)')
        n_simult = max(len(voice_list(sections[i].get('voice'), sections[i].get('lang', 'en'), default_voice)) for i in secs)
        jitter = 0.0 if song.get('clear_lyrics') else (8.0 if n_simult > 2 else 0.0)
        log(f'render {vid} ({len(sub["notes"])} notes)')
        y, tl = render_voice(sub, score, lambda s, v=vid: v, cache, SR, jitter_ms=jitter, seed=hash(vid) % 1000,
                             consonant_boost=1.2 if song.get('clear_lyrics') else 1.0)
        stems[vid] = y; timelines[vid] = tl
        log(f'QA {vid}')
        q = check_notes(y, SR, tl, pitch_tol=song.get('qa', {}).get('pitch_cents', 35.0))
        lang = vinfo['lang']
        if lyrics_check:
            q['lyrics'] = lyric_recall(y, SR, tl, lang, whisper_model)
        qa[vid] = q
    # ---------------- accompaniment
    log('accompaniment')
    acc, events, chords = arrange(perf, score, song.get('style', 'upbeat'), song.get('glock_melody', True),
                                  outro_bars=song.get('outro_bars', 1))
    # ---------------- mix
    n = acc.shape[1]
    vox = np.zeros((2, n))
    pans = np.linspace(-0.35, 0.35, len(stems)) if len(stems) > 1 else [0.0]
    for (vid, y), pan in zip(stems.items(), pans):
        y = y[:n] / (np.sqrt(np.mean(y[y != 0] ** 2)) + 1e-9) * 0.12 / np.sqrt(len(stems))
        l = np.cos((pan + 1) * np.pi / 4); r = np.sin((pan + 1) * np.pi / 4)
        vox[0, :len(y)] += l * y * 1.41; vox[1, :len(y)] += r * y * 1.41
    vox = reverb(vox, mix=0.02 if song.get('clear_lyrics') else 0.14)
    # balance: sung vocal sits `vocal_over_music_db` above the accompaniment (kids songs: lyrics first)
    act = np.abs(vox).sum(0) > 1e-4
    v_rms = np.sqrt(np.mean(vox[:, act] ** 2)) if act.any() else 1.0
    a_rms = np.sqrt(np.mean(acc[:, act] ** 2)) if act.any() else np.sqrt(np.mean(acc ** 2))
    acc = acc * (v_rms / (a_rms + 1e-9)) * 10 ** (-song.get('vocal_over_music_db', 4.0) / 20)
    mix = vox + acc
    peak = np.abs(mix).max()
    tmp = out_dir / '_tmp'; tmp.mkdir(exist_ok=True)
    sf.write(tmp / 'mix.wav', (mix / peak * 0.9).T, SR, subtype='FLOAT')
    sf.write(tmp / 'vocal.wav', (vox / peak * 0.9).T, SR, subtype='FLOAT')
    sf.write(tmp / 'instrumental.wav', (acc / peak * 0.9).T, SR, subtype='FLOAT')
    for vid, y in stems.items():
        sf.write(out_dir / f'vocal_dry_{vid}.wav', y / (np.abs(y).max() + 1e-9) * 0.9, SR)

    # ---------------- MIDI + verification
    mid_path = out_dir / 'song.mid'
    write_midi(mid_path, perf, score, events, timelines)
    back = read_melody(mid_path)
    want = [(n['tick'], n['midi'], n['duration']) for n in perf['notes'] if not n.get('instrumental')]
    midi_ok = back == want and all(n['midi'] - n.get('written_midi', n['midi']) == perf.get('transpose', 0) for n in perf['notes'])

    # ---------------- verdict
    ql = song.get('qa', {})
    verdict = {'midi_matches_score': midi_ok, 'transpose_semitones': perf.get('transpose', 0)}
    passed = midi_ok
    for vid, q in qa.items():
        onset_checked = [r for r in q['per_note'] if r.get('onset_err_ms') is not None]
        onset_bad = [r for r in onset_checked if abs(r['onset_err_ms']) > ql.get('onset_ms', 50)]
        pitch_bad = [r for r in q['per_note'] if r['cents'] is None or abs(r['cents']) > ql.get('pitch_cents', 35)
                     or r['voiced'] < ql.get('min_voiced', 0.5)]
        far = [r for r in onset_checked if abs(r['onset_err_ms']) > ql.get('onset_hard_ms', 80)]
        v_ok = (not pitch_bad and not far and len(onset_bad) <= ql.get('onset_fail_share', 0.05) * max(1, len(onset_checked)))
        lyr = q.get('lyrics', {})
        if 'recall' in lyr and lyr['recall'] < ql.get('min_lyric_recall', 0.5):
            v_ok = False
        verdict[vid] = {'ok': v_ok, 'pitch_failures': len(pitch_bad), 'onset_over_limit': len(onset_bad),
                        'onset_far': len(far), 'lyric_recall': lyr.get('recall')}
        passed = passed and v_ok
    verdict['passed'] = passed
    report = {'tool': f'pdsing {__version__}', 'date': date.today().isoformat(), 'verdict': verdict,
              'score_lock_sha256': score['lock_sha256'], 'tempo_bpm': song['tempo']['bpm'],
              'duration_sec': round(n / SR, 2),
              'tempo_check': tempo_check(mix[0], SR, tick_to_sec(perf['end_tick'], score['tempo'])),
              'voices': {vid: {k: v for k, v in q.items() if k != 'per_note'} for vid, q in qa.items()},
              'per_note': {vid: q['per_note'] for vid, q in qa.items()},
              'render_seconds': round(time.time() - t_start, 1)}
    (out_dir / 'qa_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float), encoding='utf8')

    # ---------------- lyrics timing (all voices merged, one entry per sung syllable)
    seen, merged = set(), []
    for vid, tl in timelines.items():
        for x in tl:
            k = (round(x['start'], 3), x['text'])
            if k not in seen:
                seen.add(k); merged.append({**x, 'voices': [vid]})
            else:
                next(m for m in merged if (round(m['start'], 3), m['text']) == k)['voices'].append(vid)
    merged.sort(key=lambda x: x['start'])
    # word ids must be unique across voices for line building
    wid, last = 0, None
    for x in merged:
        key = (x['voice'], x.get('word_index'))
        if key != last:
            wid += 1; last = key
        x['wid'] = wid
    lines = [{'text': x['text'], 'start': x['start'], 'end': x['end'], 'voices': x['voices'], 'word_id': x['wid'],
              'notes': x['notes']} for x in merged]
    (out_dir / 'lyrics_timing.json').write_text(json.dumps(lines, ensure_ascii=False, indent=1), encoding='utf8')
    write_lrc(out_dir / 'lyrics.lrc', lines, song['title'])
    (out_dir / 'locked_score.json').write_text(json.dumps(score, ensure_ascii=False, indent=1), encoding='utf8')
    write_license(out_dir / 'license.json', song, score, list(stems), chords, report)

    if not passed and not force:
        shutil.rmtree(tmp)
        raise SystemExit(f'QA FAILED - no final audio exported. See {out_dir / "qa_report.json"}')
    loudnorm(tmp / 'mix.wav', out_dir / 'final.wav')
    loudnorm(tmp / 'mix.wav', out_dir / 'final.mp3', mp3=True)
    loudnorm(tmp / 'vocal.wav', out_dir / 'vocal.wav', lufs=-16)
    loudnorm(tmp / 'instrumental.wav', out_dir / 'instrumental.wav', lufs=-16)
    shutil.rmtree(tmp)
    log(f"done in {time.time() - t_start:.0f}s  passed={passed}")
    return report


def write_lrc(path: Path, syl: list[dict], title: str, max_words=8):
    """LRC with one line per lyric phrase; never splits a word."""
    words = []
    for x in syl:
        if words and words[-1]['id'] == x['word_id']:
            words[-1]['text'] += x['text']; words[-1]['end'] = x['end']
        else:
            words.append({'id': x['word_id'], 'text': x['text'], 'start': x['start'], 'end': x['end']})
    out = [f'[ti:{title}]']
    line = []
    def flush():
        if line:
            m, sec = divmod(line[0]['start'], 60)
            out.append(f'[{int(m):02d}:{sec:05.2f}]' + ' '.join(w['text'] for w in line))
            line.clear()
    for w in words:
        if line and (w['start'] - line[-1]['end'] > 0.05 or len(line) >= max_words):
            flush()
        line.append(w)
        if w['text'].rstrip().endswith(('.', ',', '!', '?')) and len(line) >= 4:
            flush()
    flush()
    path.write_text('\n'.join(out) + '\n', encoding='utf8')


def write_license(path: Path, song: dict, score: dict, voice_ids: list[str], chords: list, report: dict):
    reg = V.registry()
    voices = []
    for vid in voice_ids:
        v = reg['voices'][vid]
        voices.append({'id': vid, 'kind': v['kind'], 'model': v['model'], 'dataset': v['dataset'],
                       'dataset_license': v['dataset_license'], 'evidence': v['license_evidence'],
                       'credit_required': v.get('credit')})
    auto = any(c.get('auto') for c in chords)
    credits = sorted({v['credit_required'] for v in voices if v['credit_required']})
    doc = {
        'title': song['title'],
        'generated': date.today().isoformat(),
        'composition': song['rights']['composition'],
        'lyrics': song['rights']['lyrics'],
        'score_edition': song['rights']['score_edition'],
        'arrangement': {'status': 'APPROVED', 'license': 'Original arrangement generated by pdsing from '
                        + ('auto-harmonised chords' if auto else 'the chord symbols printed on the score'),
                        'evidence': 'accomp.py (all instruments synthesised in code, no samples)',
                        'reviewer': 'pdsing automated check', 'territories': ['worldwide']},
        'voice_model': {'status': 'APPROVED', 'license': '; '.join(f"{v['id']}: {v['dataset_license']}" for v in voices),
                        'evidence': [v['evidence'] for v in voices], 'voices': voices,
                        'reviewer': 'pdsing automated check (voices/registry.json)', 'territories': ['worldwide'],
                        'synthetic_child_voice': any('child' in v['kind'] for v in voices),
                        'note': 'Synthetic voices; no real child or artist was recorded or cloned.'},
        'instrument_samples': {'status': 'APPROVED', 'license': 'none used (numpy synthesis)',
                               'evidence': 'pdsing/accomp.py', 'reviewer': 'pdsing automated check',
                               'territories': ['worldwide']},
        'engines': reg['engine'],
        'credits_for_description': credits,
        'sources': song.get('sources', []),
        'score_lock_sha256': score['lock_sha256'],
        'qa_passed': report['verdict']['passed'],
        'human_signoff': 'PENDING - automated evidence only, not legal advice',
        'platform_notes': 'Public-domain melodies can still match other people\'s recordings in Content ID; '
                          'keep this file + project sources as dispute evidence.',
    }
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf8')
