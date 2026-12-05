"""PDMX: Public Domain MusicXML dataset (Long et al. 2024, arXiv:2409.10831).

~250k MuseScore scores whose uploaders released them as Public Domain Mark
or CC0.  We use it (a) to find legal sheet music for a song and (b) to
cross-check a hand transcription against independent editions.

The archive (1.6 GB) is NOT stored in the repo: `studio.py pdmx-fetch`
downloads it from the Hugging Face mirror into cache/pdmx/.
Licence of each score = the row's `license` column; we only accept
publicdomain / cc-zero rows.  The uploader's declaration is evidence, not
a legal guarantee -> every hit is marked REVIEW_REQUIRED until a human
checks the edition (title page, arranger, lyric translation).
"""
from __future__ import annotations

import csv
import json
import tarfile
import urllib.request
from pathlib import Path

MIRROR = 'https://huggingface.co/datasets/openmusic/pdmx/resolve/main/PDMX.tar.gz'
SHA256 = '19b2b4761c52b4c6059d7e3a3d25067196765c3b28c16e644c75ec8f0cb6a175'
OK_LICENSES = {'publicdomain', 'cc-zero'}


def fetch(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    root = cache / 'PDMX'
    if (root / 'PDMX.csv').exists():
        return root
    tgz = cache / 'PDMX.tar.gz'
    if not tgz.exists():
        print('Downloading PDMX (1.6 GB) ...')
        urllib.request.urlretrieve(MIRROR, tgz)
    import hashlib
    h = hashlib.sha256()
    with open(tgz, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    if h.hexdigest() != SHA256:
        raise ValueError('PDMX checksum mismatch')
    with tarfile.open(tgz) as t:
        t.extractall(cache, filter='data')
    return root


def search(root: Path, query: str, limit: int = 20) -> list[dict]:
    q = query.lower()
    hits = []
    with open(root / 'PDMX.csv', newline='', encoding='utf8') as f:
        for row in csv.DictReader(f):
            if row['license'] not in OK_LICENSES:
                continue
            name = f"{row['title']} {row['song_name']}".lower()
            if q in name:
                hits.append({'path': row['path'], 'title': row['title'], 'composer': row['composer_name'],
                             'license': row['license'], 'license_url': row['license_url'],
                             'n_tracks': row['n_tracks'], 'has_lyrics': row['has_lyrics'],
                             'rating': row['rating'], 'n_favorites': row['n_favorites'],
                             'metadata': row['metadata'], 'status': 'REVIEW_REQUIRED'})
    hits.sort(key=lambda h: (-(h['has_lyrics'] == 'True'), -int(h['n_favorites'] or 0)))
    return hits[:limit]


def melody(root: Path, rel_path: str) -> dict:
    """Top line of the most melodic track: list of (time, pitch, duration) + lyrics."""
    d = json.loads((root / rel_path).read_text())
    best = None
    for t in d['tracks']:
        if t['is_drum'] or not t['notes']:
            continue
        ns = [n for n in t['notes'] if not n.get('is_grace')]
        score = len(t.get('lyrics') or []) * 10 + sum(1 for n in ns if 55 <= n['pitch'] <= 84)
        if best is None or score > best[0]:
            best = (score, t, ns)
    _, t, ns = best
    top = {}
    for n in ns:
        if n['time'] not in top or n['pitch'] > top[n['time']]['pitch']:
            top[n['time']] = n
    line = [top[k] for k in sorted(top)]
    return {'resolution': d['resolution'], 'notes': [(n['time'], n['pitch'], n['duration']) for n in line],
            'lyrics': [(l['time'], l['lyric']) for l in (t.get('lyrics') or [])],
            'title': d['metadata'].get('title'), 'time_signatures': d['time_signatures']}


def _intervals(pitches):
    return [b - a for a, b in zip(pitches, pitches[1:])]


def _rhythm(durs):
    return [round(b / a, 3) if a else 0 for a, b in zip(durs, durs[1:])]


def local_align(a: list, b: list) -> tuple[int, int, int]:
    """Smith-Waterman on token lists; returns (best_score, matches, end_in_b)."""
    best = (0, 0, 0)
    prev = [(0, 0)] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [(0, 0)]
        for j in range(1, len(b) + 1):
            m = a[i - 1] == b[j - 1]
            diag = (prev[j - 1][0] + (2 if m else -2), prev[j - 1][1] + (1 if m else 0))
            up = (prev[j][0] - 2, prev[j][1])
            left = (cur[j - 1][0] - 2, cur[j - 1][1])
            cell = max(diag, up, left, (0, 0))
            cur.append(cell)
            if cell[0] > best[0]:
                best = (cell[0], cell[1], j)
        prev = cur
    return best


def crosscheck(ref_notes: list[dict], cand: dict) -> dict:
    """Compare a transcription (score notes) with a PDMX edition.

    Key-independent: compares melodic intervals and relative rhythm.  Returns
    the share of reference intervals that the candidate reproduces in order.
    """
    rp = [n['midi'] for n in ref_notes]
    rd = [n['duration'] for n in ref_notes]
    cp = [p for _, p, _ in cand['notes']]
    cd = [d for _, _, d in cand['notes']]
    ri, ci = _intervals(rp), _intervals(cp)
    tok_r = [f'{i}' for i in ri]
    tok_c = [f'{i}' for i in ci]
    s, m, _ = local_align(tok_r, tok_c)
    tok_r2 = [f'{i}/{r}' for i, r in zip(ri, _rhythm(rd))]
    tok_c2 = [f'{i}/{r}' for i, r in zip(ci, _rhythm(cd))]
    s2, m2, _ = local_align(tok_r2, tok_c2)
    return {'pitch_interval_match': round(m / max(1, len(tok_r)), 3),
            'pitch_rhythm_match': round(m2 / max(1, len(tok_r2)), 3), 'ref_intervals': len(tok_r)}
