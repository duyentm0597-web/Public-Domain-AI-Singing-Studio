"""Fast tests (no TTS models needed): score reading, form, syllables, MIDI,
harmony, QA maths.  Run: python -m unittest discover -s tests -v"""
import sys, tempfile, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pdsing.score import load_score, expand_form, syllables, words_from_syllables, tick_to_sec
from pdsing.singer import split_word, nucleus_span
from pdsing.midi import write_midi, read_melody
from pdsing.accomp import auto_harmonize, voice_chord, chord_root
from pdsing.qa import check_notes, strip_tones
from pdsing import pdmx

WWY = ROOT / 'songs/we-wish-you-a-merry-christmas/score.musicxml'
TW = ROOT / 'songs/twinkle-twinkle-bilingual/score.musicxml'


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.s = load_score(WWY, bpm=123)

    def test_sheet_notes(self):
        n = self.s['notes']
        self.assertEqual(len(n), 52)
        bar = lambda m: [x['name'] for x in n if x['measure'] == m]
        self.assertEqual(bar(1), ['G4'])
        self.assertEqual(bar(2), ['C5', 'C5', 'D5', 'C5', 'B4'])
        self.assertEqual(bar(6), ['E5', 'E5', 'F5', 'E5', 'D5'])
        self.assertEqual(bar(16), ['G5', 'G4', 'G4', 'G4'])
        self.assertEqual(bar(17), ['A4', 'D5', 'B4'])
        self.assertEqual([x['duration'] for x in n if x['measure'] == 9], [1440])  # dotted half
        self.assertIn('staccato', n[7]['articulations'])

    def test_chords_as_printed(self):
        syms = [c['symbol'] for c in self.s['harmony']]
        self.assertEqual(syms[:9], ['C', 'F', 'Dm', 'G', 'E7', 'Am', 'C', 'F', 'G7'])
        self.assertIn('Dm7', syms)

    def test_three_verses(self):
        g = next(x for x in self.s['notes'] if x['measure'] == 1)
        self.assertEqual([g['lyrics'][v]['text'] for v in '123'], ['We', 'Oh,', 'We'])

    def test_form_and_melisma(self):
        p = expand_form(self.s, [{'measures': '1-9', 'verse': 3}], 0)
        sy = syllables(p)
        so = next(x for x in sy if x['text'] == 'so')
        self.assertEqual(len(so['notes']), 2)          # 'so' held over two eighths
        self.assertEqual(len(sy), 29)
        w = words_from_syllables(sy)
        self.assertTrue(any(len(x) == 2 for x in w))    # un-til

    def test_tempo(self):
        self.assertAlmostEqual(tick_to_sec(480 * 123, self.s['tempo']), 60.0, places=6)

    def test_lock_changes(self):
        s2 = load_score(WWY, bpm=123)
        self.assertEqual(self.s['lock_sha256'], s2['lock_sha256'])
        s3 = load_score(WWY, bpm=124)
        self.assertNotEqual(self.s['lock_sha256'], s3['lock_sha256'])

    def test_midi_roundtrip(self):
        p = expand_form(self.s, [{'measures': '1-18', 'verse': 1}], 1)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'x.mid'
            write_midi(f, p, self.s, {'glock': [], 'chords': [], 'bass': [], 'drums': []}, {})
            self.assertEqual(read_melody(f), [(n['tick'], n['midi'], n['duration']) for n in p['notes']])

    def test_vietnamese_lyrics(self):
        s = load_score(TW, bpm=100)
        self.assertEqual(s['notes'][0]['lyrics']['2']['text'], 'Lấp')
        self.assertEqual(len(s['notes']), 42)


    def test_transpose_keeps_intervals_and_rhythm(self):
        a = expand_form(self.s, [{'measures': '1-18', 'verse': 1}], 0)
        b = expand_form(self.s, [{'measures': '1-18', 'verse': 1}], 0, -5)
        self.assertEqual([n['midi'] - 5 for n in a['notes']], [n['midi'] for n in b['notes']])
        self.assertEqual([(n['tick'], n['duration']) for n in a['notes']], [(n['tick'], n['duration']) for n in b['notes']])
        self.assertTrue(all(n['written_midi'] == n['midi'] + 5 for n in b['notes']))
        self.assertEqual(b['harmony'][0]['symbol'][0], 'G')   # C major chords -> G major


class SyllableTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(split_word(list('kɹˈɪsməs'), 2, 'en'), [list('kɹˈɪs'), list('məs')])
        self.assertEqual(split_word(list('mˈɛɹi'), 2, 'en'), [list('mˈɛ'), list('ɹi')])
        self.assertEqual(split_word(list('tˈaɪdɪŋz'), 2, 'en'), [list('tˈaɪ'), list('dɪŋz')])

    def test_nucleus_vi(self):
        ph = ['l', 'ˈ', 'e', '-', 'ɜ', 'ɲ']
        self.assertEqual(nucleus_span(ph, 'vi'), (2, 5))


class HarmonyTests(unittest.TestCase):
    def test_auto(self):
        s = load_score(TW, bpm=100)
        p = expand_form(s, None, 0)
        ch = auto_harmonize(p, 0)
        self.assertEqual(ch[0]['symbol'], 'C')
        self.assertTrue({c['symbol'] for c in ch} <= {'C', 'F', 'G', 'Am', 'Dm'})

    def test_voicing(self):
        v = voice_chord([55, 59, 62, 65])                     # G7
        self.assertEqual({p % 12 for p in v}, {7, 11, 2, 5})
        self.assertTrue(all(52 <= p <= 76 for p in v))
        self.assertEqual(chord_root({'symbol': 'Dm7'}), 2)
        self.assertEqual(chord_root({'symbol': 'Bb'}), 10)


class QATests(unittest.TestCase):
    """QA must pass exact tones and fail a 50-cent detune."""
    def tl(self):
        notes = [(0.5, 1.0, 60), (1.0, 1.5, 64), (1.5, 2.0, 67), (2.0, 3.0, 72)]
        return [{'text': f'n{i}', 'word': f'n{i}', 'start': a, 'end': b,
                 'notes': [{'start': a, 'end': b, 'midi': m, 'staccato': False}]} for i, (a, b, m) in enumerate(notes)]

    def render(self, cents=0.0):
        sr = 44100; y = np.zeros(int(3.5 * sr))
        for s in self.tl():
            n = s['notes'][0]; f = 440 * 2 ** ((n['midi'] - 69 + cents / 100) / 12)
            t = np.arange(int((n['end'] - n['start']) * sr)) / sr
            y[int(n['start'] * sr):int(n['start'] * sr) + len(t)] += 0.3 * (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t))
        return y.astype(np.float32), sr

    def test_exact_passes(self):
        y, sr = self.render(0)
        q = check_notes(y, sr, self.tl())
        self.assertEqual(q['notes_failed'], 0, q['failed'])

    def test_detune_fails(self):
        y, sr = self.render(50)
        q = check_notes(y, sr, self.tl())
        self.assertEqual(q['notes_failed'], 4)

    def test_strip_tones(self):
        self.assertEqual(strip_tones(['lấp', 'đêm']), ['lap', 'dem'])


class CrosscheckTests(unittest.TestCase):
    def test_align(self):
        s = load_score(TW, bpm=100)
        cand = {'notes': [(i * 480, n['midi'] + 2, n['duration']) for i, n in enumerate(s['notes'])]}
        r = pdmx.crosscheck(s['notes'], cand)              # transposed copy -> still 100 %
        self.assertEqual(r['pitch_interval_match'], 1.0)
        cand['notes'][5] = (5 * 480, cand['notes'][5][1] + 1, 480)
        self.assertLess(pdmx.crosscheck(s['notes'], cand)['pitch_interval_match'], 1.0)


@unittest.skipUnless((ROOT / 'cache/voices/en_US-ljspeech-medium.onnx').exists(), 'voice models not downloaded')
class RenderSmokeTest(unittest.TestCase):
    """Sings verse 1 of We Wish You (~16 s audio, ~30 s CPU) and checks every note."""
    def test_verse1(self):
        from pdsing.pipeline import run
        with tempfile.TemporaryDirectory() as d:
            rep = run(ROOT / 'songs/we-wish-you-a-merry-christmas', Path(d), ROOT / 'cache/voices',
                      lyrics_check=False, force=True, only_sections=[1], log=lambda *a: None)
            v = rep['verdict']
            self.assertTrue(v['midi_matches_score'])
            self.assertEqual(v['child_girl_en']['pitch_failures'], 0)
            self.assertTrue((Path(d) / 'final.mp3').exists())


if __name__ == '__main__':
    unittest.main()
