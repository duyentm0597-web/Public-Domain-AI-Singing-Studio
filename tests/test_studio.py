import unittest, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from studio import read_score, midi_bytes, digest, rights_check
P=Path(__file__).resolve().parents[1]/'examples/first_phrase.musicxml'
class Tests(unittest.TestCase):
    def test_notes(self):
        s=read_score(P,120); self.assertEqual([n['midi'] for n in s['notes']],[67,72,72,74,72,71]); self.assertEqual([n['duration'] for n in s['notes']],[480,480,240,240,240,240]); self.assertEqual(s['notes'][0]['tick'],960); self.assertEqual(s['end_tick'],2880); self.assertTrue(midi_bytes(s).startswith(b'MThd')); self.assertEqual(s['lock_sha256'],digest(s))
    def test_tempo_required(self):
        with self.assertRaises(ValueError): read_score(P)
    def test_change_detected(self):
        s=read_score(P,120); h=digest(s); s['notes'][0]['midi']+=1; self.assertNotEqual(h,digest(s))
    def test_rights_fail_closed(self):
        with self.assertRaises(ValueError): rights_check({})
if __name__=='__main__': unittest.main()
