"""Score-locked singing synthesis.

For every phrase (notes between rests):
 1. phonemise each word, split phonemes into the score's syllables;
 2. plan per-phoneme durations from the score: onset consonants sit just
    before the beat, the vowel fills the note value, coda consonants close
    it, staccato notes are released early;
 3. run the Piper VITS model with those durations (our patched graph);
 4. WORLD-analyse the result and replace F0 with the exact equal-tempered
    pitch of every note (A4 = 440 Hz); optional formant scaling for the
    synthetic child voice;
 5. place the phrase at its exact sample position.

No vibrato, bends, ornaments or extra notes are added.  The only pitch
movement is a 20 ms connection between two consecutive notes (legato), which
the QA step excludes from measurement.
"""
from __future__ import annotations
import os

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .score import tick_to_sec, syllables, words_from_syllables
from . import voices as V

VOWELS = set('aeiouyæɑɐɒɔəɚɛɜɝɪʊʌɯɤøœɨʉɵɘᵻ')
NUCLEUS_EXTRA = set('ːˑ̃') | set('0123456789')
STRESS = set('ˈˌ')
UNVOICED = set('ptkfsʃθhxçcʔ')
FP = 5.0  # WORLD frame period, ms


def midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def clean_word(text: str) -> str:
    return re.sub(r"[^\w'’\-]+", '', text, flags=re.UNICODE).replace('’', "'")


@dataclass
class Syl:
    text: str
    phonemes: list = field(default_factory=list)
    nucleus: tuple = (0, 0)       # [start, end) indices within phonemes
    start: float = 0.0            # note start (s)
    end: float = 0.0              # note end (s)
    notes: list = field(default_factory=list)  # (start, end, midi, staccato)


def split_word(phon: list[str], n_syl: int, lang: str) -> list[list[str]]:
    """Split a word's phoneme list into n_syl syllables at vowel nuclei."""
    nuc = []  # (start, end) of vowel runs
    i = 0
    while i < len(phon):
        if phon[i] in VOWELS:
            j = i + 1
            while j < len(phon) and (phon[j] in VOWELS or phon[j] in NUCLEUS_EXTRA or
                                     (lang == 'vi' and phon[j] in '-ɜ')):
                j += 1
            nuc.append((i, j)); i = j
        else:
            i += 1
    if n_syl == 1 or not nuc:
        return [phon] + [[] for _ in range(n_syl - 1)]
    while len(nuc) > n_syl:            # more vowel runs than written syllables: merge the last ones
        a, _ = nuc[-2]; _, b = nuc[-1]; nuc[-2:] = [(a, b)]
    if len(nuc) < n_syl:               # fewer: split the word evenly (rare, reported by QA)
        k = len(phon)
        cuts = [round(k * s / n_syl) for s in range(n_syl + 1)]
        return [phon[cuts[s]:cuts[s + 1]] for s in range(n_syl)]
    parts, prev = [], 0
    for s in range(n_syl - 1):
        between = list(range(nuc[s][1], nuc[s + 1][0]))
        real = [b for b in between if phon[b] not in STRESS]
        if len(real) >= 2:
            cut = real[1]              # first consonant closes this syllable, rest open the next
        elif real:
            cut = real[0]
        else:
            cut = nuc[s + 1][0]
        while cut > nuc[s][1] and phon[cut - 1] in STRESS:
            cut -= 1
        parts.append(phon[prev:cut]); prev = cut
    parts.append(phon[prev:])
    return parts


def nucleus_span(ph: list[str], lang: str) -> tuple[int, int]:
    idx = [i for i, p in enumerate(ph) if p in VOWELS]
    if not idx:
        voiced = [i for i, p in enumerate(ph) if p not in UNVOICED and p not in STRESS]
        return (voiced[0], voiced[-1] + 1) if voiced else (0, len(ph))
    a, b = idx[0], idx[-1] + 1
    while b < len(ph) and (ph[b] in NUCLEUS_EXTRA or (lang == 'vi' and ph[b] in '-ɜ')):
        b += 1
    return a, b


class Singer:
    def __init__(self, voice_id: str, cache: Path, seed: int = 7):
        from piper_tts import PiperVoice
        import onnxruntime as ort
        self.v = V.resolve(voice_id)
        onnx_p, _ = V.model_paths(self.v['model'], cache)
        self.piper = PiperVoice.load(str(onnx_p))
        so = ort.SessionOptions(); so.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(str(V.duration_model(onnx_p)), so, providers=['CPUExecutionProvider'])
        self.sr = self.piper.config.sample_rate
        self.hop = 256
        self.idmap = self.piper.config.phoneme_id_map
        self.rng = np.random.default_rng(seed)
        self.lang = self.v['lang']
        self._clip_cache = {}
        self.consonant_gain = float(self.v.get('consonant_gain', 1.4))
        self.v_on_cap = float(self.v.get('v_on_cap', 0.03))

    # -------------------------------------------------- phonemes
    def word_phonemes(self, word: str) -> list[str]:
        ph = [p for sent in self.piper.phonemize(word) for p in sent]
        return [p for p in ph if p in self.idmap and p not in ' ,.!?;:']

    def _run(self, ids, durs):
        x = np.array([ids], dtype=np.int64)
        args = {'input': x, 'input_lengths': np.array([len(ids)], dtype=np.int64),
                'scales': np.array([0.5, 1.0, 0.6], dtype=np.float32),
                'durations': np.asarray(durs, dtype=np.float32)[None, None, :]}
        audio, nat = self.sess.run(None, args)
        return audio.squeeze(), nat.squeeze()

    # -------------------------------------------------- one phrase
    # -------------------------------------------------- one syllable clip
    def syllable_clip(self, phon: list[str]):
        """Speak one syllable (phonemes) at natural speed and segment it
        acoustically: unvoiced onset | voiced core | unvoiced coda."""
        key = tuple(phon)
        if key in self._clip_cache:
            return self._clip_cache[key]
        ids = [self.idmap['^'][0], self.idmap['_'][0]]
        for p in phon:
            ids += [self.idmap[p][0], self.idmap['_'][0]]
        ids += [self.idmap['$'][0]]
        _, nat = self._run(ids, np.ones(len(ids)))
        audio, _ = self._run(ids, nat)
        clip = self.segment(audio.astype(np.float64), phon, nat[2:2 + 2 * len(phon)])
        self._clip_cache[key] = clip
        return clip

    def phrase_clips(self, syls):
        """Monosyllabic languages (Vietnamese): speak the whole line once (natural
        tones/co-articulation), cut it into words at the energy minimum nearest to
        the model's word boundary, then segment each word like a syllable clip."""
        ids = [self.idmap['^'][0], self.idmap['_'][0]]
        owner = [None, None]
        wid = [getattr(s, 'word_index', i) for i, s in enumerate(syls)]
        for wi, sy in enumerate(syls):
            if wi and wid[wi] != wid[wi - 1]:
                ids += [self.idmap[' '][0], self.idmap['_'][0]]; owner += [None, None]
            for p in sy.phonemes:
                ids += [self.idmap[p][0], self.idmap['_'][0]]; owner += [wi, wi]
        ids += [self.idmap['$'][0]]; owner += [None]
        _, nat = self._run(ids, np.ones(len(ids)))
        audio, _ = self._run(ids, nat)
        audio = audio.astype(np.float64)
        hop = self.hop
        cum = np.concatenate([[0], np.cumsum(nat)]) * hop
        env = np.sqrt(np.convolve(audio ** 2, np.ones(220) / 220, mode='same'))
        cuts = [0]
        for wi in range(1, len(syls)):
            first = owner.index(wi)
            guess = int(cum[first])
            w = 1100 if wid[wi] != wid[wi - 1] else 500   # inside a word: stay close to the model boundary
            lo, hi = max(cuts[-1] + 200, guess - w), min(len(audio) - 1, guess + w)
            cuts.append(lo + int(np.argmin(env[lo:hi])) if hi > lo else guess)
        cuts.append(len(audio))
        clips = []
        for wi, sy in enumerate(syls):
            idx = [k for k, o in enumerate(owner) if o == wi]
            clips.append(self.segment(audio[cuts[wi]:cuts[wi + 1]], sy.phonemes, nat[idx[0]:idx[-1] + 1]))
        return clips

    def segment(self, audio, phon, nat_ph):
        """nat_ph: model frames for [ph0, pad, ph1, pad, ...] of this syllable."""
        import pyworld as pw
        f0, tp = pw.harvest(audio, self.sr, f0_floor=60, f0_ceil=600, frame_period=FP)
        sp = pw.cheaptrick(audio, f0, tp, self.sr)
        ap = pw.d4c(audio, f0, tp, self.sr)
        hop = int(self.sr * FP / 1000)
        n = len(f0)
        env = np.array([np.sqrt(np.mean(audio[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n)])
        db = 20 * np.log10(env / env.max())
        active = np.where(db > -35)[0]
        s0, s1 = (active[0], active[-1] + 1) if len(active) else (0, n)
        freqs = np.linspace(0, self.sr / 2, sp.shape[1])
        centroid = (sp * freqs).sum(1) / (sp.sum(1) + 1e-16)
        # harvest also labels fricatives as voiced: require a vowel-like (low) spectral centroid
        voiced = (f0 > 0) & (db > -25) & (centroid < 3000)
        # longest voiced run (gaps <= 3 frames merged)
        runs, cur = [], None
        for i in range(s0, s1):
            if voiced[i]:
                if cur and i - cur[1] <= 3:
                    cur[1] = i + 1
                else:
                    cur = [i, i + 1]; runs.append(cur)
        if runs:
            c0, c1 = max(runs, key=lambda r: r[1] - r[0])
        else:                                  # fully unvoiced syllable (rare): treat loudest part as core
            pk = int(np.argmax(env)); c0, c1 = max(s0, pk - 4), min(s1, pk + 4)
        # voiced onset consonants (m, n, l, w, j, r ...) lie inside the core: estimate their length
        vowel_i = next((i for i, p in enumerate(phon) if p in VOWELS), None)
        fr = self.hop / self.sr
        v_on = 0.0
        if vowel_i is not None:
            k = vowel_i - 1
            while k >= 0 and phon[k] not in UNVOICED:
                if phon[k] not in STRESS:
                    v_on += (nat_ph[2 * k] + (nat_ph[2 * k + 1] if 2 * k + 1 < len(nat_ph) else 0)) * fr
                k -= 1
        v_on_raw = v_on
        v_on = min(v_on, 0.6 * (c1 - c0) * FP / 1000, self.v_on_cap)
        if self.v.get('phrase_mode') and v_on_raw > self.v_on_cap + 0.01:
            # running speech stretches voiced onsets ('Christ' = k + long r): the vowel would land late.
            # Shorten that consonant to the cap by dropping frames from the start of the core.
            d = int(round((v_on_raw - self.v_on_cap) / (FP / 1000)))
        else:
            d = 0
        if self.v.get('phrase_mode') and c1 - c0 > 8:
            # acoustic check too: where does the vowel get loud (within 6 dB of the core median)?
            cdb = 20 * np.log10(env[c0:c1] + 1e-12)
            loud = np.where(cdb > np.median(cdb) - 6)[0]
            cap_fr = int(round(self.v_on_cap / (FP / 1000)))
            if len(loud) and loud[0] > cap_fr:
                d = max(d, int(loud[0]) - cap_fr)
        d = min(d, int(0.6 * (c1 - c0)))
        if d > 0:
            keep = np.r_[0:c0, c0 + d:len(f0)]
            f0, sp, ap, voiced, env = f0[keep], sp[keep], ap[keep], voiced[keep], env[keep]
            audio = np.concatenate([audio[:c0 * hop], audio[(c0 + d) * hop:]])
            c1 -= d; s1 -= d
        clip = {'raw': audio[s0 * hop:s1 * hop], 'hop': hop, 'vmask': voiced[s0:s1], 'f0': f0[s0:s1], 'sp': sp[s0:s1], 'ap': ap[s0:s1], 'core': (c0 - s0, c1 - s0), 'v_on': v_on, 'v_on_raw': v_on_raw,
                'n': s1 - s0}
        core_audio = audio[(s0 + c0) * hop:(s0 + c1) * hop]
        clip['core_rms'] = float(np.sqrt(np.mean(core_audio ** 2))) if len(core_audio) else 0.0
        return clip

    # -------------------------------------------------- one phrase
    def sing_phrase(self, syls: list[Syl], words=None):
        """Place every syllable clip on the score grid, re-pitch with WORLD.
        Returns (audio @ self.sr, phrase start time in seconds)."""
        import pyworld as pw
        dt = FP / 1000
        if (self.lang == 'vi' or self.v.get('phrase_mode')) and len(syls) > 1:
            clips = self.phrase_clips(syls)
            # a long voiced onset (e.g. 'Christ' = k + long r) or a tiny core (unstressed 'a') cut
            # from running speech sings late / unpitched: use the clearly spoken single syllable instead
            med0 = float(np.median([c['core_rms'] for c in clips]))
            for k, c in enumerate(clips):
                if (c['core'][1] - c['core'][0]) * FP / 1000 < 0.03 or c['core_rms'] < 0.25 * med0:
                    clips[k] = self.syllable_clip(syls[k].phonemes)
                    if os.environ.get('PDSING_DEBUG'): print('fallback', syls[k].text)
        else:
            clips = [self.syllable_clip(s.phonemes) for s in syls]
        # even out syllable loudness inside the phrase (a weak spoken 'a' must still be sung)
        if self.v.get('phrase_mode'):
            med = float(np.median([c['core_rms'] for c in clips if c['core_rms'] > 0] or [0]))
            if med > 0:
                out = []
                for c in clips:
                    g = float(np.clip(med / (c['core_rms'] + 1e-9), 0.7, 4.0)) if c['core_rms'] > 0 else 1.0
                    if abs(g - 1) > 0.05:
                        c = dict(c, sp=c['sp'] * g * g, raw=c['raw'] * g, core_rms=c['core_rms'] * g)
                    out.append(c)
                clips = out
        # ---- plan: (pre_t0, core_t0, core_t1, post_t1) per syllable
        plans = []
        for i, (s, c) in enumerate(zip(syls, clips)):
            pre = c['core'][0] * dt
            post = (c['n'] - c['core'][1]) * dt
            prev_len = (syls[i - 1].end - syls[i - 1].start) if i else 0.4
            joined_prev = i > 0 and abs(syls[i - 1].end - s.start) < 1e-6
            room = 0.32 * prev_len if joined_prev else 0.25
            lead = min(pre + c['v_on'], room)
            v_on = min(c['v_on'], lead)
            pre_use = lead - v_on
            # end of singing: next syllable's lead-in, staccato release
            end = s.end
            if s.notes[-1][3]:
                ns, ne = s.notes[-1][0], s.notes[-1][1]
                end = min(end, ns + 0.6 * (ne - ns))
            if i + 1 < len(syls) and abs(syls[i + 1].start - s.end) < 1e-6:
                c2 = clips[i + 1]
                nxt_lead = min(c2['core'][0] * dt + c2['v_on'], 0.4 * (s.end - s.start))
                end = min(end, s.end - nxt_lead)
            span = end - s.start
            post_use = min(post, 0.12, 0.3 * max(span, 0.05))
            core_t0 = s.start - v_on
            core_t1 = max(end - post_use, s.start + 0.5 * span)
            plans.append((core_t0 - pre_use, core_t0, core_t1, core_t1 + post_use, pre_use, post_use))
        t_first = plans[0][0] - 0.02
        t_last = plans[-1][3] + 0.03
        T = int(np.ceil((t_last - t_first) / dt))
        times = t_first + np.arange(T) * dt
        bins = clips[0]['sp'].shape[1]
        sp = np.full((T, bins), 1e-16); ap = np.ones((T, bins)); f0 = np.zeros(T)
        target = np.zeros(T); core_mask = np.zeros(T, bool); sung = np.zeros(T, bool)
        oct_shift = 12 * self.v.get('octave', 0)
        overlays = []   # unvoiced consonants are copied as original waveform (crisper than WORLD)
        raw_mask = np.zeros(T, bool)
        for (s, c, pl) in zip(syls, clips, plans):
            p0, c0t, c1t, p1, pre_use, post_use = pl
            cs, ce = c['core']
            def put(t0, t1, src0, src1, hold=False):
                m = (times >= t0) & (times < t1)
                if not m.any() or src1 <= src0:
                    return m
                tt = times[m] - t0; D = t1 - t0; L = (src1 - src0) * dt
                if hold and D > 1.3 * L:
                    a_in = min(0.35 * L, 0.07); a_out = min(0.25 * L, 0.05)
                    c0_, c1_ = a_in, L - a_out
                    src = np.where(tt < a_in, tt, np.where(tt > D - a_out, L - (D - tt),
                                   c0_ + (tt - a_in) / max(1e-6, D - a_in - a_out) * (c1_ - c0_)))
                else:
                    src = tt / D * L
                idx = np.clip(src / dt + src0, src0, src1 - 1)
                lo = np.floor(idx).astype(int); hi = np.minimum(lo + 1, src1 - 1); w = (idx - lo)[:, None]
                sp[m] = np.exp((1 - w) * np.log(c['sp'][lo] + 1e-16) + w * np.log(c['sp'][hi] + 1e-16))
                ap[m] = (1 - w) * c['ap'][lo] + w * c['ap'][hi]
                f0[m] = np.where(c['vmask'][np.rint(idx).astype(int)], c['f0'][np.rint(idx).astype(int)], 0.0)
                return m
            # onset (unvoiced part): take the LAST pre_use seconds of the clip's pre-core part
            hp = c['hop']
            if pre_use > 0 and cs > 0:
                src0 = max(0, cs - int(round(pre_use / dt)))
                seg = c['raw'][src0 * hp:cs * hp]
                overlays.append((c0t - len(seg) / self.sr, seg, 'pre'))
                raw_mask |= (times >= c0t - len(seg) / self.sr) & (times < c0t)
            mcore = put(c0t, c1t, cs, ce, hold=True)
            core_mask |= mcore
            # sung vowels keep a steady level: from the beat to the release the
            # spectral-envelope energy is levelled (speech vowels swell and fade)
            vm = mcore & (times >= s.start)
            if vm.sum() > 6:
                e = sp[vm].sum(1)
                ref = np.percentile(e, 85)
                n_ = int(vm.sum()); ramp = np.ones(n_)
                k_ = min(2, n_); ramp[:k_] = np.linspace(0.7, 1, k_)
                rel = min(6, n_ // 4)
                if rel:
                    ramp[-rel:] = np.linspace(1, 0.6, rel)
                gain_ = np.clip(ref * ramp / (e + 1e-16), 0.3, 8.0)
                sp[vm] *= gain_[:, None]
            if post_use > 0 and ce < c['n']:
                e = min(c['n'], ce + int(round(post_use / dt)) + 1)
                seg = c['raw'][ce * hp:e * hp]
                seg = seg[:int(round((p1 - c1t) * self.sr))] if p1 > c1t else seg[:0]
                overlays.append((c1t, seg, 'post'))
                raw_mask |= (times >= c1t) & (times < c1t + len(seg) / self.sr)
            m_all = (times >= p0) & (times < p1)
            sung |= m_all
            target[m_all & (times < s.notes[0][0])] = midi_hz(s.notes[0][2] + oct_shift)
            for (ns, ne, mid, _st) in s.notes:
                target[m_all & (times >= ns) & (times < ne)] = midi_hz(mid + oct_shift)
            target[m_all & (times >= s.notes[-1][1])] = midi_hz(s.notes[-1][2] + oct_shift)
        voiced = (core_mask | (f0 > 0)) & (target > 0) & sung
        lt = np.log(np.where(voiced, target, 1.0))
        lf = lt.copy()
        k = int(20 / FP)
        for t in range(1, T):     # 20 ms connection between different consecutive pitches
            if voiced[t] and voiced[t - 1] and abs(lt[t] - lt[t - 1]) > 1e-3:
                a0, a1 = lt[t - 1], lt[t]
                for j in range(k):
                    if t + j < T and voiced[t + j] and abs(lt[t + j] - a1) < 1e-3:
                        lf[t + j] = a0 + (a1 - a0) * (j + 1) / (k + 1)
        newf0 = np.where(voiced, np.exp(lf), 0.0)
        good = core_mask & (f0 > 0)
        prof = np.median(ap[good], axis=0) if good.sum() > 5 else np.full(bins, 0.2)
        ap = np.where(voiced[:, None], np.minimum(ap, prof[None, :]), ap)
        alpha = float(self.v.get('formant', 1.0))
        if abs(alpha - 1.0) > 1e-3:
            src = np.arange(bins) / alpha
            sp = np.stack([np.interp(src, np.arange(bins), row) for row in sp])
            ap = np.stack([np.interp(src, np.arange(bins), row) for row in ap])
        sm = np.convolve(sung.astype(float), np.ones(3) / 3, mode='same')
        sp = sp * (sm[:, None] ** 2) + 1e-16
        # WORLD renders only the sung (voiced) core; consonant regions come from the raw clips
        sp[raw_mask & ~core_mask] = 1e-16
        y = pw.synthesize(np.ascontiguousarray(newf0), np.ascontiguousarray(sp), np.ascontiguousarray(ap), self.sr, FP)
        # level-match raw consonants to the WORLD output of the same voice
        core_rms = np.sqrt(np.mean(y ** 2) + 1e-12)
        clip_rms = float(np.median([c['core_rms'] for c in clips if c['core_rms'] > 0]) or 0.1)
        for t0, seg, kind in overlays:
            if len(seg) < 8:
                continue
            seg = seg.copy()
            f = min(len(seg) // 2, int(0.006 * self.sr))
            seg[:f] *= np.linspace(0, 1, f); seg[-f:] *= np.linspace(1, 0, f)
            i0 = int(round((t0 - t_first) * self.sr))
            if i0 < 0:
                seg = seg[-i0:]; i0 = 0
            j = min(len(y), i0 + len(seg))
            y[i0:j] += seg[:j - i0] * self.consonant_gain * core_rms / (clip_rms + 1e-9)
        return y.astype(np.float32), t_first


def build_syllables(perf: dict, score: dict, singer_for) -> list[tuple[list[Syl], list, str]]:
    """Phrase list: [(syls, words, voice_id)].  singer_for(section)->Singer."""
    tempos = score['tempo']
    raw = syllables(perf)
    words = words_from_syllables(raw)
    # phonemise in context (whole contiguous lines) so function words get
    # their weak forms ("a" -> ɐ, not the letter name)
    word_text = [''.join(clean_word(raw[i]['text']) for i in w) for w in words]
    word_ph = [None] * len(words)
    line = []
    def flush():
        if not line:
            return
        singer = singer_for(raw[words[line[0]][0]]['section'])
        sent = ' '.join(word_text[k] for k in line)
        ph = [p for s in singer.piper.phonemize(sent) for p in s]
        chunks, cur = [], []
        for p in ph:
            if p == ' ':
                if cur: chunks.append(cur); cur = []
            elif p in singer.idmap and p not in ',.!?;:':
                cur.append(p)
        if cur: chunks.append(cur)
        if len(chunks) == len(line):
            for k, c in zip(line, chunks):
                word_ph[k] = c
        else:                                  # espeak merged/split words: fall back per word
            for k in line:
                word_ph[k] = singer.word_phonemes(word_text[k])
        line.clear()
    prev_end, prev_sec = None, None
    for k, w in enumerate(words):
        first = raw[w[0]]['notes'][0]
        sec = raw[w[0]]['section']
        if line and (prev_end != first['tick'] or sec != prev_sec):
            flush()
        line.append(k)
        prev_end = raw[w[-1]]['notes'][-1]['tick'] + raw[w[-1]]['notes'][-1]['duration']
        prev_sec = sec
    flush()
    sylobjs = []
    for k, w in enumerate(words):
        text = word_text[k]
        sec = raw[w[0]]['section']
        singer = singer_for(sec)
        ph = word_ph[k]
        if singer.lang == 'en' and text.lower() == 'a' and ph == ['ə'] and 'ʌ' in singer.idmap:
            ph = ['ʌ']                         # sung article: 'uh', a lone schwa is too weak to carry a note
        parts = split_word(ph, len(w), singer.lang)
        for i, p in zip(w, parts):
            r = raw[i]
            notes = [(tick_to_sec(n['tick'], tempos), tick_to_sec(n['tick'] + n['duration'], tempos), n['midi'],
                      'staccato' in n.get('articulations', [])) for n in r['notes']]
            s = Syl(text=r['text'], phonemes=p, start=notes[0][0], end=notes[-1][1], notes=notes)
            s.nucleus = nucleus_span(p, singer.lang) if p else (0, 0)
            s.section = sec
            s.word = text
            s.word_index = k
            sylobjs.append(s)
    # phrases: break at rests / section changes
    phrases, cur = [], []
    for s in sylobjs:
        if cur and (abs(cur[-1].end - s.start) > 1e-6 or cur[-1].section != s.section):
            phrases.append(cur); cur = []
        cur.append(s)
    if cur:
        phrases.append(cur)
    return phrases


def render_voice(perf: dict, score: dict, voice_for_section, cache: Path, sr_out: int = 44100,
                 jitter_ms: float = 0.0, detune_cents: float = 0.0, seed: int = 7,
                 consonant_boost: float = 1.0):
    """Render the whole vocal line.  voice_for_section(i) -> voice id."""
    import librosa
    singers = {}

    def singer_for(sec):
        vid = voice_for_section(sec)
        if vid not in singers:
            singers[vid] = Singer(vid, cache, seed)
            singers[vid].consonant_gain *= consonant_boost
        return singers[vid]

    phrases = build_syllables(perf, score, singer_for)
    missing = [s.text for ph in phrases for s in ph if not s.phonemes]
    if missing:
        raise ValueError(f'No phonemes for syllables {missing[:10]} (check lyric/word split)')
    total = tick_to_sec(perf['end_tick'], score['tempo']) + 2.0
    out = np.zeros(int(total * sr_out) + sr_out)
    rng = np.random.default_rng(seed)
    timeline = []
    for ph in phrases:
        sg = singer_for(ph[0].section)
        if detune_cents:
            d = rng.uniform(-detune_cents, detune_cents)
            for s in ph:
                s.notes = [(a, b, m + d / 100, st) for (a, b, m, st) in s.notes]
        y, t0 = sg.sing_phrase(ph, [])
        if detune_cents:
            for s in ph:
                s.notes = [(a, b, round(m), st) for (a, b, m, st) in s.notes]
        y = librosa.resample(y, orig_sr=sg.sr, target_sr=sr_out)
        if jitter_ms:
            t0 += rng.uniform(-jitter_ms, jitter_ms) / 1000
        i0 = int(round(t0 * sr_out))
        if i0 < 0:
            y = y[-i0:]; i0 = 0
        fade = min(len(y), int(0.008 * sr_out))
        y[:fade] *= np.linspace(0, 1, fade); y[-fade:] *= np.linspace(1, 0, fade)
        out[i0:i0 + len(y)] += y[:len(out) - i0]
        for s in ph:
            timeline.append({'text': s.text, 'word': s.word, 'start': round(s.start, 4), 'end': round(s.end, 4),
                             'phonemes': ''.join(s.phonemes), 'voice': sg.v['id'], 'word_index': s.word_index,
                             'notes': [{'start': round(a, 4), 'end': round(b, 4), 'midi': m + 12 * sg.v.get('octave', 0),
                                        'staccato': st} for a, b, m, st in s.notes]})
    return out.astype(np.float32), timeline
