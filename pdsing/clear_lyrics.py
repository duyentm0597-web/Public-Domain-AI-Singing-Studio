"""Strict English lyric release gate for children's songs.

Run: python -m pdsing.clear_lyrics SONG_DIR --out NEW_DIR
Only a report is exported on failure. Passing audio is for human review,
not automatic publication. Existing studio.py render remains unchanged.
"""
from __future__ import annotations
import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

def tokens(s):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", s.lower().replace("’", "'"))

def word_errors(reference, heard):
    """Levenshtein distance, counting substitutions, deletions and insertions."""
    a, b = tokens(reference), tokens(heard)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + (x != y)))
        row = nxt
    return row[-1], len(a)

def strict_check(result):
    lines = result.get("lines", [])
    failures, total, errors = [], 0, 0
    for i, line in enumerate(lines, 1):
        e, n = word_errors(line.get("ref", ""), line.get("heard", ""))
        total += n
        errors += e
        if e or not n:
            failures.append({"line": i, "expected": line.get("ref"),
                             "heard": line.get("heard"), "errors": e})
    # Fail closed on missing, skipped or incomplete recognition.
    complete = bool(lines and total and total == result.get("ref_words")
                    and "skipped" not in result)
    return {"ok": complete and not failures, "complete": complete,
            "reference_words": total, "errors": errors,
            "wer": errors / total if total else None, "failed_lines": failures}

def run(song_dir, out, cache, model="medium"):
    import numpy as np
    import soundfile as sf
    from . import pipeline
    from .qa import lyric_recall
    song_dir, out, cache = map(Path, (song_dir, out, cache))
    # Refuse an existing destination so stale final audio cannot survive failure.
    out.mkdir(parents=True, exist_ok=False)
    song = json.loads((song_dir / "song.json").read_text(encoding="utf8"))
    report = {"status": "BLOCKED", "voice_checks": {}, "mix_checks": {},
              "human_review_required": True}
    try:
        if any(s.get("lang", "en") != "en" for s in (song.get("form") or [])):
            raise ValueError("This gate currently supports English only.")
        # Isolated staging: legacy force output never goes into the delivery folder.
        with tempfile.TemporaryDirectory(prefix="clear-lyrics-") as work:
            root = Path(work)
            src, stage = root / "song", root / "render"
            shutil.copytree(song_dir, src)
            song["clear_lyrics"] = True
            song["vocal_over_music_db"] = max(8, song.get("vocal_over_music_db", 8))
            (src / "song.json").write_text(json.dumps(song, ensure_ascii=False), encoding="utf8")
            captured = []
            def capture(y, sr, timeline, lang="en", model="medium"):
                if lang != "en":
                    raise ValueError("Non-English voice is not supported by strict English gate.")
                result = lyric_recall(y, sr, timeline, lang, model)
                captured.append((timeline, result))
                return result
            original = pipeline.lyric_recall
            pipeline.lyric_recall = capture
            try:
                base = pipeline.run(src, stage, cache, lyrics_check=True,
                                    force=True, whisper_model=model)
            finally:
                pipeline.lyric_recall = original
            note_checks = base.get("per_note", {})
            report["score_check"] = bool(base["verdict"].get("midi_matches_score") and
                note_checks and all(rows and all(n.get("ok") for n in rows)
                                    for rows in note_checks.values()))
            report["vocal_over_music_db"] = song["vocal_over_music_db"]
            voice_ids = list(base["voices"])
            if not voice_ids or len(captured) != len(voice_ids):
                raise ValueError("Missing voice recognition results.")
            mixed, sr = sf.read(stage / "final.wav", always_2d=True)
            mono = np.mean(mixed, axis=1)
            for vid, (timeline, recognition) in zip(voice_ids, captured):
                report["voice_checks"][vid] = strict_check(recognition)
                report["mix_checks"][vid] = strict_check(
                    lyric_recall(mono, sr, timeline, "en", model))
            passed = (report["score_check"] and
                      all(c["ok"] for c in report["voice_checks"].values()) and
                      all(c["ok"] for c in report["mix_checks"].values()))
            if passed:
                shutil.copytree(stage, out / "review_audio")
                report["status"] = "READY_FOR_HUMAN_REVIEW"
    except (Exception, SystemExit) as exc:
        report["error"] = str(exc)
    finally:
        (out / "clear_lyrics_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("song_dir", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--model", default="medium", choices=["medium", "large-v3"])
    args = p.parse_args()
    result = run(args.song_dir, args.out, args.cache, args.model)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "READY_FOR_HUMAN_REVIEW" else 1

if __name__ == "__main__":
    raise SystemExit(main())
