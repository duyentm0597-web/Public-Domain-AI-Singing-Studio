"""Voice registry: only voices whose training data licence allows commercial use.

Engine: Piper VITS models (rhasspy/piper-voices, MIT) driven with *our own
per-phoneme durations* (the model's duration predictor output is replaced by
a graph input), then re-pitched note by note with the WORLD vocoder.  The
voices therefore speak-sing exactly the score rhythm and pitch.

Child voices are SYNTHESISED (adult model + formant scaling).  No real child
was recorded or cloned.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

HF = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/'
REG_PATH = Path(__file__).resolve().parents[1] / 'voices' / 'registry.json'


def registry() -> dict:
    return json.loads(REG_PATH.read_text(encoding='utf8'))


def model_paths(model: str, cache: Path) -> tuple[Path, Path]:
    lang = model.split('-')[0]
    fam = lang.split('_')[0]
    _, name, quality = model.split('-')
    base = f'{fam}/{lang}/{name}/{quality}/{model}'
    cache.mkdir(parents=True, exist_ok=True)
    onnx_p, cfg_p = cache / f'{model}.onnx', cache / f'{model}.onnx.json'
    for url, p in ((HF + base + '.onnx', onnx_p), (HF + base + '.onnx.json', cfg_p),
                   (HF + base.rsplit('/', 1)[0] + '/MODEL_CARD', cache / f'{model}.MODEL_CARD')):
        if not p.exists() or p.stat().st_size < 400:
            print('download', url)
            urllib.request.urlretrieve(url, p)
    json.loads(cfg_p.read_text())  # fail loudly on an HTML/rate-limit page
    return onnx_p, cfg_p


def duration_model(onnx_p: Path) -> Path:
    """Patch the VITS graph: phoneme durations become an input ('durations'),
    the predicted durations stay available as an extra output."""
    out = onnx_p.with_suffix('.dur.onnx')
    if out.exists():
        return out
    import onnx
    m = onnx.load(str(onnx_p))
    g = m.graph
    ceil = [n for n in g.node if n.op_type == 'Ceil']
    if len(ceil) != 1:
        raise ValueError(f'{onnx_p.name}: expected exactly one Ceil node (VITS duration), found {len(ceil)}')
    name = ceil[0].output[0]
    g.input.append(onnx.helper.make_tensor_value_info('durations', onnx.TensorProto.FLOAT, [1, 1, None]))
    for n in g.node:
        for i, x in enumerate(n.input):
            if x == name:
                n.input[i] = 'durations'
    vi = onnx.helper.ValueInfoProto(); vi.name = name
    g.output.append(vi)
    onnx.save(m, str(out))
    return out


def resolve(voice_id: str) -> dict:
    reg = registry()['voices']
    if voice_id not in reg:
        raise KeyError(f'Unknown voice {voice_id}; available: {", ".join(reg)}')
    v = dict(reg[voice_id]); v['id'] = voice_id
    if not v.get('commercial_ok'):
        raise PermissionError(f'Voice {voice_id} is not cleared for commercial use')
    return v
