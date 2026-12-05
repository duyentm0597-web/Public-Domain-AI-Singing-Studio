"""Public-Domain AI Singing Studio CLI.

v0.1 commands (lock/verify/discover/rights-check) need only the standard library.
v0.2 commands (render/pdmx-*/crosscheck/voices) need requirements.txt.
"""
import argparse, json, hashlib, struct, urllib.request, urllib.parse
from pathlib import Path
from fractions import Fraction as F
import xml.etree.ElementTree as ET

PPQ=480

def require(test, msg):
    if not test: raise ValueError(msg)

def ticks(x):
    n=x*PPQ
    require(n.denominator==1, 'Rhythm exceeds MIDI tick resolution')
    return int(n)

def read_score(path, bpm=None, part_id=None, verse='1'):
    root=ET.parse(path).getroot()
    for node in root.iter(): node.tag=node.tag.split('}')[-1]
    require(root.tag=='score-partwise', 'Use uncompressed score-partwise MusicXML')
    parts=root.findall('part')
    require(parts, 'No parts found')
    require(part_id or len(parts)==1, 'Choose --part for multi-part score')
    part=next((p for p in parts if not part_id or p.get('id')==part_id),None)
    require(part is not None, 'Part not found')
    for tag in ('repeat','ending','backup','chord','grace','transpose','tie','tied','wedge','glissando','slide','ornaments','segno','coda','fermata'):
        require(part.find('.//'+tag) is None, f'Unsupported {tag}: expand or resolve in score editor first')
    require(not any(any(k in s.attrib for k in ('dacapo','dalsegno','tocoda','fine','segno','coda')) for s in part.iter('sound')), 'Resolve navigation first')
    div=None; pos=F(0); events=[]; tempos=[]; meters=[]; chords=[]; slurs=[]
    if bpm is not None:
        require(0<bpm<=400,'Invalid BPM'); tempos.append({'tick':0,'bpm':float(bpm)})
    for measure in part.findall('measure'):
        start=pos
        for e in measure:
            if e.tag=='attributes':
                if e.findtext('divisions'): div=int(e.findtext('divisions'))
                time=e.find('time')
                if time is not None:
                    require(len(time.findall('beats'))==1, 'Complex meter unsupported')
                    beats=int(time.findtext('beats')); unit=int(time.findtext('beat-type'))
                    meters.append({'tick':ticks(pos),'beats':beats,'beat_type':unit})
            elif e.tag=='direction':
                require(e.find('offset') is None, 'Resolve direction offsets first')
                sound=e.find('sound'); metro=e.find('direction-type/metronome')
                value=sound.get('tempo') if sound is not None else None
                if metro is not None and value is None:
                    require(metro.findtext('beat-unit')=='quarter' and metro.find('beat-unit-dot') is None, 'Use explicit quarter-note tempo')
                    value=metro.findtext('per-minute')
                if value is not None:
                    v=float(value); require(0<v<=400,'Invalid tempo')
                    if bpm is None: tempos.append({'tick':ticks(pos),'bpm':v})
                    else: require(v==float(bpm), 'Explicit BPM conflicts with score tempo')
            elif e.tag=='harmony':
                require(e.find('offset') is None,'Resolve harmony offset first')
                chords.append({'tick':ticks(pos),'symbol_xml':ET.tostring(e,encoding='unicode')})
            elif e.tag in ('note','forward'):
                require(div and div>0,'Missing divisions')
                duration=F(int(e.findtext('duration','0')),div); require(duration>0,'Missing duration')
                if e.tag=='note' and e.find('rest') is None:
                    p=e.find('pitch'); require(p is not None,'Unpitched note unsupported')
                    semitone=F(p.findtext('alter','0')); require(semitone.denominator==1,'Microtonal pitch unsupported')
                    midi=12*(int(p.findtext('octave'))+1)+{'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}[p.findtext('step')]+int(semitone)
                    require(0<=midi<=127,'Invalid MIDI pitch')
                    ly=next((l for l in e.findall('lyric') if l.get('number','1')==verse),None)
                    lyric=(' '.join(t.text or '' for t in ly.findall('text')) if ly is not None else '')
                    events.append({'tick':ticks(pos),'duration':ticks(duration),'midi':midi,'lyric':lyric,'syllabic':ly.findtext('syllabic') if ly is not None else None,'measure':measure.get('number')})
                    for slur in e.findall('notations/slur'): slurs.append({'tick':ticks(pos),'type':slur.get('type'),'number':slur.get('number','1')})
                pos+=duration
        if meters and measure.get('implicit')!='yes':
            m=meters[-1]; expected=F(m['beats']*4,m['beat_type'])
            require(pos-start==expected,f'Measure {measure.get("number")} duration mismatch; resolve pickup/partial bars explicitly')
    require(events,'No melody notes'); require(tempos and tempos[0]['tick']==0,'No starting tempo: supply verified --bpm')
    require(meters and meters[0]['tick']==0,'No starting meter')
    payload={'ppq':PPQ,'end_tick':ticks(pos),'notes':events,'tempo':tempos,'meter':meters,'harmony':chords,'slurs':slurs,'verse':verse}
    payload['lock_sha256']=digest(payload)
    return payload

def digest(obj):
    return hashlib.sha256(json.dumps({k:v for k,v in obj.items() if k!='lock_sha256'},sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def vlq(n):
    require(n>=0,'Negative delta'); a=[n&127]; n>>=7
    while n: a.insert(0,(n&127)|128); n>>=7
    return bytes(a)

def midi_bytes(score):
    ev=[]
    for t in score['tempo']: ev.append((t['tick'],0,b'\xff\x51\x03'+round(60000000/t['bpm']).to_bytes(3,'big')))
    for m in score['meter']:
        d=m['beat_type']; require(d>0 and d&(d-1)==0,'Invalid meter denominator'); ev.append((m['tick'],0,bytes([255,88,4,m['beats'],d.bit_length()-1,24,8])))
    for n in score['notes']:
        ev.append((n['tick'],2,bytes([144,n['midi'],80]))); ev.append((n['tick']+n['duration'],1,bytes([128,n['midi'],0])))
    track=b''; prev=0
    for t,_,data in sorted(ev): track+=vlq(t-prev)+data; prev=t
    track+=vlq(score['end_tick']-prev)+b'\xff\x2f\x00'
    return b'MThd'+struct.pack('>IHHH',6,0,1,PPQ)+b'MTrk'+struct.pack('>I',len(track))+track

def discover(query):
    # Candidate metadata only: not copyright clearance, never auto-download.
    params={'action':'query','generator':'search','gsrsearch':query+' sheet music','gsrnamespace':6,'gsrlimit':20,'prop':'imageinfo','iiprop':'url|extmetadata','format':'json'}
    url='https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(params)
    req=urllib.request.Request(url,headers={'User-Agent':'PD-AI-Singing-Studio/0.1 (interactive research prototype)'})
    with urllib.request.urlopen(req,timeout=25) as r: data=json.load(r)
    out=[]
    for p in data.get('query',{}).get('pages',{}).values():
        if not p.get('imageinfo'): continue
        i=p['imageinfo'][0]; m=i.get('extmetadata',{})
        out.append({'title':p['title'],'source':i.get('descriptionurl'),'file':i.get('url'),'reported_license':m.get('LicenseShortName',{}).get('value'),'license_url':m.get('LicenseUrl',{}).get('value'),'status':'REVIEW_REQUIRED'})
    return out

def rights_check(manifest):
    for key in ['composition','lyrics','score_edition','arrangement','voice_model','instrument_samples']:
        entry=manifest.get(key,{})
        require(entry.get('status')=='APPROVED' and entry.get('evidence') and entry.get('license') and entry.get('reviewer') and entry.get('territories'),f'Not cleared: {key}')
    return True  # administrative gate, not a legal determination

def main():
    p=argparse.ArgumentParser(description='Public-Domain AI Singing Studio')
    sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('lock', help='strict MusicXML reader (v0.1): locked.json + melody.mid'); s.add_argument('score'); s.add_argument('--bpm',type=float); s.add_argument('--part'); s.add_argument('--verse',default='1'); s.add_argument('--out',default='output')
    s=sub.add_parser('discover', help='Wikimedia Commons candidates (needs internet)'); s.add_argument('title')
    s=sub.add_parser('verify'); s.add_argument('locked'); s.add_argument('candidate')
    s=sub.add_parser('rights-check'); s.add_argument('manifest')
    s=sub.add_parser('render', help='sing a song folder (songs/<slug>) -> WAV/MP3/MIDI/QA/licence')
    s.add_argument('song'); s.add_argument('--out', default=None); s.add_argument('--cache', default='cache/voices')
    s.add_argument('--no-lyrics-check', action='store_true'); s.add_argument('--force', action='store_true', help='export even if QA fails (marked FAILED)')
    s.add_argument('--whisper', default='small'); s.add_argument('--sections', default=None, help='e.g. 0,1 to render only some form sections')
    s=sub.add_parser('pdmx-fetch', help='download + unpack the PDMX public-domain score dataset'); s.add_argument('--cache', default='cache/pdmx')
    s=sub.add_parser('pdmx-search', help='search PDMX (CC0 / Public Domain Mark only)'); s.add_argument('query'); s.add_argument('--root', default='cache/pdmx/PDMX'); s.add_argument('--limit', type=int, default=20)
    s=sub.add_parser('crosscheck', help='compare a transcription with PDMX editions of the same song'); s.add_argument('score'); s.add_argument('query'); s.add_argument('--root', default='cache/pdmx/PDMX'); s.add_argument('--measures', default=None)
    s=sub.add_parser('voices', help='list licensed voices')
    a=p.parse_args()
    if a.cmd=='discover': print(json.dumps(discover(a.title),ensure_ascii=False,indent=2)); return
    if a.cmd=='rights-check': rights_check(json.loads(Path(a.manifest).read_text(encoding='utf8'))); print('Recorded approvals present; not a legal guarantee'); return
    if a.cmd=='verify':
        l,r=[json.loads(Path(x).read_text(encoding='utf8')) for x in (a.locked,a.candidate)]
        require(l.get('lock_sha256')==digest(l),'Reference hash invalid'); require(digest(l)==digest(r),'Score differs'); print('Score data match (not rendered audio)'); return
    if a.cmd=='render':
        from pdsing.pipeline import run
        song=Path(a.song); out=Path(a.out or Path('output')/song.name)
        secs=[int(x) for x in a.sections.split(',')] if a.sections else None
        rep=run(song,out,Path(a.cache),lyrics_check=not a.no_lyrics_check,force=a.force,whisper_model=a.whisper,only_sections=secs)
        print(json.dumps(rep['verdict'],indent=1)); return
    if a.cmd=='pdmx-fetch':
        from pdsing import pdmx; print(pdmx.fetch(Path(a.cache))); return
    if a.cmd=='pdmx-search':
        from pdsing import pdmx; print(json.dumps(pdmx.search(Path(a.root),a.query,a.limit),ensure_ascii=False,indent=1)); return
    if a.cmd=='crosscheck':
        from pdsing import pdmx; from pdsing.score import load_score
        sc=load_score(a.score,bpm=120); notes=sc['notes']
        if a.measures:
            lo,hi=map(int,a.measures.split('-')); notes=[n for n in notes if lo<=n['measure']<=hi]
        res=[]
        for h in pdmx.search(Path(a.root),a.query,200):
            try: c=pdmx.melody(Path(a.root),h['path'])
            except Exception: continue
            res.append({**pdmx.crosscheck(notes,c),'title':h['title'],'license':h['license'],'path':h['path']})
        res.sort(key=lambda r:(-r['pitch_interval_match'],-r['pitch_rhythm_match']))
        print(json.dumps(res[:10],ensure_ascii=False,indent=1)); return
    if a.cmd=='voices':
        from pdsing.voices import registry
        for k,v in registry()['voices'].items(): print(f"{k:15s} {v['lang']} {v['kind']:24s} {v['dataset_license']:15s} {v['model']}")
        return
    data=read_score(a.score,a.bpm,a.part,a.verse); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    (out/'locked.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8'); (out/'melody.mid').write_bytes(midi_bytes(data)); print(out/'locked.json')

if __name__=='__main__': main()
