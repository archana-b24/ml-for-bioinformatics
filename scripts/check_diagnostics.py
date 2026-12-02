"""Static and data-integrity checks for the Statistics & ctDNA track."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def fail(errors:list[str], message:str)->None: errors.append(message)
def main()->None:
    errors=[]; registry=(ROOT/'js/registry.js').read_text(encoding='utf-8')
    block=registry.split("id: 'diagnostics'",1)[1].split("\n  },\n];",1)[0]
    ids=re.findall(r"\['([a-z0-9-]+)',\s*'",block)
    if len(ids)!=21: fail(errors,f'expected 21 registered diagnostics lessons, got {len(ids)}')
    for topic in ids:
        path=ROOT/'js/diagnostics'/f'{topic}.js'
        if not path.exists(): fail(errors,f'{topic}: missing module'); continue
        src=path.read_text(encoding='utf-8')
        checks={'direct implementation': 'renderStructured' not in src and 'lessonSpec' not in src,
            'six chapters': all(f"chapter(main,'{x}'" in src or f"chapter(main, '{x}'" in src for x in ('what','why','where','how','pitfalls','recap')),
            'two figures': src.count('figure(')>=2, 'two worked examples': src.count('worked(')>=2,
            'two self-checks': src.count('quiz(')>=2, 'Python and R code': 'Python:' in src and 'R:' in src,
            'shared study': 'diagnosticStudyCard(' in src and 'loadDiagnosticStudy' in src}
        for name,ok in checks.items():
            if not ok: fail(errors,f'{topic}: missing {name}')
    data=json.loads((ROOT/'data/diagnostics/cohort.json').read_text(encoding='utf-8'))
    required={'patients','samples','regions','observations','results','truth','meta'}
    if not required<=data.keys(): fail(errors,f'data: missing {sorted(required-data.keys())}')
    if len(data.get('patients',[]))!=600: fail(errors,'data: expected 600 patients')
    pids={x['patient_id'] for x in data.get('patients',[])}; sids={x['sample_id'] for x in data.get('samples',[])}
    if not all(x['patient_id'] in pids for x in data.get('samples',[])): fail(errors,'data: orphan sample')
    if not all(x['sample_id'] in sids for x in data.get('observations',[])+data.get('results',[])): fail(errors,'data: orphan observation/result')
    if len(data.get('observations',[])) != len(sids)*len(data.get('regions',[])): fail(errors,'data: incomplete sample-region grid')
    if any(not 0<=x['methylated_molecules']<=x['unique_molecules'] for x in data.get('observations',[])): fail(errors,'data: invalid molecule count')
    for doc in ('DIAGNOSTICS_AUTHORING.md','INTERVIEW_MODE.md','diagnostics_research.md'):
        if not (ROOT/'docs'/doc).exists(): fail(errors,f'docs: missing {doc}')
    if errors:
        print('\n'.join(f'FAIL {x}' for x in errors)); sys.exit(1)
    print(f'OK {len(ids)} lessons; {len(pids)} patients; {len(sids)} samples; {len(data["observations"])} observations')
if __name__=='__main__': main()
