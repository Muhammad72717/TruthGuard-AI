"""Read-only audit of existing TruthGuard AI splits; writes a new report."""
import hashlib
import json
import re
from itertools import combinations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
SPLITS = ('train', 'validation', 'test')

def norm(s):
    return re.sub(r'\s+', ' ', str(s).lower()).strip()

def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()

def main():
    report = {'splits': {}, 'overlap': {}}
    keys = {}
    for name in SPLITS:
        path = ROOT / 'data' / 'splits' / f'{name}.csv'
        df = pd.read_csv(path, keep_default_na=False)
        if not {'title', 'text', 'label'}.issubset(df.columns):
            raise ValueError(f'{name}: required columns missing')
        if not df.label.isin(['fake', 'real']).all():
            raise ValueError(f'{name}: unexpected labels')
        title = df.title.map(norm)
        body = df.text.map(norm)
        full = (title + ' ' + body).str.strip()
        keys[name] = {k: set(v[v != ''].map(digest)) for k, v in {'full': full, 'body': body, 'title': title}.items()}
        markers = {
            'reuters_anywhere': df.text.str.contains(r'\breuters\b', case=False, regex=True),
            'reuters_parenthetical_first_300_chars': df.text.str[:300].str.contains(r'\(\s*reuters\s*\)', case=False, regex=True),
            'associated_press_marker_first_300_chars': df.text.str[:300].str.contains(r'\(\s*ap\s*\)|\bassociated press\b', case=False, regex=True),
        }
        info = {'records': len(df), 'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'labels': {str(k):int(v) for k,v in df.label.value_counts().items()}, 'empty_bodies': int((body == '').sum()), 'duplicate_full_rows': int(full.duplicated().sum()), 'duplicate_body_rows': int(body[body != ''].duplicated().sum()), 'markers_by_label': {}}
        for label in ['fake','real']:
            sel = df.label == label
            n = int(sel.sum())
            info['markers_by_label'][label] = {k: {'count': int((v & sel).sum()), 'percent': round(100*int((v & sel).sum())/n, 4) if n else None} for k,v in markers.items()}
        report['splits'][name] = info
    for a,b in combinations(SPLITS,2):
        report['overlap'][f'{a}_vs_{b}'] = {f'{k}_unique_overlap': len(keys[a][k] & keys[b][k]) for k in keys[a]}
    report['limitations'] = 'Exact normalized text overlap only; repeated headlines do not establish leakage. Publisher marker counts do not prove model reliance. Near duplicates, temporal and cross-source generalization require additional checks.'
    out = ROOT / 'reports' / 'split_integrity_audit.json'
    out.parent.mkdir(exist_ok=True)
    payload = json.dumps(report, indent=2)
    out.write_text(payload, encoding='utf-8')
    print(payload)
    print(f'\nSaved: {out}')

if __name__ == '__main__':
    main()
