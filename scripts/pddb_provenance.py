"""Match every dataset image against the official PDDB zip listing on Redape
(doi:10.48432/XA1OVL). An image is 'PDDB' if its original filename is in the
matching class zip. Writes results/provenance.json and the list of test files
outside PDDB, in test generator order (shuffle=False)."""
import json, re, sys, unicodedata, hashlib
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ZIPS = json.loads(Path(sys.argv[1]).read_text())  # zip name -> files
MAP = {  # final class -> (original folder in data/datasets, PDDB zip prefixes)
    'corn__common_rust': ('corn/Common Rust', []),
    'corn__gray_leaf_spot': ('corn/Gray Leaf Spot', []),
    'corn__healthy': ('corn/Healthy', []),
    'corn__northern_leaf_blight': ('corn/Northern Leaf Blight', ['Milho (Corn) - Mancha_Turcicum']),
    'corn__phaeosphaeria_leaf_spot': ('corn/Phaeosphaeria Leaf Spot', ['Milho (Corn) - Mancha_Branca']),
    'corn__physoderma_brown_spot': ('corn/Physoderma brown spot', ['Milho (Corn) - Mancha_Physoderma']),
    'corn__southern_leaf_blight': ('corn/Southern leaf blight', ['Milho (Corn) - Mancha_Bipolaris']),
    'corn__southern_rust': ('corn/Southern rust', ['Milho (Corn) - Ferrugem_Polissora']),
    'corn__tropical_rust': ('corn/Tropical rust', ['Milho (Corn) - Ferrugem_Branca']),
    'soybean__bacterial_blight': ('soybean/Bacterial blight', ['Soja (Soybean) - Crestamento Bacteriano']),
    'soybean__brown_spot': ('soybean/Brown spot', ['Soja (Soybean) - Septoria']),
    'soybean__copper_phytotoxicity': ('soybean/Copper Phytotoxicity', ['Soja (Soybean) - Fito de cobre']),
    'soybean__healthy': ('soybean/Healthy', ['Soja (Soybean) - Saudavel']),
    'soybean__mosaic_virus': ('soybean/Mosaic Virus', ['Soja (Soybean) - Folha Carijo']),
    'soybean__powldery_mildew': ('soybean/Powldery mildew', ['Soja (Soybean) - Oidio (']),
    'soybean__rust': ('soybean/Rust', ['Soja (Soybean) - Ferrugem (']),
    'sugarcane__red_stripe': ('sugarcane/Red Stripe', ['Cana (Sugarcane) - Podridao Vermelha']),
    'sugarcane__ring_spot': ('sugarcane/Ring Spot', ['Cana (Sugarcane) - Mancha Anelar (']),
    'sugarcane__rust': ('sugarcane/Rust', ['Cana (Sugarcane) - Ferrugem']),
}

def slug(name):
    txt = unicodedata.normalize('NFKD', name).encode('ASCII', 'ignore').decode('ASCII')
    return re.sub(r'[^a-z0-9_]', '', txt.lower().replace(' ', '_'))

def out_stem(fname):
    s = slug(Path(fname).stem)
    return s if len(s) <= 60 else s[:50] + '_' + hashlib.sha1(s.encode()).hexdigest()[:8]

report, outside_test = {}, set()
for cls, (folder, prefixes) in MAP.items():
    pddb_names = {Path(n).name.lower() for z, files in ZIPS.items()
                  if any(z.startswith(p) for p in prefixes) for n in files}
    orig = {}
    for f in (ROOT / 'data/datasets' / folder).iterdir():
        if f.name.startswith('.'):
            continue
        with Image.open(f) as im:
            size = im.size
        orig[out_stem(f.name)] = (f.name.lower() in pddb_names, size)
    row = {'pddb_zip_files': len(pddb_names)}
    for split in ('train', 'val', 'test'):
        files = sorted(p.name for p in (ROOT / 'data/processed' / split / cls).iterdir() if not p.name.startswith('.'))
        info = [orig.get(Path(n).stem[len(cls) + 9:]) for n in files]  # <cls>__<00000>__<stem>
        assert all(i is not None for i in info), (cls, split, [n for n, i in zip(files, info) if i is None][:3])
        row[split] = {'total': len(files), 'pddb': sum(i[0] for i in info),
                      'outside_pddb_256px': sum((not i[0]) and i[1] == (256, 256) for i in info)}
        if split == 'test':
            outside_test |= {f'{cls}/{n}' for n, i in zip(files, info) if not i[0]}
    report[cls] = row
tot = {s: {k: sum(r[s][k] for r in report.values()) for k in ('total', 'pddb', 'outside_pddb_256px')} for s in ('train', 'val', 'test')}
(ROOT / 'results/provenance.json').write_text(json.dumps({'per_class': report, 'totals': tot}, indent=2))
(ROOT / 'results/test_outside_pddb.txt').write_text('\n'.join(sorted(outside_test)))
print(json.dumps(tot, indent=1))
for c, r in report.items():
    t = {s: r[s]['total'] - r[s]['pddb'] for s in ('train', 'val', 'test')}
    print(f"{c:32s} total={sum(r[s]['total'] for s in ('train','val','test')):5d} outside_pddb={sum(t.values()):5d}")
