"""MAP and out_stem from pddb_provenance.py, importable without the Redape listing."""
import re, unicodedata, hashlib
from pathlib import Path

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

