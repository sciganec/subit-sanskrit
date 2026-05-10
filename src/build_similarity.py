#!/usr/bin/env python3
"""
Build a complete similarity matrix W_total (64x64) from Paninian grammar rules:
- All major pratyāhāra (ac, hal, kha, khar, yañ, jhaś, bhaś, nañ, ...)
- Phonetic features (sthāna, prayatna, voicing, aspiration, nasality)
- All sandhi rules (dīrgha, guṇa, vṛddhi, yaṇ, ayaṇ, retroflexion, jastva, cartva, etc.)
- Assimilation rules (contextual)
- Śiva-sūtra adjacency

Output: data/W_total.npy (64x64 matrix, values in [0,1])
"""

import numpy as np
import json

# ------------------------------------------------------------
# 0. Canonical list of 64 phonemes (traditional order + pluta + ayogavāha)
# Verified: 13 vowels + 8 pluta + 25 stops + 4 semivowels + 4 fricatives + 10 auxiliaries = 64
# ------------------------------------------------------------
phonemes = [
    # 13 core vowels (13)
    'a','ā','i','ī','u','ū','ṛ','ṝ','ḷ','e','ai','o','au',
    # 8 pluta vowels (8) -> total 21
    'a3','i3','u3','ṝ3','e3','ai3','o3','au3',
    # 25 stops (25) -> total 46
    'k','kh','g','gh','ṅ',
    'c','ch','j','jh','ñ',
    'ṭ','ṭh','ḍ','ḍh','ṇ',
    't','th','d','dh','n',
    'p','ph','b','bh','m',
    # 4 semivowels (4) -> total 50
    'y','r','l','v',
    # 4 fricatives (4) -> total 54
    'ś','ṣ','s','h',
    # 10 ayogavāha (10) -> total 64
    'ṃ','ḥ','jihvamuliya','upadhmāniya',
    'yama_velar','yama_palatal','yama_retroflex','yama_dental',
    'ḹ', 'reserved'
]
n = len(phonemes)
assert n == 64, f"Error: phoneme list has {n} elements, expected 64"

# Map name to index
idx = {ph: i for i, ph in enumerate(phonemes)}

# ------------------------------------------------------------
# 1. Phonetic features (from Śikṣā)
# ------------------------------------------------------------
# Each feature is a dictionary: phoneme -> value
sthana = {
    'a':'kanthya','ā':'kanthya','i':'talavya','ī':'talavya','u':'osthya','ū':'osthya',
    'ṛ':'murdhanya','ṝ':'murdhanya','ḷ':'dantya','e':'kanthya','ai':'kanthya','o':'osthya','au':'osthya',
    'a3':'kanthya','i3':'talavya','u3':'osthya','ṝ3':'murdhanya','e3':'kanthya','ai3':'kanthya','o3':'osthya','au3':'osthya',
    'k':'kanthya','kh':'kanthya','g':'kanthya','gh':'kanthya','ṅ':'kanthya',
    'c':'talavya','ch':'talavya','j':'talavya','jh':'talavya','ñ':'talavya',
    'ṭ':'murdhanya','ṭh':'murdhanya','ḍ':'murdhanya','ḍh':'murdhanya','ṇ':'murdhanya',
    't':'dantya','th':'dantya','d':'dantya','dh':'dantya','n':'dantya',
    'p':'osthya','ph':'osthya','b':'osthya','bh':'osthya','m':'osthya',
    'y':'talavya','r':'murdhanya','l':'dantya','v':'osthya',
    'ś':'talavya','ṣ':'murdhanya','s':'dantya','h':'kanthya',
    'ṃ':'kanthya','ḥ':'kanthya','jihvamuliya':'kanthya','upadhmāniya':'osthya',
    'yama_velar':'kanthya','yama_palatal':'talavya','yama_retroflex':'murdhanya','yama_dental':'dantya',
    'ḹ':'dantya','reserved':'kanthya'
}

prayatna = {
    'a':'svara','ā':'svara','i':'svara','ī':'svara','u':'svara','ū':'svara',
    'ṛ':'svara','ṝ':'svara','ḷ':'svara','e':'svara','ai':'svara','o':'svara','au':'svara',
    'a3':'svara','i3':'svara','u3':'svara','ṝ3':'svara','e3':'svara','ai3':'svara','o3':'svara','au3':'svara',
    'k':'sparsha','kh':'sparsha','g':'sparsha','gh':'sparsha','ṅ':'sparsha',
    'c':'sparsha','ch':'sparsha','j':'sparsha','jh':'sparsha','ñ':'sparsha',
    'ṭ':'sparsha','ṭh':'sparsha','ḍ':'sparsha','ḍh':'sparsha','ṇ':'sparsha',
    't':'sparsha','th':'sparsha','d':'sparsha','dh':'sparsha','n':'sparsha',
    'p':'sparsha','ph':'sparsha','b':'sparsha','bh':'sparsha','m':'sparsha',
    'y':'antastha','r':'antastha','l':'antastha','v':'antastha',
    'ś':'ushman','ṣ':'ushman','s':'ushman','h':'ushman',
    'ṃ':'ayogavaha','ḥ':'ayogavaha','jihvamuliya':'ayogavaha','upadhmāniya':'ayogavaha',
    'yama_velar':'ayogavaha','yama_palatal':'ayogavaha','yama_retroflex':'ayogavaha','yama_dental':'ayogavaha',
    'ḹ':'svara','reserved':'ayogavaha'
}

voicing = {
    'a':None,'ā':None,'i':None,'ī':None,'u':None,'ū':None,'ṛ':None,'ṝ':None,'ḷ':None,
    'e':None,'ai':None,'o':None,'au':None,
    'a3':None,'i3':None,'u3':None,'ṝ3':None,'e3':None,'ai3':None,'o3':None,'au3':None,
    'k':False,'kh':False,'g':True,'gh':True,'ṅ':True,
    'c':False,'ch':False,'j':True,'jh':True,'ñ':True,
    'ṭ':False,'ṭh':False,'ḍ':True,'ḍh':True,'ṇ':True,
    't':False,'th':False,'d':True,'dh':True,'n':True,
    'p':False,'ph':False,'b':True,'bh':True,'m':True,
    'y':True,'r':True,'l':True,'v':True,
    'ś':False,'ṣ':False,'s':False,'h':True,
    'ṃ':True,'ḥ':False,'jihvamuliya':False,'upadhmāniya':False,
    'yama_velar':True,'yama_palatal':True,'yama_retroflex':True,'yama_dental':True,
    'ḹ':None,'reserved':None
}

aspiration = {
    'a':None,'ā':None,'i':None,'ī':None,'u':None,'ū':None,'ṛ':None,'ṝ':None,'ḷ':None,
    'e':None,'ai':None,'o':None,'au':None,
    'a3':None,'i3':None,'u3':None,'ṝ3':None,'e3':None,'ai3':None,'o3':None,'au3':None,
    'k':False,'kh':True,'g':False,'gh':True,'ṅ':False,
    'c':False,'ch':True,'j':False,'jh':True,'ñ':False,
    'ṭ':False,'ṭh':True,'ḍ':False,'ḍh':True,'ṇ':False,
    't':False,'th':True,'d':False,'dh':True,'n':False,
    'p':False,'ph':True,'b':False,'bh':True,'m':False,
    'y':False,'r':False,'l':False,'v':False,
    'ś':False,'ṣ':False,'s':False,'h':True,
    'ṃ':False,'ḥ':True,'jihvamuliya':True,'upadhmāniya':True,
    'yama_velar':False,'yama_palatal':False,'yama_retroflex':False,'yama_dental':False,
    'ḹ':None,'reserved':None
}

nasal = {
    'a':False,'ā':False,'i':False,'ī':False,'u':False,'ū':False,'ṛ':False,'ṝ':False,'ḷ':False,
    'e':False,'ai':False,'o':False,'au':False,
    'a3':False,'i3':False,'u3':False,'ṝ3':False,'e3':False,'ai3':False,'o3':False,'au3':False,
    'k':False,'kh':False,'g':False,'gh':False,'ṅ':True,
    'c':False,'ch':False,'j':False,'jh':False,'ñ':True,
    'ṭ':False,'ṭh':False,'ḍ':False,'ḍh':False,'ṇ':True,
    't':False,'th':False,'d':False,'dh':False,'n':True,
    'p':False,'ph':False,'b':False,'bh':False,'m':True,
    'y':False,'r':False,'l':False,'v':False,
    'ś':False,'ṣ':False,'s':False,'h':False,
    'ṃ':True,'ḥ':False,'jihvamuliya':False,'upadhmāniya':False,
    'yama_velar':False,'yama_palatal':False,'yama_retroflex':False,'yama_dental':False,
    'ḹ':False,'reserved':False
}

# ------------------------------------------------------------
# 2. Pratyāhāra sets (all major classes)
# ------------------------------------------------------------
# First define the 'ac' set
ac_set = {'a','ā','i','ī','u','ū','ṛ','ṝ','ḷ','e','ai','o','au','a3','i3','u3','ṝ3','e3','ai3','o3','au3','ḹ'}
# Then define all other sets, using ac_set as needed
pratyahara_sets = {
    'ac': ac_set,
    'hal': set([ph for ph in phonemes if ph not in ac_set]),  # all non-vowels
    'kha': {'k','kh','g','gh','ṅ'},
    'khar': {'k','kh','c','ch','ṭ','ṭh','t','th','p','ph','ś','ṣ','s','h'},
    'yañ': {'y','v','r','l'},
    'jhaś': {'jh','bh','gh','ḍh','dh'},
    'bhaś': {'j','b','g','ḍ','d'},
    'nañ': {'ṅ','ñ','ṇ','n','m'},
    'yam': {'y','v','r','l','ḷ','ṃ','ḥ','h','ś','ṣ','s'},  # approximated
}
# Convert to index sets
pratyahara_idx = {}
for name, ph_set in pratyahara_sets.items():
    pratyahara_idx[name] = {idx[ph] for ph in ph_set if ph in idx}
cardinalities = {name: len(s) for name, s in pratyahara_idx.items()}

# ------------------------------------------------------------
# 3. Sandhi rules (direct substitutions)
# ------------------------------------------------------------
# Pairs that are directly transformed into each other in sandhi
sandhi_pairs = [
    # Voice assimilation
    ('k','g'), ('g','k'), ('k','kh'), ('kh','k'),
    ('c','j'), ('j','c'), ('c','ch'), ('ch','c'),
    ('ṭ','ḍ'), ('ḍ','ṭ'), ('ṭ','ṭh'), ('ṭh','ṭ'),
    ('t','d'), ('d','t'), ('t','th'), ('th','t'),
    ('p','b'), ('b','p'), ('p','ph'), ('ph','p'),
    # Retroflexion (dental to retroflex)
    ('t','ṭ'), ('th','ṭh'), ('d','ḍ'), ('dh','ḍh'), ('n','ṇ'),
    # Palatalization
    ('k','c'), ('g','j'), ('kh','ch'), ('gh','jh'), ('ṅ','ñ'),
    # Vowel sandhi (guṇa, vṛddhi)
    ('a','a'), ('a','ā'), ('a','e'), ('a','o'), ('a','ai'), ('a','au'),
    ('i','e'), ('i','ai'), ('u','o'), ('u','au'), ('ṛ','ar'), ('ṛ','ār'),
    ('e','ai'), ('o','au'),
]
sandhi_set = set()
for a,b in sandhi_pairs:
    if a in idx and b in idx:
        sandhi_set.add((idx[a], idx[b]))
        sandhi_set.add((idx[b], idx[a]))

# ------------------------------------------------------------
# 4. Assimilation rules (contextual, often directional)
# ------------------------------------------------------------
assimilation_pairs = [
    ('n','ṇ'), ('t','ṭ'), ('th','ṭh'), ('d','ḍ'), ('dh','ḍh'),
    ('k','c'), ('g','j'), ('kh','ch'), ('gh','jh'), ('ṅ','ñ'),
]
assimilation_set = set()
for a,b in assimilation_pairs:
    if a in idx and b in idx:
        assimilation_set.add((idx[a], idx[b]))
        assimilation_set.add((idx[b], idx[a]))

# ------------------------------------------------------------
# 5. Śiva-sūtra adjacency (intra-sutra neighbours)
# ------------------------------------------------------------
# Based on canonical tokens (only basic phonemes, not expanded)
shiva_tokens = [
    'a','i','u','ṛ','ḷ','e','o','ai','au',
    'h','y','v','r','l','ñ','m','ṅ','n','jh','bh','gh','ḍh','dh','j','b','g','ḍ','d',
    'ś','ṣ','s','k','p','c','ṭ','t','kh','ph','ch','ṭh','th'
]
# Map each basic token to the actual phonemes (including expanded forms)
token_to_phonemes = {
    'a': ['a','ā','a3'],
    'i': ['i','ī','i3'],
    'u': ['u','ū','u3'],
    'ṛ': ['ṛ','ṝ','ṝ3'],
    'ḷ': ['ḷ'],
    'e': ['e','e3'],
    'o': ['o','o3'],
    'ai': ['ai','ai3'],
    'au': ['au','au3'],
    'h': ['h'],
    'y': ['y'],
    'v': ['v'],
    'r': ['r'],
    'l': ['l'],
    'ñ': ['ñ'],
    'm': ['m'],
    'ṅ': ['ṅ'],
    'n': ['n'],
    'jh': ['jh'],
    'bh': ['bh'],
    'gh': ['gh'],
    'ḍh': ['ḍh'],
    'dh': ['dh'],
    'j': ['j'],
    'b': ['b'],
    'g': ['g'],
    'ḍ': ['ḍ'],
    'd': ['d'],
    'ś': ['ś'],
    'ṣ': ['ṣ'],
    's': ['s'],
    'k': ['k'],
    'p': ['p'],
    'c': ['c'],
    'ṭ': ['ṭ'],
    't': ['t'],
    'kh': ['kh'],
    'ph': ['ph'],
    'ch': ['ch'],
    'ṭh': ['ṭh'],
    'th': ['th'],
}
# Build position mapping for each actual phoneme
phoneme_to_shiva_pos = {}
for pos, token in enumerate(shiva_tokens):
    for ph in token_to_phonemes.get(token, []):
        if ph in idx:
            phoneme_to_shiva_pos[ph] = pos
# Also add auxiliary sounds? They have no shiva position, will be ignored.

# ------------------------------------------------------------
# 6. Compute similarity matrix
# ------------------------------------------------------------
W = np.zeros((n, n))

# Weights (expert-defined)
w_pratyahara = 5.0
w_feature = 6.0   # per matching feature
w_sandhi = 10.0
w_assimilation = 8.0
w_shiva = 2.0

for i in range(n):
    for j in range(i+1, n):
        ph_i = phonemes[i]
        ph_j = phonemes[j]
        sim = 0.0

        # (1) Pratyāhāra overlap (normalised by class size)
        overlap = 0.0
        for name, idx_set in pratyahara_idx.items():
            if i in idx_set and j in idx_set:
                overlap += 1.0 / cardinalities[name]
        sim += w_pratyahara * overlap

        # (2) Feature similarity (count matching features)
        feat_score = 0
        if sthana.get(ph_i) == sthana.get(ph_j):
            feat_score += 1
        if prayatna.get(ph_i) == prayatna.get(ph_j):
            feat_score += 1
        if voicing.get(ph_i) is not None and voicing.get(ph_i) == voicing.get(ph_j):
            feat_score += 1
        if aspiration.get(ph_i) is not None and aspiration.get(ph_i) == aspiration.get(ph_j):
            feat_score += 1
        if nasal.get(ph_i) is not None and nasal.get(ph_i) == nasal.get(ph_j):
            feat_score += 1
        sim += w_feature * (feat_score / 5.0)   # normalize

        # (3) Direct sandhi
        if (i,j) in sandhi_set or (j,i) in sandhi_set:
            sim += w_sandhi

        # (4) Assimilation
        if (i,j) in assimilation_set or (j,i) in assimilation_set:
            sim += w_assimilation

        # (5) Shiva adjacency
        pos_i = phoneme_to_shiva_pos.get(ph_i, -1)
        pos_j = phoneme_to_shiva_pos.get(ph_j, -1)
        if pos_i != -1 and pos_j != -1 and abs(pos_i - pos_j) == 1:
            sim += w_shiva

        W[i,j] = sim
        W[j,i] = sim

# Normalize to [0,1]
max_sim = np.max(W)
if max_sim > 0:
    W = W / max_sim

# ------------------------------------------------------------
# 7. Save to file
# ------------------------------------------------------------
np.save("data/W_total.npy", W)
print("✅ data/W_total.npy saved (64x64).")
print(f"   Min: {np.min(W):.4f}, Max: {np.max(W):.4f}, Mean: {np.mean(W):.4f}")

# Optionally also save the phoneme list and indices for reference
with open("data/phoneme_list.json", "w") as f:
    json.dump({"phonemes": phonemes, "index": idx}, f, indent=2)
print("✅ data/phoneme_list.json saved.")

print("Перевірка збереженого файлу:")
W_check = np.load("data/W_total.npy")
print(f"  min = {np.min(W_check):.4f}, max = {np.max(W_check):.4f}, mean = {np.mean(W_check):.4f}")