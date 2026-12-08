from src.alpro.recognition.text_normalizer import TextNormalizer
n = TextNormalizer()
raw = "ID B 1L34 XYZ 07.25"
candidates = []
raw_tokens = n._tokenize(raw)
max_n = min(4, len(raw_tokens))
for k in range(2, max_n + 1):
    for i in range(0, len(raw_tokens) - k + 1):
        candidates.append(" ".join(raw_tokens[i : i + k]))
candidates.extend(n._reordered_candidates(raw_tokens))
filtered = n._drop_date_like_tokens(raw_tokens)
if filtered != raw_tokens and len(filtered) >= 2:
    candidates.append(" ".join(filtered))
    candidates.extend(n._reordered_candidates(filtered))

seen = set(); uniq=[]
for c in candidates:
    c2 = c.strip()
    if c2 not in seen:
        seen.add(c2); uniq.append(c2)
# check for ones that normalize to 'ID 0725 XYZ'
for c in uniq:
    norm, meta = n._normalize_plate_candidate(c)
    if '0725' in norm:
        print('CAND:', repr(c), '->', repr(norm))
