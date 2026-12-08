from src.alpro.recognition.text_normalizer import TextNormalizer

n = TextNormalizer()
raw = "ID B 1L34 XYZ 07.25"
tokens = n._tokenize(raw)
print("tokens:", tokens)
raw_tokens = n._tokenize(raw)
candidates = []
max_n = min(4, len(raw_tokens))
for k in range(2, max_n + 1):
    for i in range(0, len(raw_tokens) - k + 1):
        candidates.append(" ".join(raw_tokens[i : i + k]))
for c in candidates:
    core = n._candidate_number_token(c)
    norm_c, meta = n._normalize_plate_candidate(c)
    score = n._score_candidate(norm_c)
    print(f"cand={c!r:35} core={core!r:10} norm={norm_c!r:25} score={score}")
