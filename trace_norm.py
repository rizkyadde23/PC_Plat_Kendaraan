from src.alpro.recognition.text_normalizer import TextNormalizer

n = TextNormalizer()
raw = "id b 1l34 xyz 07 25"

# Candidate generation
result = n.normalize(raw)
print("FINAL:", result.text_normalized)
print()

# Manual trace
cleaned, _ = n._clean_basic(raw)
tokens = n._tokenize(cleaned)
print("TOKENS:", tokens)

# Generate all candidates
candidates = []
max_n = min(4, len(tokens))
for k in range(2, max_n + 1):
    for i in range(0, len(tokens) - k + 1):
        candidates.append(" ".join(tokens[i : i + k]))

candidates.extend(n._reordered_candidates(tokens))

filtered = n._drop_date_like_tokens(tokens)
print("FILTERED:", filtered)
if filtered != tokens and len(filtered) >= 2:
    candidates.append(" ".join(filtered))
    candidates.extend(n._reordered_candidates(filtered))

# Dedupe
seen = set()
uniq = []
for c in candidates:
    c2 = c.strip()
    if c2 not in seen:
        seen.add(c2)
        uniq.append(c2)

# Score top 10
scored = []
for c in uniq:
    norm_text, meta = n._normalize_plate_candidate(c)
    score = n._score_candidate(norm_text)
    scored.append((score, norm_text, c, meta))

scored.sort(reverse=True)
print("\nTOP 10:")
for i, (score, norm, orig, meta) in enumerate(scored[:10], 1):
    print(f"{i}. {orig:20s} -> {norm:15s} score={score[0] if isinstance(score, tuple) else score}")
