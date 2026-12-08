from src.alpro.recognition.text_normalizer import TextNormalizer
import re

n = TextNormalizer()
raw = "id b 1l34 xyz 07 25"

# Simulate _select_candidate steps
cleaned, _ = n._clean_basic(raw)
print("CLEANED:", cleaned)

raw_tokens = n._tokenize(cleaned)
print("TOKENS:", raw_tokens)

# max_digit_run
max_digit_run = max([n._max_digit_run(t) for t in raw_tokens] + [0])
print("MAX DIGIT RUN:", max_digit_run)

# combined_date_pair check
has_adjacent_date_pair = False
for i in range(len(raw_tokens) - 1):
    if raw_tokens[i].isdigit() and raw_tokens[i+1].isdigit() and len(raw_tokens[i]) == 2 and len(raw_tokens[i+1]) == 2:
        has_adjacent_date_pair = True
        print(f"  Found adjacent date pair: {raw_tokens[i]} {raw_tokens[i+1]}")
        break
if not has_adjacent_date_pair:
    print("  No adjacent date pair found")

# Now let's see candidates and which get scored/skipped
candidates = []
if cleaned:
    candidates.append(cleaned)
max_n = min(4, len(raw_tokens))
for k in range(2, max_n + 1):
    for i in range(0, len(raw_tokens) - k + 1):
        candidates.append(" ".join(raw_tokens[i : i + k]))

if len(raw_tokens) >= 3:
    candidates.extend(n._reordered_candidates(raw_tokens))
    filtered_tokens = n._drop_date_like_tokens(raw_tokens)
    print("FILTERED TOKENS:", filtered_tokens)
    if filtered_tokens != raw_tokens and len(filtered_tokens) >= 2:
        candidates.append(" ".join(filtered_tokens))
        candidates.extend(n._reordered_candidates(filtered_tokens))

# Dedupe
seen = set()
uniq = []
for c in candidates:
    c2 = re.sub(r"\s+", " ", c).strip()
    if not c2 or c2 in seen:
        continue
    seen.add(c2)
    uniq.append(c2)

print("\nUNIQUE CANDIDATES:")
for c in uniq:
    print(f"  {c}")

# Score each, apply guard
print("\nSCORING WITH GUARD:")
for c in uniq:
    core_token = n._candidate_number_token(c)
    core_run = n._max_digit_run(core_token) if core_token else 0
    
    # Guard logic proposal
    effective_max = max(max_digit_run, 4 if has_adjacent_date_pair else 0)
    skip = core_run <= 2 and (max_digit_run >= 3 or has_adjacent_date_pair)
    
    if skip and core_token:
        norm, meta = n._normalize_plate_candidate(c)
        print(f"  SKIP (guard): {c:25s} -> core={core_token:6s} core_run={core_run}, effective_max={effective_max}")
        continue
    
    if core_token:
        norm, meta = n._normalize_plate_candidate(c)
        score = n._score_candidate(norm)
        print(f"  KEEP: {c:25s} -> {norm:15s} score={score} core={core_token}")
