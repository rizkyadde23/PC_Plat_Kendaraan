from src.alpro.recognition.text_normalizer import TextNormalizer
import re

n = TextNormalizer()
raw = "id b 1l34 xyz 07 25"

cleaned, _ = n._clean_basic(raw)
raw_tokens = n._tokenize(cleaned)

# candidates as before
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
    if filtered_tokens != raw_tokens and len(filtered_tokens) >= 2:
        candidates.append(" ".join(filtered_tokens))
        candidates.extend(n._reordered_candidates(filtered_tokens))

seen = set()
uniq = []
for c in candidates:
    c2 = re.sub(r"\s+", " ", c).strip()
    if not c2 or c2 in seen:
        continue
    seen.add(c2)
    uniq.append(c2)

# effective max run considering adjacent 2-digit pairs
def effective_max(tokens):
    best = max([n._max_digit_run(t) for t in tokens] + [0])
    for i in range(len(tokens) - 1):
        if tokens[i].isdigit() and tokens[i+1].isdigit() and len(tokens[i]) == 2 and len(tokens[i+1]) == 2:
            combined = int(tokens[i] + tokens[i+1])
            if combined >= 100:
                best = max(best, combined if False else len(tokens[i]) + len(tokens[i+1]))
    return best

print("== candidates ==")
for c in uniq:
    norm, meta = n._normalize_plate_candidate(c)
    toks = n._tokenize(norm)
    # find number token: pure digits or mostly digits
    num_tok = None
    for t in toks:
        if t.isdigit() or n._mostly_digits(t):
            num_tok = t
            break
    num_run = n._max_digit_run(num_tok) if num_tok else 0
    print(f"{c:30s} norm={norm:20s} toks={toks} num_tok={num_tok} num_run={num_run}")
