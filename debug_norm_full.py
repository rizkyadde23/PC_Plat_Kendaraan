from src.alpro.recognition.text_normalizer import TextNormalizer

n = TextNormalizer()
raw = "ID B 1L34 XYZ 07.25"
r = n.normalize(raw)

print("--- Candidates found ---")
for c in r.applied_rules.get("candidate_selection", {}).get("top_candidates", []):
    print(f"Candidate: {c['candidate']}, Normalized: {c['normalized']}, Score: {c['score']}")
print("------------------------")
print("Final Normalized:", r.text_normalized)
print("Selected From:", r.applied_rules.get('candidate_selection', {}).get('selected_from'))
