from src.alpro.recognition.text_normalizer import TextNormalizer

n = TextNormalizer()
raw = "ID B 1L34 XYZ 07.25"
r = n.normalize(raw)

print("All applied_rules:")
for key, val in r.applied_rules.items():
    print(f"  {key}: {val}")