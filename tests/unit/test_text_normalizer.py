from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpro.recognition.text_normalizer import TextNormalizer


def test_normalizer_basic():
    n = TextNormalizer({"format_validation": {"enabled": False}})
    r = n.normalize("  b 1234 xy ")
    assert r.text_raw == "  b 1234 xy "
    assert r.text_normalized == "B 1234 XY"


def test_normalizer_removes_non_allowed():
    n = TextNormalizer({"format_validation": {"enabled": False}})
    r = n.normalize("B@1234#XY!")
    assert r.text_normalized == "B1234XY"


def test_normalizer_substitution_default_off_when_validation_disabled():
    # contextual correction is a separate feature; disable it to verify global substitution default stays off
    n = TextNormalizer({
        "format_validation": {"enabled": False},
        "char_substitution": {"enabled": False},
        "contextual_correction": {"enabled": False},
        "candidate_selection": {"enabled": False},
    })
    r = n.normalize("B 1O8I")
    assert r.text_normalized == "B 1O8I"


def test_normalizer_contextual_fixes_letter_in_digit_segment():
    # reported case: 4 misread as L in numeric segment
    n = TextNormalizer()
    r = n.normalize("B 1L34 XYZ")
    assert r.text_normalized == "B 1434 XYZ"
    assert r.applied_rules.get("plate_validation", {}).get("is_valid") is True


def test_normalizer_contextual_fixes_zero_eight_confusion_in_digit_segment():
    # common OCR confusion: B misread for 8 in numeric segment
    n = TextNormalizer()
    r = n.normalize("AB 1B80 CD")
    assert r.text_normalized == "AB 1880 CD"
    assert r.applied_rules.get("plate_validation", {}).get("is_valid") is True


def test_normalizer_prefers_plate_like_candidate_and_cleans_noise():
    n = TextNormalizer()
    r = n.normalize("ID B 1234 XYZ 08.25")
    # should keep the plate-like token sequence, not trailing noise
    assert r.text_normalized == "B 1234 XYZ"
    assert r.applied_rules.get("selected_candidate") == "B 1234 XYZ"


def test_normalizer_case1_reorders_structure_and_fixes_suffix_prefix_noise():
    # Real case: GT F 6797 OB. OCR gave candidates FF, 6797, 9B (joined in wrong order before fix)
    n = TextNormalizer()
    r = n.normalize("FF 6797 9B")
    assert r.text_normalized == "F 6797 OB"
    assert r.applied_rules.get("plate_validation", {}).get("is_valid") is True


def test_normalizer_case2_missing_prefix_does_not_guess_but_cleans_noise():
    # Real case: GT B 1545 CL, but OCR missed leading B entirely.
    # Should not invent B; should still clean trailing noise and keep best readable core.
    n = TextNormalizer()
    r = n.normalize("1545 CLL 02 22")
    # no hallucinated prefix; suffix overread may remain unless safely corrected
    assert "1545" in r.text_normalized
    assert "02" not in r.text_normalized
    assert r.text_normalized.startswith("1545")
    assert r.applied_rules.get("plate_validation", {}).get("is_valid") is False


def test_normalizer_case3_ignores_date_sticker_and_recovers_suffix():
    # Real case: GT main plate B 889 SRH, OCR also read expiry sticker 08 27 and suffix noise SRHL.
    n = TextNormalizer()
    r = n.normalize("B 889 08 27 SRHL")
    assert r.text_normalized == "B 889 SRH"
    assert r.applied_rules.get("plate_validation", {}).get("is_valid") is True


def test_case2_partial_read_is_not_forced_valid():
    # GT B 1545 CLL; OCR hanya dapat "1545 CLL". Tidak boleh ditebak jadi valid.
    n = TextNormalizer()
    r = n.normalize("1545 CLL")
    assert r.text_normalized == "1545 CLL"
    assert r.applied_rules.get("plate_validation", {}).get("is_valid") is False
