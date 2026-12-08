"""Text normalization for OCR results.

Normalisasi ringan dan dapat diaudit. Prediksi mentah selalu disimpan terpisah.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class NormalizationResult:
    text_raw: str
    text_normalized: str
    applied_rules: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text_raw": self.text_raw,
            "text_normalized": self.text_normalized,
            "applied_rules": self.applied_rules,
        }


class TextNormalizer:
    """Normalisasi teks OCR secara ringan, dengan validasi format plat opsional."""

    DEFAULT_CONFIG: Dict[str, Any] = {
        "uppercase": True,
        "strip": True,
        "collapse_whitespace": True,
        "allowed_pattern": "[A-Z0-9 -]",
        "replace_non_allowed_with": "",
        # Koreksi global eksplisit (default OFF agar tidak spekulatif)
        "char_substitution": {"enabled": False, "map": {}},
        # Koreksi kontekstual berbasis posisi token plat (lebih aman untuk kasus 4/L, 0/8)
        "contextual_correction": {
            "enabled": True,
            "digit_map": {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "B": "8", "S": "5", "Z": "2", "G": "6"},
            "letter_map": {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z", "6": "G"},
        },
        # Pilih kandidat terbaik dari string mentah/noisy OCR
        "candidate_selection": {
            "enabled": True,
            "max_candidates": 30,
            "prefer_plate_like": True,
        },
        # Validasi pola plat Indonesia (heuristik ringan, bukan jaminan hukum/sempurna)
        "format_validation": {
            "enabled": True,
            "allow_space_optional": True,
            "patterns": [
                r"^[A-Z]{1,2}\s?\d{1,4}\s?[A-Z]{1,3}$",
            ],
        },
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = self._deep_merge(dict(self.DEFAULT_CONFIG), config or {})
        self.config = cfg

    @staticmethod
    def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(base)
        for k, v in (override or {}).items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                nested = dict(out[k])
                nested.update(v)
                out[k] = nested
            else:
                out[k] = v
        return out

    def _clean_basic(self, text: str) -> Tuple[str, Dict[str, Any]]:
        applied: Dict[str, Any] = {}
        out = text
        if self.config.get("uppercase", True):
            out = out.upper()
            applied["uppercase"] = True

        # Global substitution only if explicitly enabled
        cs = self.config.get("char_substitution", {}) or {}
        if isinstance(cs, dict) and cs.get("enabled", False):
            mapping = cs.get("map", {}) or {}
            if isinstance(mapping, dict) and mapping:
                before = out
                for src, dst in mapping.items():
                    out = out.replace(str(src).upper(), str(dst).upper())
                applied["char_substitution"] = {"enabled": True, "map": mapping, "changed": before != out}

        allowed_pattern = str(self.config.get("allowed_pattern", "[A-Z0-9 -]"))
        replace_with = str(self.config.get("replace_non_allowed_with", ""))
        try:
            pattern = re.compile(f"[^{allowed_pattern.strip('[]')}]")
            before = out
            out = pattern.sub(replace_with, out)
            applied["allowed_pattern"] = allowed_pattern
            applied["removed_non_allowed"] = before != out
        except re.error as e:
            applied["allowed_pattern_error"] = str(e)

        if self.config.get("collapse_whitespace", True):
            before = out
            out = re.sub(r"\s+", " ", out)
            applied["collapse_whitespace"] = before != out

        if self.config.get("strip", True):
            before = out
            out = out.strip()
            applied["strip"] = before != out
        return out, applied

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return [t for t in re.split(r"[^A-Z0-9]+", text.upper()) if t]

    @staticmethod
    def _is_letters(tok: str) -> bool:
        return tok.isalpha()

    @staticmethod
    def _is_digits(tok: str) -> bool:
        return tok.isdigit()

    @staticmethod
    def _mostly_digits(tok: str) -> bool:
        digits = sum(ch.isdigit() for ch in tok)
        return digits >= max(1, len(tok) - digits)

    @staticmethod
    def _mostly_letters(tok: str) -> bool:
        letters = sum(ch.isalpha() for ch in tok)
        return letters >= max(1, len(tok) - letters)

    def _apply_char_map(self, token: str, mapping: Dict[str, str]) -> Tuple[str, int]:
        out = []
        changes = 0
        for ch in token:
            repl = mapping.get(ch, ch)
            if repl != ch:
                changes += 1
            out.append(repl)
        return "".join(out), changes

    def _normalize_plate_candidate(self, candidate: str) -> Tuple[str, Dict[str, Any]]:
        text = candidate.strip().upper()
        text = re.sub(r"\s+", " ", text)
        tokens = self._tokenize(text)
        meta: Dict[str, Any] = {"tokens_in": tokens[:], "contextual_correction": {"enabled": False, "changes": 0}}

        ccfg = self.config.get("contextual_correction", {}) or {}
        enabled = bool(ccfg.get("enabled", True))
        meta["contextual_correction"]["enabled"] = enabled
        if not tokens:
            return "", meta
        if not enabled:
            meta["tokens_out"] = tokens[:]
            return " ".join(tokens), meta

        digit_map = {str(k).upper(): str(v).upper() for k, v in (ccfg.get("digit_map", {}) or {}).items()}
        letter_map = {str(k).upper(): str(v).upper() for k, v in (ccfg.get("letter_map", {}) or {}).items()}
        # safe extras for Indonesian plates
        letter_map.setdefault("9", "O")  # 9 can be misread as O in some plates/fonts
        letter_map.setdefault("4", "A")

        # Identify structure: prefix letters, numeric core, suffix letters (common Indonesian plates)
        prefix_idx = None
        number_idx = None
        suffix_idx = None

        # choose numeric core first: pure digits preferred
        num_candidates = [i for i, tok in enumerate(tokens) if tok.isdigit() and 1 <= len(tok) <= 4]
        if not num_candidates:
            num_candidates = [i for i, tok in enumerate(tokens) if self._mostly_digits(tok) and 1 <= len(tok) <= 4]
        if num_candidates:
            # prefer the one with strongest digit purity/length and central position
            def _num_score(i: int):
                tok = tokens[i]
                pure = 1 if tok.isdigit() else 0
                return (pure, len(tok), -abs(i - 1))
            number_idx = max(num_candidates, key=_num_score)

        for i, tok in enumerate(tokens):
            if i == number_idx:
                continue
            if prefix_idx is None and i < (number_idx if number_idx is not None else len(tokens)) and self._mostly_letters(tok) and 1 <= len(tok) <= 2:
                prefix_idx = i
                continue
        if number_idx is not None:
            for i in range(number_idx + 1, len(tokens)):
                tok = tokens[i]
                if self._mostly_letters(tok) and 1 <= len(tok) <= 3:
                    suffix_idx = i
                    break
                # mixed token like 9B can be suffix when positioned after number
                if any(ch.isalpha() for ch in tok) and any(ch.isdigit() for ch in tok) and 1 <= len(tok) <= 3:
                    suffix_idx = i
                    break

        # Only apply positional correction when we have a plausible plate structure.
        has_plate_structure = number_idx is not None and (prefix_idx is not None or suffix_idx is not None)
        corrected: List[str] = []
        total_changes = 0
        for i, tok in enumerate(tokens):
            new_tok = tok
            changes = 0
            if has_plate_structure and i == number_idx:
                new_tok, changes = self._correct_digit_token(tok, digit_map)
            elif has_plate_structure and i in (prefix_idx, suffix_idx):
                new_tok, changes = self._correct_letter_token(tok, letter_map)
            corrected.append(new_tok)
            total_changes += changes

        # Trim noisy double prefix like FF -> F only when it helps form a valid plate
        if prefix_idx is not None and has_plate_structure:
            p = corrected[prefix_idx]
            if len(p) == 2 and p[0] == p[1]:
                trial = corrected[:]
                trial[prefix_idx] = p[0]
                trial_text = " ".join(trial).strip()
                full_text = " ".join(corrected).strip()
                if self._is_plate_like(trial_text) and not self._is_plate_like(full_text):
                    corrected = trial
                    total_changes += 1
                    meta["prefix_trim"] = {"from": p, "to": p[0]}

        meta["contextual_correction"]["changes"] = total_changes
        meta["tokens_out"] = corrected[:]
        meta["plate_structure_detected"] = has_plate_structure
        meta["indices"] = {"prefix": prefix_idx, "number": number_idx, "suffix": suffix_idx}
        return " ".join(corrected).strip(), meta

    def _correct_letter_token(self, token: str, letter_map: Dict[str, str]) -> Tuple[str, int]:
        # Ambiguous digit->letter options in suffix/prefix positions.
        options: Dict[str, List[str]] = {
            "0": ["O"],
            "1": ["I"],
            "2": ["Z"],
            "5": ["S"],
            "6": ["G"],
            "8": ["B"],
            "9": ["G", "O"],  # 9 can look like G or misread O
            "4": ["A"],
        }
        # overlay configured map as primary
        for k, v in letter_map.items():
            if k not in options:
                options[k] = [v]
            elif v in options[k]:
                options[k] = [v] + [x for x in options[k] if x != v]
            else:
                options[k] = [v] + options[k]

        # build variants (small)
        variants: List[str] = [""]
        for ch in token:
            if ch.isalpha():
                variants = [p + ch for p in variants]
            elif ch.isdigit() and ch in options:
                new_vars = []
                for p in variants:
                    for opt in options[ch][:2]:
                        new_vars.append(p + opt)
                variants = new_vars[:16]
            else:
                mapped = letter_map.get(ch, ch)
                variants = [p + mapped for p in variants]

        # choose best: prefer all-alpha, then fewer changes
        def score(s: str):
            return (1 if s.isalpha() else 0, -sum(1 for a, b in zip(token, s) if a != b), -abs(len(s)-len(token)))
        best = max(variants, key=score) if variants else token
        letters_only = "".join(ch for ch in best if ch.isalpha())
        if not letters_only:
            orig_letters = "".join(ch for ch in token if ch.isalpha())
            letters_only = orig_letters or best
        changes = sum(1 for a, b in zip(token, letters_only) if a != b) + abs(len(token) - len(letters_only))
        return letters_only, changes

    def _correct_digit_token(self, token: str, digit_map: Dict[str, str]) -> Tuple[str, int]:
        """Correct a numeric plate token with ambiguity handling.

        Common confusions seen in OCR: 4<->L/A, 0<->O/D/Q, 1<->I/L, 8<->B.
        We generate a small set of candidates and pick the one that becomes a clean digit token.
        """
        if token.isdigit():
            return token, 0

        ambiguous_options: Dict[str, List[str]] = {
            "L": ["4", "1"],
            "I": ["1"],
            "O": ["0"],
            "D": ["0"],
            "Q": ["0"],
            "B": ["8"],
            "S": ["5"],
            "Z": ["2"],
            "G": ["6"],
            "A": ["4"],
        }
        for k, v in digit_map.items():
            if k not in ambiguous_options:
                ambiguous_options[k] = [v]

        candidates: List[str] = [""]

        def _append_options(prefixes: List[str], options: List[str]) -> List[str]:
            out: List[str] = []
            for p in prefixes:
                for opt in options:
                    out.append(p + opt)
                    if len(out) > 64:
                        return out
            return out

        for ch in token:
            if ch.isdigit():
                candidates = [p + ch for p in candidates]
                continue
            opts = ambiguous_options.get(ch)
            if not opts:
                mapped = digit_map.get(ch)
                opts = [mapped] if mapped else [ch]
            candidates = _append_options(candidates, opts)
            if len(candidates) > 64:
                candidates = candidates[:64]

        def score_cand(s: str) -> Tuple[int, int, int, int, int]:
            all_digits = 1 if s.isdigit() else 0
            digit_count = sum(c.isdigit() for c in s)
            len_penalty = -abs(len(s) - len(token))
            preserved = sum(1 for a, b in zip(token, s) if a == b)
            # Heuristic: in numeric plate tokens, 'L' is more often '4' than '1'
            l_to_4_bonus = sum(1 for a, b in zip(token, s) if a == "L" and b == "4")
            return (all_digits, digit_count, len_penalty, preserved, l_to_4_bonus)

        best = max(candidates, key=score_cand) if candidates else token
        changes = sum(1 for a, b in zip(token, best) if a != b) + abs(len(token) - len(best))
        if not best.isdigit():
            mapped, changes = self._apply_char_map(token, digit_map)
            digits_only = "".join(ch for ch in mapped if ch.isdigit())
            if digits_only:
                return digits_only, changes
            return mapped, changes
        return best, changes

    def _plate_patterns(self) -> List[re.Pattern[str]]:
        fcfg = self.config.get("format_validation", {}) or {}
        pats = fcfg.get("patterns") or self.DEFAULT_CONFIG["format_validation"]["patterns"]
        out = []
        for p in pats:
            try:
                out.append(re.compile(str(p)))
            except re.error:
                continue
        if not out:
            out = [re.compile(r"^[A-Z]{1,2}\s?\d{1,4}\s?[A-Z]{1,3}$")]
        return out

    def _is_plate_like(self, text: str) -> bool:
        fcfg = self.config.get("format_validation", {}) or {}
        if not bool(fcfg.get("enabled", True)):
            return bool(text)
        for pat in self._plate_patterns():
            if pat.match(text):
                return True
        return False

    def _score_candidate(self, text: str) -> Tuple[int, int, int, int]:
        # higher is better: plate-like, token structure, length closeness, completeness
        tokens = self._tokenize(text)
        plate_like = 1 if self._is_plate_like(text) else 0
        structure = 0
        completeness = 0
        if len(tokens) == 3 and tokens[0].isalpha() and tokens[1].isdigit() and tokens[2].isalpha():
            structure = 2
            completeness = 2
        elif len(tokens) == 3 and tokens[1].isdigit() and any(t.isalpha() for t in tokens):
            structure = 1
            completeness = 1
        elif len(tokens) == 2 and tokens[0].isdigit() and tokens[1].isalpha():
            structure = 1
            completeness = 1  # missing prefix but still plausible partial plate
        elif len(tokens) >= 2 and any(t.isdigit() for t in tokens) and any(t.isalpha() for t in tokens):
            structure = 1
        # prefer typical plate lengths (without spaces) around 5-9 chars
        alnum_len = len(re.sub(r"[^A-Z0-9]", "", text))
        length_score = -abs(7 - alnum_len)
        return (plate_like, structure, length_score, completeness)

    @staticmethod
    def _max_digit_run(token: str) -> int:
        best = 0
        current = 0
        for ch in token:
            if ch.isdigit():
                current += 1
                best = max(best, current)
            else:
                current = 0
        return best

    def _candidate_number_token(self, candidate: str) -> Optional[str]:
        tokens = self._tokenize(candidate)
        # kandidat yang hanya terdiri dari pasangan 2-digit di akhir (sticker/expiry)
        # sebaik diabaikan jika ada kandidat yang lebih lengkap
        n = len(tokens)
        # jika kandidat 3 token dan token terakhir 2-digit, kemungkinan sticker -> abaikan
        if n == 3 and tokens[-1].isdigit() and len(tokens[-1]) == 2:
            # tetap boleh diproses, tapi skor akan rendah karena structure check
            pass
        num_candidates = [i for i, tok in enumerate(tokens) if tok.isdigit() and 1 <= len(tok) <= 4]
        if not num_candidates:
            num_candidates = [i for i, tok in enumerate(tokens) if self._mostly_digits(tok) and 1 <= len(tok) <= 4]
        if not num_candidates:
            return None

        def _num_score(i: int):
            tok = tokens[i]
            pure = 1 if tok.isdigit() else 0
            # penalize jika token digit di posisi akhir (sticker) dan nilai <= 12 (bulan/tahun)
            penalty = 0
            if n >= 3 and i >= n - 2 and tok.isdigit() and len(tok) <= 4:
                # nilai 01-12 terlihat bulan, penalize
                try:
                    val = int(tok)
                    if 1 <= val <= 12:
                        penalty = 99
                except ValueError:
                    pass
            return (pure - penalty, len(tok), -abs(i - 1))

        return tokens[max(num_candidates, key=_num_score)]

    def _select_candidate(self, cleaned_text: str) -> Tuple[str, Dict[str, Any]]:
        sel_cfg = self.config.get("candidate_selection", {}) or {}
        if not bool(sel_cfg.get("enabled", True)):
            return cleaned_text, {"enabled": False}

        # Generate candidates from full text and token windows
        raw_tokens = self._tokenize(cleaned_text)
        candidates: List[str] = []
        if cleaned_text:
            candidates.append(cleaned_text)
        # windows of 2-4 tokens capture "B 1234 XYZ" from noisy strings
        max_n = min(4, len(raw_tokens))
        for n in range(2, max_n + 1):
            for i in range(0, len(raw_tokens) - n + 1):
                candidates.append(" ".join(raw_tokens[i : i + n]))
        # also try reordered form when OCR line order is wrong: prefix + number + suffix by token roles
        if len(raw_tokens) >= 3:
            candidates.extend(self._reordered_candidates(raw_tokens))
            # try without date/sticker-like tokens (e.g. 08 27 expiry)
            filtered_tokens = self._drop_date_like_tokens(raw_tokens)
            if filtered_tokens != raw_tokens and len(filtered_tokens) >= 2:
                candidates.append(" ".join(filtered_tokens))
                candidates.extend(self._reordered_candidates(filtered_tokens))

        # Deduplicate preserving order
        seen = set()
        uniq: List[str] = []
        for c in candidates:
            c2 = re.sub(r"\s+", " ", c).strip()
            if not c2 or c2 in seen:
                continue
            seen.add(c2)
            uniq.append(c2)
        max_candidates = int(sel_cfg.get("max_candidates", 40))
        uniq = uniq[:max_candidates]

        max_digit_run = max([self._max_digit_run(t) for t in raw_tokens] + [0])
        # Account for adjacent 2-digit date/expiry sticker pairs (e.g., 07 25 -> combined 4-digit run)
        effective_max = max_digit_run
        for i in range(len(raw_tokens) - 1):
            if raw_tokens[i].isdigit() and raw_tokens[i + 1].isdigit() and len(raw_tokens[i]) == 2 and len(raw_tokens[i + 1]) == 2:
                effective_max = max(effective_max, 4)
                break

        scored = []
        for c in uniq:
            norm_c, meta = self._normalize_plate_candidate(c)

            # Anti-hallucination guard: if OCR found a 3-4 digit run (e.g. 2071 or 07 25 expiry pair),
            # do not allow a candidate whose normalized numeric core has a shorter digit run (specifically <= 2)
            norm_core_token = self._candidate_number_token(norm_c)
            norm_core_run = self._max_digit_run(norm_core_token) if norm_core_token else 0
            if effective_max >= 3 and norm_core_run < effective_max and norm_core_run <= 2:
                continue

            # also try suffix-trim repair (e.g. SRHL -> SRH) when nearly valid
            repaired = self._repair_candidate(norm_c)
            if repaired != norm_c:
                norm_c2, meta2 = self._normalize_plate_candidate(repaired)
                # keep repaired version if it scores better
                score2 = self._score_candidate(norm_c2)
                score1 = self._score_candidate(norm_c)
                if score2 >= score1:
                    meta = {**meta2, "repaired_from": norm_c, "repaired_to": norm_c2}
                    norm_c = norm_c2
                    score = score2
                else:
                    score = score1
            else:
                score = self._score_candidate(norm_c)
            scored.append({"candidate": c, "normalized": norm_c, "score": score, "meta": meta})

        if not scored:
            return cleaned_text, {"enabled": True, "selected_candidate": cleaned_text, "candidates": []}

        # prefer candidates that actually look like a plate; avoid "1234 07 25" winning over "B 1L34 XYZ"
        scored.sort(key=lambda x: (x["score"], len(re.sub(r"[^A-Z0-9]", "", x["normalized"]))), reverse=True)
        best = scored[0]
        return best["normalized"], {
            "enabled": True,
            "selected_candidate": best["normalized"],
            "selected_from": best["candidate"],
            "score": list(best["score"]),
            "top_candidates": [
                {"candidate": s["candidate"], "normalized": s["normalized"], "score": list(s["score"])}
                for s in scored[:5]
            ],
        }

    def _drop_date_like_tokens(self, tokens: List[str]) -> List[str]:
        """Drop expiry/date sticker tokens like 08 27 / 12 25 / 01 26."""
        if len(tokens) < 4:
            return tokens
        out = list(tokens)
        # remove adjacent 2-digit pairs that look like month/year or day/month
        i = 0
        removed = False
        while i < len(out) - 1:
            a, b = out[i], out[i + 1]
            if a.isdigit() and b.isdigit() and len(a) == 2 and len(b) == 2:
                # likely date sticker; drop pair
                del out[i:i+2]
                removed = True
                continue
            i += 1
        return out if removed else tokens

    def _repair_candidate(self, text: str) -> str:
        """Small safe repairs: trim noisy suffix/prefix when it yields a valid plate."""
        toks = self._tokenize(text)
        if len(toks) != 3:
            return text
        p, n, s = toks
        # trim suffix noise like SRHL -> SRH
        if s.isalpha() and len(s) == 4:
            cand = f"{p} {n} {s[:3]}"
            if self._is_plate_like(cand):
                return cand
        # trim prefix noise like BB? keep existing logic elsewhere; avoid over-trim
        return text

    def _reordered_candidates(self, tokens: List[str]) -> List[str]:
        """Try to reconstruct plate order when OCR read order is wrong."""
        out: List[str] = []
        if len(tokens) < 2:
            return out
        # choose numeric core token index: prefer pure digits length 1-4
        num_idxs = [i for i, t in enumerate(tokens) if t.isdigit() and 1 <= len(t) <= 4]
        if not num_idxs:
            num_idxs = [i for i, t in enumerate(tokens) if self._mostly_digits(t) and 1 <= len(t) <= 4]
        if not num_idxs:
            return out

        def _num_score(i: int):
            tok = tokens[i]
            pure = 1 if tok.isdigit() else 0
            return (pure, len(tok), -abs(i - (len(tokens)//2)))

        # try best numeric candidates
        for ni in sorted(num_idxs, key=_num_score, reverse=True)[:2]:
            others = [(i, t) for i, t in enumerate(tokens) if i != ni]
            alpha = [(i, t) for i, t in others if t.isalpha() and 1 <= len(t) <= 3]
            mixed = [(i, t) for i, t in others if any(ch.isalpha() for ch in t) and any(ch.isdigit() for ch in t) and 1 <= len(t) <= 3]
            suffix_pool = alpha + mixed
            prefix_pool = [(i, t) for i, t in alpha if len(t) <= 2]
            # prefer prefix from left side, suffix from right side in original order
            prefix_pool_sorted = sorted(prefix_pool, key=lambda x: (0 if x[0] < ni else 1, x[0]))
            suffix_pool_sorted = sorted(suffix_pool, key=lambda x: (0 if x[0] > ni else 1, abs(x[0] - ni), x[0]))
            if prefix_pool_sorted and suffix_pool_sorted:
                p = prefix_pool_sorted[0][1]
                s = suffix_pool_sorted[0][1]
                out.append(f"{p} {tokens[ni]} {s}")
                # also try trimmed duplicate prefix
                if len(p) == 2 and p[0] == p[1]:
                    out.append(f"{p[0]} {tokens[ni]} {s}")
            if suffix_pool_sorted:
                s = suffix_pool_sorted[0][1]
                out.append(f"{tokens[ni]} {s}")
            if prefix_pool_sorted:
                p = prefix_pool_sorted[0][1]
                out.append(f"{p} {tokens[ni]}")
        return out

    def normalize(self, text_raw: Any) -> NormalizationResult:
        raw = "" if text_raw is None else str(text_raw)
        cleaned, applied = self._clean_basic(raw)

        # Candidate selection + contextual correction (plate-focused)
        selected, selection_meta = self._select_candidate(cleaned)
        applied["candidate_selection"] = {k: v for k, v in selection_meta.items() if k != "top_candidates"}
        if "top_candidates" in selection_meta:
            applied["candidate_selection_top"] = selection_meta["top_candidates"]
        if selection_meta.get("enabled", True):
            applied["selected_candidate"] = selection_meta.get("selected_candidate", selected)

        final_text = selected

        # Final cleanup/spacing
        final_text = re.sub(r"\s+", " ", final_text).strip()
        # If valid pattern without spaces like B1234XYZ, keep spaced form for readability consistency? keep as-is.
        # But prefer spaced canonical for common 3-token plates
        toks = self._tokenize(final_text)
        if len(toks) == 3 and toks[0].isalpha() and toks[1].isdigit() and toks[2].isalpha():
            final_text = f"{toks[0]} {toks[1]} {toks[2]}"

        is_valid = self._is_plate_like(final_text)
        applied["plate_validation"] = {
            "enabled": bool((self.config.get("format_validation", {}) or {}).get("enabled", True)),
            "is_valid": is_valid,
            "pattern_count": len(self._plate_patterns()),
        }
        return NormalizationResult(text_raw=raw, text_normalized=final_text, applied_rules=applied)
