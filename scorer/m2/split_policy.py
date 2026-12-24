"""Fail-closed shared split policy, manifest verification, and cross-corpus alias exclusion."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .ottava_labels import _EXPLICIT_WORK_ALIASES, compute_file_sha256, work_equiv_key
from .pdmx_filter import (
    _COMPOSER_ALIASES,
    _PROTECTED_WORK_ALIASES,
    _UNIQUE_TITLE_TOKENS,
    _build_text_variants,
    _canonical_surname,
    _extract_dynamic_work_patterns,
    _norm_text,
    _token_present,
    compute_protected_works_fingerprint,
)
from .splits import canonical_work_id

__all__ = [
    "DOCUMENTED_BACH_WTC_TRAIN_DEV_EQUIV_KEYS",
    "DOCUMENTED_BACH_WTC_TRAIN_PERMITTED_WORK_IDS",
    "ExclusionFilter",
    "REQUIRED_BOUND_MANIFESTS",
    "REQUIRED_POLICY_COHORTS",
    "SplitPolicy",
    "build_exclude_filter_digest",
    "build_exclusion_filter",
    "canonical_work_equiv_keys",
    "clean_composer_for_alias",
    "extract_distinctive_core_title_key",
    "extract_record_work_id",
    "is_work_excluded",
    "load_and_verify_split_policy",
    "load_excluded_works_manifest",
    "normalize_work_id",
    "safe_work_equiv_key",
]

_DEGENERATE_EQUIV_KEYS: FrozenSet[str] = frozenset({"", "::"})
_DEFAULT_EMPTY_DIGEST_LABEL: str = "no_exclusion_filter"

REQUIRED_BOUND_MANIFESTS: FrozenSet[str] = frozenset(
    {
        "asap_splits_manifest",
        "external_corpus_manifest",
        "reserved_dev_8vb_manifest",
        "ext_stress_v2_manifest",
    }
)
REQUIRED_POLICY_COHORTS: FrozenSet[str] = frozenset(
    {
        "asap_heldout_eval",
        "asap_internal_dev",
        "reserved_dev_8vb",
        "ext_stress_v2",
    }
)
DOCUMENTED_BACH_WTC_TRAIN_DEV_EQUIV_KEYS: FrozenSet[str] = frozenset(
    {
        "bach::bwv_846",
        "bach::bwv_856",
        "bach::bwv_880",
        "bach::bwv_887",
        "bach::bwv_893",
    }
)
DOCUMENTED_BACH_WTC_TRAIN_PERMITTED_WORK_IDS: FrozenSet[str] = frozenset(
    {
        "bach::fugue_bwv_856",
        "bach::fugue_bwv_880",
        "bach::fugue_bwv_887",
        "bach::fugue_bwv_893",
        "bach::prelude_bwv_846",
    }
)

_ROMAN_TO_ARABIC: Dict[str, str] = {
    "i": "1",
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "v": "5",
    "vi": "6",
    "vii": "7",
    "viii": "8",
    "ix": "9",
    "x": "10",
    "xi": "11",
    "xii": "12",
}

_GENERIC_TITLE_STOPWORDS: FrozenSet[str] = frozenset(
    {
        "piano",
        "solo",
        "no",
        "nr",
        "num",
        "number",
        "op",
        "opus",
        "book",
        "vol",
        "volume",
        "part",
        "mvt",
        "mov",
        "movement",
        "suite",
        "sonata",
        "sonatas",
        "sonatine",
        "sonatina",
        "prelude",
        "preludes",
        "etude",
        "etudes",
        "nocturne",
        "nocturnes",
        "waltz",
        "waltzes",
        "valse",
        "valses",
        "mazurka",
        "mazurkas",
        "ballade",
        "ballades",
        "scherzo",
        "scherzos",
        "polonaise",
        "polonaises",
        "impromptu",
        "impromptus",
        "fantasie",
        "fantaisie",
        "fantasy",
        "fugue",
        "toccata",
        "variations",
        "bagatelle",
        "bagatelles",
        "intermezzo",
        "consolation",
        "consolations",
        "rhapsody",
        "hungarian",
        "transcendental",
        "estampes",
        "images",
        "miroirs",
        "kreisleriana",
        "kinderszenen",
        "davidsbundlertanze",
        "for",
        "children",
        "children s",
        "corner",
        "morceaux",
        "de",
        "fantasie",
        "moments",
        "musicaux",
        "musicals",
        "concert",
        "faciles",
        "et",
        "progressives",
        "tableaux",
        "allegro",
        "adagio",
        "andante",
        "lento",
        "largo",
        "presto",
        "moderato",
        "vivace",
        "maestoso",
        "molto",
        "con",
        "moto",
        "fuoco",
        "espressione",
        "gran",
        "sostenuto",
        "non",
        "troppo",
        "appassionato",
        "sehr",
        "innig",
        "nicht",
        "zu",
        "rasch",
        "langsam",
        "zart",
        "und",
        "singend",
        "in",
        "on",
        "at",
        "the",
        "a",
        "an",
        "of",
        "and",
        "major",
        "minor",
        "dur",
        "moll",
        "flat",
        "sharp",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
        "es",
        "as",
        "fis",
        "cis",
        "gis",
        "dis",
        "by",
        "arr",
        "arranged",
        "transcribed",
        "version",
        "live",
        "remastered",
        "poetic",
        "tone",
        "pictures",
        "exhibition",
        "promenade",
        "six",
        "pieces",
        "four",
        "poeticos",
        "seasons",
        "six",
    }
)


def _build_equiv_alias_map() -> Dict[str, FrozenSet[str]]:
    """Build bidirectional equivalence groups unifying ottava_labels and ASAP/PDMX naming."""
    groups: List[Set[str]] = [
        {"chopin::polonaises_6", "chopin::polonaises_53", "chopin::polonaises 53", "chopin::op_53_"},
        {"chopin::scherzos_1", "chopin::scherzos_20", "chopin::scherzos 20", "chopin::op_20_"},
        {"chopin::scherzos_2", "chopin::scherzos_31", "chopin::scherzos 31", "chopin::op_31_"},
        {"chopin::scherzos_3", "chopin::scherzos_39", "chopin::scherzos 39", "chopin::op_39_"},
        {"chopin::scherzos_4", "chopin::scherzos_54", "chopin::scherzos 54", "chopin::op_54_"},
        {"chopin::ballades_1", "chopin::op_23_"},
        {"chopin::ballades_2", "chopin::op_38_"},
        {"chopin::ballades_3", "chopin::op_47_"},
        {"chopin::ballades_4", "chopin::op_52_"},
        {"chopin::barcarolle", "chopin::op_60_"},
        {"chopin::fantaisie_op_49", "chopin::op_49_"},
        {"beethoven::piano_sonatas_21", "beethoven::piano_sonatas_21-3", "beethoven::op_53_"},
        {"beethoven::piano_sonatas_23", "beethoven::op_57_"},
        {"beethoven::piano_sonatas_29", "beethoven::piano_sonatas_29-4", "beethoven::op_106_"},
        {"beethoven::piano_sonatas_32", "beethoven::piano_sonatas_32-1", "beethoven::op_111_"},
        {"scriabin::sonatas_5", "scriabin::op_53_"},
        {"liszt::annees_de_pelerinage_2_1_gondoliera", "liszt::annees de pelerinage 2 1 gondoliera", "liszt::s_162", "liszt::s_162_1"},
        {"liszt::hungarian_rhapsodies_6", "liszt::hungarian rhapsodies 6", "liszt::hungarian rhapsody no 6", "liszt::s_244_6"},
        {"prokofiev::toccata", "prokofiev::op_11_"},
        {"ravel::pavane", "ravel::m_19"},
        {"bach::italian_concerto", "bach::bwv_971"},
        {"liszt::mephisto_waltz", "liszt::s_514"},
        {"liszt::ballade_2", "liszt::s_171"},
        {"mozart::fantasie_475", "mozart::k_475"},
        {"jtd::surrey with the fringe on top", "jtd::surry with the fringe on top", "jtd::the surrey with the fringe on top"},
        {"jtd::lady bird", "jtd::ladybird"},
        {"jtd::on green dolphin street", "jtd::green dolphin street"},
        {"jtd::round about midnight", "jtd::round midnight"},
    ]
    for idx in range(1, 9):
        groups.append({f"schumann::kreisleriana_{idx}", f"schumann::kreisleriana {idx}", f"schumann::op_16_{idx}"})
    for (sc, cat), target in _EXPLICIT_WORK_ALIASES.items():
        grp = {target, f"{sc}::{cat}"}
        if cat.startswith("op_"):
            grp.add(f"{sc}::{cat}_")
        groups.append(grp)

    adj: Dict[str, Set[str]] = {}
    for g in groups:
        merged: Set[str] = set()
        for item in g:
            merged.add(item)
            sw = safe_work_equiv_key(item)
            if sw:
                merged.add(sw)
        for item in list(merged):
            if item in adj:
                merged.update(adj[item])
        for item in merged:
            adj[item] = merged
    return {k: frozenset(v) for k, v in adj.items()}


def normalize_work_id(composer_or_wid: str, title: Optional[str] = None) -> str:
    """Return lowercase normalized `composer::title` canonical work ID."""
    if title is not None:
        return canonical_work_id(str(composer_or_wid), str(title))
    raw = str(composer_or_wid or "").strip()
    if "::" in raw:
        composer, ttl = raw.split("::", 1)
        return canonical_work_id(composer, ttl)
    return raw.lower()


def clean_composer_for_alias(composer: str) -> str:
    """Strip years, opus tags, and arranger prefixes appended to composer fields."""
    s = str(composer or "").strip()
    if not s:
        return ""
    s = re.sub(r"\(\s*(?:1[789]\d{2}|20\d{2})\s*\)", " ", s)
    s = re.sub(r"\b(?:arranged\s+by|arr\.?\s+by|by)\b[:\s]*", " ", s, flags=re.IGNORECASE)
    s = re.sub(
        r"\b(?:op(?:us)?|bwv|kv?|hob|sz|th|wwv)\b\.?\s*\d+[a-z0-9.\-]*",
        " ",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b(?:\d{1,2}[/\-])?(?:1[789]\d{2}|20\d{2})\b",
        " ",
        s,
    )
    s = re.sub(
        r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b",
        " ",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\b\d+\b", " ", s)
    return " ".join(s.split())


def _split_wid(composer_or_wid: str, title: Optional[str] = None) -> Tuple[str, str]:
    if title is not None:
        return str(composer_or_wid or "").strip(), str(title or "").strip()
    raw = str(composer_or_wid or "").strip()
    if "::" in raw:
        comp, ttl = raw.split("::", 1)
        return comp.strip(), ttl.strip()
    return "", raw


def _normalize_roman_catalog(title: str) -> str:
    norm = _norm_text(title)
    if not norm:
        return ""
    # Convert Roman sub-numbers after catalogue/collection numbers (e.g. `l 100 i pagodes` -> `l 100 1 pagodes`)
    def _conv_after_cat(m: re.Match[str]) -> str:
        prefix = m.group(1)
        rom = m.group(2).lower()
        return f"{prefix} {_ROMAN_TO_ARABIC.get(rom, rom)}"

    out = re.sub(
        r"\b((?:l|op|opus|bwv|k|kv|d|s|m|sz|book|vol|suite)\s+\d+)\s+(i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)\b",
        _conv_after_cat,
        norm,
    )
    out = re.sub(
        r"\b(ii|iii|iv|vi|vii|viii|ix|xi|xii)\b",
        lambda m: _ROMAN_TO_ARABIC.get(m.group(1).lower(), m.group(1)),
        out,
    )
    return " ".join(out.split())


def safe_work_equiv_key(wid: str) -> str:
    """Compute a non-degenerate `work_equiv_key`, returning `""` when title is empty."""
    norm = normalize_work_id(wid)
    if norm in _DEGENERATE_EQUIV_KEYS:
        return ""
    if "::" in norm:
        _, ttl = norm.split("::", 1)
        if not ttl.strip():
            return ""
    eq = str(work_equiv_key(norm) or "").strip().lower()
    if eq in _DEGENERATE_EQUIV_KEYS:
        return ""
    if "::" in eq:
        _, eq_ttl = eq.split("::", 1)
        if not eq_ttl.strip():
            return ""
    return eq


_EQUIV_ALIAS_MAP: Dict[str, FrozenSet[str]] = _build_equiv_alias_map()


def extract_distinctive_core_title_key(composer_or_wid: str, title: Optional[str] = None) -> str:
    """Extract `surname::core:<distinctive title>` when a work has a non-generic movement/piece title."""
    comp, tit = _split_wid(composer_or_wid, title)
    cleaned_comp = clean_composer_for_alias(comp)
    surname = _canonical_surname(cleaned_comp) or _canonical_surname(comp)
    if not surname:
        return ""

    norm = _normalize_roman_catalog(tit)
    if not norm:
        return ""
    # Strip opus/catalogue tokens, key signatures, numbers, and generic form/tempo words.
    stripped = re.sub(r"\b(?:op(?:us)?|bwv|kv?|d|s|l|m|sz|th|wwv|hob)\s*[a-z0-9]+\b", " ", norm)
    stripped = re.sub(r"\bhob\s*[ivx]+\s*\d+\b", " ", stripped)
    stripped = re.sub(r"\bin\s+[a-g](?:\s+(?:flat|sharp))?(?:\s+(?:major|minor))?\b", " ", stripped)
    stripped = re.sub(r"\b\d+[a-z]?\b", " ", stripped)
    tokens = [tok for tok in stripped.split() if tok not in _GENERIC_TITLE_STOPWORDS and len(tok) >= 2]
    if not tokens:
        return ""
    # Avoid short single-word collisions unless distinctive (>= 6 chars, e.g. 'pagodes', 'minstrels', 'voiles')
    core = " ".join(tokens)
    if len(tokens) == 1 and len(core) < 6:
        return ""
    if len(core) < 5:
        return ""
    return f"{surname}::core:{core}"


def canonical_work_equiv_keys(composer_or_wid: str, title: Optional[str] = None) -> FrozenSet[str]:
    """Return all normalized `work_equiv_key`, cleaned-surname, Roman, core-title, and ASAP alias keys."""
    comp, tit = _split_wid(composer_or_wid, title)
    norm_wid = normalize_work_id(comp, tit) if comp or tit else normalize_work_id(composer_or_wid)
    if not norm_wid or norm_wid in _DEGENERATE_EQUIV_KEYS:
        return frozenset()
    if "::" in norm_wid and not norm_wid.split("::", 1)[1].strip():
        return frozenset()

    keys: Set[str] = set()
    raw_eq = safe_work_equiv_key(norm_wid)
    if raw_eq:
        keys.add(raw_eq)

    clean_comp = clean_composer_for_alias(comp)
    if clean_comp:
        eq_clean = safe_work_equiv_key(canonical_work_id(clean_comp, tit))
        if eq_clean:
            keys.add(eq_clean)

    roman_tit = _normalize_roman_catalog(tit)
    if roman_tit:
        eq_rom = safe_work_equiv_key(canonical_work_id(clean_comp or comp, roman_tit))
        if eq_rom:
            keys.add(eq_rom)

    core_key = extract_distinctive_core_title_key(comp, tit)
    if core_key:
        keys.add(core_key)

    for k in list(keys):
        if k in _EQUIV_ALIAS_MAP:
            keys.update(_EQUIV_ALIAS_MAP[k])

    return frozenset(keys)


def extract_record_work_id(rec: Mapping[str, Any]) -> str:
    """Extract normalized `canonical_work_id` from a corpus JSON record."""
    raw_wid = rec.get("canonical_work_id")
    if raw_wid:
        norm = normalize_work_id(str(raw_wid))
        if norm not in _DEGENERATE_EQUIV_KEYS:
            return norm
    return canonical_work_id(str(rec.get("composer", "") or ""), str(rec.get("title", "") or ""))


@dataclass(frozen=True)
class _MetaPatternRule:
    wid: str
    surname: str
    patterns: Tuple[Tuple[str, ...], ...]


def _compile_meta_rules(work_ids: Iterable[str]) -> Tuple[Dict[str, Tuple[_MetaPatternRule, ...]], Tuple[_MetaPatternRule, ...]]:
    """Compile pdmx_filter-compatible metadata pattern rules indexed by canonical surname."""
    by_surname: Dict[str, List[_MetaPatternRule]] = {}
    unique_rules: List[_MetaPatternRule] = []
    for raw_wid in sorted(set(work_ids)):
        wid = normalize_work_id(str(raw_wid))
        if not wid or wid in _DEGENERATE_EQUIV_KEYS:
            continue
        comp, tit = _split_wid(wid)
        if not tit.strip():
            continue
        clean_comp = clean_composer_for_alias(comp)
        surname = _canonical_surname(clean_comp) or _canonical_surname(comp)
        pats = list(_PROTECTED_WORK_ALIASES.get(wid, []))
        for eqk in canonical_work_equiv_keys(comp, tit):
            if eqk in _PROTECTED_WORK_ALIASES:
                for p in _PROTECTED_WORK_ALIASES[eqk]:
                    if p not in pats:
                        pats.append(p)
        for dp in _extract_dynamic_work_patterns(surname, tit):
            if dp not in pats:
                pats.append(dp)
        if not pats:
            continue
        rule = _MetaPatternRule(wid=wid, surname=surname, patterns=tuple(pats))
        if surname:
            by_surname.setdefault(surname, []).append(rule)
        if any(
            any(
                tok in _UNIQUE_TITLE_TOKENS or tok.startswith("bwv ") or tok.startswith("d ") or tok.startswith("s ")
                for tok in tup
            )
            for tup in rule.patterns
        ):
            unique_rules.append(rule)
    return {k: tuple(v) for k, v in by_surname.items()}, tuple(unique_rules)


def _matches_compiled_meta_rules(
    composer_or_wid: str,
    title: Optional[str],
    by_surname: Mapping[str, Tuple[_MetaPatternRule, ...]],
    unique_rules: Tuple[_MetaPatternRule, ...],
) -> bool:
    comp, tit = _split_wid(composer_or_wid, title)
    if not tit.strip():
        return False
    clean_comp = clean_composer_for_alias(comp)
    cand_surname = _canonical_surname(clean_comp) or _canonical_surname(comp)
    cand_comp_norm = _norm_text(comp)
    joined_text = _build_text_variants(_norm_text(f"{comp} {tit}"))
    title_only = _build_text_variants(_norm_text(tit))

    # Candidate rules: surname bucket + composerless/title-embedded surname scan
    rules_to_check: List[_MetaPatternRule] = []
    if cand_surname and cand_surname in by_surname:
        rules_to_check.extend(by_surname[cand_surname])
    for rule_surname, rlist in by_surname.items():
        if rule_surname == cand_surname:
            continue
        if _token_present(cand_comp_norm, rule_surname) or _token_present(title_only, rule_surname):
            rules_to_check.extend(rlist)
    if not cand_surname:
        rules_to_check.extend(unique_rules)

    for rule in rules_to_check:
        comp_match = (
            (bool(rule.surname) and cand_surname == rule.surname)
            or (bool(rule.surname) and _token_present(cand_comp_norm, rule.surname))
            or (bool(rule.surname) and _token_present(title_only, rule.surname))
        )
        for tup in rule.patterns:
            is_unique_id = any(
                tok in _UNIQUE_TITLE_TOKENS or tok.startswith("bwv ") or tok.startswith("d ") or tok.startswith("s ")
                for tok in tup
            )
            if not comp_match and not (not cand_surname and is_unique_id):
                continue
            if all(_token_present(joined_text, tok) for tok in tup):
                return True
    return False


@dataclass(frozen=True)
class SplitPolicy:
    """Verified fail-closed split policy covering held-out, internal dev, reserved 8vb, and stress sets."""

    schema_version: int
    policy_sha256: str
    protected_works_fingerprint: str
    manifest_sha256s: Dict[str, str]
    manifest_paths: Dict[str, str]
    cohorts: Dict[str, Dict[str, Any]]
    excluded_work_ids: FrozenSet[str]
    excluded_equiv_keys: FrozenSet[str]
    asap_train_excluded_work_ids: FrozenSet[str]
    asap_train_excluded_equiv_keys: FrozenSet[str]
    asap_train_permitted_work_ids: FrozenSet[str] = frozenset()
    expanded_excluded_equiv_keys: FrozenSet[str] = field(default_factory=frozenset)
    expanded_asap_train_excluded_equiv_keys: FrozenSet[str] = field(default_factory=frozenset)
    meta_rules_by_surname: Dict[str, Tuple[_MetaPatternRule, ...]] = field(default_factory=dict, repr=False)
    meta_unique_rules: Tuple[_MetaPatternRule, ...] = field(default_factory=tuple, repr=False)


@dataclass(frozen=True)
class ExclusionFilter:
    """Resolved runtime work-exclusion filter with cryptographic fingerprint for caches."""

    policy: Optional[SplitPolicy]
    excluded_work_ids: FrozenSet[str]
    excluded_equiv_keys: FrozenSet[str]
    asap_train_excluded_work_ids: FrozenSet[str]
    asap_train_excluded_equiv_keys: FrozenSet[str]
    split_policy_sha256: str
    exclude_manifest_sha256: str
    filter_digest: str
    manifest_excluded_work_ids: FrozenSet[str] = frozenset()
    manifest_excluded_equiv_keys: FrozenSet[str] = frozenset()
    meta_rules_by_surname: Dict[str, Tuple[_MetaPatternRule, ...]] = field(default_factory=dict, repr=False)
    meta_unique_rules: Tuple[_MetaPatternRule, ...] = field(default_factory=tuple, repr=False)

    def is_excluded(
        self,
        composer_or_wid: str,
        title: Optional[str] = None,
        *,
        asap_train_mode: bool = False,
        strict_pattern_filter: Optional[bool] = None,
    ) -> bool:
        """Check whether a work is excluded under this resolved filter."""
        return is_work_excluded(
            composer_or_wid,
            title,
            policy=self.policy,
            extra_excluded_work_ids=self.manifest_excluded_work_ids or None,
            extra_excluded_eq_keys=self.manifest_excluded_equiv_keys or None,
            asap_train_mode=asap_train_mode,
            strict_pattern_filter=strict_pattern_filter,
            _precompiled_rules=(self.meta_rules_by_surname, self.meta_unique_rules),
        )

    def is_record_excluded(
        self,
        rec: Mapping[str, Any],
        *,
        asap_train_mode: bool = False,
        strict_pattern_filter: Optional[bool] = None,
    ) -> bool:
        """Check a raw JSON record by extracted `canonical_work_id` and `(composer, title)`."""
        wid = extract_record_work_id(rec)
        if self.is_excluded(
            wid,
            asap_train_mode=asap_train_mode,
            strict_pattern_filter=strict_pattern_filter,
        ):
            return True
        comp = str(rec.get("composer", "") or "")
        ttl = str(rec.get("title", "") or "")
        if comp or ttl:
            return self.is_excluded(
                comp,
                ttl,
                asap_train_mode=asap_train_mode,
                strict_pattern_filter=strict_pattern_filter,
            )
        return False


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_candidate_manifest_path(raw_path: str, policy_path: Path) -> Optional[Path]:
    p = Path(raw_path)
    if p.is_file():
        return p
    if not p.is_absolute():
        for base in (policy_path.parent, Path(__file__).resolve().parents[2]):
            cand = base / p
            if cand.is_file():
                return cand
    return None


def _normalize_id_set(values: Iterable[str]) -> FrozenSet[str]:
    out: Set[str] = set()
    for val in values:
        norm = normalize_work_id(str(val))
        if norm and norm not in _DEGENERATE_EQUIV_KEYS:
            if "::" in norm and not norm.split("::", 1)[1].strip():
                continue
            out.add(norm)
    return frozenset(out)


def _normalize_eq_set(values: Iterable[str]) -> FrozenSet[str]:
    out: Set[str] = set()
    for val in values:
        raw = str(val or "").strip().lower()
        if raw in _DEGENERATE_EQUIV_KEYS:
            continue
        if "::" in raw:
            _, ttl = raw.split("::", 1)
            if not ttl.strip():
                continue
            out.add(raw)
        elif raw:
            out.add(raw)
    return frozenset(out)


def _expand_equiv_keys_from_ids_and_keys(
    work_ids: Iterable[str],
    raw_eq_keys: Iterable[str],
) -> FrozenSet[str]:
    out: Set[str] = set(_normalize_eq_set(raw_eq_keys))
    for k in list(out):
        if k in _EQUIV_ALIAS_MAP:
            out.update(_EQUIV_ALIAS_MAP[k])
    for wid in work_ids:
        out.update(canonical_work_equiv_keys(wid))
    return frozenset(out)


def _resolve_manifest_key(name: str, manifests_raw: Mapping[str, Any]) -> str:
    if name in manifests_raw:
        return name
    if name == "external_corpus_manifest" and "external_corpus" in manifests_raw:
        return "external_corpus"
    return name


def load_and_verify_split_policy(
    policy_path: Path | str,
    *,
    manifest_path: Optional[Path | str] = None,
    external_manifest_path: Optional[Path | str] = None,
    verify_bound_manifests: bool = True,
    require_all_bound_manifests: bool = True,
) -> SplitPolicy:
    """Load `split_policy.json` and fail closed on SHA-256 tamper, missing manifests, or cohort drift."""
    pp = Path(policy_path)
    if not pp.is_file():
        raise FileNotFoundError(f"Split policy file not found: {pp}")

    raw_text = pp.read_text(encoding="utf-8")
    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid split policy JSON in {pp}: {exc}") from exc

    if not isinstance(doc, Mapping) or "policy_sha256" not in doc or "manifests" not in doc:
        raise ValueError(f"Malformed split policy schema in {pp}")

    recorded_policy_sha = str(doc.get("policy_sha256", "")).strip()
    if len(recorded_policy_sha) != 64:
        raise ValueError(f"Missing or invalid policy_sha256 in {pp}: {recorded_policy_sha!r}")

    body = {k: v for k, v in doc.items() if k != "policy_sha256"}
    computed_policy_sha = _canonical_json_sha256(body)
    if computed_policy_sha != recorded_policy_sha:
        raise ValueError(
            f"Split policy SHA-256 verification failed for {pp}: "
            f"expected {recorded_policy_sha}, computed {computed_policy_sha}"
        )

    manifests_raw = doc.get("manifests", {})
    if not isinstance(manifests_raw, Mapping) or not manifests_raw:
        raise ValueError(f"Split policy missing bound manifests metadata in {pp}")

    missing_bound = [
        req for req in sorted(REQUIRED_BOUND_MANIFESTS) if _resolve_manifest_key(req, manifests_raw) not in manifests_raw
    ]
    if missing_bound:
        raise ValueError(
            f"Split policy {pp} missing required bound manifest(s): {', '.join(missing_bound)}"
        )

    manifest_sha256s: Dict[str, str] = {}
    manifest_paths: Dict[str, str] = {}
    resolved_manifest_paths: Dict[str, Path] = {}
    for name, entry in manifests_raw.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"Malformed manifest entry {name!r} in {pp}")
        exp_sha = str(entry.get("sha256", "")).strip()
        m_path_str = str(entry.get("path", "")).strip()
        if len(exp_sha) != 64 or not m_path_str:
            raise ValueError(f"Manifest entry {name!r} missing valid sha256/path in {pp}")
        norm_name = "external_corpus_manifest" if name == "external_corpus" else str(name)
        manifest_sha256s[norm_name] = exp_sha
        manifest_paths[norm_name] = m_path_str
        if name != norm_name:
            manifest_sha256s[str(name)] = exp_sha
            manifest_paths[str(name)] = m_path_str

        if verify_bound_manifests:
            resolved = _resolve_candidate_manifest_path(m_path_str, pp)
            if resolved is None and norm_name == "asap_splits_manifest" and manifest_path is not None:
                mp_cand = Path(manifest_path)
                if mp_cand.is_file():
                    resolved = mp_cand
            if resolved is None and norm_name == "external_corpus_manifest" and external_manifest_path is not None:
                ext_cand = Path(external_manifest_path)
                if ext_cand.is_file():
                    resolved = ext_cand
            if resolved is None:
                if require_all_bound_manifests:
                    raise FileNotFoundError(
                        f"Bound manifest {name!r} not found at {m_path_str!r} while verifying {pp}"
                    )
                continue
            actual_sha = compute_file_sha256(resolved)
            if actual_sha != exp_sha:
                raise ValueError(
                    f"Bound manifest {name!r} SHA-256 mismatch at {resolved}: "
                    f"expected {exp_sha}, got {actual_sha}"
                )
            resolved_manifest_paths[norm_name] = resolved

    protected_fp = str(doc.get("protected_works_fingerprint", "")).strip()
    if len(protected_fp) != 64:
        raise ValueError(f"Split policy {pp} missing valid protected_works_fingerprint")

    asap_rows: Optional[List[Mapping[str, Any]]] = None
    asap_verify_path: Optional[Path] = Path(manifest_path) if manifest_path is not None else resolved_manifest_paths.get("asap_splits_manifest")
    if asap_verify_path is not None:
        if not asap_verify_path.is_file():
            raise FileNotFoundError(f"ASAP splits manifest not found: {asap_verify_path}")
        actual_asap_sha = compute_file_sha256(asap_verify_path)
        exp_asap_sha = manifest_sha256s["asap_splits_manifest"]
        if actual_asap_sha != exp_asap_sha:
            raise ValueError(
                f"asap_splits_manifest SHA-256 mismatch at {asap_verify_path}: "
                f"expected {exp_asap_sha}, got {actual_asap_sha}"
            )
        actual_fp = compute_protected_works_fingerprint(asap_verify_path)
        if actual_fp != protected_fp:
            raise ValueError(
                f"ASAP protected_works_fingerprint mismatch at {asap_verify_path}: "
                f"expected {protected_fp}, got {actual_fp}"
            )
        asap_rows = json.loads(asap_verify_path.read_text(encoding="utf-8")).get("rows", [])

    if external_manifest_path is not None:
        ext_mp = Path(external_manifest_path)
        if not ext_mp.is_file():
            raise FileNotFoundError(f"External corpus manifest not found: {ext_mp}")
        actual_ext_sha = compute_file_sha256(ext_mp)
        exp_ext_sha = manifest_sha256s["external_corpus_manifest"]
        if actual_ext_sha != exp_ext_sha:
            raise ValueError(
                f"external_corpus_manifest SHA-256 mismatch at {ext_mp}: "
                f"expected {exp_ext_sha}, got {actual_ext_sha}"
            )

    excl_wids = _normalize_id_set(doc.get("excluded_work_ids", ()))
    excl_eqs = _normalize_eq_set(doc.get("excluded_equiv_keys", ()))
    asap_train_wids = _normalize_id_set(doc.get("asap_train_excluded_work_ids", ()))
    asap_train_eqs = _normalize_eq_set(doc.get("asap_train_excluded_equiv_keys", ()))
    permitted_asap_train_wids = _normalize_id_set(doc.get("asap_train_permitted_work_ids", ()))

    if not excl_wids or not excl_eqs:
        raise ValueError(f"Split policy {pp} has empty excluded_work_ids/excluded_equiv_keys; refusing fail-open policy")
    if not asap_train_wids or not asap_train_eqs:
        raise ValueError(
            f"Split policy {pp} has empty asap_train_excluded_work_ids/asap_train_excluded_equiv_keys; refusing fail-open policy"
        )

    cohorts_raw = doc.get("cohorts")
    if not isinstance(cohorts_raw, Mapping) or not cohorts_raw:
        raise ValueError(f"Split policy {pp} missing required cohorts mapping")

    cohorts: Dict[str, Dict[str, Any]] = {}
    for c_name, c_info in cohorts_raw.items():
        if not isinstance(c_info, Mapping):
            raise ValueError(f"Malformed cohort entry {c_name!r} in {pp}")
        cohorts[str(c_name)] = dict(c_info)

    missing_cohorts = sorted(REQUIRED_POLICY_COHORTS - set(cohorts.keys()))
    if missing_cohorts:
        raise ValueError(f"Split policy {pp} missing required cohort(s): {', '.join(missing_cohorts)}")

    # Explicit cross-verification: every cohort's works & equiv keys must match top-level exclusions
    for c_name, c_info in cohorts.items():
        c_wids = _normalize_id_set(c_info.get("canonical_work_ids", ()))
        c_eqs = _normalize_eq_set(c_info.get("work_equiv_keys", ()))
        if c_name in REQUIRED_POLICY_COHORTS and (not c_wids or not c_eqs):
            raise ValueError(f"Required cohort {c_name!r} in {pp} has empty work or equiv-key list")
        missing_cw = c_wids - excl_wids
        if missing_cw:
            raise ValueError(
                f"Cohort {c_name!r} in {pp} has work(s) missing from excluded_work_ids: {sorted(missing_cw)[:5]}"
            )
        missing_ce = c_eqs - excl_eqs
        if missing_ce:
            raise ValueError(
                f"Cohort {c_name!r} in {pp} has equiv key(s) missing from excluded_equiv_keys: {sorted(missing_ce)[:5]}"
            )
        missing_tr_w = c_wids - asap_train_wids
        if missing_tr_w:
            raise ValueError(
                f"Cohort {c_name!r} in {pp} has work(s) missing from asap_train_excluded_work_ids: {sorted(missing_tr_w)[:5]}"
            )
        missing_tr_e = c_eqs - asap_train_eqs
        if missing_tr_e:
            raise ValueError(
                f"Cohort {c_name!r} in {pp} has equiv key(s) missing from asap_train_excluded_equiv_keys: {sorted(missing_tr_e)[:5]}"
            )

    if asap_rows is not None:
        split_to_cohort = {
            "heldout_eval": "asap_heldout_eval",
            "internal_dev": "asap_internal_dev",
        }
        if "asap_excluded_overlap" in cohorts:
            split_to_cohort["excluded_overlap"] = "asap_excluded_overlap"
        for sp_name, ch_name in split_to_cohort.items():
            actual_sp_wids = _normalize_id_set(r["canonical_work_id"] for r in asap_rows if r.get("split") == sp_name)
            actual_sp_eqs = _normalize_eq_set(safe_work_equiv_key(w) for w in actual_sp_wids if safe_work_equiv_key(w))
            cohort_wids = _normalize_id_set(cohorts[ch_name].get("canonical_work_ids", ()))
            cohort_eqs = _normalize_eq_set(cohorts[ch_name].get("work_equiv_keys", ()))
            if not actual_sp_wids.issubset(cohort_wids):
                raise ValueError(
                    f"ASAP split {sp_name!r} works missing from policy cohort {ch_name!r}"
                )
            if not actual_sp_wids.issubset(excl_wids) or not actual_sp_wids.issubset(asap_train_wids):
                raise ValueError(
                    f"ASAP split {sp_name!r} works missing from top-level policy exclusions"
                )
            if not actual_sp_eqs.issubset(cohort_eqs) or not actual_sp_eqs.issubset(excl_eqs) or not actual_sp_eqs.issubset(asap_train_eqs):
                raise ValueError(
                    f"ASAP split {sp_name!r} equiv_keys missing from policy exclusions"
                )

    for manifest_key, cohort_key, item_list_key in (
        ("reserved_dev_8vb_manifest", "reserved_dev_8vb", "reserved_works"),
        ("ext_stress_v2_manifest", "ext_stress_v2", "works"),
    ):
        bound_p = resolved_manifest_paths.get(manifest_key)
        if bound_p is not None and bound_p.is_file():
            m_doc = json.loads(bound_p.read_text(encoding="utf-8"))
            items = m_doc.get(item_list_key)
            if not isinstance(items, list) or not items:
                raise ValueError(f"Bound manifest {manifest_key!r} at {bound_p} has empty {item_list_key!r}")
            raw_wids: Set[str] = set()
            raw_eqs: Set[str] = set()
            for it in items:
                if not isinstance(it, Mapping):
                    continue
                wid = extract_record_work_id(it)
                if wid and wid not in _DEGENERATE_EQUIV_KEYS:
                    raw_wids.add(wid)
                eq_val = str(it.get("work_equiv_key", "") or "").strip().lower()
                if eq_val and eq_val not in _DEGENERATE_EQUIV_KEYS:
                    raw_eqs.add(eq_val)
                elif wid:
                    sw = safe_work_equiv_key(wid)
                    if sw:
                        raw_eqs.add(sw)
            c_wids = _normalize_id_set(cohorts[cohort_key].get("canonical_work_ids", ()))
            c_eqs = _normalize_eq_set(cohorts[cohort_key].get("work_equiv_keys", ()))
            if not raw_wids.issubset(c_wids) or not raw_wids.issubset(excl_wids) or not raw_wids.issubset(asap_train_wids):
                raise ValueError(
                    f"Bound manifest {manifest_key!r} works missing from policy cohort {cohort_key!r} / exclusions: "
                    f"{sorted((raw_wids - excl_wids) | (raw_wids - c_wids))[:5]}"
                )
            if not raw_eqs.issubset(c_eqs) or not raw_eqs.issubset(excl_eqs) or not raw_eqs.issubset(asap_train_eqs):
                raise ValueError(
                    f"Bound manifest {manifest_key!r} equiv_keys missing from policy cohort {cohort_key!r} / exclusions: "
                    f"{sorted((raw_eqs - excl_eqs) | (raw_eqs - c_eqs))[:5]}"
                )

    unexpected_perm = permitted_asap_train_wids - DOCUMENTED_BACH_WTC_TRAIN_PERMITTED_WORK_IDS
    if unexpected_perm:
        raise ValueError(
            f"asap_train_permitted_work_ids contains undocumented non-Bach-WTC IDs: {sorted(unexpected_perm)}"
        )
    overlap_perm = permitted_asap_train_wids & excl_wids
    if overlap_perm:
        raise ValueError(
            f"asap_train_permitted_work_ids overlaps excluded_work_ids: {sorted(overlap_perm)}"
        )
    non_dev_cohort_eqs: Set[str] = set()
    for c_name, c_info in cohorts.items():
        if c_name != "asap_internal_dev":
            non_dev_cohort_eqs.update(_normalize_eq_set(c_info.get("work_equiv_keys", ())))
    for perm_wid in permitted_asap_train_wids:
        perm_eq = safe_work_equiv_key(perm_wid)
        if perm_eq not in DOCUMENTED_BACH_WTC_TRAIN_DEV_EQUIV_KEYS:
            raise ValueError(
                f"Permitted ASAP train work {perm_wid!r} has non-WTC equiv_key {perm_eq!r}"
            )
        if perm_eq in non_dev_cohort_eqs:
            raise ValueError(
                f"Permitted ASAP train work {perm_wid!r} shares equiv_key {perm_eq!r} with a non-dev protected cohort"
            )

    exp_excl_eqs = _expand_equiv_keys_from_ids_and_keys(excl_wids, excl_eqs)
    exp_asap_tr_eqs = _expand_equiv_keys_from_ids_and_keys(asap_train_wids, asap_train_eqs)
    rules_by_surname, unique_rules = _compile_meta_rules(excl_wids)

    return SplitPolicy(
        schema_version=int(doc.get("schema_version", 1)),
        policy_sha256=recorded_policy_sha,
        protected_works_fingerprint=protected_fp,
        manifest_sha256s=manifest_sha256s,
        manifest_paths=manifest_paths,
        cohorts=cohorts,
        excluded_work_ids=excl_wids,
        excluded_equiv_keys=excl_eqs,
        asap_train_excluded_work_ids=asap_train_wids,
        asap_train_excluded_equiv_keys=asap_train_eqs,
        asap_train_permitted_work_ids=permitted_asap_train_wids,
        expanded_excluded_equiv_keys=exp_excl_eqs,
        expanded_asap_train_excluded_equiv_keys=exp_asap_tr_eqs,
        meta_rules_by_surname=rules_by_surname,
        meta_unique_rules=unique_rules,
    )


def _extract_entries_from_items(items: Iterable[Any], out_wids: Set[str], out_eqs: Set[str]) -> None:
    for item in items:
        if isinstance(item, str):
            wid = normalize_work_id(item)
            if wid and wid not in _DEGENERATE_EQUIV_KEYS:
                if "::" in wid and not wid.split("::", 1)[1].strip():
                    continue
                out_wids.add(wid)
                out_eqs.update(canonical_work_equiv_keys(wid))
            continue
        if not isinstance(item, Mapping):
            continue
        wid = extract_record_work_id(item)
        if wid and wid not in _DEGENERATE_EQUIV_KEYS:
            if not ("::" in wid and not wid.split("::", 1)[1].strip()):
                out_wids.add(wid)
                out_eqs.update(canonical_work_equiv_keys(wid))
        raw_eq = str(item.get("work_equiv_key", "") or "").strip().lower()
        if raw_eq and raw_eq not in _DEGENERATE_EQUIV_KEYS:
            if not ("::" in raw_eq and not raw_eq.split("::", 1)[1].strip()):
                out_eqs.add(raw_eq)
                if raw_eq in _EQUIV_ALIAS_MAP:
                    out_eqs.update(_EQUIV_ALIAS_MAP[raw_eq])


def load_excluded_works_manifest(
    exclude_manifest_path: Path | str,
    *,
    manifest_path: Optional[Path | str] = None,
) -> Tuple[FrozenSet[str], FrozenSet[str], str]:
    """Load an excluded-works manifest (`reserved_dev_8vb`, `ext_stress_v2`, etc.) fail-closed."""
    ep = Path(exclude_manifest_path)
    if not ep.is_file():
        raise FileNotFoundError(f"Excluded-works manifest not found: {ep}")

    file_sha = compute_file_sha256(ep)
    try:
        doc = json.loads(ep.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid excluded-works manifest JSON in {ep}: {exc}") from exc

    if isinstance(doc, Mapping) and "policy_sha256" in doc and "manifests" in doc:
        pol = load_and_verify_split_policy(ep, manifest_path=manifest_path)
        return pol.excluded_work_ids, pol.expanded_excluded_equiv_keys, pol.policy_sha256

    if isinstance(doc, Mapping) and manifest_path is not None:
        mp = Path(manifest_path)
        if not mp.is_file():
            raise FileNotFoundError(f"ASAP splits manifest not found: {mp}")
        rec_prot = str(doc.get("protected_manifest_sha256", "") or "").strip()
        if rec_prot:
            actual_fp = compute_protected_works_fingerprint(mp)
            if actual_fp != rec_prot:
                raise ValueError(
                    f"Exclude manifest {ep} protected_manifest_sha256 mismatch against {mp}: "
                    f"expected {rec_prot}, got {actual_fp}"
                )
        src_corpus = doc.get("source_corpus")
        if isinstance(src_corpus, Mapping) and src_corpus.get("asap_splits_manifest_sha256"):
            exp_asap_sha = str(src_corpus["asap_splits_manifest_sha256"]).strip()
            actual_asap_sha = compute_file_sha256(mp)
            if actual_asap_sha != exp_asap_sha:
                raise ValueError(
                    f"Exclude manifest {ep} asap_splits_manifest_sha256 mismatch against {mp}: "
                    f"expected {exp_asap_sha}, got {actual_asap_sha}"
                )

    out_wids: Set[str] = set()
    out_eqs: Set[str] = set()

    if isinstance(doc, list):
        _extract_entries_from_items(doc, out_wids, out_eqs)
    elif isinstance(doc, Mapping):
        for key in ("reserved_works", "works", "entries"):
            seq = doc.get(key)
            if isinstance(seq, list):
                _extract_entries_from_items(seq, out_wids, out_eqs)
        rows = doc.get("rows")
        if isinstance(rows, list):
            protected_rows = [r for r in rows if isinstance(r, Mapping) and str(r.get("split", "")) != "train"]
            _extract_entries_from_items(protected_rows, out_wids, out_eqs)
        for key in ("excluded_work_ids", "canonical_work_ids"):
            seq = doc.get(key)
            if isinstance(seq, list):
                out_wids.update(_normalize_id_set(seq))
        for key in ("excluded_equiv_keys", "work_equiv_keys"):
            seq = doc.get(key)
            if isinstance(seq, list):
                out_eqs.update(_normalize_eq_set(seq))
    else:
        raise ValueError(f"Unsupported excluded-works manifest structure in {ep}")

    out_eqs.update(_expand_equiv_keys_from_ids_and_keys(out_wids, out_eqs))

    if not out_wids and not out_eqs:
        raise ValueError(f"Excluded-works manifest {ep} resolved to an empty exclusion set; refusing fail-open manifest")

    return frozenset(out_wids), frozenset(out_eqs), file_sha


def is_work_excluded(
    composer_or_wid: str,
    title: Optional[str] = None,
    policy: Optional[SplitPolicy] = None,
    extra_excluded_eq_keys: Optional[Iterable[str]] = None,
    *,
    extra_excluded_work_ids: Optional[Iterable[str]] = None,
    asap_train_mode: bool = False,
    strict_pattern_filter: Optional[bool] = None,
    _precompiled_rules: Optional[Tuple[Mapping[str, Tuple[_MetaPatternRule, ...]], Tuple[_MetaPatternRule, ...]]] = None,
) -> bool:
    """Return True iff the work matches an excluded work ID, `work_equiv_key` alias, or (non-ASAP) `pdmx_filter` rule."""
    wid = normalize_work_id(composer_or_wid, title)
    eqs = canonical_work_equiv_keys(composer_or_wid, title)
    use_coarse_patterns = (not asap_train_mode) if strict_pattern_filter is None else bool(strict_pattern_filter)

    if policy is not None:
        if asap_train_mode:
            if wid in policy.asap_train_excluded_work_ids or wid in policy.excluded_work_ids:
                return True
            if wid in policy.asap_train_permitted_work_ids and wid in DOCUMENTED_BACH_WTC_TRAIN_PERMITTED_WORK_IDS:
                # Explicit 5-work Bach WTC Prelude/Fugue exception (only when not otherwise excluded by extras).
                pass
            else:
                pol_eqs = policy.expanded_asap_train_excluded_equiv_keys or policy.asap_train_excluded_equiv_keys
                if eqs and (eqs & pol_eqs):
                    return True
                if use_coarse_patterns and _matches_compiled_meta_rules(
                    composer_or_wid,
                    title,
                    policy.meta_rules_by_surname,
                    policy.meta_unique_rules,
                ):
                    return True
        else:
            if wid in policy.excluded_work_ids:
                return True
            pol_eqs = policy.expanded_excluded_equiv_keys or policy.excluded_equiv_keys
            if eqs and (eqs & pol_eqs):
                return True
            if use_coarse_patterns and _matches_compiled_meta_rules(
                composer_or_wid,
                title,
                policy.meta_rules_by_surname,
                policy.meta_unique_rules,
            ):
                return True

    if extra_excluded_work_ids is not None:
        extra_wids = _normalize_id_set(extra_excluded_work_ids)
        if wid in extra_wids:
            return True
        if eqs and (eqs & _expand_equiv_keys_from_ids_and_keys(extra_wids, ())):
            return True

    if extra_excluded_eq_keys is not None and eqs:
        extra_eqs = _expand_equiv_keys_from_ids_and_keys((), extra_excluded_eq_keys)
        if eqs & extra_eqs:
            return True

    if use_coarse_patterns:
        if _precompiled_rules is not None:
            by_surname, unique_rules = _precompiled_rules
            if _matches_compiled_meta_rules(composer_or_wid, title, by_surname, unique_rules):
                return True
        elif extra_excluded_work_ids is not None:
            by_s, uniq = _compile_meta_rules(extra_excluded_work_ids)
            if _matches_compiled_meta_rules(composer_or_wid, title, by_s, uniq):
                return True

    return False


def build_exclude_filter_digest(
    policy: Optional[SplitPolicy] = None,
    *,
    exclude_works_manifest: Optional[Path | str] = None,
    exclude_manifest_sha256: Optional[str] = None,
    extra_work_ids: Optional[Iterable[str]] = None,
    extra_eq_keys: Optional[Iterable[str]] = None,
    asap_train_mode: bool = False,
) -> str:
    """Build a deterministic SHA-256 digest binding the active exclusion policy/manifest for cache keys."""
    m_sha = str(exclude_manifest_sha256 or "").strip()
    if not m_sha and exclude_works_manifest is not None:
        m_sha = compute_file_sha256(Path(exclude_works_manifest))
    wids = sorted(_normalize_id_set(extra_work_ids)) if extra_work_ids is not None else []
    eqs = sorted(_normalize_eq_set(extra_eq_keys)) if extra_eq_keys is not None else []
    if policy is None and not m_sha and not wids and not eqs:
        return hashlib.sha256(_DEFAULT_EMPTY_DIGEST_LABEL.encode("utf-8")).hexdigest()
    payload = {
        "schema_version": 2,
        "policy_sha256": policy.policy_sha256 if policy is not None else "",
        "exclude_manifest_sha256": m_sha,
        "extra_work_ids": wids,
        "extra_eq_keys": eqs,
        "asap_train_mode": bool(asap_train_mode),
    }
    return _canonical_json_sha256(payload)


def build_exclusion_filter(
    *,
    split_policy_path: Optional[Path | str] = None,
    exclude_works_manifest: Optional[Path | str] = None,
    manifest_path: Optional[Path | str] = None,
    external_manifest_path: Optional[Path | str] = None,
    extra_excluded_work_ids: Optional[Iterable[str]] = None,
    extra_excluded_eq_keys: Optional[Iterable[str]] = None,
    asap_train_mode: bool = False,
    require_all_bound_manifests: bool = True,
) -> ExclusionFilter:
    """Resolve and verify `split_policy_path`, `exclude_works_manifest`, and explicit exclusions."""
    policy: Optional[SplitPolicy] = None
    excl_wids: Set[str] = set()
    excl_eqs: Set[str] = set()
    asap_wids: Set[str] = set()
    asap_eqs: Set[str] = set()
    man_wids: Set[str] = set()
    man_eqs: Set[str] = set()

    if split_policy_path is not None:
        policy = load_and_verify_split_policy(
            split_policy_path,
            manifest_path=manifest_path,
            external_manifest_path=external_manifest_path,
            require_all_bound_manifests=require_all_bound_manifests,
        )
        excl_wids.update(policy.excluded_work_ids)
        excl_eqs.update(policy.expanded_excluded_equiv_keys or policy.excluded_equiv_keys)
        asap_wids.update(policy.asap_train_excluded_work_ids)
        asap_eqs.update(policy.expanded_asap_train_excluded_equiv_keys or policy.asap_train_excluded_equiv_keys)

    manifest_sha = ""
    if exclude_works_manifest is not None:
        m_wids, m_eqs, manifest_sha = load_excluded_works_manifest(
            exclude_works_manifest,
            manifest_path=manifest_path,
        )
        man_wids.update(m_wids)
        man_eqs.update(m_eqs)
        excl_wids.update(m_wids)
        excl_eqs.update(m_eqs)
        asap_wids.update(m_wids)
        asap_eqs.update(m_eqs)

    if extra_excluded_work_ids is not None:
        ew = _normalize_id_set(extra_excluded_work_ids)
        man_wids.update(ew)
        excl_wids.update(ew)
        asap_wids.update(ew)
        ew_eqs = _expand_equiv_keys_from_ids_and_keys(ew, ())
        man_eqs.update(ew_eqs)
        excl_eqs.update(ew_eqs)
        asap_eqs.update(ew_eqs)

    if extra_excluded_eq_keys is not None:
        ee = _expand_equiv_keys_from_ids_and_keys((), extra_excluded_eq_keys)
        man_eqs.update(ee)
        excl_eqs.update(ee)
        asap_eqs.update(ee)

    rules_by_surname, unique_rules = _compile_meta_rules(man_wids)
    digest = build_exclude_filter_digest(
        policy,
        exclude_manifest_sha256=manifest_sha,
        extra_work_ids=extra_excluded_work_ids,
        extra_eq_keys=extra_excluded_eq_keys,
        asap_train_mode=asap_train_mode,
    )

    return ExclusionFilter(
        policy=policy,
        excluded_work_ids=frozenset(excl_wids),
        excluded_equiv_keys=frozenset(excl_eqs),
        asap_train_excluded_work_ids=frozenset(asap_wids),
        asap_train_excluded_equiv_keys=frozenset(asap_eqs),
        split_policy_sha256=policy.policy_sha256 if policy is not None else "",
        exclude_manifest_sha256=manifest_sha,
        filter_digest=digest,
        manifest_excluded_work_ids=frozenset(man_wids),
        manifest_excluded_equiv_keys=frozenset(man_eqs),
        meta_rules_by_surname=rules_by_surname,
        meta_unique_rules=unique_rules,
    )
