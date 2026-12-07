"""Identifier forensics: can ANY slide/patient key be recovered from the
identifiers the dataset actually ships?

Observed formats (verified against manifest.csv, 107,180 rows):

- NCT-CRC-HE-100K: ``<CLASS>-<8 chars>`` e.g. ``ADI-AAAMHQMK``.
  The 8-char suffix uses a 20-letter alphabet
  (A C D E F G H I K L M N P Q R S T V W Y -- no B, J, O, U, X, Z),
  i.e. a random per-image code. It carries no slide/patient structure.
- CRC-VAL-HE-7K: ``<CLASS>-TCGA-<8 chars>`` e.g. ``ADI-TCGA-AAICEQFN``.
  The ``TCGA`` token is a source tag only: there is NO TCGA barcode
  (real barcodes look like ``TCGA-AA-XXXX-01A``). The trailing 8 chars
  use the same 20-letter alphabet as the 100K suffixes.

A "slide key" would have to be a shared component of the identifier
(e.g. a common prefix, or the same suffix appearing in several classes /
splits). This module tests exactly that. If no shared component exists,
slide-level disjointness CANNOT be verified from identifiers -- that is
reported as a limitation, not filled in with an invented key.
"""

import re
from collections import Counter

# 20-letter alphabet observed in every suffix of both datasets.
SUFFIX_ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")
SUFFIX_RE = re.compile(r"^([A-Z]+)-([A-Z]+)$")
CRCVAL_RE = re.compile(r"^([A-Z]+)-TCGA-([A-Z]+)$")


def parse_image_id(image_id):
    """Parse one image_id.

    Returns dict(class, suffix, dataset, has_tcga_tag).
    dataset is 'crcval' when the id carries the TCGA source tag,
    else 'nct100k'. Raises ValueError on an unrecognised format.
    """
    m = CRCVAL_RE.match(image_id)
    if m:
        return {
            "class": m.group(1),
            "suffix": m.group(2),
            "dataset": "crcval",
            "has_tcga_tag": True,
        }
    m = SUFFIX_RE.match(image_id)
    if m:
        return {
            "class": m.group(1),
            "suffix": m.group(2),
            "dataset": "nct100k",
            "has_tcga_tag": False,
        }
    raise ValueError(f"unrecognised image_id format: {image_id!r}")


def identifier_summary(df):
    """Summarise the identifier structure of a manifest DataFrame.

    Expects columns: image_id, class, split, path. Returns a JSON-able
    dict with suffix-length / alphabet / uniqueness / cross-dataset
    overlap statistics -- the evidence for whether a slide key exists.
    """
    parsed = [parse_image_id(i) for i in df["image_id"]]
    suffixes_100k = [p["suffix"] for p in parsed if p["dataset"] == "nct100k"]
    suffixes_crc = [p["suffix"] for p in parsed if p["dataset"] == "crcval"]

    def _stats(suffixes):
        c = Counter(suffixes)
        chars = set("".join(suffixes)) if suffixes else set()
        return {
            "n": len(suffixes),
            "n_unique": len(c),
            "n_duplicated_suffixes": sum(1 for v in c.values() if v > 1),
            "max_multiplicity": max(c.values()) if c else 0,
            "suffix_lengths": dict(Counter(len(s) for s in suffixes)),
            "alphabet": sorted(chars),
            "alphabet_is_20_letter": chars <= SUFFIX_ALPHABET,
        }

    s100 = _stats(suffixes_100k)
    scrc = _stats(suffixes_crc)
    overlap = len(set(suffixes_100k) & set(suffixes_crc))

    # Does any suffix appear in more than one tissue class? That would be
    # the only way a suffix could encode a shared slide/tile source.
    suffix_classes = {}
    for p in parsed:
        suffix_classes.setdefault(p["suffix"], set()).add(p["class"])
    multi_class = sum(1 for v in suffix_classes.values() if len(v) > 1)

    return {
        "n_total": len(df),
        "n_nct100k": len(suffixes_100k),
        "n_crcval": len(suffixes_crc),
        "all_crcval_have_tcga_tag": all(p["has_tcga_tag"] for p in parsed if p["dataset"] == "crcval"),
        "any_nct100k_has_tcga_tag": any(p["has_tcga_tag"] for p in parsed if p["dataset"] == "nct100k"),
        "nct100k": s100,
        "crcval": scrc,
        "cross_dataset_suffix_overlap": overlap,
        "suffixes_in_multiple_classes": multi_class,
        "slide_key_recoverable": bool(overlap or multi_class),
    }
