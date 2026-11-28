"""Configuration-driven immune-signature definitions and scoring."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from immune_morphology.core.entities import ExpressionSample, FloatArray


@dataclass(frozen=True)
class SignatureDefinition:
    """One provisional immune program defined by gene symbols."""

    name: str
    category: str
    genes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name or not self.category:
            raise ValueError("Signature name and category must not be empty")
        if not self.genes or len(set(self.genes)) != len(self.genes):
            raise ValueError(
                f"Signature {self.name!r} genes must be non-empty and unique"
            )


@dataclass(frozen=True)
class SignatureSet:
    """Ordered, versioned collection of immune signatures."""

    version: int
    signatures: tuple[SignatureDefinition, ...]

    def __post_init__(self) -> None:
        if self.version <= 0:
            raise ValueError("Signature-set version must be positive")
        names = [signature.name for signature in self.signatures]
        if not names or len(names) != len(set(names)):
            raise ValueError("Signature names must be non-empty and unique")

    @property
    def target_names(self) -> tuple[str, ...]:
        return tuple(signature.name for signature in self.signatures)

    @property
    def gene_names(self) -> tuple[str, ...]:
        """Return a stable union preserving signature and within-signature order."""

        return tuple(
            dict.fromkeys(
                gene for signature in self.signatures for gene in signature.genes
            )
        )

    @property
    def fingerprint(self) -> str:
        payload = {
            "version": self.version,
            "signatures": [
                {
                    "name": signature.name,
                    "category": signature.category,
                    "genes": list(signature.genes),
                }
                for signature in self.signatures
            ],
        }
        serialized = json.dumps(
            payload,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()


def _mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected a mapping for {context}")
    return value


def load_signature_set(path: Path) -> SignatureSet:
    """Load and validate immune signatures from YAML."""

    root = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "signatures")
    version = root.get("version")
    if not isinstance(version, int):
        raise TypeError("Signature version must be an integer")
    raw_signatures = _mapping(root.get("signatures"), "signatures.signatures")
    definitions: list[SignatureDefinition] = []
    for name, raw_definition in raw_signatures.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Signature names must be non-empty strings")
        definition = _mapping(raw_definition, f"signature {name}")
        category = definition.get("category")
        genes = definition.get("genes")
        if not isinstance(category, str) or not category:
            raise ValueError(f"Signature {name!r} requires a category")
        if not isinstance(genes, list) or not all(
            isinstance(gene, str) and gene for gene in genes
        ):
            raise ValueError(f"Signature {name!r} requires a list of gene symbols")
        definitions.append(
            SignatureDefinition(
                name=name,
                category=category,
                genes=tuple(genes),
            )
        )
    return SignatureSet(version=version, signatures=tuple(definitions))


def score_signatures(
    expression: ExpressionSample,
    signatures: SignatureSet,
    *,
    target_sum: float,
) -> FloatArray:
    """Mean log-normalized expression for each configured signature.

    Library-size normalization is observation-local and contains no parameters fit
    across samples. Any later target standardization must be fit on training groups.
    """

    gene_index = {gene: index for index, gene in enumerate(expression.gene_names)}
    missing = sorted(set(signatures.gene_names) - set(gene_index))
    if missing:
        raise ValueError(f"Expression sample is missing signature genes: {missing}")

    normalized = log1p_library_size_normalize(
        expression.counts,
        expression.library_sizes,
        target_sum=target_sum,
    )
    scores = np.empty(
        (len(expression.spot_ids), len(signatures.signatures)),
        dtype=np.float32,
    )
    for signature_index, signature in enumerate(signatures.signatures):
        indices = [gene_index[gene] for gene in signature.genes]
        scores[:, signature_index] = normalized[:, indices].mean(axis=1)
    return scores


def log1p_library_size_normalize(
    counts: FloatArray,
    library_sizes: FloatArray,
    *,
    target_sum: float,
) -> FloatArray:
    """Apply observation-local library-size normalization and ``log1p``."""

    if target_sum <= 0:
        raise ValueError("target_sum must be positive")
    if counts.ndim != 2 or library_sizes.shape != (counts.shape[0],):
        raise ValueError("Counts and library sizes have incompatible shapes")
    if np.any(library_sizes <= 0) or not np.isfinite(library_sizes).all():
        raise ValueError("Cannot normalize invalid or zero library sizes")
    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Expression counts must be finite and nonnegative")
    scale = target_sum / library_sizes
    return np.asarray(
        np.log1p(counts * scale[:, np.newaxis]),
        dtype=np.float32,
    )
