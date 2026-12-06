"""Portable identity checks for temporal-free Semantic feature caches."""

from typing import Any


def encoder_only_provenance(source: dict[str, Any], feature: str) -> dict[str, Any]:
    """Distinguish legacy caches from explicitly verified encoder-only z maps."""
    flag = source.get("encoder_only", False)
    readout = source.get("readout")
    if flag is False and readout in (None, "temporal"):
        return {}
    if flag is not True or readout != "encoder_only_z" or feature != "z":
        raise ValueError("Encoder-only Semantic cache requires feature=z and matching readout identity")
    digest = source.get("checkpoint_sha256")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
            or source.get("state_policy") != "continuous"):
        raise ValueError("Invalid encoder-only Semantic backbone or input policy")
    return {"encoder_only": True, "readout": "encoder_only_z", "backbone_sha256": digest}


def matches_encoder_only(source: dict[str, Any], provenance: dict[str, Any]) -> bool:
    """Check every frame against the identity stored with its trained head."""
    return (source.get("encoder_only") is True
            and source.get("readout") == "encoder_only_z"
            and source.get("checkpoint_sha256") == provenance["backbone_sha256"]
            and source.get("state_policy") == "continuous")
