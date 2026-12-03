import base64
import json
import re

_LEGACY_BYTES_DTYPE = re.compile(rb'"data_type"\s*:\s*"bytes"')


def is_zarr_v3_metadata_key(key: str) -> bool:
    return key == "zarr.json" or key.endswith("/zarr.json")


def normalize_zarr_v3_metadata(data: bytes) -> bytes:
    """Expose Zarr 3.0.9 byte-string metadata in the format Zarr 3.1 reads."""
    if not _LEGACY_BYTES_DTYPE.search(data):
        return data
    try:
        metadata = json.loads(data)
    except ValueError:
        return data
    if _normalize_legacy_bytes_node(metadata):
        return json.dumps(metadata).encode()
    return data


def _normalize_legacy_bytes_node(metadata: object) -> bool:
    if not isinstance(metadata, dict) or metadata.get("zarr_format") != 3:
        return False

    if metadata.get("node_type") == "array" and metadata.get("data_type") == "bytes":
        fill_value = metadata.get("fill_value")
        if not isinstance(fill_value, list):
            return False
        try:
            fill_bytes = bytes(fill_value)
        except (TypeError, ValueError):
            return False
        metadata["data_type"] = "variable_length_bytes"
        metadata["fill_value"] = base64.b64encode(fill_bytes).decode("ascii")
        return True

    consolidated = metadata.get("consolidated_metadata")
    if not isinstance(consolidated, dict) or consolidated.get("kind") != "inline":
        return False
    children = consolidated.get("metadata")
    if not isinstance(children, dict):
        return False

    changed = False
    for child in children.values():
        changed = _normalize_legacy_bytes_node(child) or changed
    return changed
