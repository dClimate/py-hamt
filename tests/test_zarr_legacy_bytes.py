import asyncio
import base64
import json
from pathlib import Path
from typing import Literal

import dag_cbor
import numpy as np
import pytest
from dag_cbor.ipld import IPLDKind
from testing_utils import CIDInMemoryCAS
from zarr.abc.store import OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.api.asynchronous import open_array, open_group
from zarr.core.buffer import default_buffer_prototype

from py_hamt import HAMT, ShardedZarrStore, SimpleEncryptedZarrHAMTStore, ZarrHAMTStore
from py_hamt._zarr_metadata import normalize_zarr_v3_metadata
from py_hamt.sharded_zarr_store import SHARDED_ZARR_V1, SHARDED_ZARR_V2

StoreKind = Literal["hamt", "encrypted", "sharded-v1", "sharded-v2"]
PROTOTYPE = default_buffer_prototype()


@pytest.fixture
def legacy_entries() -> dict[str, bytes]:
    # Zarr 3.0.9 generated these metadata documents and uncompressed chunks.
    path = Path(__file__).with_name("fixtures") / "zarr309_bytes_store.json"
    fixture = json.loads(path.read_bytes())
    entries = {
        key: json.dumps(metadata).encode()
        for key, metadata in fixture["metadata"].items()
    }
    entries.update({
        key: base64.b64decode(data) for key, data in fixture["chunks"].items()
    })
    return entries


def hamt_store(hamt: HAMT, *, encrypted: bool) -> ZarrHAMTStore:
    if encrypted:
        return SimpleEncryptedZarrHAMTStore(
            hamt, hamt.read_only, b"0" * 32, b"legacy-test"
        )
    return ZarrHAMTStore(hamt, read_only=hamt.read_only)


async def persist_store(
    kind: StoreKind, cas: CIDInMemoryCAS, entries: dict[str, bytes]
) -> ZarrHAMTStore | ShardedZarrStore:
    if kind in ("hamt", "encrypted"):
        hamt = await HAMT.build(cas, values_are_bytes=True)
        writer = hamt_store(hamt, encrypted=kind == "encrypted")
        for key, data in entries.items():
            await writer.set(key, PROTOTYPE.buffer.from_bytes(data))
        await hamt.make_read_only()
        if kind == "hamt":
            assert await hamt.get("labels/zarr.json") == entries["labels/zarr.json"]
        reopened = await HAMT.build(
            cas, root_node_id=hamt.root_node_id, values_are_bytes=True, read_only=True
        )
        return hamt_store(reopened, encrypted=kind == "encrypted")

    writer_sharded = await ShardedZarrStore.open(
        cas=cas,
        array_shape=(6,),
        chunk_shape=(2,),
        chunks_per_shard=2,
        manifest_version=SHARDED_ZARR_V1 if kind == "sharded-v1" else SHARDED_ZARR_V2,
        primary_array_path="labels",
        read_only=False,
    )
    for key, data in entries.items():
        if kind == "sharded-v1" and not key.startswith("labels/"):
            continue
        await writer_sharded.set(key, PROTOTYPE.buffer.from_bytes(data))
    root_cid = await writer_sharded.flush()
    manifest = dag_cbor.decode(await cas.load(root_cid))
    assert isinstance(manifest, dict)
    pointers = manifest["metadata"]
    assert isinstance(pointers, dict)
    assert await cas.load(pointers["labels/zarr.json"]) == entries["labels/zarr.json"]
    return await ShardedZarrStore.open(cas=cas, root_cid=root_cid, read_only=True)


@pytest.mark.parametrize("kind", ["hamt", "encrypted", "sharded-v1", "sharded-v2"])
async def test_reads_legacy_byte_arrays(
    kind: StoreKind, legacy_entries: dict[str, bytes]
) -> None:
    cas = CIDInMemoryCAS()
    store = await persist_store(kind, cas, legacy_entries)
    stored_blocks = dict(cas.store)

    array = await open_array(store=store, path="labels", mode="r")
    expected = [b"rain", b"\xff\x80", b"", b"ice", b"\xff\x80", b"\xff\x80"]
    np.testing.assert_array_equal(await array.getitem(slice(None)), expected)

    # HAMT stores serve the inline index, including nested group metadata.
    if kind in ("hamt", "encrypted"):
        group = await open_group(store=store, mode="r", use_consolidated=True)
        assert group.attrs["data_type"] == "bytes"
        nested_array = await group.getitem("nested/empty_fill")
        assert isinstance(nested_array, type(array))
        np.testing.assert_array_equal(
            await nested_array.getitem(slice(None)), [b"rain", b"\xff\x80", b"", b""]
        )

    if kind != "encrypted":
        key = "labels/zarr.json"
        full = await store.get(key, PROTOTYPE)
        assert full is not None
        full_bytes = full.to_bytes()
        ranges = [RangeByteRequest(4, 24), OffsetByteRequest(70), SuffixByteRequest(20)]
        partial = await store.get_partial_values(
            PROTOTYPE, [(key, item) for item in ranges]
        )
        assert [value.to_bytes() for value in partial if value is not None] == [
            full_bytes[4:24],
            full_bytes[70:],
            full_bytes[-20:],
        ]

    assert cas.store == stored_blocks


@pytest.mark.parametrize(
    "metadata",
    [
        b'{"data_type": "bytes"',
        b'[{"data_type": "bytes"}]',
        b'{"zarr_format": 3, "node_type": "group", "attributes": {"data_type": "bytes"}}',
        b'{"zarr_format": 3, "node_type": "array", "data_type": "bytes", "fill_value": [256]}',
        b'{"zarr_format": 3, "node_type": "array", "data_type": "bytes", "fill_value": ""}',
        b'{"zarr_format": 3, "node_type": "group", "consolidated_metadata": '
        b'{"kind": "inline", "metadata": "invalid"}, "attributes": {"data_type": "bytes"}}',
    ],
)
def test_preserves_metadata_outside_legacy_byte_format(metadata: bytes) -> None:
    assert normalize_zarr_v3_metadata(metadata) == metadata


@pytest.mark.parametrize(
    ("kind", "byte_range"),
    [
        ("sharded-v2", None),
        ("sharded-v2", RangeByteRequest(0, 20)),
        ("hamt", RangeByteRequest(0, 20)),
        ("encrypted", None),
    ],
)
async def test_in_flight_metadata_read_cannot_cache_a_replaced_value(
    kind: StoreKind,
    byte_range: RangeByteRequest | None,
    legacy_entries: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cas = CIDInMemoryCAS()
    key = "labels/zarr.json"
    original = legacy_entries[key]
    updated_metadata = json.loads(original)
    updated_metadata["attributes"]["title"] = "updated"
    updated = json.dumps(updated_metadata).encode()

    old_pointer: IPLDKind
    writer: ZarrHAMTStore | ShardedZarrStore
    if kind == "sharded-v2":
        sharded = await ShardedZarrStore.open(cas, False, chunks_per_shard=2)
        old_pointer = await cas.save(original, codec="raw")
        await sharded.set_pointer(key, str(old_pointer))
        writer = sharded
    else:
        hamt = await HAMT.build(cas, values_are_bytes=True)
        writer = hamt_store(hamt, encrypted=kind == "encrypted")
        await writer.set(key, PROTOTYPE.buffer.from_bytes(original))
        old_pointer = await hamt.get_pointer(key)

    reader = writer.with_read_only(True)
    load_started = asyncio.Event()
    finish_load = asyncio.Event()
    load = cas.load

    async def pause_old_load(
        id: IPLDKind,
        offset: int | None = None,
        length: int | None = None,
        suffix: int | None = None,
    ) -> bytes:
        if id == old_pointer:
            load_started.set()
            await finish_load.wait()
        return await load(id, offset=offset, length=length, suffix=suffix)

    monkeypatch.setattr(cas, "load", pause_old_load)
    pending = asyncio.create_task(reader.get(key, PROTOTYPE, byte_range))
    try:
        await asyncio.wait_for(load_started.wait(), timeout=5)
        if isinstance(writer, ShardedZarrStore):
            new_pointer = await cas.save(updated, codec="raw")
            await writer.set_pointer(key, str(new_pointer))
        else:
            await writer.set(key, PROTOTYPE.buffer.from_bytes(updated))
    finally:
        finish_load.set()
        initial = await pending

    assert initial is not None
    latest = await reader.get(key, PROTOTYPE)
    assert latest is not None
    assert latest.to_bytes() == normalize_zarr_v3_metadata(updated)


async def test_hamt_clone_reads_metadata_updates_and_deletes() -> None:
    writer = ZarrHAMTStore(await HAMT.build(CIDInMemoryCAS(), values_are_bytes=True))
    key = "zarr.json"
    await writer.set(key, PROTOTYPE.buffer.from_bytes(b"old metadata"))
    assert await writer.get(key, PROTOTYPE) is not None
    reader = writer.with_read_only(True)

    await writer.set(key, PROTOTYPE.buffer.from_bytes(b"new metadata"))
    updated = await reader.get(key, PROTOTYPE, RangeByteRequest(0, 3))
    assert updated is not None and updated.to_bytes() == b"new"
    await writer.delete(key)
    assert await reader.get(key, PROTOTYPE) is None
