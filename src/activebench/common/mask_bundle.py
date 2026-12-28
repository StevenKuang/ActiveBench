"""Bounded, source-bound lossless evaluator masks. Never causal estimator input."""

import hashlib
import io
import json
import math
from collections.abc import Mapping
from pathlib import Path
import struct
import zipfile
import zlib

import numpy as np

MASK_BUNDLE_SCHEMA = "activebench_mask_bundle_v1"
MASK_BUNDLE_POLICY = "bundle_npz_v1"
MASK_MODALITIES = ("distractor", "human", "object")
MAX_MASK_BUNDLE_DIMENSION = 4096
MAX_MASK_BUNDLE_PIXELS = 4096 * 4096
MAX_MASK_BUNDLE_RAW_BYTES = 3 * MAX_MASK_BUNDLE_PIXELS
MAX_MASK_BUNDLE_BYTES = 64 * 1024 * 1024
MAX_MASK_BUNDLE_SCRATCH_BYTES = 256 * 1024 * 1024
MAX_MASK_BUNDLE_METADATA_BYTES = 16384
MAX_NPY_HEADER_BYTES = 4096


def _require(condition, message):
    if not condition:
        raise ValueError("mask bundle: " + message)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def _identity(sequence, exposure_s, shape, modalities):
    _require(type(sequence) is int and 0 <= sequence <= 2**63 - 1, "invalid sequence")
    _require(type(exposure_s) in (float, int) and math.isfinite(exposure_s) and exposure_s >= 0, "invalid exposure")
    _require(isinstance(shape, (tuple, list)) and len(shape) == 2 and
             all(type(v) is int and 0 < v <= MAX_MASK_BUNDLE_DIMENSION for v in shape), "invalid shape")
    _require(shape[0] * shape[1] <= MAX_MASK_BUNDLE_PIXELS, "pixel bound exceeded")
    _require(isinstance(modalities, (tuple, list)) and all(type(v) is str for v in modalities), "invalid modalities")
    _require(list(modalities) == [n for n in MASK_MODALITIES if n in modalities] and
             "distractor" in modalities, "noncanonical or missing modalities")
    return float(exposure_s), list(shape), list(modalities)


def mask_content_sha256(name, mask):
    """Contextual hash, with canonical name/shape/dtype JSON, LF, C-order bytes."""
    h = hashlib.sha256(_json(dict(name=name, shape=list(mask.shape), dtype="bool")) + b"\n")
    h.update(np.ascontiguousarray(mask).tobytes(order="C"))
    return h.hexdigest()


def _npy(array):
    output = io.BytesIO()
    np.lib.format.write_array(output, array, version=(1, 0), allow_pickle=False)
    return output.getvalue()


def encode_mask_bundle(masks, sequence, exposure_s):
    _require(isinstance(masks, Mapping) and all(type(k) is str for k in masks), "masks must be a named mapping")
    names = [n for n in MASK_MODALITIES if n in masks]
    _require(set(masks) == set(names) and "distractor" in masks, "foreign or missing modality")
    for mask in masks.values():
        _require(isinstance(mask, np.ndarray) and mask.ndim == 2 and mask.dtype == np.dtype(bool), "strict 2D bool required")
    exposure, shape, names = _identity(sequence, exposure_s, list(masks["distractor"].shape), names)
    _require(all(list(m.shape) == shape for m in masks.values()), "inconsistent shape")
    metadata = dict(schema=MASK_BUNDLE_SCHEMA, policy=MASK_BUNDLE_POLICY,
                    compression=dict(method="ZIP_DEFLATED", level=6), sequence=sequence,
                    exposure_s=exposure, shape=shape, dtype="bool", modalities=names,
                    content_sha256={n: mask_content_sha256(n, masks[n]) for n in names})
    raw = _json(metadata)
    _require(len(raw) <= MAX_MASK_BUNDLE_METADATA_BYTES, "metadata bound exceeded")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=False) as archive:
        members = [("metadata", np.frombuffer(raw, dtype=np.uint8))]
        for name, array in members:
            _write_member(archive, name, array)
        for name in names:
            _write_member(archive, name, np.ascontiguousarray(masks[name]))
    payload = output.getvalue()
    _require(len(payload) <= MAX_MASK_BUNDLE_BYTES, "archive bound exceeded")
    return payload


def _write_member(archive, name, array):
    info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o600 << 16
    archive.writestr(info, _npy(array), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def _read_array(archive, info, expected_shape, expected_dtype):
    # Inspect bounded NPY-v1 headers before allocating its data. read_array/np.load
    # alone can allocate from an attacker-controlled shape before detecting EOF.
    with archive.open(info) as source:
        _require(source.read(8) == b"\x93NUMPY\x01\x00", "requires NPY version 1")
        raw_length = source.read(2)
        _require(len(raw_length) == 2, "truncated NPY header")
        length = int.from_bytes(raw_length, "little")
        _require(0 < length <= MAX_NPY_HEADER_BYTES, "NPY header bound exceeded")
        header = source.read(length)
        _require(len(header) == length, "truncated NPY header")
        import ast
        try:
            spec = ast.literal_eval(header.decode("latin1"))
        except (ValueError, SyntaxError, UnicodeError) as exc:
            raise ValueError("mask bundle: invalid NPY header") from exc
        _require(type(spec) is dict and set(spec) == {"descr", "fortran_order", "shape"}, "invalid NPY header fields")
        _require(spec["descr"] == np.dtype(expected_dtype).str and spec["fortran_order"] is False,
                 "unexpected NPY dtype/order")
        dims = spec["shape"]
        _require(type(dims) is tuple and all(type(v) is int for v in dims), "invalid NPY shape")
        _require(dims == tuple(expected_shape), "NPY shape mismatch")
        count = math.prod(dims)
        _require(info.file_size == 10 + length + count, "NPY declared size mismatch")
        data = source.read(count + 1)
        _require(len(data) == count, "NPY content size mismatch")
        if np.dtype(expected_dtype) == np.dtype(bool):
            _require(not np.any(np.frombuffer(data, dtype=np.uint8) > 1), "noncanonical Boolean bytes")
        return np.frombuffer(data, dtype=expected_dtype).reshape(dims).copy()


def _preflight_zip_directory(payload, names):
    """Bound ZipFile's eager directory allocation before constructing it.

    The fixed encoder has <=4 entries, <=14-byte ASCII names, no ZIP64,
    comments, extras, descriptors, prefixes, gaps or trailing bytes.
    """
    _require(len(payload) >= 22, "truncated ZIP end record")
    end = len(payload) - 22
    signature, disk, central_disk, disk_count, count, span, start, comment = struct.unpack_from(
        "<4s4H2IH", payload, end)
    _require(signature == b"PK\x05\x06" and not disk and not central_disk and not comment,
             "requires terminal fixed ZIP end record, single disk and no comment")
    expected_names = [b"metadata.npy"] + [(n + ".npy").encode("ascii") for n in names]
    _require(count == disk_count == len(expected_names) and 2 <= count <= 4,
             "ZIP directory entry count bound/mismatch")
    _require(0 < span <= 4 * (46 + 14) and start + span == end,
             "ZIP directory span bound/mismatch")
    cursor, local_cursor = start, 0
    for expected_name in expected_names:
        _require(cursor + 46 <= end, "truncated ZIP central record")
        record = struct.unpack_from("<4s6H3I5H2I", payload, cursor)
        (signature, made, needed, flags, method, stamp, date, crc, compressed,
         raw, name_len, extra_len, comment_len, member_disk, internal,
         external, offset) = record
        _require(signature == b"PK\x01\x02" and needed <= 20 and not flags and
                 method == zipfile.ZIP_DEFLATED and not member_disk and
                 not extra_len and not comment_len and name_len == len(expected_name),
                 "unsupported ZIP central fields/lengths")
        _require(cursor + 46 + name_len <= end and
                 payload[cursor + 46:cursor + 46 + name_len] == expected_name,
                 "ZIP central name mismatch")
        cap = MAX_MASK_BUNDLE_METADATA_BYTES if expected_name == b"metadata.npy" else MAX_MASK_BUNDLE_PIXELS
        _require(0 < raw <= cap + MAX_NPY_HEADER_BYTES + 10 and
                 0 < compressed <= MAX_MASK_BUNDLE_BYTES,
                 "ZIP central member size bound")
        _require(offset == local_cursor and offset + 30 <= start,
                 "ZIP local offsets/prefix/gap mismatch")
        local = struct.unpack_from("<4s5H3I2H", payload, offset)
        _require(local == (b"PK\x03\x04", needed, flags, method, stamp, date,
                           crc, compressed, raw, name_len, 0),
                 "ZIP local/central header mismatch or extra")
        local_cursor = offset + 30 + name_len + compressed
        _require(local_cursor <= start and
                 payload[offset + 30:offset + 30 + name_len] == expected_name,
                 "ZIP local name/span mismatch")
        cursor += 46 + name_len
    _require(cursor == end and local_cursor == start,
             "ZIP directory/body trailing records or bytes")


def decode_mask_bundle(payload, *, sequence, exposure_s, shape, modalities):
    exposure, shape, names = _identity(sequence, exposure_s, shape, modalities)
    _require(type(payload) is bytes and 0 < len(payload) <= MAX_MASK_BUNDLE_BYTES, "archive payload bound/type")
    _preflight_zip_directory(payload, names)
    try:
        with zipfile.ZipFile(io.BytesIO(payload), "r") as archive:
            infos = archive.infolist()
            _require(not archive.comment and [i.filename for i in infos] == ["metadata.npy"] + [n + ".npy" for n in names], "duplicate/foreign/missing/noncanonical members")
            for info in infos:
                _require(info.compress_type == zipfile.ZIP_DEFLATED and not info.flag_bits & 1 and not info.extra,
                         "unsupported ZIP member policy")
                cap = MAX_MASK_BUNDLE_METADATA_BYTES if info.filename == "metadata.npy" else math.prod(shape)
                _require(0 < info.file_size <= cap + MAX_NPY_HEADER_BYTES + 10 and
                         0 < info.compress_size <= MAX_MASK_BUNDLE_BYTES, "ZIP member size bound")
            # Determine metadata length from a bounded header (not decoded array).
            info = infos[0]
            with archive.open(info) as source:
                _require(source.read(8) == b"\x93NUMPY\x01\x00", "metadata NPY version")
                length = int.from_bytes(source.read(2), "little")
                _require(0 < length <= MAX_NPY_HEADER_BYTES, "metadata header bound")
                count = info.file_size - 10 - length
            _require(0 < count <= MAX_MASK_BUNDLE_METADATA_BYTES, "metadata size bound")
            raw = _read_array(archive, info, (count,), np.uint8).tobytes()
            metadata = json.loads(raw.decode("utf-8"))
            _require(_json(metadata) == raw, "metadata must be canonical JSON")
            expected = dict(schema=MASK_BUNDLE_SCHEMA, policy=MASK_BUNDLE_POLICY,
                            compression=dict(method="ZIP_DEFLATED", level=6), sequence=sequence,
                            exposure_s=exposure, shape=shape, dtype="bool", modalities=names,
                            content_sha256=metadata.get("content_sha256") if type(metadata) is dict else None)
            _require(type(metadata) is dict and _json(metadata) == _json(expected) and
                     type(metadata["sequence"]) is int and
                     type(metadata["exposure_s"]) is float and metadata["exposure_s"].hex() == exposure.hex(), "source/time/schema metadata mismatch")
            hashes = metadata["content_sha256"]
            _require(type(hashes) is dict and set(hashes) == set(names) and
                     all(type(v) is str and len(v) == 64 for v in hashes.values()), "invalid contextual hashes")
            result = {}
            for name, info in zip(names, infos[1:]):
                array = _read_array(archive, info, shape, bool)
                _require(mask_content_sha256(name, array) == hashes[name], "content hash mismatch")
                result[name] = array
            return result
    except (zipfile.BadZipFile, zlib.error, EOFError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("mask bundle: corrupt archive/metadata") from exc


def _asset(root, relative):
    _require(type(relative) is str and bool(relative), "invalid asset path")
    path = Path(relative)
    _require(not path.is_absolute() and ".." not in path.parts and str(path) == relative, "noncanonical asset path")
    destination = (Path(root) / path).resolve()
    _require(destination.is_relative_to(Path(root).resolve()), "asset escaped root")
    return destination


def load_frame_masks(root, frame, shape):
    """Load explicit bundle or real legacy PNGs; unknown declarations fail closed."""
    if "mask_storage" in frame:
        storage = frame["mask_storage"]
        fields = {"policy", "path", "schema", "sequence", "exposure_s", "shape", "modalities"}
        _require(type(storage) is dict and set(storage) == fields and
                 storage["policy"] == MASK_BUNDLE_POLICY and storage["schema"] == MASK_BUNDLE_SCHEMA,
                 "unsupported frame mask storage")
        _require(not any(frame.get(k) for k in ("mask_path", "human_mask_path", "object_mask_path")), "mixed bundle/PNG declaration")
        _require(storage["shape"] == list(shape), "frame/storage shape mismatch")
        # The declaration is bound to the catalog's original source and exposure.
        _require(type(frame.get("sensor_sequence")) is int and frame["sensor_sequence"] == storage["sequence"], "frame/storage sequence mismatch")
        _require(type(frame.get("time")) in (float, int) and float(frame["time"]).hex() == float(storage["exposure_s"]).hex(), "frame/storage exposure mismatch")
        path = _asset(root, storage["path"])
        _require(path.stat().st_size <= MAX_MASK_BUNDLE_BYTES, "archive on-disk size bound")
        return decode_mask_bundle(path.read_bytes(), sequence=storage["sequence"], exposure_s=storage["exposure_s"], shape=shape, modalities=storage["modalities"])
    from PIL import Image
    result = {}
    for name, key in (("distractor", "mask_path"), ("human", "human_mask_path"), ("object", "object_mask_path")):
        if frame.get(key):
            with Image.open(_asset(root, frame[key])) as image:
                pixels = np.asarray(image)
            mask = (pixels[..., 0] if pixels.ndim == 3 else pixels) > 0
            _require(mask.shape == tuple(shape), "legacy PNG shape mismatch")
            result[name] = mask
    return result
