"""Streaming uncompressed TFRecord input for the Waymo Motion Scenario schema."""

from functools import cache
from pathlib import Path
import struct

import google_crc32c
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

PROTO_REVISION = "99a4cb3ff07e2fe06c2ce73da001f850f628e45a"
_TFRECORD_HEADER = struct.Struct("<QI")
_TFRECORD_CRC = struct.Struct("<I")
_CRC_MASK_DELTA = 0xA282EAD8


@cache
def _scenario_type():
    descriptor = Path(__file__).with_name("proto") / "scenario.pb"
    files = descriptor_pb2.FileDescriptorSet.FromString(descriptor.read_bytes())
    pool = descriptor_pool.DescriptorPool()
    for file in files.file:
        pool.Add(file)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("waymo.open_dataset.Scenario"))


def parse_scenario(payload):
    scenario = _scenario_type().FromString(payload)
    if not scenario.scenario_id or not scenario.map_features:
        raise ValueError("Expected a WOMD Scenario with an ID and map features")
    return scenario


def _masked_crc32c(data):
    crc = google_crc32c.value(data)
    return (((crc >> 15) | (crc << 17)) + _CRC_MASK_DELTA) & 0xFFFFFFFF


def records(path, limit=None):
    """Yield (record index, byte offset, payload) without reading beyond the limit."""
    size = path.stat().st_size
    with path.open("rb") as stream:
        index = 0
        while stream.tell() < size and (limit is None or index < limit):
            offset = stream.tell()
            header = stream.read(_TFRECORD_HEADER.size)
            if len(header) != _TFRECORD_HEADER.size:
                raise ValueError(f"Truncated TFRecord header at record {index}, offset {offset}")
            length, length_crc = _TFRECORD_HEADER.unpack(header)
            if length_crc != _masked_crc32c(header[:8]):
                raise ValueError(f"TFRecord length CRC32C mismatch at record {index}, offset {offset}")
            if not length or length + _TFRECORD_CRC.size > size - stream.tell():
                raise ValueError(f"Invalid TFRecord length at record {index}, offset {offset}")
            payload = stream.read(length)
            footer = stream.read(_TFRECORD_CRC.size)
            if (len(payload) != length or len(footer) != _TFRECORD_CRC.size
                    or _TFRECORD_CRC.unpack(footer)[0] != _masked_crc32c(payload)):
                raise ValueError(f"Truncated or corrupt TFRecord payload at record {index}, offset {offset}")
            yield index, offset, payload
            index += 1


def read_scenario(path, record_index):
    if record_index < 0:
        raise ValueError("Scenario record index must be nonnegative")
    if path.suffix == ".pb":
        if record_index != 0:
            raise ValueError("A serialized Scenario .pb has only record 0")
        return parse_scenario(path.read_bytes())
    for index, _, payload in records(path, limit=record_index + 1):
        if index == record_index:
            return parse_scenario(payload)
    raise ValueError(f"No WOMD record {record_index} in {path}")
