"""JSON encoding for the canonical dataclasses and their int64 source IDs."""

from dataclasses import fields, is_dataclass
from functools import cache
import json
from types import UnionType
from typing import get_args, get_origin, get_type_hints

from .models import WomdId


@cache
def _field_types(model):
    hints = get_type_hints(model)
    return {field.name: hints[field.name] for field in fields(model)}


def _convert(value, annotation, *, encode):
    if value is None:
        return None
    if annotation is WomdId:
        return str(value) if encode else WomdId(int(value))
    if get_origin(annotation) is UnionType:
        concrete, _ = get_args(annotation)
        return _convert(value, concrete, encode=encode)
    if get_origin(annotation) is tuple:
        elements = get_args(annotation)
        if elements[-1] is Ellipsis:
            items = (_convert(item, elements[0], encode=encode) for item in value)
        else:
            items = (_convert(item, element, encode=encode) for item, element in zip(value, elements, strict=True))
        return list(items) if encode else tuple(items)
    if is_dataclass(annotation):
        if encode:
            return {
                name: _convert(getattr(value, name), element, encode=True)
                for name, element in _field_types(annotation).items()
            }
        return annotation(**{
            name: _convert(item, _field_types(annotation)[name], encode=False) for name, item in value.items()
        })
    return value


def dump(model, path):
    path.write_text(json.dumps(_convert(model, type(model), encode=True), allow_nan=False,
                               ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def load(path, model_type):
    return _convert(json.loads(path.read_text(encoding="utf-8")), model_type, encode=False)
