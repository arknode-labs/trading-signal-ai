"""What makes a validated record safe to hand out: a sealed model and an immutable mapping.

The forward ledger keeps one validated parse per handle and reuses it while the file's identity
holds, so every caller of ``records()`` is looking at the same object graph. Anything a caller
can change in that graph, it changes for the handle - rewriting its view of an append-only
research record while the bytes on disk say otherwise.

``frozen=True`` does not carry that weight on its own, in two separate ways.

**It stops assignment, not re-initialization.** ``value.__init__(**{**value.model_dump(),
"sequence": 3})`` is an ordinary public call that re-validates in place, and Pydantic runs it
happily on a built instance. Witnessed on a scratch ledger: a cached record's sequence, its
binding's date and a symbol's ``bar_count`` all rewritten this way, with a fresh handle over
the identical bytes still reading the originals. ``SealedModel`` refuses the second
``__init__``.

**It says nothing about what is inside a field.** A ``dict`` field of a frozen model is an
ordinary mutable dict, so a caller can empty it in place.

**A ``dict`` subclass cannot be that protection, however many mutators it overrides.** Its
storage is still a real dict, and every C-level entry point reaches it without consulting the
subclass: ``dict.clear(mapping)`` empties it and ``mapping.__init__({...})`` refills it, both
past overridden ``clear`` and ``__setitem__``. Witnessed on a scratch ledger - a phantom
``ETH-USD`` binding inserted into cached history that the bytes on disk never had. So this
implements ``collections.abc.Mapping`` instead and owns storage those entry points cannot
address, and freezes the values on the way in rather than trusting what a caller passed.

**The boundary, stated.** This stops the ordinary public API: constructors, the mapping
methods, and the ``dict`` C API. It does not stop deliberate reflection - ``object.__setattr__``
on the instance, writing ``__dict__`` directly, or reaching into the module - and is not meant
to: the line here is between an ordinary caller mistake and someone who has decided to forge
history in-process, and only the first is what a shared snapshot exposes.

**What this deliberately does not restore: hashability.** ``FrozenMapping`` is a ``Mapping``,
which defines ``__eq__`` and therefore leaves ``__hash__`` unset, so a model holding one is
unhashable. That is not a regression to repair here - the field was a plain ``dict`` before any
of this and was equally unhashable, and no caller in the tree hashes a forward record. Adding a
hash to a recursively frozen mapping would be inventing a property these values never had, on
the strength of a ``frozen=True`` that never promised it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Set
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, NoReturn, TypeVar, final, override

from pydantic import AfterValidator, BaseModel, ConfigDict, SerializerFunctionWrapHandler, WrapSerializer

_Key = TypeVar("_Key")
_Value = TypeVar("_Value")

_READ_ONLY = "recorded history is read-only"


class SealedModel(BaseModel):
    """A validated value that can be read, copied and re-validated - never re-initialized.

    ``model_validate``, ``model_validate_json``, ``model_copy`` and unpickling all build a new
    instance and are untouched; only calling ``__init__`` on one that already holds its fields
    is refused, which is the operation that would otherwise replace a cached record's contents
    under everyone holding it.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    def __init__(self, **data: Any) -> None:
        if self.__dict__:
            raise TypeError(_READ_ONLY)
        super().__init__(**data)


@final
class FrozenMapping(Mapping[_Key, _Value]):
    """A mapping with no way in: no ``dict`` inheritance, no reachable backing store."""

    __slots__ = ("_entries",)

    def __init__(self, entries: Mapping[_Key, _Value] | None = None) -> None:
        # Re-running ``__init__`` on a built instance is the ``dict``-subclass hole in mapping
        # clothing, so it is refused rather than allowed to replace the entries.
        if hasattr(self, "_entries"):
            raise TypeError(_READ_ONLY)
        frozen = {key: freeze(value) for key, value in (entries or {}).items()}
        object.__setattr__(self, "_entries", MappingProxyType(frozen))

    @property
    def _view(self) -> Mapping[_Key, _Value]:
        entries: Mapping[_Key, _Value] = object.__getattribute__(self, "_entries")
        return entries

    @override
    def __getitem__(self, key: _Key) -> _Value:
        return self._view[key]

    @override
    def __iter__(self) -> Iterator[_Key]:
        return iter(self._view)

    @override
    def __len__(self) -> int:
        return len(self._view)

    @override
    def __repr__(self) -> str:
        return f"FrozenMapping({dict(self._view)!r})"

    def __setattr__(self, name: str, value: object) -> NoReturn:
        del name, value
        raise TypeError(_READ_ONLY)

    def __delattr__(self, name: str) -> NoReturn:
        del name
        raise TypeError(_READ_ONLY)

    def __reduce__(self) -> tuple[type[FrozenMapping[_Key, _Value]], tuple[dict[_Key, _Value]]]:
        return (FrozenMapping, (dict(self._view),))

    def _refuse(self, *_args: object, **_kwargs: object) -> NoReturn:
        raise TypeError(_READ_ONLY)

    # Named so an ordinary ``clear()``/``update()``/``d[k] = v`` says what it means rather than
    # reporting a missing attribute. The protection is the storage, not these.
    __setitem__ = _refuse
    __delitem__ = _refuse
    __ior__ = _refuse
    clear = _refuse
    pop = _refuse
    popitem = _refuse
    setdefault = _refuse
    update = _refuse


def freeze(value: Any) -> Any:
    """The same value with every mutable container in it replaced by an immutable one.

    Depth matters: freezing only the outer mapping leaves whatever a caller handed over
    reachable and editable one level down, which is the same hole with an extra step.
    """
    if isinstance(value, FrozenMapping):
        return value
    if isinstance(value, Mapping):
        return FrozenMapping(value)
    if isinstance(value, (str, bytes, bytearray)):
        return value
    if isinstance(value, Set):
        return frozenset(freeze(item) for item in value)
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


def _freeze_field(value: Mapping[_Key, _Value]) -> FrozenMapping[_Key, _Value]:
    return FrozenMapping(value)


def _detached(value: Mapping[_Key, _Value], handler: SerializerFunctionWrapHandler) -> Any:
    """Serialize through the field's own schema, over a copy - never the cached container."""
    return handler(dict(value))


Frozen = Annotated[dict[_Key, _Value], AfterValidator(_freeze_field), WrapSerializer(_detached)]
"""Annotate a model's ``dict`` field with this to make the recorded mapping immutable."""


__all__ = ("Frozen", "FrozenMapping", "SealedModel", "freeze")
