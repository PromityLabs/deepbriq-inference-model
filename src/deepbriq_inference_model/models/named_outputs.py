"""The result type of a call with several outputs, readable by position and by output name.

Used by ``ModelEnsemble`` and ``TritonModel``. Callers often unpack the results by position
(``boxes, scores = model(images)``); a tuple that also knows the output names keeps that working and lets new
code write ``model(images)["boxes"]``.
"""

from collections.abc import Sequence
from typing import Any


class NamedOutputs(tuple):
    """A tuple of outputs (each one a list with one array per item) that can also be indexed by output name.

    Positional indexing, slicing and unpacking behave as for any tuple. Indexing with a string returns the
    output of that name.

    Attributes:
        names: The output names, in the order of the items.
    """

    names: tuple[str, ...]

    def __new__(cls, outputs: Sequence[Any], names: Sequence[str]) -> "NamedOutputs":
        """Create the tuple.

        Args:
            outputs: One entry per output.
            names: One distinct name per output, in the same order.

        Returns:
            The new ``NamedOutputs``, holding ``outputs`` and remembering ``names``.

        Raises:
            ValueError: When the numbers of outputs and names differ, or a name appears twice.
        """
        if len(outputs) != len(names):
            raise ValueError(
                f"got {len(outputs)} outputs for {len(names)} names {list(names)}"
            )
        if len(set(names)) != len(names):
            raise ValueError(f"the output names are not distinct: {list(names)}")
        self = super().__new__(cls, outputs)
        self.names = tuple(names)
        return self

    def __getnewargs__(self) -> tuple[tuple[Any, ...], tuple[str, ...]]:
        """Give the arguments that ``__new__`` needs to rebuild the object, so that ``copy`` and ``pickle`` work.

        Returns:
            The outputs and the names.
        """
        return tuple(self), self.names

    def __getitem__(self, key: Any) -> Any:
        """Return an output by position (an ``int`` or a slice) or by name (a ``str``).

        Args:
            key: An index, a slice, or the name of an output.

        Returns:
            The output (or the tuple of outputs for a slice).

        Raises:
            KeyError: When the name is not one of ``names``; the message lists the names.
        """
        if isinstance(key, str):
            if key not in self.names:
                raise KeyError(
                    f"no output named {key!r}; the outputs are {list(self.names)}"
                )
            return super().__getitem__(self.names.index(key))
        return super().__getitem__(key)


def pack_outputs(outputs: Sequence[Any], names: Sequence[str]) -> Any:
    """Shape the outputs of a call the way every backend returns them.

    Args:
        outputs: One entry per output (a list with one array per item).
        names: The output names, in the same order.

    Returns:
        The single entry when there is one output (it has no companion to be told apart from, so it stays a
        plain list), otherwise ``NamedOutputs``.
    """
    if len(outputs) == 1:
        return outputs[0]
    return NamedOutputs(outputs, names)
