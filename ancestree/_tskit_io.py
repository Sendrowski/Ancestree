"""Read and write tree sequences as plain tskit ``.trees`` files or
tszip-compressed ``.tsz`` files.

A path ending in ``.tsz`` is read and written with tszip, the ``zarr`` extra,
and any other path with tskit.
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import tskit

if TYPE_CHECKING:
    from types import ModuleType

#: Suffix of a tszip-compressed tree sequence.
TSZ_SUFFIX: str = ".tsz"


def _tszip(path: str) -> "ModuleType | None":
    """Import ``tszip`` when ``path`` ends in ``.tsz``.

    :param path: File path.
    :return: The module, or ``None`` for any other path.
    :raises ImportError: If ``path`` ends in ``.tsz`` and tszip is not
        installed.
    """
    if not path.lower().endswith(TSZ_SUFFIX):
        return None
    try:
        import tszip
    except ImportError as e:
        raise ImportError(
            f"{path} is a tszip-compressed tree sequence, which requires "
            "tszip; install it with `pip install \"ancestree-popgen[zarr]\"`."
        ) from e
    return tszip


def load_tree_sequence(path: "str | os.PathLike") -> tskit.TreeSequence:
    """Load a tree sequence from a ``.trees`` or ``.tsz`` file.

    :param path: File path.
    :return: The tree sequence.
    :raises ImportError: If ``path`` ends in ``.tsz`` and tszip is not
        installed.
    """
    path = os.fspath(path)
    tszip = _tszip(path)
    return tszip.load(path) if tszip else tskit.load(path)


def dump_tree_sequence(ts: tskit.TreeSequence,
                       path: "str | os.PathLike") -> None:
    """Write a tree sequence, tszip-compressed when ``path`` ends in ``.tsz``
    and as a plain tskit file otherwise.

    :param ts: The tree sequence.
    :param path: Destination file path.
    :raises ImportError: If ``path`` ends in ``.tsz`` and tszip is not
        installed.
    """
    path = os.fspath(path)
    tszip = _tszip(path)
    if tszip:
        tszip.compress(ts, path)
    else:
        ts.dump(path)
