"""Warnings raised by :py:mod:`anu_ctlab_io`."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from anu_ctlab_io._dataset import Dataset

__all__ = [
    "TransformNotRepresentableWarning",
    "merge_extra_attrs",
    "warn_if_affine_discarded",
]

_PACKAGE_DIR = str(Path(__file__).parent)


class TransformNotRepresentableWarning(UserWarning):
    """A :any:`Dataset.affine` was discarded because the target format cannot store one.

    Of the formats this library writes, only OME-Zarr 0.6 has somewhere to put it. This is a
    warning rather than an error because converting a registered dataset to NetCDF for a tool
    that predates the transform is a legitimate thing to want, but it does move the data
    relative to what the source described, which should not pass silently.
    """


def warn_if_affine_discarded(dataset: Dataset, format_description: str) -> None:
    """Warn that ``dataset``'s affine will not be written.

    :param dataset: The :any:`Dataset` being written.
    :param format_description: Human-readable name of the target format, used in the message.
    """
    if dataset.affine is None:
        return
    warnings.warn(
        f"{format_description} cannot store a coordinate transform, so this Dataset's affine "
        f"will be discarded. Write OME-Zarr 0.6 to preserve it.",
        TransformNotRepresentableWarning,
        # Points at the first caller outside this package, through writers and Dataset.to_path.
        stacklevel=2,
        skip_file_prefixes=(_PACKAGE_DIR,),
    )


def merge_extra_attrs(
    extra_attrs: Mapping[str, Any] | None, unknown_kwargs: dict[str, Any]
) -> dict[str, Any]:
    """Merge a writer's ``extra_attrs`` with the keyword arguments it does not know.

    Writers used to write every unknown keyword argument as an attribute, so a misspelt option
    became metadata instead of an error.
    """
    # TODO: 2.0.0 Make unknown writer options an error, then delete _format._ZARR_ONLY_KWARGS.
    if unknown_kwargs:
        warnings.warn(
            f"Writing {sorted(unknown_kwargs)} as attributes, as they are not options of "
            f"this writer. Passing attributes as keyword arguments is deprecated; pass them "
            f"in `extra_attrs` instead.",
            DeprecationWarning,
            stacklevel=2,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
    return {**unknown_kwargs, **(extra_attrs or {})}
