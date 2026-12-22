"""Helpers shared by the Hugging Face Hub entry points of dlomix.

Kept free of dlomix-internal imports: ``pipelines`` imports ``models``, and both use
these, so neither may hold them.
"""

from typing import Optional

_WILDCARDS = "*?[]"


def validated_subfolder(subfolder: Optional[str]) -> Optional[str]:
    """``subfolder`` as a folder of a Hub repository, or None; a trailing ``/`` is dropped.

    A relative POSIX path: no leading ``/``, no backslashes, no ``.`` or ``..`` and no
    empty segments. Wildcards are refused too, because the folder name becomes a
    download pattern (``"<subfolder>/*"``), in which ``a*`` would also select ``ab/``.
    """
    if subfolder is None:
        return None
    if not isinstance(subfolder, str):
        raise TypeError(
            f"subfolder must be a str or None, got {type(subfolder).__name__}."
        )
    folder = subfolder.rstrip("/")
    if (
        not folder
        or folder.startswith("/")
        or "\\" in folder
        or any(character in folder for character in _WILDCARDS)
        or any(part in ("", ".", "..") for part in folder.split("/"))
    ):
        raise ValueError(
            "subfolder must be a relative folder of the repository, such as "
            "'models/rt', without '..', a leading '/', backslashes or wildcards; "
            f"got {subfolder!r}."
        )
    return folder
