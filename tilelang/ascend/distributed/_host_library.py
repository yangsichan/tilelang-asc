"""Resolve the SDK-linked Host adapter built once with TileLang."""

from pathlib import Path

from tilelang.libinfo import find_lib_path


def host_library_path(override=None):
    if override is not None:
        return str(Path(override).resolve(strict=True))
    try:
        return find_lib_path("tilelang_ascend_distributed_host")
    except RuntimeError as exc:
        raise RuntimeError(
            "TileLang was built without the Ascend distributed Host adapter. "
            "Source the matching CANN set_env.sh and rebuild TileLang with "
            "-DTILELANG_ASCEND_DISTRIBUTED_HOST=ON."
        ) from exc
