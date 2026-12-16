"""Query actual Cube resources; no fixed 28/32-core device assumption."""


def cube_core_count(device=None, limit=None):
    import torch
    import torch_npu  # noqa: F401

    if device is None:
        index = None
    elif isinstance(device, str):
        index = torch.device(device).index
    else:
        index = getattr(device, "index", device)
    if index is None:
        index = torch.npu.current_device()
    available = int(torch.npu.get_device_properties(index).cube_core_num)
    if available < 1:
        raise RuntimeError(f"invalid cube_core_num={available}")
    if limit is not None and not 1 <= int(limit) <= available:
        raise ValueError(f"--blocks must be in [1,{available}], got {limit}")
    return available, available if limit is None else int(limit)
