"""Native cann-ops-transformer-custom API; no invented C++ registration required."""

from pathlib import Path
import importlib


def unsupported_reason(case):
    if any(p < 0 or p + n > 2**31 - 1 for p, n in zip(case["past"], case["lengths"])):
        return "native start_pos is int32; huge int64 history is TileLang-only, never truncated"
    if case.get("native_cache_mode") == "ring":
        slots = case["c"] * case["r"]
        if max(128, ((slots + max(case["lengths"]) + 127) // 128) * 128) > 1024:
            return "forced ring exceeds native block_size<=1024; use linear/auto"
    return None


def cache_layout(case):
    slots = case["c"] * case["r"]
    ring_size = max(128, ((slots + max(case["lengths"]) + 127) // 128) * 128)
    if ring_size <= 1024 and case.get("native_cache_mode", "auto") != "linear":
        return {"mode": 2, "block_size": ring_size, "blocks": case["N"], "pages": 1}
    # The inspected arch35 host limits block_size to 1024. Use valid paged linear
    # mode for longer prefill instead of passing an unsupported oversized ring.
    pages = max(1, (max(p + n for p, n in zip(case["past"], case["lengths"])) + 127) // 128)
    return {
        "mode": 1,
        "block_size": 128,
        "blocks": 1 + case["N"] * pages,
        "pages": pages,
    }


def location(layout, seq, pos):
    block = seq if layout["mode"] == 2 else 1 + seq * layout["pages"] + pos // layout["block_size"]
    return block, pos % layout["block_size"]


def block_table(torch, case):
    layout = cache_layout(case)
    if layout["mode"] == 2:
        return torch.arange(case["N"], dtype=torch.int32)
    return torch.arange(1, layout["blocks"], dtype=torch.int32).reshape(case["N"], layout["pages"])


def initial_cache(torch, case, cpu):
    width, slots = case["c"] * case["D"], case["c"] * case["r"]
    layout = cache_layout(case)
    cache = torch.zeros(layout["blocks"], layout["block_size"], 2 * width, dtype=torch.float32)
    cache[:, :, width:] = -float("inf")
    for seq, past in enumerate(case["past"]):
        for pos in range(max(0, past - slots), past):
            block, row = location(layout, seq, pos)
            cache[block, row, :width] = cpu["kv_state"][seq, pos % slots]
            cache[block, row, width:] = cpu["score_state"][seq, pos % slots]
    return cache


def expected_cache(torch, case, initial, golden, cpu=None):
    cache = initial.clone()
    width, slots = case["c"] * case["D"], case["c"] * case["r"]
    layout = cache_layout(case)
    written = torch.zeros(cache.shape[:2], dtype=torch.bool)
    if layout["mode"] == 1:
        # Auxiliary validation of the full linear cache uses the same FP32 no-bias
        # F.linear equation as official Compressor; pooling golden remains official.
        if cpu is None:
            raise ValueError("linear-cache verification requires CPU input tensors")
        kv = torch.nn.functional.linear(cpu["x"].float(), cpu["w_kv"].float())
        score = torch.nn.functional.linear(cpu["x"].float(), cpu["w_score"].float())
    offset = 0
    for seq, (past, length) in enumerate(zip(case["past"], case["lengths"])):
        end = past + length
        first = max(past, (end // case["r"]) * case["r"] - (case["c"] - 1) * case["r"], 0) if layout["mode"] == 2 else past
        for pos in range(first, end):
            block, row = location(layout, seq, pos)
            if layout["mode"] == 2:
                cache[block, row, :width] = golden["kv_state_out"][seq, pos % slots]
                cache[block, row, width:] = golden["score_state_out"][seq, pos % slots]
            else:
                token = offset + pos - past
                cache[block, row, :width] = kv[token]
                cache[block, row, width:] = score[token] + cpu["ape"][pos % case["r"]]
            written[block, row] = True
        offset += length
    return cache, written


def check(torch, case, actual, golden, initial, atol, rtol, cpu=None):
    out, cache = actual["compressed"], actual["state_cache"]
    valid = int(golden["out_cu_seqlens"][-1])
    if out.dtype != torch.bfloat16 or out.ndim != 2 or out.shape[0] < valid or out.shape[1] != case["D"]:
        raise AssertionError("native wheel must return BF16 [capacity,D] compressed")
    a, e = out[:valid].float(), golden["compressed"][:valid]
    difference = (a - e).abs()
    allowed = atol + rtol * e.abs()
    if not torch.all(torch.isfinite(a) & (difference <= allowed)):
        raise AssertionError("native BF16 compressed exceeded separately declared diagnostic tolerance")
    wanted, written = expected_cache(torch, case, initial, golden, cpu)
    if cache.shape != wanted.shape or cache.dtype != torch.float32:
        raise AssertionError("native cache shape/dtype mismatch")
    if not torch.equal(cache[~written].view(torch.int32), initial[~written].view(torch.int32)):
        raise AssertionError("native cache modified an unwritten row")
    aa, ee = cache[written], wanted[written]
    ok = (torch.isfinite(aa) & torch.isfinite(ee) & ((aa - ee).abs() <= 1e-3 + 1e-3 * ee.abs())) | ((aa == ee) & ~torch.isnan(aa))
    if not torch.all(ok):
        raise AssertionError("updated native FP32 cache exceeded atol=rtol=1e-3")
    return {
        "status": "passed",
        "validation_contract": "native_wheel_BF16_compressed_and_retained_FP32_cache",
        "same_fp32_five_output_contract": False,
        "valid_rows_from_golden_not_native_output": valid,
        "compressed_atol": atol,
        "compressed_rtol": rtol,
        "compressed_max_abs_error": float(difference.max()) if difference.numel() else 0.0,
        "compressed_elements_outside_original_fp32_tolerance": int((difference > 1e-3 + 1e-3 * e.abs()).sum()),
        "updated_cache_rows": int(written.sum()),
        "cache_atol": 1e-3,
        "cache_rtol": 1e-3,
        "unwritten_cache_rows_bitwise": True,
        "metadata_validation": "not returned by native API; not synthesized as measured outputs",
    }


def schema_kwargs(schema, values):
    """Bind semantic values to actual registered argument names, never positional order."""
    aliases = {
        "x": "x",
        "wkv": "wkv",
        "wgate": "wgate",
        "wscore": "wgate",
        "statecache": "state_cache",
        "ape": "ape",
        "cmpratio": "cmp_ratio",
        "compressratio": "cmp_ratio",
        "compressionratio": "cmp_ratio",
        "stateblocktable": "state_block_table",
        "stateblocktab": "state_block_table",
        "cuseqlens": "cu_seqlens",
        "seqused": "seqused",
        "startpos": "start_pos",
        "coff": "coff",
        "cachemode": "cache_mode",
        "gradenabled": "grad_enabled",
    }
    bound, required = (
        {},
        {
            "x",
            "wkv",
            "wgate",
            "state_cache",
            "ape",
            "cmp_ratio",
            "state_block_table",
            "cu_seqlens",
            "start_pos",
            "coff",
            "cache_mode",
        },
    )
    seen = set()
    for arg in schema.arguments:
        normalized = arg.name.replace("_", "").lower()
        key = aliases.get(normalized)
        if key is None:
            if arg.has_default_value():
                continue
            raise RuntimeError(f"Unsupported required wheel argument {arg.name}: {arg.type}; schema={schema}")
        if key in seen:
            raise RuntimeError(f"Ambiguous wheel schema: multiple arguments map to {key}; schema={schema}")
        seen.add(key)
        value = values[key]
        kind = str(arg.type)
        if ("Tensor" in kind and isinstance(value, (int, bool))) or (
            kind in ("int", "bool") and value is not None and not isinstance(value, (int, bool))
        ):
            raise TypeError(f"Wheel schema type mismatch for {arg.name}: {kind}; semantic key={key}")
        bound[arg.name] = value
    missing = required - seen
    if missing:
        raise RuntimeError(f"Wheel schema cannot express required input semantics {sorted(missing)}: {schema}")
    return bound


def select_operator(torch, qualified_name):
    namespace, name = qualified_name.split("::")
    ops = getattr(torch.ops, namespace)
    requested = getattr(ops, name)
    public_schema = str(requested.default._schema)
    # The public Python wrapper may forward positional arguments into a differently
    # ordered registered _compressor_forward. Bind the actual inner op directly.
    if name == "compressor" and hasattr(ops, "_compressor_forward"):
        return (
            ops._compressor_forward,
            namespace + "::_compressor_forward",
            public_schema,
        )
    return requested, qualified_name, public_schema


def build(torch, args, case, inputs, cpu):
    # Package import name is suffixed for a custom wheel; torch.ops namespace is unchanged.
    package = importlib.import_module(args.ascendc_module)
    importlib.import_module(args.ascendc_module + ".ops.attention.compressor")
    op, selected_name, requested_schema = select_operator(torch, args.ascendc_op)
    host_cache = initial_cache(torch, case, cpu)
    cache = host_cache.to(inputs["x"].device)
    table = block_table(torch, case).to(inputs["x"].device)
    start = inputs["processed_lens"].to(torch.int32)
    layout = cache_layout(case)
    latest = {}

    kwargs = schema_kwargs(
        op.default._schema,
        {
            "x": inputs["x"],
            "wkv": inputs["w_kv"],
            "wgate": inputs["w_score"],
            "state_cache": cache,
            "ape": inputs["ape"],
            "cmp_ratio": case["r"],
            "state_block_table": table,
            "cu_seqlens": inputs["cu_seqlens"],
            "seqused": None,
            "start_pos": start,
            "coff": case["c"],
            "cache_mode": layout["mode"],
            "grad_enabled": False,
        },
    )

    def run():
        result = op(**kwargs)
        if isinstance(result, (tuple, list)):
            if not result:
                raise RuntimeError("wheel compressor returned an empty tuple")
            result = result[0]
        latest["compressed"] = result

    def snapshot():
        return {
            "compressed": latest["compressed"].detach().cpu(),
            "state_cache": cache.cpu(),
        }

    setup = {
        "requested_operator": args.ascendc_op,
        "requested_schema": requested_schema,
        "operator": selected_name,
        "calling_convention": "schema-bound keyword-only; no positional forwarding",
        "bound_arguments": {
            key: {
                "type": type(value).__name__,
                "dtype": str(value.dtype) if hasattr(value, "dtype") else None,
                "shape": list(value.shape) if hasattr(value, "shape") else None,
                "value": value if isinstance(value, (int, bool)) else None,
            }
            for key, value in kwargs.items()
        },
        "schema": str(op.default._schema),
        "package": args.ascendc_module,
        "package_path": str(Path(package.__file__).resolve()),
        "cache_mode": layout["mode"],
        "cache_layout": layout,
        "cache_shape": list(cache.shape),
        "cache_bytes": cache.numel() * 4,
        "output_dtype": "bfloat16",
        "allocates_output_inside_native_api": True,
        "same_contract_as_tilelang": False,
        "repeat_policy": "same past/input; disjoint historical read/new write cache addresses; history preserved and accuracy rechecked",
        "not_returned": [
            "out_cu_seqlens",
            "processed_lens_out",
            "separate complete ring state outputs",
        ],
    }
    return run, snapshot, setup, host_cache


def benchmark(torch, args, case, inputs, cpu, golden, folder):
    from examples.ascend.compressor.testing import event_samples, persistent_profile, save_json

    reason = unsupported_reason(case)
    if reason:
        result = {
            "status": "skipped_unsupported",
            "reason": reason,
            "same_contract_as_tilelang": False,
        }
        save_json(folder / "result.json", result)
        return result
    run, snapshot, setup, initial = build(torch, args, case, inputs, cpu)
    torch.save(
        {
            "state_cache": initial,
            "state_block_table": block_table(torch, case),
            "start_pos": cpu["processed_lens"].to(torch.int32),
        },
        folder / "native_inputs.pt",
    )
    save_json(folder / "setup.json", setup)
    run()
    torch.npu.synchronize()
    first = snapshot()
    torch.save(first, folder / "outputs.pt")
    save_json(folder / "result.json", {"setup": setup, "accuracy": {"status": "pending"}})
    info = {
        "setup": setup,
        "accuracy": check(
            torch,
            case,
            first,
            golden,
            initial,
            args.ascendc_atol,
            args.ascendc_rtol,
            cpu=cpu,
        ),
        "performance_comparison": "native API diagnostic only: BF16/in-place/cache/allocation boundary differs from TileLang",
    }
    save_json(folder / "result.json", info)
    for _ in range(args.warmup):
        run()
    torch.npu.synchronize()
    info["event"] = event_samples(torch, run, args.samples, args.repeat)
    save_json(folder / "result.json", info)
    if args.do_bench:
        from tilelang.profiler import do_bench
        import inspect

        kwargs = {"backend": "msprof", "warmup": 0, "rep": 1}
        for key, value in (("_n_warmup", 1), ("_n_repeat", args.profile_repeat)):
            if key in inspect.signature(do_bench).parameters:
                kwargs[key] = value
        info["do_bench_msprof"] = {
            "returned_ms": float(do_bench(run, **kwargs)),
            "kwargs": kwargs,
            "diagnostic_only": True,
        }
        save_json(folder / "result.json", info)
    if not args.no_profile:
        info["profile"] = persistent_profile(torch, run, folder / "profiler", args.profile_repeat, args.metrics)
    torch.npu.synchronize()
    after = snapshot()
    torch.save(after, folder / "outputs_after_timing.pt")
    info["post_timing_accuracy"] = check(
        torch,
        case,
        after,
        golden,
        initial,
        args.ascendc_atol,
        args.ascendc_rtol,
        cpu=cpu,
    )
    # Both accuracy checks also require every historical/unwritten cache row bitwise unchanged.
    # Floating outputs may vary within their declared tolerance; bitwise output determinism is not required.
    info["repeat_state_safety"] = "passed_unchanged_history_and_two_accuracy_checks"
    for key, value in inputs.items():
        if not torch.equal(value.cpu().view(torch.uint8), cpu[key].view(torch.uint8)):
            raise AssertionError(f"native wheel modified shared read-only source: {key}")
    save_json(folder / "result.json", info)
    return info
