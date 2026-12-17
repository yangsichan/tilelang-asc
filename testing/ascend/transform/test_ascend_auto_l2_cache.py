"""AutoL2Cache: reuse analysis, policy decision and mode injection.

The pass has three stages and this file tests them separately:

* the reuse analysis, through ``AutoL2CacheReport``, which analyzes a module
  and returns every site with its region, footprint, reuse verdict, evidence
  and conclusions;
* the policy, through ``L2DecideCachePolicy``, which decides one site from
  plain integers and therefore needs no IR;
* the injection, through ``AutoL2Cache``, which must record the selected mode
  in the annotation lowering already reads and must leave everything else
  alone.
"""

import json

import pytest
from tilelang import tvm, transform as tl_transform
from tilelang.ascend import transform
from tvm import tirx
from testing.ascend._ir import calls, copy, kernel, seq

ARCH = "dav-3510"
USER_KEY = "l2_cache_ctrl"
REASON_KEY = "l2_cache_policy_reason"
# A 256-byte L2 makes cache-pressure cases cheap to construct.
SMALL_L2 = 256
VERBOSE = "tl.auto_l2_cache_verbose"

# Ordinals of the C++ enums the policy FFI takes.
OPERATION = {"load": 0, "store": 1, "atomic": 2, "other": 3}
PATH = {"gm_to_ub": 0, "ub_to_gm": 1, "gm_to_l1": 2, "l0c_to_gm": 3, "unknown": 4}
REUSE = {"reuse": 0, "no_reuse": 1, "unknown": 2}
EVIDENCE = {"proven": 0, "likely": 1, "unknown": 2}
SCOPE = {"same_site": 1, "across_sites": 2, "across_blocks": 4}


# ---- helpers -----------------------------------------------------------------


def _run(before, arch=ARCH, **config):
    settings = {"tl.l2_cache_size_bytes": SMALL_L2}
    settings.update(config)
    with tvm.transform.PassContext(config=settings):
        return transform.AutoL2Cache(arch)(before)


def _report(mod, capacity=SMALL_L2):
    return json.loads(transform.AutoL2CacheReport(mod, ARCH, capacity))["functions"][0]["report"]


def _sites(mod, capacity=SMALL_L2):
    return _report(mod, capacity)["sites"]


def _copy_calls(ir):
    return calls(ir, "tl.tileop.ascend_copy")


def _modes(ir):
    """l2_cache_ctrl of every semantic copy, in statement order."""
    return [int(call.annotations[USER_KEY]) if USER_KEY in call.annotations else None for call in _copy_calls(ir)]


def _reasons(ir):
    return [str(call.annotations[REASON_KEY]) for call in _copy_calls(ir)]


def _decide(**kwargs):
    settings = {
        "operation": OPERATION["load"],
        "path": PATH["gm_to_ub"],
        "region_resolved": True,
        "reuse": REUSE["unknown"],
        "evidence": EVIDENCE["unknown"],
        "l2_capacity_bytes": SMALL_L2,
    }
    settings.update(kwargs)
    return json.loads(transform.L2DecideCachePolicy(**settings))


def _block(var, num_blocks):
    return tirx.IterVar(tvm.ir.Range(0, num_blocks), var, tirx.IterVar.ThreadIndex, "blockIdx.x")


def _in_blocks(body, num_blocks, var=None):
    # `var or ...` would ask a TVM Expr for its truth value, which raises.
    bx = tirx.Var("bx", "int32") if var is None else var
    return tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, body), bx


def _gm(name, elements, dtype="float32"):
    return tirx.decl_buffer((elements,), dtype, name=name)


def _ub(name, elements, scope="shared.dyn", dtype="float32"):
    return tirx.decl_buffer((elements,), dtype, name=name, scope=scope)


def _loop_load(*, num_blocks=8, tile=64, loops=4, index=None, annotations=None, dst_scope="shared.dyn"):
    """One copy per block whose start depends on the loop and block variables."""
    a = _gm("A", max(num_blocks * tile * loops, tile))
    ub = _ub("ub", tile, dst_scope)
    bx, step = tirx.Var("bx", "int32"), tirx.Var("step", "int32")
    start = (step * num_blocks + bx) * tile if index is None else index(bx, step)
    body = copy(a, ub, src_indices=[start], src_shape=[tile], annotations=annotations)
    body = tirx.For(step, 0, loops, tirx.ForKind.SERIAL, body)
    body, _ = _in_blocks(body, num_blocks, bx)
    return kernel(body, buffers=[ub], params=[a])


def _pair(first, second, *, num_blocks=8, tile=64):
    """Two copies of one storage, each a (index of bx, extent) pair."""
    a = _gm("A", max(num_blocks * tile * 4, 4 * tile))
    ub1, ub2 = _ub("ub1", 2 * tile), _ub("ub2", 2 * tile)
    bx = tirx.Var("bx", "int32")
    body = tirx.SeqStmt(
        [
            copy(a, ub1, src_indices=[first[0](bx)], src_shape=[first[1]]),
            copy(a, ub2, src_indices=[second[0](bx)], src_shape=[second[1]]),
        ]
    )
    body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, body)
    return kernel(body, buffers=[ub1, ub2], params=[a])


def _pair_two_storages(*, num_blocks=8, tile=64):
    """Two copies of two different storages, each a private one-pass tile."""
    a, b = _gm("A", num_blocks * tile), _gm("B", num_blocks * tile)
    ub1, ub2 = _ub("ub1", tile), _ub("ub2", tile)
    bx = tirx.Var("bx", "int32")
    body = tirx.SeqStmt(
        [
            copy(a, ub1, src_indices=[bx * tile], src_shape=[tile]),
            copy(b, ub2, src_indices=[bx * tile], src_shape=[tile]),
        ]
    )
    body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, body)
    return kernel(body, buffers=[ub1, ub2], params=[a, b])


def _conclusion(site, kind, other_site=None):
    for conclusion in site["conclusions"]:
        if conclusion["kind"] != kind:
            continue
        if other_site is not None and conclusion["other_site"] != other_site:
            continue
        return conclusion
    raise AssertionError(f"no {kind} conclusion for other_site={other_site}")


# ---- reuse analysis ----------------------------------------------------------


def test_same_site_loop_rereads_the_same_region():
    # Four iterations, all reading A[0:64].
    site = _sites(_loop_load(index=lambda bx, step: 0, num_blocks=1, loops=4))[0]
    assert site["reuse"] == "reuse"
    assert site["evidence"] == "proven"
    assert site["reuse_scope"] & SCOPE["same_site"]
    assert _conclusion(site, "same_site")["relation"] == "identical"
    assert _conclusion(site, "same_site")["level"] == "proven"


def test_same_site_loop_reads_disjoint_regions():
    # Each iteration reads its own tile, so no iteration reads a byte twice.
    site = _sites(_loop_load(num_blocks=1, loops=4))[0]
    assert _conclusion(site, "same_site")["relation"] == "disjoint"
    assert _conclusion(site, "same_site")["level"] == "proven"
    assert site["reuse"] == "no_reuse"
    assert site["evidence"] == "proven"
    assert site["reuse_scope"] == 0


def test_same_site_loop_without_a_provable_trip_count_is_likely():
    # The region does not depend on the loop, but its extent is unknown.
    a = _gm("A", 256)
    ub = _ub("ub", 64)
    step, extent = tirx.Var("step", "int32"), tirx.Var("extent", "int32")
    body = copy(a, ub, src_indices=[0], src_shape=[64])
    body = tirx.For(step, 0, extent, tirx.ForKind.SERIAL, body)
    body, _ = _in_blocks(body, 1)
    site = _sites(kernel(body, buffers=[ub], params=[a, extent]))[0]
    assert _conclusion(site, "same_site")["relation"] == "identical"
    assert _conclusion(site, "same_site")["level"] == "likely"
    assert site["reuse"] == "reuse"
    assert site["evidence"] == "likely"


def test_across_sites_identical_regions():
    mod = _pair((lambda bx: bx * 128, 64), (lambda bx: bx * 128, 64))
    first, second = _sites(mod)
    for site in (first, second):
        assert _conclusion(site, "across_site", other_site=1 - site["order"])["relation"] == "identical"
        assert site["reuse"] == "reuse"
        assert site["reuse_scope"] & SCOPE["across_sites"]


def test_across_sites_partially_overlapping_regions():
    mod = _pair((lambda bx: bx * 128, 64), (lambda bx: bx * 128 + 32, 64))
    first = _sites(mod)[0]
    conclusion = _conclusion(first, "across_site", other_site=1)
    assert conclusion["relation"] == "overlaps"
    assert conclusion["level"] == "proven"
    assert first["reuse"] == "reuse"


def test_across_sites_containing_regions():
    mod = _pair((lambda bx: bx * 256, 128), (lambda bx: bx * 256 + 32, 64))
    first = _sites(mod)[0]
    conclusion = _conclusion(first, "across_site", other_site=1)
    assert conclusion["relation"] == "contains"
    assert conclusion["level"] == "proven"
    assert first["reuse"] == "reuse"


def test_across_sites_proven_disjoint_regions():
    # [bx*128, bx*128+64) and [bx*128+64, bx*128+128) never share an element,
    # for any pair of blocks.
    mod = _pair((lambda bx: bx * 128, 64), (lambda bx: bx * 128 + 64, 64))
    first = _sites(mod)[0]
    conclusion = _conclusion(first, "across_site", other_site=1)
    assert conclusion["relation"] == "disjoint"
    assert conclusion["level"] == "proven"
    assert first["reuse"] == "no_reuse"


def test_different_storage_has_no_cross_site_conclusion():
    mod = _pair_two_storages()
    first = _sites(mod)[0]
    assert all(conclusion["kind"] != "across_site" for conclusion in first["conclusions"])
    assert first["reuse"] == "no_reuse"


def test_unresolved_dynamic_index_is_unknown_not_no_reuse():
    # The index reads a scalar cell that was never stored.
    a = _gm("A", 512)
    ub = _ub("ub", 64)
    cell = tirx.decl_buffer((1,), "int32", name="m", scope="local.var")
    body = copy(a, ub, src_indices=[cell[0]], src_shape=[64])
    body, _ = _in_blocks(body, 8)
    site = _sites(kernel(body, buffers=[ub, cell], params=[a]))[0]
    assert site["region_resolved"] is False
    assert site["reuse"] == "unknown"
    assert site["decision"]["mode"] is None


def test_unmodeled_gm_access_blocks_a_no_reuse_verdict():
    # A scalar GM store next to the copy is an access the analysis cannot model.
    a = _gm("A", 512)
    ub = _ub("ub", 64)
    value = tirx.Var("value", "float32")
    bx = tirx.Var("bx", "int32")
    store = tirx.BufferStore(a, value, [0])
    # The copy reads a private tile, so only the unmodelled store can block it.
    load = copy(a, ub, src_indices=[bx * 64], src_shape=[64])
    body, _ = _in_blocks(tirx.SeqStmt([store, load]), 8, bx)
    sites = _sites(kernel(body, buffers=[ub], params=[a, value]))
    dma = [site for site in sites if site["path"] == "gm_to_ub"][0]
    assert dma["reuse"] == "unknown"
    assert dma["decision"]["mode"] is None
    assert any(site["path"] == "unknown" for site in sites)


def test_unrelated_unknown_site_does_not_pollute_a_proven_stream():
    # The first site reads an index that cannot be resolved, so it is unknown.
    # It lives on another storage, so the second site's proof is untouched.
    a, b = _gm("A", 512), _gm("B", 512)
    ub_a, ub_b = _ub("ua", 64), _ub("ub", 64)
    cell = tirx.decl_buffer((1,), "int32", name="m", scope="local.var")
    bx = tirx.Var("bx", "int32")
    unresolved = copy(a, ub_a, src_indices=[cell[0]], src_shape=[64])
    stream = copy(b, ub_b, src_indices=[bx * 64], src_shape=[64])
    body, _ = _in_blocks(tirx.SeqStmt([unresolved, stream]), 8, bx)
    sites = _sites(kernel(body, buffers=[ub_a, ub_b, cell], params=[a, b]))
    assert sites[0]["reuse"] == "unknown"
    assert sites[0]["decision"]["mode"] is None
    assert sites[1]["reuse"] == "no_reuse"
    assert sites[1]["decision"]["mode"] == 4


def test_blocks_sharing_one_read_is_proven_reuse():
    site = _sites(_loop_load(index=lambda bx, step: 0, num_blocks=8, loops=1))[0]
    conclusion = _conclusion(site, "across_block")
    assert conclusion["relation"] == "identical"
    assert conclusion["level"] == "proven"
    assert site["reuse"] == "reuse"
    assert site["reuse_scope"] & SCOPE["across_blocks"]


def test_blocks_reading_disjoint_tiles_do_not_share():
    site = _sites(_loop_load(index=lambda bx, step: bx * 64, num_blocks=8, loops=1))[0]
    conclusion = _conclusion(site, "across_block")
    assert conclusion["relation"] == "disjoint"
    assert conclusion["level"] == "proven"
    assert site["reuse"] == "no_reuse"


def test_blocks_that_may_share_are_unknown():
    # bx % 2 makes blocks 0 and 2 read the same tile.
    site = _sites(_loop_load(index=lambda bx, step: (bx % 2) * 64, num_blocks=8, loops=1))[0]
    conclusion = _conclusion(site, "across_block")
    assert conclusion["relation"] == "unknown"
    assert site["reuse"] == "unknown"
    assert site["decision"]["mode"] is None


def test_unknown_is_never_reported_as_no_reuse():
    # Every site that reaches an undecided scope must stay unknown. The loop
    # runs once, so no same-site reuse hides the undecided block relation.
    mod = _loop_load(index=lambda bx, step: (bx % 2) * 64, num_blocks=8, loops=1)
    for site in _sites(mod):
        if _conclusion(site, "across_block")["relation"] == "unknown":
            assert site["reuse"] == "unknown"
            assert site["decision"]["mode"] is None


def test_sub_byte_elements_cannot_claim_byte_wise_disjointness():
    a = _gm("A", 512, dtype="float4_e2m1fn")
    ub = _ub("ub", 64, dtype="float4_e2m1fn")
    bx = tirx.Var("bx", "int32")
    load = copy(a, ub, src_indices=[bx * 64], src_shape=[64])
    body, _ = _in_blocks(load, 8, bx)
    site = _sites(kernel(body, buffers=[ub], params=[a]))[0]
    assert site["reuse"] == "unknown"
    assert any("sub-byte" in conclusion["detail"] for conclusion in site["conclusions"])


# ---- policy ------------------------------------------------------------------


def test_policy_keeps_an_explicit_hint():
    decision = _decide(has_explicit_hint=True, explicit_mode=2, reuse=REUSE["no_reuse"])
    assert decision["source"] == "explicit"
    assert decision["reason"] == "explicit_hint_preserved"
    assert decision["mode"] is None


def test_policy_retains_proven_reuse_under_pressure():
    decision = _decide(
        reuse=REUSE["reuse"],
        evidence=EVIDENCE["proven"],
        retention_interval_bytes=1 << 20,
    )
    assert decision["source"] == "auto"
    assert decision["reason"] == "reuse_detected"
    assert decision["mode"] == 1


def test_policy_bypasses_a_proven_one_pass_load():
    decision = _decide(reuse=REUSE["no_reuse"], evidence=EVIDENCE["proven"])
    assert decision["source"] == "auto"
    assert decision["reason"] == "proven_streaming"
    assert decision["mode"] == 4


def test_policy_keeps_likely_reuse_at_the_default():
    decision = _decide(
        reuse=REUSE["reuse"],
        evidence=EVIDENCE["likely"],
        retention_interval_bytes=1 << 20,
    )
    assert decision["mode"] is None
    assert decision["reason"] == "insufficient_evidence"


def test_policy_reports_one_reason_for_an_unknown_verdict():
    # The analysis never produces structural streaming evidence, so an unknown
    # verdict has one reason whatever the evidence says.
    for evidence in ("likely", "unknown"):
        decision = _decide(reuse=REUSE["unknown"], evidence=EVIDENCE[evidence])
        assert decision["mode"] is None
        assert decision["reason"] == "unknown_reuse"


def test_policy_keeps_unknown_reuse_at_the_default():
    decision = _decide(reuse=REUSE["unknown"], evidence=EVIDENCE["unknown"])
    assert decision["mode"] is None
    assert decision["reason"] == "unknown_reuse"


def test_policy_keeps_an_unresolved_access_at_the_default():
    decision = _decide(region_resolved=False, reuse=REUSE["no_reuse"])
    assert decision["mode"] is None
    assert decision["reason"] == "unknown_access"



@pytest.mark.parametrize("operation", ["store", "atomic", "other"])
def test_policy_never_optimizes_a_non_load(operation):
    decision = _decide(operation=OPERATION[operation], reuse=REUSE["no_reuse"])
    assert decision["mode"] is None
    assert decision["reason"] == "operation_not_eligible"


@pytest.mark.parametrize("path", ["ub_to_gm", "l0c_to_gm", "unknown"])
def test_policy_never_optimizes_a_non_load_path(path):
    decision = _decide(path=PATH[path], reuse=REUSE["no_reuse"])
    assert decision["mode"] is None
    assert decision["reason"] == "unsupported_path"


def test_policy_bypasses_a_proven_one_pass_load_without_any_threshold():
    # The policy takes no footprint, pressure or working-set input at all: the
    # verdict alone decides.
    decision = _decide(reuse=REUSE["no_reuse"])
    assert decision["mode"] == 4
    assert decision["reason"] == "proven_streaming"


def test_policy_does_not_retain_below_the_interval_threshold():
    decision = _decide(
        reuse=REUSE["reuse"],
        evidence=EVIDENCE["proven"],
        retention_interval_bytes=SMALL_L2 - 1,
    )
    assert decision["mode"] is None
    assert decision["reason"] == "cache_pressure_not_met"


def test_policy_does_not_retain_without_a_provable_interval():
    decision = _decide(
        reuse=REUSE["reuse"],
        evidence=EVIDENCE["proven"],
        retention_interval_bytes=-1,
    )
    assert decision["mode"] is None
    assert decision["reason"] == "no_benefit"



def test_policy_selects_only_modes_the_path_accepts():
    for path in ("gm_to_ub", "gm_to_l1"):
        assert _decide(path=PATH[path], reuse=REUSE["no_reuse"])["mode"] == 4
        assert (
            _decide(
                path=PATH[path],
                reuse=REUSE["reuse"],
                evidence=EVIDENCE["proven"],
                retention_interval_bytes=1 << 20,
            )["mode"]
            == 1
        )


# ---- injection ---------------------------------------------------------------


def _reuse_under_pressure():
    """A -> B -> A: the same 256 bytes read twice around a 256-byte stream."""
    reused, stream = _gm("reused", 64), _gm("stream", 64)
    reuse_ub1, reuse_ub2 = _ub("reuse_ub1", 64), _ub("reuse_ub2", 64)
    stream_ub = _ub("stream_ub", 64)

    def read(dst):
        return copy(reused, dst, src_indices=[0], src_shape=[64])

    body = tirx.SeqStmt(
        [
            read(reuse_ub1),
            copy(stream, stream_ub, src_indices=[0], src_shape=[64]),
            read(reuse_ub2),
        ]
    )
    body, _ = _in_blocks(body, 1)
    return kernel(body, buffers=[reuse_ub1, reuse_ub2, stream_ub], params=[reused, stream])


def test_a_b_a_keeps_both_reads_and_bypasses_the_stream():
    after = _run(_reuse_under_pressure())
    assert _modes(after) == [1, 4, 1]


def test_one_pass_load_is_lowered_with_the_selected_mode():
    after = _run(_loop_load(num_blocks=8, tile=64, loops=1))
    assert _modes(after) == [4]
    with tvm.target.Target("ascend"):
        lowered = tl_transform.LowerAccessPtr()(transform.AscendLowerTileOp()(after))
    (call,) = calls(lowered, "tl.ascend_copy_gm_to_ubuf")
    assert int(call.args[8]) == 4


def test_gm_to_l1_load_is_lowered_with_the_selected_mode():
    after = _run(_loop_load(num_blocks=8, tile=64, loops=1, dst_scope="shared.l1"))
    assert _modes(after) == [4]


def test_small_proven_stream_is_still_bypassed():
    # 2 blocks x 4 bytes is far below any pressure threshold; a proven
    # one-pass load is bypassed regardless.
    after = _run(_loop_load(num_blocks=2, tile=1, loops=1))
    assert _modes(after) == [4]





def test_explicit_hint_is_never_overwritten():
    mod = _loop_load(num_blocks=8, tile=64, loops=1, annotations={USER_KEY: tirx.IntImm("int32", 2)})
    after = _run(mod)
    assert _modes(after) == [2]


def test_store_keeps_its_path_default():
    src, dst = _ub("ub", 64), _gm("C", 512)
    bx = tirx.Var("bx", "int32")
    body = copy(src, dst, dst_indices=[bx * 64], dst_shape=[64])
    body, _ = _in_blocks(body, 8, bx)
    after = _run(kernel(body, buffers=[src], params=[dst]))
    assert _modes(after) == [None]


def test_shared_parameter_is_never_bypassed():
    # Every block reads the same 256 bytes: a shared parameter, not a stream.
    mod = _loop_load(index=lambda bx, step: 0, num_blocks=8, loops=1)
    assert _modes(_run(mod)) == [None]
    site = _sites(mod)[0]
    assert site["reuse"] == "reuse"
    assert site["reuse_scope"] & SCOPE["across_blocks"]


def test_unknown_arch_leaves_the_module_unchanged():
    before = _loop_load(num_blocks=8, tile=64, loops=1)
    after = _run(before, arch="dav-0000")
    assert _modes(after) == [None]


def test_verbose_records_the_reason_of_every_analyzed_copy():
    after = _run(_reuse_under_pressure(), **{VERBOSE: True})
    reasons = _reasons(after)
    assert len(reasons) == 3
    assert all(reason for reason in reasons)


# ---- coverage ----------------------------------------------------------------


def test_report_counts_every_gm_access_site():
    report = _report(_pair_two_storages())
    assert report["total_gm_access_sites"] == 2
    assert report["analyzed_access_sites"] == 2
    assert report["classified_access_sites"] == 2
    assert report["eligible_access_sites"] == 2
    assert report["auto_hinted_access_sites"] == 2
    assert report["eligible_bytes"] == report["auto_hinted_bytes"]


def test_report_counts_an_unresolved_site_as_analyzed_but_not_classified():
    a = _gm("A", 512)
    ub = _ub("ub", 64)
    cell = tirx.decl_buffer((1,), "int32", name="m", scope="local.var")
    body = copy(a, ub, src_indices=[cell[0]], src_shape=[64])
    body, _ = _in_blocks(body, 8)
    report = _report(kernel(body, buffers=[ub, cell], params=[a]))
    assert report["analyzed_access_sites"] == 1
    assert report["classified_access_sites"] == 0
    assert report["auto_hinted_access_sites"] == 0


# ---- branch state ------------------------------------------------------------


def test_branch_writes_merge_into_a_select_not_a_constant():
    # s = 0; if flag > 0 { s = 1 } else { nothing }; A[s * 64] and A[0].
    # The else path leaves s at 0, so the second copy's data is read again and
    # must not be proven one-pass.
    a = _gm("A", 256)
    ub1, ub2 = _ub("ub1", 64), _ub("ub2", 64)
    cell = tirx.decl_buffer((1,), "int32", name="m", scope="local.var")
    flag = tirx.Var("flag", "int32")
    body = seq(
        tirx.BufferStore(cell, 0, [0]),
        tirx.IfThenElse(flag > 0, tirx.BufferStore(cell, 1, [0]), tirx.Evaluate(tirx.const(0, "int32"))),
        copy(a, ub1, src_indices=[cell[0] * 64], src_shape=[64]),
        copy(a, ub2, src_indices=[0], src_shape=[64]),
    )
    body, _ = _in_blocks(body, 1)
    sites = _sites(kernel(body, buffers=[ub1, ub2, cell], params=[a, flag]))
    assert sites[1]["reuse"] == "unknown"
    assert sites[1]["decision"]["mode"] is None


def test_else_branch_resolves_indices_with_the_entry_state():
    # The copy inside the else branch reads the state on entry, not the value
    # the then branch wrote.
    a = _gm("A", 256)
    ub0, ub1 = _ub("ub0", 64), _ub("ub1", 64)
    cell = tirx.decl_buffer((1,), "int32", name="m", scope="local.var")
    flag = tirx.Var("flag", "int32")
    body = seq(
        tirx.BufferStore(cell, 0, [0]),
        copy(a, ub0, src_indices=[0], src_shape=[64]),
        tirx.IfThenElse(
            flag > 0,
            tirx.BufferStore(cell, 1, [0]),
            copy(a, ub1, src_indices=[cell[0] * 64], src_shape=[64]),
        ),
    )
    body, _ = _in_blocks(body, 1)
    sites = _sites(kernel(body, buffers=[ub0, ub1, cell], params=[a, flag]))
    assert _conclusion(sites[1], "across_site", other_site=0)["relation"] != "disjoint"
    assert sites[1]["reuse"] == "unknown"


def test_atomic_armed_on_one_branch_keeps_a_later_store_atomic():
    a = _gm("A", 64)
    ub = _ub("ub", 64)
    flag = tirx.Var("flag", "int32")
    arm = tirx.Evaluate(
        tirx.call_intrin("void", tvm.ir.Op.get("tl.ascend_set_atomic"), tirx.StringImm("add"), tirx.const(0, "float32"))
    )
    disarm = tirx.Evaluate(tirx.call_intrin("void", tvm.ir.Op.get("tl.ascend_set_atomic_none")))
    body = seq(tirx.IfThenElse(flag > 0, arm, disarm), copy(ub, a, dst_indices=[0], dst_shape=[64]))
    body, _ = _in_blocks(body, 1)
    site = _sites(kernel(body, buffers=[ub], params=[a, flag]))[0]
    assert site["operation"] == "atomic"


# ---- retention interval ------------------------------------------------------


def test_retention_interval_counts_one_iteration_of_a_middle_load():
    # Every iteration reads A[0:64], B[0:64] and A[0:64] again. The load between
    # the two A reads competes once per iteration, not once per block.
    a, b = _gm("A", 64), _gm("B", 64)
    ub1, ub2, ub3 = _ub("ub1", 64), _ub("ub2", 64), _ub("ub3", 64)
    step = tirx.Var("step", "int32")
    body = seq(
        copy(a, ub1, src_indices=[0], src_shape=[64]),
        copy(b, ub2, src_indices=[0], src_shape=[64]),
        copy(a, ub3, src_indices=[0], src_shape=[64]),
    )
    body = tirx.For(step, 0, 64, tirx.ForKind.SERIAL, body)
    body, _ = _in_blocks(body, 1)
    mod = kernel(body, buffers=[ub1, ub2, ub3], params=[a, b])
    sites = _sites(mod, capacity=4096)
    # 256 B of reused data, plus the 256 B the two other loads move per
    # iteration; the whole block would be 256 + 64 * 256 B.
    assert sites[0]["retention_interval_bytes"] == 768
    assert _modes(_run(mod, **{"tl.l2_cache_size_bytes": 4096})) == [None, None, None]


def test_branch_merge_with_unresolved_condition_leaves_index_unresolved():
    # The branch condition reads an uninitialized scalar cell; merging the two
    # branch values must not leak that unresolved read into the resolved region.
    a = _gm("A", 256)
    ub = _ub("ub", 64)
    idx_cell = tirx.decl_buffer((1,), "int32", name="idx", scope="local.var")
    cond_cell = tirx.decl_buffer((1,), "int32", name="cond", scope="local.var")
    body = seq(
        tirx.BufferStore(idx_cell, 0, [0]),
        tirx.IfThenElse(
            cond_cell[0] > 0,
            tirx.BufferStore(idx_cell, 1, [0]),
            tirx.Evaluate(tirx.const(0, "int32")),
        ),
        copy(a, ub, src_indices=[idx_cell[0] * 64], src_shape=[64]),
    )
    body, _ = _in_blocks(body, 1)
    site = _sites(kernel(body, buffers=[ub, idx_cell, cond_cell], params=[a]))[0]
    assert site["region_resolved"] is False
    assert site["reuse"] == "unknown"
    assert site["decision"]["mode"] is None


def test_conditional_same_site_loop_is_not_proven_reuse():
    # A loop-invariant region under a guard may run only once (e.g. i == 0), so
    # same-site reuse must not be reported as proven.
    a = _gm("A", 64)
    ub = _ub("ub", 64)
    step = tirx.Var("step", "int32")
    body = tirx.IfThenElse(
        step == 0,
        copy(a, ub, src_indices=[0], src_shape=[64]),
        tirx.Evaluate(tirx.const(0, "int32")),
    )
    body = tirx.For(step, 0, 4, tirx.ForKind.SERIAL, body)
    body, _ = _in_blocks(body, 1)
    site = _sites(kernel(body, buffers=[ub], params=[a]))[0]
    same_site = _conclusion(site, "same_site")
    assert same_site["level"] != "proven"
    assert site["evidence"] != "proven"


def test_unmodeled_conditional_middle_load_is_excluded_from_retention_interval():
    # A load behind an unmodeled condition has no proven per-block lower bound
    # and must not inflate the retention interval of surrounding reused reads.
    a, b = _gm("A", 64), _gm("B", 64)
    ub1, ub2, ub3 = _ub("ub1", 64), _ub("ub2", 64), _ub("ub3", 64)
    flag = tirx.Var("flag", "int32")
    body = seq(
        copy(a, ub1, src_indices=[0], src_shape=[64]),
        tirx.IfThenElse(
            flag > 0,
            copy(b, ub2, src_indices=[0], src_shape=[64]),
            tirx.Evaluate(tirx.const(0, "int32")),
        ),
        copy(a, ub3, src_indices=[0], src_shape=[64]),
    )
    body, _ = _in_blocks(body, 1)
    sites = _sites(kernel(body, buffers=[ub1, ub2, ub3], params=[a, b, flag]), capacity=512)
    assert sites[1]["bytes_per_block"] == -1
    assert sites[0]["retention_interval_bytes"] == 256
