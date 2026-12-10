"""Execute official DeepSeek Compressor up to its FP32 pooling boundary.

The forward tail starting at self.norm(kv.to(dtype)) is removed by AST.
For the r2 extension only, the constructor also enables overlap; the original
forward and overlap_transform remain unchanged. Packed boundaries and ring-state
conversion are explicit API adaptation.
"""

from pathlib import Path
import ast
import hashlib
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "reference/compressor_original.py.txt"
SOURCE_SHA256 = "87405ec2fd549d7df6ce7ab9f18595cb483015dec4dd3f6ee3f6778760ed0fc2"


def _load_pooling_class(*, overlap_r2=False):
    source = SOURCE.read_text()
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("official source snapshot changed")
    tree = ast.parse(source)
    cls = tree.body[0]
    if not isinstance(cls, ast.ClassDef) or cls.name != "Compressor":
        raise RuntimeError("unexpected upstream class")
    if overlap_r2:
        constructor = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        overlap = [
            n
            for n in constructor.body
            if isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Attribute)
            and n.targets[0].attr == "overlap"
        ]
        if len(overlap) != 1 or ast.unparse(overlap[0].value) != "compress_ratio == 4":
            raise RuntimeError("upstream overlap selection changed")
        overlap[0].value = ast.parse("compress_ratio in (2, 4)", mode="eval").body
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    cut = [
        i
        for i, n in enumerate(forward.body)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute)
        and n.value.func.attr == "norm"
    ]
    if len(cut) != 1:
        raise RuntimeError("upstream normalization boundary changed")
    forward.body = forward.body[: cut[0]] + [ast.Return(value=ast.Name(id="kv", ctx=ast.Load()))]
    ast.fix_missing_locations(tree)

    # Exact non-quantized upstream Linear path is F.linear with no bias.
    def linear(in_features, out_features, dtype):
        return nn.Linear(in_features, out_features, bias=False, dtype=dtype)

    ns = {"torch": torch, "nn": nn, "ModelArgs": object, "Linear": linear, "RMSNorm": nn.Identity}
    exec(compile(tree, str(SOURCE) + " [FP32 pooling boundary]", "exec"), ns)
    return ns["Compressor"]


OfficialPooling = _load_pooling_class()
OverlappingR2Pooling = _load_pooling_class(overlap_r2=True)


@torch.no_grad()
def official_golden(x, w_kv, w_score, ape, cu_seqlens, processed_lens, kv_state_in, score_state_in, *, r, c, safe_capacity=False):
    """CPU-only golden; all device candidates must independently implement this API."""
    if (r, c) not in ((2, 2), (4, 2), (128, 1)):
        raise ValueError("supported (r,c): (2,2), (4,2), (128,1)")
    from types import SimpleNamespace

    N, width = processed_lens.numel(), w_kv.shape[0]
    D, slots = width // c, c * r
    counts = (processed_lens + cu_seqlens.diff().to(torch.int64)) // r - processed_lens // r
    out_cu = torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)]).to(torch.int32)
    capacity = min(x.shape[0], x.shape[0] // r + N) if safe_capacity else int(out_cu[-1])
    compressed = torch.empty(capacity, D, dtype=torch.float32)
    kv_out, score_out = kv_state_in.clone(), score_state_in.clone()
    pooling = OverlappingR2Pooling if r == 2 else OfficialPooling
    model = pooling(SimpleNamespace(dim=x.shape[1], rope_head_dim=0, norm_eps=1e-6, max_batch_size=1), r, D, False)
    model.wkv.weight.copy_(w_kv.float())
    model.wgate.weight.copy_(w_score.float())
    model.ape.copy_(ape)
    model.kv_cache = torch.empty(0)  # Only the original forward assertion reads this before the cut.
    captured_kv, captured_score = [], []
    h1 = model.wkv.register_forward_hook(lambda module, args, out: captured_kv.append(out.detach().clone()))
    h2 = model.wgate.register_forward_hook(lambda module, args, out: captured_score.append(out.detach().clone()))
    for seq in range(N):
        lo, hi = int(cu_seqlens[seq]), int(cu_seqlens[seq + 1])
        past = int(processed_lens[seq])
        length = hi - lo
        if length == 0:
            continue
        model.kv_state.zero_()
        model.score_state.fill_(-float("inf"))
        if c == 1:
            model.kv_state[0].copy_(kv_state_in[seq])
            model.score_state[0].copy_(score_state_in[seq])
        else:
            current = past // r * r
            for position in range(max(0, current - r), past):
                logical = position - current + r
                model.kv_state[0, logical].copy_(kv_state_in[seq, position % slots])
                model.score_state[0, logical].copy_(score_state_in[seq, position % slots])
        captured_kv.clear()
        captured_score.clear()
        pooled = []
        if past == 0:
            y = model(x[lo:hi].unsqueeze(0), 0)
            if y is not None:
                pooled.append(y.squeeze(0))
        else:
            # Upstream incremental path accepts one token. Replay ragged continuation.
            for offset in range(length):
                y = model(x[lo + offset : lo + offset + 1].unsqueeze(0), past + offset)
                if y is not None:
                    pooled.append(y.squeeze(0))
        if pooled:
            pooled = torch.cat(pooled)
            assert len(pooled) == int(counts[seq])
            compressed[int(out_cu[seq]) : int(out_cu[seq + 1])].copy_(pooled)
        # Official linear hooks expose new token projections before any score += APE.
        projected = torch.cat(captured_kv, dim=1)[0]
        scores = torch.cat(captured_score, dim=1)[0]
        for offset in range(length):
            pos = past + offset
            kv_out[seq, pos % slots].copy_(projected[offset])
            score_out[seq, pos % slots].copy_(scores[offset] + ape[pos % r])
    h1.remove()
    h2.remove()
    return {
        "compressed": compressed,
        "out_cu_seqlens": out_cu,
        "kv_state_out": kv_out,
        "score_state_out": score_out,
        "processed_lens_out": processed_lens + cu_seqlens.diff().to(torch.int64),
    }


"""D8 comparator: all valid FP32 elements, exact metadata and preserved slots."""
OUTPUTS = ("compressed", "out_cu_seqlens", "kv_state_out", "score_state_out", "processed_lens_out")


def compare_outputs(actual, expected, inputs, *, r, c):
    valid = int(expected["out_cu_seqlens"][-1])
    D = expected["compressed"].shape[1]
    for name in OUTPUTS:
        a, e = actual[name].detach().cpu(), expected[name].detach().cpu()
        if a.dtype != e.dtype:
            raise AssertionError(f"{name}: dtype {a.dtype}, expected {e.dtype}")
        if name == "compressed":
            if a.ndim != 2 or a.shape[1] != D or a.shape[0] < valid:
                raise AssertionError("compressed: insufficient capacity or wrong width")
            a, e = a[:valid], e[:valid]
        elif a.shape != e.shape:
            raise AssertionError(f"{name}: shape mismatch")
        if not a.is_floating_point():
            if not torch.equal(a, e):
                raise AssertionError(f"{name}: integer mismatch")
        else:
            if not torch.all(
                (torch.isfinite(a) & torch.isfinite(e) & ((a - e).abs() <= 1e-3 + 1e-3 * e.abs())) | ((a == e) & ~torch.isnan(a))
            ):
                raise AssertionError(f"{name}: FP32 element tolerance or finiteness violation")
    cu, past = inputs[4].cpu(), inputs[5].cpu()
    for seq in range(len(past)):
        written = {(int(past[seq]) + token) % (c * r) for token in range(int(cu[seq + 1] - cu[seq]))}
        for slot in set(range(c * r)) - written:
            for source, name in ((inputs[6], "kv_state_out"), (inputs[7], "score_state_out")):
                if not torch.equal(actual[name][seq, slot].cpu().view(torch.int32), source[seq, slot].cpu().view(torch.int32)):
                    raise AssertionError(f"{name}: preserved slot is not bitwise equal")
    return {"status": "passed", "valid_rows": valid, "compared_outputs": list(OUTPUTS)}
