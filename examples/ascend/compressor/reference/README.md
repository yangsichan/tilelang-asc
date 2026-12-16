# Reference source

`compressor_original.py.txt` is the immutable Compressor class extracted from
[DeepSeek-V4-Flash inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py),
provided by deepseek-ai under MIT. The source page associated the file with
revision `2b2bebc1776b2cf88ca36f0b5b6f816ae0f5892f` at collection time.
The class snapshot SHA256 is
`87405ec2fd549d7df6ce7ab9f18595cb483015dec4dd3f6ee3f6778760ed0fc2`;
this is not a digest of the complete upstream file. The text suffix keeps the
unaltered class fragment, whose dependencies belong to the upstream module,
from being treated as a standalone importable Python module.

`../reference.py` verifies the digest and uses AST to return FP32 pooled KV
immediately before `self.norm(kv.to(dtype))`. It preserves the original projection,
overlap transform, pooling and state logic, substituting the nonquantized
FP32 `nn.Linear` path for upstream Linear. Norm, RoPE, rotation and quantization
are outside this example's contract.

For the additional r2/c2 configuration, `reference.py` also changes the
constructor's overlap selection to include r2. This explicitly extends the
official model's supported configurations; its forward, overlap transform and
pooling code are retained. CPU tests cross-check r2 against independent explicit
four-token windows. The frozen source snapshot remains unchanged.

Packed sequence iteration, absolute ring-state conversion, output state capture,
OutCu and processed-length metadata are explicit API adaptation, not outputs
returned directly by the original model. Incremental history is replayed through
the official single-token path. No model checkpoint or full-model equivalence
is claimed; H4096/7168 and the supported head sizes are mathematical parameters
of this operator test.
