"""Qwen MoE (qwen3_5_moe: Qwen3.6-35B-A3B; qwen4_moe: Qwen4-35B-A3B) with 8-bit experts, for LoRA training on a 16 GB GPU.
Qwen4's 20B-value n-gram table stays in the checkpoint files, memory-mapped (ShardRows).

Local addition to Songe (installed as songe/backends/qwen_moe_int8.py, hooked into packed_experts.supports/load;
source, tests and installer in ~/dev/local-ai/moe-train). The same idea as Songe's Inkling-2 packed experts:

- ~90% of the parameters are the routed experts (256 per layer, 8 used per token). They stay frozen; LoRA trains the
  bf16 rest (linear and full attention, the shared expert).
- Experts are int8 with one fp16 scale per 128 weights of a row (symmetric absmax): 1.24% output error on a real
  layer, against 0.57% for bf16 itself (and far less than the Q4_K_M GGUF that is actually served).
- Quantized once into a cache folder beside the checkpoint (<model>-int8/, ~32 GB), one layer at a time: the bf16
  experts (64 GB) are never in memory together, and later loads skip the work.
- Where each layer's experts live, decided at load: the GPU for as many as fit (leaving SONGE_INT8_GPU_RESERVE_GB,
  default 6: a training step peaked at 6.2 GiB with the model, and the desktop shell can take 3 GB more of the GPU at any time (CUDA OOM 2026-12-03), for activations, LoRA and the optimizer), then RAM for as many as fit while leaving
  SONGE_INT8_RAM_RESERVE_GB (default 13: Songe stops a run when free RAM falls under 10%, and the rest of the process takes ~8 GB) available (page-locked, so never swapped), then read from the cache files as needed for the rest (FileCodes: plain
  reads, so the page cache keeps what it can without it counting as the process's memory).
- A layer not on the GPU is copied in whole (~0.8 GB) for its forward; inside backward each expert's weight is
  rebuilt (copied again) instead of saved (PackedLinear), as Songe does for Inkling.

Other env: SONGE_INT8_GPU_LAYERS / SONGE_INT8_RAM_LAYERS fix the counts; SONGE_INT8_CACHE moves the cache folder.
"""

import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .packed_experts import INT8_TYPES as MODEL_TYPES
# LoRA leaves these alone: vision (text-only experience), the experts (frozen, int8) and the shared-expert gate
# (one output; llama.cpp stores it as a vector, so a LoRA for it doesn't line up there).
LORA_EXCLUDE = r".*(vision_tower|visual|experts|shared_expert_gate).*"
GROUP = 128  # weights per scale along a row (1.24% vs 1.48% with one scale per row)
CACHE_VERSION = 1
STAGE_WHOLE_LAYER_AT = 64  # experts hit in a forward above which a host layer is copied whole


def supports(model_config):
    return getattr(model_config, "model_type", None) in MODEL_TYPES


def quantize(w):
    """[..., rows, cols] → (int8 codes [..., rows, cols], fp16 scales [..., rows, cols / GROUP])."""
    g = w.float().unflatten(-1, (-1, GROUP))
    scale = g.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    codes = torch.round(g / scale[..., None]).clamp(-127, 127).to(torch.int8).flatten(-2)
    return codes, scale.to(torch.float16)


class PackedLinear(torch.autograd.Function):
    """y = x @ W.T for a frozen int8 expert weight; W is rebuilt in backward, never saved."""

    @staticmethod
    def forward(ctx, x, experts, name, index, staged):
        ctx.experts, ctx.name, ctx.index = experts, name, index
        return F.linear(x, experts.weight(name, index, x.dtype, staged))

    @staticmethod
    def backward(ctx, grad):
        return grad @ ctx.experts.weight(ctx.name, ctx.index, grad.dtype, None), None, None, None, None


class FileCodes:
    """One layer's int8 codes ([experts, rows, cols]) read from its cache file with plain reads when needed. Unlike a
    memory map, the pages read sit in the page cache, not in the process: Songe counts a process's resident memory
    (a mapped file's pages included) and with every layer mapped the run looked like 24 GB and "nothing fits"
    (2026-12-03). The page cache still keeps what RAM allows, so repeated reads mostly come from memory."""

    def __init__(self, path, shape):
        self.path, self.shape = path, tuple(shape)
        self.per = int(np.prod(self.shape[1:]))
        self.device = torch.device("cpu")

    def __getitem__(self, index):
        index = int(index)
        a = np.fromfile(self.path, dtype=np.int8, count=self.per, offset=index * self.per)
        return torch.from_numpy(a).view(self.shape[1:])

    def to(self, device, non_blocking=False):
        a = np.fromfile(self.path, dtype=np.int8)
        return torch.from_numpy(a).view(self.shape).to(device)


class Int8Experts(nn.Module):
    """Drop-in for Qwen3_5MoeExperts holding int8 codes (GPU, RAM or read from the cache file) and fp16 scales (GPU)."""

    def __init__(self, config):
        super().__init__()
        from transformers.activations import ACT2FN

        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = ACT2FN[config.hidden_act]
        # transformers' _init_weights initialises these on what it takes for its experts module; empty, never used.
        self.register_buffer("gate_up_proj", torch.empty(0), persistent=False)
        self.register_buffer("down_proj", torch.empty(0), persistent=False)
        self.packed = False

    def set_codes(self, codes, scales, device, place):
        """codes/scales: {"gate_up": ..., "down": ...}; place: "gpu", "ram" or "mmap" (codes already as wanted)."""
        self.device, self.place = device, place
        self.host = place != "gpu"
        self.codes = {n: (c.to(device) if place == "gpu" else c) for n, c in codes.items()}  # plain dict: not moved by .to()
        for n, s in scales.items():
            self.register_buffer(f"{n}_scale", s.to(device), persistent=False)
        self.packed = True

    def load_int8(self, gate_up, down, device, host=False):
        """From bf16 tensors (tests): quantize and place on the GPU or in RAM."""
        codes, scales = {}, {}
        for n, w in (("gate_up", gate_up), ("down", down)):
            parts = [quantize(chunk.to(device)) for chunk in w.split(32)]
            codes[n] = torch.cat([p[0].cpu() if host else p[0] for p in parts])
            scales[n] = torch.cat([p[1] for p in parts])
        self.set_codes(codes, scales, device, "ram" if host else "gpu")

    def weight(self, name, index, dtype, staged):
        codes = staged[name][index] if staged is not None else self.codes[name][index]
        if codes.device != self.device:
            codes = codes.to(self.device, non_blocking=True)
        scale = getattr(self, f"{name}_scale")[index].to(torch.float32)
        return (codes.to(torch.float32).unflatten(-1, (-1, GROUP)) * scale[..., None]).flatten(-2).to(dtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        # As Qwen3_5MoeExperts.forward, with int8 weights.
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        # Off the GPU: a long input uses most experts, so the layer comes over in one copy (for this forward only);
        # generating a token uses 8, so only those are copied, each inside weight().
        staged = None
        if self.host and len(hit) > STAGE_WHOLE_LAYER_AT:
            staged = {n: c.to(self.device, non_blocking=True) for n, c in self.codes.items()}
        for expert in hit:
            e = int(expert[0])
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(mask[e])
            state = hidden_states[token_idx]
            gate, up = PackedLinear.apply(state, self, "gate_up", e, staged).chunk(2, dim=-1)
            state = PackedLinear.apply(self.act_fn(gate) * up, self, "down", e, staged)
            state = state * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, state.to(final.dtype))
        return final.to(hidden_states.dtype)


# ---------- the int8 cache ----------
def cache_dir(path):
    return os.environ.get("SONGE_INT8_CACHE") or os.path.normpath(path) + "-int8"


def _weight_map(path):
    return json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]


def ensure_cache(path, device=None, log=print):
    """Quantizes every layer's experts into the cache folder (once; a finished layer is skipped)."""
    from safetensors import safe_open

    out = cache_dir(path)
    os.makedirs(out, exist_ok=True)
    wm = _weight_map(path)
    layers = sorted({int(k.split(".layers.")[1].split(".")[0]) for k in wm if ".mlp.experts.gate_up_proj" in k})
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for i in layers:
        meta = os.path.join(out, f"layer{i:02d}.json")
        if os.path.exists(meta) and json.load(open(meta)).get("version") == CACHE_VERSION:
            continue
        info = {"version": CACHE_VERSION, "group": GROUP}
        for name in ("gate_up", "down"):
            key = f"model.language_model.layers.{i}.mlp.experts.{name}_proj"
            with safe_open(os.path.join(path, wm[key]), framework="pt", device="cpu") as h:
                w = h.get_tensor(key)
            codes, scales = [], []
            for chunk in w.split(32):
                c, s = quantize(chunk.to(device))
                codes.append(c.cpu()); scales.append(s.cpu())
            codes = torch.cat(codes).contiguous()
            codes.numpy().tofile(os.path.join(out, f"layer{i:02d}.{name}.codes"))
            torch.save(torch.cat(scales), os.path.join(out, f"layer{i:02d}.{name}.scales.pt"))
            info[name] = list(codes.shape)
            del w, codes
        json.dump(info, open(meta + ".tmp", "w")); os.replace(meta + ".tmp", meta)  # the layer counts only once complete
        log(f"qwen_moe_int8: cached layer {i}")
    return out


def _mem_available():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


def _pinned(t):
    """A RAM copy the kernel can't swap out (page-locked; also makes the copies to the GPU asynchronous). With
    swappiness 100 for serving, plain copies got swapped as the memory-mapped layers streamed through the page cache
    and Songe's guard stopped the run (process_paging, 2026-12-03). Plain memory if pinning fails."""
    if torch.cuda.is_available():
        try:
            return torch.empty(t.shape, dtype=t.dtype, pin_memory=True).copy_(t)
        except RuntimeError:
            pass
    return t.clone()


# Per family: transformers' modeling module, its experts class, and its n-gram embedding class (Qwen4 only).
FAMILIES = {
    "qwen3_5_moe": ("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe", "Qwen3_5MoeExperts", None),
    "qwen4_moe": ("transformers.models.qwen4_moe.modeling_qwen4_moe", "Qwen4MoeTextExperts", "Qwen4MoeTextNGramEmbedding"),
}


class ShardRows(nn.Module):
    """Qwen4's n-gram table (~20B bf16 values, 40 GB, in 128 checkpoint shards) read in place: each shard is
    memory-mapped from its safetensors file and only the looked-up rows are read (the page cache keeps the hot ones).
    Frozen: LoRA never trains it. Stands in for the nn.Embedding the model would allocate."""

    def __init__(self, path, prefix):
        super().__init__()
        import re
        import struct

        wm = _weight_map(path)
        keys = sorted((k for k in wm if k.startswith(prefix + ".shard_")), key=lambda k: int(re.search(r"shard_(\d+)", k)[1]))
        self.parts, starts, total = [], [], 0
        for key in keys:
            file = os.path.join(path, wm[key])
            with open(file, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                info = json.loads(f.read(n))[key]
            assert info["dtype"] == "BF16", info["dtype"]
            begin, end = info["data_offsets"]
            rows, dim = info["shape"]
            self.parts.append(np.memmap(file, dtype=np.int16, mode="r", offset=8 + n + begin, shape=(rows, dim)))
            starts.append(total)
            total += rows
        # numpy, not torch: from_pretrained builds modules under a default-device context, which moved a torch tensor
        self.starts = np.asarray(starts, dtype=np.int64)
        self.num_embeddings, self.embedding_dim = total, dim
        self.register_buffer("weight", torch.empty(0), persistent=False)  # the caller reads weight.device: CPU

    def forward(self, ids):
        flat = ids.reshape(-1).detach().cpu().numpy().astype(np.int64)
        part = np.searchsorted(self.starts, flat, side="right") - 1
        rows = np.empty((flat.size, self.embedding_dim), dtype=np.int16)
        for p in np.unique(part):
            chosen = part == p
            rows[chosen] = self.parts[p][flat[chosen] - self.starts[p]]
        return torch.from_numpy(rows).view(torch.bfloat16).view(*ids.shape, self.embedding_dim)


def _mapped_ngram(m, cls_name, path):
    base = getattr(m, cls_name)
    wm = _weight_map(path)
    prefixes = sorted({k.split(".shard_")[0] for k in wm if ".ngram_embedding.shard_" in k and not k.startswith("mtp.")})

    class MappedNGramEmbedding(base):
        def __init__(self, *args, **kwargs):
            with torch.device("meta"):  # never allocated: the table is ~20B values
                super().__init__(*args, **kwargs)
            layer = f".layers.{self.layer_idx}."
            prefix = next((p for p in prefixes if layer in p), prefixes[0])
            self.ngram_embedding = ShardRows(path, prefix)

    return MappedNGramEmbedding


def load(path, device, dtype, experts_on_host=None, log=print):
    """The checkpoint's model, its experts as Int8Experts from the int8 cache (made first if missing)."""
    import importlib

    import transformers.conversion_mapping as cm
    from transformers import AutoModelForImageTextToText

    family = json.load(open(os.path.join(path, "config.json")))["model_type"]
    module, experts_cls, ngram_cls = FAMILIES[family]
    m = importlib.import_module(module)
    out = ensure_cache(path, device if device.type == "cuda" else None, log=log)
    # transformers would load (and fuse/convert) the expert tensors and concatenate the n-gram shards itself: not here.
    if cm._checkpoint_conversion_mapping_cache is None:
        cm._checkpoint_conversion_mapping_cache = cm._build_checkpoint_conversion_mapping()
    cache = cm._checkpoint_conversion_mapping_cache
    for key in [k for k in cache if k.startswith(family)]:
        cache[key] = [
            t for t in cache[key]
            if not any(w in str(p) for p in getattr(t, "target_patterns", None) or [] for w in ("experts", "ngram_embedding"))
        ]
    swaps = {experts_cls: Int8Experts}
    if ngram_cls:
        swaps[ngram_cls] = _mapped_ngram(m, ngram_cls, path)
    originals = {name: getattr(m, name) for name in swaps}
    for name, cls in swaps.items():
        setattr(m, name, cls)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=dtype, device_map={"": device}, local_files_only=True, trust_remote_code=False
        )
    finally:
        for name, cls in originals.items():
            setattr(m, name, cls)
    # Text-only experience: the vision tower only takes GPU memory.
    inner = getattr(model, "model", None)
    if inner is not None and getattr(inner, "visual", None) is not None:
        inner.visual = None
    experts = [mod for mod in model.modules() if isinstance(mod, Int8Experts)]
    if device.type == "cuda":
        torch.cuda.empty_cache()
    infos = [json.load(open(os.path.join(out, f"layer{i:02d}.json"))) for i in range(len(experts))]
    per_layer = sum(int(np.prod(infos[0][n])) for n in ("gate_up", "down"))
    gpu_free = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else 0
    gb = 2**30
    on_gpu = int(os.environ.get("SONGE_INT8_GPU_LAYERS") or max(0, (gpu_free - float(os.environ.get("SONGE_INT8_GPU_RESERVE_GB", "6")) * gb) // (per_layer * 1.03)))
    on_gpu = min(on_gpu, len(experts)) if device.type == "cuda" else 0
    in_ram = int(os.environ.get("SONGE_INT8_RAM_LAYERS") or max(0, (_mem_available() - float(os.environ.get("SONGE_INT8_RAM_RESERVE_GB", "13")) * gb) // per_layer))
    # At most SONGE_INT8_RAM_MAX_LAYERS (default 2) pinned: Songe's measured peaks (2026-12-03, taken with 12) were
    # lowered by 10 layers so training fits beside the desktop; more would break that bookkeeping. Layers read from
    # the cache files stay in the page cache, which counts as free memory, so pinning gains little.
    in_ram = min(in_ram, len(experts) - on_gpu, int(os.environ.get("SONGE_INT8_RAM_MAX_LAYERS", "2")))
    log(f"qwen_moe_int8: {len(experts)} expert layers of {per_layer / gb:.2f} GiB: {on_gpu} on the GPU, {in_ram} in RAM, "
        f"{len(experts) - on_gpu - in_ram} read from {out} as needed")
    for i, module in enumerate(experts):
        place = "gpu" if i < on_gpu else "ram" if i < on_gpu + in_ram else "mmap"
        codes, scales = {}, {}
        for n in ("gate_up", "down"):
            f = os.path.join(out, f"layer{i:02d}.{n}.codes")
            if place == "mmap":   # "mmap" kept as the name; read from the file as needed (FileCodes)
                codes[n] = FileCodes(f, infos[i][n])
            else:
                t = torch.from_numpy(np.fromfile(f, dtype=np.int8)).view(tuple(infos[i][n]))
                codes[n] = _pinned(t) if place == "ram" else t
            scales[n] = torch.load(os.path.join(out, f"layer{i:02d}.{n}.scales.pt"))
        module.set_codes(codes, scales, device, place)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model
