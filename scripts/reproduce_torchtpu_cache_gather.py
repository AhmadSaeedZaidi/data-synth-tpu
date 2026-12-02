"""Standalone single-chip TorchTPU gather reproducer with synthetic data."""

import argparse
import hashlib
import importlib.metadata
import json
import statistics
import time
from pathlib import Path

import torch

CAPACITY = 16384
SELECTED = 2051
WIDTH = 512
GROUP = 32


class CacheRead(torch.nn.Module):
    def __init__(self, variant, component):
        super().__init__()
        self.variant = variant
        self.component = component

    def forward(self, codes, scales, indices):
        batch, capacity, width = codes.shape
        if self.variant == "expanded_i64":
            addresses = indices[..., None].expand(batch, indices.shape[1], width).long()
            selected = torch.gather(codes, 1, addresses)
        else:
            dtype = torch.int32 if self.variant == "row_i32" else torch.int64
            base = torch.arange(batch, device=indices.device, dtype=dtype) * capacity
            addresses = (base[:, None] + indices.to(dtype)).flatten()
            selected = torch.index_select(codes.reshape(-1, width), 0, addresses)
            selected = selected.reshape(batch, indices.shape[1], width)
        if self.component == "codes":
            return selected
        groups = width // GROUP
        locations = indices[:, None, :].expand(batch, groups, -1).reshape(batch * groups, -1)
        scale = torch.gather(scales, 1, locations.long()).reshape(batch, groups, -1).transpose(1, 2)
        values = selected.reshape(*scale.shape, GROUP).float() * scale.float()[..., None]
        # Finite inputs. Keep the model's explicit round-to-nearest-even BF16 boundary.
        bits = values.contiguous().view(torch.int32)
        rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) & -65536).view(torch.float32)
        return rounded.to(torch.bfloat16).reshape(batch, indices.shape[1], 2, width // 2)


def fixture(batch, component):
    generator = torch.Generator().manual_seed(1800 + batch)
    codes = torch.randint(
        -127, 128, (batch, CAPACITY, WIDTH), dtype=torch.int8, generator=generator
    )
    scales = torch.rand(batch * (WIDTH // GROUP), CAPACITY, generator=generator).bfloat16()
    indices = torch.randint(CAPACITY, (batch, SELECTED), dtype=torch.int32, generator=generator)
    indices[:, :4] = torch.tensor([0, CAPACITY - 1, 3, 3])
    reference = []
    for row in range(batch):
        selected = codes[row][indices[row].long()]
        if component == "read":
            plane = scales.reshape(batch, WIDTH // GROUP, CAPACITY)[row]
            scale = plane[:, indices[row].long()].T
            values = selected.reshape(SELECTED, -1, GROUP).float() * scale.float()[..., None]
            selected = values.bfloat16().reshape(SELECTED, 2, WIDTH // 2)
        reference.append(selected)
    return (codes, scales, indices), torch.stack(reference)


def capture(directory, fn, inputs):
    from torch.tpu.profiler import TpuProfilerConfig

    directory.mkdir(parents=True, exist_ok=True)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.TPU],
        experimental_config=TpuProfilerConfig(run_dir=directory),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(directory)),
    ):
        for _ in range(5):
            output = fn(*inputs)
            torch.accelerator.synchronize(output.device)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    host, expected = fixture(args.batch, args.component)
    fingerprint = hashlib.sha256()
    for tensor in host:
        fingerprint.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    result = dict(
        torch=torch.__version__,
        device=args.device,
        component=args.component,
        batch=args.batch,
        capacity=CAPACITY,
        selected=SELECTED,
        width=WIDTH,
        input_sha256=fingerprint.hexdigest(),
        variants={},
    )
    if args.device == "tpu":
        import torch_tpu  # noqa: F401 - registers the native backend

        torch.tpu.allow_excess_precision = False
        torch.set_float32_matmul_precision("highest")
        result.update(
            torch_tpu=importlib.metadata.version("torch-tpu"),
            libtpu=importlib.metadata.version("libtpu"),
        )
    inputs = tuple(value.to(args.device) for value in host)
    methods = {}
    if args.device == "tpu":
        torch.accelerator.synchronize(inputs[0].device)
    variants = {v: CacheRead(v, args.component) for v in ("expanded_i64", "row_i64", "row_i32")}
    if args.include_hybrid:
        from qwen38_torch.hybrid import register_cache_read

        variants["hybrid"] = register_cache_read(f"row_read_trial::b{args.batch}", 2, WIDTH // 2)
    for variant, module in variants.items():
        row = {}
        if args.device == "cpu":
            exported = torch.export.export(module, inputs)
            torch.testing.assert_close(module(*inputs), expected, rtol=0, atol=0)
            actual = exported.module()(*inputs)
            op = (
                torch.ops.aten.gather.default
                if variant == "expanded_i64"
                else (torch.ops.aten.index_select.default)
            )
            node = next(node for node in exported.graph.nodes if node.target == op)
            indices = node.args[2].meta["val"]
            row.update(aten_index_shape=list(indices.shape), aten_index_dtype=str(indices.dtype))
        else:
            fn = torch.compile(module, backend="tpu", fullgraph=True, dynamic=False)
            start = time.perf_counter()
            actual = fn(*inputs)
            torch.accelerator.synchronize(actual.device)
            row["compile_and_first_seconds"] = time.perf_counter() - start
            methods[variant] = fn
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        row["correct"] = True
        result["variants"][variant] = row
    if methods:
        for fn in methods.values():
            torch.accelerator.synchronize(fn(*inputs).device)
        order = list(methods)
        for _ in range(12):
            for name in order:
                start = time.perf_counter()
                output = methods[name](*inputs)
                torch.accelerator.synchronize(output.device)
                elapsed = 1000 * (time.perf_counter() - start)
                result["variants"][name].setdefault("samples_ms", []).append(elapsed)
            order = order[1:] + order[:1]
        for name, fn in methods.items():
            row = result["variants"][name]
            row["median_ms"] = statistics.median(row["samples_ms"])
            if args.profile_dir:
                capture(args.profile_dir / args.component / f"b{args.batch}" / name, fn, inputs)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "tpu"), default="cpu")
    parser.add_argument("--component", choices=("codes", "read"), default="read")
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--include-hybrid", action="store_true", help="also run the repository's JAX-in-Torch op"
    )
    args = parser.parse_args()
    if args.profile_dir and args.device != "tpu":
        parser.error("--profile-dir requires --device tpu")
    if args.include_hybrid and (args.device != "tpu" or args.component != "read"):
        parser.error("--include-hybrid requires --device tpu --component read")
    result = run(args)
    if args.output:
        result["status"] = "passed"
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(args.output)
    print(json.dumps(result, indent=2))
