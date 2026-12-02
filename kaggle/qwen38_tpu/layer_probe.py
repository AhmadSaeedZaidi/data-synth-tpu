"""Bounded first-chunk OCR comparison on the already resident layer-zero weights."""

import time

import jax
import jax.numpy as jnp
import numpy as np
from glm53_offload.diagnostics import atomic_json

from .batch_diagnostic import differences
from .grouped_experts import grouped_expert_parallel
from .precision import compute_cast
from .quant import dequantize_rows


def projection_control(packed, expert, mixed, experts, width):
    from packed_q6.reference import projection_reference

    mesh = packed.sharding.mesh
    count = experts // mesh.shape["expert"]
    tp = mesh.shape.get("tensor", 1)
    index = (expert // count * tp) * count + expert % count
    shard = next(
        s for s in packed.addressable_shards if s.index[0].start <= index < s.index[0].stop
    )
    blocks = width // 256
    raw = shard.data[index - shard.index[0].start, : 4 * blocks * 210].reshape(4, blocks, 210)
    x = jax.device_put(mixed[None], shard.device)
    expected = projection_reference(np.asarray(x), np.asarray(raw))

    def project(x, raw, *, explicit):
        weight = (
            compute_cast(dequantize_rows(raw, "Q6_K", width, backend="jax"), x.dtype)
            if explicit
            else dequantize_rows(raw, "Q6_K", width, backend="jax", dtype=x.dtype)
        )
        return jnp.matmul(x, weight.T, preferred_element_type=jnp.float32)

    fn = jax.jit(project, static_argnames=("explicit",))
    return {
        str(v): differences(np.asarray(fn(x, raw, explicit=v)), expected) for v in (False, True)
    }


def inspect_layer(engine, prompt, tokens, options, admission, emit, dest, deadline):
    c = engine.config
    steps = 128
    ids = prompt["ids"][:steps]
    if len(ids) != steps or c.is_qsa(0) or c.ple_layer == 0:
        raise ValueError("Unexpected OCR prefix or layer-zero architecture")
    embedding = tokens.gather(ids[None, :, None], active=np.ones((1, steps), bool))
    for i, value in prompt["visual"].items():
        if i < steps:
            embedding[0, i] = value
    evidence = dict(
        status="RUNNING", tokens=steps, samples=[0, 64, 127], batches={}, fixed_routes={}
    )
    packed = engine.experts[0]
    matrices = [packed[k] for k in ("gate", "up", "down")]
    w = engine.layers[0]
    reference = {}
    try:
        for batch in (1, 4):
            engine.release_state()
            gate = admission(batch)
            if not gate["admitted"] or time.monotonic() > deadline:
                evidence.update(status="SKIPPED_OR_PARTIAL", admission=gate)
                return evidence
            engine.reset(batch)
            emit(stage="layer_zero", detail=f"OCR layer 0 B{batch}")

            def put(a):
                return jax.device_put(a, engine.replica)

            x = put(np.repeat(embedding, batch, axis=0)).astype(engine.dtype)
            x = jnp.tile(x[:, :, None, :], (1, 1, c.streams, 1)).reshape(batch, steps, -1)
            pos = put(np.repeat(prompt["positions"][None, :steps], batch, axis=0))
            lengths, mask = put(np.zeros(batch, np.int32)), put(np.ones((batch, steps), bool))
            cache = engine.state["layers"][0]
            # Only layer zero is duplicated. The full KV state remains single-copy.
            fused_cache = jax.tree.map(jnp.zeros_like, cache)
            fused, fused_cache = engine.prefill_layers[0](
                x, w, fused_cache, lengths, pos, mask, packed
            )
            flat, mixed, inject, routes, weights, shared, new_cache = engine.chunk_gdn(
                x, w, cache, lengths, pos, mask
            )
            engine.state["layers"][0] = new_cache
            routed = engine.prefill_expert_functions[0](*matrices, mixed, routes, weights)
            endpoint = engine.write(flat, shared + routed, inject)
            sample = np.array([0, 64, 127])
            vals = {
                k: np.asarray(v[sample], np.float32)
                for k, v in dict(
                    post_gdn_residual=flat,
                    expert_input=mixed,
                    route_ids=routes,
                    route_weights=weights,
                    shared=shared,
                    routed=routed,
                    split_endpoint=endpoint,
                    fused=fused.reshape(batch * steps, -1),
                ).items()
            }
            if not all(np.isfinite(v).all() for v in vals.values()):
                raise FloatingPointError("Nonfinite layer-zero output")
            if batch == 1:
                reference = vals
                fixed = tuple(np.asarray(v) for v in (mixed, routes, weights))
                first_expert = int(fixed[1][64, 0])
                evidence["gate_fp64_control"] = projection_control(
                    packed["gate"], first_expert, fixed[0][64], c.experts, c.hidden
                )
            evidence["batches"][str(batch)] = {
                k: differences(v, reference[k]) for k, v in vals.items()
            }
            evidence["batches"][str(batch)]["fused_vs_split"] = differences(
                vals["fused"], vals["split_endpoint"]
            )
            evidence["batches"][str(batch)]["post_gdn_residual_by_token"] = {
                str(int(tok)): differences(
                    vals["post_gdn_residual"][idx], reference["post_gdn_residual"][idx]
                )
                for idx, tok in enumerate(sample)
            }
            atomic_json(dest, evidence)
            if batch == 4:
                fixed_inputs = [put(np.tile(v, (batch, 1))) for v in fixed]
                for tile in (128, batch * steps):
                    for explicit in (False, True):
                        if time.monotonic() > deadline:
                            evidence["status"] = "PARTIAL_BUDGET"
                            return evidence
                        fn = grouped_expert_parallel(
                            packed["gate"].sharding.mesh,
                            gate_type="Q6_K",
                            up_type="Q6_K",
                            down_type="Q8_0",
                            hidden=c.hidden,
                            intermediate=c.intermediate,
                            group_size=options["prefill_group_size"],
                            row_tile=tile,
                            explicit_q6=explicit,
                        )
                        v = np.asarray(fn(*matrices, *fixed_inputs)[sample], np.float32)
                        if not np.isfinite(v).all():
                            raise FloatingPointError("Nonfinite fixed-route diagnostic")
                        evidence["fixed_routes"][f"tile{tile}_explicit{explicit}"] = differences(
                            v, reference["routed"]
                        )
                        atomic_json(dest, evidence)
        evidence["status"] = "MEASURED"
        return evidence
    finally:
        engine.release_state()
        atomic_json(dest, evidence)
