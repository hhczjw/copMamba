"""MOSEI-only numerical guards. No changes to shared model or Triton sources."""

from contextlib import ExitStack, contextmanager
import importlib
import json
import random
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from .visual_scan import guarded_scan, finite
from .engine import predict


def rng_state():
    name, values, pos, gaussian, cache = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(name, values.tolist(), pos, gaussian, cache),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def decay_guard(native, record):
    def compute(**kw):
        cs, total = kw["da_cs"], kw["da_cs_sum"]
        if (
            kw["Cu_Seqlens"] is not None
            or kw["has_input_state"]
            or kw["d_ossm_state"] is not None
            or kw["d_ov_state"] is not None
            or cs.size(-1) > kw["chunk_size"]
            or total.size(-1) != 1
        ):
            return native(**kw)
        # No inter-chunk adjoint exists. Only the zero contribution would use
        # exp2(total-prefix). Prevent 0*inf without changing intra-chunk terms.
        delta = total - cs
        overflow = delta >= 128.0
        if overflow.any():
            tensors = [v for v in kw.values() if torch.is_tensor(v)]
            if not finite(tensors) or cs.max() > 0 or total.max() > 0:
                raise FloatingPointError("Invalid SISO inputs to single-chunk recovery")
            kw["da_cs_sum"] = torch.where(
                overflow.any(-1, keepdim=True), cs.amin(-1, keepdim=True), total
            )
            record(
                dict(
                    operation="single_chunk_reverse_decay",
                    length=cs.size(-1),
                    chunk_size=kw["chunk_size"],
                    positions=int(overflow.sum()),
                    max_log2=float(delta.max()),
                )
            )
        return native(**kw)

    return compute


def guarded_norm(module, path, event):
    native = module.forward

    def forward(value):
        output = native(value)
        if finite([output]) or not finite([value, module.weight, module.bias]):
            return output
        wide_input = value.double()
        recovered = F.layer_norm(
            wide_input,
            module.normalized_shape,
            module.weight.double(),
            module.bias.double(),
            module.eps,
        ).to(output.dtype)
        max_variance = float(wide_input.detach().var(dim=-1, unbiased=False).max())
        event(
            dict(
                path=path,
                operation="LayerNorm forward",
                dtype=str(value.dtype),
                finite_input=True,
                max_abs_input=float(value.detach().abs().max()),
                max_variance=max_variance,
                finite_fp64=finite([recovered]),
            )
        )
        if not finite([recovered]):
            raise FloatingPointError(f"Nonfinite FP64 LayerNorm at {path}")
        return recovered

    return forward


def guarded_cell(cell, path, event):
    def record(bad, values, upstream, actual, reference, grads):
        actual = actual.detach().double()
        reference = reference.detach()
        scale = max(float(actual.abs().max()), float(reference.abs().max()), 1e-12)
        forward_error = float((actual - reference).abs().max()) / scale
        event(
            dict(
                path=path,
                operation="SISO scan backward",
                gradients=bad,
                finite_inputs=finite(values),
                finite_output=finite([actual]),
                finite_upstream=finite([upstream]),
                finite_fp64=finite([reference, *grads]),
                scaled_forward_difference=forward_error,
            )
        )
        if not forward_error <= 0.03:
            raise FloatingPointError(f"FP64 scan differs from finite native output at {path}")

    return guarded_scan(cell.scan, record)


@contextmanager
def guards(model, record):
    """Limit the decay and normalization changes to the lifetime of a MOSEI run."""
    combined = importlib.import_module("mamba_ssm.ops.triton.mamba3.mamba3_siso_combined")
    with ExitStack() as stack:
        for i, layer in enumerate(model.layers):
            for name, norm in layer.layer_norms.items():
                path = f"layers.{i}.layer_norms.{name}"
                stack.enter_context(patch.object(norm, "forward", guarded_norm(norm, path, record)))
        stack.enter_context(
            patch.object(combined, "compute_dqkv", decay_guard(combined.compute_dqkv, record))
        )
        yield


@contextmanager
def wide_scan_retry(model, record):
    with ExitStack() as stack:
        for i, layer in enumerate(model.layers):
            for name, cell in layer.cells.items():
                path = f"layers.{i}.cells.{name}"
                stack.enter_context(patch.object(cell, "scan", guarded_cell(cell, path, record)))
        yield


def all_finite(tensors):
    # Bounded temporary storage even on 8 GiB cards with a large embedding.
    tests = [
        part.isfinite().all()
        for t in tensors
        if torch.is_tensor(t) and t.is_floating_point()
        for part in t.detach().reshape(-1).split(2**21)
    ]
    by_device = {t.device for t in tests}
    return all(
        bool(torch.stack([t for t in tests if t.device == device]).all()) for device in by_device
    )


def check_update(trainer):
    if not all_finite(trainer.model.state_dict().values()):
        raise FloatingPointError("Nonfinite parameter after AdamW")
    states = trainer.optimizer.state.values()
    if not states or not all_finite(v for state in states for v in state.values()):
        raise FloatingPointError("Nonfinite or missing AdamW state")


def clip(trainer, wide=False):
    params = [p for p in trainer.model.parameters() if p.grad is not None]
    if not params:
        raise RuntimeError("MOSEI backward produced no gradients")
    try:
        return float(
            torch.nn.utils.clip_grad_norm_(params, trainer.grad_clip, error_if_nonfinite=True)
        )
    except RuntimeError as exc:
        if "non-finite" not in str(exc):
            raise
        if not wide or not all_finite(p.grad for p in params):
            raise FloatingPointError("Nonfinite gradient or norm") from exc
        norm = torch.stack([p.grad.detach().norm(dtype=torch.float64) for p in params]).norm()
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite double precision gradient norm") from exc
        factor = min(1.0, trainer.grad_clip / (float(norm) + 1e-6))
        for p in params:
            p.grad.detach().mul_(factor)
        trainer.record_safe(dict(operation="fp64_clip_norm", norm=float(norm)))
        return float(norm)


def forward_backward(trainer, batch, wide):
    p, y = predict(trainer.model, batch, trainer.device)
    loss = trainer.criterion(p, y)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    loss.backward()
    norm = clip(trainer, wide)
    if wide and not all_finite(p.grad for p in trainer.model.parameters()):
        raise FloatingPointError("Invalid clipped gradient")
    return float(loss.detach()), norm


def update(trainer, batch, step):
    """Retry only before AdamW. No dropped batch and no second optimizer step."""
    before = rng_state()
    buffers = [(b, b.detach().clone()) for b in trainer.mutable_buffers]
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.recovered_step = False
    reason = None
    try:
        loss, norm = forward_backward(trainer, batch, False)
    except FloatingPointError as error:
        reason = str(error)
    if reason is not None:
        trainer.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for buf, saved in buffers:
                buf.copy_(saved)
        restore_rng(before)
        trainer.record_safe(
            dict(operation="batch_retry", step=step, reason=reason, ids=list(batch["ids"]))
        )
        try:
            with wide_scan_retry(trainer.model, trainer.record_safe):
                loss, norm = forward_backward(trainer, batch, True)
        except FloatingPointError as error:
            trainer.fail(str(error), step, batch["ids"], before)
            raise
        trainer.record_safe(dict(operation="batch_recovered", step=step, loss=loss, clip_norm=norm))

    trainer.optimizer.step()
    if (
        trainer.recovered_step
        or trainer.global_step in (0, 1, 9)
        or (trainer.global_step + 1) % 500 == 0
    ):
        check_update(trainer)
    trainer.scheduler.step()
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.global_step += 1
    return loss


def prepare(trainer, path):
    trainer.mutable_buffers = [
        b
        for module in trainer.model.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
        for b in module.buffers(recurse=False)
    ]

    def record(event):
        trainer.recovered_step = True
        row = dict(event, epoch=trainer.epoch, update=trainer.global_step)
        with (path / "precision_recoveries.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    trainer.record_safe = record
