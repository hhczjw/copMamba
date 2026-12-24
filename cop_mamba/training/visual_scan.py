"""Recover a nonfinite visual SISO backward using the same causal scan in float64."""

import json
import math


import torch
from torch.nn import functional as F

INPUTS = ("Q", "K", "V", "ADT", "DT", "Trap", "Q_bias", "K_bias", "Angles", "D", "Z")


def reference_scan(Q, K, V, ADT, DT, Trap, Q_bias, K_bias, Angles, D, Z):
    # Cast at the same input boundary as mamba3_siso_combined. Compute the
    # trapezoidal and rotary terms in double precision, including the VJP.
    # The caller supplies already rounded inputs with float64 gradient leaves.
    dt = DT.double().transpose(1, 2)
    trap = Trap.transpose(1, 2).sigmoid()
    heads = V.size(2)
    q = Q.repeat_interleave(heads // Q.size(2), dim=2) + Q_bias.double()
    k = K.repeat_interleave(heads // K.size(2), dim=2) + K_bias.double()
    theta = (Angles.tanh() * math.pi * dt.unsqueeze(-1)).cumsum(1)

    def rotate(x):
        pair = x[..., : 2 * theta.size(-1)].unflatten(-1, (-1, 2))
        a, b = pair.unbind(-1)
        rot = torch.stack(
            (a * theta.cos() - b * theta.sin(), b * theta.cos() + a * theta.sin()), -1
        )
        return torch.cat((rot.flatten(-2), x[..., 2 * theta.size(-1) :]), -1)

    gamma = dt * trap
    next_gamma = F.pad((dt * (1 - trap))[:, 1:], (0, 0, 0, 1))
    prefix = ADT.double().cumsum(-1)
    decay = prefix.unsqueeze(-1) - prefix.unsqueeze(-2)
    past = torch.ones_like(decay[0, 0], dtype=torch.bool).tril(-1)
    decay = decay.masked_fill(~past, -torch.inf).exp()
    weights = torch.einsum("bthd,bshd->bhts", rotate(q), rotate(k))
    weights = weights * decay * (gamma + next_gamma).transpose(1, 2).unsqueeze(-2)
    readout = torch.einsum("bhts,bshp->bthp", weights, V)
    diagonal = (q * k).sum(-1) * gamma + D.double()
    return (readout + diagonal.unsqueeze(-1) * V) * F.silu(Z)


def finite(tensors):
    return bool(torch.stack([v.isfinite().all() for v in tensors]).all())


def guarded_scan(native, record):
    class VisualScan(torch.autograd.Function):
        @staticmethod
        def forward(ctx, options, *values):
            with torch.enable_grad():
                inner = [v.detach().requires_grad_() for v in values]
                result = native(**dict(zip(INPUTS, inner)), **options)
            ctx.save_for_backward(*inner, result)
            return result.detach()

        @staticmethod
        def backward(ctx, upstream):
            *values, result = ctx.saved_tensors
            grad = torch.autograd.grad(result, values, upstream)
            if not finite(grad):
                if not finite([*values, result, upstream]):
                    raise FloatingPointError(
                        "Nonfinite visual scan input, output or upstream gradient"
                    )
                bad = [k for k, g in zip(INPUTS, grad) if not g.isfinite().all()]
                with torch.enable_grad():
                    # Keep the rounded bf16 input values but avoid rounding the
                    # recovered VJP through bf16 on its way back to the fp32 cell.
                    rounded = {"Q", "K", "V", "Trap", "Angles", "Z"}
                    wide = [
                        (v.detach().bfloat16() if k in rounded else v.detach())
                        .double()
                        .requires_grad_()
                        for k, v in zip(INPUTS, values)
                    ]
                    ref = reference_scan(*wide)
                    grad64 = torch.autograd.grad(ref, wide, upstream.double())
                grad = [g.to(v.dtype) for g, v in zip(grad64, values)]
                record(bad, values, upstream, result, ref.detach(), grad)
                if not finite([ref, *grad]):
                    raise FloatingPointError("Nonfinite reference visual scan or gradients")
            return (None, *grad)

    def compute(**kwargs):
        if not torch.is_grad_enabled():
            return native(**kwargs)
        values = [kwargs.pop(k) for k in INPUTS]
        if (
            kwargs.get("cu_seqlens") is not None
            or kwargs.get("Input_States") is not None
            or kwargs.get("return_final_states")
        ):
            raise ValueError("The soft ordinal visual scan expects batched independent sequences")
        return VisualScan.apply(kwargs, *values)

    return compute


def install(model, out):
    cell = model.layers[0].cells["visual"]

    def record(bad, values, upstream, actual, ref, grads):
        # Keep the first failing call for exact replay, including its incoming derivative.
        path = out / "first_nonfinite_visual_backward.pt"
        if not path.exists():
            torch.save(
                dict(
                    inputs=dict(zip(INPUTS, [v.detach().cpu() for v in values])),
                    upstream=upstream.detach().cpu(),
                ),
                path,
            )
        with (out / "visual_backward_recovery.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    dict(
                        nonfinite_native=bad,
                        reference_finite=finite([ref, *grads]),
                        sequence_length=values[0].size(1),
                    )
                )
                + "\n"
            )

    cell.scan = guarded_scan(cell.scan, record)
