"""Pairwise Mamba-3 SISO cell for LMVD. The target supplies Q and the source supplies K and V.
Adapted from Mamba-3, Dao AI Lab and Goombalab. See third_party/mamba/LICENSE.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined


class PairwiseCrossMamba3Cell(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 128,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        rope_fraction: float = 0.5,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        A_floor: float = 1e-4,
        is_outproj_norm: bool = False,
        chunk_size: int = 64,
        v_self_ratio: float = 0.0,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        assert 0.0 <= float(v_self_ratio) <= 1.0, f"v_self_ratio 必须 ∈ [0,1], got {v_self_ratio}"
        self.v_self_ratio = float(v_self_ratio)

        # ---------- 与 Mamba3.__init__ 完全一致的超参 ----------
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.headdim = headdim
        self.chunk_size = chunk_size
        self.A_floor = A_floor
        self.is_outproj_norm = is_outproj_norm
        self.mimo_rank = 1
        self.d_inner = int(expand * d_model)
        assert (
            self.d_inner % headdim == 0
        ), f"d_inner ({self.d_inner}) 必须能被 headdim ({headdim}) 整除"
        self.nheads = self.d_inner // headdim
        self.num_bc_heads = ngroups

        # RoPE
        assert rope_fraction in [0.5, 1.0]
        self.rotary_dim_divisor = int(2 / rope_fraction)
        self.split_tensor_size = int(d_state * rope_fraction)
        if self.split_tensor_size % 2 != 0:
            self.split_tensor_size -= 1
        self.num_rope_angles = self.split_tensor_size // 2
        assert self.num_rope_angles > 0

        # ---------- in_proj 拆分: tgt 部分 (z + ctrl) ----------
        d_tgt_proj = (
            2 * self.d_inner  # z + x_tgt_default
            + 3 * self.nheads  # dd_dt + dd_A + trap
            + self.num_rope_angles  # angles
        )
        self.in_proj_tgt = nn.Linear(d_model, d_tgt_proj, bias=False, **factory_kwargs)

        # ---------- C (=Q) 投影: 来自 tgt ----------
        d_c = d_state * self.num_bc_heads * self.mimo_rank
        self.c_proj_tgt = nn.Linear(d_model, d_c, bias=False, **factory_kwargs)

        # ---------- B (=K) 和 V (=x) 投影: 来自单一源 src ----------
        d_b = d_state * self.num_bc_heads * self.mimo_rank
        self.b_proj_src = nn.Linear(d_model, d_b, bias=False, **factory_kwargs)
        self.v_proj_src = nn.Linear(d_model, self.d_inner, bias=False, **factory_kwargs)

        # ---------- dt_bias (与 Mamba3.__init__ 完全一致) ----------
        _dt = torch.exp(
            torch.rand(self.nheads, device=device, dtype=torch.float32)
            * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        _dt = torch.clamp(_dt, min=dt_init_floor)
        _dt_bias = _dt + torch.log(-torch.expm1(-_dt))
        self.dt_bias = nn.Parameter(_dt_bias, requires_grad=True)
        self.dt_bias._no_weight_decay = True

        self.B_bias = nn.Parameter(
            1
            + torch.zeros(
                (self.nheads, self.mimo_rank, d_state), dtype=torch.float32, device=device
            ),
            requires_grad=True,
        )
        self.C_bias = nn.Parameter(
            1
            + torch.zeros(
                (self.nheads, self.mimo_rank, d_state), dtype=torch.float32, device=device
            ),
            requires_grad=True,
        )

        # ---------- B / C RMSNormGated ----------
        assert RMSNormGated is not None, "请安装 mamba_ssm 以获取 RMSNormGated"
        self.B_norm = RMSNormGated(d_state, eps=1e-5, **factory_kwargs)
        self.C_norm = RMSNormGated(d_state, eps=1e-5, **factory_kwargs)

        # ---------- D 跳连 ----------
        self.D = nn.Parameter(torch.ones(self.nheads, device=device))
        self.D._no_weight_decay = True

        # ---------- 输出 RMSNormGated (可选) ----------
        if self.is_outproj_norm:
            self.norm = RMSNormGated(
                self.d_inner,
                eps=1e-5,
                norm_before_gate=True,
                group_size=headdim,
                **factory_kwargs,
            )

        # ---------- out_proj ----------
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False, **factory_kwargs)

    def forward(
        self,
        u_tgt: torch.Tensor,
        u_src: torch.Tensor,
        cu_seqlens: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            u_tgt: (B, L, d_model)  目标模态特征 -> z, ctrl, C(Q)
            u_src: (B, L, d_model)  单一源模态特征 -> B(K), x(V)
        Returns:
            out:   (B, L, d_model)
        """
        batch, seqlen, _ = u_tgt.shape

        # ---------------- 1) tgt 出 z + 默认 x + 控制信号 ----------------
        proj_t = self.in_proj_tgt(u_tgt)
        z, x_default, dd_dt, dd_A, trap, angles = torch.split(
            proj_t,
            [
                self.d_inner,
                self.d_inner,
                self.nheads,
                self.nheads,
                self.nheads,
                self.num_rope_angles,
            ],
            dim=-1,
        )
        z = rearrange(z, "b l (h p) -> b l h p", p=self.headdim)
        if self.v_self_ratio > 0.0:
            x_default = rearrange(x_default, "b l (h p) -> b l h p", p=self.headdim)

        # ---------------- 2) tgt 出 C (Q) ----------------
        C = self.c_proj_tgt(u_tgt)
        C = rearrange(C, "b l (r g n) -> b l r g n", r=self.mimo_rank, g=self.num_bc_heads)

        # ---------------- 3) src 出 B (K) 和 V (x) ----------------
        B = self.b_proj_src(u_src)
        B = rearrange(B, "b l (r g n) -> b l r g n", r=self.mimo_rank, g=self.num_bc_heads)

        x = self.v_proj_src(u_src)
        x = rearrange(x, "b l (h p) -> b l h p", p=self.headdim)

        if self.v_self_ratio > 0.0:
            x = self.v_self_ratio * x_default + (1.0 - self.v_self_ratio) * x

        _A = -F.softplus(dd_A.to(torch.float32))
        _A = torch.clamp(_A, max=-self.A_floor)
        DT = F.softplus(dd_dt + self.dt_bias)
        ADT = _A * DT
        DT = rearrange(DT, "b l n -> b n l")
        ADT = rearrange(ADT, "b l n -> b n l")
        trap = rearrange(trap, "b l h -> b h l")
        angles = angles.unsqueeze(-2).expand(-1, -1, self.nheads, -1).to(torch.float32)

        # ---------------- 5) RMSNormGated on B and C ----------------
        B = self.B_norm(B)
        C = self.C_norm(C)

        y = mamba3_siso_combined(
            Q=C.squeeze(2),
            K=B.squeeze(2),
            V=x,
            ADT=ADT,
            DT=DT,
            Trap=trap,
            Q_bias=self.C_bias.squeeze(1),
            K_bias=self.B_bias.squeeze(1),
            Angles=angles,
            D=self.D,
            Z=z if not self.is_outproj_norm else None,
            chunk_size=self.chunk_size,
            Input_States=None,
            return_final_states=False,
            cu_seqlens=cu_seqlens,
        )
        y = rearrange(y, "b l h p -> b l (h p)")
        if self.is_outproj_norm:
            z_e = rearrange(z, "b l h p -> b l (h p)")
            y = self.norm(y, z_e)

        # ---------------- 7) out_proj ----------------
        out = self.out_proj(y.to(x.dtype))
        return out
