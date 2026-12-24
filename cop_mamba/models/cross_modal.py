"""Cross-modal Mamba-3. The target controls the query and dynamics.
The two source streams share routing weights for keys and values unless E6 is enabled.
Adapted from Mamba-3, Dao AI Lab and Goombalab. See third_party/mamba/LICENSE.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined


class CrossMamba3Cell(nn.Module):
    """One Mamba-3 cell per target modality.

    The target supplies the query, time constants, gate and rotation angles.
    The source projections use shared weights by default. E6 supplies separate
    weights for the value mixture.
    """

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
        modality_keys: Tuple[str, str, str] = ("audio", "visual", "lexical"),
        v_self_ratio: float = 0.0,
        device=None,
        dtype=None,
    ):
        """v_self_ratio controls the fraction of target values. COP-Mamba uses zero."""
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
        self.scan = mamba3_siso_combined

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

        self.modality_keys = modality_keys
        self.num_modalities = len(modality_keys)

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

        # ---------- B (=K) 和 V (=x) 投影: 每个源模态各一套 ----------
        d_b = d_state * self.num_bc_heads * self.mimo_rank
        self.b_projs = nn.ModuleDict(
            {m: nn.Linear(d_model, d_b, bias=False, **factory_kwargs) for m in modality_keys}
        )
        self.v_projs = nn.ModuleDict(
            {
                m: nn.Linear(d_model, self.d_inner, bias=False, **factory_kwargs)
                for m in modality_keys
            }
        )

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

        # ---------- B / C bias (沿用 Mamba3) ----------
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

    # ------------------------------------------------------------------------
    def forward(
        self,
        u_tgt: torch.Tensor,
        u_src0: torch.Tensor,
        u_src1: torch.Tensor,
        w_src: torch.Tensor,
        src_keys: Tuple[str, str],
        cu_seqlens: torch.Tensor = None,
        *,
        w_value: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            u_tgt:   (B, L, d_model)    目标模态特征 -> z, ctrl, C(Q)
            u_src0:  (B, L, d_model)
            u_src1:  (B, L, d_model)
            w_src:   (B, L, 2)          softmax 后的源权重 (来自 weight_net)
            src_keys: ("src0_name", "src1_name")
            cu_seqlens: 与 Mamba3 一致 (可选, 用于变长序列)
            w_value: (B, L, 2)          E6 的值路由权重，默认沿用 w_src
        Returns:
            out_tgt: (B, L, d_model)
        """
        batch, seqlen, _ = u_tgt.shape
        s0_key, s1_key = src_keys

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
        # x_default: tgt 自身的 V 候选, 形状与 src 加权 V 一致 (B, L, H, P)
        # 当 v_self_ratio > 0 时, 与 src 加权 V 做凸组合
        if self.v_self_ratio > 0.0:
            x_default = rearrange(x_default, "b l (h p) -> b l h p", p=self.headdim)

        # ---------------- 2) tgt 出 C (Q) ----------------
        C = self.c_proj_tgt(u_tgt)
        C = rearrange(C, "b l (r g n) -> b l r g n", r=self.mimo_rank, g=self.num_bc_heads)

        # ---------------- 3) src 加权出 B (K) 和 V (x) ----------------
        w0 = w_src[..., 0:1]
        w1 = w_src[..., 1:2]
        # B (K)
        B0 = self.b_projs[s0_key](u_src0)
        B1 = self.b_projs[s1_key](u_src1)
        B = w0 * B0 + w1 * B1
        B = rearrange(B, "b l (r g n) -> b l r g n", r=self.mimo_rank, g=self.num_bc_heads)
        # V (x)
        if w_value is not None:
            w0, w1 = w_value[..., 0:1], w_value[..., 1:2]
        V0 = self.v_projs[s0_key](u_src0)
        V1 = self.v_projs[s1_key](u_src1)
        x = w0 * V0 + w1 * V1
        x = rearrange(x, "b l (h p) -> b l h p", p=self.headdim)
        # 可选的目标模态 V 分量
        if self.v_self_ratio > 0.0:
            x = self.v_self_ratio * x_default + (1.0 - self.v_self_ratio) * x

        # ---------------- 4) ADT / DT (沿用 Mamba3) ----------------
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

        # ---------------- 6) Mamba-3 kernel (沿用 Mamba3.forward) ----------------
        y = self.scan(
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


# ============================================================================
# CoupledMamba3Fork: 三模态 cross-modal 主模块
# ============================================================================
class CoupledMamba3Fork(nn.Module):
    """
    Three parallel CrossMamba3Cell instances, one per target modality.
    """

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
        # GCMN 三流门控融合 (CAGMamba 对齐)
        use_gcmn_gate: bool = False,
        device=None,
        dtype=None,
        independent_kv: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.modalities = ("audio", "visual", "lexical")
        self.num_modalities = len(self.modalities)
        self.use_gcmn_gate = use_gcmn_gate

        cell_kwargs = dict(
            d_model=d_model,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            ngroups=ngroups,
            rope_fraction=rope_fraction,
            dt_min=dt_min,
            dt_max=dt_max,
            dt_init_floor=dt_init_floor,
            A_floor=A_floor,
            is_outproj_norm=is_outproj_norm,
            chunk_size=chunk_size,
            modality_keys=self.modalities,
            v_self_ratio=v_self_ratio,
            device=device,
            dtype=dtype,
        )

        # 每个 tgt 模态一个 cell
        self.cells = nn.ModuleDict({tgt: CrossMamba3Cell(**cell_kwargs) for tgt in self.modalities})

        # 动态源权重网络
        self.weight_nets = nn.ModuleDict(
            {
                tgt: nn.Sequential(
                    nn.Linear(self.num_modalities * d_model, d_model),
                    nn.Tanh(),
                    nn.Linear(d_model, 2),
                )
                for tgt in self.modalities
            }
        )

        # 残差 + LN
        self.layer_norms = nn.ModuleDict({m: nn.LayerNorm(d_model) for m in self.modalities})

        # GCMN 三流门控融合
        if use_gcmn_gate:
            from .gcmn_fusion import GCMNFusionModule

            self.gcmn = GCMNFusionModule(d_model=d_model)
        else:
            self.gcmn = None

        # E6 unties only the last projection. Copying preserves both the initial
        # routing function and the RNG state used to initialize subsequent layers.
        self.independent_kv = independent_kv
        self.value_heads = None
        if independent_kv:
            self.value_heads = nn.ModuleDict(
                {tgt: deepcopy(self.weight_nets[tgt][-1]) for tgt in self.modalities}
            )

    def _src_keys_for(self, tgt: str) -> Tuple[str, str]:
        return tuple(m for m in self.modalities if m != tgt)  # type: ignore

    def forward(
        self,
        x_audio: torch.Tensor,
        x_visual: torch.Tensor,
        x_lexical: torch.Tensor,
        cu_seqlens: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats: Dict[str, torch.Tensor] = {
            "audio": x_audio,
            "visual": x_visual,
            "lexical": x_lexical,
        }
        outs: Dict[str, torch.Tensor] = {}

        for tgt in self.modalities:
            s0_key, s1_key = self._src_keys_for(tgt)
            u_tgt = feats[tgt]
            u_s0 = feats[s0_key]
            u_s1 = feats[s1_key]

            # 动态源权重
            inputs = torch.cat([u_tgt, u_s0, u_s1], dim=-1)
            router = self.weight_nets[tgt]
            cell_kwargs = dict(cu_seqlens=cu_seqlens)
            if self.independent_kv:
                hidden = router[1](router[0](inputs))
                w_logits = router[2](hidden)
                cell_kwargs["w_value"] = F.softmax(self.value_heads[tgt](hidden), dim=-1)
            else:
                w_logits = router(inputs)
            w_src = F.softmax(w_logits, dim=-1)  # (B, L, 2)

            # cross-modal cell
            y = self.cells[tgt](u_tgt, u_s0, u_s1, w_src, (s0_key, s1_key), **cell_kwargs)

            # 残差 + LN
            outs[tgt] = self.layer_norms[tgt](y + u_tgt)

        # GCMN 三流门控融合
        if self.gcmn is not None:
            cross_l = outs["lexical"]
            cross_a = outs["audio"]
            cross_v = outs["visual"]
            # 原始 ISM 特征也传入 (用于单模态保留路径)
            raw_l = feats["lexical"] if "lexical" in feats else cross_l
            raw_a = feats["audio"] if "audio" in feats else cross_a
            raw_v = feats["visual"] if "visual" in feats else cross_v
            out_l, out_a, out_v = self.gcmn(
                cross_l,
                cross_a,
                cross_v,
                raw_l,
                raw_a,
                raw_v,
            )
            outs["lexical"] = out_l
            outs["audio"] = out_a
            outs["visual"] = out_v

        return outs["audio"], outs["visual"], outs["lexical"]
