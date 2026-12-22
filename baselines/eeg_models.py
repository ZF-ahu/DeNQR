"""End-to-end EEG deep learning and frozen foundation-model MIL baselines (Table II).

Includes:
  - EEGNet (Lawhern et al., 2018) via braindecode
  - ShallowFBCSPNet (Schirrmeister et al., 2017) via braindecode
  - EEGConformer (Song et al., 2023) via braindecode
  - Medformer (Wang et al., NeurIPS 2024)
  - LaBraM (MIL): Frozen pretrained LaBraM window embeddings + WindowMIL head
  - CBraMod (MIL): Frozen pretrained CBraMod regional window embeddings + WindowMIL head
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

from denqr.classifier import WindowMIL
from denqr.features import CBRAMOD_INPUT_ORDER, CHANNELS_17, REGIONS

CB_PERM = [CHANNELS_17.index(ch) for ch in CBRAMOD_INPUT_ORDER]
CB_REGION_GROUPS = [[CBRAMOD_INPUT_ORDER.index(ch) for ch in chs] for chs in REGIONS.values()]


class MedformerBlock(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.35):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(a)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class Medformer(nn.Module):
    """Medformer (Wang et al., NeurIPS 2024): Cross-channel multi-granularity patching + two-stage attention."""

    def __init__(
        self,
        n_chans: int = 17,
        n_times: int = 400,
        patch_lens: tuple[int, ...] = (10, 20, 40),
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.patch_lens = patch_lens
        self.projs = nn.ModuleList([nn.Linear(n_chans * p, d_model) for p in patch_lens])
        self.pos_embs = nn.ParameterList(
            [nn.Parameter(torch.randn(1, n_times // p, d_model) * 0.02) for p in patch_lens]
        )
        self.routers = nn.ParameterList([nn.Parameter(torch.randn(1, 1, d_model) * 0.02) for _ in patch_lens])
        self.intra_layers = nn.ModuleList(
            [nn.ModuleList([MedformerBlock(d_model, n_heads, dropout) for _ in patch_lens]) for _ in range(n_layers)]
        )
        self.inter_layers = nn.ModuleList([MedformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.LayerNorm(len(patch_lens) * d_model),
            nn.Dropout(dropout),
            nn.Linear(len(patch_lens) * d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        streams = []
        for idx, p in enumerate(self.patch_lens):
            m = t // p
            tok = x.reshape(b, c, m, p).permute(0, 2, 1, 3).reshape(b, m, c * p)
            tok = self.projs[idx](tok) + self.pos_embs[idx]
            r = self.routers[idx].expand(b, -1, -1)
            streams.append(torch.cat([r, tok], dim=1))

        for intra_list, inter_blk in zip(self.intra_layers, self.inter_layers):
            updated = [blk(st) for blk, st in zip(intra_list, streams)]
            r_stack = torch.cat([st[:, :1, :] for st in updated], dim=1)
            r_inter = inter_blk(r_stack)
            streams = [torch.cat([r_inter[:, g : g + 1, :], st[:, 1:, :]], dim=1) for g, st in enumerate(updated)]

        rep = torch.cat([st[:, 0, :] for st in streams], dim=1)
        return self.head(rep)


class LaBraMFrozenMIL(nn.Module):
    """LaBraM (MIL) baseline (Table II): Frozen pretrained LaBraM encoder + Gated-Attention MIL head."""

    def __init__(
        self,
        pretrained_id_or_path: str | Path = "braindecode/labram-pretrained",
        extra_dim: int = 2,
        dropout: float = 0.35,
        ch_names: list[str] | None = None,
    ):
        super().__init__()
        from braindecode.models import Labram  # optional dependency

        self.ch_names = list(ch_names or CHANNELS_17)
        base = Labram.from_pretrained(str(pretrained_id_or_path))
        sp = base.patch_embed[0]
        sp.n_times = 400
        sp.n_patchs = 2
        base.temporal_embedding = nn.Parameter(base.temporal_embedding[:, :3, :].detach().clone())
        self.backbone = copy.deepcopy(base).eval()
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.mil_head = WindowMIL(in_dim=200, hid_dim=64, attn_dim=32, extra_dim=extra_dim, dropout=dropout)

    @torch.no_grad()
    def extract_window_embeddings(self, x_windows: torch.Tensor) -> torch.Tensor:
        """Encode (B, W, 17, 400) scaled EEG windows into (B, W, 200) frozen LaBraM features."""
        b, w, c, t = x_windows.shape
        feats = self.backbone.forward_features(x_windows.reshape(b * w, c, t), ch_names=self.ch_names)
        return feats.reshape(b, w, -1)

    def forward(self, x_windows: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        emb = self.extract_window_embeddings(x_windows)
        return self.mil_head(emb, extra)


class CBraModFrozenMIL(nn.Module):
    """CBraMod (MIL) baseline (Table II): Frozen pretrained CBraMod regional encoder + Gated-Attention MIL head."""

    def __init__(
        self,
        cbramod_repo_dir: str | Path,
        weights_path: str | Path,
        extra_dim: int = 2,
        dropout: float = 0.35,
    ):
        super().__init__()
        repo_str = str(Path(cbramod_repo_dir))
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        from models import cbramod  # type: ignore

        self.backbone = cbramod.CBraMod().float()
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.backbone.load_state_dict(state, strict=True)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.mil_head = WindowMIL(in_dim=1000, hid_dim=64, attn_dim=32, extra_dim=extra_dim, dropout=dropout)

    @torch.no_grad()
    def extract_window_embeddings(self, x_windows_v: torch.Tensor) -> torch.Tensor:
        """Encode (B, W, 17, 400) EEG windows (in Volts) into (B, W, 1000) frozen regional features."""
        b, w, c, t = x_windows_v.shape
        flat = x_windows_v.reshape(b * w, c, t)[:, CB_PERM, :] * 10000.0
        patch = flat.reshape(b * w, len(CB_PERM), 2, 200)
        feats = self.backbone.encoder(self.backbone.patch_embedding(patch, None))
        pooled = torch.cat([feats[:, grp].mean(dim=(1, 2)) for grp in CB_REGION_GROUPS], dim=1)
        return pooled.reshape(b, w, -1)

    def forward(self, x_windows_v: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        emb = self.extract_window_embeddings(x_windows_v)
        return self.mil_head(emb, extra)


def build_eeg_baseline(name: str, n_chans: int = 17, n_times: int = 400, **kwargs) -> nn.Module:
    """Factory for EEG deep learning and foundation-model baselines reported in Table II."""
    key = name.lower()
    if key == "medformer":
        return Medformer(n_chans=n_chans, n_times=n_times, **kwargs)
    if key == "labram":
        return LaBraMFrozenMIL(**kwargs)
    if key == "cbramod":
        return CBraModFrozenMIL(**kwargs)

    from braindecode.models import EEGConformer, EEGNet, ShallowFBCSPNet

    if key == "eegnet":
        return EEGNet(n_chans=n_chans, n_outputs=1, n_times=n_times, **kwargs)
    if key in ("shallowconvnet", "shallowfbcspnet"):
        return ShallowFBCSPNet(n_chans=n_chans, n_outputs=1, n_times=n_times, **kwargs)
    if key == "eegconformer":
        return EEGConformer(n_chans=n_chans, n_outputs=1, n_times=n_times, **kwargs)
    raise ValueError(f"Unknown EEG baseline model: {name}")
