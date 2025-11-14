from __future__ import annotations
from typing import Dict, Optional, Any
import torch
import torch.nn as nn

# PyG building blocks (imports may raise if PyG missing)
try:
    from torch_geometric.nn import HGTConv, Linear, SAGEConv, HeteroConv, GATv2Conv
except Exception:
    # Some of these may be missing in older / partial installs of PyG.
    HGTConv = None
    Linear = None
    SAGEConv = None
    HeteroConv = None
    GATv2Conv = None

# Optional ViT encoder (only used if use_vit=True when constructing model)
try:
    from transformers import ViTModel
except Exception:
    ViTModel = None


class NodeTypeProjector(nn.Module):
    def __init__(self, in_dims: Dict[str, int], hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        if Linear is None:
            raise ImportError("torch_geometric Linear required")
        self.proj = nn.ModuleDict()
        for ntype, in_dim in in_dims.items():
            self.proj[ntype] = nn.Sequential(
                Linear(in_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )

    def forward(self, x_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out = {}
        for ntype, x in x_dict.items():
            if ntype in self.proj:
                out[ntype] = self.proj[ntype](x)
            else:
                out[ntype] = x
        return out


class HGTBackbone(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, num_layers: int, metadata: Any, dropout: float = 0.1):
        super().__init__()
        if HGTConv is None:
            raise ImportError("torch_geometric HGTConv required for HGTBackbone")
        self.layers = nn.ModuleList(
            HGTConv(in_channels=hidden_dim, out_channels=hidden_dim, metadata=metadata, heads=num_heads)
            for _ in range(num_layers)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_dict: Dict[str, torch.Tensor], edge_index_dict: Dict):
        for conv in self.layers:
            out = conv(x_dict, edge_index_dict)
            # preserve missing node types
            for ntype, old in x_dict.items():
                if ntype not in out:
                    out[ntype] = old
            x_dict = {k: self.dropout(torch.relu(v)) for k, v in out.items()}
        return x_dict


class SAGEBackbone(nn.Module):
    def __init__(self, hidden_dim: int, num_layers: int, metadata: Any, dropout: float = 0.1):
        super().__init__()
        if HeteroConv is None or SAGEConv is None:
            raise ImportError("torch_geometric HeteroConv/SAGEConv required for SAGEBackbone")
        node_types, edge_types = metadata
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            convs = {et: SAGEConv((hidden_dim, hidden_dim), hidden_dim) for et in edge_types}
            self.layers.append(HeteroConv(convs, aggr="sum"))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_dict: Dict[str, torch.Tensor], edge_index_dict: Dict):
        for layer in self.layers:
            out = layer(x_dict, edge_index_dict)
            for ntype, old in x_dict.items():
                if ntype not in out:
                    out[ntype] = old
            x_dict = {k: self.dropout(torch.relu(v)) for k, v in out.items()}
        return x_dict


class GATv2Backbone(nn.Module):
    """
    Heterogeneous GATv2 backbone implemented via HeteroConv over edge types,
    where each edge type uses a GATv2Conv.
    """
    def __init__(self, hidden_dim: int, num_heads: int, num_layers: int, metadata: Any, dropout: float = 0.1):
        super().__init__()
        if HeteroConv is None or GATv2Conv is None:
            raise ImportError("torch_geometric HeteroConv/GATv2Conv required for GATv2Backbone")
        node_types, edge_types = metadata
        self.layers = nn.ModuleList()
        # We will produce hidden_dim outputs. With heads>1 we set concat=False so output size equals hidden_dim.
        for _ in range(num_layers):
            convs = {}
            for et in edge_types:
                # Use (in_channels, in_channels) for source/target feature pair
                # Set concat=False so output per node is hidden_dim (not hidden_dim*heads)
                convs[et] = GATv2Conv((hidden_dim, hidden_dim), hidden_dim, heads=num_heads, concat=False)
            self.layers.append(HeteroConv(convs, aggr="sum"))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_dict: Dict[str, torch.Tensor], edge_index_dict: Dict):
        for layer in self.layers:
            out = layer(x_dict, edge_index_dict)
            # preserve missing types
            for ntype, old in x_dict.items():
                if ntype not in out:
                    out[ntype] = old
            # activation + dropout
            x_dict = {k: self.dropout(torch.relu(v)) for k, v in out.items()}
        return x_dict


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention for per-news vectors.
    Accepts text: [N, D], image: [N, D] (or returns zeros if missing).
    Produces an attended vector [N, D].
    """
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.heads = max(1, heads)
        self.dim = dim
        self.head_dim = dim // self.heads if dim % self.heads == 0 else (dim // self.heads)
        self.scale = (self.head_dim) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        if text is None and image is None:
            raise ValueError("Both modalities None in CrossModalAttention")
        if text is None:
            return torch.zeros_like(image)
        if image is None:
            return torch.zeros_like(text)

        N, D = text.shape
        H = self.heads
        Dh = self.head_dim

        q = self.q(text).view(N, H, Dh)       # [N, H, Dh]
        k = self.k(image).view(N, H, Dh)      # [N, H, Dh]
        v = self.v(image).view(N, H, Dh)      # [N, H, Dh]

        attn_scores = (q * k).sum(dim=-1) * self.scale  # [N, H]
        attn_weights = torch.softmax(attn_scores, dim=-1).unsqueeze(-1)  # [N, H, 1]
        v_weighted = (attn_weights * v).sum(dim=1)  # [N, Dh]

        v_cat = v_weighted.view(N, Dh)
        out = self.out(v_cat.repeat(1, int(D / max(1, Dh)))) if Dh != D else self.out(v_weighted)
        out = self.dropout(out)
        return out


class MLPDetector(nn.Module):
    def __init__(self, hidden_dim: int, num_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AMLKGFD(nn.Module):
    def __init__(
        self,
        in_dims: Dict[str, int],
        hidden_dim: int = 128,
        num_heads: int = 2,
        num_layers: int = 2,
        metadata: Any = None,
        backend: str = "hgt",
        news_extra_dim: int = 0,
        proj_dim: int = 256,
        dropout: float = 0.1,
        use_vit: bool = False,
        vit_model_name: str = "google/vit-base-patch16-224",
        num_classes: int = 2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.proj_dim = proj_dim
        self.use_vit = use_vit

        # 1) Project heterogeneous input dims -> hidden_dim
        self.projector = NodeTypeProjector(in_dims, hidden_dim, dropout)

        # 2) Projection heads for external text/image features -> proj_dim
        txt_in = in_dims.get("news", proj_dim)
        self.txt_proj = nn.Sequential(
            nn.Linear(txt_in, proj_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.img_proj = nn.Sequential(
            nn.Linear(news_extra_dim if news_extra_dim > 0 else proj_dim, proj_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # 3) Optional ViT
        if use_vit:
            if ViTModel is None:
                raise ImportError("transformers.ViTModel not available; install transformers")
            self.vit = ViTModel.from_pretrained(vit_model_name)
            vit_out = self.vit.config.hidden_size
            self.img_proj = nn.Sequential(nn.Linear(vit_out, proj_dim), nn.ReLU(inplace=True), nn.Dropout(dropout))
        else:
            self.vit = None

        # 4) Image relevance gate
        self.img_gate = nn.Sequential(
            nn.Linear(proj_dim, max(8, proj_dim // 4)),
            nn.ReLU(inplace=True),
            nn.Linear(max(8, proj_dim // 4), 1),
            nn.Sigmoid(),
        )

        # 5) Cross-modal attention
        self.cross_attn = CrossModalAttention(proj_dim, heads=max(1, num_heads), dropout=dropout)

        # 6) Fusion MLP: proj_dim -> hidden_dim
        self.fuse_mlp = nn.Sequential(
            nn.Linear(proj_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # 7) GNN backbone selection
        backend = (backend or "hgt").lower()
        if backend == "hgt":
            if HGTConv is None:
                raise ImportError("HGT backend requested but HGTConv not available in torch_geometric")
            self.backbone = HGTBackbone(hidden_dim=hidden_dim, num_heads=num_heads, num_layers=num_layers, metadata=metadata, dropout=dropout)
        elif backend == "sage":
            if HeteroConv is None or SAGEConv is None:
                raise ImportError("SAGE backend requested but HeteroConv/SAGEConv not available in torch_geometric")
            self.backbone = SAGEBackbone(hidden_dim=hidden_dim, num_layers=num_layers, metadata=metadata, dropout=dropout)
        elif backend == "gatv2":
            if HeteroConv is None or GATv2Conv is None:
                raise ImportError("GATv2 backend requested but HeteroConv/GATv2Conv not available in torch_geometric")
            self.backbone = GATv2Backbone(hidden_dim=hidden_dim, num_heads=num_heads, num_layers=num_layers, metadata=metadata, dropout=dropout)
        else:
            raise ValueError(f"Unsupported backend: {backend}. Choose 'hgt', 'sage' or 'gatv2'.")

        # 8) Detector head
        self.detector = MLPDetector(hidden_dim, num_classes=num_classes, dropout=dropout)

    def forward(self, x_dict: Dict[str, torch.Tensor], edge_index_dict: Dict, news_text_extra: Optional[torch.Tensor] = None, news_image_extra: Optional[torch.Tensor] = None):
        device = next(self.parameters()).device

        # 1) Project graph features
        x_proj = self.projector(x_dict)

        # 2) Prepare text_proj_out
        text_proj_out = None
        if news_text_extra is not None:
            if not isinstance(news_text_extra, torch.Tensor):
                news_text_extra = torch.from_numpy(news_text_extra)
            news_text_extra = news_text_extra.to(device).float()
            text_proj_out = self.txt_proj(news_text_extra)  # [N_news, proj_dim]

        # 3) Prepare img_proj_out
        img_proj_out = None
        if self.vit is not None and news_image_extra is not None and getattr(news_image_extra, "dim", lambda: 0)() == 4:
            vit_out = self.vit(pixel_values=news_image_extra.to(device)).last_hidden_state[:, 0, :]
            img_proj_out = self.img_proj(vit_out)
        elif news_image_extra is not None:
            if not isinstance(news_image_extra, torch.Tensor):
                news_image_extra = torch.from_numpy(news_image_extra)
            news_image_extra = news_image_extra.to(device).float()
            img_proj_out = self.img_proj(news_image_extra)

        # 4) Fusion
        if text_proj_out is not None and img_proj_out is not None:
            gate = self.img_gate(img_proj_out)  # [N,1]
            img_filtered = img_proj_out * gate
            attn_out = self.cross_attn(text_proj_out, img_filtered)  # [N, proj_dim]
            fused = self.fuse_mlp(attn_out)  # -> hidden_dim
            if "news" not in x_proj:
                raise KeyError("'news' missing in x_dict for fusion")
            x_proj["news"] = x_proj["news"] + fused
        elif text_proj_out is not None:
            fused = self.fuse_mlp(text_proj_out)
            x_proj["news"] = x_proj["news"] + fused
        elif img_proj_out is not None:
            fused = self.fuse_mlp(img_proj_out)
            x_proj["news"] = x_proj["news"] + fused

        # 5) Run GNN backbone
        x_out = self.backbone(x_proj, edge_index_dict)

        if "news" not in x_out:
            raise KeyError("'news' type missing after GNN backbone")

        logits = self.detector(x_out["news"])
        return logits, x_out