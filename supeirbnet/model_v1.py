"""Sup-EirbNet v1 (première itération, conservée pour reproduire les mesures du rapport).

Notation (tenseurs NCHW, images RGB dans [0, 1]) :

    x_t      ∈ R^{B×3×H×W}       image basse résolution courante
    x_{t-1}  ∈ R^{B×3×H×W}       image basse résolution précédente
    h_{t-1}  ∈ R^{B×M×H×W}       mémoire temporelle (état récurrent, résolution LR)
    y_t      ∈ R^{B×3×sH×sW}     sortie haute résolution, s ∈ {2, 3, 4}

1. Descripteur de contenu, sans paramètre (luminance Y, BT.601) :
       G = |S_x * Y| + |S_y * Y|                (Sobel)
       V = A(Y²) − A(Y)²                        (variance locale, A = moyenne 3×3)
       D = |Y_t − Y_{t−1}|                      (différence temporelle)
       d = [Y, G, V, D] ∈ R^{B×4×H×W}

2. Caractéristiques superficielles : f_0 = W_in * x_t          (C canaux)

3. Routeur global, partagé par tous les blocs (K = 3 experts) :
       m = softmax_k( W_r2 * ReLU(W_r1 * [d, f_0]) )   ∈ [0,1]^{B×3×H×W},  Σ_k m_k = 1

4. N blocs routés par le contenu (CRB), pour i = 1..N :
       u   = ReLU(W_s * f_{i−1})                                     conv 3×3
       E_1 = W_flat * u                                              conv 1×1 (zones uniformes)
       E_2 = W_tex  * u                                              conv 3×3 (textures)
       E_3 = W_pw * (K_v ⊛ (K_h ⊛ u))                                1×5 puis 5×1 en profondeur,
                                                                     puis 1×1 (contours orientés)
       f_i = f_{i−1} + Σ_k m_k ⊙ E_k

5. Mémoire temporelle à porte (variantes avec mémoire) :
       σ_s = exp(−softplus(β) · mean(D))         porte de changement de scène (scalaire par image)
       g   = sigmoid(W_g * [f_N, h_{t−1}, D]) · σ_s
       h_t = g ⊙ h_{t−1} + (1 − g) ⊙ tanh(W_φ * f_N)
       z   = f_N + W_o * h_t
   Sans mémoire : z = f_N.

6. Reconstruction sous-pixel autour d'une base bilinéaire :
       y_t = clamp( PixelShuffle_s(W_out * z) + Bilinear_s(x_t), 0, 1 )

Toutes les opérations (convolutions, convolutions en profondeur, softmax, sigmoid,
tanh, moyenne, PixelShuffle, Resize bilinéaire) s'exportent en ONNX (opset 17).
Les drapeaux d'ablation désactivent chaque composant séparément.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

LUMA = (0.299, 0.587, 0.114)


@dataclass(frozen=True)
class SupEirbConfig:
    channels: int = 24
    blocks: int = 3
    memory: int = 8          # canaux de mémoire M ; 0 = pas de mémoire temporelle
    router_hidden: int = 8
    scale: int = 2
    # Ablations
    use_router: bool = True       # False : poids égaux 1/3 pour les experts
    use_descriptor: bool = True   # False : le routeur ne voit que f_0
    experts: str = "routed"       # "routed" (3 experts) ou "plain" (un seul conv 3×3)
    base: str = "bilinear"        # "bilinear" ou "none"

    def to_dict(self):
        return asdict(self)


VARIANTS = {
    "tiny": SupEirbConfig(channels=24, blocks=3, memory=6, router_hidden=4),
    "fast": SupEirbConfig(channels=40, blocks=4, memory=16),
    "quality": SupEirbConfig(channels=56, blocks=6, memory=24, router_hidden=16),
}


def make_config(variant: str, scale: int, **overrides) -> SupEirbConfig:
    values = VARIANTS[variant].to_dict()
    values.update(scale=scale, **overrides)
    return SupEirbConfig(**values)


class ContentDescriptor(nn.Module):
    """d = [Y, |∇Y|, Var_3×3(Y), |Y_t − Y_{t−1}|] — opérations fixes, aucun paramètre."""

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4
        self.register_buffer("sobel", torch.stack([sobel_x, sobel_x.t()]).unsqueeze(1),
                             persistent=False)
        self.register_buffer("luma", torch.tensor(LUMA).view(1, 3, 1, 1), persistent=False)

    def luminance(self, x):
        return (x * self.luma).sum(dim=1, keepdim=True)

    def forward(self, x, previous):
        y = self.luminance(x)
        grad = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), self.sobel).abs().sum(1, True)
        mean = F.avg_pool2d(y, 3, 1, 1, count_include_pad=False)
        var = (F.avg_pool2d(y * y, 3, 1, 1, count_include_pad=False) - mean * mean).clamp_min(0)
        diff = (y - self.luminance(previous)).abs()
        return torch.cat([y, grad, var, diff], dim=1), diff


class ContentRoutedBlock(nn.Module):
    def __init__(self, channels: int, experts: str):
        super().__init__()
        self.experts = experts
        self.shared = nn.Conv2d(channels, channels, 3, padding=1)
        self.texture = nn.Conv2d(channels, channels, 3, padding=1)
        if experts == "routed":
            self.flat = nn.Conv2d(channels, channels, 1)
            self.edge_h = nn.Conv2d(channels, channels, (1, 5), padding=(0, 2), groups=channels)
            self.edge_v = nn.Conv2d(channels, channels, (5, 1), padding=(2, 0), groups=channels)
            self.edge_pw = nn.Conv2d(channels, channels, 1)

    def forward(self, f, masks):
        u = F.relu(self.shared(f))
        if self.experts == "plain":
            return f + self.texture(u)
        flat = self.flat(u)
        texture = self.texture(u)
        edge = self.edge_pw(self.edge_v(self.edge_h(u)))
        return f + masks[:, 0:1] * flat + masks[:, 1:2] * texture + masks[:, 2:3] * edge


class SupEirbNet(nn.Module):
    def __init__(self, config: SupEirbConfig):
        super().__init__()
        self.config = c = config
        C = c.channels
        self.descriptor = ContentDescriptor()
        self.head = nn.Conv2d(3, C, 3, padding=1)
        if c.experts == "routed" and c.use_router:
            router_in = C + (4 if c.use_descriptor else 0)
            self.router = nn.Sequential(nn.Conv2d(router_in, c.router_hidden, 3, padding=1),
                                        nn.ReLU(inplace=True),
                                        nn.Conv2d(c.router_hidden, 3, 1))
        else:
            self.router = None
        self.body = nn.ModuleList(ContentRoutedBlock(C, c.experts) for _ in range(c.blocks))
        if c.memory:
            M = c.memory
            self.gate = nn.Conv2d(C + M + 1, M, 3, padding=1)
            self.candidate = nn.Conv2d(C, M, 1)
            self.readout = nn.Conv2d(M, C, 1)
            self.scene_beta = nn.Parameter(torch.tensor(3.0))  # softplus(3) ≈ 3,05
        self.tail = nn.Conv2d(C, 3 * c.scale * c.scale, 3, padding=1)
        self.shuffle = nn.PixelShuffle(c.scale)
        # Départ proche de la base bilinéaire : la sortie résiduelle est initialisée à ~0.
        nn.init.zeros_(self.tail.bias)
        nn.init.normal_(self.tail.weight, std=1e-3)

    def initial_state(self, x):
        b, _, h, w = x.shape
        return x.new_zeros(b, max(1, self.config.memory), h, w)

    def forward(self, x, previous=None, state=None):
        """Retourne (y_t, h_t).  Sans ``previous`` ni ``state`` : image isolée."""
        c = self.config
        if previous is None:
            previous = x
        if state is None:
            state = self.initial_state(x)
        descriptor, diff = self.descriptor(x, previous)
        f = self.head(x)
        if self.router is not None:
            router_in = torch.cat([descriptor, f], 1) if c.use_descriptor else f
            masks = torch.softmax(self.router(router_in), dim=1)
        else:
            masks = torch.full_like(f[:, :3], 1.0 / 3)
        for block in self.body:
            f = block(f, masks)
        if c.memory:
            scene = torch.exp(-F.softplus(self.scene_beta) * diff.mean(dim=(1, 2, 3), keepdim=True))
            g = torch.sigmoid(self.gate(torch.cat([f, state, diff], 1))) * scene
            state = g * state + (1 - g) * torch.tanh(self.candidate(f))
            f = f + self.readout(state)
        residual = self.shuffle(self.tail(f))
        if c.base == "bilinear":
            residual = residual + F.interpolate(x, scale_factor=c.scale, mode="bilinear",
                                                align_corners=False)
        return residual.clamp(0, 1), state

    def routing_masks(self, x, previous=None):
        """Masques m (plat, texture, contour) pour l'analyse et les figures."""
        if self.router is None:
            return None
        previous = x if previous is None else previous
        descriptor, _ = self.descriptor(x, previous)
        f = self.head(x)
        router_in = torch.cat([descriptor, f], 1) if self.config.use_descriptor else f
        return torch.softmax(self.router(router_in), dim=1)


# --------------------------------------------------------------------------
# Modèles de référence réentraînés avec le même protocole
# --------------------------------------------------------------------------

class ESPCN(nn.Module):
    """Shi et al., 2016 (version RGB : 5×5-64, 3×3-32, 3×3-3s², tanh)."""

    def __init__(self, scale: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 64, 5, padding=2), nn.Tanh(),
                                  nn.Conv2d(64, 32, 3, padding=1), nn.Tanh(),
                                  nn.Conv2d(32, 3 * scale * scale, 3, padding=1))
        self.shuffle = nn.PixelShuffle(scale)

    def forward(self, x, previous=None, state=None):
        return self.shuffle(self.body(x)).clamp(0, 1), state


class FSRCNN(nn.Module):
    """Dong et al., 2016 : d=56, s=12, m=4, déconvolution 9×9."""

    def __init__(self, scale: int, d: int = 56, s: int = 12, m: int = 4):
        super().__init__()
        layers = [nn.Conv2d(3, d, 5, padding=2), nn.PReLU(d), nn.Conv2d(d, s, 1), nn.PReLU(s)]
        for _ in range(m):
            layers += [nn.Conv2d(s, s, 3, padding=1), nn.PReLU(s)]
        layers += [nn.Conv2d(s, d, 1), nn.PReLU(d)]
        self.body = nn.Sequential(*layers)
        self.deconv = nn.ConvTranspose2d(d, 3, 9, stride=scale, padding=4,
                                         output_padding=scale - 1)

    def forward(self, x, previous=None, state=None):
        return self.deconv(self.body(x)).clamp(0, 1), state


def build_model(name: str, scale: int, **overrides) -> nn.Module:
    name = name.lower()
    if name.startswith("supeirbnet-"):
        return SupEirbNet(make_config(name.split("-", 1)[1], scale, **overrides))
    if name == "espcn":
        return ESPCN(scale)
    if name == "fsrcnn":
        return FSRCNN(scale)
    raise ValueError(f"Modèle inconnu : {name}")
