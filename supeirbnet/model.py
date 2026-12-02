"""Sup-EirbNet v2 : super-résolution temps réel pour le jeu vidéo.

Conçue à partir des mesures de la v1 (``model_v1.py``) sur GTX 1650 : le routage
par bloc sur C canaux et les convolutions en profondeur coûtaient 52 % du temps
(opérations élémentaires limitées par la bande passante).  La v2 ne garde que
des convolutions denses dans le tronc et déplace l'adaptation au contenu dans
la reconstruction, sur 3s² canaux seulement.

Notation (NCHW, RGB dans [0, 1], s ∈ {2, 3, 4}) :

    x_t ∈ R^{B×3×H×W}, x_{t−1} ∈ R^{B×3×H×W}, h_{t−1} ∈ R^{B×M×H×W}, y_t ∈ R^{B×3×sH×sW}

1. Descripteur de contenu fixe (aucun paramètre), luminance Y (BT.601) :
       (G_x, G_y) = Sobel(Y)
       J = A([G_x², G_y², G_x·G_y])               tenseur de structure lissé (A : moyenne 3×3)
       V = A(Y²) − A(Y)²                          variance locale
       D = |Y_t − Y_{t−1}|                        différence temporelle
       d = [Y, J_xx, J_yy, J_xy, V, D] ∈ R^{B×6×H×W}
   J encode force, orientation et cohérence des contours (comme le hachage de RAISR).

2. Tronc dense : f_0 = ReLU(W_0 * x_t) ; f_i = ReLU(W_i * f_{i−1}), i = 1..N ; f = f_N + f_0.
   Chaque W_i est une RepConv : à l'entraînement 3×3 + 1×1 + identité, fusionnées
   en une seule 3×3 pour l'inférence (``reparameterize``), coût d'inférence inchangé.

3. Mémoire temporelle à porte (M ≪ C canaux) :
       σ_s = exp(−softplus(β) · mean(D))                     changement de scène (scalaire)
       g   = sigmoid(W_g * [f, h_{t−1}, D]) · σ_s             porte par pixel
       h_t = g ⊙ h_{t−1} + (1 − g) ⊙ tanh(W_φ * f)
       z   = f + W_o * h_t                                     (z = f sans mémoire)

4. Mélange de K experts de reconstruction, routé par le contenu :
       m   = softmax_k(W_r2 * ReLU(W_r1 * [d, f_0]))         ∈ [0,1]^{B×K×H×W}
       R_k = W_k * z,  W_k ∈ R^{3s²×C×1×1}                   (une seule conv 1×1 → K·3s² canaux)
       r   = Σ_k m_k ⊙ R_k                                   (mélange sur 3s² canaux)
       y_t = clamp(PixelShuffle_s(r) + Bilinear_s(x_t), 0, 1)

Opérations : conv 3×3/1×1, ReLU, sigmoid, tanh, softmax, moyenne, PixelShuffle,
Resize bilinéaire — toutes exportables en ONNX (opset 17).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

LUMA = (0.299, 0.587, 0.114)


@dataclass(frozen=True)
class SupEirbConfig:
    channels: int = 32
    blocks: int = 3            # convolutions du tronc après la tête
    memory: int = 8            # canaux de mémoire M ; 0 = sans mémoire temporelle
    experts: int = 4           # K experts de reconstruction ; 1 = sans routage
    router_hidden: int = 8
    scale: int = 2
    # Ablations
    use_descriptor: bool = True    # False : le routeur ne voit que f_0
    use_scene_gate: bool = True    # False : pas de remise à zéro aux changements de scène
    rep: bool = True               # False : tronc en 3×3 simples (sans branches RepConv)
    base: str = "bilinear"         # "bilinear" ou "none"

    def to_dict(self):
        return asdict(self)


VARIANTS = {
    "tiny": SupEirbConfig(channels=32, blocks=3, memory=8, experts=4, router_hidden=8),
    "fast": SupEirbConfig(channels=48, blocks=6, memory=16, experts=4, router_hidden=16),
    "quality": SupEirbConfig(channels=64, blocks=9, memory=16, experts=6, router_hidden=16),
}


def make_config(variant: str, scale: int, **overrides) -> SupEirbConfig:
    values = VARIANTS[variant].to_dict()
    values.update(scale=scale, **overrides)
    return SupEirbConfig(**values)


class RepConv(nn.Module):
    """3×3 + 1×1 + identité à l'entraînement, une seule 3×3 en inférence (Ding et al., 2021)."""

    def __init__(self, cin: int, cout: int, branches: bool = True):
        super().__init__()
        self.fused: nn.Conv2d | None = None
        if not branches:  # ablation : conv 3×3 simple
            self.fused = nn.Conv2d(cin, cout, 3, padding=1)
            return
        self.conv3 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv1 = nn.Conv2d(cin, cout, 1)
        self.identity = cin == cout

    def forward(self, x):
        if self.fused is not None:
            return self.fused(x)
        y = self.conv3(x) + self.conv1(x)
        return y + x if self.identity else y

    @torch.no_grad()
    def reparameterize(self):
        if self.fused is not None:
            return
        weight = self.conv3.weight.clone()
        weight[:, :, 1:2, 1:2] += self.conv1.weight
        if self.identity:
            for c in range(weight.shape[0]):
                weight[c, c, 1, 1] += 1.0
        self.fused = nn.Conv2d(self.conv3.in_channels, self.conv3.out_channels, 3, padding=1)
        self.fused.weight.copy_(weight)
        self.fused.bias.copy_(self.conv3.bias + self.conv1.bias)
        self.fused.to(self.conv3.weight.device, self.conv3.weight.dtype)
        del self.conv3, self.conv1


class ContentDescriptor(nn.Module):
    """d = [Y, J_xx, J_yy, J_xy, Var(Y), |ΔY|] — opérations fixes, aucun paramètre appris."""

    channels = 6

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
        g = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), self.sobel)
        gx, gy = g[:, 0:1], g[:, 1:2]
        tensor = F.avg_pool2d(torch.cat([gx * gx, gy * gy, gx * gy, y, y * y], 1), 3, 1, 1,
                              count_include_pad=False)
        var = (tensor[:, 4:5] - tensor[:, 3:4] * tensor[:, 3:4]).clamp_min(0)
        diff = (y - self.luminance(previous)).abs()
        return torch.cat([y, tensor[:, 0:3], var, diff], 1), diff


class SupEirbNet(nn.Module):
    def __init__(self, config: SupEirbConfig):
        super().__init__()
        self.config = c = config
        C, K, s = c.channels, c.experts, c.scale
        self.descriptor = ContentDescriptor()
        self.head = nn.Conv2d(3, C, 3, padding=1)
        self.body = nn.ModuleList(RepConv(C, C, c.rep) for _ in range(c.blocks))
        if K > 1:
            router_in = C + (ContentDescriptor.channels if c.use_descriptor else 0)
            self.router = nn.Sequential(nn.Conv2d(router_in, c.router_hidden, 3, padding=1),
                                        nn.ReLU(inplace=True),
                                        nn.Conv2d(c.router_hidden, K, 1))
        if c.memory:
            M = c.memory
            self.gate = nn.Conv2d(C + M + 1, M, 3, padding=1)
            self.candidate = nn.Conv2d(C, M, 1)
            self.readout = nn.Conv2d(M, C, 1)
            self.scene_beta = nn.Parameter(torch.tensor(3.0))
        self.experts = nn.Conv2d(C, K * 3 * s * s, 1)
        self.shuffle = nn.PixelShuffle(s)
        # Résidu initialisé près de zéro : on part de la base bilinéaire.
        nn.init.normal_(self.experts.weight, std=1e-3)
        nn.init.zeros_(self.experts.bias)

    def initial_state(self, x):
        b, _, h, w = x.shape
        return x.new_zeros(b, max(1, self.config.memory), h, w)

    def reparameterize(self):
        for block in self.body:
            block.reparameterize()
        return self

    def forward(self, x, previous=None, state=None):
        """Retourne (y_t, h_t).  Sans ``previous`` ni ``state`` : image isolée."""
        c = self.config
        if previous is None:
            previous = x
        if state is None:
            state = self.initial_state(x)
        descriptor, diff = self.descriptor(x, previous)
        f0 = F.relu(self.head(x))
        f = f0
        for block in self.body:
            f = F.relu(block(f))
        f = f + f0
        if c.memory:
            g = torch.sigmoid(self.gate(torch.cat([f, state, diff], 1)))
            if c.use_scene_gate:
                g = g * torch.exp(-F.softplus(self.scene_beta)
                                  * diff.mean(dim=(1, 2, 3), keepdim=True))
            state = g * state + (1 - g) * torch.tanh(self.candidate(f))
            f = f + self.readout(state)
        experts = self.experts(f)
        if c.experts > 1:
            masks = self.routing_logits(descriptor, f0).softmax(dim=1)
            b, _, h, w = experts.shape
            experts = (experts.view(b, c.experts, -1, h, w) * masks.unsqueeze(2)).sum(1)
        out = self.shuffle(experts)
        if c.base == "bilinear":
            out = out + F.interpolate(x, scale_factor=c.scale, mode="bilinear",
                                      align_corners=False)
        return out.clamp(0, 1), state

    def routing_logits(self, descriptor, f0):
        router_in = torch.cat([descriptor, f0], 1) if self.config.use_descriptor else f0
        return self.router(router_in)

    @torch.no_grad()
    def routing_masks(self, x, previous=None):
        """Masques m (analyse et figures)."""
        if self.config.experts < 2:
            return None
        descriptor, _ = self.descriptor(x, x if previous is None else previous)
        return self.routing_logits(descriptor, F.relu(self.head(x))).softmax(dim=1)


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
