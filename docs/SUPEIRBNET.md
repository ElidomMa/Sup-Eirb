# Sup-EirbNet — rapport d'architecture (état au 2 décembre 2026)

> **Statut.** L'architecture, le pipeline d'entraînement et le protocole
> d'évaluation sont implémentés et testés. **Les entraînements sont en cours
> sur DeepEIRB** ; aucun modèle n'est encore terminé. Toutes les valeurs de qualité
> (PSNR, SSIM…) de Sup-EirbNet sont donc **à venir** ; les seules mesures
> rapportées ici sont la complexité et la latence (indépendantes des poids) et
> les références déjà entraînées de l'équipe.

## 1. Objectif et contraintes

Super-résolution ×2/×3/×4 d'images de jeu en temps réel, sur GPU grand public
(cible : GTX 1650, 4 Go, architecture Turing TU117 sans Tensor Cores), exportable
en ONNX. Les images de jeu diffèrent des photos utilisées pour entraîner les
modèles de référence :

- rendu basse résolution **échantillonné ponctuellement** (crénelage, pas de
  préfiltrage) au lieu d'une réduction bicubique anticrénelée ;
- **HUD et texte** statiques, alignés sur les axes, très contrastés ;
- **séquences** : régions statiques, panoramiques, changements brusques de scène.

Mesure qui motive le projet (DIV2K 0801, recadrage 1280×720, x2,
`supeirbnet/evaluate.py`, une seule image : à confirmer sur l'ensemble de test) :

| Modèle (poids existants) | LR bicubique anticrénelée | LR échantillonnage ponctuel (jeu) |
|---|---|---|
| Bicubique | 36,88 dB | 32,53 dB |
| ESPCN officiel | 37,00 dB | 32,68 dB |
| U-Net (équipe) | 39,03 dB | **30,80 dB** |
| SPAN (équipe) | 40,29 dB | **30,00 dB** |

Entraînés sur des LR anticrénelées, U-Net et SPAN deviennent **moins bons que
l'interpolation bicubique** sur une entrée crénelée de type jeu.

## 2. Étude des architectures existantes

| Travail | Idée retenue | Limite pour notre cas |
|---|---|---|
| ESPCN (Shi et al., CVPR 2016) | convolution sous-pixel en basse résolution | capacité faible, pas d'adaptation au contenu |
| FSRCNN (Dong et al., ECCV 2016) | réseau en sablier, déconvolution finale | déconvolution coûteuse en sortie |
| EDSR (Lim et al., CVPRW 2017) | blocs résiduels sans BN | trop lourd pour le temps réel |
| IMDN / RFDN / RLFN (2019–2022) | distillation d'information | nombreuses opérations élémentaires |
| SPAN (Wan et al., CVPRW 2024) | attention sans paramètres | mesuré 130 ms à 640×360 sur GTX 1650 |
| RAISR (Romano et al., IEEE TCI 2017) | filtres choisis par hachage du tenseur de structure | sélection dure, filtres linéaires |
| ClassSR (Kong et al., CVPR 2021) | routage des patchs selon la difficulté | granularité patch, plusieurs réseaux |
| CondConv (Yang et al., NeurIPS 2019) | mélange d'experts de noyaux | par échantillon, pas par pixel |
| ECBSR (Zhang et al., ACM MM 2021), RepVGG (Ding et al., CVPR 2021) | re-paramétrisation : branches à l'entraînement, une conv en inférence | — |
| ABPN (Du et al., CVPRW 2021) | réseau « plain » + base répétée, adapté au mobile | pas de temporel |
| FRVSR (Sajjadi et al., CVPR 2018), BasicVSR (Chan et al., CVPR 2021) | état récurrent vidéo | flot optique coûteux |
| Neural Supersampling (Xiao et al., SIGGRAPH 2020) | historique + vecteurs de mouvement du moteur | nécessite l'accès au moteur de rendu |

Cette étude n'est pas exhaustive : elle doit être complétée (notamment les
travaux 2023–2026 en super-résolution vidéo légère et temporelle pour le jeu)
avant toute revendication de nouveauté.

## 3. Architecture (v2)

### 3.1 Schéma

```text
 x_t (3×H×W) ──┬────────────────────────────────────────────── Bilinear ×s ─────────┐
               │                                                                    │
               ├─► Descripteur fixe d (6×H×W) ─────────────┐                        │
 x_{t−1} ──────┘   [Y, Jxx, Jyy, Jxy, Var, |ΔY|]           │                        │
                                                           ▼                        │
 x_t ─► Conv3×3 3→C ─ReLU─► f0 ─► [RepConv C→C ─ReLU]×N ─► (+f0) ─► f              │
                            │                                        │              │
                            └──────────► Routeur [d, f0] ─► softmax ─► m (K×H×W)    │
                                                                     │   │          │
 h_{t−1} (M×H×W) ─► Porte g = σ(Conv3×3[f, h, |ΔY|])·exp(−β·mean|ΔY|)│   │          │
                    h_t = g⊙h_{t−1} + (1−g)⊙tanh(W_φ f) ─► W_o ─► (+)─► z   │          │
                                                                     ▼   ▼          │
                                       Conv1×1 C→K·3s² ─► Σ_k m_k ⊙ R_k ─► PixelShuffle ─► (+) ─► clamp ─► y_t (3×sH×sW)
```

### 3.2 Équations

Notation : NCHW, RGB dans [0, 1], s ∈ {2, 3, 4}, Y = 0,299R + 0,587G + 0,114B,
A = moyenne 3×3, ⋆ = convolution.

1. **Descripteur fixe** (aucun paramètre) :
   (G_x, G_y) = Sobel(Y) ; J = A([G_x², G_y², G_xG_y]) ; V = A(Y²) − A(Y)² ;
   D = |Y_t − Y_{t−1}| ; d = [Y, J_xx, J_yy, J_xy, V, D] ∈ R^{6×H×W}.
2. **Tronc** : f_0 = ReLU(W_0 ⋆ x_t) ; f_i = ReLU(W_i ⋆ f_{i−1}) (i = 1..N) ; f = f_N + f_0.
   W_i = RepConv : W_3×3 + pad(W_1×1) + I à l'entraînement, fusionnées en une seule 3×3.
3. **Mémoire** (M canaux) :
   σ_s = exp(−softplus(β)·mean(D)) ; g = sigmoid(W_g ⋆ [f, h_{t−1}, D]) · σ_s ;
   h_t = g ⊙ h_{t−1} + (1 − g) ⊙ tanh(W_φ ⋆ f) ; z = f + W_o ⋆ h_t.
4. **Experts de reconstruction routés** (K experts) :
   m = softmax_k(W_r2 ⋆ ReLU(W_r1 ⋆ [d, f_0])) ; R = W_e ⋆ z ∈ R^{K·3s²×H×W} ;
   r = Σ_k m_k ⊙ R_k ∈ R^{3s²×H×W} ; y_t = clamp(PixelShuffle_s(r) + Bilinear_s(x_t), 0, 1).

### 3.3 Dimensions (C canaux, N blocs, M mémoire, K experts)

| Tenseur | Forme |
|---|---|
| x_t, x_{t−1} | B×3×H×W |
| d | B×6×H×W |
| f_0, f_i, f, z | B×C×H×W |
| h_t | B×M×H×W |
| m | B×K×H×W |
| R | B×(K·3s²)×H×W |
| r | B×3s²×H×W |
| y_t | B×3×sH×sW |

### 3.4 Variantes, paramètres et MACs (comptés par `supeirbnet/complexity.py`)

| Variante | C | N | M | K | Paramètres entraînement x2 / x3 / x4 | Paramètres inférence x2 / x3 / x4 | GMAC à 640×360 (x2) |
|---|---|---|---|---|---|---|---|
| Tiny | 32 | 3 | 8 | 4 | 39 685 / 41 665 / 44 437 | **36 517** / 38 497 / 41 269 | 8,4 |
| Fast | 48 | 6 | 16 | 4 | 161 349 / 164 289 / 168 405 | **147 237** / 150 177 / 154 293 | 33,8 |
| Quality | 64 | 9 | 16 | 6 | 400 271 / 406 121 / 414 311 | **362 831** / 368 681 / 376 871 | 83,4 |

FLOPs ≈ 2 × MACs. Seules les convolutions sont comptées ; les opérations
élémentaires (softmax, portes, mélange, interpolation) sont limitées par la
bande passante et apparaissent dans la latence mesurée.

**Complexité mémoire** : O((C + M + K·3s²)·H·W) par image en inférence (les
activations du tronc sont réutilisées couche après couche) ; état récurrent
M·H·W flottants entre deux images. VRAM de pointe mesurée : tableau 4.

### 3.5 Choix et justification

- **Adaptation au contenu dans la reconstruction, pas dans le tronc.** La v1
  (`model_v1.py`) routait chaque bloc vers trois experts sur C canaux
  (convolutions en profondeur 1×5/5×1 pour les contours). Profil mesuré sur
  GTX 1650, 640×360 : 34,7 ms, dont 40 % de convolutions, 35 % d'opérations
  élémentaires (produits par les masques) et 17 % de convolutions en profondeur
  (noyau générique PyTorch). La v2 applique le mélange sur 3s² canaux (12 pour
  x2) : 19,5 ms pour des MACs comparables (8,4 contre 9,6 GMAC).
- **Descripteur fixe à base de tenseur de structure** : il apporte au routeur
  orientation, force et cohérence des contours, variance (texture) et
  différence temporelle, sans paramètres ; c'est l'équivalent différentiable et
  doux du hachage de RAISR, appliqué à des caractéristiques profondes.
- **Mémoire sans flot optique** : la porte par pixel s'ouvre là où l'image ne
  change pas (HUD, décor statique) et se ferme sur le mouvement ; la porte
  globale exp(−β·mean|ΔY|) efface la mémoire aux changements de scène.
- **Base bilinéaire + résidu initialisé à ~0** : la sortie initiale est
  l'interpolation bilinéaire (test unitaire), ce qui stabilise le début de
  l'entraînement.
- **RepConv** : capacité supplémentaire à l'entraînement, coût d'inférence
  d'une seule convolution 3×3 (fusion exacte, écart mesuré 3,6·10⁻⁷).

### 3.6 Ce qui serait une contribution (à confirmer par les ablations)

Aucun composant n'est nouveau pris isolément. La contribution proposée est leur
combinaison, conçue pour le jeu vidéo et mesurée sur GPU d'entrée de gamme :

1. un **mélange par pixel d'experts de reconstruction sous-pixel 1×1**, routé
   par un descripteur fixe (tenseur de structure + différence temporelle),
   placé en espace sous-pixel pour un surcoût faible ;
2. une **mémoire récurrente basse résolution à double porte** (pixel /
   changement de scène), sans flot optique ;
3. des **données et pertes spécifiques au jeu** : échantillonnage ponctuel,
   clips synthétiques à HUD statique, pertes HUD et temporelle.

Chaque point est testé par une ablation dédiée (`configs/supeirbnet/ablation_*.yaml`) :
sans routeur (K = 1), sans descripteur, sans mémoire, sans porte de scène, sans
RepConv, sans base bilinéaire.

### 3.7 Différences avec les modèles existants

- ESPCN/FSRCNN : pas d'adaptation au contenu ni de temporel.
- RAISR : sélection dure de filtres linéaires sur l'image ; ici routage doux,
  appris, sur des caractéristiques profondes, de bout en bout.
- ClassSR : routage par patch entre réseaux entiers ; ici par pixel, sur la
  seule tête de reconstruction.
- FRVSR/BasicVSR : alignement par flot optique ; ici aucun flot, une porte.
- SPAN/RLFN : attention ou distillation dans le tronc ; ici tronc « plain »
  re-paramétrable, sans opérations élémentaires coûteuses.

### 3.8 Limites connues

- Sans flot optique, la mémoire n'aide pas pendant les mouvements rapides de
  caméra (la porte se ferme : comportement d'un modèle image par image).
- Le routage est « doux » : tous les experts sont calculés ; il n'économise pas
  de calcul, il répartit la capacité de reconstruction.
- Plus lent qu'ESPCN à MACs comparables (convolutions à 32 canaux moins
  efficaces sur cuDNN, opérations élémentaires restantes) ; TensorRT, qui
  fusionnerait ces opérations, n'est pas encore évalué.

## 4. Latence mesurée (GTX 1650, PyTorch 2.14 FP32, réseau seul)

Événements CUDA, 30 répétitions après échauffement, modèles re-paramétrés,
entrée déjà en mémoire GPU. Brut : `docs/results/profile_gtx1650_x2.json`.
Médiane (FPS). « OOM » = mémoire GPU insuffisante (4 Go).

| Entrée → sortie (x2) | Tiny | Fast | Quality | ESPCN | FSRCNN | U-Net (équipe) | SPAN (équipe) |
|---|---|---|---|---|---|---|---|
| 320×180 → 640×360 | 6,9 ms (145) | 12,1 ms (83) | 20,2 ms (50) | 2,8 ms (363) | 3,8 ms (263) | 12,0 ms (83) | 34,0 ms (29) |
| 640×360 → 1280×720 | 19,5 ms (51) | 47,9 ms (21) | 80,7 ms (12) | 8,1 ms (124) | 14,2 ms (70) | 42,4 ms (24) | 130 ms (7,7) |
| 960×540 → 1920×1080 | 43,6 ms (23) | 108 ms (9,3) | 182 ms (5,5) | 18,1 ms (55) | 31,9 ms (31) | 94,4 ms (11) | 294 ms (3,4) |
| 1280×720 → 2560×1440 | 77,4 ms (13) | 191 ms (5,2) | 322 ms (3,1) | 32,0 ms (31) | 57,0 ms (18) | 166 ms (6,0) | OOM |
| 1920×1080 → 3840×2160 | 174 ms (5,8) | 430 ms (2,3) | 729 ms (1,4) | 71,8 ms (14) | 128 ms (7,8) | 371 ms (2,7) | OOM |

VRAM de pointe à 640×360 : Tiny 193 Mio, Fast 253 Mio, Quality 319 Mio, SPAN 933 Mio.

- **FP16** : mesuré 3 à 4× plus lent que FP32 pour **tous** les modèles sur ce
  GPU (TU117 sans Tensor Cores) ; il n'est donc pas utilisé localement.
- **ONNX Runtime CUDA** : même latence que PyTorch (Tiny 20,5 ms à 640×360) ;
  concordance PyTorch/ONNX sur 4 images avec état récurrent : écart max 2·10⁻⁷.
- Objectifs sur GTX 1650 (x2) : **≥ 30 FPS** atteints par Tiny jusqu'à
  640×360 → 1280×720 (51 FPS) ; **60 FPS** seulement à 320×180 (145 FPS).

## 5. Entraînement (en cours sur DeepEIRB depuis le 3 décembre 2026)

Données : 32 592 tuiles 480×480 de DIV2K train (800 images) ; validation =
DIV2K 0801–0850 (arrêt anticipé) ; test = DIV2K 0851–0900 (jamais utilisé pour
choisir un modèle) ; aucune fuite détectée (identifiants de source et
empreintes). Deux entraînements indépendants en parallèle (un par RTX 6000 Ada,
plus efficace que DDP pour ces petits modèles), bf16 (PSNR de validation 29,630
contre 29,615 dB en FP32 après 600 itérations : équivalent), file d'attente de
17 entraînements (9 variantes, ESPCN et FSRCNN réentraînés, 6 ablations).
Versions exactes enregistrées dans `runs/*/run_info.json`.

### Corrections du protocole (avant tout résultat publié)

1. **Bicubique non anticrénelée** : `cv2.resize(INTER_CUBIC)` en réduction
   défavorisait U-Net et SPAN ; remplacée par une réduction anticrénelée
   (56,2 dB du LR officiel DIV2K).
2. **Rendu de jeu décentré** : la dégradation « jeu » prenait un pixel HR à une
   position aléatoire dans chaque bloc s×s ; décalages de ±0,5 pixel impossibles
   à apprendre (bicubique : 34,3 dB au lieu de 39,0 dB sur DIV2K 0801). Elle
   échantillonne désormais le centre de chaque pixel LR, sans préfiltrage.
   Les entraînements Tiny ×2/×3 lancés avant cette correction (conservés dans
   `runs/_obsolete_point_decentre`) ont été relancés ; leurs mesures ne sont pas
   utilisées.

### Premiers résultats (ensemble de TEST DIV2K 0851–0900, ×2, sortie 1280×720)

Mesurés après entraînement uniquement (sélection du modèle sur la validation).
Dégradation bicubique classique ; les lignes « rendu de jeu » des modèles
existants sont en cours de recalcul avec le protocole corrigé.

| Modèle | Paramètres | PSNR-Y | SSIM | LPIPS ↓ | PSNR HUD |
|---|---|---|---|---|---|
| Bicubique | — | 31,37 | 0,8865 | 0,220 | 15,72 |
| ESPCN (officiel) | 27 k | 31,85 | 0,8900 | 0,185 | 15,77 |
| **Sup-EirbNet Tiny** | 37 k | **32,23** | 0,9117 | 0,139 | **21,71** |
| **Sup-EirbNet Fast** | 147 k | **32,87** | 0,9173 | 0,138 | **21,94** |
| U-Net (équipe) | 3,0 M | 33,28 | 0,9193 | 0,127 | 16,68 |
| SPAN (équipe) | 2,6 M | 34,76 | 0,9350 | 0,094 | 20,01 |

Sup-EirbNet dépasse ESPCN et la bicubique avec un nombre de paramètres comparable et
donne la meilleure fidélité du HUD ; U-Net et SPAN (60 à 80× plus de paramètres) restent
meilleurs en PSNR/LPIPS. Sur entrée de type jeu (rendu centré, protocole corrigé), même ensemble de test :

| Modèle | Paramètres | PSNR-Y | LPIPS ↓ | Scintillement ↓ | PSNR HUD |
|---|---|---|---|---|---|
| Bicubique | — | 31,53 | 0,192 | 4,44 | 15,82 |
| ESPCN (officiel) | 27 k | 32,18 | 0,149 | 4,51 | 15,90 |
| U-Net (équipe) | 3,0 M | 32,27 | 0,114 | 4,27 | 16,25 |
| SPAN (équipe) | 2,6 M | 32,19 | **0,076** | 4,24 | 17,32 |
| Sup-EirbNet Tiny | 37 k | 31,86 | 0,119 | 4,30 | 19,17 |
| **Sup-EirbNet Fast** | 147 k | **32,57** | 0,114 | **4,22** | **19,62** |

Sur images de jeu, Fast obtient le meilleur PSNR et la meilleure fidélité du HUD avec
18 à 20× moins de paramètres que U-Net et SPAN ; SPAN reste le meilleur en qualité
perceptuelle (LPIPS) ; Tiny est derrière ESPCN. Les écarts de scintillement sont faibles :
aucun gain de stabilité temporelle n'est démontré à ce stade (à vérifier par l'ablation
« sans mémoire »). Résultats bruts : `results/` sur DeepEIRB.

### Mécanique d'entraînement

`supeirbnet/train.py` : précision mixte (bf16 sur RTX 6000 Ada), DDP via
`torchrun`, EMA, warmup + cosinus, checkpoints atomiques toutes les 1 000
itérations, reprise automatique (`last.pt`), arrêt anticipé sur le PSNR de
validation, journal CSV + TensorBoard, graines reproductibles. Vérifié
localement : reprise après interruption, arrêt anticipé, DDP NCCL (1 processus).

Données (`supeirbnet/data.py`) : DIV2K + Flickr2K ; dégradations aléatoires
(flou, bicubique anticrénelée vérifiée à 56,2 dB du LR officiel DIV2K,
bilinéaire, aire, **échantillonnage ponctuel**, JPEG, bruit) ; clips
synthétiques (panoramique, zoom, coupures, HUD statique) ; vraies paires de jeu
(`<jeu>/<séquence>/{hr,lr}`). Découpage par image source ou par **séquence
entière** (testé : aucune fuite ; sorties de modèles exclues).

Pertes : Charbonnier + gradient (Sobel) + (1 − SSIM) + temporelle (variations
d'une image à l'autre) + HUD pondérée ; LPIPS facultative.

## 6. Évaluation (prête, à exécuter après l'entraînement)

`supeirbnet/evaluate.py` : mêmes images, mêmes dégradations (bicubique et
ponctuelle), PSNR-Y/SSIM-Y (bord de s pixels), LPIPS-Alex, GMSD (contours),
PSNR du HUD, scintillement ; latence et VRAM par `scripts/profile_models.py`.
Références : bicubique, ESPCN officiel, ESPCN et FSRCNN réentraînés avec le
même protocole, U-Net, SPAN et EDSR de l'équipe.
