# Audit du projet Sup-Eirb (2 décembre 2026)

## Architecture actuelle

| Composant | Fichiers | État |
|---|---|---|
| Application desktop (jeux natifs) | `desktop/` (PySide6) | fonctionnelle sous Linux X11, testée |
| Ancienne interface de comparaison | `interface.py`, `main.py`, `game.py`, `capture.py`, `sequence.py` | conservée (`./run.sh`) |
| Adaptateurs de modèles | `super_resolution.py`, `model_adapters.py` | U-Net, SPAN, EDSR x2/x3/x4 (PyTorch) |
| ESPCN x2 | `models/espcn/ESPCN_x2.onnx` | ONNX Runtime CUDA/CPU |
| Serveur DeepEIRB | `inference_server.py`, `stream_protocol.py` | HTTP `/infer` + WebSocket binaire `/ws` |
| Enregistrement / historique | `desktop/recorder.py` | PNG + JSON + CSV, onglet Historique |
| Sup-EirbNet | `supeirbnet/` | architecture, entraînement, évaluation, export ONNX |

Pipeline temps réel : capture (thread, XComposite + XShm) → emplacement à une
image → inférence (thread unique propriétaire de CUDA, modèles chargés une
fois) → emplacement à une image → affichage Qt / surcouche plein écran ;
enregistrement dans un thread à file bornée non bloquante.

## Performances mesurées (GTX 1650)

- Réseau seul, 640×360 → 1280×720 : ESPCN 8,1 ms, U-Net 42,4 ms, SPAN 130 ms
  (détail : `docs/SUPEIRBNET.md` §4).
- Application complète, SuperTuxKart, ESPCN x2 640×360, mode jeu :
  57,4 FPS moyens, 55 minimum, latence capture→écran 26 ms médiane / 37 ms p95.

## Problèmes relevés

### Qualité
- **Dégradation mal adaptée au jeu** : U-Net et SPAN, entraînés sur des LR
  anticrénelées, sont moins bons que la bicubique sur une entrée crénelée
  (30,0–30,8 dB contre 32,5 dB, une image) → motivation de Sup-EirbNet.
- **FP16 sur GTX 1650** : 3 à 4× plus lent et, pour U-Net/SPAN, numériquement
  faux (4,4 dB d'écart avec FP32) ; FP32 imposé localement.

### Portabilité
- Capture, mode jeu et détection de fenêtres reposent sur X11 (`desktop/x11.py`,
  ctypes libX11/Xext/Xfixes/Xcomposite) : **Linux X11 uniquement**.
- Chemin Wayland (XDG Desktop Portal + PipeWire) écrit mais **non testé**.
- Lanceurs en Bash (`launch.sh`, `run.sh`) ; bibliothèques Qt extraites
  localement dans `artifacts/runtime/` propres à ce poste.
- Inférence locale en PyTorch (≈ 2,5 Go de dépendances CUDA) : incompatible
  avec une application autonome légère → passage à ONNX Runtime à prévoir.
- Aucun empaquetage (pas d'installateur, pas d'AppImage, pas de CI).

### Stabilité
- Corrigés : serveur de test laissé sur le GPU local, OOM CUDA aux grandes
  entrées, absence de repli après erreur, arrêt de toutes les instances Flatpak
  d'un jeu, enregistrement potentiellement bloquant.
- Non élucidé : fermetures propres (code 0) de SuperTuxKart pendant certains
  tests longs, non reproduites sans Sup-Eirb dans les mêmes conditions de
  touches ; un second `_NET_ACTIVE_WINDOW` d'origine externe a été observé.

### Latence
- U-Net et SPAN ne tiennent pas 30 FPS à 640×360 sur GTX 1650 ; ESPCN oui.
- Opérations élémentaires et convolutions en profondeur coûteuses sur ce GPU
  (profil v1 de Sup-EirbNet) : à éviter dans les architectures temps réel.

### Espace disque (poste local)
- 6,2 Go libres sur 115 Go ; `.venv` occupe 12 Go. Datasets et entraînements
  sur DeepEIRB uniquement.
