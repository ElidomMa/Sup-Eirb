# Sup-Eirb Studio — super-résolution de jeux vidéo en temps réel

Sup-Eirb Studio lance un jeu PC à **basse résolution**, capture sa fenêtre et
agrandit chaque image avec un **réseau de neurones entraîné par l'équipe**
(U-Net, SPAN, EDSR). Le résultat s'affiche en plein écran pendant que l'on
continue à jouer au clavier et à la souris.

**Objectif** : évaluer en conditions réelles si un jeu rendu en 640×360 puis
agrandi ×2, ×3 ou ×4 peut remplacer un rendu natif plus coûteux, et à quel prix
(fluidité, latence, qualité d'image, charge GPU).

## Fonctionnement

```text
 jeu (processus indépendant, rendu basse résolution, ex. 640×360)
   │  capture de sa seule fenêtre (X11 : XComposite + XShm), jamais de l'écran
   ▼
 dernière image ──► inférence ONNX Runtime (GPU NVIDIA, sinon CPU)
                    U-Net ×2/×3/×4 · U-Net v2 ×4 · SPAN ×2/×3/×4 · EDSR ×2/×3/×4
                    Bicubique (référence, et secours si le modèle échoue)
   ▼
 affichage plein écran (ex. 1920×1080) ; clavier et souris restent au jeu
```

Chaque étape ne garde que l'image la plus récente : un modèle lent fait baisser
les FPS affichés mais n'accumule jamais de retard. Aucun Python, PyTorch ni CUDA
n'est à installer : tout est inclus dans l'application.

## Configuration

| | Minimale | Recommandée |
|---|---|---|
| Système | Linux 64 bits (x86-64), glibc ≥ 2.35 : Ubuntu 22.04+, Debian 12, Fedora 36+ | Ubuntu 24.04, session **« Ubuntu sur Xorg »** |
| Processeur, mémoire | 4 cœurs, 8 Go | 8 cœurs, 16 Go |
| GPU | aucun (CPU : bicubique fluide, réseaux < 2 images/s) | **NVIDIA**, pilote ≥ 580 (mesures : GTX 1650 4 Go) |
| Disque | 1 Go | 3 Go (avec le pack GPU NVIDIA) |

Le mode « plein écran jouable » nécessite une session X11. Sous Wayland, la vue
super-résolue s'affiche en plein écran à côté du jeu. Les GPU AMD et Intel ne
sont pas accélérés sous Linux dans cette version : les modèles tournent alors sur
le CPU. Des versions Windows et macOS sont construites automatiquement, mais
elles n'ont pas été validées sur une vraie machine.

## Télécharger et installer (Linux)

Dans un terminal :

```bash
curl -fLO https://github.com/ElidomMa/Sup-Eirb/releases/download/v0.2.0/install.sh
bash install.sh
```

Le script :

1. télécharge `Sup-Eirb.AppImage` depuis la
   [page de la version 0.2.0](https://github.com/ElidomMa/Sup-Eirb/releases/tag/v0.2.0)
   et vérifie son empreinte SHA-256 ;
2. installe l'application dans votre dossier personnel, sans droits administrateur ;
3. propose d'installer les bibliothèques système manquantes, s'il en manque, avec
   le gestionnaire de paquets officiel (`apt` ou `dnf`, après confirmation) ;
4. propose le **pack GPU NVIDIA** (≈ 1,1 Go) si une carte NVIDIA est présente ;
5. crée l'icône **Sup-Eirb Studio** dans le menu des applications et sur le bureau ;
6. affiche un diagnostic de compatibilité.

Le script peut être relancé sans risque. `bash install.sh --uninstall` désinstalle
l'application.

*Sans script* : téléchargez `Sup-Eirb.AppImage` depuis la même page, puis lancez
`chmod +x Sup-Eirb.AppImage && ./Sup-Eirb.AppImage`. Sur Ubuntu 24.04, cela
nécessite `sudo apt install libfuse2t64`, ou bien l'option
`./Sup-Eirb.AppImage --appimage-extract-and-run`.

## Guide rapide

1. Installez un jeu, par exemple `sudo apt install supertuxkart`.
   SuperTuxKart, SuperTux et Xonotic sont reconnus automatiquement. La page
   **Bibliothèque** trouve aussi les jeux Steam et les applications installées.
2. Ouvrez **Sup-Eirb Studio** depuis le menu des applications.
3. Choisissez le jeu, la **résolution d'entrée** (par exemple 640 × 360), le
   **modèle** (U-Net, SPAN, EDSR ou Bicubique) et le **facteur** (×2, ×3, ×4).
4. Cliquez sur **▶ Lancer**. Le jeu s'ouvre à cette taille et sa fenêtre est
   capturée automatiquement.
5. Cliquez sur **⛶ Plein écran jouable**, puis jouez normalement.

| Raccourci (mode jeu) | Action |
|---|---|
| `Ctrl+Maj+F12` | quitter le mode jeu |
| `Ctrl+F6` | super-résolution activée / désactivée (comparaison immédiate) |
| `Ctrl+F5` | modèle suivant |
| `Ctrl+F9` | capture d'écran (original et super-résolu) |

Hors du mode jeu, les vues **Original**, **Super-résolu**, **Côte à côte** et
**Curseur** permettent de comparer les images. L'onglet **Historique** conserve
les captures.

## Résultats mesurés

Les mesures ont été faites sur un PC portable : Intel Core i5-11300H (4 cœurs, 8 threads), 31 Go de
mémoire, NVIDIA GTX 1650 4 Go, Ubuntu X11. Les fichiers bruts sont dans
[docs/results/](docs/results/).

**Temps d'inférence par image (GPU GTX 1650, médiane)**, pour les quatre
configurations étudiées
([inference_gtx1650.json](docs/results/inference_gtx1650.json)) :

| Entrée → sortie | Bicubique | U-Net | U-Net v2 | SPAN | EDSR |
|---|---|---|---|---|---|
| 640×360 → 1280×720 (×2) | 0,7 ms | 43,2 ms (23 i/s) | — | 132 ms (7,6 i/s) | 264 ms (3,8 i/s) |
| 960×540 → 1920×1080 (×2) | 1,4 ms | 96,0 ms (10,4 i/s) | — | 300 ms (3,3 i/s) | 600 ms (1,7 i/s) |
| 640×360 → 1920×1080 (×3) | 1,3 ms | 47,2 ms (21,2 i/s) | — | 137 ms (7,3 i/s) | 321 ms (3,1 i/s) |
| 480×270 → 1920×1080 (×4) | 1,5 ms | 32,2 ms (31,0 i/s) | 33,6 ms (29,7 i/s) | 81,6 ms (12,3 i/s) | 235 ms (4,3 i/s) |

Sur le CPU seul, les réseaux prennent de 0,6 à 5 s par image : ils ne sont pas
utilisables en temps réel sans GPU.

**Qualité par rapport à l'image d'origine** : PSNR-Y en dB, plus haut = mieux.
Une image 1920×1080 de DIV2K est réduite puis réagrandie
([model_checks.json](docs/results/model_checks.json)) :

| Facteur | Bicubique | U-Net | U-Net v2 | SPAN | EDSR |
|---|---|---|---|---|---|
| ×2 | 35,07 | 37,01 | — | **38,25** | 38,16 |
| ×3 | 31,24 | 32,48 | — | 32,67 | **33,36** |
| ×4 | 29,10 | 30,08 | 30,35 | **30,84** | 30,79 |

**En jeu** : Xonotic, 640×360 → 1280×720 (×2), mode plein écran jouable, 30 s de
partie avec des robots. Mesuré le 17/12/2026
([docs/results/](docs/results/)).

| Modèle | Images super-résolues affichées | Latence du modèle (médiane / p95) | Latence capture → écran (médiane) | GPU / mémoire GPU |
|---|---|---|---|---|
| U-Net ×2 | 20,7 i/s | 64 / 76 ms | 69 ms | 90 % / 448 Mio |
| SPAN ×2 | 7,5 i/s | 144 / 151 ms | 148 ms | 99 % / 1 156 Mio |
| EDSR ×2 | 3,8 i/s | 276 / 282 ms | 280 ms | 100 % / 1 892 Mio |

Les vérifications suivantes réussissent :
- le clavier reste au jeu, la souris est confinée et la caméra suit la souris ;
- le raccourci `Ctrl+F6` active et désactive la super-résolution ;
- aucune boucle de capture ;
- le secours bicubique se déclenche sans interruption ;
- le jeu tourne toujours à la fin du test.

En résumé, avec une GTX 1650 :
- **U-Net** est le seul réseau assez rapide pour le temps réel : 23 à 31 images/s
  en sortie 720p ou 1080p.
- **SPAN** et **EDSR** donnent la meilleure image, mais restent sous 13 images/s.

## Limitations

- Testé sous Linux X11 uniquement. Wayland, Windows et macOS ne sont pas validés.
- Accélération GPU sous Linux : NVIDIA seulement (pack GPU à télécharger).
- U-Net v2 n'existe qu'en ×4 : c'est le seul checkpoint v2 publié par l'équipe.
- Les jeux protégés par un anti-triche peuvent refuser la capture. Sup-Eirb ne
  contourne aucune protection.
- La latence capture → écran va de 69 ms (U-Net ×2) à 280 ms (EDSR ×2) sur
  GTX 1650 : seul U-Net reste confortable pour jouer ; SPAN et EDSR servent
  surtout à comparer la qualité.

## Dépannage

| Problème | Solution |
|---|---|
| L'icône du bureau ne se lance pas (Ubuntu) | clic droit sur l'icône > **Autoriser l'exécution** |
| « Aucun GPU compatible détecté » | page **Modèles** > *Installer le pack GPU NVIDIA*, pilote ≥ 580 (`nvidia-smi`) |
| Le mode jeu est indisponible | ouvrir une session **« Ubuntu sur Xorg »** (écran de connexion, roue crantée) |
| Le jeu n'est pas détecté | page **Bibliothèque** > choisir le jeu, ou **+** pour indiquer son exécutable |
| Autre problème | lancer le diagnostic : `~/.local/share/sup-eirb-studio/AppRun --diagnose` ; journaux dans `~/.local/share/Sup-Eirb/logs/` |

## Pour aller plus loin

- [Guide utilisateur](docs/USER_GUIDE.md) ·
  [Documentation développeur](docs/DEVELOPER.md) ·
  [Historique du développement](docs/HISTORIQUE.md)
- Reproduire les mesures (depuis les sources) : `scripts/bench_inference.py`,
  `scripts/check_models.py` et `scripts/run_benchmarks.sh` (jeux réels).
