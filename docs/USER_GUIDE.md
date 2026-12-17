# Sup-Eirb — guide utilisateur

## Installer

| Système | Fichier | État |
|---|---|---|
| Linux x86-64 | `Sup-Eirb.AppImage` | construit et vérifié par auto-test (ce dépôt) ; rendre exécutable puis double-cliquer |
| Windows 10/11 x64 | `Sup-Eirb-Setup.exe` | produit par la CI GitHub Actions ; **non testé sur un PC Windows réel** |
| macOS (Apple Silicon, Intel) | `Sup-Eirb-arm64.dmg`, `Sup-Eirb-x86_64.dmg` | produits par la CI ; **non testés sur un Mac réel** ; application non signée : clic droit > Ouvrir |

Aucune installation de Python, de PyTorch ni de terminal n'est nécessaire.

### Accélération GPU

- **Linux + NVIDIA** : page *Modèles* > *Installer le pack GPU NVIDIA* (≈ 1,1 Go,
  bibliothèques officielles CUDA 13 / cuDNN 9 vérifiées par SHA-256), puis
  redémarrer Sup-Eirb. Sans le pack, l'inférence se fait sur le CPU.
- **Windows** : DirectML, inclus (toute carte compatible DirectX 12).
- **macOS** : Core ML, inclus.

La page *Matériel* indique les backends réellement fonctionnels (chacun est
vérifié par une vraie inférence au démarrage).

## Jouer avec la super-résolution

1. **Bibliothèque** : choisir un jeu détecté (Steam, applications installées)
   ou, sur l'accueil, **+** pour sélectionner un exécutable.
2. **Paramètres** : choisir un profil (*Performance*, *Balanced*, *Quality*) et
   la résolution cible ; le profil règle le modèle, le facteur et la
   résolution source. *Custom* : réglages libres sur l'accueil.
3. **Accueil** : vérifier modèle, facteur, entrée (largeur × hauteur) et
   backend, puis **▶ Lancer** : le jeu démarre, sa fenêtre est détectée et
   capturée automatiquement.
4. **⛶ Plein écran jouable** : seul le rendu super-résolu est affiché ; le jeu
   reçoit clavier, souris et manette.

Raccourcis du mode jeu (modifiables dans *Paramètres*) : `Ctrl+Maj+F12` quitter,
`Ctrl+F5` modèle suivant, `Ctrl+F6` super-résolution on/off, `Ctrl+F9` capture.

L'accueil affiche en direct : FPS de capture, FPS d'inférence, FPS affichés,
latence du modèle, latence capture → écran, résolutions d'entrée et de sortie,
modèle et appareil, utilisation GPU et VRAM (NVIDIA).

## Modèles

Page *Modèles* : liste, taille et licence des modèles fournis avec l'application :
U-Net (x2, x3, x4), U-Net v2 (x4), SPAN (x2, x3, x4) et EDSR (x2, x3, x4), entraînés
par l'équipe, plus l'interpolation bicubique comme référence. Sous Linux, le bouton
*Installer le pack GPU NVIDIA* télécharge les bibliothèques CUDA (≈ 1,1 Go).

## Captures, enregistrement, historique

- **📷 Capture** (`F9`) et **● Enregistrer** (fréquence réglable).
- Sessions : dossier de données utilisateur (`~/.local/share/Sup-Eirb/sessions`,
  `%LOCALAPPDATA%\Sup-Eirb\sessions`, `~/Library/Application Support/Sup-Eirb/sessions`)
  avec `original/`, `enhanced/`, `session.json`, `performance.csv`.
- **Historique** : parcourir les images, appliquer d'autres modèles à une même
  image, comparer côte à côte ou au curseur, enregistrer un résultat.

## Limites connues

- **Wayland** : pas de mode jeu jouable (le système l'interdit) ; capture par
  XWayland ou par le portail du système ; vue plein écran à côté du jeu (F11).
- **Windows / macOS** : non validés sur machine réelle. macOS ne permet pas de
  confiner le pointeur à la fenêtre du jeu.
- **Plein écran exclusif et anti-triche** : certains jeux refusent la capture
  ou la surcouche. Utiliser le mode fenêtré (sans bordure). Sup-Eirb n'injecte
  rien dans le jeu et ne contourne aucune protection.
- Les performances dépendent du modèle, de la résolution et du GPU : voir
  *Benchmarks* pour des mesures sur votre machine.
