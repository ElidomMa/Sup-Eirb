# Sup-Eirb — documentation développeur

## Organisation

```text
desktop/            application (PySide6), sans dépendance à PyTorch
  main_window.py    fenêtre, accueil (jeu, modèle, affichage, captures), historique
  pages.py          bibliothèque, modèles, paramètres/profils, benchmarks, matériel
  engines.py        moteurs : bicubique, ONNX (U-Net, U-Net v2, SPAN, EDSR), DeepEIRB (WebSocket) ;
                    METHODS = catalogue de la version ; ESPCN et Sup-EirbNet (HORS_CATALOGUE)
                    restent dans le code, les ONNX et les tests, sans être proposés ni embarqués
  hardware.py       fournisseurs ONNX Runtime validés par une vraie inférence, moniteur GPU
  model_registry.py manifeste models/manifest.json, téléchargement vérifié (SHA-256)
  gpu_pack.py       pack CUDA 13 / cuDNN 9 facultatif (Linux) chargé en RTLD_GLOBAL
  backends/         fenêtres, capture et mode jeu : X11, Wayland, Windows, macOS
  capture.py        worker de capture + emplacement « dernière image » (file à une place)
  inference.py      worker d'inférence (un thread propriétaire du GPU), repli bicubique
  play.py           surcouche plein écran ; mode jeu X11 (barrières XFixes)
  recorder.py       sessions PNG + JSON + CSV (thread, file bornée non bloquante)
  library.py        jeux et applications installés
  paths.py          dossiers de données (dépôt : artifacts/ ; installé : dossier utilisateur)
supeirbnet/         architecture, données, pertes, entraînement, évaluation, export ONNX
scripts/            export ONNX ; mesures : bench_inference.py (temps d'inférence), check_models.py
                    (tous modèles/facteurs/backends), quality_xonotic.py (qualité face au natif),
                    soak_test.py (jeu réel), run_benchmarks.sh (campagne complète) ; DeepEIRB
packaging/          PyInstaller, AppImage, Inno Setup, DMG
.github/workflows/  tests et distributions pour les trois systèmes
```

## Environnement de développement

```bash
cd ~/Sup-Eirb
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # ≈ 2,6 Go, sans PyTorch
./launch.sh                                             # application
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests
QT_QPA_PLATFORM=offscreen .venv/bin/python -m desktop --self-test   # auto-test JSON
```

Fichiers de dépendances (séparés : l'application n'importe jamais PyTorch) :

| Fichier | Usage | Contenu |
|---|---|---|
| `requirements-app.txt` | application distribuée (PyInstaller, CI) | PySide6-Essentials, NumPy, OpenCV, ONNX Runtime, websockets |
| `requirements.txt` | poste de développement Linux | application + `onnx`, `python-xlib` (tests de jeu) et bibliothèques CUDA 13/cuDNN 9 pour ONNX Runtime GPU |
| `requirements-train.txt` | entraînement, évaluation, export (DeepEIRB, CI) | PyTorch, PyYAML, ONNX, LPIPS |
| `requirements-server.txt` | serveur d'inférence DeepEIRB | FastAPI, uvicorn |
| `requirements-client.txt` | ancien client navigateur (`main.py`) | PySide6 complet (QtWebEngine), mss |

Sans PyTorch, les tests qui en dépendent (`test_supeirbnet`, exports de
`test_onnx_engines`, `test_real_models`) sont ignorés localement ; ils
s'exécutent dans la CI GitHub et sur DeepEIRB.

## Modèles ONNX

```bash
.venv/bin/python scripts/export_onnx_models.py --team                     # U-Net, SPAN, EDSR
.venv/bin/python scripts/export_onnx_models.py --checkpoint runs/tiny_x2/best.pt
.venv/bin/python scripts/export_onnx_models.py --unet "U-Net v2:4:checkpoints_v2_l1/unet_x4_best.pt"
.venv/bin/python scripts/export_onnx_models.py --release-url https://github.com/<dépôt>/releases/download/models-v1
```

Chaque export est comparé à PyTorch sur une image de type jeu. U-Net est exporté
sans son complément interne à un multiple de 8 (figé par le traçage) :
l'application le réalise (`pad = 8` dans le manifeste). Les fichiers sont
écrits dans le dossier de modèles utilisateur et décrits dans
`models/manifest.json` (taille, SHA-256, URL), à publier comme ressources
d'une GitHub Release.

## Empaquetage

```bash
packaging/linux/build_appimage.sh          # dist/Sup-Eirb.AppImage (télécharge appimagetool)
packaging/macos/build_dmg.sh               # sur un Mac
# Windows : PyInstaller puis ISCC packaging\windows\sup-eirb.iss (voir la CI)
```

Le bundle PyInstaller exclut PyTorch ; l'auto-test (`--self-test`) vérifie la
fenêtre et chaque modèle installé sur GPU et CPU, et échoue si PyTorch est chargé.

## Entraînement sur DeepEIRB

```bash
rsync -az --exclude=.venv --exclude=artifacts --exclude=Existing_Models --exclude=test_data \
      --exclude=.git --exclude=runs ~/Sup-Eirb/ <utilisateur>@deepeirb:/data1/<utilisateur>/Sup-Eirb/
ssh <utilisateur>@deepeirb
cd /data1/<utilisateur>/Sup-Eirb
scripts/deepeirb/inspect.sh                              # GPU, disque, datasets
ln -s ../datasets datasets                                # datasets à côté du dépôt
.venv/bin/python -m supeirbnet.prepare subimages --source datasets/DIV2K_train_HR \
      --output datasets/DIV2K_train_sub
.venv/bin/python -m supeirbnet.prepare split-valid --source datasets/DIV2K_valid_HR \
      --output datasets/DIV2K_split
.venv/bin/python scripts/deepeirb/make_configs.py
tmux new -d -s gpu0 'scripts/deepeirb/queue_worker.sh 0'    # file runs/queue.txt
scripts/deepeirb/evaluate_all.sh                          # après entraînement
```

Suivi depuis le PC : `scripts/deepeirb/monitor.sh -w`. Relancer un travailleur
reprend automatiquement un entraînement interrompu (`last.pt`).

## Principes à respecter

- Une seule image en attente entre capture, inférence et affichage.
- Aucun repli silencieux : backend refusé si la sonde échoue ; repli bicubique
  signalé à l'utilisateur.
- Aucune valeur de performance ou de qualité non mesurée dans la documentation.
