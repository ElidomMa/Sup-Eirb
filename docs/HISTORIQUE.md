# Sup-Eirb — historique du développement (ancien README)

## État du projet (décembre 2026)

| Élément | État vérifié |
|---|---|
| Application desktop Linux X11 (jeu natif, capture, mode jeu jouable, enregistrement, historique) | fonctionnelle, testée sur ce poste |
| Jeu réel (SuperTux, SuperTuxKart), GTX 1650, ESPCN ×2 | 720p : 60 FPS (plafond de capture), latence 16 ms ; 1080p : 40,6 FPS, 36 ms ; focus, souris confinée, Ctrl+F6, sans boucle de capture |
| Endurance (SuperTuxKart, mode jeu, enregistrement 1 image/s) | 12 min continues mesurées : 59,9 FPS, latence 15,5 ms (p95 19 ms), mémoire stable (1378 → 1375 Mio), 734 paires écrites, 0 ignorée ; **30 min continues non atteintes** (session verrouillée puis jeu fermé à 12 min ; une course de 17,7 min s'était terminée normalement auparavant) |
| Inférence ONNX Runtime sans PyTorch (CUDA, DirectML, Core ML, OpenVINO, CPU) | Linux testé (CUDA + CPU) ; autres non testés |
| Bundle Linux PyInstaller (`--self-test`) | construit et vérifié ; AppImage : script prêt, assemblage par la CI |
| Windows (`Sup-Eirb-Setup.exe`) et macOS (`.dmg`) | construits par GitHub Actions ; **non validés sur machine réelle** |
| Sup-EirbNet (architecture, entraînement, évaluation, export ONNX) | implémenté ; entraînements en cours sur DeepEIRB |

- Guide utilisateur : [docs/USER_GUIDE.md](docs/USER_GUIDE.md)
- Documentation développeur : [docs/DEVELOPER.md](docs/DEVELOPER.md)
- Architecture Sup-EirbNet et mesures : [docs/SUPEIRBNET.md](docs/SUPEIRBNET.md)
- Audit : [docs/AUDIT.md](docs/AUDIT.md)

## Application desktop : super-résolution de jeux natifs en temps réel

```bash
cd ~/Sup-Eirb && ./launch.sh
```

1. Choisir le jeu (SuperTuxKart ou SuperTux ; **+** ajoute un exécutable), puis **▶ Lancer**.
   Le jeu tourne dans son propre processus ; sa fenêtre est détectée
   automatiquement (PID, sinon `WM_CLASS`), sans sélection de zone.
2. Modèle, facteur et backend (CPU, GPU local, serveur DeepEIRB) se changent
   pendant la partie, sans relancer le jeu. Seuls les facteurs dont les poids
   existent sont proposés. La **résolution réduite d'entrée** (largeur × hauteur
   libres) fixe la taille de la fenêtre du jeu au lancement et la taille envoyée
   au modèle. Défaut : ESPCN x2, 640 × 360 ; les choix sont mémorisés et ne
   sont jamais modifiés automatiquement.
3. **⛶ Plein écran jouable** : on voit uniquement le rendu super-résolu et on
   joue au clavier et à la souris. `Ctrl+Maj+F12` quitte, `Ctrl+F5` change de
   modèle, `Ctrl+F9` capture.
4. **📷 Capture** / **● Enregistrer** (fréquence réglable), onglet **Historique**.

### Architecture

```text
jeu (processus indépendant)
  └─ capture X11 : XComposite + XShm, fenêtre cliente seule ──► 1 image en attente
        └─ inférence (1 thread, modèles chargés 1 fois, inference_mode)
             ├─ local : ESPCN (ONNX Runtime CUDA), U-Net / SPAN / EDSR (PyTorch CUDA ou CPU)
             └─ DeepEIRB : WebSocket binaire persistant, 1 image en vol + 1 en attente
        ──► 1 résultat en attente ──► affichage Qt (fenêtre ou mode jeu)
                                  └─► enregistrement (thread dédié, file bornée, jamais bloquant)
```

- **Dernière image seulement** : capture, inférence et affichage communiquent par
  des emplacements à une place ; une nouvelle image remplace l'ancienne.
- **Mode jeu (X11)** : surcouche plein écran *override-redirect*, non
  focalisable et transparente aux entrées. Le jeu garde le focus clavier ; le
  pointeur réel est confiné à la fenêtre du jeu par des barrières XFixes (pas
  d'événements synthétiques) et un curseur virtuel est dessiné sur l'image
  agrandie. La capture passe par XComposite : la surcouche n'est jamais recapturée.
- **Entrée** : si le jeu impose une fenêtre plus grande que la taille choisie,
  l'image est réduite à cette taille (proportions conservées).
- **Secours** : si le modèle neuronal échoue (CUDA, mémoire, réseau), l'image
  est agrandie en bicubique au même facteur, un message rouge l'indique, un
  nouvel essai a lieu toutes les 3 s ; le jeu et l'application continuent.
- **Précision** : FP32 sur GTX 1650 (FP16 mesuré 4× plus lent et faux :
  4,4 dB d'écart avec FP32). Le serveur n'active FP16 que s'il est mesuré plus
  rapide **et** fidèle (≥ 40 dB) sur une image 640×360.
- **Journaux** : `artifacts/logs/sup-eirb_*.log` (+ `.fault` en cas de plantage
  natif) et un journal par lancement de jeu.

### Captures enregistrées

```text
artifacts/sessions/2026-11-27_15-04-05_SuperTuxKart/
  session.json      jeu, réglages, index des images et métadonnées par image
  performance.csv   une ligne par image : modèle, facteur, backend, tailles,
                    horodatage, capture, inférence, réseau, latence, FPS
  original/f000001.png   entrée réelle du modèle (PNG sans perte)
  enhanced/f000001.png   même identifiant : sortie correspondante
  reprocessed/           modèles appliqués plus tard depuis l'Historique
```

L'Historique ouvre aussi les anciens dossiers `artifacts/captures/`, parcourt
les images (◀ ▶), applique U-Net, ESPCN, SPAN… sur un original et compare deux
versions côte à côte ou au curseur.

### Installation (PC Ubuntu)

```bash
cd ~/Sup-Eirb
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # sans PyTorch
# Jeux sans droits administrateur (Flathub) :
flatpak remote-add --user --if-not-exists flathub https://dl.flathub.org/repo/flathub.flatpakrepo
flatpak install --user -y flathub net.supertuxkart.SuperTuxKart org.supertuxproject.SuperTux
./launch.sh
```

### Serveur DeepEIRB (RTX 6000 Ada)

Sur DeepEIRB, une fois le code mis à jour dans `/data1/<utilisateur>/Sup-Eirb` (même
contenu que le PC, sans `.venv` ni `artifacts`) :

```bash
cd /data1/<utilisateur>/Sup-Eirb
uv pip install --python .venv/bin/python -r requirements-server.txt
./start_server.sh            # GPU physique 1, FP16 validé automatiquement
```

Envoi du code depuis le PC (les poids restent sur DeepEIRB) :

```bash
rsync -av --exclude='.venv' --exclude='artifacts' --exclude='Existing_Models' \
  --exclude='test_data' --exclude='__pycache__' ~/Sup-Eirb/ <utilisateur>@deepeirb:/data1/<utilisateur>/Sup-Eirb/
```

Sur le PC, terminal 1 (tunnel, à laisser ouvert) :

```bash
ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L 127.0.0.1:18000:127.0.0.1:8000 <utilisateur>@deepeirb
```

Terminal 2 :

```bash
cd ~/Sup-Eirb
curl http://127.0.0.1:18000/health          # doit contenir "stream"
.venv/bin/python scripts/benchmark_remote.py --sizes 640x360,480x270 --scales 2 \
  --output artifacts/performance/remote_vs_local.json   # GTX 1650 vs RTX 6000 Ada
./launch.sh                                   # backend « Serveur DeepEIRB »
```

Le protocole `/ws` envoie des messages binaires (entête JSON court + JPEG
95, retour JPEG 90 ; « Brut » sans perte pour un réseau local rapide). Pas de
Base64 ni de PNG en temps réel. `/health` et `/infer` restent compatibles avec
l'ancienne interface (`start_local.sh`).

### Tests

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/soak_test.py --minutes 10      # partie réelle, mode jeu, mesures
```

### Performances mesurées (GTX 1650, PyTorch FP32 / ONNX Runtime CUDA)

Inférence seule, en continu (`scripts/benchmark_remote.py`, détail dans
`artifacts/performance/local_configs.json`). Pendant le jeu, SuperTuxKart est
rendu par l'iGPU Intel : la GTX 1650 reste disponible pour la super-résolution.

| Modèle | 640 × 360 | 480 × 270 | 320 × 180 |
|---|---|---|---|
| ESPCN x2 | 65,7 FPS (14,9 ms) | 114 FPS (8,6 ms) | 225 FPS (4,5 ms) |
| U-Net x2 | 22,9 FPS (43,7 ms) | 38,9 FPS (25,7 ms) | 78,7 FPS (12,7 ms) |
| U-Net x3 | 20,4 FPS (48,9 ms) | 35,0 FPS (28,5 ms) | 73,0 FPS (13,7 ms) |
| U-Net x4 | 17,2 FPS (58,0 ms) | 29,7 FPS (33,6 ms) | 62,9 FPS (15,9 ms) |
| SPAN x2 | 7,7 FPS (130 ms) | 13,4 FPS (74,7 ms) | 28,8 FPS (34,7 ms) |
| SPAN x3 | 7,6 FPS (132 ms) | 13,2 FPS (75,6 ms) | 29,0 FPS (34,5 ms) |
| SPAN x4 | 7,3 FPS (137 ms) | 12,8 FPS (78,3 ms) | 28,0 FPS (35,6 ms) |

Pour 30 FPS en local : ESPCN partout, U-Net à 480 × 270 ou moins, SPAN vers
320 × 180 ; au-delà, utiliser DeepEIRB. FP16 est 4× plus lent et faux sur
GTX 1650 (4,4 dB d'écart avec FP32) ; ONNX Runtime CUDA n'apporte rien
(U-Net 43,6 ms contre 42,1 ms en PyTorch). En partie réelle (SuperTuxKart en
course, mode jeu, enregistrement 1 image/s, 61 s), ESPCN x2 640 × 360 :
57,4 FPS moyens, 55 FPS minimum, latence capture → écran 26 ms médiane /
37 ms p95, 308 Mio de VRAM (`scripts/soak_test.py`).

### Limitations

- **Wayland** : la capture passe par XWayland (jeux SDL lancés avec
  `SDL_VIDEODRIVER=x11`) ou par XDG Desktop Portal + PipeWire (sélecteur
  système à valider une fois). Wayland interdit à une application de se placer
  au-dessus d'une autre en plein écran sans focus et de confiner le pointeur
  d'un autre client : le mode jeu interactif est réservé à X11 (« Ubuntu sur
  Xorg ») ; sous Wayland, F11 affiche la vue super-résolue en plein écran à
  côté du jeu. Le chemin Wayland n'a pas pu être testé sur ce poste (X11).
- Le curseur virtuel suit le pointeur avec un gain égal au facteur d'affichage
  (mouvements plus rapides à l'écran) ; il se masque après 2 s d'immobilité.
- SuperTuxKart signale « Screen size is too small » sous 800×600 mais reste
  jouable ; en menu il peut agrandir sa fenêtre (857×638 mesuré) : l'entrée
  est alors réduite à 640×360 au maximum.
- SuperTux 0.7 (Flatpak) n'utilise que 3/4 de sa fenêtre avec le rendu « auto » :
  Sup-Eirb le lance avec `--renderer opengl`.
- ESPCN n'existe qu'en x2 (poids TF-ESPCN, Apache 2.0, `models/espcn/`) et
  n'est pas servi par DeepEIRB (U-Net, SPAN, EDSR x2/x3/x4).
- Les performances DeepEIRB dépendent du réseau ; elles n'ont pas pu être
  mesurées depuis ce poste (SSH vers DeepEIRB injoignable pendant le travail).

---

## Ancienne interface de comparaison (`./run.sh`)

Sup-Eirb est une démonstration simple de comparaison de modèles de
super-résolution. Les modèles proposés doivent provenir de la branche
`corrections`, avoir leurs poids entraînés présents et disposer d'un
adaptateur validé. La même image basse résolution est alors envoyée aux deux
workers, puis les résultats sont affichés côte à côte.

```text
jeu choisi -> capture QtWebEngine ou MSS -> réduction 320/480/640
                                      +-> modèle 1 de corrections -> panneau gauche
                                      +-> modèle 2 de corrections -> panneau droit
```

## Fichiers

- `main.py` : lance l'application.
- `game.py` : navigateur intégré, clavier, souris, Pointer Lock et capture.
- `capture.py` : liste des fenêtres X11 et capture MSS de Firefox.
- `super_resolution.py` : inventaire strict et détection des modèles de
  `corrections`.
- `sequence.py` : tri numérique, lecture bornée et historique des séquences.
- `interface.py` : fenêtre redimensionnable, séparateur, mesures et plein écran.

## Installation et lancement

L'environnement `.venv` étant déjà fourni :

```bash
cd ~/Sup-Eirb
python -m pip install -r requirements-client.txt   # + PyTorch pour les modèles locaux
python main.py
```

La fenêtre de configuration propose deux modèles et un facteur commun. Si
moins de deux modèles fonctionnels sont disponibles, elle affiche un message
explicite et ne permet pas de lancer une comparaison. La barre
supérieure propose ensuite quatre sources :

1. saisir une adresse puis cliquer sur **Ouvrir** pour jouer dans QtWebEngine;
2. cliquer sur **Capturer un jeu Firefox**, choisir une fenêtre puis toute la
   fenêtre ou une région dessinée à la souris.
3. cliquer sur **Ouvrir une image**;
4. cliquer sur **Ouvrir une séquence** pour lire un dossier PNG/JPEG avec
   lecture, pause, précédent, suivant et recommencer.

Dans le second mode, les images traitées sont une copie MSS : le jeu reste
contrôlé depuis Firefox et non depuis les panneaux de comparaison. Ce mode
nécessite Ubuntu X11. Un jeu Firefox en plein écran peut recouvrir ou masquer
la source sur un écran unique; le navigateur intégré est alors recommandé.

La résolution d'entrée est indépendante de la taille de la fenêtre :
`320 × 180` privilégie la vitesse, `480 × 270` est équilibrée et `640 × 360`
privilégie la qualité. L'image est ajustée sans déformation, puis la même
image basse résolution est envoyée aux deux méthodes. Les images agrandies
dans les panneaux ne relancent aucun traitement.

La capture propose `5`, `10`, `15`, `30` et `60 FPS`. Ce réglage
correspond à la fréquence demandée au timer, pas à une garantie : le FPS réel
de capture est mesuré dans l'application. QtWebEngine ou MSS peuvent fournir
moins d'images selon la charge du système.

## Historique des comparaisons

Pour les séquences et les captures du navigateur intégré ou de Firefox, la
ligne **Historique** permet de consulter les **100 dernières comparaisons
terminées**. Les captures ignorées par le traitement ne sont pas enregistrées.
Chaque entrée conserve l'image basse résolution, les deux reconstructions,
le numéro de frame source et les durées de traitement et d'inférence réseau.

- **◀ Précédente**, **Suivante ▶** et le curseur affichent les deux résultats
  d'une même image, sans relancer les modèles.
- **Image 15 / 100** indique la position parmi les comparaisons conservées.
  L'infobulle donne le numéro de frame source et, pour une séquence, le nom
  du fichier. Des numéros de frame peuvent manquer lorsque des captures ont
  été ignorées.
- La capture et l'inférence continuent pendant la consultation, sans remplacer
  les résultats affichés. **Retour au direct** affiche le dernier résultat
  disponible et suit les suivants. Pour une séquence, ce bouton s'appelle
  **Dernier résultat**.
- La navigation reste disponible après une pause ou à la fin d'une séquence.
  Revenir au direct ne redémarre pas une capture mise en pause. Les boutons
  `<` et `>` de lecture continuent de charger les fichiers de la séquence et
  quittent la consultation de l'historique.

Les tableaux NumPy restent sur le CPU et les sorties sont réutilisées sans
copie. Aucun tenseur GPU n'est ajouté à l'historique. Si l'image consultée est
évincée des 100 dernières, elle reste temporairement affichée avec la mention
**Image conservée** : au maximum une comparaison supplémentaire est retenue
jusqu'à la prochaine navigation. **Suivante ▶** rejoint alors la plus ancienne
entrée encore disponible. La mémoire utilisée dépend de la résolution et du
facteur d'agrandissement.

Une nouvelle source, une autre paire de modèles, un autre facteur ou une
autre résolution remet l'historique à zéro. Le mode image fixe conserve ses
métriques et sa carte de différences ; il n'alimente pas cet historique.
Consulter une entrée ne compte pas comme une nouvelle image traitée dans les FPS.

Vérifications :

```bash
.venv/bin/python -m unittest discover -v
.venv/bin/python scripts/check_interface.py --output /tmp/sup-eirb-interface.json
# Même scénario avec les vrais modèles :
.venv/bin/python scripts/check_interface.py --real --output /tmp/sup-eirb-interface-real.json
```

Le scénario graphique vérifie la navigation, les résultats synchronisés,
la capture pendant la consultation, l'éviction et les changements de source.
Il utilise une limite temporaire de trois entrées pour exercer rapidement le
débordement ; les tests unitaires vérifient la limite normale de 100 entrées.
Sous X11, il vérifie également MSS sur la fenêtre de test. Sans écran, le
scénario peut être lancé avec `QT_QPA_PLATFORM=offscreen` (sans le contrôle MSS).

Le bouton **Ouvrir une image** accepte PNG/JPEG/BMP. La photo est réduite de
moitié, puis les deux méthodes reconstruisent la taille originale. L'interface
affiche PSNR et SSIM pour chaque résultat, calculés avec la même référence.
**Afficher les différences** remplace temporairement le second panneau par la
différence amplifiée entre les deux modèles sélectionnés; cette carte ne prouve
pas qu'une méthode est meilleure. La molette sur l'un des deux panneaux applique
le même zoom aux deux images; **Réinitialiser le zoom** revient à 1x.
Pour vérifier que les deux sorties ne sont pas confondues, l'image fixe affiche
aussi leur MAE, leur différence maximale et le pourcentage de pixels différents.

**Comparaison agrandie** masque la zone du jeu ou de l'image originale et
donne presque tout l'espace vertical aux deux résultats. Le séparateur
vertical reste déplaçable. En mode normal, le jeu/image original occupe
environ 35 % et les résultats environ 65 %.

Chaque adaptateur devra déclarer explicitement son périphérique et ses facteurs
compatibles; aucune conversion automatique d'un facteur ou aucun repli
silencieux vers un autre modèle n'est autorisé.
Les paquets NVIDIA listés dans `requirements.txt` fournissent les bibliothèques
compatibles avec ONNX Runtime GPU; le pilote NVIDIA du système reste requis.
F11 active ou désactive le plein écran. Le séparateur vertical peut être déplacé.

## État de la branche corrections

`origin/corrections` contient les familles EDSR, SPAN, Real-ESRGAN et UNet.
Les poids fournis séparément par l'équipe sont stockés localement dans
`Existing_Models/` et ignorés par Git. EDSR, SPAN et UNet sont chargés par
des adaptateurs simples et validés par inférence réelle. Real-ESRGAN possède
des poids x2/x4, mais la branche `corrections` ne fournit pas son architecture
RRDBNet complète; il n'est donc pas proposé comme modèle fonctionnel.

Les facteurs réellement proposés sont EDSR x2/x3/x4, SPAN x2/x3/x4 et
UNet x2/x3/x4. Les facteurs sont déterminés par la présence des poids et ne
sont jamais simulés par un redimensionnement ultérieur.

Les poids locaux nécessaires sont :

- EDSR : `edsrx2.pth`, `edsrx3.pth`, `edsrx4.pth`.
- SPAN : `spanx2_ch52.pth`, `spanx3_ch52.pth`, `spanx4_ch52.pth`.
- U-Net : `unet_x2_best.pt`, `unet_x3_best.pt`, `unet_x4_best.pt`.
- Real-ESRGAN : `RealESRGAN_x2plus.pth` et `RealESRGAN_x4plus.pth`, conservés
  mais non sélectionnables faute d'architecture RRDBNet complète.

Les FPS affichés sont le débit de lots effectivement terminés; les
millisecondes sont mesurées séparément pour chaque méthode. La barre
d'information distingue FPS de capture, FPS de comparaison, capture,
réduction, inférence et temps total. Chaque traitement possède son propre worker et son propre débit. Un seul lot
par modèle est en vol : si un modèle est occupé, seule la dernière image est
conservée; l'autre continue sans l'attendre. Les panneaux affichent donc
leurs FPS réellement affichés séparément, ainsi que le FPS réellement capturé.

Le bouton **Pause / Comparer la même image** arrête la capture sur la dernière
image disponible. Les deux méthodes traitent alors cette même image pour une
comparaison visuelle équitable. Le bouton **Reprendre le temps réel** réactive
la capture indépendante.

Les FPS réels dépendent de la capture, de WebGL/MSS, de Qt, du modèle et de la
charge GPU. Aucun benchmark n'est annoncé tant qu'un modèle de `corrections`
n'est pas effectivement chargé.

À la fermeture, la capture est arrêtée avant les workers, les tâches en attente
sont annulées et les tâches déjà en cours sont attendues brièvement par Qt.
Les `CancelledError` attendues sont ignorées et aucune nouvelle tâche ne peut
être créée pendant l'arrêt.

## Limites

Au démarrage, la zone originale affiche simplement « Ouvrez un jeu, une vidéo
ou une image pour commencer. ». Il ne s'agit pas d'une mesure de jeu.
Le chargement d'un jeu dépend de la connexion réseau et de WebGL.
L'accès CUDA dépend du pilote NVIDIA et des bibliothèques installées. La
capture est volontairement limitée au widget du navigateur, afin de ne jamais
recapturer l'interface Sup-Eirb.

## Sessions de captures originales

La capture en temps réel enregistre automatiquement les originaux PNG dans
`artifacts/captures/<date_session>/`, avant réduction et super-résolution.
Les noms numériques conservent l'ordre chronologique. Le réglage d'enregistrement
propose une capture toutes les cinq secondes à cinq captures par seconde
(une par seconde par défaut), indépendamment des FPS de capture.
Un thread écrit les fichiers avec une file limitée à quatre images ; les
captures supplémentaires sont ignorées si le disque ne suit pas.

**Arrêter**, la pause et le changement de source arrêtent la session.
La reprise démarre une nouvelle session. La fermeture attend les écritures
restantes sans bloquer l'interface.

**Historique** permet de choisir une session persistante. Les boutons
**Précédent / Suivant** parcourent les originaux et lancent leur comparaison
par U-Net et SPAN avec le pipeline existant. L'original et les deux résultats
s'affichent côte à côte. Les poids compatibles des deux modèles sont requis.

### Lancement sans droits administrateur sur cette machine

Les bibliothèques graphiques manquantes sont extraites localement dans
`artifacts/runtime/root/`. Le lanceur configure leur chemin pour Python
et les processus QtWebEngine, sans modifier le système :

```bash
./run.sh
```

Ce dossier contient des bibliothèques Ubuntu propres à cette machine ;
il ne remplace pas les dépendances système sur une autre distribution.

## Interface locale et GPU DeepEIRB

Le mode distant conserve le jeu, la capture et `artifacts/captures/` sur le PC.
Seule l'entrée réduite est envoyée en PNG sans perte ; les résultats U-Net et
SPAN reviennent en PNG. Le worker existant assure une requête en cours et
une seule image en attente, remplacée par la plus récente. Le délai réseau
est limité à 15 secondes. Une erreur s'affiche dans la barre d'état, sans
bascule vers une inférence locale. En cas d'échec du chargement initial,
rétablir le tunnel puis utiliser **Modèles** pour réessayer.

Le serveur n'importe pas Qt. Il écoute uniquement sur 127.0.0.1:8000,
avec un seul worker et refuse une autre inférence pendant un traitement.
`start_server.sh` sélectionne le GPU physique 1 par son UUID ; CUDA le
renumérote en `cuda:0`. Le démarrage effectue une vraie inférence des deux
modèles et vérifie leurs paramètres, entrées et sorties CUDA, sans repli CPU.
`GET /health` expose le GPU, son UUID, PyTorch et la vérification CUDA.

Sur DeepEIRB, dépendances Python dans le venv uniquement (pas de sudo,
ne pas remplacer le PyTorch CUDA installé) :

```bash
cd /data1/<utilisateur>/Sup-Eirb
uv pip install --python .venv/bin/python -r requirements-server.txt
./start_server.sh
```

Depuis un terminal du PC Ubuntu, synchroniser le code si nécessaire.
Les poids restent sur DeepEIRB ; le client n'a besoin ni de poids ni de PyTorch :

```bash
mkdir -p ~/Sup-Eirb
rsync -av --exclude='.venv' --exclude='artifacts' --exclude='Existing_Models' --exclude='test_data' --exclude='__pycache__' <utilisateur>@deepeirb:/data1/<utilisateur>/Sup-Eirb/ ~/Sup-Eirb/
cd ~/Sup-Eirb
python3 -m venv .venv  # uniquement si absent
.venv/bin/python -m pip install -r requirements-client.txt
```

Dans un terminal du PC, garder le tunnel ouvert :

```bash
ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -L 127.0.0.1:18000:127.0.0.1:8000 <utilisateur>@deepeirb
```

Dans un autre terminal du PC (session graphique Ubuntu) :

```bash
cd ~/Sup-Eirb
./start_local.sh
```

Le lanceur local masque tous les GPU à CUDA et active le client HTTP.
Aucun modèle local n'est chargé, y compris si le réseau est interrompu.
Le serveur et le client utilisent x2 par défaut. Pour x3 ou x4, définir
`SUP_EIRB_SCALE=3` ou `4` devant les deux commandes de lancement.

Vérification facultative depuis le PC :

```bash
curl http://127.0.0.1:18000/health
```
