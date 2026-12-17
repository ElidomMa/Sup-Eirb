"""Catalogue, lancement et détection de la fenêtre des jeux natifs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "sup-eirb"
GAMES_FILE = CONFIG_DIR / "games.json"
from desktop.paths import logs_dir

LOG_DIR = logs_dir()


@dataclass
class Game:
    name: str
    command: list[str]
    # Expression régulière sur WM_CLASS (nécessaire pour Flatpak : PID isolés).
    window_class: str = ""
    # Arguments de taille de fenêtre ; {w} et {h} sont remplacés.
    size_args: list[str] = field(default_factory=list)
    flatpak_id: str = ""
    builtin: bool = False

    def launch_command(self, size: tuple[int, int] | None) -> list[str]:
        extra = []
        if size and self.size_args:
            extra = [arg.format(w=size[0], h=size[1]) for arg in self.size_args]
        return list(self.command) + extra


def _flatpak_installed(app_id: str) -> bool:
    if not shutil.which("flatpak"):
        return False
    for scope in ("--user", "--system"):
        try:
            result = subprocess.run(["flatpak", "info", scope, app_id], capture_output=True,
                                    timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if result.returncode == 0:
            return True
    return False


def builtin_games() -> list[Game]:
    """SuperTuxKart, SuperTux et Xonotic (jeu 3D des mesures), natifs ou Flatpak."""
    games = []
    specs = [
        ("SuperTuxKart", ["supertuxkart"], [], "net.supertuxkart.SuperTuxKart",
         r"(?i)supertuxkart", ["--windowed", "--screensize={w}x{h}"]),
        # Le rendu « auto » de SuperTux 0.7 n'occupe que 3/4 de la fenêtre : OpenGL explicite.
        ("SuperTux", ["supertux2"], ["--renderer", "opengl", "--window"],
         "org.supertuxproject.SuperTux", r"(?i)supertux(?!kart)", ["--geometry", "{w}x{h}"]),
        ("Xonotic", ["xonotic-sdl", "xonotic"], [], "org.xonotic.Xonotic", r"(?i)xonotic",
         ["+vid_fullscreen", "0", "+vid_width", "{w}", "+vid_height", "{h}"]),
    ]
    for name, binaries, base_args, app_id, window_class, size_args in specs:
        native = next((shutil.which(b) for b in binaries if shutil.which(b)), None)
        if native:
            games.append(Game(name, [native] + base_args, window_class, size_args, builtin=True))
        elif _flatpak_installed(app_id):
            games.append(Game(name, ["flatpak", "run", app_id] + base_args, window_class,
                              size_args, flatpak_id=app_id, builtin=True))
    return games


def load_custom_games(path: Path = GAMES_FILE) -> list[Game]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    games = []
    for item in data if isinstance(data, list) else []:
        try:
            games.append(Game(name=str(item["name"]), command=[str(c) for c in item["command"]],
                              window_class=str(item.get("window_class", "")),
                              size_args=[str(a) for a in item.get("size_args", [])],
                              flatpak_id=str(item.get("flatpak_id", ""))))
        except (KeyError, TypeError):
            continue
    return games


def save_custom_games(games: list[Game], path: Path = GAMES_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [{k: v for k, v in asdict(game).items() if k != "builtin"}
               for game in games if not game.builtin]
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    temporary.replace(path)


def game_from_executable(executable: str, arguments: str = "") -> Game:
    path = Path(executable).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"{path} n'est pas un fichier exécutable.")
    return Game(path.stem.replace("_", " ").replace("-", " ").title(),
                [str(path)] + shlex.split(arguments))


def all_games(path: Path = GAMES_FILE) -> list[Game]:
    return builtin_games() + load_custom_games(path)


# --------------------------------------------------------------------------
# Processus
# --------------------------------------------------------------------------

def descendants(pid: int) -> set[int]:
    """PID du processus et de tous ses descendants (lecture de /proc)."""
    children: dict[int, list[int]] = {}
    if not Path("/proc").is_dir():  # Windows, macOS : seul le processus lancé est connu
        return {pid}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        # Le nom peut contenir des espaces : le PPID suit la dernière parenthèse.
        parent = int(stat.rsplit(")", 1)[1].split()[1])
        children.setdefault(parent, []).append(int(entry.name))
    result, stack = set(), [pid]
    while stack:
        current = stack.pop()
        if current in result:
            continue
        result.add(current)
        stack.extend(children.get(current, ()))
    return result


class GameProcess:
    """Jeu lancé dans sa propre session : il survit à un plantage de l'interface."""

    def __init__(self, game: Game, size: tuple[int, int] | None = None, env: dict | None = None):
        self.game = game
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", game.name)
        self.log_path = LOG_DIR / f"{safe}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        self.command = game.launch_command(size)
        environment = dict(os.environ if env is None else env)
        environment.pop("SUP_EIRB_SERVER", None)
        # Les bibliothèques Qt locales de Sup-Eirb ne doivent pas être imposées au jeu.
        environment.pop("LD_LIBRARY_PATH", None)
        environment.pop("QT_QPA_PLATFORM", None)
        if environment.get("XDG_SESSION_TYPE") == "wayland" and environment.get("DISPLAY"):
            environment.setdefault("SDL_VIDEODRIVER", "x11")  # fenêtre XWayland capturable
        self.started_at = time.time()
        # Jeu lancé par chemin absolu : il démarre dans son dossier (données relatives).
        program = Path(self.command[0]) if self.command else None
        cwd = str(program.parent) if program and program.is_absolute() and program.is_file() else None
        with open(self.log_path, "wb") as log:
            self.popen = subprocess.Popen(self.command, stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT, env=environment,
                                          start_new_session=True, cwd=cwd)

    @property
    def pid(self) -> int:
        return self.popen.pid

    def running(self) -> bool:
        return self.popen.poll() is None

    def pids(self) -> set[int]:
        return descendants(self.pid) if self.running() else set()

    def stop(self, timeout: float = 4.0) -> None:
        """Arrête uniquement les processus lancés ici (jamais une autre instance du jeu).

        ``flatpak run`` ne transmet pas SIGTERM au jeu isolé : le signal est envoyé à
        chaque descendant, visibles côté hôte (bwrap puis le jeu).
        """
        if os.name == "nt":  # arbre de processus du jeu uniquement (taskkill /T)
            if self.running():
                subprocess.run(["taskkill", "/T", "/PID", str(self.pid)], capture_output=True)
                try:
                    self.popen.wait(timeout)
                except subprocess.TimeoutExpired:
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.pid)],
                                   capture_output=True)
            return
        pids = descendants(self.pid) if self.running() else set()
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)  # le jeu ferme proprement (SDL_QUIT)
            except ProcessLookupError:
                pass
        deadline = time.time() + timeout
        while time.time() < deadline and any(Path(f"/proc/{pid}").exists() for pid in pids):
            time.sleep(0.1)
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            self.popen.wait(2)
        except subprocess.TimeoutExpired:
            pass


def launches_via_steam(game: Game) -> bool:
    """Le jeu est lancé par Steam (steam://) : la commande se termine aussitôt."""
    return any(argument.startswith("steam://rungameid/") for argument in game.command)


# Fenêtres de lanceurs (« Launching… » de Steam, client Epic…) : jamais le jeu.
LAUNCHER_CLASS = re.compile(r"(?i)\b(steam|steamwebhelper|epicgameslauncher|launcher)\b")


def match_window(windows, game: Game, pids: set[int], ignored: set[int], own_pid: int):
    """Choisit la fenêtre du jeu parmi les fenêtres clientes X11.

    Priorité : titre égal au nom du jeu (jeux Steam, dont le lanceur se termine
    aussitôt), PID du jeu ou de ses descendants, WM_CLASS attendu, titre contenant le
    nom du jeu (fenêtre apparue après le lancement), puis une fenêtre unique apparue
    après le lancement.  Les fenêtres de Sup-Eirb et des lanceurs sont exclues.
    """
    candidates = [w for w in windows if w.pid != own_pid and w.width > 32 and w.height > 32
                  and not LAUNCHER_CLASS.search(w.wm_class)]
    name = game.name.casefold()
    if launches_via_steam(game):
        candidates = [w for w in candidates if "steam" not in w.title.casefold()]
        exact = [w for w in candidates if w.title.strip().casefold() == name]
        if exact:  # jeu déjà ouvert ou fenêtre recréée
            return max(exact, key=lambda w: w.width * w.height)
    by_pid = [w for w in candidates if w.pid in pids]
    if by_pid:
        return max(by_pid, key=lambda w: w.width * w.height)
    if game.window_class:
        pattern = re.compile(game.window_class)
        by_class = [w for w in candidates if pattern.search(w.wm_class)]
        if by_class:
            return max(by_class, key=lambda w: w.width * w.height)
    fresh = [w for w in candidates if w.xid not in ignored]
    # Un onglet de navigateur déjà ouvert peut citer le jeu : titre seulement si la
    # fenêtre est apparue après le lancement.
    by_title = [w for w in fresh if name and name in w.title.casefold()]
    if by_title:
        return max(by_title, key=lambda w: w.width * w.height)
    if launches_via_steam(game):
        return None  # le client Steam peut ouvrir d'autres fenêtres que le jeu
    return fresh[0] if len(fresh) == 1 else None
