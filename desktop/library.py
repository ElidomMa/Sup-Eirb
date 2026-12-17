"""Bibliothèque des jeux et applications installés.

* Linux : fichiers .desktop (XDG, Flatpak système et utilisateur, Snap) et
  bibliothèques Steam (``steamapps/appmanifest_*.acf``).
* Windows : bibliothèques Steam et raccourcis du menu Démarrer (non testé).
* macOS : applications de /Applications et ~/Applications (non testé).

Chaque entrée est convertie en ``games.Game`` (commande de lancement et, si
connu, classe de fenêtre) ; rien n'est lancé pendant le balayage.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import sys

from desktop.games import Game

FIELD_CODES = re.compile(r"%[fFuUdDnNickvm]")


@dataclass
class LibraryItem:
    name: str
    command: list[str]
    source: str                 # « Steam », « Flatpak », « Application », …
    is_game: bool
    window_class: str = ""
    flatpak_id: str = ""
    icon: str = ""

    def to_game(self) -> Game:
        return Game(self.name, list(self.command), window_class=self.window_class,
                    flatpak_id=self.flatpak_id)


def _xdg_application_dirs() -> list[Path]:
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    data_dirs = [Path(p) for p in os.environ.get("XDG_DATA_DIRS", "/usr/local/share:/usr/share").split(":") if p]
    dirs = [data_home / "applications"] + [d / "applications" for d in data_dirs]
    dirs += [data_home / "flatpak/exports/share/applications",
             Path("/var/lib/flatpak/exports/share/applications"),
             Path("/var/lib/snapd/desktop/applications")]
    seen, result = set(), []
    for d in dirs:
        if d.is_dir() and d.resolve() not in seen:
            seen.add(d.resolve())
            result.append(d)
    return result


def parse_desktop_file(path: Path) -> LibraryItem | None:
    values, in_entry = {}, False
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        line = line.strip()
        if line.startswith("["):
            in_entry = line == "[Desktop Entry]"
            continue
        if in_entry and "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values.setdefault(key.strip(), value.strip())
    if values.get("Type") != "Application" or values.get("NoDisplay") == "true" \
            or values.get("Hidden") == "true" or "Exec" not in values:
        return None
    try:
        command = [part for part in shlex.split(FIELD_CODES.sub("", values["Exec"])) if part]
    except ValueError:
        return None
    if not command:
        return None
    categories = values.get("Categories", "")
    flatpak = values.get("X-Flatpak", "")
    return LibraryItem(values.get("Name", path.stem), command,
                       "Flatpak" if flatpak else ("Snap" if "snap" in str(path) else "Application"),
                       "Game" in categories.split(";"), values.get("StartupWMClass", ""),
                       flatpak, values.get("Icon", ""))


def _steam_roots() -> list[Path]:
    if sys.platform.startswith("win"):
        bases = [Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Steam"]
    elif sys.platform == "darwin":
        bases = [Path.home() / "Library/Application Support/Steam"]
    else:
        bases = [Path.home() / ".steam/steam", Path.home() / ".local/share/Steam",
                 Path.home() / ".var/app/com.valvesoftware.Steam/.local/share/Steam"]
    roots = []
    for base in bases:
        vdf = base / "steamapps/libraryfolders.vdf"
        if vdf.is_file():
            roots.append(base / "steamapps")
            for match in re.finditer(r'"path"\s+"([^"]+)"', vdf.read_text(errors="replace")):
                library = Path(match.group(1).replace("\\\\", "\\")) / "steamapps"
                if library.is_dir() and library not in roots:
                    roots.append(library)
    return roots


def steam_games() -> list[LibraryItem]:
    items, seen = [], set()
    for root in _steam_roots():
        if sys.platform.startswith("win"):
            launcher = ["explorer"]
        elif "com.valvesoftware.Steam" in str(root):  # Steam installé en Flatpak
            launcher = ["flatpak", "run", "com.valvesoftware.Steam"]
        else:
            launcher = ["steam"]
        for manifest in root.glob("appmanifest_*.acf"):
            text = manifest.read_text(errors="replace")
            appid = re.search(r'"appid"\s+"(\d+)"', text)
            name = re.search(r'"name"\s+"([^"]+)"', text)
            if not appid or not name or appid.group(1) in seen:
                continue
            if re.search(r"Steamworks|Proton|Runtime|Redistributable", name.group(1)):
                continue  # composants techniques, pas des jeux
            seen.add(appid.group(1))
            # Le jeu est lancé par le client Steam (pas un descendant de Sup-Eirb) : fenêtre
            # reconnue par sa classe (« steam_app_ID » sous Proton, nom du jeu en natif).
            word = re.escape(re.split(r"[\s:]+", name.group(1))[0])
            items.append(LibraryItem(name.group(1), launcher + [f"steam://rungameid/{appid.group(1)}"],
                                     "Steam", True, rf"(?i)steam_app_{appid.group(1)}\b|{word}"))
    return items


def mac_applications() -> list[LibraryItem]:
    items = []
    for folder in (Path("/Applications"), Path.home() / "Applications"):
        for app in sorted(folder.glob("*.app")) if folder.is_dir() else []:
            items.append(LibraryItem(app.stem, ["open", "-W", str(app)], "Application",
                                     "game" in app.stem.lower()))
    return items


def windows_shortcuts() -> list[LibraryItem]:
    items = []
    folders = [Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
               Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft/Windows/Start Menu/Programs"]
    for folder in folders:
        for link in sorted(folder.rglob("*.lnk")) if folder.is_dir() else []:
            if re.search(r"uninstall|désinstall|readme|help", link.stem, re.I):
                continue
            items.append(LibraryItem(link.stem, ["cmd", "/c", "start", "", "/wait", str(link)],
                                     "Application", False))
    return items


def scan(include_applications: bool = True) -> list[LibraryItem]:
    """Jeux d'abord, puis (option) les autres applications ; doublons de nom retirés."""
    items: list[LibraryItem] = steam_games()
    if sys.platform.startswith("linux"):
        for folder in _xdg_application_dirs():
            for path in sorted(folder.glob("*.desktop")):
                item = parse_desktop_file(path)
                if item is not None:
                    items.append(item)
    elif sys.platform == "darwin":
        items += mac_applications()
    elif sys.platform.startswith("win"):
        items += windows_shortcuts()
    unique, names = [], set()
    for item in sorted(items, key=lambda i: (not i.is_game, i.name.lower())):
        key = item.name.lower()
        if key in names or (not include_applications and not item.is_game):
            continue
        names.add(key)
        unique.append(item)
    return unique
