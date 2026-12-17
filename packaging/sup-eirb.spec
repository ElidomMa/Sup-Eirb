# PyInstaller : application Sup-Eirb (Linux, Windows, macOS), sans PyTorch.
#   pyinstaller --noconfirm packaging/sup-eirb.spec
import sys
from pathlib import Path

root = Path(SPECPATH).parent
datas = [(str(root / "models" / "manifest.json"), "models"),
         (str(root / "models" / "probe.onnx"), "models"),
         (str(root / "models" / "espcn"), "models/espcn"),
         (str(root / "models" / "supeirbnet"), "models/supeirbnet"),
         (str(root / "models" / "team"), "models/team"),
         (str(root / "packaging" / "icons" / "sup-eirb-256.png"), "packaging/icons")]
hidden = ["desktop.pages", "desktop.diagnose", "desktop.backends", "stream_protocol", "remote_inference",
          "super_resolution"]
if sys.platform.startswith("win"):
    hidden.append("desktop.backends.windows")
elif sys.platform == "darwin":
    hidden.append("desktop.backends.macos")
excludes = ["torch", "torchvision", "tensorflow", "matplotlib", "scipy", "pandas", "IPython",
            "tkinter", "PySide6.QtWebEngineCore", "PySide6.QtQuick", "PySide6.QtQml",
            "PySide6.Qt3DCore", "PySide6.QtMultimedia"]

a = Analysis([str(root / "packaging" / "launcher.py")], pathex=[str(root)], datas=datas,
             hiddenimports=hidden, excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)
icon = str(root / "packaging" / ("sup-eirb.ico" if sys.platform.startswith("win") else "sup-eirb.icns"))
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Sup-Eirb", console=False,
          icon=icon if Path(icon).exists() else None)
coll = COLLECT(exe, a.binaries, a.datas, name="Sup-Eirb")
if sys.platform == "darwin":
    app = BUNDLE(coll, name="Sup-Eirb.app", icon=icon if Path(icon).exists() else None,
                 bundle_identifier="fr.enseirb.supeirb",
                 info_plist={"NSHighResolutionCapable": True, "CFBundleDisplayName": "Sup-Eirb Studio",
                             "NSScreenCaptureUsageDescription":
                                 "Sup-Eirb capture la fenêtre du jeu pour la super-résolution."})
