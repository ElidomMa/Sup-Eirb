; Installateur Windows : Sup-Eirb-Setup.exe (Inno Setup 6), à partir du dossier PyInstaller.
;   iscc /DAppVersion=0.2.0 packaging\windows\sup-eirb.iss
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
[Setup]
AppId={{6C7B2F3E-5A1D-4E8B-9F2A-3D4C5B6A7E81}
AppName=Sup-Eirb Studio
SetupIconFile=..\sup-eirb.ico
AppVersion={#AppVersion}
AppPublisher=Équipe Sup-Eirb (ENSEIRB-MATMECA)
DefaultDirName={autopf}\Sup-Eirb
DefaultGroupName=Sup-Eirb Studio
; Windows 10 1809 ou plus récent (Windows Graphics Capture, DirectML)
MinVersion=10.0.17763
OutputDir=..\..\dist
OutputBaseFilename=Sup-Eirb-Setup
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
UninstallDisplayIcon={app}\Sup-Eirb.exe

[Languages]
Name: "french"; MessagesFile: "compiler:Languages\French.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Files]
Source: "..\..\build\windows\pyinstaller\Sup-Eirb\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\Sup-Eirb Studio"; Filename: "{app}\Sup-Eirb.exe"
Name: "{group}\Diagnostic de compatibilité"; Filename: "{app}\Sup-Eirb.exe"; Parameters: "--diagnose"
Name: "{autodesktop}\Sup-Eirb Studio"; Filename: "{app}\Sup-Eirb.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"

[Run]
Filename: "{app}\Sup-Eirb.exe"; Description: "{cm:LaunchProgram,Sup-Eirb Studio}"; Flags: nowait postinstall skipifsilent
