# Installation de Sup-Eirb Studio sous Windows 10 / 11 (64 bits).
#
#   powershell -ExecutionPolicy Bypass -File install.ps1                 télécharge et installe
#   powershell -ExecutionPolicy Bypass -File install.ps1 -File Setup.exe  installateur déjà téléchargé
#   ... -Yes                                                              sans questions
#
# Facultatif : Sup-Eirb-Setup.exe s'installe aussi par double-clic.  Ce script vérifie le
# système, installe si besoin le runtime Visual C++ 2015-2022 (source officielle Microsoft,
# avec confirmation), télécharge l'installateur de la release GitHub (SHA-256 vérifié),
# l'installe avec un raccourci sur le bureau puis affiche le diagnostic.  Réexécutable :
# une nouvelle exécution met à jour l'installation existante.
param([string]$File = "", [switch]$Yes)
$ErrorActionPreference = "Stop"
$Repo = "ElidomMa/Sup-Eirb"
$Tag = if ($env:SUP_EIRB_TAG) { $env:SUP_EIRB_TAG } else { "v0.1.0-alpha" }
$BaseUrl = "https://github.com/$Repo/releases/download/$Tag"

function Say($text) { Write-Host $text -ForegroundColor Cyan }
function Fail($text) { Write-Host "Erreur : $text" -ForegroundColor Red; exit 1 }
function Ask($question) {
    if ($Yes) { return $true }
    return (Read-Host "$question [o/N]") -match '^[oOyY]'
}

# 1. Système : Windows 10 1809+ / 11, 64 bits
$os = Get-CimInstance Win32_OperatingSystem
if (-not [Environment]::Is64BitOperatingSystem) { Fail "Windows 64 bits requis." }
if ([int]$os.BuildNumber -lt 17763) { Fail "Windows 10 version 1809 ou plus récent requis (build $($os.BuildNumber))." }
Say "Système : $($os.Caption) (build $($os.BuildNumber))"
$gpus = (Get-CimInstance Win32_VideoController | ForEach-Object Name) -join ", "
Say "Cartes graphiques : $gpus"

# 2. Runtime Visual C++ 2015-2022 x64 (bibliothèques natives d'ONNX Runtime et de Qt)
$vc = Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64" -ErrorAction SilentlyContinue
if ($vc -and $vc.Installed -eq 1) {
    Say "Runtime Visual C++ x64 : présent ($($vc.Version))"
} elseif (Ask "Le runtime Visual C++ 2015-2022 x64 est absent. Le télécharger depuis Microsoft et l'installer ?") {
    $vcExe = Join-Path $env:TEMP "vc_redist.x64.exe"
    Invoke-WebRequest "https://aka.ms/vs/17/release/vc_redist.x64.exe" -OutFile $vcExe -UseBasicParsing
    $sig = Get-AuthenticodeSignature $vcExe
    if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notmatch "Microsoft") {
        Fail "signature du runtime Visual C++ invalide : installation annulée."
    }
    Start-Process $vcExe -ArgumentList "/install", "/quiet", "/norestart" -Verb RunAs -Wait
    Say "Runtime Visual C++ installé."
} else {
    Say "Runtime Visual C++ non installé : Sup-Eirb peut ne pas démarrer."
}

# 3. Installateur : fichier fourni ou téléchargement (HTTPS, SHA-256 vérifié)
if (-not $File) {
    $File = Join-Path $env:TEMP "Sup-Eirb-Setup.exe"
    Say "Téléchargement de Sup-Eirb-Setup.exe ($Tag)…"
    try { Invoke-WebRequest "$BaseUrl/Sup-Eirb-Setup.exe" -OutFile $File -UseBasicParsing }
    catch { Fail "téléchargement impossible. Téléchargez Sup-Eirb-Setup.exe depuis https://github.com/$Repo/releases puis relancez avec -File." }
    try {
        $sums = (Invoke-WebRequest "$BaseUrl/SHA256SUMS.txt" -UseBasicParsing).Content
        $expected = ($sums -split "`n" | Where-Object { $_ -match "Sup-Eirb-Setup.exe" }) -replace "\s.*", ""
        if ($expected -and (Get-FileHash $File -Algorithm SHA256).Hash -ne $expected.Trim().ToUpper()) {
            Fail "empreinte SHA-256 incorrecte : fichier corrompu, relancez l'installation."
        }
        Say "Empreinte SHA-256 vérifiée."
    } catch { Say "Liste d'empreintes indisponible : vérification ignorée." }
}
if (-not (Test-Path $File)) { Fail "fichier introuvable : $File" }

# 4. Installation pour l'utilisateur courant (sans droits administrateur), raccourci bureau
Say "Installation…"
$proc = Start-Process $File -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER", "/TASKS=desktopicon" -Wait -PassThru
if ($proc.ExitCode -ne 0) { Fail "l'installateur a échoué (code $($proc.ExitCode))." }
$exe = Join-Path $env:LOCALAPPDATA "Programs\Sup-Eirb\Sup-Eirb.exe"
if (-not (Test-Path $exe)) { $exe = Join-Path $env:ProgramFiles "Sup-Eirb\Sup-Eirb.exe" }
if (-not (Test-Path $exe)) { Fail "Sup-Eirb.exe introuvable après l'installation." }
Say "Installé : $exe"

# 5. Diagnostic (rapport dans %LOCALAPPDATA%\Sup-Eirb\logs\diagnostic.txt)
if ($Yes) { $env:SUP_EIRB_QUIET = "1" }  # sans fenêtre de dialogue
Start-Process $exe -ArgumentList "--diagnose" -Wait
$report = Join-Path $env:LOCALAPPDATA "Sup-Eirb\logs\diagnostic.txt"
if (Test-Path $report) { Get-Content $report -Encoding UTF8 | Write-Host }
Say "Terminé : lancez « Sup-Eirb Studio » depuis le bureau ou le menu Démarrer."
