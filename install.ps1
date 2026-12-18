# Aumory installer for Windows.
#   irm https://aumory.com/install.ps1 | iex
# Optional: $env:AUMORY_VERSION = "v0.1.1" to pin a release (default: latest).
#           $env:AUMORY_NO_LOGIN = "1" to skip signing in after install.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Repo = "aumory/aumory"
$InstallDir = Join-Path $HOME ".aumory\bin"

# ASCII-only source: block characters are built from code points so the script
# also works when saved to disk and run by Windows PowerShell 5.1.
$Full = [string][char]0x2588; $Top = [string][char]0x2580; $Bottom = [string][char]0x2584
$Check = [string][char]0x2713; $Cross = [string][char]0x2717

function Get-Mark {
    # The logo: a pixel creature whose face is a prompt and a cursor.
    $px = @(
        "...########...", ".############.", "##############", "##############",
        "##..##########", "###..#####..##", "####..####..##", "#####..###..##",
        "####..####..##", "###..#####..##", "##..##########", "##############",
        ".############.", "..###....###.."
    )
    for ($r = 0; $r -lt $px.Count; $r += 2) {
        $line = ""
        for ($c = 0; $c -lt 14; $c++) {
            $t = $px[$r][$c] -eq "#"; $b = $px[$r + 1][$c] -eq "#"
            $line += if ($t -and $b) { $Full } elseif ($t) { $Top } elseif ($b) { $Bottom } else { " " }
        }
        $line
    }
}

function Write-Logo {
    $mark = @(Get-Mark)
    Write-Host ""
    for ($i = 0; $i -lt $mark.Count; $i++) {
        Write-Host ("  " + $mark[$i]) -NoNewline -ForegroundColor White
        if ($i -eq 3) { Write-Host "    aumory" -ForegroundColor White -NoNewline }
        if ($i -eq 4) { Write-Host "    The coding agent for your terminal" -ForegroundColor DarkGray -NoNewline }
        Write-Host ""
    }
    Write-Host ""
}

function Write-Step($text) { Write-Host "  " -NoNewline; Write-Host $Check -ForegroundColor Green -NoNewline; Write-Host " $text" }
function Write-Fail($text) { Write-Host "  " -NoNewline; Write-Host $Cross -ForegroundColor Red -NoNewline; Write-Host " $text"; throw $text }

function Get-LatestTag {
    # The /releases/latest page redirects to /releases/tag/<tag>; read it without following.
    try {
        $req = [Net.HttpWebRequest]::Create("https://github.com/$Repo/releases/latest")
        $req.AllowAutoRedirect = $false
        $req.Method = "HEAD"
        $res = $req.GetResponse()
        $loc = $res.Headers["Location"]
        $res.Close()
        if ($loc -match "/tag/([^/]+)$") { return $Matches[1] }
    } catch {}
    return $null
}

function Install-Aumory {
    Write-Logo

    if ($env:PROCESSOR_ARCHITECTURE -ne "AMD64") {
        Write-Fail "Unsupported architecture: $env:PROCESSOR_ARCHITECTURE. Aumory ships for 64-bit x86 Windows."
    }
    $asset = "aumory-x86_64-pc-windows-msvc.zip"
    Write-Step "Windows x64"

    $version = $env:AUMORY_VERSION
    if (-not $version) { $version = Get-LatestTag }
    if (-not $version) { Write-Fail "Could not find the latest release. Check your connection and try again." }
    $base = "https://github.com/$Repo/releases/download/$version"

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("aumory-" + [Guid]::NewGuid())
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        $zip = Join-Path $tmp $asset
        try { Invoke-WebRequest "$base/$asset" -OutFile $zip -UseBasicParsing }
        catch { Write-Fail "Download failed: $base/$asset" }
        $size = "{0:N1} MB" -f ((Get-Item $zip).Length / 1MB)
        Write-Step "Downloaded aumory $version ($size)"

        $sums = (Invoke-WebRequest "$base/SHA256SUMS" -UseBasicParsing).Content
        if ($sums -is [byte[]]) { $sums = [Text.Encoding]::UTF8.GetString($sums) }
        $line = ($sums -split "`n") | Where-Object { $_ -match "\s\*?$([regex]::Escape($asset))\s*$" } | Select-Object -First 1
        if (-not $line) { Write-Fail "No checksum found for $asset." }
        $expected = ($line -split "\s+")[0].ToLower()
        $actual = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
        if ($expected -ne $actual) { Write-Fail "Checksum mismatch for $asset. Nothing was installed." }
        Write-Step "Verified SHA-256 checksum"

        Expand-Archive $zip -DestinationPath $tmp -Force
        New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
        Copy-Item (Join-Path $tmp "aumory.exe") (Join-Path $InstallDir "aumory.exe") -Force
        Write-Step "Installed to $InstallDir"
    } finally {
        Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $parts = @($userPath -split ";" | Where-Object { $_ })
    if ($parts -notcontains $InstallDir) {
        [Environment]::SetEnvironmentVariable("Path", (($parts + $InstallDir) -join ";"), "User")
    }
    if (($env:Path -split ";") -notcontains $InstallDir) { $env:Path = "$env:Path;$InstallDir" }
    Write-Step "Added to PATH"

    $exe = Join-Path $InstallDir "aumory.exe"
    $signedIn = Test-Path (Join-Path $HOME ".aumory\device.json")
    if (-not $signedIn -and -not $env:AUMORY_NO_LOGIN) {
        Write-Host ""
        Write-Host "  Sign in to finish setup." -ForegroundColor White
        Write-Host ""
        & $exe login
    }

    Write-Host ""
    Write-Host "  Ready. Open a project folder and run:" -ForegroundColor White
    Write-Host ""
    Write-Host "    aumory" -ForegroundColor Green
    Write-Host ""
}

Install-Aumory
