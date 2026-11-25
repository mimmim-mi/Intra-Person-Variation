$ErrorActionPreference = 'Stop'

$miktexBin = 'C:\Users\Admin\AppData\Local\Programs\MiKTeX\miktex\bin\x64'
$xelatex = Join-Path $miktexBin 'xelatex.exe'
$biber = Join-Path $miktexBin 'biber.exe'
$reportDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$outputDir = Join-Path (Split-Path -Parent $reportDir) 'output\pdf'

if (-not (Test-Path -LiteralPath $xelatex)) {
    throw "Khong tim thay XeLaTeX tai $xelatex"
}

Push-Location $reportDir
try {
    & $xelatex --enable-installer --interaction=nonstopmode --halt-on-error main.tex
    & $biber main
    & $xelatex --enable-installer --interaction=nonstopmode --halt-on-error main.tex
    & $xelatex --enable-installer --interaction=nonstopmode --halt-on-error main.tex

    New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
    Copy-Item -LiteralPath (Join-Path $reportDir 'main.pdf') `
        -Destination (Join-Path $outputDir 'bao_cao_project_i.pdf') -Force
}
finally {
    Pop-Location
}

