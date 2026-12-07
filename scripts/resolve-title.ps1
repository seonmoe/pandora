# Resolve a user-supplied executable or a directory containing it.
function Resolve-TitleExe([string]$Path) {
    if (-not $Path) { return }
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        return (Resolve-Path -LiteralPath $Path).Path
    }
    $exes = @(Get-ChildItem -LiteralPath $Path -Filter '*.exe' -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -ne 'pandora.exe' })
    if ($exes.Count -eq 1) { return $exes[0].FullName }
    $preferred = @($exes | Where-Object { $_.Name -like 'game*' })
    if ($preferred.Count -eq 1) { return $preferred[0].FullName }
}
