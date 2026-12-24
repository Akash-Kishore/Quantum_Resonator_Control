param([Parameter(Mandatory)][ValidateSet('preflight','s2','replay','original','close')][string]$Task)
$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
$python = 'C:\Users\akash\anaconda3\python.exe'
foreach ($path in 'C:\','C:\Projects','C:\Projects\PAPERFIX_MANUSCRIPT',$root,'C:\Users','C:\Users\akash','C:\Users\akash\anaconda3',$python) {
    $item = Get-Item -LiteralPath $path -Force
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse point: $path" }
}
$envMap = @{
    TMP='scratch\tmp'; TEMP='scratch\tmp'; TMPDIR='scratch\tmp'
    MPLCONFIGDIR='scratch\mpl'; XDG_CACHE_HOME='scratch\cache'; XDG_CONFIG_HOME='scratch\profile'
    APPDATA='scratch\profile\roaming'; LOCALAPPDATA='scratch\profile\local'
    JOBLIB_TEMP_FOLDER='scratch\tmp'; NUMBA_CACHE_DIR='scratch\cache'
    PYTHONPYCACHEPREFIX='scratch\cache'
}
foreach ($key in $envMap.Keys) {
    $path = Join-Path $root $envMap[$key]
    for ($dir = Get-Item -LiteralPath $path -Force; $dir.FullName -ne $root; $dir = $dir.Parent) {
        if (!$dir -or ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw "Cache path verification failed: $path" }
    }
    [Environment]::SetEnvironmentVariable($key, $path, 'Process')
}
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLBACKEND = 'Agg'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$start = [datetimeoffset]::UtcNow
$line = "$($start.ToString('o')) START $python -I -S -B .\closeout_run.py $Task (cwd $root)"
Add-Content -LiteralPath (Join-Path $root 'COMMANDS.log') -Value $line -Encoding utf8
& $python '-I' '-S' '-B' '.\closeout_run.py' $Task
$code = $LASTEXITCODE
$end = [datetimeoffset]::UtcNow
Add-Content -LiteralPath (Join-Path $root 'COMMANDS.log') -Value "$($end.ToString('o')) END $Task exit=$code elapsed_s=$(($end-$start).TotalSeconds)" -Encoding utf8
exit $code

