$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
$project = 'C:\Projects'
$archive = 'PAPERFIX_MANUSCRIPT\run2'
$inputs = Join-Path $root 'inputs'
$baseline = Join-Path $root 'protected_inputs_preflight.csv'
$log = Join-Path $root 'EXCEPTIONS.jsonl'

function CheckPath([string]$Path, [bool]$MustExist) {
    $full = [IO.Path]::GetFullPath($Path)
    if ($full -cne $Path) { throw "Noncanonical path: $Path => $full" }
    $base = [IO.Path]::GetPathRoot($full)
    $parts = $full.Substring($base.Length).Split('\',[StringSplitOptions]::RemoveEmptyEntries)
    foreach ($part in $parts) {
        $base = Join-Path $base $part
        $item = Get-Item -LiteralPath $base -Force -ErrorAction SilentlyContinue
        if ($null -eq $item) {
            if ($MustExist) { throw "Missing or unreadable: $base" }
            continue
        }
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse point: $base" }
    }
    $full
}

function LocalPath([string]$Relative) {
    $path = CheckPath (Join-Path $root $Relative) $false
    if (!$path.StartsWith($root + '\',[StringComparison]::OrdinalIgnoreCase)) { throw "Out-of-root output: $path" }
    $path
}

$null = CheckPath $root $true
foreach ($dir in 'inputs','scratch','scratch\tmp','scratch\mpl','scratch\cache','scratch\profile','scratch\profile\local','scratch\profile\roaming','s2','replay','replay\figures','replay\captions','replay\tables') {
    $null = New-Item -Path (LocalPath $dir) -ItemType Directory
}

$spec = [Collections.Generic.List[string]]::new()
function AddInputs([string]$parent, [string[]]$names) {
    foreach ($name in $names) { $spec.Add((Join-Path $parent $name)) }
}
AddInputs "$archive\docs" @('FINAL_REPORT.md','FLANK_PLAN.md','FLANK_PLAN_ADDENDUM.md','FLANK_PLAN.md.sha256','ANALYSIS_PLAN_FINAL.md','ANALYSIS_PLAN_FINAL.md.sha256','INTEGRITY_ALERT.md','SUPPLEMENT_MAP.md')
AddInputs "$archive\logs" @('flank_plan_inputs.json','flank_unit_tests.json','integrity_reconciliation.json','sealed_input_manifest.csv','sealed_extraction.json','flank_pilot.json')
AddInputs "$archive\code" @('flank.py','publication.py','analysis.py')
AddInputs "$archive\code\flank_simulator" @('qphysics.py','qphysics_ext.py','engines.py','envs.py','controllers.py')
AddInputs "$archive\data_new" @('MANIFEST.json')
AddInputs "$archive\captions" @('flank_followup.md','flank_followup.md.provenance.json')
foreach ($stem in 'lock_results','grid_cells','shared_settings','probe_information','bootstrap_reconciliation','flank_followup') {
    AddInputs "$archive\tables" @("$stem.csv","$stem.csv.provenance.json")
}
foreach ($setting in 'S0','S1','S2') {
    foreach ($arm in 'rabi','flank','dither') { AddInputs "$archive\data_new" @("${setting}_$arm.npz","${setting}_$arm.json".TrimStart('\')) }
}
foreach ($stem in 'figure1_probe_comparison','figure2_joint_grid','figure3_lock_tolerance') {
    foreach ($size in 'single','double') {
        foreach ($ext in 'pdf','png') { AddInputs "$archive\figures" @("${stem}_$size.$ext","${stem}_$size.$ext.provenance.json") }
        AddInputs "$archive\captions" @("${stem}_$size.md","${stem}_$size.md.provenance.json")
    }
}
AddInputs 'PAPERFIX_FIGS\code' @('figstyle.py')
AddInputs 'PAPERFIX\docs' @('FIX_PHASE_REPORT.md','PAPER_EVIDENCE_INDEX.md')
AddInputs 'PAPERFIX\tables' @('T1_Z1_contrasts.csv','T1_Z1_contrasts.FOOTNOTES.md')
AddInputs "$archive\tables\supplement" @('tier2_A1_fidelity.csv','tier2_A1_fidelity.csv.provenance.json','tier2_A2_paired.csv','tier2_A2_paired.csv.provenance.json')

$rows = foreach ($rel in $spec | Sort-Object -Unique) {
    $source = Join-Path $project $rel
    $destination = LocalPath (Join-Path 'inputs' $rel)
    try {
        $source = CheckPath $source $true
        $original = Get-Item -LiteralPath $source -Force
        if ($original.PSIsContainer) { throw "Expected a regular file: $source" }
        $expected = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
        $null = [IO.Directory]::CreateDirectory((Split-Path -Parent $destination))
        [IO.File]::Copy($source,$destination,$false)
        $actual = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -cne $expected) { throw "Copy SHA256 expected $expected, observed $actual at $destination" }
        [pscustomobject]@{original=$source;copy=$destination;sha256=$expected;bytes=$original.Length;mtime_utc=$original.LastWriteTimeUtc.ToString('o');status='MATCH'}
    } catch {
        $event=[ordered]@{time=[datetimeoffset]::Now.ToString('o');type='integrity or boundary';task='preflight copy';input=$source;output=$destination;expected='regular readable file and matching copied SHA-256';observed=$_.Exception.Message;command='preflight.ps1';attempted_recovery='none';disposition='blocked input'}
        Add-Content -LiteralPath $log -Value ($event | ConvertTo-Json -Compress) -Encoding utf8
        [pscustomobject]@{original=$source;copy=$destination;sha256='';bytes='';mtime_utc='';status='BLOCKED'}
        if ($_.Exception.Message -match 'Reparse|Out-of-root|Noncanonical') { throw }
    }
}
$rows | Export-Csv -LiteralPath $baseline -NoTypeInformation -Encoding utf8
$rows | Group-Object status | Select-Object Name,Count

