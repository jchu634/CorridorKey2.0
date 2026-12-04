param(
    [double]$MaxNpuRamGB = 8.0,
    [string]$Clip = 'test\NikoDruid\NikoDruid\Input.MP4',
    [string]$OutRoot = 'out-review\NikoDruid-full',
    [int]$NumFrames = 510,
    [int]$HannChunk = 0,
    [int]$HannStride = 1,
    [switch]$NoLowVram,
    [switch]$EnforceHardCap,
    [switch]$SkipStitch
)

$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    if (Test-Path '.\tmp\iron-env.ps1') {
        . .\tmp\iron-env.ps1
    } else {
        Write-Warning "tmp\iron-env.ps1 not found; assuming XRT/IRON environment is already configured."
    }

    if ($HannChunk -le 0) {
        $HannChunk = if ($MaxNpuRamGB -le 8.0) { 1 } else { 2 }
    }

    $env:CORRIDORKEY_NPU_MAX_MEM_GB = "$MaxNpuRamGB"

    $ClipPath = (Resolve-Path $Clip).Path
    if (-not (Test-Path $OutRoot)) {
        New-Item -ItemType Directory -Path $OutRoot -Force | Out-Null
    }
    $OutRootPath = (Resolve-Path $OutRoot).Path
    $IronOut = Join-Path $OutRootPath 'iron'
    $RocmOut = Join-Path $OutRootPath 'rocm'
    $LogFile = Join-Path $OutRootPath 'iron.log'
    $ErrFile = Join-Path $OutRootPath 'iron.err.log'
    $SummaryFile = Join-Path $OutRootPath 'npu_summary.json'
    $VideoOut = Join-Path (Split-Path $OutRootPath -Parent) 'NikoDruid-ROCm-vs-NPU-full.mp4'

    $PythonExe = if (Test-Path 'tmp\ironenv\Scripts\python.exe') {
        (Resolve-Path 'tmp\ironenv\Scripts\python.exe').Path
    } elseif (Test-Path 'venv\Scripts\python.exe') {
        (Resolve-Path 'venv\Scripts\python.exe').Path
    } else {
        (Get-Command python -ErrorAction Stop).Source
    }

    $InferArgs = @(
        '-u', (Resolve-Path 'infer.py').Path,
        '--input', $ClipPath,
        '--output_dir', $IronOut,
        '--hann_chunk', "$HannChunk",
        '--hann_stride', "$HannStride",
        '--num_frames', "$NumFrames",
        '--output_format', 'exr',
        '--exr_dtype', 'float',
        '--outputs', 'alpha', 'fg',
        '--device', 'npu'
    )
    if (-not $NoLowVram) {
        $InferArgs += '--low_vram'
    }

    Write-Host "=== Starting NPU (IRON) run ($NumFrames frames, max_ram=${MaxNpuRamGB}GB, hann_chunk=$HannChunk, low_vram=$(-not $NoLowVram)) ==="
    Write-Host "Python: $PythonExe"
    Write-Host "Log:    $LogFile"

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $proc = Start-Process -FilePath $PythonExe `
        -ArgumentList $InferArgs `
        -WorkingDirectory (Get-Location).Path `
        -NoNewWindow -PassThru `
        -RedirectStandardOutput $LogFile `
        -RedirectStandardError $ErrFile

    $maxBytes = [int64]([math]::Round($MaxNpuRamGB * 1GB))
    $jobHandle = [IntPtr]::Zero
    if ($EnforceHardCap -and $maxBytes -gt 0) {
        if (-not ('NpuJobCap' -as [type])) {
            Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class NpuJobCap {
    [StructLayout(LayoutKind.Sequential)]
    struct JOBOBJECT_BASIC_LIMIT_INFORMATION {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize;
        public UIntPtr MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct IO_COUNTERS {
        public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount;
        public ulong ReadTransferCount, WriteTransferCount, OtherTransferCount;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
        public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
        public IO_COUNTERS IoInfo;
        public UIntPtr ProcessMemoryLimit;
        public UIntPtr JobMemoryLimit;
        public UIntPtr PeakProcessMemoryUsed;
        public UIntPtr PeakJobMemoryUsed;
    }
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string lpName);
    [DllImport("kernel32.dll")]
    static extern bool SetInformationJobObject(IntPtr hJob, int infoType, IntPtr lpJobObjectInfo, uint cbJobObjectInfoLength);
    [DllImport("kernel32.dll")]
    static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);
    [DllImport("kernel32.dll")]
    public static extern bool CloseHandle(IntPtr hObject);

    public static IntPtr CapProcess(IntPtr hProcess, ulong maxBytes) {
        IntPtr job = CreateJobObject(IntPtr.Zero, null);
        if (job == IntPtr.Zero) return IntPtr.Zero;
        var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
        info.BasicLimitInformation.LimitFlags = 0x00000200; // JOB_OBJECT_LIMIT_JOB_MEMORY
        info.JobMemoryLimit = new UIntPtr(maxBytes);
        int size = Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
        IntPtr ptr = Marshal.AllocHGlobal(size);
        try {
            Marshal.StructureToPtr(info, ptr, false);
            if (!SetInformationJobObject(job, 9, ptr, (uint)size) || !AssignProcessToJobObject(job, hProcess)) {
                CloseHandle(job);
                return IntPtr.Zero;
            }
        } finally {
            Marshal.FreeHGlobal(ptr);
        }
        return job;
    }
}
"@
        }
        $jobHandle = [NpuJobCap]::CapProcess($proc.Handle, [uint64]$maxBytes)
        if ($jobHandle -ne [IntPtr]::Zero) {
            Write-Host "Enforced Windows Job Object memory cap: ${MaxNpuRamGB} GiB"
        } else {
            Write-Warning "Could not attach Windows Job Object memory cap."
        }
    }

    $rootPid = $proc.Id
    $peakWsBytes = [int64]0
    $peakPrivBytes = [int64]0
    $peakGpuDedBytes = [int64]0
    $peakGpuSharedBytes = [int64]0
    $peakAdapterDedBytes = [int64]0
    $peakAdapterSharedBytes = [int64]0
    $warnedOverBudget = $false

    while (-not $proc.HasExited) {
        $treePids = @($rootPid)
        try {
            $children = Get-CimInstance Win32_Process -Filter "ParentProcessId = $rootPid" -ErrorAction SilentlyContinue
            foreach ($c in $children) { $treePids += [int]$c.ProcessId }
        } catch {}

        $wsSum = [int64]0
        $privSum = [int64]0
        foreach ($pId in $treePids) {
            try {
                $p = Get-Process -Id $pId -ErrorAction SilentlyContinue
                if ($p) {
                    $wsSum += [int64]$p.WorkingSet64
                    $privSum += [int64]$p.PrivateMemorySize64
                }
            } catch {}
        }
        if ($wsSum -gt $peakWsBytes) { $peakWsBytes = $wsSum }
        if ($privSum -gt $peakPrivBytes) { $peakPrivBytes = $privSum }

        if (-not $warnedOverBudget -and $maxBytes -gt 0 -and $wsSum -gt $maxBytes) {
            Write-Warning ("NPU process tree RAM ($([math]::Round($wsSum / 1GB, 2)) GiB) exceeded ${MaxNpuRamGB} GiB budget.")
            $warnedOverBudget = $true
        }

        try {
            $dedSum = [int64]0
            $shrSum = [int64]0
            foreach ($pId in $treePids) {
                $pc = Get-Counter "\GPU Process Memory(pid_${pId}_*)\Dedicated Usage","\GPU Process Memory(pid_${pId}_*)\Shared Usage" -ErrorAction SilentlyContinue
                if ($pc) {
                    foreach ($s in $pc.CounterSamples) {
                        if ($s.Path -like '*dedicated usage*') { $dedSum += [int64]$s.CookedValue }
                        elseif ($s.Path -like '*shared usage*') { $shrSum += [int64]$s.CookedValue }
                    }
                }
            }
            if ($dedSum -gt $peakGpuDedBytes) { $peakGpuDedBytes = $dedSum }
            if ($shrSum -gt $peakGpuSharedBytes) { $peakGpuSharedBytes = $shrSum }
        } catch {}

        try {
            $ac = Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage' -ErrorAction SilentlyContinue
            if ($ac) {
                $adDed = [int64]0
                $adShr = [int64]0
                foreach ($s in $ac.CounterSamples) {
                    if ($s.Path -like '*dedicated usage*' -and [int64]$s.CookedValue -gt $adDed) { $adDed = [int64]$s.CookedValue }
                    elseif ($s.Path -like '*shared usage*' -and [int64]$s.CookedValue -gt $adShr) { $adShr = [int64]$s.CookedValue }
                }
                if ($adDed -gt $peakAdapterDedBytes) { $peakAdapterDedBytes = $adDed }
                if ($adShr -gt $peakAdapterSharedBytes) { $peakAdapterSharedBytes = $adShr }
            }
        } catch {}

        Start-Sleep -Milliseconds 1000
    }

    $proc.WaitForExit()
    $sw.Stop()
    if ($jobHandle -ne [IntPtr]::Zero) {
        [NpuJobCap]::CloseHandle($jobHandle) | Out-Null
    }

    $res = [ordered]@{
        name = 'NPU (IRON)'
        max_npu_ram_gb = $MaxNpuRamGB
        hann_chunk = $HannChunk
        low_vram = (-not $NoLowVram)
        exit_code = $proc.ExitCode
        elapsed_s = [math]::Round($sw.Elapsed.TotalSeconds, 2)
        avg_s_per_frame = if ($NumFrames -gt 0) { [math]::Round($sw.Elapsed.TotalSeconds / [double]$NumFrames, 2) } else { 0 }
        peak_ram_ws_gib = [math]::Round($peakWsBytes / 1GB, 3)
        peak_ram_private_gib = [math]::Round($peakPrivBytes / 1GB, 3)
        peak_vram_proc_dedicated_gib = [math]::Round($peakGpuDedBytes / 1GB, 3)
        peak_vram_proc_shared_gib = [math]::Round($peakGpuSharedBytes / 1GB, 3)
        peak_vram_adapter_dedicated_gib = [math]::Round($peakAdapterDedBytes / 1GB, 3)
        peak_vram_adapter_shared_gib = [math]::Round($peakAdapterSharedBytes / 1GB, 3)
        log = $LogFile
        err = $ErrFile
    }
    $res | ConvertTo-Json -Depth 4 | Set-Content $SummaryFile -Encoding UTF8

    Write-Host "`n=== NPU (IRON) Complete ==="
    $res | Format-Table -AutoSize

    if (-not $SkipStitch -and $proc.ExitCode -eq 0 -and (Test-Path $RocmOut)) {
        Write-Host "=== Stitching side-by-side video ==="
        $StitchPy = if (Test-Path 'venv\Scripts\python.exe') { 'venv\Scripts\python.exe' } else { $PythonExe }
        $swStitch = [System.Diagnostics.Stopwatch]::StartNew()
        & $StitchPy 'scripts\stitch_review.py' `
            $ClipPath $VideoOut `
            --render "ROCm native=$RocmOut" `
            --render "NPU (IRON)=$IronOut"
        $swStitch.Stop()
        Write-Host "Stitched $VideoOut in $([math]::Round($swStitch.Elapsed.TotalSeconds, 1))s (exit=$LASTEXITCODE)"
    }
}
finally {
    Pop-Location
}
