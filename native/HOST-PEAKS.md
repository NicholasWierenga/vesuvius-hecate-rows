# Measuring Windows worker memory

[Try the generated tests](#try-the-counters-without-a-model) for a CPU-only demonstration.

Add `--host-peaks` once to your existing `native/run.py --run S` or `--run C` command. All prerequisites and guards still apply. Omit it for a dry plan, `--check`, or the original output format. Follow the [native run instructions](README.md#opt-in-to-one-run) and verify that `native/host_peaks.py` is present in the trusted checkout. The ordinary `--check` does not validate that helper. Incomplete observation can leave a measured export marked `INCOMPLETE` even if the worker itself exited successfully.

A successful measured run adds `host_peaks` with `schema` 1 to stdout JSON only. Capture stdout and stderr separately outside the input, checkout and job trees. Wait for launcher exit code 0. Require one complete JSON object with the expected `mode`, `status` of `ok`, `counters` and `host_peaks`. Verify that the job outputs exist and the job root has no `INCOMPLETE` marker. The launcher flushes JSON **before** removing that marker. Isolate partial jobs.

## Reading the numbers

| Field | Meaning |
| --- | --- |
| `guard_sum_rss_bytes` | Largest psutil process-tree RSS sum checked against the 11.5 GiB guard. |
| `sample_sum_rss_bytes` | Largest sum of current working sets in a separate, sequential Windows Job sweep following the guard check. |
| `sample_max_rss_bytes` | Largest individual current working set read in an accepted sweep. |
| `root_peak_working_set_bytes` | Windows working-set high water for the direct child, possibly a virtual environment redirector. |
| `max_member_peak_working_set_bytes` | Largest individual Windows working-set high water across all members. |
| `peak_process_commit_bytes` | Highest commitment of any one Job member. |
| `peak_job_commit_bytes` | Peak aggregate Job commitment. |

Only `guard_sum_rss_bytes` is checked against 11.5 GiB. Working set measures resident pages. It cannot tell you how much total physical RAM another workload could use.

Sequential reads can miss spikes, combine staggered peaks and count shared pages twice. A member can start after enumeration. The extra sweep adds work to the usual 0.2-second polling loop. Commitment can include nonresident pages. These counters neither identify the numerical process nor measure GPU or whole-machine memory. Never add individual peaks.

## Checking coverage

`samples` counts accepted sweeps. `skipped_sweeps` counts sweeps discarded when a listed member exits during inspection. Every member, even a brief helper, must appear in an accepted sweep. The launcher retains verified handles through final peak reads. Missing members, more than 64 total `members`, unavailable counters, active processes or Job limit terminations fail the run. Require `active_at_end` zero.

Times are nanoseconds from just before worker resume. `guard_sum_at_ns` marks the first recording of the largest guard sum after the disk check. `sample_sum_at_ns` and `sample_max_at_ns` mark the first sweep ends at their respective maxima. `max_sample_gap_ns` includes both boundary intervals through `final_read_ns`. These times cannot date allocations.

The counters cover the worker Job. The launcher’s preflight and output audit run outside it. The mode requires complete membership coverage and can refuse a job when a brief member escapes observation. An empty Job list contributes neither an accepted nor a skipped sweep. This option cannot recover peaks from previously saved outputs.

Compare matching fields on sequential runs with measurement enabled for both, using the same machine, software, source and workload. Report coverage and failures. Verify output agreement separately.

## Try the counters without a model

These local checks use no surface, checkpoint or GPU. The portable test works with Python 3.12 and the standard library. A bare dry plan and these simulated tests work on Linux. Measuring a Windows Job requires native Windows.

In PowerShell at the trusted checkout root, set `$PythonExe` to your Python executable. For the first command you can also use `python3 -I -B -S native/test_host_peaks.py` in a Linux shell.

```powershell
& $PythonExe -I -B -S native/test_host_peaks.py
if ($LASTEXITCODE -ne 0) { throw 'The simulated checks failed.' }
```

### Exercise the Windows counters

Use 64-bit Windows, Python 3.12 and psutil 7.2.2. Check that Python already uses a private, writable temporary directory outside the checkout. This test requires more than 20 GiB of available physical RAM and support for nested Job Objects. Use the [selected interpreter](README.md#choose-one-windows-interpreter) in `$PythonExe`.

The next test uses small Windows child processes. It checks a measured success, an ordinary run, a nonzero child exit and an interrupted observation. Each child group has a separate 256 MiB commitment limit. The command selects one of the Python process's allowed CPUs and lowers the priority of that process. The shell and system settings stay unchanged.

```powershell
& $PythonExe -I -B -c "import sys,runpy,psutil; p=psutil.Process(); p.cpu_affinity([p.cpu_affinity()[0]]); p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); sys.argv[0]='native/test_host_peaks_windows.py'; runpy.run_path(sys.argv[0],run_name='__main__')" --generated
if ($LASTEXITCODE -ne 0) { throw 'The Windows checks failed.' }
```

Expect an environment record, one record for each case and a final summary with `passed` equal to 4. To try the short allocation separately, change only the last argument from `--generated` to `--terminal`. That test creates and releases a 16 MiB allocation after a live sample. For `--terminal`, expect `passed` equal to 1 in the summary. On the `case=terminal` record inspect `terminal_control.all_identities` and `terminal_control.captured_extra`. The first indicates coverage of the comparison by the live reader. The second requires the child's OS peak to exceed both live controls by at least 8 MiB. A passing exercise with `captured_extra` false does not demonstrate a missed peak.

### Why record two kinds of peak?

In a Windows exercise with a virtual environment, the direct child was a small launcher. Another Job member held the allocation. The table gives individual working-set maxima in bytes. It excludes tree sums and commitment.

| Generated test | Largest current member sample | Largest retained OS peak | Difference |
| --- | ---: | ---: | ---: |
| Hold the allocation through several samples | 36,245,504 | 36,245,504 | 0 |
| Release shortly before exit | 19,472,384 | 36,257,792 | 16,785,408 |

In the second case the largest `psutil` high-water reading (`peak_wset`) returned to the polling guard was 19,472,384 bytes. The child's own measurement and the retained-handle result agreed. A separate rehearsal of the commands above also found a tie on the sustained allocation and a 16,785,408-byte gap on the brief one. These deliberately timed examples establish that a sample can miss a peak. They do not estimate frequency, overhead, or the effect on a model run.

The code and measurements were prepared with AI assistance. See the [license](../LICENSE) and [historical deployment limits](RESULTS.md#what-the-public-commands-reproduce).
