# Offline Colab and Slurm checks

[Issue #1950](https://github.com/uncscode/particula/issues/1950) compares
the two provider files on Linux. No definition was uncollected at any
revision. All base IDs and their markers survive. Family counts precede
parameter expansion.

| Provider | 4279f669 families / cases | dbe525e | Revised | Routine | Integration | Slow |
| --- | --- | --- | --- | --- | --- | --- |
| Colab | 50 / 175 | 60 / 188 | 60 / 188 | 70 | 117 | 1 |
| Slurm | 66 / 201 | 68 / 203 | 69 / 204 | 141 | 63 | 0 |

From pin to base, Slurm gained mixed-build inspection and saved sweep
recovery. For Colab, three extras checks moved to isolated validators
in #1956. The two private diagnostics cases moved to runner failure and
missing logs in #1971. The eight publication combinations became six
named cases because the cutoff only changes a requested keep. Setup now
exercises the venv failure through the unseeded environment and pre-upload
checks. The intervening work through #2618 already shares several interrupted
launches. None of those earlier savings are attributed to this change.

## Local profile

Run each whole file serially with Python 3.12 on Linux. Use an environment
where isolated Python imports this checkout, including inside worker
processes. Keep optional markers enabled for the full file.

```bash
for provider in colab slurm; do
  file=particula/remote/tests/${provider}_test.py
  python -m pytest -q -Werror --collect-only "$file"
  python -m coverage run --branch --source=particula/remote -m pytest -q -Werror --durations=0 "$file"
  python -m coverage json --omit='*/tests/*' -o "$provider.json"
done
```

The following are single pytest elapsed times under branch coverage on
a shared host. Separate serial jobs overlapped. The original issue's
344 s and 270 s are context only. All cases passed with local doubles.
There was no live connection, CUDA qualification or hosted cost measurement.
Compare executed line and branch sets per production file in the pytest
process. Isolated children are excluded. Timings include their elapsed work.

| File and revision | Elapsed (s) | Setup (s) | Call (s) | Teardown (s) | Commands |
| --- | --- | --- | --- | --- | --- |
| Colab 4279f669 | 381.08 | 0.48 | 380.36 | 0.04 | 15910 |
| Colab dbe525e | 229.36 | 1.04 | 227.58 | 0.04 | 10418 |
| Colab revised | 214.45 | 0.86 | 213.34 | 0.04 | 9954 |
| Slurm 4279f669 | 436.38 | 1.88 | 433.41 | 0.05 | 1054 |
| Slurm dbe525e | 414.62 | 1.81 | 412.09 | 0.05 | 1057 |
| Slurm revised | 232.46 | 1.95 | 230.22 | 0.05 | 1057 |

The setup, call and teardown columns sum pytest reports. They exclude
collection. A local timer around each parent subprocess.run counted the
commands and their elapsed times within these phases. These observations
overlap with the file timings and cannot be added to them.

The Colab command time went from 197.57 to 187.25 s. The version,
owner, session and usage queries alone took 89.67 and 83.69 s. Cold
launches (`colab new`) fell from 84 to 80. Slurm command time went
from 24.87 to 22.26 s. Both runs issued 200 sbatch, 427 squeue,
421 sacct, two scancel, four SSH and three rsync calls from the parent.
Neither coverage set lost or gained a hit. Colab exercised 1,603 lines
and 356 branch outcomes, Slurm 2,377 and 463 in the remote package.
Counts overlap across providers.

The timed comparison used dbe525e with and without this provider patch.
After #2629 added histogram citation isolation to remote verification,
the provider files and their selectors remained identical. A separate
run on 656293e with this patch passed 34 selected cases including parent
analysis, cancellation, publication recovery and SSH transport.

<details>
<summary>Reproduce the parent command counts</summary>

Save the following as `count_commands.py` outside the checkout. Put its
directory on `PYTHONPATH` and add `-p count_commands` after `-m pytest`
in the coverage command above. Start each run with a fresh output file
next to the plugin.
Each line of `commands.jsonl` records one call in the test protocol, including
setup and teardown. Count lines by node and command, or sum the final
column for elapsed seconds. Only the parent records calls.

```python
import json
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item):
    run = subprocess.run
    with Path(__file__).with_name("commands.jsonl").open("a") as log:
        def timed(*args, **kwargs):
            argv = args[0] if args else kwargs["args"]
            name = Path(argv[0]).name
            if name == "colab":
                name += " " + argv[1]
            start = time.monotonic()
            try:
                return run(*args, **kwargs)
            finally:
                elapsed = time.monotonic() - start
                print(json.dumps([item.nodeid, name, elapsed]), file=log)

        with patch.object(subprocess, "run", timed):
            yield
```

</details>

### Colab

The four teardown priority cases share the staged launch used by
`test_invalid_publication` and `test_release_intent` on the same worker.
Each case gets a fresh CLI and environment. The snapshot restores the
store at its bound path, the active name and the simulated remote tree.
The fixture launches again before expiry. Running the family alone still
launches once and exercises the original cold path.

Within the whole file those four cases went from 504 to 40 direct commands
and 10.19 to 0.52 s in the call phase. The saved launches were four in
that order and three when selecting only the family. A separate cold run
took 2.84 s for the first case and 0.10–0.19 s each for the other three.
The new checks distinguish verification before release from verification
afterward, even when both would give a successful final state. Disabling live
verification or permitting it inside the reserve each failed the
corresponding case in isolation. Reversing the three sharing families and
running on two workers with the Slurm approval and cancellation checks
passed all 19 cases.

### Slurm

To isolate hashing on dbe525e, profile the six routine cases separately.

```bash
python -m cProfile -o slurm.prof -m pytest -q -Werror particula/remote/tests/slurm_test.py \
  -k 'test_identity or test_final_accounting or test_cancel and not finished'
python -c 'import pstats; pstats.Stats("slurm.prof").strip_dirs().print_stats("_plan.py:.*environment")'
```

The 48 calls to `_plan.environment` accounted for 10.68 of 14.17 s in
the repeat profile, including pytest startup in the total. Each call walked
and hashed the package source. The in-process cluster now hashes a private
one-file installation on every check. Integration cases still hash the
whole package because workers reconstruct their own plan. No result is
cached. The scheduler and rsync doubles still start isolated processes
but skip site hooks. SSH still imports the real worker.

Selecting `-k 'test_identity or test_final_accounting or test_cancel and not finished'`
without coverage gave 1.89, 5.06, 5.32 and 1.77 s in revised, base, base,
revised order for these six tests. The new case changes only package bytes
after staging to exercise the same approval boundary. In isolated faults,
omitting the last approval check and dropping the user from the cancellation
command each failed the corresponding routine test.

## Decisions and exact selectors

For each block strip the first four characters and join the heading and
literal ID with `::`. Column one identifies a retained pinned case (space),
an intervening upstream addition (+) or a new case here (*). Column three
gives the marker selector for this revision. R uses
`-m "not slow and not performance and not remote_integration"`,
I uses `-m remote_integration` and S uses `-m slow`. Only the block marked
“Only at the pin” lists historical IDs verbatim without prefixes. Run the
pin with no marker filter. Keep all three Python 3.12–3.14 PR suites.

### `particula/remote/tests/colab_test.py`

Only at the pin

```text
test_private_diagnostics[True]
test_private_diagnostics[False]
test_bootstrap_no_direct_dependency[old_warp-extras]
test_bootstrap_no_direct_dependency[old_plot-extras]
test_bootstrap_no_direct_dependency[dev_plot-extras]
test_setup_stage[venv]
test_publication_recovery[True-True-True]
test_publication_recovery[True-True-False]
test_publication_recovery[True-False-True]
test_publication_recovery[True-False-False]
test_publication_recovery[False-True-True]
test_publication_recovery[False-True-False]
test_publication_recovery[False-False-True]
test_publication_recovery[False-False-False]
```

Keep _colab_cli.Colab against the executable event log and frozen CLI text.
Quoting, missing tools, bad account bytes, pruning notices and midrun banners
can each misdirect discovery or falsely prove absence.

```text
  R test_cli_launcher
+ R test_cli_invalid_owner_encoding_stops_before_listing
+ R test_pruning_notice_requires_an_explicit_listing
  R test_cli_fixtures
  R test_midrun_banner
  R test_daily_banner
```

Keep _colab approval and _plan identity against edited profiles, locked wheels
and allocation counts. Vary eligibility, time, owner, target and build to
catch accidental spending, duplicate sessions and changed science.

```text
  R test_offline
  R test_preflight[refused-provider]
  R test_preflight[zero-budget]
  R test_preflight[owner-identity]
  R test_expired_submit
  R test_unknown_allocation
+ R test_recipe_plan
+ R test_development_recipe_plan
```

Keep _colab_worker execution and _colab_transfer against script products,
direct Brownian stepping, exit codes and bounded diagnostic bytes. Owned and
attached jobs differ. Transfer faults, timeout and missing logs must not turn
into success or hide cleanup.

```text
  R test_failures[wrong_gpu]
  R test_failures[expensive]
  R test_failures[upload]
  R test_failures[corrupt]
  R test_failures[download]
  I test_script[lost_reply]
  I test_script[stop]
  I test_script[attached]
  I test_script[retained]
  I test_recipe
  R test_study_failure[runner_failed]
+ R test_study_failure[missing_logs]
  S test_study_failure[timeout]
  R test_worker_tail_limits
```

Keep _colab reservation and recovery against durable IDs, interrupted writes
and allocation logs. Death before assignment, after binding or around SSH has
different replay and teardown risks.

```text
  I test_client_loss
  I test_pending_launch[late]
  I test_pending_launch[lost_launch]
  I test_atomic_recovery[reserve]
  I test_atomic_recovery[bind]
  I test_atomic_recovery[stage]
  R test_reserved_write_failure[reserve]
  R test_reserved_write_failure[bind]
  R test_reserved_write_failure[launch]
  R test_reserved_write_failure[finish]
  R test_reserved_write_failure[stop]
  R test_reserved_write_failure[cli]
```

Keep _release and usage reporting against controlled clocks, owner state and
original endpoint logs. Slow discovery, late attachment and failed stop writes
test different paths to leaked assignments or invented job costs.

```text
  R test_cleanup_reserve[5]
  R test_cleanup_reserve[25]
  I test_stop_interruption[before]
  I test_stop_interruption[after]
  I test_late_attached[attached]
  I test_late_attached[lost_launch]
  I test_teardown_outcome[complete]
  I test_teardown_outcome[staging]
  I test_teardown_outcome[attached]
+ R test_usage_window
```

Keep _colab_transfer.verify_local and _report against changed bytes and
elapsed deadlines. Historical success cannot override missing proof. A
complete copy must survive interrupted teardown even when the last read
consumes the keep window.

```text
  I test_readback_damage[local_io]
  I test_readback_damage[integrity]
  I test_recovery_export_failure
  I test_export_before_finish[active]
  I test_export_before_finish[gone]
  I test_export_before_finish[damaged]
  I test_cutoff_during_readback[reconcile]
  I test_cutoff_during_readback[submit]
  I test_cutoff_during_readback[attached]
  I test_cutoff_during_readback[status]
```

Keep _colab_bootstrap against explicit path ancestry, setup commands and
upload counts. A failed probe, missing environment or failed pip must stop at
the correct stage without targeting host packages.

```text
  R test_probe_target_filesystem
+ R test_lost_probe
+ R test_no_venv_stops_before_upload
+ R test_unseeded_environment[venv]
+ R test_unseeded_environment[pip]
```

Keep offline bootstrap, wheel and device validation against isolated synthetic
packages, import and version checks. Cold install, missing dependency,
prerelease bounds and synthetic accelerator terms expose distinct acceptance
errors.

```text
  R test_bootstrap_no_direct_dependency[complete-ready]
  R test_bootstrap_no_direct_dependency[omitted-pip_check]
  R test_bootstrap_no_direct_dependency[l4-ready]
  R test_bootstrap_no_direct_dependency[rc_warp-extras]
  R test_bootstrap_no_direct_dependency[missing_import-extras]
+ R test_bootstrap_extras[old_warp]
+ R test_bootstrap_extras[old_plot]
+ R test_bootstrap_extras[dev_plot]
+ R test_bootstrap_extras[two_digit_minor]
  R test_l4_pins[warp_lang-1.10.0]
  R test_l4_pins[matplotlib-3.7.0]
  R test_high_ram_l4
```

Keep _colab_transfer and bootstrap against staged replies, digests and exact
wheel bytes. Vary stage, size, corruption and lost replies to catch dispatch
after failure, stale proof or accidental disclosure.

```text
  R test_setup_failure[setup_failure]
  R test_setup_failure[install]
  R test_setup_stage[request]
  R test_setup_stage[wheels]
  R test_setup_stage[install]
  R test_setup_stage[pip_check]
  R test_setup_stage[extras]
  R test_unconfirmed_setup[0-]
  R test_unconfirmed_setup[0-venv]
  R test_unconfirmed_setup[1-ready]
  R test_unconfirmed_setup[255-install]
  R test_unconfirmed_setup[1-unprintable]
  R test_unconfirmed_setup[0-ready\nunprintable]
  R test_unconfirmed_setup[0-wrong_hash]
+ R test_large_wheel_transfer[ok]
+ R test_large_wheel_transfer[lost_setup]
+ R test_large_wheel_transfer[corrupt_chunk]
+ R test_large_wheel_transfer[chunk_failure]
+ R test_wheel_requires_exact_bytes[lo]
+ R test_wheel_requires_exact_bytes[lock!]
+ R test_wheel_requires_exact_bytes[lost]
```

Keep _colab_transfer journal recovery against exact staged and final records,
independent script bytes and the stop log. Keep, cutoff, release and malformed
proofs on either side of publication distinguish retry from overwriting or
reconstruction.

```text
+ I test_publication_recovery[release-staged]
+ I test_publication_recovery[release-published]
+ I test_publication_recovery[keep-staged]
+ I test_publication_recovery[keep-published]
+ I test_publication_recovery[cutoff-staged]
+ I test_publication_recovery[cutoff-published]
  I test_invalid_publication[missing]
  I test_invalid_publication[staged]
  I test_invalid_publication[existing]
  I test_invalid_publication[output]
  I test_invalid_publication[completion]
  I test_initial_copy_conflict[True]
  I test_initial_copy_conflict[False]
```

Strengthen _settle_owned, _request_release and _report. Restore the original
interrupted store, check the product and journal before fault injection, then
observe verification against the active endpoint. Explicit release, a prior
stop failure and the reserve must release before reading. Only the elapsed
case crosses cutoff during live verification. Check durable copy bytes,
charges, original stop target and no replay.

```text
  I test_publication_teardown_priority[release]
  I test_publication_teardown_priority[prior_failure]
  I test_publication_teardown_priority[reserve]
  I test_publication_teardown_priority[elapsed]
```

Keep _load, _control and release marker handling against original attempts,
journal bytes and transfer logs. Different crash boundaries and write failures
distinguish verified recovery from a new keep after a release request.

```text
  I test_journal_before_status[active]
  I test_journal_before_status[gone]
  I test_journal_before_status[reserve]
  I test_journal_before_status[output]
  I test_journal_before_status[completion]
  I test_journal_before_status[journal]
  I test_journal_before_status[missing]
  I test_journal_before_status[reuse]
  I test_release_intent[stopped]
  I test_release_intent[stop]
  I test_release_intent[all_writes]
  I test_release_intent[marker]
  I test_release_intent[read]
  I test_release_intent[probe]
  I test_release_intent[changed]
  I test_release_intent[cutoff]
  I test_lost_reply_before_journal[reconcile]
  I test_lost_reply_before_journal[release]
  I test_lost_reply_before_journal[journal_io]
  I test_lost_reply_before_journal[missing_start]
  I test_lost_reply_before_journal[missing_completion]
  I test_lost_reply_before_journal[invalid]
  I test_lost_reply_before_journal[completion_io]
```

Keep _cleanup and Colab.inspect against fresh terms and session lists. Vary
rate, budget, accelerator, endpoint and owner both at launch and on later
checks. Stale approvals risk retaining a changed session or stopping another
owner’s.

```text
  I test_recheck_kept_session[valid-kept-None]
  I test_recheck_kept_session[expensive-released-None]
  I test_recheck_kept_session[zero-released-None]
  I test_recheck_kept_session[l4-released-None]
  I test_recheck_kept_session[reuse-released-None]
  I test_recheck_kept_session[owner-pending-identity]
  I test_recheck_kept_session[malformed_active_usage-released-None]
  I test_recheck_kept_session[malformed_usage-pending-provider]
  I test_recheck_kept_session[malformed_owner-pending-provider]
  I test_recheck_kept_session[expensive_stop-pending-cleanup]
  I test_recheck_kept_session[attached-external-None]
  I test_initial_keep_after_launch[expensive]
  I test_initial_keep_after_launch[zero]
  I test_initial_keep_after_launch[expensive_stop]
  I test_initial_keep_after_launch[valid]
  I test_initial_keep_after_launch[attached]
```

Keep _resume_export and completion verification against receipt IDs, read
denials and command traces. Separate absent, inconsistent and temporarily
unreadable records to detect resubmission or stopping a possibly live worker.

```text
  I test_saved_completion[download]
  I test_saved_completion[release]
  I test_saved_completion[valid]
  I test_saved_completion[expensive]
  I test_saved_completion[partial]
  I test_saved_completion[malformed_active_usage]
  I test_uncertain_completion[missing]
  I test_uncertain_completion[changed]
  I test_uncertain_completion[inaccessible]
  R test_transient_completion_access[resume]
  I test_transient_completion_access[release]
  I test_transient_completion_access[cutoff]
  I test_transient_completion_access[still_denied]
  I test_transient_completion_access[post_receipt]
  I test_transient_completion_access[invalid]
```

Keep local export recovery against exact files, links and charge state.
Independent diagnostics and product faults must neither replace existing
entries nor bypass a cleanup deadline. Successful retry must not rerun the
script.

```text
  I test_resume_existing_diagnostics[valid]
  I test_resume_existing_diagnostics[damaged]
  I test_resume_existing_diagnostics[wrong_id]
  I test_resume_existing_diagnostics[wrong_type]
  I test_resume_existing_diagnostics[oversized]
  I test_resume_local_product[dangling]
  I test_resume_local_product[directory]
  I test_resume_local_product[hardlink]
  I test_resume_local_product[denied]
  I test_resume_local_product[valid]
  I test_existing_diagnostics_with_invalid_work[work]
  I test_existing_diagnostics_with_invalid_work[leaf]
  I test_blocked_export_after_ssh_success[valid]
  I test_blocked_export_after_ssh_success[download]
  I test_blocked_export_cleanup[default]
  I test_blocked_export_cleanup[release]
  I test_blocked_export_cleanup[cutoff]
  I test_blocked_export_cleanup[expensive_stop]
  I test_blocked_export_cleanup[owner]
```

### `particula/remote/tests/slurm_test.py`

Keep _slurm submission and fetch, _slurm_site.execute and _ssh exchange
against scheduler logs, parent receipts and selected downloads. Lost replies,
broken copies and separate SSH processes distinguish duplicate execution from
retryable collection.

```text
  I test_reconnect
  I test_script
  I test_download_retry
  I test_transport
```

Strengthen _slurm_scheduler.inspect against the full scancel command and its
multiplicity. Wrong user, account, name, job, submission window, duplicate
rows and missing site files prohibit cancellation. Finished tasks, array IDs
and confirmed cancellation must stay terminal without a second stop.

```text
  R test_cancel
  I test_cancel_finished[False-COMPLETED-unavailable]
  I test_cancel_finished[False--unknown]
  I test_cancel_finished[True-COMPLETED-unavailable]
  I test_cancel_finished[True--unknown]
  R test_cancel_purged
```

Keep _slurm_site preflight and _slurm profile lookup against operator settings
and original reservations. Missing executables, case differences, incompatible
versions and multiple profiles catch unsafe staging or rejecting legitimate
offline inspection.

```text
  R test_identity
  R test_missing_tool
  R test_noncanonical_profile[account]
  R test_noncanonical_profile[cluster]
  R test_site_spelling
  R test_profile_runs
+ R test_mixed_build_store
+ R test_saved_sweep_after_upgrade
```

Keep _slurm_site resource checks and scheduler budgets against synthetic
device, allocation variables, original mask and rounded minutes. Vary wrong
device, numeric type, capacity, deadline and interrupted execution to catch
early launches or changed caller state.

```text
  R test_gpu
  I test_invalid_allocation
  R test_scheduler_capacity[JOB_NUM_NODES-2]
  R test_scheduler_capacity[NTASKS-2]
  R test_scheduler_capacity[CPUS_PER_TASK-1]
  R test_scheduler_capacity[CPUS_ON_NODE-1]
  R test_scheduler_capacity[MEM_PER_NODE-512]
  R test_scheduler_capacity[MEM_PER_NODE-None]
  R test_scheduler_capacity[CPUS_ON_NODE-2.0]
  R test_integer_allocation
  R test_cpu_mask[False-None]
  R test_cpu_mask[False-2,4]
  R test_cpu_mask[True-None]
  R test_cpu_mask[True-2,4]
  I test_allocated_time
  R test_rounded_budget
```

Keep _slurm_scheduler and _slurm reconciliation against independent queue,
accounting and worker timelines. Pending, completion, failure, timeout and
missing rows cannot substitute for each other. Orphan records disprove a
prelaunch failure.

```text
  I test_lag
  I test_late_failure
  R test_final_accounting[TIMEOUT]
  R test_final_accounting[FAILED]
  R test_final_accounting[COMPLETED]
  R test_queue_grace[COMPLETING]
  R test_queue_grace[RUNNING]
  R test_queue_grace[None]
  R test_scheduler_only_failure
  I test_orphan_products[None]
  I test_orphan_products[outputs.json]
  I test_orphan_products[receipt.json]
```

Keep _slurm_sweep and array staging against approved case IDs, task rows,
receipts and submission counts. Vary the last durable reservation and contact
point to catch charging twice or losing already accepted siblings.

```text
  I test_array
  I test_resume_reservations[1]
  I test_resume_reservations[3]
  I test_recheck_report[changes0-stale_plan]
  I test_recheck_report[changes1-invalid]
  I test_recheck_report[None-invalid]
  I test_terminal_extension[transport]
  I test_terminal_extension[stale_plan]
  R test_unconfirmed_extension[tasks0]
  R test_unconfirmed_extension[tasks1]
  R test_unconfirmed_extension[tasks2]
  R test_unconfirmed_extension[tasks3]
  R test_unconfirmed_extension[tasks4]
  I test_no_restage
  I test_array_acknowledgement
```

Keep _slurm_sweep approval against saved pilot, mapping and matrix hashes.
Terminal rejection, unsupported retry and drift at lock or reservation must
not permit an extension after approval changes.

```text
  R test_failed_pilot
  R test_sweep_retries
  R test_terminal_pilot
  I test_sweep_drift[lock-mapping]
  R test_sweep_drift[lock-pilot]
  I test_sweep_drift[lock-receipt]
  I test_sweep_drift[reserved-mapping]
  R test_sweep_drift[reserved-pilot]
  I test_sweep_drift[reserved-receipt]
  I test_sweep_drift[staged-mapping]
  R test_sweep_drift[staged-pilot]
  I test_sweep_drift[staged-receipt]
```

Strengthen _slurm._job and _plan.environment against an edited profile and a
same-length source change. Lock, reservation and post-stage edits test
separate rechecks. The scheduler log must show no submission even with
unchanged package versions.

```text
  R test_approval_drift[lock-submit]
  I test_approval_drift[lock-analyze]
  R test_approval_drift[lock-pilot]
  I test_approval_drift[lock-extend]
  R test_approval_drift[reserved-submit]
  I test_approval_drift[reserved-analyze]
  R test_approval_drift[reserved-pilot]
  I test_approval_drift[reserved-extend]
  R test_final_approval
* R test_source_change_after_staging
```

Keep _slurm._submit and _ssh persistence against original acknowledgements,
sibling statuses and injected read or write failures. Distinguish failures
before dispatch, after acceptance and after reply loss to prevent unsafe retry
advice.

```text
  R test_detached_reply
  R test_ack_write_failure[True-submit]
  I test_ack_write_failure[True-analyze]
  R test_ack_write_failure[True-pilot]
  I test_ack_write_failure[True-extend]
  R test_ack_write_failure[False-submit]
  I test_ack_write_failure[False-analyze]
  R test_ack_write_failure[False-pilot]
  I test_ack_write_failure[False-extend]
  R test_presubmit_write_failure[pilot]
  I test_presubmit_write_failure[extend]
  I test_lost_write_failure
  I test_unreadable_ack
  R test_unreadable_task_conflict[identity]
  R test_unreadable_task_conflict[ambiguous]
  R test_unreadable_task_conflict[invalid]
```

Keep _slurm refresh and _ssh._terminal against pinned records, altered site
files and read faults. Successful and failed jobs have different proof.
Absence can be transient while contradictory evidence must invalidate cached
outputs.

```text
  R test_interrupted_terminal[False]
  R test_interrupted_terminal[True]
  I test_partial_completion_repair[-FAILED]
  I test_partial_completion_repair[RUNNING-]
  I test_pinned_evidence[purged]
  I test_pinned_evidence[site_read]
  I test_pinned_evidence[missing_receipt]
  I test_pinned_evidence[ambiguous]
  I test_pinned_evidence[changed_job]
  I test_pinned_evidence[changed_proof]
  I test_pinned_evidence[partial_query]
  R test_contradictory_completion[True]
  R test_contradictory_completion[False]
  R test_changed_request[False]
  R test_changed_request[True]
  R test_partial_site[purged_failed]
  R test_partial_site[timeout]
  R test_partial_site[finished]
  R test_partial_site[exit]
  R test_partial_site[allocation]
  R test_partial_site[start]
  R test_partial_site[outputs]
  R test_partial_site[receipt]
  R test_partial_site[matching]
  R test_partial_site[outage]
```

Keep _slurm_site publication and _slurm reconciliation against explicit exit
codes, manifests and receipt pairs. Remove individual files, change an exit or
supply malformed wire data to catch promotion of incomplete or preliminary
output.

```text
  I test_partial_failure[0-receipt]
  I test_partial_failure[0-outputs]
  I test_partial_failure[2-start]
  I test_partial_failure[2-allocation]
  I test_partial_failure[1-allocation]
  R test_pinned_failure_partial[True]
  R test_pinned_failure_partial[False]
  I test_preliminary_products[None]
  I test_preliminary_products[malformed]
  I test_preliminary_products[completion]
  I test_preliminary_products[start]
  I test_preliminary_products[allocation]
  I test_preliminary_products[rejected]
  I test_preliminary_products[accounting]
  R test_malformed_first_completion[missing]
  R test_malformed_first_completion[null]
  R test_malformed_first_completion[schema_version]
  R test_malformed_first_completion[failed_schema_version]
  R test_malformed_first_completion[exit_status]
  R test_malformed_first_completion[timeout]
  R test_malformed_first_completion[bool_exit]
  R test_malformed_first_completion[int_timeout]
  R test_wire_products[False-receipt.json-null]
  R test_wire_products[True-receipt.json-null]
  R test_wire_products[False-outputs.json-list]
  R test_wire_products[False-outputs.json-missing]
  R test_wire_products[True-receipt.json-missing]
  R test_wire_products[False-outputs.json-unversioned]
  R test_wire_products[True-receipt.json-unversioned]
  R test_wire_products[False-outputs.json-failed]
  R test_wire_products[True-receipt.json-failed]
```

Keep start verification against original timestamps, request IDs and typed
JSON values. Legacy omissions, integer and float representations, partial
records and conflicting starts must not silently establish a new pin or reset
grace.

```text
  R test_legacy_start[None]
  R test_legacy_start[changed]
  R test_legacy_start[partial]
  R test_unversioned_start
  R test_unverified_start[False]
  R test_unverified_start[True]
  R test_legacy_partial_start[malformed]
  R test_legacy_partial_start[empty]
  R test_legacy_partial_start[extra]
  R test_legacy_partial_start[run_id]
  R test_legacy_partial_start[attempt]
  R test_legacy_partial_start[request_sha256]
  R test_legacy_partial_start[plan_sha256]
  R test_legacy_partial_start[timestamp_type]
  R test_legacy_partial_start[timestamp]
  R test_legacy_partial_start[absent]
  R test_legacy_partial_start[inaccessible]
  R test_legacy_partial_start[missing_completion]
  R test_legacy_partial_start[unreadable_completion]
  R test_inconsistent_start[first]
  R test_inconsistent_start[pinned]
  R test_inconsistent_start[legacy]
  R test_legacy_integral_timestamp[integer]
  R test_legacy_integral_timestamp[signed_zero]
  R test_legacy_isolated_start[request_sha256-present]
  R test_legacy_isolated_start[plan_sha256-present]
  R test_legacy_isolated_start[started_at-present]
  R test_legacy_isolated_start[started_at-changed]
  R test_legacy_isolated_start[None-present]
  R test_legacy_isolated_start[request_sha256-missing]
  R test_legacy_isolated_start[plan_sha256-denied]
  R test_legacy_isolated_start[None-missing]
  R test_legacy_isolated_start[None-denied]
```

Keep _ssh and _slurm evidence handling against digest syntax, independently
changed proof and write conflicts. Missing, invalid and conflicting hashes can
each allow a different false success. Verified pins must survive a later local
copy conflict.

```text
  R test_missing_manifest_pin[False]
  R test_missing_manifest_pin[True]
  R test_publication_conflict
  R test_invalid_pins[None-start]
  R test_invalid_pins[None-completion]
  R test_invalid_pins[None-manifest]
  R test_invalid_pins[bad-start]
  R test_invalid_pins[bad-completion]
  R test_invalid_pins[bad-manifest]
  R test_malformed_proof[null_hashes]
  R test_malformed_proof[list_hashes]
  R test_malformed_proof[missing_pin]
  R test_malformed_proof[invalid_pin]
  R test_malformed_proof[missing_start]
  R test_malformed_proof[invalid_start]
  R test_malformed_proof[changed_start]
```
