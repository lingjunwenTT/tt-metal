# Rank-side teardown: what a rank does when the job stops or a peer fails

> **Moved to PR #65121.** The rank-side pieces of this PR now live in PR #65121, implemented and tested there, and
> this PR will be rebased to drop them: the SIGTERM flag and handler (`distributed_termination.cpp`), the polled
> MPI waits (`mpi_distributed_context.cpp`, now every wait), the pre-close barrier skip (`mesh_device.cpp`), the
> Python hooks (`distributed_nanobind.cpp`), `generate_rank_bindings`' abort, and the tests (`sanity_probe.py`,
> `test_teardown_sanity.py`, `run_teardown_multihost_context_tests.sh`). PR #65121 also changes the design below in
> three places: a failing rank stops the job (SIGTERM to every rank through PMIx job control) instead of
> `MPI_Abort`, a rank that dies is stopped for by tt-run's per-rank wrapper (`tt-run-rank`) instead of PMIx death
> events and continuous mode, and every rank leaves through `on_exit` with a PMIx fence. The current design is in
> PR #65121's `tests/tt_metal/distributed/multiprocess/teardown_sanity/README.md` ("How a job stops").

This directory's `DistributedContext` (MPI and single-host) owns how a **rank** reacts when its job is told to stop
or one of its peers fails: leave the MPI call it is in, close its devices, and exit with a truthful code without
taking its peers down early. Getting the stop to every rank is the launcher's job (tt-run, PR #65121); this is the
rank's half (PR #64546).

Target stack: Open MPI 5.0.7 (ULFM build), PRRTE 3.0.8, PMIx 5.0.5.

## 1. What reaches a rank

| How the job ends | What every rank receives | Time before SIGKILL |
|---|---|---|
| tt-run stop (Ctrl-C, SIGTERM, deadline) — PR #65121 | SIGTERM, sent by each host's daemon through PRRTE job control (`PMIX_JOB_CTRL_SIGNAL`) | **none**: the job is not aborted |
| tt-run force (second Ctrl-C, stop grace expired, prterun unreachable), PRRTE `--timeout`, a signal sent to prterun | SIGCONT, SIGTERM | 250 ms (hardcoded in PRRTE `odls_base_default_fns.c`, no MCA parameter) |
| a rank calls `MPI_Abort` | SIGTERM | ~200 ms |
| a peer dies (SIGKILL, segfault, non-zero exit) | SIGTERM from prterun's abort | ~250 ms; with the launch flags in 3.5, nothing — a PMIx event instead |

Only the first row leaves time for a device close, so every ending PR #64546 can influence is steered onto it.

## 2. What is in place

| Piece | Where | Behaviour |
|---|---|---|
| Termination flag | `distributed_termination.cpp` | `install_termination_handler()` sets a process-wide flag on SIGTERM (async-signal-safe) and chains to the previous handler; `mark_terminating()` / `is_terminating()` |
| Polled waits | `mpi_distributed_context.cpp`, `wait_or_abort` | barrier, send, recv and all_gather wait with `MPI_Test` and return on the flag, so a rank inside one of them gets back to its caller on the signal; the operation timeout ends the job with `MPI_Abort` |
| Device close without the pre-close barrier | `mesh_device.cpp`, close | a terminating rank closes its device without fencing on peers still inside their own collectives |
| Exit paths | `mpi_distributed_context.cpp` (`std::atexit`, `std::set_terminate`), `distributed_nanobind.cpp` (`sys.excepthook`, `threading.excepthook`, `sys.exit` wrapper) | a terminating rank or an uncaught C++/Python error ends the job with `MPI_Abort` instead of walking into the collective `MPI_Finalize` |

Open in the code (see the `TODO(teardown …)` markers): the remaining blind waits, a C++ rank that still dies on the
default SIGTERM disposition without closing its device (P28), the operation-timeout default (P30), and the error exit
that does not go through the flag (#66367).

## 3. Changes still to make

**3.1 Re-broadcast the stop once, from a watcher thread.** When the flag is set and this rank has not broadcast yet,
call `PMIx_Job_control` with `PMIX_JOB_CTRL_SIGNAL = SIGTERM` for the job's namespace (`PMIX_RANK_WILDCARD`). A
SIGTERM that lands on one rank only (`scancel`, a user `kill`) or a rank that hits an error then reaches every rank,
on every host, with no kill clock. It must run on a dedicated thread: a main thread stuck in a device wait would
otherwise swallow the stop. `libtt_metal.so` already loads `libpmix.so.2` through libmpi and `pmix.h` is in the MPI
include directory, so this adds no dependency.

**3.2 Poll every wait.** ssend, broadcast, all_reduce, reduce, gather, scatter, all_to_all, scan and the async
request handles move to the `MPI_I*` + `wait_or_abort` form. A plain blocking `MPI_Barrier` keeps blocking after the
signal handler runs (measured), so an un-polled wait is a rank that never leaves.

**3.3 Error exit issues the stop instead of `MPI_Abort`.** The atexit, `set_terminate` and Python hooks mark the
rank terminating, re-broadcast (3.1) and let the normal close run, instead of calling `MPI_Abort` (PRRTE's 200 ms
kill). This also removes the #66367 deadlock: the erroring rank no longer walks into the collective `MPI_Finalize`
while its peers wait in a different collective.

**3.4 Leave together, with a truthful code.** After its close, each rank publishes why it is leaving (`PMIx_Put`) and
fences with the live ranks (`PMIx_Fence`, `PMIX_COLLECT_DATA`, `PMIX_TIMEOUT` shorter than tt-run's stop grace), then
`_exit`s. Two measured constraints:
* the first rank to exit non-zero makes prterun kill the ranks still closing, so nobody leaves before the fence;
* a rank that exits 0 without `MPI_Finalize` makes prterun report a generic 1, so **every rank exits the same code**:
  the erroring rank's code after an error, `128 + signal` after a stop, `128 + signal` of the dead peer after a death.

**3.5 Peer death.** Register a PMIx event handler (first in the chain, observe only) for
`PMIX_ERR_PROC_ABORTED_BY_SIG`, `PMIX_ERR_EXIT_NONZERO_TERM`, `PMIX_ERR_PROC_TERM_WO_SYNC`,
`PMIX_EVENT_PROC_TERMINATED` and `PMIX_ERR_LOST_CONNECTION`; it records the dead rank from
`PMIX_EVENT_AFFECTED_PROC` and sets the flag. PRRTE only keeps the survivors alive and sends that event when tt-run
launches with **both** `--prtemca state_base_continuous 1` and `--prtemca state_base_notify_errors 1` (notify alone is
refused at launch; continuous alone sends no event and the job hangs). tt-run adds the two flags in this PR, not
before: without this handler, `continuous` turns every rank death into a hang. The dead rank is left out of the fence.

**3.6 Per-rank stop timeout (fail-safe).** When the flag is set, arm `TT_METAL_STOP_TIMEOUT_S` (shorter than
tt-run's stop grace, longer than the fence timeout). If the close and fence are not done by then, call `MPI_Abort`:
PRRTE then kills the whole job on every host (measured 2.6 s with `continuous` on), so a wedged rank can never
hang the job. tt-run's stop grace stays the outer bound.

**3.7 C++ ranks close their device on SIGTERM (P28).** The handler stops re-raising the default disposition once the
flag-driven close path covers launched C++ ranks, as `simulator_termination.cpp` already does for the simulator.

**3.8 Messages.** One line from the rank that starts a stop (`[rank R] error: <what>; stopping the job`), one from the
first survivor that sees a peer die, and lines only for what is abnormal (a close still running after 10 s, a fence
timeout, the stop timeout firing), each saying what the rank was waiting in. Ranks are otherwise quiet.

## 4. Tests

Rows in `tests/tt_metal/distributed/multiprocess/teardown_sanity/`, CPU-only, each asserting every rank's last marker,
the job code, a time bound and that nothing is left on any host.

| Row | Expected |
|---|---|
| stop from tt-run, ranks in a polled collective | every rank leaves the collective, closes, fences; job `128 + signal` |
| SIGTERM to one rank only | re-broadcast reaches every rank; same result |
| rank error (C++ throw, Python raise, `exit(1)`) | peers leave and close; job exits the error's code; the #66367 xfail row turns green |
| peer SIGKILLed, with the 3.5 launch flags | survivors get the event, close, fence over the live ranks; job 137 |
| rank wedged outside MPI | fence timeout, then the stop timeout forces the job; nothing left |
| a blocking collective of each kind (3.2) | leaves on the flag |
| two hosts | the same rows with the failing or stopped rank on the remote host |

## 5. Measured basis

Single host, Open MPI 5.0.7 / PRRTE 3.0.8: a rank-issued `PMIx_Job_control(SIGTERM)` reached every rank within
~1 ms and the job was not aborted; ranks left a polled barrier in the same millisecond, closed for 1.5–2.5 s and
fenced; a blocking `MPI_Barrier` never returned; a rank leaving before the fence got the slower ranks killed; peers
exiting 0 turned an error code 7 into a job code 1; with `continuous` + `notify_errors` survivors received
`PMIX_ERR_PROC_ABORTED_BY_SIG` within ~1 ms of a peer's SIGKILL and closed fully. Two-host delivery is not yet
measured.
