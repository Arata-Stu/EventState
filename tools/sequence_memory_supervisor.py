#!/usr/bin/env python3
"""Bound a resource-probe worker's lifetime and reap its whole process group.

The supervisor itself stays in its launcher's group.  The worker starts a new
session so a launcher SIGTERM can first reach this supervisor, which then reaps
the worker and its descendants before returning.  No output is buffered here.
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
import time
from typing import Sequence


POLL_SECONDS = .05
TERM_GRACE_SECONDS = 3.


def _group_exists(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _signal_group(pgid: int, signum: int) -> None:
    # Popen(start_new_session=True) makes the child's PID its PGID.  Guard the
    # supervisor's own group even if this helper is accidentally reused.
    if pgid <= 1 or pgid == os.getpgrp():
        raise RuntimeError("Refusing to signal the supervisor's own process group")
    try:
        os.killpg(pgid, signum)
    except ProcessLookupError:
        pass


def cleanup(child: subprocess.Popen, *, grace_seconds: float = TERM_GRACE_SECONDS) -> None:
    """TERM descendants, wait at most three seconds, KILL survivors, reap child."""
    pgid = child.pid

    def exists_after_reap() -> bool:
        child.poll()
        try:
            return _group_exists(pgid)
        except PermissionError:
            # Darwin can report EPERM for a group containing only our newly
            # terminated, unreaped child.  Reap it and retry the existence test;
            # a persistent permission failure remains an error, not success.
            child.poll()
            return _group_exists(pgid)

    try:
        if exists_after_reap():
            _signal_group(pgid, signal.SIGTERM)
            deadline = time.monotonic() + grace_seconds
            while exists_after_reap() and time.monotonic() < deadline:
                time.sleep(min(POLL_SECONDS, max(0., deadline - time.monotonic())))
            if exists_after_reap():
                _signal_group(pgid, signal.SIGKILL)
    finally:
        # Even an unexpected PG permission error must not leave the direct
        # child running or unreaped.  Preserve that error after this fallback;
        # it must not turn uncertain descendant cleanup into a successful run.
        if child.poll() is None:
            child.kill()
        child.wait()


def supervise(command: Sequence[str], *, timeout_seconds: float = 1800.) -> int:
    """Run one command with inherited stdio; timeout=124, INT=130, TERM=143."""
    if not command:
        raise ValueError("A worker command is required after --")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    if os.name != "posix":
        raise RuntimeError("The sequence memory supervisor requires POSIX process groups")

    received: int | None = None

    def interrupted(signum, _frame):
        nonlocal received
        # Repeated TERM/INT must not abort the finally block halfway through
        # cleanup, including while the direct child is still allocating CUDA.
        if received is None:
            received = signum

    previous = {signum: signal.signal(signum, interrupted)
                for signum in (signal.SIGINT, signal.SIGTERM)}
    child = None
    result = 1
    timed_out = False
    started = time.monotonic()
    try:
        child = subprocess.Popen(list(command), start_new_session=True)
        deadline = started + timeout_seconds
        while True:
            if received is not None:
                result = 128 + received
                break
            code = child.poll()
            if code is not None:
                # Match shell status conventions for a child killed by a signal.
                result = code if code >= 0 else 128 - code
                break
            if time.monotonic() >= deadline:
                timed_out = True
                result = 124
                print(f"TIMEOUT: worker exceeded {timeout_seconds:g} seconds; "
                      "terminating its process group (not classified as CUDA OOM)",
                      file=sys.stderr, flush=True)
                break
            time.sleep(min(POLL_SECONDS, max(0., deadline - time.monotonic())))
    except FileNotFoundError as exc:
        print(f"Worker launch failed: {exc}", file=sys.stderr, flush=True)
        result = 127
    except PermissionError as exc:
        print(f"Worker launch failed: {exc}", file=sys.stderr, flush=True)
        result = 126
    finally:
        try:
            if child is not None:
                # This also removes descendants left by an otherwise successful
                # or failed worker.  Never return while a live child owns CUDA.
                cleanup(child)
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
    if received is not None and not timed_out:
        return 128 + received
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-seconds", type=float, default=1800.)
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="worker executable and arguments, following --")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a worker command is required after --")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be finite and positive")
    return supervise(command, timeout_seconds=args.timeout_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
