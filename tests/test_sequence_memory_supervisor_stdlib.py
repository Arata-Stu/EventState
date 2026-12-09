"""Small POSIX subprocess fixtures; no Torch, data, GPU, or training."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


SUPERVISOR = Path(__file__).resolve().parents[1] / "tools/sequence_memory_supervisor.py"


def running(pid):
    # A killed orphan can briefly remain a zombie until init reaps it.  It is no
    # longer running and holds no CUDA allocation, although kill(pid, 0) succeeds.
    result = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
        capture_output=True, text=True, check=False)
    state = result.stdout.strip()
    return bool(state) and not state.startswith("Z")


@unittest.skipUnless(os.name == "posix", "requires POSIX process groups")
class SupervisorTests(unittest.TestCase):
    def launch(self, code, *, timeout=10.):
        return subprocess.Popen([sys.executable, "-S", str(SUPERVISOR),
            "--timeout-seconds", str(timeout), "--", sys.executable, "-S", "-c", code],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)

    def finish(self, process, *, timeout=12.):
        try:
            output, error = process.communicate(timeout=timeout)
        except BaseException:
            # On fixture failure, ask the supervisor to run its own cleanup.
            process.send_signal(signal.SIGTERM)
            try:
                process.communicate(timeout=5.)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate(timeout=5.)
            raise
        return process.returncode, output, error

    def wait_pids(self, path):
        deadline = time.monotonic() + 5.
        while time.monotonic() < deadline:
            if path.is_file():
                try:
                    return json.loads(path.read_text())
                except json.JSONDecodeError:
                    pass
            time.sleep(.01)
        self.fail("worker did not create its PID receipt")

    @staticmethod
    def descendant_code(path, *, finish=False):
        grandchild = "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"
        return ("import json,os,subprocess,sys,time; from pathlib import Path; "
            f"child=subprocess.Popen([sys.executable,'-S','-c',{grandchild!r}]); "
            # Give the grandchild time to install its SIGTERM handler before
            # reporting readiness or exiting its parent process.
            "time.sleep(.1); "
            f"Path({str(path)!r}).write_text(json.dumps([os.getpid(),child.pid])); "
            + ("sys.exit(0)" if finish else "time.sleep(60)"))

    def test_success_and_failure_status_and_inherited_output(self):
        for code in (0, 7):
            with self.subTest(code=code):
                status, output, error = self.finish(self.launch(
                    f"import sys; print('worker stdout',flush=True); print('worker stderr',file=sys.stderr,flush=True); sys.exit({code})"))
                self.assertEqual(status, code)
                self.assertEqual(output.strip(), "worker stdout")
                self.assertEqual(error.strip(), "worker stderr")

    def test_timeout_has_distinct_124_status_and_reaps_direct_worker(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pids.json"
            process = self.launch("import json,os,time; from pathlib import Path; "
                f"Path({str(path)!r}).write_text(json.dumps([os.getpid()])); time.sleep(60)", timeout=.3)
            pids = self.wait_pids(path)
            status, _, error = self.finish(process)
            self.assertEqual(status, 124)
            self.assertIn("TIMEOUT:", error)
            self.assertIn("not classified as CUDA OOM", error)
            self.assertTrue(all(not running(pid) for pid in pids))

    def test_successful_worker_does_not_leave_a_term_ignoring_grandchild(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pids.json"
            process = self.launch(self.descendant_code(path, finish=True))
            pids = self.wait_pids(path)
            status, _, error = self.finish(process)
            self.assertEqual(status, 0, error)
            self.assertTrue(all(not running(pid) for pid in pids))

    def test_sigterm_and_sigint_reap_worker_and_term_ignoring_grandchild(self):
        for signum, expected in ((signal.SIGTERM, 143), (signal.SIGINT, 130)):
            with self.subTest(signal=signum), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "pids.json"
                process = self.launch(self.descendant_code(path))
                pids = self.wait_pids(path)
                process.send_signal(signum)
                # A repeated termination request must not interrupt cleanup.
                time.sleep(.1)
                process.send_signal(signum)
                status, _, error = self.finish(process)
                self.assertEqual(status, expected, error)
                self.assertNotIn("TIMEOUT:", error)
                self.assertTrue(all(not running(pid) for pid in pids))

    def test_invalid_timeout_or_missing_command_is_rejected(self):
        for arguments in (("--timeout-seconds", "nan", "--", sys.executable),
                          ("--timeout-seconds", "0", "--", sys.executable),
                          ("--timeout-seconds", "1")):
            with self.subTest(arguments=arguments):
                result = subprocess.run([sys.executable, "-S", str(SUPERVISOR), *arguments],
                    capture_output=True, text=True, check=False, timeout=5.)
                self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
