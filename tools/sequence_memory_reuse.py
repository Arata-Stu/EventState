"""Read-only reuse of hash-verified measurements from the original VRAM probe.

A failed parent search can contain valid completed child measurements.  Their
original plan and results remain immutable; the new plan binds references to
those files.  Only the known 92f22b3 implementation can cross this migration.
"""
from __future__ import annotations

import fcntl
from pathlib import Path

from tools.sequence_memory_protocol import PROFILES, STUDY, checked_trial, read, sha256_file, stream_layout


LEGACY_COMMIT = "92f22b303a1d82c351e05264a063e768f34bccd9"
# SHA256 of the actual file bytes at LEGACY_COMMIT.  Do not require that the
# server retained Git history, and never fetch/execute historical source code.
LEGACY_IMPLEMENTATION = {
    'tools/probe_sequence_memory.py': '7d89d3cfab598f7632a300b537e7fad689e38e9bfd9e8546ebf251389e3be99d',
    'tools/probe_sequence_memory_worker.py': '0231194399ce2f7f6aa870718b62dd402d77c777e557ca645cc2adb180b0c714',
    'tools/sequence_memory_protocol.py': '2b92f180802e364012fbfa858c16873d5342117f3ef833dab079b0822b89c6d8',
    'tools/sequence_memory_supervisor.py': '9ff3599b1afbfd76fe9f1c7411ce79276498360fdd0c94f3e4f921fd3c2ca1c5',
    'event_state/training/sequence_memory.py': '602d126899cf9f2602d30d7c870775edf66cefacad348958d1a735c4c43f91da',
    'event_state/training/sequence_memory_probe.py': '713522990eb3fe3928f598a36d1968a377232618d58e63b340fdeee72f6bf838',
    'event_state/training/engine.py': 'cacdc83e7e7a0c80f6bb93b23ce23930dbb57b936d1215d614dccc960f04394b',
    'event_state/training/data.py': 'd929dbe50474326c0f37a2e22eaa537ff5fb0214f56f1cc65a9530a7f3c4a52b',
    'event_state/training/factory.py': 'b4bb3a6d0e6cf6859ae9a28e4e12252e4e153372495f765280771037bade1106',
    'event_state/training/checkpoint.py': 'aa8155ad42c5d6f20c7227779d80956ced47713e439bf427158fe9d7525c7022',
    'event_state/data/m3ed.py': 'aa6c18124392c2687a275d0274a168fd799c595ab76b1c8c02150395a88a3a95',
    'event_state/models/event_state.py': '90875ffc208039ed1d431bf49181bf51f25cef60724fe532f2a43548f1b0d2d6',
    'event_state/models/temporal/stages.py': '55f3b91b853a6f35e0437fb1ae1678f9078c2ddca6cbe8673e21053428a56454',
    'event_state/models/temporal/lstm.py': '7c41206591549b589a4b9c8adcaf4b730f22788c80a58c5a0a8d6809c251c57d',
    'tests/test_sequence_memory_checkpoint_server.py': '91e0dbd04148a051873d70b133e368d2548b69b466c2a184782348a334961f7a',
    'tests/test_sequence_memory_probe_server.py': 'abe5f09e22962cd2370fe1e64362ec4b7577268df4009d7f2f6ec23eca1873cd',
    'tests/test_sequence_memory_supervisor_stdlib.py': 'be51e9db2df7e071698ae9dbe3149bb39ab6f4ca7c2dbeaee56330ad054419d3',
}
# These changes implement adaptive input-length validation and the migration.
# Native model/data/loss/backward/checkpoint algorithms must remain identical.
MIGRATED_FILES = frozenset((
    "tools/probe_sequence_memory.py", "tools/probe_sequence_memory_worker.py",
    "tools/sequence_memory_protocol.py", "event_state/training/sequence_memory_probe.py",
    "tests/test_sequence_memory_probe_server.py",
))
MATCH_FIELDS = ("project_root", "data_root", "source", "paths", "sampling", "measurement",
                "profiles", "split", "data_snapshots")


def _legacy_inputs(old, current):
    if old.get("study") != STUDY or old.get("version") != 1:
        raise ValueError("Reuse supports only the original sequence-memory probe")
    for field in MATCH_FIELDS:
        if old.get(field) != current.get(field):
            raise ValueError(f"Reusable measurements differ in {field}")
    root = Path(old["project_root"])
    expected = {str(root / name): digest for name, digest in LEGACY_IMPLEMENTATION.items()}
    if old.get("implementation") != expected:
        raise ValueError("Reusable implementation is not the pinned original probe")
    assets = old.get("assets", {})
    if not isinstance(assets, dict) or any(assets.get(path) != digest for path, digest in expected.items()):
        raise ValueError("Original implementation is not bound to its source assets")
    for filename, digest in assets.items():
        if filename in expected:
            relative = str(Path(filename).relative_to(root))
            if relative in MIGRATED_FILES:
                continue
        if sha256_file(filename) != digest:
            raise ValueError(f"Reusable source/native implementation changed: {filename}")
    for filename, item in old.get("data_snapshots", {}).items():
        stat = Path(filename).stat()
        if stat.st_size != item["size"] or stat.st_mtime_ns != item["mtime_ns"]:
            raise ValueError(f"Reusable prepared/cache metadata changed: {filename}")


def prepare_reuse(root, current_plan):
    """Create immutable references; parent _SUCCESS is deliberately unnecessary.

    Out-of-range trials are explicitly excluded.  Failed/incomplete child
    attempts remain untouched and are not imported.  Unsupported-length markers
    from a different input constraint are rejected rather than becoming a VRAM
    bound in the new search.
    """
    root = Path(root).expanduser().resolve(strict=True)
    plan_path = root / "plan.json"
    with (root / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        old = read(plan_path)
        _legacy_inputs(old, current_plan)
        plan_digest = sha256_file(plan_path)
        assets = {str(plan_path): plan_digest}
        trials, excluded = [], []
        lengths = set()
        low, high = (current_plan["search"][name] for name in ("min_length", "max_length"))
        for profile in PROFILES:
            for artifact in sorted((root / "trials" / profile).glob("T*/attempt-*")):
                if not (artifact / "_SUCCESS").is_file():
                    continue
                artifact = artifact.resolve(strict=True)
                length = int(artifact.parent.name[1:])
                if length < low or length > high:
                    excluded.append(dict(artifact=str(artifact), sequence_length=length,
                                         reason="outside_requested_search_range"))
                    continue
                value = checked_trial(artifact, plan_path, profile, length)
                if value["status"] not in ("ok", "oom"):
                    raise ValueError("Only successful or explicit CUDA OOM trials can be reused")
                counts = value.get("training_input_windows_by_sequence")
                if not isinstance(counts, dict):
                    raise ValueError("Reusable trial lacks the recorded native input counts")
                expected_layout = stream_layout(current_plan, length, counts)
                sampling = value.get("runtime_config", {}).get("training", {}).get("sampling", {})
                measured_parts = sampling.get("stream_segments_per_sequence", 1)
                if (not expected_layout["supported"]
                        or measured_parts != expected_layout["segments_per_sequence"]):
                    excluded.append(dict(artifact=str(artifact), sequence_length=length,
                                         reason="stream_layout_changed"))
                    continue
                identity = (profile, length)
                if identity in lengths:
                    raise ValueError("Multiple completed reusable measurements for the same profile/T")
                lengths.add(identity)
                manifest_path, result_path = artifact / "manifest.json", artifact / "result.json"
                manifest_digest = sha256_file(manifest_path)
                result_digest = sha256_file(result_path)
                marker_digest = sha256_file(artifact / "_SUCCESS")
                assets[str(manifest_path)] = manifest_digest
                assets[str(artifact / "_SUCCESS")] = marker_digest
                for name, digest in read(manifest_path)["files"].items():
                    assets[str(artifact / name)] = digest
                trials.append(dict(profile=profile, sequence_length=length, artifact=str(artifact),
                    plan_sha256=plan_digest, result_sha256=result_digest,
                    manifest_sha256=manifest_digest, success_sha256=marker_digest))
        if not trials:
            raise ValueError("No completed compatible capacity measurements to reuse")
        return dict(plan=str(plan_path), plan_sha256=plan_digest, legacy_commit=LEGACY_COMMIT,
                    trials=trials, assets=assets, excluded_trials=excluded)


def load_reused(plan):
    """Recheck referenced artifacts and retain their original plan identities."""
    result = {profile: [] for profile in PROFILES}
    proof = plan.get("reuse")
    if proof is None:
        return result
    if proof.get("legacy_commit") != LEGACY_COMMIT:
        raise ValueError("Unknown reuse migration")
    plan_path = Path(proof["plan"])
    if sha256_file(plan_path) != proof["plan_sha256"]:
        raise ValueError("Reusable plan changed")
    # Current new-plan verification also checks these assets.  Repeat locally so
    # this loader never trusts unhashed references when called independently.
    for filename, digest in proof["assets"].items():
        if plan.get("assets", {}).get(filename) != digest or sha256_file(filename) != digest:
            raise ValueError(f"Reusable artifact changed or is unbound: {filename}")
    seen = set()
    for reference in proof["trials"]:
        profile, length = reference["profile"], reference["sequence_length"]
        if profile not in result or (profile, length) in seen:
            raise ValueError("Invalid or duplicate reused profile/T")
        seen.add((profile, length))
        if reference["plan_sha256"] != proof["plan_sha256"]:
            raise ValueError("Reusable child plan identity changed")
        artifact = Path(reference["artifact"])
        for name, key in (("result.json", "result_sha256"), ("manifest.json", "manifest_sha256"),
                          ("_SUCCESS", "success_sha256")):
            if sha256_file(artifact / name) != reference[key]:
                raise ValueError(f"Reusable child artifact changed: {artifact / name}")
        value = checked_trial(artifact, plan_path, profile, length)
        if value["status"] not in ("ok", "oom"):
            raise ValueError("Incompatible reusable capacity status")
        value["artifact"] = str(artifact)
        value["reused_from_plan"] = str(plan_path)
        result[profile].append(value)
    return result
