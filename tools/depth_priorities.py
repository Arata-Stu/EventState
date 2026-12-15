"""Paired validation of history and encoder-only readouts for metric Depth."""
import json
from pathlib import Path
import shutil
from statistics import median
import time
from uuid import uuid4

from event_state.dense.protocol import digest, load_protocol, sha256_file
from tools import skip_depth_comparison as audit
from tools.placement_conditions import placement_label
from tools.progress_eta import format_eta

ROOT = Path(__file__).resolve().parents[1]
COMMON = "stage2_common_depth_vkitti_20261110"
SKIP = "stage2_skip_placement_depth_20261211"
CONV = "stage2_temporal_remaining_20261117"
FOUR = "E1_b3_6_9_12_skip"
SUITES = {"S": (FOUR, "E1", "E1_b12_skip", "E1_convlstm"),
          "A": ("E1", "E1_convlstm", "E2", "E1_b12_skip")}
LABELS = {"E0": "E0 Encoder（z蒸留）", "E1": "E1 Encoder＋LSTM（h蒸留）",
          "E2": "E2 Encoder＋LSTM（z+h蒸留）", "E1_convlstm": "E1 Encoder＋LSTM（h蒸留）・ConvLSTM",
          **{k: k + " " + placement_label(k) for k in (FOUR, "E1_b12_skip")}}


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def locations(ds, key):
    outputs = ROOT / "outputs"
    stage1, stage2 = "stage1_joined_baseline_full_20261107", COMMON
    if key == "E1_convlstm":
        stage1, stage2 = "stage1_temporal_full_20261115", CONV
    elif key.endswith("_skip"):
        stage1, stage2 = "stage1_final_skip_full_20261128", SKIP
    name = f"{ds}_{key}"
    return (outputs / stage1 / (name + "_w1") / "checkpoints/step_00099999.pt",
            outputs / stage2 / "heads" / name / "stages")


def score(ds, key, weights, manifest, group_names, *, job=None):
    ckpt, head = locations(ds, key)
    encoder = job and job["priority"] == "A"
    if job:
        head = Path(job["head"])
    protocol = load_protocol(ds + "_f3")
    recipe, source, identity = audit._read_head(head, ckpt, protocol, weights)
    readout = "encoder_only" if encoder else None
    if load(head / "config.json").get("depth_readout") != readout:
        raise ValueError(f"Unexpected DPT readout at {head}")
    if job and not encoder:
        identity["state_policy"] = "frame"
    paths = ([Path(job["activity_report"])] if job else
             [head / "activity_continuous.json", head / "activity_continuous_frame_mean.json"])
    label = job["label"] if job else LABELS[key]
    for path in paths:
        if not path.is_file():
            continue
        payload = load(path)
        if payload.get("depth_readout") != readout:
            raise ValueError(f"Incorrect evaluation readout at {path}")
        activity = audit._read_activity(path, payload, identity=identity, protocol=protocol,
                                        label=label, manifest=manifest, recipe=recipe)
        if audit._complete_activity(path, payload, activity, set(group_names)):
            break
    else:
        raise FileNotFoundError(f"No complete frame and pooled scores found: {paths}")
    audit._validate_groups(path, payload, activity)
    hashes = audit._support_hashes(path, payload, activity)
    source.update(activity_report=str(path), activity_report_sha256=sha256_file(path),
                  state_policy=identity["state_policy"], depth_readout=readout or "native")
    return dict(key=key, label=label, recipe=recipe, source=source, hashes=hashes,
                groups=activity["groups"])


def compare(current, control, *, same_head=False):
    if current["hashes"] != control["hashes"] or current["recipe"] != control["recipe"]:
        raise ValueError("Depth support hashes or training recipes differ")
    if same_head and current["source"]["head_sha256"] != control["source"]["head_sha256"]:
        raise ValueError("History ablation changed the DPT head")
    if current["groups"].keys() != control["groups"].keys():
        raise ValueError("Different activity groups")
    rows = {}
    for group, value in current["groups"].items():
        prior = control["groups"][group]
        if any(value[k] != prior[k] for k in audit.SUPPORT):
            raise ValueError(f"Different Depth support in {group}")
        row = {k: value[k] for k in ("valid_pixels", "valid_frames", "frames", "status")}
        for label, field in (("pooled", "metrics"), ("frame_mean", "metrics_frame_mean_f3")):
            x, y = value[field]["mae"], prior[field]["mae"]
            row[label] = dict(control_m=y, current_m=x, delta_m=None if x is None else x-y)
        rows[group] = row
    return dict(control=control["label"], source=control["source"], groups=rows)


def collect(job):
    control = job["control"]
    current = score(job["dataset"], job["key"], job["weights_hash"], job["manifest"],
                    control["groups"], job=job)
    for field in ("backbone_sha256", "checkpoint"):
        if current["source"][field] != control["source"][field]:
            raise ValueError(f"Wrong backbone for {job['name']}")
    current["vs_continuous"] = compare(current, control, same_head=job["priority"] == "S")
    if job["priority"] == "A":
        current["vs_E0"] = compare(current, job["E0"])
    return current


def _targets(ds, role):
    path = ROOT / "outputs" / COMMON / "targets" / f"{ds}_{role}.json"
    index, protocol = load(path), load_protocol(ds + "_f3")
    if (index["protocol"] != protocol or index["protocol_sha256"] != digest(protocol)
            or index["role"] != role or index["task"] != "depth" or not index["labeled"]
            or {r["sequence"] for r in index["records"]} != set(protocol["splits"][role])):
        raise ValueError(f"Wrong Depth targets at {path}")
    return str(path), sha256_file(path), len(index["records"]) * (1200 if ds == "dsec" else 880) * 1536 * 2


def prepare(a, activity):
    weights = sha256_file(a.weights)
    for folder in (COMMON, SKIP, CONV):
        origin = ROOT / "outputs" / folder
        if origin.resolve().is_relative_to(a.output.resolve()) or a.output.resolve().is_relative_to(origin.resolve()):
            raise ValueError("Choose an output separate from all original Depth runs")
    common = load(ROOT / "outputs" / COMMON / "run.json")
    if common["weights"] != weights or Path(common["data"]).resolve() != a.data.resolve():
        raise ValueError("Common Depth used a different initializer or dataset")
    keys = list(dict.fromkeys(k for p in a.depth_priorities for k in SUITES[p]))
    datasets = ("m3ed", "dsec")
    refs, targets, jobs = {}, {}, []
    for ds in datasets:
        targets[ds] = {role: _targets(ds, role) for role in (["train", "val"] if "A" in a.depth_priorities else ["val"])}
        for key in keys + (["E0"] if "A" in a.depth_priorities else []):
            ref = score(ds, key, weights, activity[ds].identity, {"all", *activity[ds].groups})
            refs[ds, key] = ref
            if key in ("E0", "E1", "E2") and common["conditions"][f"{ds}_{key}"] != ref["source"]["backbone_sha256"]:
                raise ValueError("Common Depth checkpoint differs")
            if not a.preflight and key != "E0":
                from event_state.training import load_checkpoint_config_metadata
                from tools.run_encoder_only_semantic import validate_checkpoint
                meta = load_checkpoint_config_metadata(Path(ref["source"]["checkpoint"]))
                if key == FOUR:
                    from tools.run_placement_semantic import validate_config
                    if meta.global_step != 99999:
                        raise ValueError("Expected the final four-stage checkpoint")
                    validate_config(meta.config, ds, key)
                else:
                    validate_checkpoint(meta.config, ds, key, meta.global_step)
        if "A" in a.depth_priorities:
            for key in SUITES["A"]:
                compare(refs[ds, key], refs[ds, "E0"])
    for priority in a.depth_priorities:
        for key in SUITES[priority]:
            for ds in datasets:
                control = refs[ds, key]
                ckpt, head = locations(ds, key)
                name = f"{priority}_{ds}_{key}"
                encoder = priority == "A"
                if encoder:
                    head = a.output / "heads" / name / "stages"
                report = a.output / "reports" / name / "activity.json"
                trained = (head / "_SUCCESS").is_file()
                if trained and not (head / "best.pt").is_file():
                    raise FileNotFoundError(head / "best.pt")
                roles = [] if report.exists() else (["val"] if trained else ["train", "val"])
                label = LABELS[key] + ("・Encoderのみ" if encoder else "・毎窓リセット")
                stats = ROOT / "outputs/stage1_common_20261105/statistics" / f"{ds}_common.json"
                events = a.data / ("DSEC_cache/events/gep_rgb" if ds == "dsec" else "m3ed_cache/half_dagr")
                if roles and not events.is_dir():
                    raise FileNotFoundError(events)
                required = ["train", "val"] if encoder else ["val"]
                hashes = {role: targets[ds][role][1] for role in required}
                inputs = dict(name=name, weights=weights, checkpoint=control["source"]["backbone_sha256"],
                              control=control["source"], manifest=activity[ds].identity, targets=hashes,
                              statistics=sha256_file(stats), events=str(events.resolve()))
                if encoder:
                    inputs["E0"] = refs[ds, "E0"]["source"]
                receipt = report.parent / "inputs.json"
                if receipt.exists():
                    if load(receipt) != inputs:
                        raise ValueError(f"Previously recorded Depth inputs changed: {receipt}")
                elif report.exists() or (encoder and head.exists()):
                    raise ValueError(f"Unidentified prior artifacts for {name}")
                cache = a.scratch / ("depth_" + digest([str(a.output.resolve()), inputs])[:16])
                reuse = []
                for role in roles:
                    part = cache / role
                    if (part / "_SUCCESS").is_file():
                        meta = load(part / "metadata.json")
                        expected = dict(role=role, target_index_sha256=hashes[role], checkpoint_sha256=inputs["checkpoint"],
                                        state_policy="continuous" if encoder else "frame", feature_layers=[3, 6, 9, 12])
                        audit._require_fields(part, meta, expected)
                        if meta.get("depth_readout") != ("encoder_only" if encoder else None):
                            raise ValueError(f"Wrong feature cache {part}")
                        reuse.append(role)
                sizes = {role: 0 if role in reuse else targets[ds][role][2] for role in roles}
                job = dict(priority=priority, dataset=ds, key=key, label=label, name=name, kind="depth",
                           backbone=str(ckpt), head=str(head), control=control, activity_report=str(report),
                           activity_manifest=str(getattr(a, ds+"_activity_manifest")), manifest=activity[ds].identity,
                           weights_hash=weights, indexes={k: targets[ds][k][0] for k in required}, inputs=inputs,
                           statistics=str(stats), events=str(events), roles=roles, role_bytes=sizes,
                           remaining_cache_bytes=sum(sizes.values()), cache=str(cache), reuse=reuse,
                           need_main=False, need_activity=bool(roles), need_disparity=False)
                if encoder:
                    job["E0"] = refs[ds, "E0"]
                if not roles:
                    collect(job)
                jobs.append(job)
    if a.depth_priorities == "SA":
        # Start one long fit alongside S, then give the remaining resets priority.
        first = next((j for j in jobs if "train" in j["roles"]), None)
        if first:
            jobs.remove(first)
            jobs.insert(1, first)
    return jobs


def execute_job(a, job, run, status):
    from tools.run_common_depth import save, _preserve_partial
    from tools.common_depth_parallel import reservation_bytes

    if not job["roles"]:
        return collect(job)
    remaining = job["remaining_cache_bytes"]
    cache, head, report = map(Path, (job["cache"], job["head"], job["activity_report"]))
    if shutil.disk_usage(a.scratch).free < reservation_bytes(remaining):
        raise OSError(f"Insufficient scratch at {a.scratch}")
    report.parent.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    save(report.parent / "inputs.json", job["inputs"])
    durations = {}

    def phase(key, description, tool, *args):
        start = time.monotonic()
        print(f'[{job["name"]}] {job["label"]} | {description}', flush=True)
        status(dict(phase=description, stage=key, started=start, durations=durations.copy(),
                    remaining_cache_bytes=remaining))
        run(tool, *args)
        durations[key] = time.monotonic() - start

    encoder = job["priority"] == "A"
    for role in job["roles"]:
        target = job["indexes"][role]
        if sha256_file(target) != job["inputs"]["targets"][role]:
            raise ValueError(f"Target index changed: {target}")
        if role in job["reuse"]:
            continue
        if (cache / role).exists():
            _preserve_partial(cache / role)
        mode = ["--encoder-only"] if encoder else ["--state-policy", "frame"]
        phase(role, f"特徴抽出 {role}", "cache_dense_features.py", "--four-level", *mode,
              "--checkpoint", job["backbone"], "--target-index", target, "--statistics-provenance",
              job["statistics"], "--event-cache-dir", job["events"], "--output-dir", cache/role, "--progress-eta")
        remaining -= job["role_bytes"][role]
    if "train" in job["roles"]:
        if not encoder:
            raise ValueError("S may not train or write to a frozen head")
        resume = (head / "last.pt").is_file() and (head / "config.json").is_file()
        if head.exists() and not resume:
            _preserve_partial(head)
        phase("head", "DPT学習・検証・保存", "train_dense_probe.py", "--feature", "stages",
              "--train-cache", cache/"train", "--val-cache", cache/"val", "--output-dir", head,
              "--dav2-weights", a.weights, "--progress-eta", "--timing-output", report.parent/"epochs.json",
              *(["--resume"] if resume else []))
    tmp = report.with_name("pending_" + uuid4().hex + ".json")
    phase("score", "全体・活動5群を採点", "evaluate_dense_probe.py", "--checkpoint", head/"best.pt",
          "--cache", cache/"val", "--output", tmp, "--activity-manifest", job["activity_manifest"],
          "--condition-label", job["label"])
    result = collect(dict(job, activity_report=str(tmp)))
    tmp.with_suffix(".csv").replace(report.with_suffix(".csv"))
    tmp.replace(report)
    result["source"]["activity_report"] = str(report)
    result["durations"] = durations
    for role in job["roles"]:
        shutil.rmtree(cache / role)
    return result


def publish(path, summary, priority):
    lines = []
    for name, result in summary.items():
        for comparison in ("vs_continuous", "vs_E0"):
            if comparison not in result:
                continue
            data = result[comparison]
            lines.append(f'{name} {result["label"]} | 対照 {data["control"]} | MAE差は今回−対照')
            for group, record in data["groups"].items():
                parts = []
                for label, key in (("画素", "pooled"), ("フレーム平均", "frame_mean")):
                    val = record[key]
                    parts.append(f'{label} 対象なし' if val["delta_m"] is None else
                                 f'{label} {val["control_m"]:.4f}→{val["current_m"]:.4f} ({val["delta_m"]:+.4f} m)')
                lines.append(f'  {group} | {" | ".join(parts)} | {record["valid_frames"]} frames, {record["valid_pixels"]} px')
    text = "\n".join(lines) + "\n"
    path.with_name(path.name.replace("summary.json", "comparison.txt")).write_text(text)
    path.with_name("_SUCCESS" if priority == "SA" else priority + "_SUCCESS").write_text("Verified Depth comparisons.\n")
    print(text, flush=True)


# Seconds on sig-gpu5, two active Depth workers, Dec 11–13 skip run.
# Split extraction using parent progress samples. Head = config -> _SUCCESS.
# Score = continuous.json -> activity_continuous.json (one complete pass).
PRIOR = {
    "dsec": dict(train=2085, val=272, head=52428, score=155),
    "m3ed": dict(train=570, val=956, head=53215, score=715),
}


def stages(job):
    if not job["roles"]:
        return []
    return ([k for k in job["roles"] if k not in job["reuse"]]
            + (["head"] if "train" in job["roles"] else []) + ["score"])


def project(pending, running, slots, seconds):
    """List scheduling. Running jobs already occupy the first slots."""
    lanes = [0.0] * slots
    finish = {}
    for i, job in enumerate(running + pending):
        lane = i if i < len(running) else lanes.index(min(lanes))
        lanes[lane] += seconds[job["name"]]
        p = job["priority"]
        finish[p] = max(finish.get(p, 0), lanes[lane])
    return finish


class QueueETA:
    def __init__(self, jobs, gpus):
        from tools.common_depth_parallel import parse_gpus
        self.jobs = jobs
        self.slots = min(2, len(parse_gpus(gpus)))
        self.last = None
        self.next_update = 0

    def initial(self):
        print("Depth | 12月の同一サーバー2並列実績から推定。特徴抽出・DPT学習・検証・採点を含む。"
              "GPU・容量待ちと起動時間は除外。途中で実測に更新。", flush=True)
        self(self.jobs, {}, {})

    def __call__(self, pending, active, results):
        now = time.monotonic()
        if tuple(active) == self.last and now < self.next_update:
            return
        self.last, self.next_update = tuple(active), now + 300
        observed = {}
        live = {}
        running = [entry["job"] for entry in active.values()]
        seconds = {}
        for job in self.jobs:
            name, ds = job["name"], job["dataset"]
            status = active.get(name, {}).get("status", {})
            for key, duration in results.get(name, status).get("durations", {}).items():
                if key != "head":
                    observed.setdefault((ds, key), []).append(duration)
            if "head" in stages(job):
                path = Path(job["activity_report"]).parent / "epochs.json"
                if path.is_file():
                    epoch = load(path)
                    observed.setdefault((ds, "head"), []).append(50 * epoch["seconds_per_epoch"])
                    live[name] = epoch
        for job in running + pending:
            name, ds = job["name"], job["dataset"]
            status = active.get(name, {}).get("status", {})
            phase = status.get("stage")
            todo = stages(job)
            if phase in todo:
                todo = todo[todo.index(phase):]
            total = 0
            for key in todo:
                duration = median(observed.get((ds, key), [PRIOR[ds][key]]))
                elapsed = now - status["started"] if key == phase else 0
                if key == "head" and name in live:
                    epoch = live[name]
                    duration = (50 - epoch["epoch"]) * epoch["seconds_per_epoch"]
                    elapsed = now - epoch["updated"] if epoch["updated"] >= status.get("started", now) else 0
                total += max(0, duration - elapsed)
            seconds[name] = total
        finish = project(pending, running, self.slots, seconds)
        detail = " | ".join(f"{key} 残り{format_eta(value)}" for key, value in sorted(finish.items(), reverse=True))
        print(f"Depth全体 {len(results)}/{len(self.jobs)}件完了・稼働{len(active)}本・最大{self.slots}並列想定 "
              f"| {detail} | 全完了まで{format_eta(max(finish.values(), default=0))}", flush=True)
