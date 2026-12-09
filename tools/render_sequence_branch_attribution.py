#!/usr/bin/env python3
"""Attribute car-versus-road logits to z and alpha*u using the same frozen h head."""
import argparse
import csv
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.dense.protocol import sha256_file
from event_state.evaluation.comparison_timing import verify_video_timestamps
from tools import render_sequence_retention_review as retention
from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.encoder_only_semantic_progress import last_line
from tools.memory_ablation_progress import latest_dispatch, read, running
from tools.placement_gpu import idle_placement_gpus
from tools.render_full_evaluation import review_page
from tools.run_memory_ablation import _run, _save
from tools.sequence_length_conditions import label

STUDY = "sequence_branch_attribution"
CONDITIONS = retention.CONDITIONS
POLICIES = ("keep", "onset_reset")
REGIONS = ("all_valid", "gt_car", "roi_valid", "roi_car")
TERMS = ("z", "memory", "bias", "total_fp32", "rounding", "amp", "actual")
ARTIFACTS = {"comparison.mp4", "frames.csv", "metrics.json", "attribution.h5"}
TITLE = "T16／T32：同じh用headで現在特徴と再帰枝を分ける"
NOTE = ("車−道路logitの正は車支持、負は道路支持。同じh用headでz・αu・biasを分けます。"
        "αuは現在入力と過去を含む再帰枝で、純粋な過去の寄与ではありません。"
        "FP16特徴丸めとhead AMPの補正は別項です。固定ROIは同一物体追跡ではありません。")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    for name in ("execute", "follow", "preflight", "status", "watch"):
        mode.add_argument("--" + name, action="store_true")
    p.add_argument("--review-root", type=Path, default=ROOT / "outputs/sequence_retention_review_20261209")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/sequence_branch_attribution_20261209")
    p.add_argument("--data-root", type=Path, default=Path("/home/iASL/Arata_repo/dataset"))
    p.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    p.add_argument("--heatmap-limit", type=float, default=8.)
    p.add_argument("--font", type=Path)
    p.add_argument("--interval", type=int, default=60)
    p.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    return p


def configure(a):
    for name in ("review_root", "output", "data_root"):
        setattr(a, name, getattr(a, name).expanduser().resolve())
    if a.font:
        a.font = a.font.expanduser().resolve()
    if not 1 <= a.interval <= 60 or not math.isfinite(a.heatmap_limit) or a.heatmap_limit <= 0:
        raise ValueError("Use interval in [1,60] and a positive finite heatmap limit")
    if a.output == a.review_root or a.output in a.review_root.parents or a.review_root in a.output.parents:
        raise ValueError("The attribution must use a separate output directory")
    return a


def build_plan(a):
    """Bind the already completed review without selecting new frames or heads."""
    source_path = a.review_root / "plan.json"
    with (a.review_root / ".lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        source = read(source_path)
        if (not (a.review_root / "_SUCCESS").is_file()
                or read(a.review_root / "status.json").get("phase") != "complete"
                or source.get("study") != retention.STUDY or source.get("version") != 1
                or set(source.get("models", {})) != set(CONDITIONS)):
            raise ValueError("First complete the source sequence-retention review")
        if Path(source["data_root"]).resolve() != a.data_root or Path(source["project_root"]).resolve() != ROOT:
            raise ValueError("Source review belongs to another project or prepared dataset")
        retention.validate_sources(source)
        checked = retention.source_models(argparse.Namespace(
            semantic_root=Path(source["source_summary"]).parent, data_root=a.data_root))
        if checked != source["models"]:
            raise ValueError("Current source models differ from the completed review")
        runs = {}
        for scene in source["scenes"]:
            matches = []
            for run in sorted((a.review_root / "runs" / scene["id"]).glob("render-*"), reverse=True):
                if (run / "_SUCCESS").is_file():
                    retention.checked_entry(a.review_root, run, source_path, scene)
                    matches.append(run)
            if not matches:
                raise ValueError(f"Missing completed source episode: {scene['id']}")
            run = matches[0]
            runs[scene["id"]] = dict(run=str(run), manifest_sha256=sha256_file(run / "manifest.json"),
                                     files=read(run / "manifest.json")["files"])
        plan = dict(source)
        plan.update(study=STUDY, version=1, source_review_root=str(a.review_root),
            source_review_plan=str(source_path), source_review_plan_sha256=sha256_file(source_path),
            source_runs=runs, state_policies=list(POLICIES), terms=list(TERMS), regions=list(REGIONS),
            heatmap_limit=a.heatmap_limit,
            fixed_rois={"car_urban_day_ucity_small_loop": [330,245,390,305]},
            roi_selection="posthoc fixed image ROI from the received car-body review; not object tracking",
            head_policy="same h head for every z/memory/bias term; no dedicated z head in attribution",
            numerical_policy="FP32 affine decomposition; feature-FP16 rounding and head AMP residuals kept separate")
        return plan


def validate_sources(plan):
    retention.validate_sources(plan)
    source = Path(plan["source_review_root"])
    if (not (source / "_SUCCESS").is_file()
            or sha256_file(plan["source_review_plan"]) != plan["source_review_plan_sha256"]):
        raise ValueError("Completed source review changed")
    for item in plan["source_runs"].values():
        run = Path(item["run"])
        if not (run / "_SUCCESS").is_file() or sha256_file(run / "manifest.json") != item["manifest_sha256"]:
            raise ValueError("Source episode manifest changed")


def checked_entry(output, run, plan_path, scene):
    run = Path(run)
    manifest = read(run / "manifest.json")
    if (not (run / "_SUCCESS").is_file() or manifest.get("study") != STUDY
            or manifest.get("version") != 1 or manifest.get("episode_id") != scene["id"]
            or manifest.get("scene") != scene or manifest.get("plan_sha256") != sha256_file(plan_path)
            or set(manifest.get("files", {})) != ARTIFACTS):
        raise ValueError(f"Incomplete or different branch attribution: {run}")
    for name in ARTIFACTS:
        if sha256_file(run / name) != manifest["files"][name]:
            raise ValueError(f"Attribution artifact changed: {run / name}")
    diagnostics = {r: {t: {f"{c}_{p}": [] for c in CONDITIONS for p in POLICIES} for t in TERMS} for r in REGIONS}
    supports = {r: {f"{c}_{p}": [] for c in CONDITIONS for p in POLICIES} for r in REGIONS}
    stamps, counts, windows, rates, resets = [], [], [], [], []
    with (run / "frames.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            stamp, count, window, previous = (int(row[k]) for k in
                ("source_timestamp_us", "event_count", "window_us", "window_start_us"))
            rate = float(row["event_rate_hz"])
            if (count < 0 or window <= 0 or stamp-previous != window
                    or stamps and previous != stamps[-1]
                    or not math.isclose(rate, count*1e6/window, rel_tol=1e-9)
                    or not math.isclose(float(row["video_time_s"]), (stamp-scene["start_us"])/1e6, abs_tol=5e-7, rel_tol=0)
                    or not math.isclose(float(row["elapsed_since_onset_s"]), (stamp-scene["q1_start_us"])/1e6, abs_tol=5e-7, rel_tol=0)):
                raise ValueError("Attribution CSV differs from the native input clock")
            for region in REGIONS:
                same_support = set()
                for c in CONDITIONS:
                    for policy in POLICIES:
                        key = f"{c}_{policy}"
                        n = int(row[f"{key}_{region}_support"])
                        if not 0 <= n <= 352*640:
                            raise ValueError("Invalid attribution region support")
                        same_support.add(n); supports[region][key].append(n)
                        values = {}
                        for term in TERMS:
                            raw = row[f"{key}_{region}_{term}_mean"]
                            v = float(raw) if raw else None
                            if (n == 0) != (v is None) or v is not None and not math.isfinite(v):
                                raise ValueError("Missing/nonfinite signed attribution or invalid zero-support handling")
                            diagnostics[region][term][key].append(v); values[term] = v
                        if n:
                            for lhs, rhs in ((values["total_fp32"],sum(values[t] for t in ("z","memory","bias"))),
                                             (values["actual"],sum(values[t] for t in ("total_fp32","rounding","amp")))):
                                if not math.isclose(lhs,rhs,abs_tol=5e-4,rel_tol=5e-5):
                                    raise ValueError("Signed attribution does not reconstruct its h-head margin")
                if len(same_support) != 1:
                    raise ValueError("Models/policies used different region support")
            if row["reset_before_this_input"] == "True":
                resets.append(stamp)
            stamps.append(stamp); counts.append(count); windows.append(window); rates.append(rate)
    if stamps != scene["timestamps_us"] or resets != [scene["reset_input_us"]]:
        raise ValueError("Attribution omitted native inputs or changed the single onset reset")
    summary = read(run / "metrics.json")
    if (summary.get("status") != "complete" or summary.get("episode_id") != scene["id"]
            or summary.get("processed_frames") != len(stamps)):
        raise ValueError("Attribution summary and native frames differ")
    reference_difference={}
    validation=summary.get("numerical_validation",{})
    if set(validation)!={f"{c}_{p}" for c in CONDITIONS for p in POLICIES}:
        raise ValueError("Missing matched numerical reconstruction checks")
    for key,checks in validation.items():
        reconstruction=checks.get("reconstruction_matches_actual",{})
        if (reconstruction.get("frames")!=len(stamps) or reconstruction.get("mean_over_frames")!=1
                or checks.get("numeric_reconstruction_argmax_disagreement",{}).get("max_over_frames")!=0):
            raise ValueError("The decomposed h output did not reconstruct every actual prediction")
        value=checks.get("source_reference_disagreement",{}).get("max_over_frames")
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1:
            raise ValueError("Missing source-review prediction comparison")
        reference_difference[key]=value
    verify_video_timestamps(run / "comparison.mp4", stamps, scene["end_us"])
    return dict(dataset="m3ed", task="semantic", sequence=scene["sequence"],
        src=(run/"comparison.mp4").relative_to(output).as_posix(),
        frames_csv=(run/"frames.csv").relative_to(output).as_posix(),
        duration_seconds=scene["duration_us"]/1e6, timestamps_us=stamps,
        event_counts=counts, window_us=windows, rates_hz=rates,
        diagnostics=diagnostics, diagnostic_supports=supports,
        reference_prediction_max_disagreement=reference_difference,
        metrics_json=(run/"metrics.json").relative_to(output).as_posix(),
        attribution_archive=(run/"attribution.h5").relative_to(output).as_posix(),
        onset_seconds=(scene["q1_start_us"]-scene["start_us"])/1e6,
        low_end_seconds=(scene["q1_end_us"]-scene["start_us"])/1e6)


def worker_command(a, job, status, result, lock_fd, plan_path):
    cmd = [sys.executable,"-u",str(ROOT/"tools/render_sequence_branch_episode.py"),
        "--plan",str(plan_path),"--episode",job["name"],"--output",str(job["run"]),"--device","cuda",
        "--worker-status",str(status),"--worker-result",str(result),"--parent-lock-fd",str(lock_fd)]
    return cmd + (["--font",str(a.font)] if a.font else [])


def execute(a, plan):
    output = a.output
    output.mkdir(parents=True, exist_ok=True)
    with (output/".lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan_path=output/"plan.json"
        if plan_path.is_file():
            if read(plan_path)!=plan: raise ValueError("Different attribution inputs; choose a new --output")
        elif any(p.name!=".lock" for p in output.iterdir()):
            raise FileExistsError("Preserving unidentified output; choose a new --output")
        else: _save(plan_path,plan)
        (output/"_SUCCESS").unlink(missing_ok=True)
        _save(output/"status.json",dict(phase="validating",pid=os.getpid(),started_at=time.time()))
        template=(ROOT/"tools/templates/sequence_branch_attribution.html").read_text()
        labels={c:c+" "+label(c)+"｜同じh head・z／αu／bias" for c in CONDITIONS}
        entries,pending={},[]
        for scene in plan["scenes"]:
            parent=output/"runs"/scene["id"]
            for run in sorted(parent.glob("render-*"),reverse=True):
                if (run/"_SUCCESS").is_file():
                    entries[scene["id"]]=checked_entry(output,run,plan_path,scene);break
            if scene["id"] not in entries:
                pending.append(dict(name=scene["id"],label=scene["sequence"]+" | 同じh headのz/αu寄与",
                    kind="branch_attribution",remaining_cache_bytes=0,run=str(parent/("render-"+uuid4().hex))))
        def page():
            review_page(output,template,[entries[s["id"]] for s in plan["scenes"] if s["id"] in entries],
                        labels,title=TITLE,note=NOTE)
        page(); monitor=None
        try:
            if pending:
                monitor=subprocess.Popen([sys.executable,"-u","-m","tools.render_sequence_branch_attribution",
                    "--output",str(output),"--watch","--gpus",",".join(a.gpus),"--interval",str(a.interval),
                    "--parent-pid",str(os.getpid())],cwd=ROOT)
                _save(output/"status.json",dict(phase="rendering",pid=os.getpid(),started_at=time.time()))
                def completed(key,result):
                    if result.get("episode_id")!=key: raise ValueError("Attribution worker returned another episode")
                    scene=next(s for s in plan["scenes"] if s["id"]==key)
                    entries[key]=checked_entry(output,Path(result["run"]),plan_path,scene)
                    validate_sources(plan);page()
                run_parallel(pending,a.gpus,scratch=output,state_dir=output/"logs"/("dispatch-"+uuid4().hex),
                    lock_fd=lock.fileno(),idle_devices=idle_placement_gpus,
                    worker_command=lambda j,s,r:worker_command(a,j,s,r,lock.fileno(),plan_path),on_complete=completed)
            validate_sources(plan)
            if set(entries)!={s["id"] for s in plan["scenes"]}: raise RuntimeError("Missing branch attribution episode")
            if retention.source_models(argparse.Namespace(semantic_root=Path(plan["source_summary"]).parent,
                    data_root=a.data_root))!=plan["models"]: raise ValueError("Source head receipts changed")
            for scene in plan["scenes"]:
                entry=checked_entry(output,(output/entries[scene["id"]]["src"]).parent,plan_path,scene)
                print(scene["sequence"]+" | 元reviewのh予測との全画素不一致率・入力ごとの最大: "+
                    ", ".join(f"{key}={100*v:.6f}%" for key,v in entry["reference_prediction_max_disagreement"].items()),flush=True)
            _save(output/"status.json",dict(phase="complete",pid=os.getpid(),finished_at=time.time()))
            (output/"_SUCCESS").write_text("Same-head branch contributions, reconstruction and native clocks verified.\n")
            print(f"Completed same-h-head branch attribution: {output/'index.html'}",flush=True)
        except BaseException:
            _save(output/"status.json",dict(phase="failed",pid=os.getpid(),finished_at=time.time()));raise
        finally:
            if monitor is not None:
                monitor.terminate()
                try: monitor.wait(timeout=10)
                except subprocess.TimeoutExpired: monitor.kill();monitor.wait()


def snapshot(output,gpu_count,now):
    plan=read(output/"plan.json"); scenes=plan.get("scenes",[])
    dispatch=latest_dispatch(output); lines=[]; complete=0
    for scene in scenes:
        done=False
        for run in sorted((output/"runs"/scene["id"]).glob("render-*"),reverse=True):
            m=read(run/"manifest.json")
            if ((run/"_SUCCESS").is_file() and m.get("study")==STUDY and m.get("scene")==scene
                    and m.get("plan_sha256")==sha256_file(output/"plan.json") and set(m.get("files",{}))==ARTIFACTS
                    and all((run/n).is_file() and (run/n).stat().st_size>0 for n in ARTIFACTS)):
                done=True;break
        prefix=f"  {scene['sequence']} | 同じh headでz・αu・bias | "
        if done: complete+=1;lines.append(prefix+"動画生成完了、親の最終照合は別");continue
        status=read(dispatch/f"{scene['id']}.status.json") if dispatch else {}
        text=status.get("phase","待機")
        if status.get("gpu") is not None:text+=f" | GPU {status['gpu']}"
        if status.get("completed_inputs") is not None:text+=f" | {status['completed_inputs']}/{status.get('total_inputs','?')}入力"
        seconds=status.get("remaining_seconds")
        if type(seconds) in (int,float) and math.isfinite(seconds) and seconds>=0:
            end=datetime.fromtimestamp(now+seconds,retention.JST)
            text+=f" | 現在工程の概算残り{seconds/60:.1f}分、{end:%m/%d %H:%M} JST"
        if dispatch:
            line=last_line(dispatch/f"{scene['id']}.log")
            if line:text+=" | "+line[-160:]
        lines.append(prefix+text)
    done=bool(scenes) and complete==len(scenes) and (output/"_SUCCESS").is_file()
    lines.insert(0,f"同じh head寄与診断 {complete}/{len(scenes) or 2} | "+("完了" if done else "実行中" if running(output) else "未起動または停止中"))
    lines.insert(1,"  対象: "+" / ".join(c+" "+label(c) for c in CONDITIONS))
    lines.append(f"  閲覧: {output/'index.html'}" if done else
        f"  最大{min(gpu_count,len(scenes) or 2)} GPU、系列別並列・新規学習なし。GPU待ち・事前照合・未計測の最終書出しを含む全体終了時刻は未確定。")
    return lines,done


def main(argv=None):
    a=configure(parser().parse_args(argv))
    if a.follow:
        forwarded=list(sys.argv[1:] if argv is None else argv);forwarded.remove("--follow")
        return launch_and_follow([str(ROOT/"env/bin/python"),"-u","-m","tools.render_sequence_branch_attribution",
            "--execute",*forwarded],a.output.parent/(a.output.name+".log"))
    if a.status or a.watch:
        while a.parent_pid is None or os.getppid()==a.parent_pid:
            now=time.time(); lines,done=snapshot(a.output,len(a.gpus),now)
            print(f"{datetime.fromtimestamp(now,retention.JST):%m/%d %H:%M JST} "+"\n".join(lines),flush=True)
            if done or not a.watch:return 0
            time.sleep(a.interval)
        return 0
    if not (a.execute or a.preflight):
        print("Read-only plan; no training or inference launched.")
        for c in CONDITIONS:print(c+" "+label(c)+" | 同じh headのz / αu / bias、keep / 開始時1回reset")
        print(f"Source completed review: {a.review_root}")
        print("M3ED UCity50.64秒 / Rittenhouse30.04秒＋前後5秒。全画面＋GT car＋既知固定ROI。")
        print(f"Output: {a.output/'index.html'}");return 0
    if not (ROOT/"env/bin/python").is_file():raise FileNotFoundError("Use sig-gpu5's env/bin/python; no inference on the local Mac")
    print("Validating the completed retention review and original heads; no training.",flush=True)
    plan=build_plan(a)
    from event_state.evaluation.comparison_timing import ffmpeg_executable
    from tools.render_activity_comparison import cjk_font
    ffmpeg_executable();cjk_font(a.font)
    if a.preflight:print("Read-only attribution preflight passed.",flush=True);return 0
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    _run([sys.executable,"-m","pytest","-q","tests/test_sequence_branch_attribution_server.py",
          "tests/test_sequence_branch_render_server.py"],env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
    execute(a,plan);return 0


if __name__=="__main__":
    try:sys.exit(main())
    except KeyboardInterrupt:sys.exit(130)
