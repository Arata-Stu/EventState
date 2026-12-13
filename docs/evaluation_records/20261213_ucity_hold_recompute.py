"""Replay car-label persistence on the archived UCity crop, without model inference.

Pass the directory of uint8 crops extracted as in 20261209_sequence_retention_roi_recompute.py.
Print the record to stdout. Only the binary car decisions are used.

To regenerate just these crops from the archived UCity predictions.h5, with
H5 pointing at that file and OUT at a new empty directory, run:

    h5dump -b LE -o "$OUT/target.bin" -d /target -s 0,245,330 -c 1516,60,60 "$H5"
    for branch in z h_keep; do
        h5dump -b LE -o "$OUT/E1_b12_skip_seq32_$branch.bin" \
            -d "/predictions/E1_b12_skip_seq32/$branch" -s 0,245,330 -c 1516,60,60 "$H5"
    done
    python3 docs/evaluation_records/20261213_ucity_hold_recompute.py "$OUT"
"""
import argparse
import hashlib
import json
import operator
from functools import reduce
from pathlib import Path


HERE = Path(__file__).resolve().parent
MODEL = "E1_b12_skip_seq32"
SIZE = 60 * 60
CAR = 8
TO_BINARY = bytes(ord("1") if i == CAR else ord("0") for i in range(256))


def frames(raw, count):
    if len(raw) != SIZE * count or not set(raw) <= {5, 6, CAR}:
        raise ValueError("Unexpected crop size, class, or ignored pixel")
    # One bit per pixel. Union and intersection commute with the fixed crop.
    binary = raw.translate(TO_BINARY)
    return [int(binary[i:i + SIZE], 2) for i in range(0, len(raw), SIZE)]


def counts(target, pred, indices):
    gt = sum(target[i].bit_count() for i in indices)
    tp = sum((target[i] & pred[i]).bit_count() for i in indices)
    fp = sum(pred[i].bit_count() for i in indices) - tp
    return gt, tp, fp


def analyze(directory):
    base = json.loads((HERE / "20261209_sequence_retention_received.json").read_text())
    roi = json.loads((HERE / "20261209_sequence_retention_roi_received.json").read_text())
    run = base["scenes"][roi["episode_id"]]
    scene = run["scene"]
    clock = scene["timestamps_us"]
    if (clock != [252560000 + 40000 * i for i in range(1516)]
            or (scene["q1_start_us"], scene["q1_end_us"]) != (257560000, 308200000)
            or run["manifest_file_sha256"]["predictions.h5"] != roi["source_hdf5_sha256"]):
        raise ValueError("Unexpected source or clock")
    start = clock.index(scene["q1_start_us"])
    end = clock.index(scene["q1_end_us"])
    ranges = {
        "0-1": range(start + 1, start + 26),
        "5-10": range(start + 126, start + 251),
        "10-20": range(start + 251, start + 501),
        "20-30": range(start + 501, start + 751),
        "30-40": range(start + 751, start + 1001),
        "40-50.64": range(start + 1001, end + 1),
        "recovery": range(end + 1, len(clock)),
        "all": range(len(clock)),
    }
    hold = range(start + 126, start + 501)
    late, recovery = ranges["40-50.64"], ranges["recovery"]
    data = {name: (directory / (name + ".bin")).read_bytes()
            for name in ("target", MODEL + "_z", MODEL + "_h_keep")}
    target = frames(data["target"], len(clock))
    result = dict(
        source=base["server_root"] + "/runs/" + roi["episode_id"],
        source_hdf5_sha256=roi["source_hdf5_sha256"],
        crop_sha256={name: hashlib.sha256(raw).hexdigest() for name, raw in data.items()},
        seed=base["seed"], split=base["split"], condition=MODEL,
        condition_name="E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32", roi=roi["roi"],
        reference=base["label_source"], onset_us=clock[start], last_q1_us=clock[end],
        rule="Union of raw car decisions on [t-duration,t] clipped at -5 s, or current OR onset after a supplied onset. No motion or instance association.",
        score="Pooled pixel counts. Hold TP on (5,20] s, late FP on (40,50.64] s, recovery FP on (50.64,55.6] s.",
        support={"hold_car": 1350000, "late_noncar": 298379, "recovery_noncar": 446400},
        branches={},
    )
    for branch in ("z", "h_keep"):
        key = MODEL + "_" + branch
        masks = frames(data[key], len(clock))
        for group, indices in ranges.items():
            ref = roi["groups"][group]["metrics"][key]
            gt, tp, fp = counts(target, masks, indices)
            if (gt, tp, tp + fp) != (ref["car_gt_pixels"], ref["car_tp_pixels"], ref["car_predicted_pixels"]):
                raise ValueError(f"Archive mismatch at {key} / {group}")
        entry = dict(onset_car=masks[start].bit_count(),
                     onset_tp=(masks[start] & target[start]).bit_count(), policies={})
        result["branches"][branch] = entry
        for seconds in (0, 1, 5, 10, 20, None):
            if seconds is None:
                name = "onset_union"
                pred = [m if i <= start else m | masks[start] for i, m in enumerate(masks)]
            else:
                name = f"last_{seconds}s"
                pred = [reduce(operator.or_, masks[max(0, i - 25 * seconds):i + 1])
                        for i in range(len(clock))]
            pos, tp, _ = counts(target, pred, hold)
            late_pos, _, late_fp = counts(target, pred, late)
            rec_pos, _, rec_fp = counts(target, pred, recovery)
            support = dict(hold_car=pos, late_noncar=len(late) * SIZE - late_pos,
                           recovery_noncar=len(recovery) * SIZE - rec_pos)
            if support != result["support"]:
                raise ValueError("Unexpected class support")
            entry["policies"][name] = dict(hold_tp=tp, late_fp=late_fp, recovery_fp=rec_fp)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop_directory", type=Path)
    print(json.dumps(analyze(parser.parse_args().crop_directory), indent=2, ensure_ascii=False))
