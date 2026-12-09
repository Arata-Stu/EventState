"""Portable scene/car-class pixel metrics; these do not identify or track objects."""

CLASS_NAMES = ("background", "building", "fence", "person", "pole", "road", "sidewalk",
               "vegetation", "car", "wall", "traffic_sign")
NUM_CLASSES, CAR_CLASS, ROAD_CLASS, IGNORE_INDEX = 11, 8, 5, 255


def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def validate_confusion(confusion):
    if not isinstance(confusion, (list, tuple)) or len(confusion) != NUM_CLASSES:
        raise ValueError("Expected an 11x11 confusion matrix: rows GT, columns prediction")
    if any(not isinstance(row, (list, tuple)) or len(row) != NUM_CLASSES for row in confusion):
        raise ValueError("Expected an 11x11 confusion matrix")
    return [[_count(value, "Confusion cell") for value in row] for row in confusion]


def metrics_from_confusion(confusion):
    """Sum-count metrics, never an average of per-frame IoUs; zero denominators are NA."""
    matrix = validate_confusion(confusion)
    gt = [sum(row) for row in matrix]
    predicted = [sum(row[c] for row in matrix) for c in range(NUM_CLASSES)]
    union = [gt[c]+predicted[c]-matrix[c][c] for c in range(NUM_CLASSES)]
    iou = [matrix[c][c]/union[c] if union[c] else None for c in range(NUM_CLASSES)]
    present = [value for value in iou if value is not None]
    pixels = sum(gt)
    car_gt = gt[CAR_CLASS]
    return dict(aggregation="sum_confusion_then_ratio", mIoU=sum(present)/len(present) if present else None,
        pixel_accuracy=sum(matrix[c][c] for c in range(NUM_CLASSES))/pixels if pixels else None,
        class_IoU=iou, car_IoU=iou[CAR_CLASS],
        car_recall=matrix[CAR_CLASS][CAR_CLASS]/car_gt if car_gt else None,
        car_to_road_fraction=matrix[CAR_CLASS][ROAD_CLASS]/car_gt if car_gt else None,
        evaluated_pixels=pixels, supports=dict(gt=gt, predicted=predicted, union=union,
            car_gt=car_gt, car_predicted=predicted[CAR_CLASS], car_union=union[CAR_CLASS],
            car_true_positive=matrix[CAR_CLASS][CAR_CLASS], car_to_road=matrix[CAR_CLASS][ROAD_CLASS]),
        confusion=matrix)


def validate_roi(roi, width, height):
    """A fixed half-open image rectangle, without object correspondence or tracking."""
    if (not isinstance(roi, (list, tuple)) or len(roi) != 4 or any(type(v) is not int for v in roi)
            or not 0 <= roi[0] < roi[2] <= width or not 0 <= roi[1] < roi[3] <= height):
        raise ValueError("ROI must satisfy 0<=x0<x1<=width and 0<=y0<y1<=height")
    return tuple(roi)


class EpisodeMetrics:
    """Accumulate native frames by physical window end and one-second elapsed bins."""

    def __init__(self, prediction_keys, scene):
        self.keys = tuple(prediction_keys)
        if not self.keys or len(set(self.keys)) != len(self.keys) or any(not isinstance(k, str) or not k for k in self.keys):
            raise ValueError("Expected distinct prediction keys")
        self.scene = scene
        self.timestamps = tuple(scene["timestamps_us"])
        if not self.timestamps or any(type(v) is not int for v in self.timestamps) or any(
                b <= a for a,b in zip(self.timestamps,self.timestamps[1:])):
            raise ValueError("Scene timestamps must be nonempty and strictly increasing")
        self.onset, self.low_end = scene["q1_start_us"], scene["q1_end_us"]
        if type(self.onset) is not int or type(self.low_end) is not int or self.low_end <= self.onset:
            raise ValueError("Expected a positive physical Q1 interval")
        self.conditions = tuple(key[:-len("_h_keep")] for key in self.keys if key.endswith("_h_keep"))
        if any(condition+"_h_onset_reset" not in self.keys for condition in self.conditions):
            raise ValueError("Every keep prediction needs its matched same-head onset-reset prediction")
        self.position, self.previous_timestamp = 0, None
        self.groups = {"all": self._empty(), "prefix": self._empty(), "q1": self._empty(), "recovery": self._empty()}
        self.bins = {}
        count = (self.low_end-self.onset+999_999)//1_000_000
        for number in range(count):
            self.bins[number] = self._empty()

    def _empty(self):
        return dict(frames=0, gt_available_frames=0, evaluated_frames=0,
            confusion={key:[[0]*NUM_CLASSES for _ in range(NUM_CLASSES)] for key in self.keys},
            disagreements={condition:dict(different_pixels=0,total_pixels=0,evaluated_frames=0)
                           for condition in self.conditions})

    def update(self, timestamp_us, window_start_us, *, confusions, disagreements, valid_pixels,
               gt_available=True, disagreement_pixels=None):
        if (self.position >= len(self.timestamps) or timestamp_us != self.timestamps[self.position]
                or type(timestamp_us) is not int or type(window_start_us) is not int
                or window_start_us >= timestamp_us
                or self.previous_timestamp is not None and window_start_us != self.previous_timestamp):
            raise ValueError("Metrics require every contiguous native scene input in timestamp order")
        valid_pixels = _count(valid_pixels, "Valid pixels")
        if type(gt_available) is not bool or not gt_available and valid_pixels:
            raise ValueError("Missing GT must have zero valid target pixels")
        if not isinstance(confusions, dict) or set(confusions) not in (set(self.keys), set()):
            raise ValueError("Confusion predictions differ from the requested readouts")
        if gt_available and set(confusions) != set(self.keys):
            raise ValueError("Available GT requires every prediction confusion")
        matrices = {key:validate_confusion(confusions[key]) if key in confusions else [[0]*NUM_CLASSES for _ in range(NUM_CLASSES)]
                    for key in self.keys}
        if any(sum(map(sum, matrix)) != valid_pixels for matrix in matrices.values()):
            raise ValueError("Every confusion must use the same valid 11-class target support")
        if not isinstance(disagreements, dict) or set(disagreements)-set(self.conditions):
            raise ValueError("Disagreement must name matched keep/reset conditions")
        denominator = valid_pixels if disagreement_pixels is None else _count(disagreement_pixels, "Disagreement pixels")
        for value in disagreements.values():
            if _count(value, "Disagreement") > denominator:
                raise ValueError("Disagreement count exceeds its pixel support")
        elapsed = timestamp_us-self.onset
        phase = "prefix" if elapsed <= 0 else "q1" if timestamp_us <= self.low_end else "recovery"
        groups = [self.groups["all"], self.groups[phase]]
        number = None
        if phase == "q1":
            number = (elapsed-1)//1_000_000
            groups.append(self.bins[number])
        for group in groups:
            group["frames"] += 1
            group["gt_available_frames"] += int(gt_available)
            group["evaluated_frames"] += int(valid_pixels > 0)
            for key, matrix in matrices.items():
                for r in range(NUM_CLASSES):
                    for c in range(NUM_CLASSES):
                        group["confusion"][key][r][c] += matrix[r][c]
            for condition, count in disagreements.items():
                value = group["disagreements"][condition]
                value["different_pixels"] += count
                value["total_pixels"] += denominator
                value["evaluated_frames"] += int(denominator > 0)
        self.position += 1
        self.previous_timestamp = timestamp_us
        return dict(timestamp_us=timestamp_us, elapsed_since_onset_s=elapsed/1_000_000,
                    phase=phase, q1_elapsed_bin=number,
                    metrics={key:metrics_from_confusion(matrix) for key,matrix in matrices.items()})

    def _summarize_group(self, group):
        result = {key:group[key] for key in ("frames", "gt_available_frames", "evaluated_frames")}
        result["gt_missing_frames"] = group["frames"]-group["gt_available_frames"]
        result["metrics"] = {key:metrics_from_confusion(matrix) for key,matrix in group["confusion"].items()}
        result["keep_onset_reset_disagreement"] = {condition:dict(value,
            fraction=value["different_pixels"]/value["total_pixels"] if value["total_pixels"] else None)
            for condition,value in group["disagreements"].items()}
        return result

    def summary(self, *, require_complete=True):
        if require_complete and self.position != len(self.timestamps):
            raise ValueError("Refusing a complete metric summary before every scene input is evaluated")
        return dict(format_version=1, status="complete" if self.position==len(self.timestamps) else "partial",
            scope="scene/car-class pixels; fixed ROI when supplied; no instance tracking or same-object retention measurement",
            units="fractions; None means unavailable/zero denominator", class_names=list(CLASS_NAMES),
            car_class=CAR_CLASS, road_class=ROAD_CLASS, ignore_index=IGNORE_INDEX,
            confusion_orientation="rows=ground_truth, columns=prediction",
            aggregation="sum per-frame confusion counts, then compute ratios; never mean frame IoU",
            timestamp_convention="input window (window_start_us,timestamp_us]; native timestamps preserved",
            elapsed_bin_convention="prefix timestamp<=Q1 onset; Q1 onset<timestamp<=Q1 end; bins (k,k+1] seconds from onset; recovery timestamp>Q1 end",
            disagreement_support="valid target pixels by default; explicit disagreement_pixels overrides its denominator",
            q1_start_us=self.onset, q1_end_us=self.low_end, expected_frames=len(self.timestamps),
            processed_frames=self.position, groups={key:self._summarize_group(value) for key,value in self.groups.items()},
            elapsed_bins=[dict(bin=number,start_s=float(number),end_s=min(number+1,(self.low_end-self.onset)/1_000_000),
                interval="(start_s,end_s]",**self._summarize_group(group)) for number,group in self.bins.items()])


__all__ = ["CLASS_NAMES", "NUM_CLASSES", "CAR_CLASS", "ROAD_CLASS", "IGNORE_INDEX",
           "validate_confusion", "metrics_from_confusion", "validate_roi", "EpisodeMetrics"]
