"""Replay every native input, with one matched history intervention per model."""


def replay_multiple(backends, frames, records, scene):
    """Yield frame/activity/predictions on the display clock after full-sequence burn-in.

    ``backends`` preserves the caller's condition order. Each backend owns its
    weights and target reader; its reset branch shares them and clears only the
    incoming recurrent state once, immediately before the first Q1 input.
    """
    if not isinstance(backends, dict) or not backends:
        raise ValueError("Expected a nonempty ordered mapping of comparison backends")
    sequence = scene["sequence"]
    stamps = scene["timestamps_us"]
    reset_stamp, q1_start = scene["reset_input_us"], scene["q1_start_us"]
    if (not stamps or any(b <= a for a,b in zip(stamps,stamps[1:]))
            or not q1_start < reset_stamp <= stamps[-1]):
        raise ValueError("Invalid display timestamps or onset-reset boundary")
    for backend in backends.values():
        backend.reset()
    branches = None
    display_index, previous_end = 0, None
    for index,(frame,row) in enumerate(zip(frames,records),start=1):
        stamp,previous=frame["timestamp"],frame["previous_timestamp"]
        if (frame["sequence_name"]!=sequence or row["sequence"]!=sequence
                or frame["frame_index"]!=index or stamp<=previous
                or previous_end is not None and previous!=previous_end
                or row["window_us"]!=stamp-previous
                or any(frame[key]!=row[key] for key in ("timestamp","previous_timestamp","event_count"))):
            raise ValueError(f"Prepared input and activity window differ at {sequence} frame {index}")
        previous_end=stamp
        if branches is None and stamp>=reset_stamp:
            if stamp!=reset_stamp or previous!=q1_start:
                raise ValueError(f"Missing onset-reset input window ({q1_start}, {reset_stamp}] for {sequence}")
            branches={condition:backend.fork_without_history() for condition,backend in backends.items()}
        next_display=stamps[display_index]
        if stamp>next_display:
            raise ValueError(f"Missing display timestamp {next_display} for {sequence}")
        display=stamp==next_display
        predictions={}
        for condition,backend in backends.items():
            kept=backend.step(frame,predict=display)
            reset=kept if branches is None else branches[condition].step(frame,predict=display)
            if display:
                if (not isinstance(kept,dict) or set(kept)!={"z","h"}
                        or not isinstance(reset,dict) or set(reset)!={"z","h"}
                        or any(value is None for value in (*kept.values(),*reset.values()))):
                    raise ValueError(f"Missing z/h predictions at {condition}/{stamp}")
                predictions[condition]=dict(z=kept["z"],h_keep=kept["h"],h_onset_reset=reset["h"])
        if display:
            yield frame,row,predictions
            display_index+=1
            if display_index==len(stamps):
                return
    raise ValueError(f"Prepared inputs or activity records ended before {sequence}/{stamps[display_index]}")


__all__=["replay_multiple"]
