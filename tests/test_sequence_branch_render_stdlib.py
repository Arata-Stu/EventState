"""Portable native replay checks; numerical and media fixtures run on the server."""
import copy
import unittest

from tools import render_sequence_branch_episode as renderer


def inputs():
    rows = [dict(sequence="fixture", timestamp=n*40000, previous_timestamp=(n-1)*40000,
        event_count=n, window_us=40000) for n in range(1, 7)]
    frames = [dict(sequence_name="fixture", frame_index=n, timestamp=r["timestamp"],
        previous_timestamp=r["previous_timestamp"], event_count=n) for n,r in enumerate(rows,1)]
    scene = dict(sequence="fixture", timestamps_us=[120000,160000,200000],
                 q1_start_us=120000,reset_input_us=160000)
    return frames,rows,scene


class Backend:
    def __init__(self):
        self.forks=[]
        self.reset()
    def reset(self):
        self.seen=[];self.state=0
    def fork_without_history(self):
        branch=copy.copy(self);branch.state=0;branch.seen=[]
        self.forks.append(branch)
        return branch
    def step(self,frame,predict=True):
        self.seen.append((frame["frame_index"],predict))
        self.state+=frame["event_count"]
        return dict(state=self.state) if predict else None


class ReplayTests(unittest.TestCase):
    def test_full_prefix_and_single_onset_fork_are_not_every_window_reset(self):
        frames,rows,scene=inputs();backend=Backend()
        result=list(renderer.replay_attributions({"a":backend},frames,rows,scene))
        self.assertEqual([f["timestamp"] for f,_,_ in result],scene["timestamps_us"])
        self.assertEqual(backend.seen,[(1,False),(2,False),(3,True),(4,True),(5,True)])
        self.assertEqual(len(backend.forks),1)
        self.assertEqual(backend.forks[0].seen,[(4,True),(5,True)])
        self.assertEqual(result[0][2]["a"],{"keep":{"state":6},"onset_reset":{"state":6}})
        self.assertEqual(result[1][2]["a"],{"keep":{"state":10},"onset_reset":{"state":4}})
        self.assertEqual(result[2][2]["a"],{"keep":{"state":15},"onset_reset":{"state":9}})

    def test_bad_input_clock_missing_display_and_early_end_are_rejected(self):
        for mode in ("different_count","missing_display","early_end","missing_reset"):
            frames,rows,scene=inputs()
            if mode=="different_count":frames[1]["event_count"]+=1
            elif mode=="missing_display":scene["timestamps_us"][0]=100000
            elif mode=="early_end":frames=frames[:4]
            else:scene["reset_input_us"]=180000
            with self.subTest(mode=mode),self.assertRaises(ValueError):
                list(renderer.replay_attributions({"a":Backend()},frames,rows,scene))

    def test_worker_parser_and_signed_schema_are_portable(self):
        args=renderer.parser().parse_args(["--plan","plan.json","--episode","fixture","--output","out"])
        self.assertEqual(args.device,"cuda")
        columns=renderer.csv_columns(("reconstruction_matches_actual",))
        self.assertEqual(len(columns),len(set(columns)))
        self.assertIn("E1_b12_skip_seq16_keep_gt_car_z_mean",columns)
        self.assertIn("E1_b12_skip_seq32_onset_reset_roi_car_support",columns)
        self.assertIn("E1_b12_skip_seq32_onset_reset_validation_reconstruction_matches_actual",columns)


if __name__=="__main__":unittest.main()
