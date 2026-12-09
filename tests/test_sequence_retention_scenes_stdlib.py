"""Verify archived scenes, manifest binding and physical low-window onset."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from event_state.evaluation.sequence_retention_scenes import SEQUENCES, make_scene, select_scenes


class ScenesTests(unittest.TestCase):
    def setUp(self):
        self.sequence=SEQUENCES[0]
        self.records=[]
        for number in range(125):
            start=2_000_000+number*200_000
            low=40<=number<95
            self.records.append(dict(sequence=self.sequence,previous_timestamp=start,timestamp=start+200_000,
                window_us=200_000,event_rate_hz=1 if low else 5,group="p00_20" if low else "p80_100"))
        self.entry=dict(dataset="m3ed",sequence=self.sequence,frames=125,q1_upper_events_per_s=1,
            episodes=[dict(start_us=10_000_000,end_us=21_000_000,duration_s=11,frames=55,interior=True)],
            clip=dict(from_video_s=2.8,to_video_s=23.8,q1_source_start_us=10_000_000,q1_source_end_us=21_000_000))
        self.selection=dict(source="full_sequence_review_20261118",task="semantic",
            selection=dict(group="p00_20",minimum_continuous_seconds=10),sequences=[self.entry],
            e1_reference=dict(activity_manifest_sha256="a"*64))
        self.identity=dict(manifest_sha256="a"*64,source_contract=dict(dataset="m3ed"),
                           cutpoints=[dict(percentile=20,event_rate_hz=1)])

    def test_physical_onset_reset_and_all_prefix_recovery_frames_are_preserved(self):
        scene=make_scene(self.selection,iter(self.records),self.sequence,activity_identity=self.identity)
        self.assertEqual(scene["q1_start_us"],10_000_000)
        self.assertEqual(scene["reset_input_us"],10_200_000)
        self.assertIn(10_000_000,scene["timestamps_us"])
        self.assertEqual(scene["timestamps_us"],list(range(5_000_000,26_000_000,200_000)))
        self.assertEqual(scene["warmup_frames_before_start"],14)
        self.assertEqual(scene["window_start_us"][0],4_800_000)
        self.assertEqual(scene["terminal_hold_us"],200_000)
        self.assertEqual(scene["activity_manifest_sha256"],"a"*64)
        self.assertAlmostEqual(scene["low_fraction"],11/21)

    def test_manifest_identity_and_cutpoint_must_match_archive(self):
        for mutate in (lambda v:v.update(manifest_sha256="b"*64),
                       lambda v:v["source_contract"].update(dataset="dsec"),
                       lambda v:v["cutpoints"][0].update(event_rate_hz=2)):
            value=deepcopy(self.identity);mutate(value)
            with self.assertRaisesRegex(ValueError,"manifest digest"):
                make_scene(self.selection,self.records,self.sequence,activity_identity=value)

    def test_full_timeline_and_threshold_checks_cover_outside_selected_clip(self):
        with self.assertRaisesRegex(ValueError,"complete native"):
            make_scene(self.selection,self.records[1:],self.sequence)
        for index in (0,120):
            changed=deepcopy(self.records);changed[index]["previous_timestamp"]+=1
            with self.assertRaisesRegex(ValueError,"discontinuous"):
                make_scene(self.selection,changed,self.sequence)
        changed=deepcopy(self.records);changed[0]["group"]="p00_20"
        with self.assertRaisesRegex(ValueError,"threshold"):
            make_scene(self.selection,changed,self.sequence)

    def test_changed_archive_or_episode_length_is_rejected(self):
        for mutate in (lambda v:v["episodes"][0].update(frames=54),
                       lambda v:v["clip"].update(from_video_s=2.6),
                       lambda v:v["clip"].update(q1_source_end_us=21_200_000)):
            selection=deepcopy(self.selection);mutate(selection["sequences"][0])
            with self.assertRaises(ValueError):make_scene(selection,self.records,self.sequence)

    def test_real_archived_bounds_recover_50_64_and_30_04_seconds(self):
        path=Path(__file__).resolve().parents[1]/"docs/evaluation_records/20261125_semantic_low_activity_intervals.json"
        selection=json.loads(path.read_text())
        class Index:
            identity=dict(manifest_sha256=selection["e1_reference"]["activity_manifest_sha256"],
                source_contract=dict(dataset="m3ed"),cutpoints=[dict(percentile=20,event_rate_hz=1549875.0)])
            def __init__(self):
                self.rows={}
                for entry in selection["sequences"]:
                    if entry["dataset"]!="m3ed":continue
                    first=40_000 if "ucity" in entry["sequence"] else 120_000
                    for i in range(entry["frames"]):
                        stamp=first+i*40_000
                        low=any(stamp>e["start_us"] and stamp<=e["end_us"] for e in entry["episodes"])
                        self.rows[entry["sequence"],stamp]=dict(sequence=entry["sequence"],timestamp=stamp,
                            previous_timestamp=stamp-40_000,window_us=40_000,
                            event_rate_hz=1 if low else 2_000_000,group="p00_20" if low else "p80_100")
            def timestamps(self,sequence):return sorted(t for s,t in self.rows if s==sequence)
            def lookup(self,sequence,timestamp):return self.rows[sequence,timestamp]
        scenes=select_scenes(selection,Index())
        self.assertEqual([s["q1_duration_us"]/1_000_000 for s in scenes],[50.64,30.04])
        self.assertEqual([s["reset_input_us"]-s["q1_start_us"] for s in scenes],[40_000,40_000])
        self.assertEqual([s["frames"] for s in scenes],[1516,1001])


if __name__=="__main__":unittest.main()
