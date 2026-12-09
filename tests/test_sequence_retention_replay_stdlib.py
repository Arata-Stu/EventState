"""Paired two-model replay without importing tensor or media dependencies."""
import copy
import unittest

from event_state.evaluation.sequence_retention_replay import replay_multiple


class CountingBackend:
    def __init__(self,scale):
        self.scale=scale
        self.model,self.heads,self.targets=object(),object(),object()
        self.calls=[]
        self.reset()

    def reset(self):
        self.state=0
        self._index=0

    def fork_without_history(self):
        branch=copy.copy(self)
        branch.state=0
        return branch

    def step(self,frame,predict=True):
        if frame['frame_index']!=self._index+1:raise AssertionError('Lost a native input')
        self._index=frame['frame_index']
        self.state+=frame['event_count']*self.scale
        self.calls.append((self,self._index,predict))
        if predict:return dict(z=(frame['event_count']*self.scale,),h=(self.state,))


class SequenceRetentionReplayTests(unittest.TestCase):
    def setUp(self):
        self.backends={'T16':CountingBackend(1),'T32':CountingBackend(2)}
        self.scene=dict(sequence='fixture',timestamps_us=[20,30,40,60,70],q1_start_us=30,
                        reset_input_us=40,q1_end_us=60)
        self.frames=[dict(sequence_name='fixture',frame_index=i,timestamp=i*10,
                          previous_timestamp=(i-1)*10,event_count=i) for i in range(1,8)]
        self.records=[dict(sequence='fixture',timestamp=f['timestamp'],previous_timestamp=f['previous_timestamp'],
                           event_count=f['event_count'],window_us=10) for f in self.frames]

    def test_two_models_share_native_clock_and_reset_only_once_after_common_prefix(self):
        rows=list(replay_multiple(self.backends,iter(self.frames),iter(self.records),self.scene))
        self.assertEqual([frame['timestamp'] for frame,_,_ in rows],self.scene['timestamps_us'])
        for condition,scale in [('T16',1),('T32',2)]:
            results=[predictions[condition] for _,_,predictions in rows]
            self.assertEqual([(r['h_keep'][0],r['h_onset_reset'][0]) for r in results],
                             [(3*scale,3*scale),(6*scale,6*scale),(10*scale,4*scale),
                              (21*scale,15*scale),(28*scale,22*scale)])
            self.assertIs(results[0]['h_keep'],results[0]['h_onset_reset'])
            self.assertIs(results[1]['h_keep'],results[1]['h_onset_reset'])
            self.assertEqual([r['z'][0] for r in results],[2*scale,3*scale,4*scale,6*scale,7*scale])
            original=self.backends[condition]
            branches={b for b,_,_ in original.calls if b is not original}
            self.assertEqual(len(branches),1)
            branch=branches.pop()
            self.assertIs(branch.model,original.model);self.assertIs(branch.heads,original.heads)
            self.assertIs(branch.targets,original.targets)
            # Frame5 is not displayed/scored, but both histories must update there.
            self.assertEqual([(i,p) for b,i,p in original.calls if b is branch],
                             [(4,True),(5,False),(6,True),(7,True)])
            self.assertEqual([i for b,i,_ in original.calls if b is original],list(range(1,8)))

    def test_truncated_timelines_wrong_activity_and_missing_display_are_errors(self):
        for frames,records in [(self.frames[:-1],self.records),(self.frames,self.records[:-1])]:
            with self.assertRaisesRegex(ValueError,'ended before'):
                list(replay_multiple(self.backends,frames,records,self.scene))
        rows=copy.deepcopy(self.records);rows[0]['event_count']+=1
        with self.assertRaisesRegex(ValueError,'activity window differ'):
            list(replay_multiple(self.backends,self.frames,rows,self.scene))
        with self.assertRaisesRegex(ValueError,'Missing display timestamp'):
            list(replay_multiple(self.backends,self.frames,self.records,dict(self.scene,timestamps_us=[15,70])))

    def test_reset_boundary_cannot_move_to_another_input_or_start_at_display_clip(self):
        with self.assertRaisesRegex(ValueError,'onset-reset input window'):
            list(replay_multiple(self.backends,self.frames,self.records,dict(self.scene,q1_start_us=20)))
        with self.assertRaisesRegex(ValueError,'activity window differ'):
            list(replay_multiple(self.backends,self.frames[1:],self.records[1:],self.scene))

    def test_missing_prediction_or_empty_backend_cannot_be_silently_omitted(self):
        with self.assertRaisesRegex(ValueError,'nonempty ordered mapping'):
            list(replay_multiple({},self.frames,self.records,self.scene))
        original=self.backends['T16'].step
        def missing(frame,predict=True):
            row=original(frame,predict=predict)
            return {'h':row['h']} if predict else row
        self.backends['T16'].step=missing
        with self.assertRaisesRegex(ValueError,'Missing z/h predictions'):
            list(replay_multiple(self.backends,self.frames,self.records,self.scene))


if __name__=='__main__':unittest.main()
