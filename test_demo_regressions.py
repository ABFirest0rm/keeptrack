import unittest
from types import SimpleNamespace
import numpy as np
import torch
from face_rec_fn import recognize_faces
from tracker_fn import track
from match_fbbox_to_tbbox_fn import match_fbbox_to_tbbox
from demo_tracking import TrackHistory
from demo_poi import IdentityMemory

class Regressions(unittest.TestCase):
    def test_rejected_face_does_not_shift_boxes(self):
        faces=[SimpleNamespace(bbox=np.array([0,0,5,5]),normed_embedding=np.array([-1.,0.])),
               SimpleNamespace(bbox=np.array([20,20,25,25]),normed_embedding=np.array([1.,0.]))]
        model=SimpleNamespace(get=lambda frame:faces)
        boxes,names,scores=recognize_faces(model,None,torch.tensor([[1.,0.]]),np.array(['target']),conf=.5)
        np.testing.assert_array_equal(boxes[0,:4],[20,20,25,25]); self.assertEqual(names.tolist(),['target'])
    def test_duplicate_templates_select_best_face_for_identity(self):
        faces=[SimpleNamespace(bbox=np.array([0,0,5,5]),normed_embedding=np.array([.8,.6])),
               SimpleNamespace(bbox=np.array([20,20,25,25]),normed_embedding=np.array([1.,0.]))]
        boxes,names,_=recognize_faces(SimpleNamespace(get=lambda _:faces),None,torch.tensor([[1.,0.],[1.,0.]]),np.array(['target','target']),conf=.5)
        self.assertEqual(len(names),1); self.assertEqual(boxes[0,0],20)
    def test_empty_detection_advances_tracker_and_converts_color(self):
        calls=[]
        tracker=SimpleNamespace(update=lambda d,f:(calls.append((d,f)) or np.empty((0,8))))
        track(tracker,np.empty((0,6)),np.array([[[10,20,30]]],np.uint8))
        self.assertEqual(len(calls),1); self.assertEqual(calls[0][1][0,0].tolist(),[30,20,10])
    def test_face_associates_only_to_containing_track(self):
        face=np.array([[10,10,20,20,-1]],np.float32)
        tracks=np.array([[0,0,30,80,7,1,0,0],[40,0,70,80,8,1,0,0]],np.float32)
        *_,matches=match_fbbox_to_tbbox(face,tracks,np.array(['target']),np.array([.9]))
        self.assertEqual(set(matches),{7})
    def test_identity_requires_confirmation_and_clears_conflict(self):
        m=IdentityMemory(2); a={1:{'name':'a','conf':.8}}
        m.observe(a,1); self.assertFalse(m.known)
        m.observe(a,6); self.assertEqual(m.known[1]['name'],'a')
        m.observe({1:{'name':'b','conf':.9}},11); self.assertNotIn(1,m.known)
    def test_face_identity_recovers_on_new_track(self):
        m=IdentityMemory(2)
        for frame in [1,6]: m.observe({10:{'name':'target','conf':.8}},frame)
        for frame in [100,105]: m.observe({99:{'name':'target','conf':.85}},frame)
        self.assertEqual(m.known[99]['name'],'target')
        self.assertNotIn(10,m.known)
        self.assertEqual(m.events[-1]['event'],'face_reidentified')
        self.assertEqual(m.events[-1]['previous_track_id'],10)

    def test_confirm_names_needs_agreement_to_set_and_replace(self):
        from display_helper_functions import confirm_face_matches
        mem,cand={},{}
        see=lambda tid,name,conf=.6: confirm_face_matches(mem,cand,{tid:{'name':name,'conf':conf,'last_seen':0}},now=1.0)
        self.assertFalse(see(33,'a')); self.assertFalse(mem)
        self.assertTrue(see(33,'a')); self.assertEqual(mem[33]['name'],'a')
        see(33,'b',.9); see(33,'b',.9); see(33,'a'); see(33,'b',.9)  # agreement breaks the streak
        self.assertEqual(mem[33]['name'],'a')
        see(33,'b'); self.assertTrue(see(33,'b')); self.assertEqual(mem[33]['name'],'b')
        see(34,'b'); see(34,'b'); self.assertEqual(set(mem),{33,34})  # many tracks per name kept
        see(34,'b',.4); self.assertEqual(mem[34]['conf'],.6)  # weaker agreement keeps the best score

    def test_gap_counts_missing_frames_not_endpoints(self):
        h=TrackHistory(25,3); row=np.array([[0,0,20,40,1,1,0,0]],np.float32)
        h.update(row,1); h.update(row,6)
        self.assertEqual(h.events[0]['missing_frames'],4)

if __name__=='__main__': unittest.main()
