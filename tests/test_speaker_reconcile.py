import unittest
import numpy as np

from secretary.speaker_reconcile import reconcile_chunked_turns


class FakeInference:
    def __init__(self, mapping):
        self.mapping = mapping  # key by rounded start offset seconds -> vector
    def __call__(self, inp):
        # inp dict with waveform,sample_rate
        # infer key by waveform mean marker encoded in first sample for tests
        wf = inp["waveform"].numpy().reshape(-1)
        key = int(round(float(wf[0])))
        return self.mapping[key]


class SpeakerReconcileTests(unittest.TestCase):
    def test_same_speaker_across_windows_gets_same_label(self):
        sr = 16000
        # encode marker in first sample: 1->speaker A, 2->speaker B
        a1 = np.zeros(sr*2, dtype=np.float32); a1[0]=1.0
        b1 = np.zeros(sr*2, dtype=np.float32); b1[0]=2.0
        a2 = np.zeros(sr*2, dtype=np.float32); a2[0]=1.0
        audio = np.concatenate([a1,b1,a2])
        turns_by_window = [
            (0.0, [(0.0,2.0,'A'), (2.0,4.0,'B')]),
            (4.0, [(0.0,2.0,'A2')]),
        ]
        embA = np.array([1.0,0.0,0.0], dtype=np.float32)
        embB = np.array([0.0,1.0,0.0], dtype=np.float32)
        inf = FakeInference({1: embA, 2: embB})
        out = reconcile_chunked_turns(audio, turns_by_window, inf, sr=sr, min_turn_sec=1.0, min_total_sec=1.0, sim_threshold=0.9)
        labels = [lbl for _,_,lbl in out]
        self.assertEqual(labels[0], labels[2])
        self.assertNotEqual(labels[0], labels[1])

    def test_two_speakers_in_same_window_not_merged(self):
        sr = 16000
        a = np.zeros(sr*2, dtype=np.float32); a[0]=1.0
        b = np.zeros(sr*2, dtype=np.float32); b[0]=2.0
        audio = np.concatenate([a,b])
        turns_by_window = [(0.0, [(0.0,2.0,'A'), (0.0,2.0,'B')])]
        inf = FakeInference({1: np.array([1.0,0.01,0.0], dtype=np.float32), 2: np.array([0.99,0.0,0.0], dtype=np.float32)})
        out = reconcile_chunked_turns(audio, turns_by_window, inf, sr=sr, min_turn_sec=1.0, min_total_sec=1.0, sim_threshold=0.9)
        labels = {lbl for _,_,lbl in out}
        self.assertEqual(len(labels), 2)
