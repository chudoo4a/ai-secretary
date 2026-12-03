import unittest
from unittest import mock

from secretary import config, pipeline


class GigaAMBackendTests(unittest.TestCase):
    def test_normalize_gigaam_string(self):
        segs = pipeline._normalize_gigaam_result("привет мир", 10.0)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]["text"], "привет мир")
        self.assertEqual(segs[0]["start"], 10.0)

    def test_normalize_gigaam_v4_dict(self):
        res = {"e2e": {"text": "ok", "segments": [{"start": 0.0, "end": 1.0, "text": "ok"}]}}
        segs = pipeline._normalize_gigaam_result(res, 5.0)
        self.assertEqual(segs[0]["start"], 5.0)
        self.assertEqual(segs[0]["text"], "ok")

    def test_transcribe_audio_uses_gigaam_backend(self):
        cfg = dict(config.DEFAULTS)
        cfg["asr_backend"] = "gigaam"
        with mock.patch.object(pipeline, "_transcribe_gigaam", return_value=([{"start":0.0,"end":1.0,"text":"x","speaker":""}], "ru", "cpu")) as m:
            segs, lang, dev = pipeline.transcribe_audio(cfg, b"audio", force_cpu=True)
        m.assert_called_once()
        self.assertEqual(dev, "cpu")
        self.assertEqual(segs[0]["text"], "x")

    def test_transcribe_audio_fallbacks_to_whisper_on_gigaam_error(self):
        cfg = dict(config.DEFAULTS)
        cfg["asr_backend"] = "gigaam"
        with mock.patch.object(pipeline, "_transcribe_gigaam", side_effect=RuntimeError("boom")), \
             mock.patch.object(pipeline, "_run_whisper", return_value=([{"start":0.0,"end":1.0,"text":"w","speaker":""}], "ru", "cpu")) as w:
            segs, lang, dev = pipeline.transcribe_audio(cfg, b"audio", force_cpu=True)
        w.assert_called_once()
        self.assertEqual(segs[0]["text"], "w")

    def test_config_accepts_asr_backend(self):
        cfg = dict(config.DEFAULTS)
        cfg["asr_backend"] = "gigaam"
        cfg["gigaam_model"] = "v3_e2e_rnnt"
        out = config.validate_config(cfg)
        self.assertEqual(out["asr_backend"], "gigaam")


if __name__ == "__main__":
    unittest.main()
