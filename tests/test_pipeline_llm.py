from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
import requests

from secretary import llm, pipeline
from secretary.config import DEFAULTS


class PipelineLlmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.config = dict(DEFAULTS)
        self.config.update(
            {
                "watch_dir": str(root / "inbox"),
                "library_dir": str(root / "library"),
                "reports_dir": str(root / "reports"),
                "models_dir": str(root / "models"),
                "db_path": str(root / "secretary.db"),
                "hf_token": "token",
                "ollama_url": "http://127.0.0.1:11434",
                "llm_model": "qwen2.5-coder:7b",
            }
        )
        for key in ("watch_dir", "library_dir", "reports_dir", "models_dir"):
            Path(self.config[key]).mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _write_wav(self, seconds: float = 0.5, sr: int = 16000) -> Path:
        path = Path(self.temp.name) / "sample.wav"
        t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
        audio = (np.sin(2 * np.pi * 440 * t) * 12000).astype(np.int16)
        with wave.open(str(path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sr)
            f.writeframes(audio.tobytes())
        return path

    def test_decode_audio_wav(self) -> None:
        path = self._write_wav()
        audio = pipeline.decode_audio(path)
        self.assertEqual(audio.dtype, np.float32)
        self.assertGreater(len(audio), 1000)
        self.assertLessEqual(float(np.max(np.abs(audio))), 1.0)

    def test_load_whisper_model_cpu_downgrades_int8_float16(self) -> None:
        with mock.patch("faster_whisper.WhisperModel") as wm:
            wm.return_value = mock.sentinel.model
            model = pipeline._load_whisper_model(self.config, "cpu", "int8_float16")
        self.assertIs(model, mock.sentinel.model)
        self.assertEqual(wm.call_args.kwargs["compute_type"], "int8")

    def test_load_whisper_model_falls_back_on_unsupported_compute_type(self) -> None:
        err = ValueError(
            "Requested int8 compute type, but the target device or backend "
            "do not support efficient int8 computation."
        )
        with mock.patch("faster_whisper.WhisperModel", side_effect=[err, mock.sentinel.model]) as wm:
            model = pipeline._load_whisper_model(self.config, "cpu", "int8")
        self.assertIs(model, mock.sentinel.model)
        self.assertEqual(wm.call_args_list[0].kwargs["compute_type"], "int8")
        self.assertEqual(wm.call_args_list[1].kwargs["compute_type"], "float32")

    def test_load_whisper_model_reraises_unrelated_value_error(self) -> None:
        with mock.patch("faster_whisper.WhisperModel", side_effect=ValueError("bad model")):
            with self.assertRaises(ValueError):
                pipeline._load_whisper_model(self.config, "cpu", "int8")

    def test_assign_speakers_and_build_chunks(self) -> None:
        segments = [
            {"start": 0.0, "end": 1.0, "speaker": "", "text": "Привет"},
            {"start": 1.0, "end": 2.0, "speaker": "", "text": "Как дела"},
            {"start": 120.5, "end": 121.0, "speaker": "", "text": "Новый блок"},
        ]
        turns = [(0.0, 1.2, "SPEAKER_00"), (1.2, 2.5, "SPEAKER_01"), (120.0, 122.0, "SPEAKER_01")]
        pipeline.assign_speakers(segments, turns)
        self.assertEqual(segments[0]["speaker"], "Спикер 1")
        self.assertEqual(segments[1]["speaker"], "Спикер 2")
        chunks = pipeline.build_chunks(segments, max_chars=100)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[-1]["text"], "Новый блок")

    def test_diarize_env_restore_and_no_token(self) -> None:
        old = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.device = lambda x: x
        annotation = mock.MagicMock()
        annotation.speaker_diarization = annotation
        annotation.itertracks = mock.Mock(return_value=[
            (types.SimpleNamespace(start=0.0, end=1.0), None, "SPEAKER_00")
        ])
        fake_pipeline_inst = mock.MagicMock()
        fake_pipeline_inst.return_value = annotation
        fake_pipeline_inst.to.return_value = fake_pipeline_inst
        fake_pipeline_cls = types.SimpleNamespace(from_pretrained=mock.Mock(return_value=fake_pipeline_inst))
        fake_pyannote = types.ModuleType("pyannote")
        fake_pyannote_audio = types.ModuleType("pyannote.audio")
        fake_pyannote_audio.Pipeline = fake_pipeline_cls
        try:
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "OLD"
            with mock.patch.dict(sys.modules, {
                "torch": fake_torch,
                "pyannote": fake_pyannote,
                "pyannote.audio": fake_pyannote_audio,
            }):
                turns = pipeline.diarize(self.config, np.zeros(16000, dtype=np.float32))
            self.assertEqual(turns, [(0.0, 1.0, "SPEAKER_00")])
            self.assertEqual(os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"), "OLD")
        finally:
            if old is None:
                os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
            else:
                os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = old

    def test_diarize_requires_token(self) -> None:
        cfg = dict(self.config)
        cfg["hf_token"] = ""
        with self.assertRaises(RuntimeError):
            pipeline.diarize(cfg, np.zeros(1600, dtype=np.float32))

    def test_ollama_chat_success_and_errors(self) -> None:
        ok = mock.Mock()
        ok.status_code = 200
        ok.json.return_value = {"message": {"content": "ответ"}}
        with mock.patch("requests.post", return_value=ok) as post:
            text = llm.ollama_chat(self.config, [{"role": "user", "content": "hi"}])
        self.assertEqual(text, "ответ")
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:11434/api/chat")

        bad = mock.Mock(status_code=500, text="boom")
        with mock.patch("requests.post", return_value=bad):
            with self.assertRaises(llm.OllamaError):
                llm.ollama_chat(self.config, [{"role": "user", "content": "hi"}])

        bad_json = mock.Mock(status_code=200)
        bad_json.json.side_effect = ValueError("bad")
        with mock.patch("requests.post", return_value=bad_json):
            with self.assertRaises(llm.OllamaError):
                llm.ollama_chat(self.config, [{"role": "user", "content": "hi"}])

        with mock.patch("requests.post", side_effect=requests.RequestException("down")):
            with self.assertRaises(llm.OllamaError):
                llm.ollama_chat(self.config, [{"role": "user", "content": "hi"}])

    def test_ollama_chat_limits_gpu_layers(self) -> None:
        """num_gpu в options ограничивает пик VRAM Ollama (см. llm_num_gpu)."""
        ok = mock.Mock()
        ok.status_code = 200
        ok.json.return_value = {"message": {"content": "ok"}}
        with mock.patch("requests.post", return_value=ok) as post:
            llm.ollama_chat(self.config, [{"role": "user", "content": "hi"}])
        options = post.call_args.kwargs["json"]["options"]
        self.assertEqual(options["num_gpu"], 22)

        cfg = dict(self.config)
        cfg["llm_num_gpu"] = 0
        with mock.patch("requests.post", return_value=ok) as post:
            llm.ollama_chat(cfg, [{"role": "user", "content": "hi"}])
        self.assertEqual(post.call_args.kwargs["json"]["options"]["num_gpu"], 0)

        # значение по умолчанию, если ключа нет в конфиге
        cfg = dict(self.config)
        cfg.pop("llm_num_gpu", None)
        with mock.patch("requests.post", return_value=ok) as post:
            llm.ollama_chat(cfg, [{"role": "user", "content": "hi"}])
        self.assertEqual(post.call_args.kwargs["json"]["options"]["num_gpu"], 22)

    def test_ollama_embed_paths(self) -> None:
        cfg = dict(self.config)
        cfg["embedding_model"] = ""
        with self.assertRaises(llm.OllamaError):
            llm.ollama_embed(cfg, "text")
        cfg["embedding_model"] = "embed-model"
        ok = mock.Mock(status_code=200)
        ok.json.return_value = {"embeddings": [[1.0, 2.0]]}
        with mock.patch("requests.post", return_value=ok):
            vec = llm.ollama_embed(cfg, "text")
        self.assertEqual(vec, [1.0, 2.0])

        # fallback to /api/embeddings
        first = mock.Mock(status_code=200)
        first.json.return_value = {}
        second = mock.Mock(status_code=200)
        second.json.return_value = {"embedding": [0.1, 0.2]}
        with mock.patch("requests.post", side_effect=[first, second]) as post:
            vec = llm.ollama_embed(cfg, "text")
        self.assertEqual(vec, [0.1, 0.2])
        self.assertIn("/api/embeddings", post.call_args_list[1].args[0])

    def test_auto_register_unknown_speakers(self) -> None:
        from secretary import db
        db.init_db(self.config)
        audio = np.zeros(16000 * 10, dtype=np.float32)
        turns = [(0.0, 3.0, "A"), (3.2, 6.2, "A"), (6.4, 9.0, "A")]
        label_map = {"A": "Спикер 1"}
        meeting = {"id": 7, "meeting_date": "2026-12-01", "project": "SSO", "title": "Тест"}
        created = pipeline.auto_register_unknown_speakers(self.config, audio, turns, label_map, {}, meeting)
        self.assertEqual(created, 1)
        speakers = db.list_speakers(self.config)
        self.assertEqual(len(speakers), 1)
        self.assertIn("Новый спикер Спикер 1", speakers[0]["full_name"])
        samples = db.list_speaker_samples(self.config, int(speakers[0]["id"]))
        self.assertEqual(len(samples), 1)
        self.assertTrue(Path(samples[0]["file_path"]).exists())
