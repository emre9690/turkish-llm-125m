from dataclasses import asdict
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch


class StaticPublishTest(unittest.TestCase):
    def test_space_pins_uploaded_model_revision(self):
        from hf.publish_static import publish_static

        api = Mock()
        api.model_info.return_value.private = False
        api.model_info.return_value.gated = False
        api.space_info.return_value.private = False
        api.space_info.return_value.sdk = "static"
        revision = "a" * 40

        def upload(**kwargs):
            if kwargs.get("repo_type") == "space":
                html = (kwargs["folder_path"] / "index.html").read_text(encoding="utf-8")
                self.assertIn(f'const modelRevision = "{revision}";', html)
                self.assertIn('const modelId = "test/model";', html)
                self.assertEqual(html.count("revision: modelRevision"), 2)
                return None
            self.assertEqual(kwargs["repo_id"], "test/model")
            self.assertEqual(kwargs["path_in_repo"], "onnx")
            return Mock(oid=revision)

        api.upload_folder.side_effect = upload
        self.assertEqual(publish_static(api, Path("model"), "test/model", "test/demo"), revision)
        self.assertEqual(api.upload_folder.call_count, 2)


@unittest.skipUnless(
    find_spec("transformers") and find_spec("gradio"),
    "install hf/space/requirements.txt to test the Hugging Face export",
)
class HuggingFaceTest(unittest.TestCase):
    def test_legacy_gradio_publish_uses_distinct_space(self):
        from hf.publish import publish

        model_repo = "test/turkish-llm-125m"
        with patch("hf.publish.HfApi") as api_type:
            api = api_type.return_value
            api.model_info.return_value.private = False
            api.model_info.return_value.gated = False
            api.space_info.return_value.private = False
            api.space_info.return_value.sdk = "gradio"
            publish(Path("model"), model_repo, None, "test-token")
            api.create_repo.assert_called_with(
                f"{model_repo}-gradio", repo_type="space", space_sdk="gradio",
                private=False, exist_ok=True,
            )

            api.upload_folder.reset_mock()
            api.space_info.return_value.sdk = "static"
            with self.assertRaisesRegex(ValueError, "public Gradio Space"):
                publish(Path("model"), model_repo, f"{model_repo}-demo", "test-token")
            api.upload_folder.assert_not_called()

    @unittest.skipUnless(find_spec("onnxruntime"), "install optimum-onnx[onnxruntime]")
    def test_browser_export_supports_cached_generation(self):
        import numpy as np
        from onnxruntime import InferenceSession, SessionOptions
        from transformers import GPT2Config, GPT2LMHeadModel

        from hf.export_onnx import export_onnx

        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            config = GPT2Config(vocab_size=64, n_positions=16, n_embd=16,
                                n_head=2, n_layer=1, eos_token_id=0, pad_token_id=0)
            GPT2LMHeadModel(config).save_pretrained(model_dir)
            artifacts = export_onnx(model_dir)
            self.assertEqual({path.name for path in artifacts.iterdir()},
                             {"model.onnx", "model_quantized.onnx"})
            options = SessionOptions()
            options.intra_op_num_threads = 1
            decoder = InferenceSession(str(artifacts / "model_quantized.onnx"),
                                       sess_options=options, providers=["CPUExecutionProvider"])
            cache = np.zeros((1, 2, 0, 8), dtype=np.float32)
            logits, key, value = decoder.run(None, {
                "input_ids": np.array([[2, 3]], dtype=np.int64),
                "attention_mask": np.ones((1, 2), dtype=np.int64),
                "position_ids": np.array([[0, 1]], dtype=np.int64),
                "past_key_values.0.key": cache, "past_key_values.0.value": cache,
            })
            self.assertEqual(logits.shape, (1, 2, 64))
            logits, key, value = decoder.run(None, {
                "input_ids": np.array([[4]], dtype=np.int64),
                "attention_mask": np.ones((1, 3), dtype=np.int64),
                "position_ids": np.array([[2]], dtype=np.int64),
                "past_key_values.0.key": key, "past_key_values.0.value": value,
            })
            self.assertEqual(logits.shape, (1, 1, 64))
            self.assertTrue(np.isfinite(logits).all())
            self.assertEqual(key.shape, (1, 2, 3, 8))

    def test_export_and_generate_on_cpu(self):
        import gradio as gr
        from tokenizers import Tokenizer, models, pre_tokenizers
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from corpus import EOS, UNK
        from hf.publish import export_model
        from hf.space.app import continue_text, load_model
        from model import GPT, GPTConfig

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, tokenizer_path, output = (
                root / "model.pt", root / "tokenizer.json", root / "model",
            )
            vocab = {EOS: 0, UNK: 1, "İstanbul": 2, "güzel": 3, "bir": 4, "sabah": 5}
            tokenizer = Tokenizer(models.WordLevel(vocab, unk_token=UNK))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer.save(str(tokenizer_path))
            cfg = GPTConfig(vocab_size=len(vocab), context=16, layers=2, width=12, heads=3)
            with torch.random.fork_rng():
                torch.manual_seed(42)
                original = GPT(cfg).eval()
            with torch.no_grad():
                direction = torch.tensor([-1.0, 1.0]).repeat(cfg.width // 2)
                original.tokens.weight[vocab["İstanbul"]].copy_(direction)
                original.tokens.weight[vocab["güzel"]].copy_(10 * direction)
            torch.save(
                {"config": asdict(cfg), "model": original.state_dict(),
                 "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()},
                checkpoint,
            )

            export_model(checkpoint, tokenizer_path, output)
            self.assertTrue((output / "model.safetensors").is_file())
            fast = AutoTokenizer.from_pretrained(output)
            converted = AutoModelForCausalLM.from_pretrained(output)
            inputs = fast("İstanbul bir sabah", return_tensors="pt")
            self.assertEqual(inputs.input_ids.tolist(), [[2, 4, 5]])
            with torch.inference_mode():
                torch.testing.assert_close(
                    converted(**inputs).logits[:, -1], original(inputs.input_ids),
                    rtol=1e-4, atol=1e-4,
                )
            self.addCleanup(load_model.cache_clear)
            with patch.dict(os.environ, {"MODEL_REPO_ID": str(output)}):
                self.assertEqual(continue_text("İstanbul", 3), "güzel güzel güzel")
                with self.assertRaisesRegex(gr.Error, "Metin çok uzun"):
                    continue_text("İstanbul " * cfg.context, 3)

            original_tokenizer = tokenizer_path.read_bytes()
            export_model(checkpoint, tokenizer_path, root)
            self.assertEqual(tokenizer_path.read_bytes(), original_tokenizer)
            self.assertEqual(AutoTokenizer.from_pretrained(root).eos_token, EOS)

            tokenizer_path.write_text("wrong tokenizer", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Tokenizer does not match"):
                export_model(checkpoint, tokenizer_path, output)
