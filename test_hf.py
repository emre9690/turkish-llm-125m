from dataclasses import asdict
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(
    find_spec("transformers") and find_spec("gradio"),
    "install hf/space/requirements.txt to test the Hugging Face export",
)
class HuggingFaceTest(unittest.TestCase):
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
