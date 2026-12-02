from argparse import Namespace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from corpus import FINEWEB, documents
from model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parent


class PipelineTest(unittest.TestCase):
    def test_fineweb_parquet_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.parquet"
            pq.write_table(pa.table({"text": ["", "İstanbul", None, "Iğdır"], "extra": [0] * 4}), path)
            args = Namespace(text_file=None, dataset=FINEWEB, dataset_config=None,
                             dataset_split="train", dataset_revision="rev", text_column="text")
            with path.open("rb") as source, patch("huggingface_hub.HfFileSystem") as filesystem:
                fs = filesystem.return_value
                fs.glob.return_value = [str(path)]
                fs.open.return_value = source
                stream = documents(args)
                self.assertEqual(next(stream), "İstanbul")
                stream.close()
                self.assertTrue(source.closed)
                fs.glob.assert_called_once_with(f"datasets/{FINEWEB}@rev/data/tur_Latn/train/*.parquet")

    def test_default_parameter_count(self):
        with torch.device("meta"):
            model = GPT(GPTConfig())
        self.assertEqual(sum(p.numel() for p in model.parameters()), 124_475_904)

    def test_cpu_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)

            def run(script, *args):
                completed = subprocess.run(
                    [sys.executable, str(ROOT / script), *args], cwd=work,
                    env={**os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"},
                    capture_output=True, text=True,
                )
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                return completed.stdout

            (work / "sample.txt").write_text(
                "".join(f"{i}. İstanbul, Iğdır, İzmir ve ışık. Çağdaş Türkçe!\n" for i in range(160)),
                encoding="utf-8",
            )
            source = ("--text-file", "sample.txt", "--val-fraction", "0.25")
            self.assertIn("Saved", run("train_tokenizer.py", *source, "--vocab-size", "350"))
            tokenizer = Tokenizer.from_file(str(work / "artifacts/tokenizer.json"))
            probes = "İIıi Şş Çç Ğğ Öö Üü 🐈\n"
            self.assertEqual(tokenizer.decode(tokenizer.encode(probes).ids), probes)

            self.assertIn("512 train and 96 validation", run(
                "prepare_data.py", *source, "--tokens", "512", "--val-tokens", "96",
                "--shard-tokens", "100",
            ))
            manifest = json.loads((work / "artifacts/data/manifest.json").read_text())
            self.assertEqual([s["tokens"] for s in manifest["splits"]["train"]], [100] * 5 + [12])
            for split in manifest["splits"].values():
                for shard in split:
                    self.assertEqual((work / "artifacts/data" / shard["file"]).stat().st_size,
                                     2 * shard["tokens"])

            tiny = ("--device", "cpu", "--context", "16", "--layers", "1", "--width", "32",
                    "--heads", "4", "--batch-size", "2", "--grad-accum", "2",
                    "--steps", "3", "--warmup-steps", "1")
            self.assertIn("Saved checkpoint at step 1", run("train.py", *tiny, "--stop-after", "1"))
            resumed = run("train.py", *tiny, "--resume")
            self.assertIn("Resuming at step 1", resumed)
            self.assertIn("step 3 | val loss", resumed)
            state = torch.load(work / "artifacts/ckpt.pt", weights_only=True)
            self.assertEqual(state["step"], 3)
            baseline = work / "baseline.pt"
            run("train.py", *tiny, "--checkpoint", str(baseline))
            uninterrupted = torch.load(baseline, weights_only=True)
            for key, weights in state["model"].items():
                torch.testing.assert_close(weights, uninterrupted["model"][key], rtol=0, atol=0)

            text = run("sample.py", "İstanbul", "--device", "cpu", "--max-new-tokens", "4",
                       "--top-k", "1")
            self.assertTrue(text.startswith("İstanbul"))
            bench = run("train.py", *tiny, "--benchmark-steps", "2", "--benchmark-warmup", "1",
                        "--checkpoint", "unused.pt")
            self.assertIn("tokens/s | projected full run", bench)
            self.assertFalse((work / "unused.pt").exists())


if __name__ == "__main__":
    unittest.main()
