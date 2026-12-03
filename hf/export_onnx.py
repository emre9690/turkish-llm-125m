import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from onnxruntime.quantization import QuantType, quantize_dynamic
from optimum.exporters.onnx import main_export
import torch


def export_onnx(model_dir):
    destination = model_dir / "onnx"
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        staging = Path(temp)
        main_export(str(model_dir), staging, task="text-generation-with-past",
                    opset=18, atol=1e-3, local_files_only=True)
        model = staging / "model.onnx"
        quantized = staging / "model_quantized.onnx"
        quantize_dynamic(
            model, quantized, op_types_to_quantize=["Gather", "MatMul"],
            per_channel=True, weight_type=QuantType.QInt8,
        )
        for artifact in (model, quantized):
            shutil.move(artifact, destination / artifact.name)
            print(f"{artifact.name}: {(destination / artifact.name).stat().st_size:,} bytes")
    return destination


def main():
    parser = argparse.ArgumentParser(description="Export Transformers.js GPT-2 ONNX weights")
    parser.add_argument("model_dir", type=Path, help="Directory from python -m hf.publish")
    args = parser.parse_args()
    torch.set_num_threads(2)
    export_onnx(args.model_dir)


if __name__ == "__main__":
    main()
