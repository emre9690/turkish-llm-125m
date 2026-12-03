import argparse
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi
from tokenizers import Tokenizer
import torch
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from corpus import EOS, UNK
from model import GPT, GPTConfig

HF = Path(__file__).resolve().parent


def gpt2_weights(weights, layers):
    converted = {
        "transformer.wte.weight": weights["tokens.weight"],
        "transformer.wpe.weight": weights["positions.weight"],
        "transformer.ln_f.weight": weights["norm.weight"],
        "transformer.ln_f.bias": weights["norm.bias"],
        "lm_head.weight": weights["head.weight"],
    }
    names = {
        "ln1": "ln_1",
        "attn.qkv": "attn.c_attn",
        "attn.proj": "attn.c_proj",
        "ln2": "ln_2",
        "fc": "mlp.c_fc",
        "proj": "mlp.c_proj",
    }
    for i in range(layers):
        for source, target in names.items():
            for param in ("weight", "bias"):
                tensor = weights[f"blocks.{i}.{source}.{param}"]
                # GPT-2 Conv1D stores its weight as (input, output).
                if param == "weight" and not source.startswith("ln"):
                    tensor = tensor.T
                converted[f"transformer.h.{i}.{target}.{param}"] = tensor
    return converted


@torch.inference_mode()
def export_model(checkpoint, tokenizer_path, output):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != state["tokenizer_sha256"]:
        raise ValueError("Tokenizer does not match the checkpoint")
    source_cfg = GPTConfig(**state["config"])
    weights = state["model"]
    if not torch.equal(weights["tokens.weight"], weights["head.weight"]):
        raise ValueError("Expected tied token embeddings and output weights")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos = tokenizer.token_to_id(EOS)
    if eos is None or tokenizer.token_to_id(UNK) is None:
        raise ValueError("Tokenizer is missing the expected special tokens")
    if tokenizer.get_vocab_size() != source_cfg.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match the checkpoint")
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token=EOS, unk_token=UNK,
        model_max_length=source_cfg.context,
        model_input_names=["input_ids", "attention_mask"],
    )

    source = GPT(source_cfg).eval()
    source.load_state_dict(weights)
    config = GPT2Config(
        vocab_size=source_cfg.vocab_size, n_positions=source_cfg.context,
        n_embd=source_cfg.width, n_layer=source_cfg.layers, n_head=source_cfg.heads,
        activation_function="gelu_pytorch_tanh", bos_token_id=None,
        eos_token_id=eos, pad_token_id=eos,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
    )
    model = GPT2LMHeadModel(config).eval()
    model.load_state_dict(gpt2_weights(weights, source_cfg.layers))
    prompt = "İstanbul'da bir sabah, denizin kıyısında"
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids[:source_cfg.context] or [eos]
    for count in {1, min(4, len(ids)), len(ids)}:
        inputs = torch.tensor([ids[:count]])
        actual = model(inputs, use_cache=False).logits[:, -1, :]
        torch.testing.assert_close(actual, source(inputs), atol=1e-4, rtol=1e-4)
    print("GPT-2 logits match the training model.")

    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    with TemporaryDirectory(dir=output) as staging:
        fast.save_pretrained(staging)
        for name in ("tokenizer_config.json", "special_tokens_map.json"):
            shutil.copyfile(Path(staging) / name, output / name)
    destination = output / "tokenizer.json"
    if not destination.exists() or not destination.samefile(tokenizer_path):
        shutil.copyfile(tokenizer_path, destination)
    shutil.copyfile(HF / "model-card.md", output / "README.md")


def publish(output, model_repo, space_repo, token):
    space_repo = space_repo or f"{model_repo}-gradio"
    api = HfApi(token=token)
    api.create_repo(model_repo, repo_type="model", private=False, exist_ok=True)
    api.create_repo(space_repo, repo_type="space", space_sdk="gradio", private=False, exist_ok=True)
    model_info = api.model_info(model_repo)
    space_info = api.space_info(space_repo)
    if model_info.private or model_info.gated:
        raise ValueError("The model must already be public and ungated")
    if space_info.private or space_info.sdk != "gradio":
        raise ValueError("The demo requires a public Gradio Space")

    api.upload_folder(
        folder_path=output, repo_id=model_repo, repo_type="model",
        allow_patterns=["README.md", "config.json", "generation_config.json",
                        "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                        "special_tokens_map.json"],
    )
    api.add_space_variable(space_repo, "MODEL_REPO_ID", model_repo)
    api.upload_folder(
        folder_path=HF / "space", repo_id=space_repo, repo_type="space",
        allow_patterns=["README.md", "app.py", "requirements.txt"],
    )
    print(f"Model: https://huggingface.co/{model_repo}")
    print(f"Demo: https://huggingface.co/spaces/{space_repo}")


def main():
    parser = argparse.ArgumentParser(description="Export the Turkish model and optionally publish it")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--model-repo")
    parser.add_argument("--space-repo", help="Defaults to the model repo ID with a -gradio suffix")
    args = parser.parse_args()
    token = os.environ.get("HF_TOKEN")
    if args.publish and not (token and args.model_repo):
        parser.error("--publish requires HF_TOKEN and --model-repo")
    torch.set_num_threads(2)
    export_model(args.checkpoint, args.tokenizer, args.output)
    if args.publish:
        publish(args.output, args.model_repo, args.space_repo, token)


if __name__ == "__main__":
    main()
