# Hugging Face export and demo

From the project root, install the training and demo dependencies in a clean
Python environment:

```sh
python -m pip install -r requirements.txt -r hf/space/requirements.txt
```

Export the finished `model.pt` and its matching `tokenizer.json` from the same
training run. The export verifies the tokenizer checksum and compares logits
against the training implementation before saving.

```sh
python -m hf.publish --checkpoint ~/hf_work/model.pt \
  --tokenizer ~/hf_work/tokenizer.json --output ~/hf_work/model
MODEL_REPO_ID="$HOME/hf_work/model" python hf/space/app.py
```

## Publish the browser demo

The public Static Space runs the model in the visitor's browser. Export its
ONNX weights from the Transformers model directory; the GPT-2 graph accepts
and returns a key/value cache, and the Space uses the smaller q8 variant.

```sh
python -m pip install 'optimum-onnx[onnxruntime]==0.1.0'
python -m hf.export_onnx ~/hf_work/model
```

With `HF_TOKEN` set to a write token, upload the `onnx/` directory to the
existing public model repo. This keeps the safetensors, config, and tokenizer
files already at the root. For a different model repo, update the model ID
and model-card link in `hf/static-space/index.html` before uploading.

```sh
hf upload eozer1/turkish-llm-125m ~/hf_work/model/onnx onnx
python - <<'PY'
from huggingface_hub import HfApi

api = HfApi()
space = "eozer1/turkish-llm-125m-demo"
api.create_repo(space, repo_type="space", space_sdk="static", private=False, exist_ok=True)
api.upload_folder(repo_id=space, repo_type="space", folder_path="hf/static-space")
PY
```

## Optional Gradio demo

Open the local Gradio URL, choose an example or type a Turkish prompt, and
press **Devamını yaz**. To publish, set `HF_TOKEN` to a Hugging Face token with
write access to the target model and Space, and run:

```sh
python -m hf.publish --checkpoint ~/hf_work/model.pt \
  --tokenizer ~/hf_work/tokenizer.json --output ~/hf_work/model \
  --publish --model-repo YOUR_ACCOUNT/turkish-llm-125m \
  --space-repo YOUR_ACCOUNT/turkish-llm-125m-demo
```

The command uploads a public model and a public Gradio Space. Hugging Face
requires PRO to create a Gradio Space on its CPU Basic tier. The command sets
`MODEL_REPO_ID` on the Space so the running demo does not need a token.
