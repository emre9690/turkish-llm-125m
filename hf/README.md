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

Open the local Gradio URL, choose an example or type a Turkish prompt, and
press **Devamını yaz**. To publish, set `HF_TOKEN` to a Hugging Face token with
write access to the target model and Space, and run:

```sh
python -m hf.publish --checkpoint ~/hf_work/model.pt \
  --tokenizer ~/hf_work/tokenizer.json --output ~/hf_work/model \
  --publish --model-repo YOUR_ACCOUNT/turkish-llm-125m \
  --space-repo YOUR_ACCOUNT/turkish-llm-125m-demo
```

The command uploads a public model and a public Gradio Space. A new Space uses
the free CPU tier by default. It sets `MODEL_REPO_ID` on the Space to the public
model repository, so the running demo does not need a token.
