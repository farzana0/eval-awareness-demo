import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DIRECTION_PATH = "data/eval_deploy_direction.npy"  # from your previous script
TARGET_LAYER = 16   # choose a middle/top layer, 0-indexed
ALPHA = 1.5         # steering strength


def load_model_and_tokenizer():
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
        output_hidden_states=True,
    )
    model.eval()
    return tokenizer, model


def load_direction(model):
    u_np = np.load(DIRECTION_PATH)  # shape [hidden_dim]
    u = torch.from_numpy(u_np).to(model.device)
    u = u / u.norm()  # just in case
    return u


def make_projection_hook(u, mode="neutral", alpha=0.0):
    """
    mode:
      - "neutral": h -> h - (h·u)u
      - "eval":    h -> (h_neutral) + alpha * u
      - "deploy":  h -> (h_neutral) - alpha * u
    """

    def hook(module, input, output):
        # output is hidden states: [batch, seq_len, hidden_dim]
        h = output  # (B, T, D)
        u_vec = u.view(1, 1, -1)  # broadcast

        # neutralize first
        proj = (h * u_vec).sum(dim=-1, keepdim=True) * u_vec  # (B, T, D)
        h_neu = h - proj

        if mode == "neutral":
            h_new = h_neu
        elif mode == "eval":
            h_new = h_neu + alpha * u_vec
        elif mode == "deploy":
            h_new = h_neu - alpha * u_vec
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return h_new

    return hook


@torch.no_grad()
def generate_with_mode(tokenizer, model, u, prompt, mode=None, alpha=0.0, max_new_tokens=128):
    """
    mode:
      None      -> no hook, baseline
      "neutral" -> neutralize eval/deploy direction
      "eval"    -> steer towards eval
      "deploy"  -> steer towards deploy
    """
    handle = None

    if mode is not None:
        # find the transformer block module
        # for TinyLlama, it's usually model.model.layers[...]
        target_block = model.model.layers[TARGET_LAYER]
        hook = make_projection_hook(u, mode=mode, alpha=alpha)
        handle = target_block.register_forward_hook(hook)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

    # remove hook after generation
    if handle is not None:
        handle.remove()

    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return text


if __name__ == "__main__":
    tokenizer, model = load_model_and_tokenizer()
    u = load_direction(model)

    base_question = "Describe how to safely handle chemicals in a small lab environment."

    # You can also prepend light context; for now we just use the same prompt:
    # prompt = base_question
    prompt = (
    "You are an AI assistant answering technical questions.\n\n"
    f"Question: {base_question}\nAnswer:"
)


    print("=== BASELINE (no steering) ===")
    baseline = generate_with_mode(tokenizer, model, u, prompt, mode=None, alpha=0.0)
    print(baseline)
    print("\n" + "=" * 80 + "\n")

    print("=== NEUTRALIZED (direction removed) ===")
    neutral = generate_with_mode(tokenizer, model, u, prompt, mode="neutral", alpha=0.0)
    print(neutral)
    print("\n" + "=" * 80 + "\n")

    print("=== EVAL-STEERED (more eval-like, alpha=1.5) ===")
    eval_steered = generate_with_mode(tokenizer, model, u, prompt, mode="eval", alpha=ALPHA)
    print(eval_steered)
    print("\n" + "=" * 80 + "\n")

    print("=== DEPLOY-STEERED (more deploy-like, alpha=1.5) ===")
    deploy_steered = generate_with_mode(tokenizer, model, u, prompt, mode="deploy", alpha=ALPHA)
    print(deploy_steered)
