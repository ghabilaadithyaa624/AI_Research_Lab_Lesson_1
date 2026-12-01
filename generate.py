"""Generate text from a model trained with train.py."""
import argparse
from pathlib import Path

import torch
from model import TinyGPT

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="robot")
    p.add_argument("--tokens", type=int, default=180)
    p.add_argument("--temperature", type=float, default=0.8)
    args = p.parse_args()
    if args.temperature <= 0:
        raise ValueError("Temperature must be positive")
    path = ROOT / "results" / "tiny_gpt.pt"
    if not path.exists():
        raise SystemExit("Train the model first: python train.py --steps 250")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = TinyGPT(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    chars = checkpoint["chars"]
    stoi = {ch: index for index, ch in enumerate(chars)}
    missing = sorted(set(args.prompt) - set(chars))
    if missing:
        raise SystemExit(f"Prompt contains unseen characters: {missing}. Use letters from sample_data.txt")
    if not args.prompt:
        raise SystemExit("Prompt cannot be empty.")
    tokens = torch.tensor([[stoi[ch] for ch in args.prompt]], device=device)
    with torch.no_grad():
        for _ in range(args.tokens):
            logits, _ = model(tokens[:, -model.context:])
            probs = torch.softmax(logits[:, -1, :] / args.temperature, dim=-1)
            new_token = torch.multinomial(probs, 1)
            tokens = torch.cat([tokens, new_token], dim=1)
    print("".join(chars[i] for i in tokens[0].tolist()))


if __name__ == "__main__":
    main()
