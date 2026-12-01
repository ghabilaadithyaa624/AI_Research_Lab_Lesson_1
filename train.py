"""Train a tiny GPT-style Transformer from random initialization on a toy corpus."""
import argparse
import csv
import random
from pathlib import Path

import torch
from model import TinyGPT

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--data", type=Path, default=ROOT / "sample_data.txt")
    args = parser.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Make a deterministic held-out sentence split before repeating the toy data.
    lines = [line.strip() for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < 10:
        raise ValueError("Add at least 10 nonempty lines to the dataset.")
    rng = random.Random(42)
    rng.shuffle(lines)
    val_size = max(2, int(len(lines) * 0.15))
    validation_lines, training_lines = lines[:val_size], lines[val_size:]
    # Repeated data helps demonstrate optimization quickly, but is NOT a realistic LLM dataset.
    training_text = "\n".join(training_lines * 30) + "\n"
    validation_text = "\n".join(validation_lines * 30) + "\n"
    chars = sorted(set(training_text + validation_text))
    stoi = {ch: index for index, ch in enumerate(chars)}
    encode = lambda text: torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    train_data, val_data = encode(training_text), encode(validation_text)
    if min(len(train_data), len(val_data)) <= args.context:
        raise ValueError("Dataset is too short for the selected context length.")

    model = TinyGPT(len(chars), args.context, args.width, args.heads, args.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"Vocabulary size: {len(chars)} | Parameters: {sum(p.numel() for p in model.parameters()):,}")

    def batch_from(data):
        ix = torch.randint(0, len(data) - args.context - 1, (args.batch_size,))
        x = torch.stack([data[i:i + args.context] for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + args.context + 1] for i in ix]).to(device)
        return x, y

    @torch.no_grad()
    def evaluate(data):
        model.eval()
        losses = []
        for _ in range(5):
            x, y = batch_from(data)
            _, loss = model(x, y)
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    if args.steps < 1:
        raise ValueError("--steps must be 1 or greater")
    logs = []
    for step in range(1, args.steps + 1):
        model.train()
        x, y = batch_from(train_data)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == args.steps:
            train_loss, val_loss = evaluate(train_data), evaluate(val_data)
            logs.append((step, train_loss, val_loss))
            print(f"Step {step:>4} | train loss {train_loss:.3f} | val loss {val_loss:.3f}")

    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    checkpoint = {
        "model": model.state_dict(),
        "chars": chars,
        "config": {"vocab_size": len(chars), "context": args.context,
                   "width": args.width, "heads": args.heads, "layers": args.layers},
    }
    torch.save(checkpoint, output / "tiny_gpt.pt")
    with (output / "loss.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "train_loss", "validation_loss"])
        writer.writerows(logs)
    print(f"Saved model: {output / 'tiny_gpt.pt'}")
    print(f"Saved metrics: {output / 'loss.csv'}")
    print("This educational character model is NOT a general assistant.")


if __name__ == "__main__":
    main()
