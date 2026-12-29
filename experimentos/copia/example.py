"""Predict the second 'Juan' on CPU with a local copy checkpoint or a tiny random model."""
import argparse
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .adaptive import adaptive_log_probs
from .mechanisms import Rule, probability, statistics
from .modeling_copia import CopiaConfig, CopiaLM


TOKENIZER = Path(__file__).resolve().parents[2] / "tokenizer/spanislm-16k-baseline/tokenizer.json"
PREFIX = "Entre la casa de Juan y el piso de Ana, prefiero la casa de"
TARGET = " Juan"
BONUS = Rule(4, 4)
DENOMINATOR = 512


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Local directory of a plain CopiaLM checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    if args.checkpoint is None:
        torch.manual_seed(101)
        config = CopiaConfig(vocab_size=tokenizer.get_vocab_size(), eos_token_id=1,
                             hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                             intermediate_size=64, copy_dim=8, max_position_embeddings=64,
                             rotary_pct=1., tie_word_embeddings=True)
        model = CopiaLM(config)
        print("Toy run with untrained weights and seed 101. Use --checkpoint for trained predictions.")
    else:
        if not args.checkpoint.is_dir():
            parser.error("--checkpoint must be a local directory")
        model, info = CopiaLM.from_pretrained(
            args.checkpoint, local_files_only=True, attn_implementation="eager", output_loading_info=True
        )
        if info["missing_keys"] or not model.config.copy_dim or model.config.induction_bias:
            parser.error("Use a copy checkpoint without a built-in induction bonus")
        if model.config.vocab_size != tokenizer.get_vocab_size() or model.config.eos_token_id != 1:
            parser.error("The checkpoint must use the official tokenizer")
        print(f"Local checkpoint {args.checkpoint.name}")
    model.eval()

    encoded = tokenizer.encode(PREFIX + TARGET, add_special_tokens=False)
    tokens = torch.tensor([[1] + encoded.ids])
    x, y = tokens[:, :-1], tokens[:, 1:]
    stats = statistics(model, x, y)[0].numpy()
    p, q = probability(stats, Rule()), probability(stats, BONUS)
    h = 1 / DENOMINATOR
    w = 0.5
    predictions = []
    for pt, qt in zip(p, q):
        # Only the previous tokens determine the weight used for this prediction.
        prior = w
        mixed = prior * pt + (1 - prior) * qt
        predictions.append(mixed)
        posterior = prior * pt / mixed
        w = h + (1 - 2*h) * posterior

    log_probs = adaptive_log_probs(model, x, factor=BONUS.factor, second=BONUS.second,
                                   denominator=DENOMINATOR)
    observed = log_probs.gather(-1, y.unsqueeze(-1)).double().exp().flatten().numpy()
    np.testing.assert_allclose(observed, predictions, rtol=1e-5, atol=1e-9)

    print(f"{PREFIX}{TARGET}.")
    print(f"Predicting {TARGET!r} (token {encoded.ids[-1]}) after {PREFIX!r}")
    print("Q multiplies the copy weight for Juan by 16 and Ana by 4 before normalization.")
    print(f"P(Juan) = {p[-1]:.8f}    Q(Juan) = {q[-1]:.8f}")
    print(f"P weight before prediction = {prior:.8f}    Mixture(Juan) = {mixed:.8f}")
    print(f"P weight after observing Juan = {posterior:.8f}    After 1/{DENOMINATOR} share = {w:.8f}")
    print(f"All {len(p)} predictions agree with adaptive_log_probs within tolerance.")


if __name__ == "__main__":
    main()
