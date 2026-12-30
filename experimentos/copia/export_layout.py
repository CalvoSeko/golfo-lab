"""Export an evaluation checkpoint without modifying the live training model."""
import hashlib
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerFast

from .modeling_copia import CopiaConfig, CopiaLM
from .modeling_layout import LayoutConfig, LayoutLM
from .panel import TOKENIZER, TOKENIZER_SHA


def export_model(net, layer, out):
    """Write stock copy64 (None), L00 (0) or L07 (7) for local HF AutoModel loading."""
    out = Path(out)
    if layer is not None and (type(layer) is not int or layer not in (0, 7)):
        raise ValueError("Expected layer None, 0 or 7")
    if hashlib.sha256(TOKENIZER.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Official tokenizer checksum mismatch")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>",
                                        eos_token="<eos>", clean_up_tokenization_spaces=False)
    if net.config.vocab_size != len(tokenizer) or net.config.eos_token_id != tokenizer.eos_token_id:
        raise ValueError("Model vocabulary or EOS differs from the official tokenizer")

    settings = net.config.to_dict()
    for field in ("model_type", "auto_map", "architectures", "layout_layer"):
        settings.pop(field, None)
    # Validate tensor shapes against the exact loader without allocating a second
    # model on the training device. State assignment shares storage until save.
    with torch.device("meta"):
        if layer is None:
            model = CopiaLM(CopiaConfig(**settings))
        else:
            model = LayoutLM(LayoutConfig(layout_layer=layer, **settings))
    model.load_state_dict(net.state_dict(), strict=True, assign=True)
    model.tie_weights()
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    if hashlib.sha256((out / "tokenizer.json").read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Export changed the official tokenizer")
