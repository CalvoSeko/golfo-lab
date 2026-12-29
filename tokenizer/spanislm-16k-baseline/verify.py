#!/usr/bin/env python3
"""Comprueba el tokenizador publicado sin regenerarlo."""
import hashlib
import unicodedata
from pathlib import Path

from tokenizers import Tokenizer

p = Path(__file__).resolve().parent / "tokenizer.json"
assert hashlib.sha256(p.read_bytes()).hexdigest() == "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
t = Tokenizer.from_file(str(p))
assert t.get_vocab_size() == 16384
assert (t.token_to_id("<bos>"), t.token_to_id("<eos>")) == (0, 1)
assert t.padding is None
for text in ["Información útil", "Llengua i col·legi", "A Coruña", "Egun on!", "    taboa\n\n"]:
    text = unicodedata.normalize("NFC", text)
    ids = t.encode(text, add_special_tokens=False).ids
    assert t.decode(ids, skip_special_tokens=False) == text
print("Tokenizador verificado")
