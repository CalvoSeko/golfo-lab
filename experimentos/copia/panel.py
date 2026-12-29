"""Documentos de desarrollo del Parquet fijado. El examen oficial no se abre."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from lm_eval.api.metrics import bits_per_byte
from lm_eval.utils import get_rolling_token_windows
from tokenizers import Tokenizer

from .weights import PESOS
from .pilot import ROOT, ref

# Inicio, filas candidatas y documentos por celda (lengua, fuente).
PANELS = {"smoke": (80_000, 10_000, 2), "dev": (100_000, 20_000, 64),
          "confirm": (300_000, 40_000, 128)}
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"


@dataclass(frozen=True)
class Document:
    lang: str
    source: str
    digest: str
    nbytes: int
    spaces: int
    tokens: list[int]

    def metadata(self):
        return dict(lang=self.lang, source=self.source, digest=self.digest, nbytes=self.nbytes,
                    spaces=self.spaces, tokens=len(self.tokens))


def tiers(first, count):
    """Recupera el nivel omitido del Parquet según block_plan del constructor fijado.

    Solo reconstruye etiquetas en el orden publicado. Nunca permuta filas.
    """
    if first % 100 or count % 100:
        raise ValueError("Se necesitan grupos completos de cien filas")
    for group in range(first // 100, (first + count) // 100):
        key = f"group\x1f101\x1f{group}".encode()
        seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
        # 60 + 9 + 9 + 9 compartidos. Cada lengua tiene un único nivel adicional.
        yield from (np.random.default_rng(seed).permutation(100) >= 87)


def documents(first, rows, langs, sources):
    """Quita el token solapado, descarta los extremos parciales de cada flujo."""
    streams = defaultdict(list)
    for i, tier in enumerate(tiers(first, len(rows))):
        streams[langs[i], sources[i], bool(tier)].append(i)
    for (lang, source, _), indices in streams.items():
        chunk = rows[indices]
        if not np.array_equal(chunk[:-1, -1], chunk[1:, 0]):
            raise ValueError("Los bloques no se solapan como en la revisión fijada")
        ids = np.concatenate((chunk[:, :-1].reshape(-1), chunk[-1, -1:]))
        ends = np.flatnonzero(ids == 1)
        for start, end in zip(ends, ends[1:]):
            if end > start + 1:
                yield indices[start // ref.CTX], lang, source, ids[start+1:end]


def load_panel(name):
    return sample_documents(*PANELS[name])


def sample_documents(first, count, quota):
    if first < 0 or count <= 0 or quota <= 0 or first % 10_000 or count % 10_000:
        raise ValueError("Se necesitan grupos Parquet completos y una cuota positiva")
    if hashlib.sha256(TOKENIZER.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("El tokenizador no coincide con la versión oficial")
    tok = Tokenizer.from_file(str(TOKENIZER))
    path = hf_hub_download(ref.DATASET, "data/train-00000-of-00004.parquet",
                           revision=ref.REVISION, repo_type="dataset")
    file = pq.ParquetFile(path)
    groups = range(first // 10_000, (first+count) // 10_000)
    if any(file.metadata.row_group(i).num_rows != 10_000 for i in groups):
        raise ValueError("Tamaño inesperado de grupo Parquet")
    table = file.read_row_groups(list(groups), columns=["tokens", "lang", "source"])
    rows = table.column(0).combine_chunks().flatten().to_numpy().reshape(count, ref.CTX+1)
    pool = defaultdict(list)
    for ix, lang, src, ids in documents(first, rows, table.column(1).to_pylist(), table.column(2).to_pylist()):
        pool[lang, src].append((ix, ids))
    # Muestreo sistemático por celda. La selección no depende del modelo ni de su pérdida.
    long_spaces = {idx: len(s) for s, idx in tok.get_vocab().items()
                   if len(s) >= 32 and s == "Ġ" * len(s)}
    docs = []
    for lang in PESOS:
        for src in ("web", "wiki"):
            cell = sorted(pool[lang, src], key=lambda x: x[0])
            if len(cell) < quota:
                raise ValueError(f"Faltan documentos de {lang}/{src}")
            for j in range(quota):
                tokens = cell[(2*j+1)*len(cell)//(2*quota)][1].tolist()
                text = tok.decode(tokens, skip_special_tokens=False)
                if 0 in tokens or tok.encode(text, add_special_tokens=False).ids != tokens:
                    raise ValueError("Documento incompleto o tokenización no reversible")
                raw = text.encode("utf-8")
                docs.append(Document(lang, src, hashlib.sha256(raw).hexdigest(), len(raw),
                                     sum(long_spaces.get(t, 0) for t in tokens), tokens))
    if len({d.digest for d in docs}) != len(docs):
        raise ValueError("Se han encontrado documentos duplicados")
    return docs


def windows(tokens, context):
    for inputs, targets in get_rolling_token_windows(tokens, 1, context, 1):
        # El último prefijo puede contener contexto ya puntuado.
        yield inputs + [targets[-1]], len(targets)


def aggregate(records):
    def group(part):
        langs = {}
        for lang in PESOS:
            items = [(-r["nll"], r["nbytes"]) for r in part if r["lang"] == lang]
            if items:
                langs[lang] = bits_per_byte(items)
        weighted = sum(PESOS[k]*langs[k] for k in PESOS) if langs.keys() == PESOS.keys() else None
        return dict(documents=len(part), by_language=langs, weighted_bpb=weighted)

    return {"all": group(records),
            "web": group([r for r in records if r["source"] == "web"]),
            "wiki": group([r for r in records if r["source"] == "wiki"]),
            "low_space": group([r for r in records if r["spaces"] < .1*r["nbytes"]])}


@torch.inference_mode()
def evaluate(net, docs, micro):
    """Puntúa una vez cada token de texto, sin BOS, EOS final ni relleno."""
    device = next(net.parameters()).device
    jobs = [(i, ids, n) for i, doc in enumerate(docs)
            for ids, n in windows(doc.tokens, net.config.max_position_embeddings)]
    jobs.sort(key=lambda job: len(job[1]))
    totals = np.zeros((len(docs), 4))
    for start in range(0, len(jobs), micro):
        part = jobs[start:start+micro]
        width = len(part[-1][1])
        batch = torch.full((len(part), width), 1, dtype=torch.long)
        for j, (_, ids, _) in enumerate(part):
            batch[j, :len(ids)] = torch.tensor(ids)
        batch = batch.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            losses = net.token_losses(batch[:, :-1], batch[:, 1:])[:3]
        values = torch.stack(losses, dim=-1).float().cpu().numpy()
        for j, (i, ids, n) in enumerate(part):
            end = len(ids) - 1
            totals[i, :3] += values[j, end-n:end].sum(axis=0, dtype=np.float64)
            totals[i, 3] += n
    records = []
    # Usar escalares de Python también antes de serializar. Así el agregado
    # y el estado de reanudación no contienen escalares de NumPy.
    for doc, (loss, vocab, gate, count) in zip(docs, totals.tolist()):
        if count != len(doc.tokens) or not math.isfinite(loss+vocab+gate):
            raise ValueError("Recuento o pérdida de validación no válidos")
        records.append(dict(**doc.metadata(), nll=loss, vocab_nll=vocab, copy_weight=gate/count))
    return records
