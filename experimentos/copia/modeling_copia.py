"""GPT-NeoX con copia causal y una salida de reserva hacia el vocabulario."""
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
from transformers.modeling_outputs import CausalLMOutput


class CopiaConfig(GPTNeoXConfig):
    model_type = "neox_copia"

    def __init__(self, copy_dim=64, induction_bias=0., two_tokens=False, detach_gate_norm=False, **kwargs):
        super().__init__(**kwargs)
        self.copy_dim = copy_dim
        self.induction_bias = induction_bias
        self.two_tokens = two_tokens
        self.detach_gate_norm = detach_gate_norm
        self.use_cache = False


class CopiaLM(GPTNeoXForCausalLM):
    config_class = CopiaConfig

    def __init__(self, config):
        super().__init__(config)
        d = config.copy_dim
        if not d:
            return
        self.qk = nn.Linear(config.hidden_size, 2 * d, bias=False)
        self.gate = nn.Linear(config.hidden_size, 1, bias=False)
        self.sink = nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.qk.weight, std=0.02)
        nn.init.normal_(self.gate.weight, std=0.02)

    def remove_copy_head(self):
        """Eliminar antes de crear el optimizador, conservando el inicio del tronco."""
        del self.qk, self.gate, self.sink
        self.config.copy_dim = 0

    def vocabulary(self, ids, attention_mask=None, position_ids=None):
        h = self.gpt_neox(ids, attention_mask=attention_mask, position_ids=position_ids,
                          use_cache=False, return_dict=True).last_hidden_state
        logits = self.embed_out(h).float()
        return h, logits, logits.logsumexp(-1)

    def components(self, ids, attention_mask=None, position_ids=None):
        h, logits, log_z = self.vocabulary(ids, attention_mask, position_ids)
        # La puerta compite con todo el vocabulario, sin añadir un token real.
        normalizer = log_z.detach() if self.config.detach_gate_norm else log_z
        gate = (self.gate(h).squeeze(-1).float() - normalizer).sigmoid()
        q, k = self.qk(h).chunk(2, dim=-1)
        sink = self.sink.to(k.dtype).expand(ids.size(0), 1, -1)
        scores = q @ torch.cat((sink, k), dim=1).transpose(1, 2)
        scores = scores.float() / math.sqrt(self.config.copy_dim)

        valid = torch.ones_like(ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        eos = ids.eq(self.config.eos_token_id) & valid
        doc = eos.cumsum(dim=1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril()
        allowed &= (valid & ~eos)[:, None, :] & valid[:, :, None]
        if self.config.induction_bias:
            # Tras A B ... A, favorecer B. La columna j+1 copia ids[j].
            # Su predecesor debe ser texto del mismo documento. La máscara
            # causal de abajo sigue excluyendo j > i, incluso si hay coincidencia.
            match = ids[:, :, None] == ids[:, None, :-1]
            match &= (valid & ~eos)[:, None, :-1]
            scores[:, :, 2:].add_(match, alpha=self.config.induction_bias)
            if self.config.two_tokens:
                # Tras A B C ... A B, C recibe una segunda bonificación.
                double = match[:, 1:, 1:] & match[:, :-1, :-1] & valid[:, :-1, None]
                scores[:, 1:, 3:].add_(double, alpha=self.config.induction_bias)
        # La columna 0 siempre está disponible, incluso en una fila sin claves.
        scores[:, :, 1:].masked_fill_(~allowed, -torch.inf)
        attn = scores.softmax(-1)
        # La masa que recibe la reserva se devuelve al vocabulario.
        return logits, log_z, gate, attn

    def token_losses(self, ids, targets):
        """Objetivos ya desplazados. No materializa un segundo tensor B × T × V."""
        if not self.config.copy_dim:
            _, logits, log_z = self.vocabulary(ids)
            loss = log_z - logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            return loss, loss.detach(), torch.zeros_like(loss), None
        logits, log_z, gate, attn = self.components(ids)
        vocab_nll = log_z - logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        matches = ids[:, None, :] == targets[:, :, None]
        mass = (attn[:, :, 1:] * matches).sum(-1)
        weight = gate * (1 - attn[:, :, 0])
        prob = (1 - weight) * (-vocab_nll).exp() + gate * mass
        nll = -prob.clamp_min(torch.finfo(prob.dtype).tiny).log()
        return nll, vocab_nll.detach(), weight.detach(), mass.detach().gt(0)

    def forward(self, input_ids, attention_mask=None, position_ids=None, labels=None,
                past_key_values=None, logits_to_keep=0, **kwargs):
        """Distribución completa para HF y lm-eval, sin caché incremental."""
        if past_key_values is not None:
            raise ValueError("La copia necesita el prefijo completo. Usa use_cache=False.")
        if self.config.copy_dim:
            logits, log_z, gate, attn = self.components(input_ids, attention_mask, position_ids)
            weight = gate * (1 - attn[:, :, 0])
            prob = (logits - log_z.unsqueeze(-1)).exp() * (1 - weight.unsqueeze(-1))
            indices = input_ids[:, None, :].expand_as(attn[:, :, 1:])
            prob.scatter_add_(-1, indices, attn[:, :, 1:] * gate.unsqueeze(-1))
            log_p = prob.clamp_min(torch.finfo(prob.dtype).tiny).log()
        else:
            _, logits, log_z = self.vocabulary(input_ids, attention_mask, position_ids)
            log_p = logits - log_z.unsqueeze(-1)
        loss = None
        if labels is not None:
            loss = F.nll_loss(log_p[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        return CausalLMOutput(logits=log_p[:, keep], loss=loss)


CopiaConfig.register_for_auto_class()
CopiaLM.register_for_auto_class("AutoModelForCausalLM")
