"""Relation-biased Transformer encoder and constraint-query decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .input import FEATURE_DIM, RELATION_DIM

DEFAULT_CONFIG = dict(width=512, heads=8, encoder_layers=12, decoder_layers=4, feedforward=2048)


class EncoderLayer(nn.Module):
    def __init__(self, width, heads, feedforward):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.attention_output = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, feedforward), nn.GELU(), nn.Linear(feedforward, width))

    def forward(self, x, bias):
        b, t, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        message = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.attention_output(message.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.norm2(x))


class PlacementTransformer(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = dict(DEFAULT_CONFIG if config is None else config)
        width, heads, feedforward = [self.config[k] for k in ('width', 'heads', 'feedforward')]
        self.features = nn.Linear(FEATURE_DIM, width)
        self.types = nn.Embedding(5, width)
        self.relations = nn.Linear(RELATION_DIM, heads, bias=False)
        self.encoder = nn.ModuleList(EncoderLayer(width, heads, feedforward) for _ in range(self.config['encoder_layers']))
        layer = nn.TransformerDecoderLayer(width, heads, feedforward, dropout=0, activation='gelu', batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, self.config['decoder_layers'], norm=nn.LayerNorm(width))
        self.query_type = nn.Embedding(5, width)
        self.center = nn.Linear(width, 2)
        self.ratio = nn.Linear(width, 1)
        self.direction_q = nn.Linear(width, 4 * 32)
        self.direction_k = nn.Linear(width, 4 * 32)
        self.contact_q = nn.Linear(width, 32)
        self.contact_k = nn.Linear(width, 32)
        nn.init.normal_(self.center.weight, std=0.01)
        nn.init.constant_(self.center.bias, 0.5)
        nn.init.zeros_(self.ratio.bias)

    def forward(self, batch):
        x = self.features(batch['features']) + self.types(batch['kinds'])
        bias = self.relations(batch['relations']).permute(0, 3, 1, 2)
        bias = bias.masked_fill(batch['padding'][:, None, None, :], float('-inf'))
        for layer in self.encoder:
            x = layer(x, bias.to(x.dtype))
        n = batch['valid'].shape[1]
        # Pins and constraint groups remain encoder memory; only modules need
        # positional queries. Shared shape parameters read their group token.
        queries = x[:, :n] + self.query_type(batch['kinds'][:, :n])
        modules = self.decoder(queries, x, tgt_key_padding_mask=~batch['valid'], memory_key_padding_mask=batch['padding'])
        q = self.direction_q(modules).reshape(len(x), n, 4, 32)
        k = self.direction_k(modules).reshape(len(x), n, 4, 32)
        directions = torch.einsum('bidr,bjdr->bijd', q, k) / math.sqrt(32)
        contacts = self.contact_q(modules) @ self.contact_k(modules).transpose(1, 2) / math.sqrt(32)
        contacts = (contacts + contacts.transpose(1, 2)) / 2
        return dict(centers=self.center(modules).float(), log_ratios=self.ratio(x).squeeze(-1).float(),
                    directions=directions.float(), contacts=contacts.float())
