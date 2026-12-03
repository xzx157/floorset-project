"""Typed forward with the original operations and state-dict names."""
import math
from typing import Dict
import torch
from project.ml.initial_placement.experiments.versions.v020_refined_reference.model import PlacementTransformer

class ScriptableTransformer(PlacementTransformer):
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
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
