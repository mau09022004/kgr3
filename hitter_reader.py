import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from functools import partial

from bert.modeling_bert import BertEncoder, BertPreTrainedModel
from transformers.models.bert.configuration_bert import BertConfig


class HittERSubgraphReader(nn.Module):
    def __init__(self, n_entities, n_relations, args):
        super().__init__()

        self.n_entities = n_entities
        self.n_relations = n_relations
        self.embed_dim = args.embed_dim
        self.args = args
        self.label_smoothing = args.label_smoothing

        self.ent_embedding = nn.Embedding(n_entities, self.embed_dim)

        if args.add_inverse_rels:
            self.rel_embedding = nn.Embedding(n_relations * 2, self.embed_dim)
        else:
            self.rel_embedding = nn.Embedding(n_relations, self.embed_dim)

        # CLS tokens
        self.local_cls = nn.Parameter(torch.empty(1, 1, self.embed_dim))
        self.query_cls = nn.Parameter(torch.empty(1, 1, self.embed_dim))
        self.global_cls = nn.Parameter(torch.empty(1, 1, self.embed_dim))

        # Type embeddings
        # local edge tokens: CLS, head, relation, tail
        self.local_type_embeds = nn.Embedding(4, self.embed_dim)

        # query tokens: CLS, source entity, relation
        self.query_type_embeds = nn.Embedding(3, self.embed_dim)

        # global tokens: CLS_global, query_repr, edge_repr...
        self.global_type_embeds = nn.Embedding(3, self.embed_dim)

        self.local_layer_norm = nn.LayerNorm(self.embed_dim, eps=1e-12)
        self.query_layer_norm = nn.LayerNorm(self.embed_dim, eps=1e-12)
        self.global_layer_norm = nn.LayerNorm(self.embed_dim, eps=1e-12)

        local_config = BertConfig(
            0,
            hidden_size=self.embed_dim,
            num_hidden_layers=args.n_bert_layers,
            num_attention_heads=args.n_attn_heads,
            intermediate_size=1280,
            hidden_act="gelu",
            hidden_dropout_prob=args.hidden_dropout_prob,
            attention_probs_dropout_prob=args.attention_probs_dropout_prob,
            initializer_range=0.02,
        )

        query_config = BertConfig(
            0,
            hidden_size=self.embed_dim,
            num_hidden_layers=args.n_bert_layers,
            num_attention_heads=args.n_attn_heads,
            intermediate_size=1280,
            hidden_act="gelu",
            hidden_dropout_prob=args.hidden_dropout_prob,
            attention_probs_dropout_prob=args.attention_probs_dropout_prob,
            initializer_range=0.02,
        )

        global_config = BertConfig(
            0,
            hidden_size=self.embed_dim,
            num_hidden_layers=args.n_bert_layers,
            num_attention_heads=args.n_attn_heads,
            intermediate_size=1280,
            hidden_act="gelu",
            hidden_dropout_prob=args.hidden_dropout_prob,
            attention_probs_dropout_prob=args.attention_probs_dropout_prob,
            initializer_range=0.02,
        )

        # local encoder: encode each edge [CLS_edge, h, r, t]
        self.edge_atom_encoder = BertEncoder(local_config)
        self.edge_atom_encoder.config = local_config

        # query encoder: encode [CLS_query, source_entity, query_relation]
        self.query_encoder = BertEncoder(query_config)
        self.query_encoder.config = query_config

        # global encoder: encode [CLS_global, query_repr, edge_repr_1, ...]
        self.global_encoder = BertEncoder(global_config)
        self.global_encoder.config = global_config

        self.loss_fct = CrossEntropyLoss(
            ignore_index=-1,
            reduction="mean",
            label_smoothing=self.label_smoothing,
        )

        self.init_weights()

    def init_weights(self):
        nn.init.normal_(self.ent_embedding.weight.data, 0.0, 0.02)
        nn.init.normal_(self.rel_embedding.weight.data, 0.0, 0.02)

        nn.init.normal_(self.local_cls, std=0.02)
        nn.init.normal_(self.query_cls, std=0.02)
        nn.init.normal_(self.global_cls, std=0.02)

        nn.init.normal_(self.local_type_embeds.weight, std=0.02)
        nn.init.normal_(self.query_type_embeds.weight, std=0.02)
        nn.init.normal_(self.global_type_embeds.weight, std=0.02)

        self.edge_atom_encoder.apply(
            partial(BertPreTrainedModel._init_weights, self.edge_atom_encoder)
        )
        self.query_encoder.apply(
            partial(BertPreTrainedModel._init_weights, self.query_encoder)
        )
        self.global_encoder.apply(
            partial(BertPreTrainedModel._init_weights, self.global_encoder)
        )

    def _full_attention_mask(self, batch_size, seq_len, device):
        attn = torch.ones(batch_size, seq_len, seq_len, device=device)
        return (1.0 - attn.unsqueeze(1)) * -10000.0

    def _sequence_attention_mask(self, mask):
        """
        mask: [B, L], 1 = valid, 0 = pad
        return: [B, 1, 1, L]
        """
        return (1.0 - mask[:, None, None, :].float()) * -10000.0

    def forward(
        self,
        edge_ids=None,
        edge_mask=None,
        ent_ids=None,
        rel_ids=None,
        ent_masked_lm_labels=None,
        **kwargs,
    ):
        """
        edge_ids: [B, E, 3], each edge = [h, r, t]
        edge_mask: [B, E], 1 = real edge, 0 = padded edge
        ent_ids: [B], source/central entity
        rel_ids: [B], query relation
        ent_masked_lm_labels: [B], target entity label
        """

        device = ent_ids.device
        B, E, _ = edge_ids.size()

        # ============================================================
        # 1. Local edge encoder: [CLS_edge, h, r, t]
        # ============================================================

        h = edge_ids[:, :, 0]
        r = edge_ids[:, :, 1]
        t = edge_ids[:, :, 2]

        h_emb = self.ent_embedding(h)
        r_emb = self.rel_embedding(r)
        t_emb = self.ent_embedding(t)

        edge_tokens = torch.stack([h_emb, r_emb, t_emb], dim=2)
        # [B, E, 3, D]

        edge_tokens = edge_tokens.reshape(B * E, 3, self.embed_dim)

        local_cls = self.local_cls.expand(B * E, 1, self.embed_dim)
        edge_tokens = torch.cat([local_cls, edge_tokens], dim=1)
        # [B*E, 4, D]

        local_type_ids = torch.arange(4, device=device).unsqueeze(0).expand(B * E, 4)
        edge_tokens = edge_tokens + self.local_type_embeds(local_type_ids)

        edge_tokens = F.dropout(edge_tokens, p=0.6, training=self.training)
        edge_tokens = self.local_layer_norm(edge_tokens)

        local_attention_mask = self._full_attention_mask(B * E, 4, device)

        edge_hidden = self.edge_atom_encoder(
            edge_tokens,
            attention_mask=local_attention_mask,
            return_dict=False,
        )[0]

        edge_repr = edge_hidden[:, 0]
        edge_repr = edge_repr.reshape(B, E, self.embed_dim)
        # [B, E, D]

        # ============================================================
        # 2. Query encoder: [CLS_query, source_entity, query_relation]
        # ============================================================

        src_emb = self.ent_embedding(ent_ids)
        rel_emb = self.rel_embedding(rel_ids)

        query_tokens = torch.stack([src_emb, rel_emb], dim=1)
        # [B, 2, D]

        query_cls = self.query_cls.expand(B, 1, self.embed_dim)
        query_tokens = torch.cat([query_cls, query_tokens], dim=1)
        # [B, 3, D]

        query_type_ids = torch.arange(3, device=device).unsqueeze(0).expand(B, 3)
        query_tokens = query_tokens + self.query_type_embeds(query_type_ids)

        query_tokens = F.dropout(query_tokens, p=0.6, training=self.training)
        query_tokens = self.query_layer_norm(query_tokens)

        query_attention_mask = self._full_attention_mask(B, 3, device)

        query_hidden = self.query_encoder(
            query_tokens,
            attention_mask=query_attention_mask,
            return_dict=False,
        )[0]

        query_repr = query_hidden[:, 0]
        # [B, D]

        # ============================================================
        # 3. Global encoder: [CLS_global, query_repr, edge_repr_1, ...]
        # ============================================================

        global_cls = self.global_cls.expand(B, 1, self.embed_dim)

        global_tokens = torch.cat(
            [
                global_cls,
                query_repr.unsqueeze(1),
                edge_repr,
            ],
            dim=1,
        )
        # [B, 2 + E, D]

        global_type_ids = torch.zeros(B, 2 + E, dtype=torch.long, device=device)
        global_type_ids[:, 0] = 0  # global CLS
        global_type_ids[:, 1] = 1  # query repr
        global_type_ids[:, 2:] = 2  # edge reprs

        global_tokens = global_tokens + self.global_type_embeds(global_type_ids)

        global_tokens = F.dropout(global_tokens, p=0.6, training=self.training)
        global_tokens = self.global_layer_norm(global_tokens)

        global_mask = torch.cat(
            [
                torch.ones(B, 2, dtype=edge_mask.dtype, device=device),
                edge_mask.to(device),
            ],
            dim=1,
        )
        # [B, 2 + E]

        global_attention_mask = self._sequence_attention_mask(global_mask)

        global_hidden = self.global_encoder(
            global_tokens,
            attention_mask=global_attention_mask,
            return_dict=False,
        )[0]

        final_repr = global_hidden[:, 0]
        # [B, D]

        # ============================================================
        # 4. Entity ranking head
        # ============================================================

        all_ent_emb = self.ent_embedding.weight
        all_ent_emb = F.dropout(all_ent_emb, p=0.6, training=self.training)

        ent_logits = torch.mm(final_repr, all_ent_emb.transpose(1, 0))
        entity_pred = torch.argmax(ent_logits, dim=-1)

        loss = self.loss_fct(
            ent_logits.view(-1, ent_logits.size(-1)),
            ent_masked_lm_labels.view(-1),
        )

        return {
            "loss": loss,
            "ent_logits": ent_logits,
            "entity_pred": entity_pred,
        }