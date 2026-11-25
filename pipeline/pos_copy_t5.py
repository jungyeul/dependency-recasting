"""T5 with joint generation/copy scoring and monotonic source-POS pointers.

CopyNet-style prediction uses a shared normalizer for generation and copying.
T5 supplies the encoder and decoder. POS copy positions advance in source order.
"""
from pathlib import Path
import json

import torch
from torch import nn
from torch.nn import functional as F

from .tree_linearization import TreeGrammar, relation_parts


class POSCopyT5(nn.Module):
    def __init__(self, backbone, tokenizer, relations, ua_only=False):
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.relations = tuple(sorted(relations))
        self.ua_only = ua_only
        self.structural = [sign + label for sign in ('(', ')') for label in self.relations] + ['</s>']
        self.actions = self.structural + ['<copy-pos>']
        self.action_index = {name: i for i, name in enumerate(self.actions)}
        self.copy_index = len(self.structural)
        self.structural_ids = [tokenizer.eos_token_id if t == '</s>' else tokenizer.convert_tokens_to_ids(t)
                               for t in self.structural]
        self.copy_projection = nn.Linear(backbone.config.d_model, backbone.config.d_model, bias=False)

    def scores(self, hidden, encoder, copy_positions, copied, lengths):
        scaled = hidden * self.backbone.config.d_model ** -0.5
        ids = torch.tensor(self.structural_ids, device=hidden.device)
        generated = F.linear(scaled, self.backbone.lm_head.weight.index_select(0, ids))
        indices = copy_positions.gather(1, copied.clamp_max(copy_positions.shape[1] - 1))
        source = encoder.gather(1, indices.unsqueeze(-1).expand(-1, -1, encoder.shape[-1]))
        copying = (torch.tanh(self.copy_projection(source)) * scaled).sum(dim=-1)
        copying = copying.masked_fill(copied >= lengths.unsqueeze(1), float('-inf'))
        return torch.cat((generated, copying.unsqueeze(-1)), dim=-1)

    def forward(self, input_ids, attention_mask, decoder_input_ids, copy_positions, copied, lengths):
        encoder = self.backbone.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                        return_dict=True).last_hidden_state
        decoder = self.backbone.decoder(input_ids=decoder_input_ids, encoder_hidden_states=encoder,
                                        encoder_attention_mask=attention_mask, use_cache=False,
                                        return_dict=True).last_hidden_state
        return self.scores(decoder, encoder, copy_positions, copied, lengths)

    @torch.inference_mode()
    def generate_trees(self, rows, device, batch_size):
        if self.ua_only:
            active = [i for i, row in enumerate(rows) if any(t.startswith('(') and relation_parts(t[1:])[0] == 'UA' for t in row['source'])]
            outputs = [list(row['source']) for row in rows]
            for index, tree in zip(active, self._generate_trees([rows[i] for i in active], device, batch_size), strict=True):
                outputs[index] = tree
            return outputs
        return self._generate_trees(rows, device, batch_size)

    def _generate_trees(self, rows, device, batch_size):
        self.eval()
        outputs = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            inputs = self.tokenizer.pad({'input_ids': [r['input_ids'] for r in batch]},
                                        padding=True, return_tensors='pt').to(device)
            encoder = self.backbone.encoder(**inputs, return_dict=True).last_hidden_state
            positions = torch.zeros((len(batch), max(len(r['pos']) for r in batch)),
                                    dtype=torch.long, device=device)
            lengths = torch.tensor([len(r['pos']) for r in batch], device=device)
            for i, row in enumerate(batch):
                positions[i, :len(row['pos'])] = torch.tensor(row['copy_positions'], device=device)
            grammars = [TreeGrammar(self.relations, r['source'], ua_only=self.ua_only) for r in batch]
            trees = [[] for _ in batch]
            done = [False] * len(batch)
            decoder_ids = torch.full((len(batch), 1), self.tokenizer.pad_token_id,
                                     dtype=torch.long, device=device)
            cache = None
            for _ in range(3 * max(len(r['pos']) for r in batch) + 1):
                decoded = self.backbone.decoder(input_ids=decoder_ids,
                    encoder_hidden_states=encoder, encoder_attention_mask=inputs['attention_mask'],
                    past_key_values=cache, use_cache=True, return_dict=True)
                cache = decoded.past_key_values
                copied = torch.tensor([[g.copied] for g in grammars], device=device)
                logits = self.scores(decoded.last_hidden_state, encoder, positions, copied, lengths)[:, -1]
                next_ids = []
                for i, grammar in enumerate(grammars):
                    if done[i]:
                        next_ids.append(self.tokenizer.pad_token_id)
                        continue
                    allowed = grammar.allowed()
                    indices = torch.tensor([self.action_index[a] for a in allowed], device=device)
                    choice = indices[logits[i].index_select(0, indices).argmax()].item()
                    token = grammar.advance(self.actions[choice])
                    if token == '</s>':
                        done[i] = True
                        next_ids.append(self.tokenizer.eos_token_id)
                    else:
                        trees[i].append(token)
                        next_ids.append(self.tokenizer.convert_tokens_to_ids(token))
                if all(done):
                    break
                decoder_ids = torch.tensor(next_ids, device=device).unsqueeze(1)
            if not all(done):
                raise RuntimeError('POS-copy tree decoding exceeded its exact length bound')
            outputs.extend(trees)
        return outputs

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(folder / 't5', safe_serialization=True)
        torch.save(self.copy_projection.state_dict(), folder / 'copy_projection.pt')
        (folder / 'copy.json').write_text(json.dumps({'relations': self.relations, 'structure': 'fixed-source-brackets-path', 'ua_only': self.ua_only}, indent=2) + '\n')

    @classmethod
    def load(cls, folder, tokenizer):
        from transformers import T5ForConditionalGeneration
        folder = Path(folder)
        metadata = json.loads((folder / 'copy.json').read_text())
        if metadata.get('structure') != 'fixed-source-brackets-path':
            raise ValueError('This checkpoint was not trained as a label-only editor')
        relations = metadata['relations']
        model = cls(T5ForConditionalGeneration.from_pretrained(folder / 't5', local_files_only=True),
                    tokenizer, relations, ua_only=metadata.get('ua_only', False))
        model.copy_projection.load_state_dict(torch.load(folder / 'copy_projection.pt', map_location='cpu',
                                                         weights_only=True))
        return model


def add_tree_tokens(tokenizer, backbone, relations, tags):
    from tokenizers import AddedToken
    symbols = sorted({sign + label for sign in ('(', ')') for label in relations} | set(tags))
    original = {symbol: tokenizer.encode(symbol, add_special_tokens=False) for symbol in symbols}
    old_size = len(tokenizer)
    tokenizer.add_tokens([AddedToken(t, normalized=False, special=False) for t in symbols])
    backbone.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    weight = backbone.get_input_embeddings().weight
    with torch.no_grad():
        for symbol in symbols:
            token_id = tokenizer.convert_tokens_to_ids(symbol)
            pieces = original[symbol]
            if token_id >= old_size and pieces:
                weight[token_id].copy_(weight[pieces].mean(dim=0))
            if tokenizer.encode(symbol, add_special_tokens=False) != [token_id]:
                raise ValueError(f'Tree symbol is not atomic: {symbol}')
