"""Predicted UPOS for editor leaves; no gold POS annotations are read."""
from pathlib import Path
import gc

from .common import read_json, sha256, write_json
from .data import preterminals

UPOS = frozenset(('ADJ', 'ADP', 'ADV', 'AUX', 'CCONJ', 'DET', 'INTJ', 'NOUN',
                  'NUM', 'PART', 'PRON', 'PROPN', 'PUNCT', 'SCONJ', 'SYM', 'VERB', 'X'))


def replace_pos(tree, tags):
    points = list(preterminals(tree))
    if len(points) != len(tags) or any(tag not in UPOS for tag in tags):
        raise ValueError('Predicted UPOS must supply one universal tag per source word')
    for point, tag in zip(points, tags, strict=True):
        point.label = tag
    return tree


class PredictedUPOS:
    """Reuse a POS tagger across splits and cache its word-only predictions."""
    def __init__(self, lang, resources, package, device):
        self.lang, self.resources = lang, Path(resources).resolve()
        self.package, self.device = package, device
        self.pipeline = None

    def tags(self, tree_file, cache):
        config = dict(tree_sha256=sha256(tree_file), lang=self.lang,
                      resources=str(self.resources), package=self.package, device=self.device,
                      source='stanza-predicted-upos')
        if cache.is_file():
            saved = read_json(cache)
            if saved['configuration'] != config:
                raise ValueError(f'UPOS cache settings changed: {cache}')
            sequences = saved['tags']
        else:
            import stanza
            from stanza.models.constituency import tree_reader
            from stanza.models.constituency.utils import retag_trees
            if self.pipeline is None:
                self.pipeline = stanza.Pipeline(lang=self.lang, dir=str(self.resources),
                    processors='tokenize,pos', tokenize_pretokenized=True,
                    package={'pos': self.package}, device=self.device,
                    download_method='reuse_resources', verbose=False)
            # Stanza retag_trees sends only surface words to the POS tagger.
            trees = tree_reader.read_treebank(str(tree_file))
            tagged = retag_trees(trees, [self.pipeline], xpos=False)
            sequences = [[node.label for node in tree.yield_preterminals()] for tree in tagged]
            write_json(cache, dict(configuration=config, tags=sequences,
                                   stanza_version=stanza.__version__))
        if any(not tags or any(tag not in UPOS for tag in tags) for tags in sequences):
            raise ValueError('UPOS prediction contains missing or non-universal tags')
        return sequences

    def close(self):
        self.pipeline = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
