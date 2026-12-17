"""Fresh shared inputs, frozen POS import, and all-method direct preparation."""
import contextlib
import io
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from urllib.parse import unquote

from pipeline.common import read_json, sha256, write_json
from pipeline.inputs import prepare, load_pos_inputs, SPLITS
from pipeline.import_pos import import_cache
from pipeline.shared_data import export, aligned_rows, bundle_record, read_jsonl
from pipeline.dependency import parse_conllu, TreeValidationError

GOLD = '''# sent_id = normalization
1-2\tjoined\t_\t_\t_\t_\t_\t_\t_\t_
1\t-LRB-\t_\tPUNCT\t-LRB-\t_\t2\tpunct\t_\t_
2\tbook\t_\tNOUN\tNN\t_\t0\troot\t_\t_
2.1\tempty\t_\tNOUN\tNN\t_\t_\t_\t2:dep\t_
3\t*E*\t_\tNOUN\tNN\t_\t2\tdep\t_\t_
4\ta b\t_\tNOUN\tNN\t_\t2\tdep\t_\t_

'''
CROSSING = '''# sent_id = crossing
1\tA\t_\tNOUN\t_\t_\t3\tobj\t_\t_
2\tB\t_\tAUX\t_\t_\t4\taux\t_\t_
3\tC\t_\tVERB\t_\t_\t4\tadvcl\t_\t_
4\tD\t_\tVERB\t_\t_\t0\troot\t_\t_

'''


def fixture(root, corpus='toy'):
    encoder = root / 'encoder'; encoder.mkdir()
    (encoder / 'config.json').write_text('{}')
    (encoder / 'model.safetensors').write_bytes(b'encoder fixture, not model weights')
    resources = root / 'resources'
    for kind in ('pretrain', 'tokenize'):
        p = resources / 'en' / kind / 'toy.pt'; p.parent.mkdir(parents=True)
        p.write_bytes(b'resource fixture')
    write_json(resources / 'resources.json', dict(en=dict(packages=dict(default=dict(tokenize='toy')),
                                                        tokenize=dict(toy=dict(dependencies=[])))))
    sources = {}
    for split in SPLITS:
        p = root / (split + '.conllu')
        p.write_text(GOLD + CROSSING + (CROSSING if split == 'train' else ''))
        sources[split] = p
    pos_encoder = root / 'pos_encoder'
    if corpus == 'en_penn':
        pos_encoder.mkdir(); (pos_encoder / 'config.json').write_text('{}')
    spec = prepare(corpus, 'en', sources, root / 'run', encoder,
                   dict(pretrain=resources / 'en/pretrain/toy.pt'),
                   pos_transformer=pos_encoder if corpus == 'en_penn' else None)
    return spec, resources, encoder


def pos_cache(root, spec, encoded=False):
    source = root / 'source_pos'; source.mkdir()
    (source / 'best.pt').write_bytes(b'checkpoint fixture, not model weights')
    artifacts = {'best.pt': sha256(source / 'best.pt')}
    for split in SPLITS:
        gold, records = [], []
        for row in load_pos_inputs(spec, split):
            tokens = [[w if encoded else {'(': '-LRB-', ')': '-RRB-'}.get(w, w),
                       t if encoded else unquote(t)] for w, t in row['tokens']]
            for i, (word, tag) in enumerate(tokens, 1):
                gold.append('\t'.join([str(i), word, '_', '_', tag, '_', '_', '_', '_', '_']))
            gold.append('')
            records.append(dict(id=row['id'], tokens=[[w, 'VB' if w == 'book' else t] for w, t in tokens]))
        (source / (split + '.gold.conllu')).write_text('\n'.join(gold) + '\n')
        p = source / (split + '.predicted.jsonl')
        p.write_text(''.join(json.dumps(r) + '\n' for r in records)); artifacts[p.name] = sha256(p)
    write_json(source / 'ready.json', dict(status='complete', seed=1111, smoke=False, artifacts=artifacts,
                                          label_format='protected-xpos-v1' if encoded else 'raw'))
    return source


class SharedInputTests(unittest.TestCase):
    def test_inputs_preserve_duplicates_boundaries_fallback_and_escaping(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec, _, _ = fixture(Path(tmp))
            rows = load_pos_inputs(spec, 'train')
            self.assertEqual(spec['splits']['train'], dict(sentences=3, tokens=12))
            self.assertEqual(rows[1]['tokens'], rows[2]['tokens'])
            self.assertEqual(rows[0]['tokens'], [['(', '%2DLRB%2D'], ['book', 'NN'],
                                                ['%2AE%2A', 'NN'], ['a%0020b', 'NN']])
            self.assertEqual(rows[1]['tokens'][0], ['A', 'NOUN'])
            self.assertTrue(all(set(row) == {'id', 'tokens'} for row in rows))
            Path(spec['sources']['test']).write_text(GOLD)
            with self.assertRaises(ValueError): load_pos_inputs(spec, 'test')

    def test_raw_and_encoded_pos_caches_preserve_predictions(self):
        for encoded in (False, True):
            with self.subTest(encoded=encoded), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); spec, _, _ = fixture(root)
                source = pos_cache(root, spec, encoded)
                saved = import_cache(spec, source, root / 'run/pos')
                row = read_jsonl(root / 'run/pos/test.predicted.jsonl')[0]
                self.assertEqual(row['tokens'][0], ['(', '%2DLRB%2D'])
                self.assertEqual(row['tokens'][1], ['book', 'VB'])
                self.assertEqual(saved['artifacts']['best.pt'], sha256(source / 'best.pt'))
                self.assertEqual(import_cache(spec, source, root / 'run/pos'), saved)
                reused = import_cache(spec, root / 'run/pos', root / 'second_project_pos')
                self.assertEqual(reused['artifacts']['best.pt'], saved['artifacts']['best.pt'])
                self.assertEqual(read_jsonl(root / 'second_project_pos/test.predicted.jsonl'),
                                 read_jsonl(root / 'run/pos/test.predicted.jsonl'))

    def test_pos_import_rejects_changed_gold_and_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); spec, _, _ = fixture(root); source = pos_cache(root, spec)
            p = source / 'test.gold.conllu'; p.write_text(p.read_text().replace('\tNN\t', '\tVBD\t'))
            with self.assertRaises(ValueError): import_cache(spec, source, root / 'destination')
            self.assertFalse((root / 'destination').exists())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); spec, _, _ = fixture(root); source = pos_cache(root, spec)
            (source / 'best.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError): import_cache(spec, source, root / 'destination')

    def test_export_masks_syntax_and_preserves_gold_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); spec, resources, _ = fixture(root)
            import_cache(spec, pos_cache(root, spec), root / 'run/pos')
            bundle = root / 'shared'; record = export(root / 'run/input_spec.json', bundle, resources)
            self.assertEqual(record, bundle_record(bundle, 'toy'))
            self.assertEqual((bundle / record['gold']['train']).read_bytes(), Path(spec['sources']['train']).read_bytes())
            rows = (bundle / 'datasets/toy/inputs/test.conllu').read_text().splitlines()
            word = next(line.split('\t') for line in rows if line.startswith('2\t'))
            self.assertEqual(word[2:9], ['_', '_', 'VB', '_', '_', '_', '_'])
            self.assertTrue(any(line.startswith('1-2\t') for line in rows))
            self.assertTrue(any(line.startswith('2.1\t') for line in rows))
            self.assertFalse(any(p.is_symlink() for p in bundle.rglob('*')))
            with self.assertRaises(FileExistsError): export(root / 'run/input_spec.json', bundle, resources)

    def test_ptb_keeps_separate_pos_encoder_and_bundle_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); spec, resources, _ = fixture(root, 'en_penn')
            import_cache(spec, pos_cache(root, spec), root / 'run/pos')
            record = export(root / 'run/input_spec.json', root / 'penn', resources)
            self.assertEqual(record['gold']['train'], 'data/dependency/en/train.conllu')
            self.assertEqual(record['predictions']['train'], 'inputs/recasting/en/train.predicted.jsonl')
            self.assertNotEqual(record['pos_encoder'], record['transformer'])

    def test_invalid_heads_raise_tree_validation_error(self):
        bad = '1\ta\t_\tX\tX\t_\t2\tdep\t_\t_\n2\tb\t_\tX\tX\t_\t9\tdep\t_\t_\n3\tc\t_\tX\tX\t_\t0\troot\t_\t_\n'
        with self.assertRaises(TreeValidationError): parse_conllu(bad)

    @unittest.skipUnless(os.environ.get('DISCONTINUOUS_REPO'), 'Requires the pinned backend')
    def test_full_preparation_for_all_methods(self):
        from pipeline.discontinuous.prepare import prepare as prepare_parsers
        from pipeline.discontinuous.records import load_cache
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); spec, resources, _ = fixture(root)
            import_cache(spec, pos_cache(root, spec), root / 'run/pos')
            export(root / 'run/input_spec.json', root / 'shared', resources)
            with contextlib.redirect_stdout(io.StringIO()):
                prepare_parsers(root / 'shared', 'toy', os.environ['DISCONTINUOUS_REPO'], root / 'parsers')
            from pipeline.discontinuous import METHODS
            for method in METHODS:
                ready = read_json(root / 'parsers' / method / 'READY.json')
                self.assertEqual(ready['splits']['train']['sentences'], 3)
                self.assertEqual(ready['splits']['train']['nonprojective'], 2)
                self.assertEqual(ready['splits']['train']['discontinuous'], 2)
                self.assertEqual(len(load_cache(root / 'parsers' / method / 'train.pkl')), 3)


@unittest.skipUnless(importlib.util.find_spec('stanza'), 'Requires Stanza')
class StanzaInputTests(unittest.TestCase):
    def test_pos_inference_document_has_words_only(self):
        from pipeline.shared_pos import document
        pairs = [[('book', 'NN'), ('flies', 'VBZ')]]
        gold = document(pairs, True); inference = document(pairs, False)
        self.assertEqual([w.xpos for w in gold.sentences[0].words], ['NN', 'VBZ'])
        self.assertTrue(all(w.xpos is None and w.upos is None and w.head is None and w.deprel is None
                            for w in inference.sentences[0].words))
