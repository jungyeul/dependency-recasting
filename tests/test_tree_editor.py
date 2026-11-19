"""Regression checks for paired labels, ordered POS copies, and word recovery."""
from pathlib import Path
import json
import random
import tempfile
import unittest

from pipeline.data import read_tree
from pipeline.tree_linearization import linearize, pos_yield, restore, TreeGrammar, skeleton

SOURCE = '(ROOT (root (compound (compound (NNP UNITED)) (NNP PRESS)) (NNP INTERNATIONAL)))'
GOLD = '(ROOT (root (compound (amod (NNP UNITED)) (NNP PRESS)) (NNP INTERNATIONAL)))'
EXPECTED_SOURCE = '(root (compound (compound NNP )compound NNP )compound NNP )root'
EXPECTED_TARGET = '(root (compound (amod NNP )amod NNP )compound NNP )root'


class TreeFormatTest(unittest.TestCase):
    def test_requested_example_and_word_restoration(self):
        source = read_tree(SOURCE)
        self.assertEqual(' '.join(linearize(source)), EXPECTED_SOURCE)
        tokens = linearize(read_tree(GOLD), pos=pos_yield(linearize(source)))
        self.assertEqual(' '.join(tokens), EXPECTED_TARGET)
        self.assertEqual(str(restore(tokens, source)), GOLD)

    def test_target_copies_predicted_pos(self):
        gold = read_tree(GOLD.replace('(NNP UNITED)', '(JJ UNITED)'))
        source = read_tree(SOURCE)
        tokens = linearize(gold, pos=pos_yield(linearize(source)))
        self.assertEqual(' '.join(tokens), EXPECTED_TARGET)

    def test_rejects_pos_and_bracket_changes(self):
        tokens = EXPECTED_TARGET.split()
        cases = [tokens[:-1], [*tokens, 'NNP'],
                 [t.replace(')amod', ')compound') for t in tokens],
                 [t if t != 'NNP' else 'NN' for t in tokens]]
        for bad in cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                restore(bad, read_tree(SOURCE))

    def test_grammar_keeps_all_repeated_pos_in_order(self):
        random.seed(1111)
        for _ in range(80):
            grammar = TreeGrammar(['root', 'compound', 'amod'], EXPECTED_SOURCE.split())
            tokens = []
            for _ in range(10):
                token = grammar.advance(random.choice(grammar.allowed()))
                if token == '</s>':
                    break
                tokens.append(token)
            self.assertTrue(grammar.complete)
            self.assertEqual(len(tokens), 9)
            self.assertEqual(skeleton(tokens), skeleton(EXPECTED_SOURCE.split()))
            restore(tokens, read_tree(SOURCE))

    def test_penn_examples(self):
        examples = [
            ('PTB',
             '(ROOT (root (NNS w1) (dep (nummod (CD w2)) (CD w3)) (punct (. w4))))',
             '(ROOT (root (NNS w1) (nummod (compound (CD w2)) (CD w3)) (punct (. w4))))',
             '(root NNS (dep (nummod CD )nummod CD )dep (punct . )punct )root',
             '(root NNS (nummod (compound CD )compound CD )nummod (punct . )punct )root'),
            ('CTB',
             '(ROOT (root (ADV (NMOD (NMOD (NNP w1)) (NN w2)) (NN w3)) (AUX (BB w4)) (VV w5)))',
             '(ROOT (root (ADV (NMOD (NMOD (NNP w1)) (NN w2)) (NN w3)) (AUX (BB w4)) (VV w5)))',
             '(root (ADV (NMOD (NMOD NNP )NMOD NN )NMOD NN )ADV (AUX BB )AUX VV )root',
             '(root (ADV (NMOD (NMOD NNP )NMOD NN )NMOD NN )ADV (AUX BB )AUX VV )root'),
        ]
        for corpus, prediction, gold, source_text, target_text in examples:
            with self.subTest(corpus=corpus):
                tree = read_tree(prediction)
                source = linearize(tree)
                target = linearize(read_tree(gold), pos=pos_yield(source))
                self.assertEqual(' '.join(source), source_text)
                self.assertEqual(' '.join(target), target_text)
                self.assertEqual(pos_yield(source), pos_yield(target))
                self.assertEqual(str(restore(target, tree)), gold)

    def test_rejects_changed_bracketing_and_path_markers(self):
        flat = '(root (compound NNP )compound (compound NNP )compound NNP )root'.split()
        with self.assertRaises(ValueError):
            restore(flat, read_tree(SOURCE))
        marked = read_tree('(ROOT (root (obj↑ (NN a)) (obl↓ (NN b)) (VB c)))')
        tokens = linearize(marked)
        with self.assertRaises(ValueError):
            restore([t.replace('obj↑', 'obj') for t in tokens], marked)
        grammar = TreeGrammar(['root', 'obj↑', 'obl↓', 'nsubj↑', 'obj'], tokens)
        grammar.advance('(root')
        self.assertIn('(nsubj↑', grammar.allowed())
        self.assertNotIn('(obj', grammar.allowed())

    def test_label_changes_preserve_deprojectivized_heads(self):
        from pipeline.path import parse_conllu, projectivize_path
        from pipeline.data import to_surface_tree
        from pipeline.constraints import recover_without_fixing
        from pipeline.tree_linearization import relabel
        text = ('1\ta\t_\tNOUN\tNN\t_\t3\tobj\t_\t_\n'
                '2\tb\t_\tNOUN\tNN\t_\t4\tobl\t_\t_\n'
                '3\tc\t_\tVERB\tVB\t_\t0\troot\t_\t_\n'
                '4\td\t_\tNOUN\tNN\t_\t3\txcomp\t_\t_\n\n')
        template = parse_conllu(text)[0]
        source = to_surface_tree(projectivize_path(template).encoded, 'xpos')
        baseline, *_ = recover_without_fixing(source, template)
        labels = {i: 'root' if head == 0 else 'dep' for i, head in baseline.heads.items()}
        edited = relabel(source, labels)
        result, *_ = recover_without_fixing(restore(linearize(edited), source), template)
        self.assertEqual(result.heads, baseline.heads)
        self.assertEqual(result.deprels, labels)


class TreePairPoolTest(unittest.TestCase):
    def test_pool_all_seeds_and_keep_incorrect_heads(self):
        from pipeline.data import prepare_split
        from pipeline.ud_tree_editor import load_split, prepare_files, vocabulary
        # Synthetic sentences are generated in a temporary directory.
        sentence = ('1\ta\t_\tNOUN\tNN\t_\t2\tnsubj\t_\t_\n'
                    '2\tb\t_\tVERB\tVB\t_\t0\troot\t_\t_\n'
                    '3\tc\t_\tNOUN\tNN\t_\t2\tobj\t_\t_\n\n')
        wrong_heads = '(ROOT (root (nsubj (NN a)) (obj (VB b)) (NN c)))'
        correct_heads = '(ROOT (root (obj (NN a)) (VB b) (nsubj (NN c))))'
        seeds = [1111, 2222, 3333]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            gold = root / 'gold.conllu'
            gold.write_text(sentence * 2)
            prepared = root / 'prepared'
            prepare_split(gold, prepared, 'test', 'xpos')
            beam = root / 'beam'
            for system in ['td', 'bu']:
                for seed in seeds:
                    directory = beam / system / f'seed_{seed}' / 'beam4'
                    directory.mkdir(parents=True)
                    (directory / 'run.json').write_text(json.dumps(dict(
                        status='complete', checkpoint_condition='constrained', beam_width=4)))
                    rows = [dict(sentence=1, tree=wrong_heads),
                            dict(sentence=2, tree=correct_heads if system == 'td' else None)]
                    (directory / 'test.raw.jsonl').write_text(
                        ''.join(json.dumps(row) + '\n' for row in rows))
                    (directory / 'test.metrics.json').write_text(json.dumps(dict(
                        completed_sentences=2 if system == 'td' else 1)))
            data = load_split(beam, None, 'test', gold, prepared / 'test.mrg', ['td', 'bu'], seeds)
            self.assertEqual(sum(len(rows) for rows, _ in data['groups'].values()), 9)
            row = data['groups']['td/seed_1111'][0][0]
            self.assertEqual(row['heads'], {1: 3, 2: 3, 3: 0})
            self.assertEqual(row['target'], row['source'])
            labeled = data['groups']['td/seed_1111'][0][1]
            self.assertEqual(' '.join(labeled['target']),
                             '(root (nsubj NN )nsubj VB (obj NN )obj )root')
            self.assertEqual(skeleton(labeled['target']), skeleton(labeled['source']))
            output = root / 'editor'
            output.mkdir()
            relations, tags = vocabulary(prepared / 'test.mrg', [data])
            prepare_files(output, dict(train=data), relations, tags)
            pairs = [json.loads(line) for line in (output / 'train.jsonl').read_text().splitlines()]
            self.assertEqual({row['group'] for row in pairs},
                             {f'{system}/seed_{seed}' for system in ['td', 'bu'] for seed in seeds})
            self.assertTrue(all(pos_yield(row['source'].split()) == row['pos']
                                == pos_yield(row['target'].split()) for row in pairs))

            upos = [['NOUN', 'VERB', 'NOUN']] * 2
            universal = load_split(beam, None, 'test', gold, prepared / 'test.mrg',
                                   ['td', 'bu'], seeds, upos)
            for rows, _ in universal['groups'].values():
                for row in rows:
                    self.assertEqual(pos_yield(row['source']), upos[0])
                    self.assertEqual(skeleton(row['source']), skeleton(row['target']))
            _, universal_tags = vocabulary(prepared / 'test.mrg', [universal], 'upos')
            self.assertNotIn('NN', universal_tags)
            self.assertIn('NOUN', universal_tags)
            eval_row = dict(universal['groups']['td/seed_1111'][0][0])
            eval_row['target'] = [t.replace('nsubj', 'unseen:gold-only') for t in eval_row['target']]
            eval_data = dict(groups={'test': ([eval_row], {})})
            labels, _ = vocabulary(prepared / 'test.mrg', [eval_data], 'upos')
            self.assertFalse(any('unseen:gold' in label for label in labels))


            metadata = json.loads((output / 'PREPARED.json').read_text())
            self.assertEqual(metadata['coverage']['train'],
                             dict(expected_pairs=12, prepared_pairs=9, missing_predictions=3))



class GenericComparisonTest(unittest.TestCase):
    def test_equal_language_macro_and_partial_comparison(self):
        from pipeline.generic_tree_editor import summarize, compare_editors
        from pipeline.tree_linearization import FORMAT
        reports = {}
        for corpus, before, after in [('a', 80.0, 70.0), ('b', 50.0, 60.0)]:
            for system in ['td', 'bu']:
                reports[f'{corpus}/{system}/seed_1111'] = dict(uas_before=100.0, uas_after=100.0,
                    las_before=before, las_after=after, delta_uas_pp=0.0, delta_las_pp=after-before)
        summary = summarize(reports, ['a', 'b'], ['td', 'bu'], [1111])
        self.assertEqual(summary['macro']['td']['las_after'], 65.0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'generic'
            output.mkdir()
            (output / 'COMPLETE.json').write_text(json.dumps(dict(format=FORMAT, pos_type='upos',
                                                                 test=dict(summary=summary))))
            local = root / 'a'
            local.mkdir()
            specific = summary['per_treebank']['a']
            for system in ['td', 'bu']:
                specific[system]['las_after']['mean'] = 75.0
            (local / 'COMPLETE.json').write_text(json.dumps(dict(format=FORMAT, pos_type='upos',
                                                                test=dict(summary=specific))))
            rows = compare_editors([dict(corpus='a', editor=str(local)),
                                    dict(corpus='b', editor=str(root/'b'))], output)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]['generic_minus_language_specific'], -5.0)
            report = json.loads((output / 'comparison.json').read_text())
            self.assertEqual(report['pending'], ['b'])
            self.assertEqual(report['status'], 'partial')



class POSCopyModelTest(unittest.TestCase):
    def test_gradient_decoding_and_checkpoint_roundtrip(self):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration
        from pipeline.pos_copy_t5 import POSCopyT5, add_tree_tokens
        from pipeline.ud_tree_editor import collate, encode_rows
        torch.manual_seed(1111)
        torch.set_num_threads(2)
        symbols = ['<pad>', '</s>', '<unk>', 'root', 'compound', 'amod', 'NNP', '.', 'PRP%24']
        local = Tokenizer(models.WordLevel({token: i for i, token in enumerate(symbols)}, unk_token='<unk>'))
        local.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=local, pad_token='<pad>',
                                           eos_token='</s>', unk_token='<unk>')
        config = T5Config(vocab_size=len(tokenizer), d_model=16, d_ff=32, d_kv=8,
                          num_layers=1, num_decoder_layers=1, num_heads=2,
                          decoder_start_token_id=tokenizer.pad_token_id, dropout_rate=0.0)
        backbone = T5ForConditionalGeneration(config)
        relations = ['amod', 'compound', 'root']
        add_tree_tokens(tokenizer, backbone, relations, ['NNP', '.', 'PRP%24'])
        model = POSCopyT5(backbone, tokenizer, relations)
        rows = [dict(source=EXPECTED_SOURCE.split(), target=EXPECTED_TARGET.split(), pos=['NNP'] * 3),
                dict(source=['(root', '.', ')root'], target=['(root', '.', ')root'], pos=['.'])]
        data = {'groups': {'td/seed_1111': (rows, {})}}
        encode_rows(tokenizer, data)
        batch = collate(tokenizer, model, [(r, 1.0) for r in rows])
        labels, _ = batch.pop('labels'), batch.pop('weights')
        logits = model(**batch)
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(model.copy_projection.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.backbone.shared.weight.grad.abs().sum().item(), 0)
        generated = model.generate_trees(rows, torch.device('cpu'), 2)
        for row, tokens in zip(rows, generated):
            self.assertEqual(pos_yield(tokens), row['pos'])
        restore(generated[0], read_tree(SOURCE))
        restore(generated[1], read_tree('(ROOT (root (. word)))'))
        with tempfile.TemporaryDirectory() as folder:
            model.save(Path(folder))
            restored = POSCopyT5.load(Path(folder), tokenizer)
            self.assertEqual(restored.generate_trees(rows, torch.device('cpu'), 2), generated)


if __name__ == '__main__':
    unittest.main()
