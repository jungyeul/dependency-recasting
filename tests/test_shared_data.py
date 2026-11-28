"""Shared-data integrity, masking, and frozen-POS reuse checks."""
import json
from pathlib import Path
import tempfile
import unittest
from pipeline.common import write_json, read_json, sha256
from pipeline.shared_data import export, attach, aligned_rows, rewrite, SPLITS

GOLD = '# sent_id = toy\n1-2\tjoined\t_\t_\t_\t_\t_\t_\t_\t_\n1\t-LRB-\tgold\tPUNCT\t-LRB-\tGold=Yes\t2\tpunct\t2:punct\t_\n2\tbook\tgold\tNOUN\tNN\tGold=Yes\t0\troot\t0:root\t_\n2.1\tempty\tgold\tNOUN\tNN\t_\t_\t_\t2:dep\t_\n3\t*E*\tgold\tNOUN\tNN\t_\t2\tdep\t2:dep\t_\n4\ta b\tgold\tNOUN\tNN\t_\t2\tdep\t2:dep\t_\n\n'


def fixture(root, corpus='en_ewt'):
    run=root/'run';pos=run/'pos';pos.mkdir(parents=True)
    resources=root/'resources';encoder=root/'encoder';encoder.mkdir()
    (encoder/'config.json').write_text('{}');(encoder/'model.safetensors').write_bytes(b'encoder fixture')
    (encoder/'tokenizer.json').write_text('{}')
    for kind in ['pretrain','tokenize']:
        p=resources/'en'/kind/'toy.pt';p.parent.mkdir(parents=True);p.write_bytes(b'resource fixture')
    write_json(resources/'resources.json',dict(en=dict(packages=dict(default=dict(tokenize='toy')),tokenize=dict(toy=dict(dependencies=[])))))
    sources={};artifacts={};counts={}
    for split in SPLITS:
        p=root/(split+'.conllu');p.write_text(GOLD);sources[split]=str(p)
        p=pos/(split+'.predicted.jsonl')
        p.write_text(json.dumps(dict(id='cache-1',tokens=[['(','%2DLRB%2D'],['book','VB'],['%2AE%2A','NN'],['a%0020b','NN']]))+'\n')
        artifacts[p.name]=sha256(p);counts[split]=dict(sentences=1,tokens=4)
    (pos/'best.pt').write_bytes(b'POS checkpoint fixture');artifacts['best.pt']=sha256(pos/'best.pt')
    write_json(pos/'ready.json',dict(status='complete',seed=1111,smoke=False,artifacts=artifacts,splits=counts))
    spec=root/'spec.json';write_json(spec,dict(dataset=corpus,lang='en',out=str(run),sources=sources,
        transformer=str(encoder),resources=dict(pretrain=str(resources/'en/pretrain/toy.pt'),forward_charlm=None,backward_charlm=None)))
    return spec,resources,encoder


class SharedDataTests(unittest.TestCase):
    def test_export_preserves_gold_and_masks_supervision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);spec,res,_=fixture(root);bundle=root/'shared'
            record=export(spec,bundle,res)
            self.assertEqual(record['splits']['test']['tokens'],4)
            self.assertEqual((bundle/record['gold']['test']).read_text(),GOLD)
            self.assertFalse(any(p.is_symlink() for p in bundle.rglob('*')))
            rows=(bundle/'datasets/en_ewt/inputs/test.conllu').read_text().splitlines()
            word=next(l.split('\t') for l in rows if l.startswith('2\t'))
            self.assertEqual(word[2:9],['_','_','VB','_','_','_','_'])
            self.assertTrue(any(l.startswith('1-2\t') for l in rows))
            self.assertTrue(any(l.startswith('2.1\t') for l in rows))
            tagged=(bundle/'datasets/en_ewt/tagged/test.conllu').read_text()
            self.assertIn('\tVB\t_\t0\troot\t0:root',tagged)
            with self.assertRaises(FileExistsError):export(spec,bundle,res)

    def test_rejects_changed_model_and_word_order_before_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);spec,res,_=fixture(root)
            (root/'run/pos/best.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):export(spec,root/'shared',res)
            self.assertFalse((root/'shared').exists())
        with self.assertRaises(ValueError):
            list(aligned_rows([['1\ta\t_\t_\tX\t_\t0\troot\t_\t_']],
                              [dict(tokens=[['b','X']])]))

    def test_attach_copies_exact_tags_and_supports_both_parser_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);spec,res,_=fixture(root);bundle=root/'shared'
            export(spec,bundle,res)
            result=attach(bundle,'en_ewt',root/'new.json',root/'new')
            self.assertEqual(result['parser']['epochs'],10)
            self.assertEqual(result['parser']['seed'],1111)
            self.assertTrue(result['parser']['full_transformer_finetuning'])
            self.assertEqual(sha256(root/'new/pos/best.pt'),sha256(root/'run/pos/best.pt'))
            self.assertIn('(VB book)',(root/'new/data/test.mrg').read_text())
            self.assertEqual((bundle/'datasets/en_ewt/gold/test.conllu').read_text(),GOLD)
            with self.assertRaises(ValueError):attach(bundle,'en_ewt',bundle/'new.json',bundle/'new')
            with self.assertRaises(FileExistsError):attach(bundle,'en_ewt',root/'new.json',root/'new')

    def test_penn_export_requires_independent_pos_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);spec,res,encoder=fixture(root,'en_penn');bundle=root/'ptb'
            with self.assertRaises(ValueError):export(spec,bundle,res)
            record=export(spec,bundle,res,pos_encoder=encoder)
            self.assertEqual(record['gold']['train'],'data/dependency/en/train.conllu')
            self.assertEqual(record['predictions']['train'],'inputs/recasting/en/train.predicted.jsonl')
            result=attach(bundle,'en_penn',root/'penn.json',root/'penn-run')
            self.assertIn('bert-large-cased',result['transformer'])


if __name__=='__main__':unittest.main()
