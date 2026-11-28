"""Identity deduplication preserves every correction and language weight."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from pipeline.common import write_json, read_json
from pipeline.identity_once import prepare

S='(root (dep NOUN )dep VERB )root'
T='(root (obj NOUN )obj VERB )root'


class IdentityOnceTests(unittest.TestCase):
    def source(self,root,corpora):
        editor=root/'original';editor.mkdir();rows=[]
        for n,corpus in enumerate(corpora):
            for i in range(2):rows.append(dict(group=f'{corpus}/td/seed_1111',sentence=i+1,source=S,target=S,pos=['NOUN','VERB']))
            for i in range(n+1):rows.append(dict(group=f'{corpus}/td/seed_1111',sentence=i+3,source=S,target=T,pos=['NOUN','VERB']))
        for split in ['train','dev','test']:
            (editor/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
        write_json(editor/'PREPARED.json',dict(counts={},coverage=dict(train=dict(prepared_pairs=len(rows)))))
        write_json(editor/'tree-config.json',dict(pos='upos'))
        return editor,rows

    def test_global_identities_once_corrections_all_and_equal_languages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);corpora=[f'c{i}' for i in range(9)];editor,old=self.source(root,corpora)
            prepare('generic',editor,root/'new',generic=True)
            new=[json.loads(l) for l in (root/'new/train.jsonl').read_text().splitlines()]
            self.assertEqual(sum(r['source']==r['target'] for r in new),1)
            self.assertEqual(Counter((r['source'],r['target']) for r in old if r['source']!=r['target']),
                             Counter((r['source'],r['target']) for r in new if r['source']!=r['target']))
            report=read_json(root/'new/DATASET.json')
            values=list(report['weighted_language_contributions'].values())
            self.assertAlmostEqual(max(values),min(values))
            self.assertAlmostEqual(sum(r['training_weight'] for r in new),len(new))
            self.assertEqual((root/'new/dev.jsonl').read_bytes(),(editor/'dev.jsonl').read_bytes())
            self.assertFalse((root/'new/dev.jsonl').is_symlink())
            with self.assertRaises(FileExistsError):prepare('generic',editor,root/'new',True)

    def test_language_pairs_have_unit_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);editor,_=self.source(root,['en_ewt'])
            prepare('en_ewt',editor,root/'new')
            new=[json.loads(l) for l in (root/'new/train.jsonl').read_text().splitlines()]
            self.assertEqual(len(new),2)
            self.assertTrue(all(r['training_weight']==1 for r in new))


if __name__=='__main__':unittest.main()
