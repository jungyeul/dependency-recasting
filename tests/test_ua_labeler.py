"""UA-only supervision, copy constraints, restoration and held-out preparation."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest

from pipeline.data import read_tree,preterminals
from pipeline.path import parse_conllu,conllu_blocks
from pipeline.tree_linearization import linearize,TreeGrammar,skeleton
from pipeline.ua_editor import make_row,assert_ua_only,evaluate

TEXT=('1\ta\t_\tNOUN\tNN\t_\t2\tnsubj\t_\t_\n'
      '2\tb\t_\tVERB\tVB\t_\t0\troot\t_\t_\n'
      '3\tc\t_\tNOUN\tNN\t_\t2\tobj\t_\t_\n\n')
SOURCE='(ROOT (root (UA (NN a)) (VB b) (dep (NN c))))'


class UATargetTests(unittest.TestCase):
    def test_only_ua_changes_even_when_an_existing_label_is_wrong(self):
        row=make_row(read_tree(SOURCE),parse_conllu(TEXT)[0],1,['NOUN','VERB','NOUN'])
        self.assertEqual(' '.join(row['target']),'(root (nsubj NOUN )nsubj VERB (dep NOUN )dep )root')
        self.assertEqual(row['ua_ids'],[1]);self.assertEqual(row['heads'],{1:2,2:0,3:2})
        self.assertEqual(skeleton(row['source']),skeleton(row['target']))
        self.assertNotIn('a',row['source']);self.assertEqual(row['source'].count('NOUN'),2)
        assert_ua_only(row['source'],row['target'])
        bad=[t.replace('dep','obj') for t in row['target']]
        with self.assertRaises(ValueError):assert_ua_only(row['source'],bad)

    def test_wrong_head_ua_uses_gold_token_label_but_root_incompatibility_is_explicit(self):
        wrong='(ROOT (root (UA (NN a)) (dep (VB b)) (NN c)))'
        row=make_row(read_tree(wrong),parse_conllu(TEXT)[0],1)
        self.assertEqual(row['heads'][1],3)
        self.assertEqual(row['target'][1],'(nsubj')
        # Gold root differs from the fixed source root.
        template=parse_conllu(TEXT.replace('2\tnsubj','0\troot',1).replace('0\troot\t_\t_\n3','1\tdep\t_\t_\n3',1))[0]
        row=make_row(read_tree(SOURCE),template,1)
        self.assertFalse(row['supervised'])

    def test_grammar_freezes_known_labels_and_pos(self):
        source=linearize(read_tree(SOURCE));grammar=TreeGrammar(['root','UA','dep','nsubj','obj'],source,ua_only=True)
        output=[]
        while not grammar.complete:
            choices=grammar.allowed()
            if len(choices)>1:
                self.assertEqual(set(choices),{'(dep','(nsubj','(obj'})
                chosen='(nsubj'
            else:chosen=choices[0]
            output.append(grammar.advance(chosen))
        assert_ua_only(source,output)
        self.assertIn('(dep',output)

    def test_evaluation_restores_original_xpos_and_keeps_heads(self):
        from pipeline.data import attachment_scores
        template=parse_conllu(TEXT)[0];row=make_row(read_tree(SOURCE),template,1,['NOUN','VERB','NOUN'])
        block=TEXT.strip().splitlines()
        from pipeline.path import rewrite_block
        before=attachment_scores([block],[rewrite_block(block,row['heads'],row['relations'])])
        class TargetModel:
            def generate_trees(self,rows,device,batch_size):return [r['target'] for r in rows]
        data=dict(groups={'td/seed_1111':([row],before)},gold=[block],templates=[template],total=3)
        with tempfile.TemporaryDirectory() as folder:
            result=evaluate(TargetModel(),data,'cpu',2,Path(folder))['td/seed_1111']
            self.assertEqual(result['delta_uas_pp'],0)
            self.assertEqual(result['non_ua_label_changes'],0)
            tree=read_tree(json.loads((Path(folder)/'td/seed_1111/edited.jsonl').read_text())['tree'])
            self.assertEqual([p.label for p in preterminals(tree)],['NN','VB','NN'])
            self.assertIn('(dep (NN c))',str(tree))

    def test_half_splits_share_frozen_tags_and_do_not_overlap(self):
        from pipeline.ua_pipeline import prepare
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);full=root/'full';(full/'data').mkdir(parents=True);(full/'gold_data').mkdir()
            train=''.join(f'1\tw{i}\t_\tNOUN\tNN\t_\t0\troot\t_\t_\n\n' for i in range(5))
            (root/'train.conllu').write_text(train);(root/'dev.conllu').write_text(train[:train.index('\n\n')+2])
            for kind,tag in [('data','PREDICTED'),('gold_data','NN')]:
                (full/kind/'train.mrg').write_text(''.join(f'(ROOT (root ({tag} w{i})))\n' for i in range(5)))
                (full/kind/'dev.mrg').write_text(f'(ROOT (root ({tag} w0)))\n')
            (full/'data/POS_INPUT.json').write_text('{}')
            spec=dict(out=str(full),sources={'train':str(root/'train.conllu'),'dev':str(root/'dev.conllu')},prepared={'train':str(full/'gold_data/train.mrg')})
            out=root/'ua';prepare(spec,out)
            self.assertEqual(len(list(conllu_blocks(out/'auxiliary/sources/train.conllu'))),2)
            self.assertEqual(len(list(conllu_blocks(out/'auxiliary/sources/test.conllu'))),3)
            self.assertIn('PREDICTED w2',(out/'auxiliary/data/test.mrg').read_text())
            self.assertEqual(json.loads((out/'PREPARED.json').read_text())['expected_pooled_pairs'],6)


class UANeuralTests(unittest.TestCase):
    def test_tiny_t5_learns_only_ua_slots_and_constrains_real_generation(self):
        import torch
        from tokenizers import Tokenizer,models,pre_tokenizers
        from transformers import PreTrainedTokenizerFast,T5Config,T5ForConditionalGeneration
        from pipeline.pos_copy_t5 import POSCopyT5,add_tree_tokens
        from pipeline.ud_tree_editor import collate,encode_rows
        torch.set_num_threads(1);torch.manual_seed(1111)
        row=make_row(read_tree(SOURCE),parse_conllu(TEXT)[0],1)
        vocabulary={'<pad>':0,'</s>':1,'<unk>':2}
        raw=Tokenizer(models.WordLevel(vocabulary,unk_token='<unk>'));raw.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,pad_token='<pad>',eos_token='</s>',unk_token='<unk>')
        backbone=T5ForConditionalGeneration(T5Config(vocab_size=3,d_model=16,d_ff=32,num_layers=1,num_decoder_layers=1,num_heads=2,decoder_start_token_id=0,eos_token_id=1,pad_token_id=0))
        relations=['root','UA','nsubj','dep','obj'];add_tree_tokens(tokenizer,backbone,relations,['NN','VB'])
        model=POSCopyT5(backbone,tokenizer,relations,ua_only=True)
        encode_rows(tokenizer,{'groups':{'td/seed_1111':([row],{})}})
        batch=collate(tokenizer,model,[(row,1.)]);labels=batch.pop('labels');batch.pop('weights')
        self.assertEqual(labels.ne(-100).sum().item(),2)
        logits=model(**batch);loss=torch.nn.functional.cross_entropy(logits.transpose(1,2),labels);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in backbone.parameters()))
        generated=model.generate_trees([row],'cpu',1)[0];assert_ua_only(row['source'],generated)
        with tempfile.TemporaryDirectory() as folder:
            model.save(Path(folder));loaded=POSCopyT5.load(Path(folder),tokenizer)
            self.assertTrue(loaded.ua_only);self.assertEqual(loaded.generate_trees([row],'cpu',1)[0],generated)
        # Exercise the actual training/checkpoint/evaluation entry point offline.
        from pipeline.ud_tree_editor import train_editor
        from pipeline.data import attachment_scores
        from pipeline.path import rewrite_block
        template=parse_conllu(TEXT)[0];block=TEXT.strip().splitlines()
        before=attachment_scores([block],[rewrite_block(block,row['heads'],row['relations'])])
        data=dict(groups={s+'/seed_1111':([row],before) for s in ['bu','td']},gold=[block],templates=[template],total=3)
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)/'base';backbone.save_pretrained(base);tokenizer.save_pretrained(base)
            output=Path(folder)/'editor';output.mkdir()
            args=argparse.Namespace(output=output,seed=1111,model=str(base),device='cpu',batch_size=2,grad_accum=8,learning_rate=5e-5,epochs=1,patience=3,pos='xpos',systems=['bu','td'],seeds=[1111])
            train_editor(args,dict(editing='UA only'),{s:data for s in ['train','dev','test']},relations,['NN','VB'],evaluation=evaluate)
            complete=json.loads((output/'COMPLETE.json').read_text())
            self.assertEqual(complete['editing'],'UA only')
            for result in complete['test']['runs'].values():
                self.assertEqual(result['ua_after'],0);self.assertEqual(result['delta_uas_pp'],0)
                self.assertEqual(result['non_ua_label_changes'],0)


if __name__=='__main__':unittest.main()
