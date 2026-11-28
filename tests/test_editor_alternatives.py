"""Frozen-T5 score adjustment and KEEP/REPLACE structure invariants."""
import unittest


class EditorAlternatives(unittest.TestCase):
    def test_zero_penalty_and_source_preference_on_cpu(self):
        import torch
        from tokenizers import Tokenizer,models,pre_tokenizers
        from transformers import PreTrainedTokenizerFast,T5Config,T5ForConditionalGeneration
        from pipeline.pos_copy_t5 import POSCopyT5,add_tree_tokens
        from pipeline.ud_tree_editor import encode_rows
        from pipeline.inference_penalty import PenaltyDecoder
        torch.manual_seed(1111);torch.set_num_threads(2)
        symbols=['<pad>','</s>','<unk>','NOUN','VERB']
        raw=Tokenizer(models.WordLevel({t:i for i,t in enumerate(symbols)},unk_token='<unk>'))
        raw.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,pad_token='<pad>',eos_token='</s>',unk_token='<unk>')
        base=T5ForConditionalGeneration(T5Config(vocab_size=len(tokenizer),d_model=16,d_ff=32,d_kv=8,num_layers=1,num_decoder_layers=1,num_heads=2,decoder_start_token_id=0,dropout_rate=0.))
        add_tree_tokens(tokenizer,base,['root','dep','obj'],['NOUN','VERB'])
        model=POSCopyT5(base,tokenizer,['root','dep','obj']).eval()
        source='(root (dep NOUN )dep VERB )root'.split()
        row=dict(source=source,target=source,pos=['NOUN','VERB'])
        encode_rows(tokenizer,dict(groups={'toy':([row],{})}))
        self.assertEqual(PenaltyDecoder(model,0).generate_trees([row],'cpu',1),model.generate_trees([row],'cpu',1))
        self.assertEqual(PenaltyDecoder(model,1e6).generate_trees([row],'cpu',1),[source])
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_selector_chooses_only_source_or_proposed_labels(self):
        from pipeline.keep_replace_selector import apply_edits
        source='(root (dep NOUN )dep VERB )root'.split()
        proposal='(root (obj NOUN )obj VERB )root'.split()
        self.assertEqual(apply_edits(source,proposal,[False,False]),source)
        self.assertEqual(apply_edits(source,proposal,[True,False]),proposal)
        with self.assertRaises(ValueError):apply_edits(source,proposal,[False,True])
        with self.assertRaises(ValueError):apply_edits(source,'(root NOUN (obj VERB )obj )root'.split(),[True,False])


if __name__=='__main__':unittest.main()
