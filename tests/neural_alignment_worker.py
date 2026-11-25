"""Offline CPU check of the first neural update for the two legality conditions."""
import argparse,json,tempfile
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--system',choices=['td','bu'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch
    from transformers import BertConfig,BertModel,BertTokenizerFast
    from stanza.models import constituency_parser as native
    from stanza.models.common.foundation_cache import FoundationCache
    from stanza.models.common.pretrain import Pretrain
    from stanza.models.common.utils import set_random_seed
    from stanza.models.constituency import parser_training
    from stanza.models.constituency.tree_reader import read_trees
    from pipeline.constraints import write_spec
    torch.set_num_threads(1)
    tree=read_trees('(ROOT (root (nsubj (NNP Ms.) (compound (NNP Haag))) (VBZ plays) (obj (NNP Elianti))))',use_tqdm=False)[0]
    reference=None;report={}
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp);bert=folder/'bert';bert.mkdir();vocab=['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','Ms','.','Haag','plays','Elianti']
        (bert/'vocab.txt').write_text('\n'.join(vocab)+'\n');tokenizer=BertTokenizerFast(vocab_file=str(bert/'vocab.txt'),do_lower_case=False);tokenizer.save_pretrained(bert)
        set_random_seed(1111);BertModel(BertConfig(vocab_size=len(tokenizer),hidden_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=32,hidden_dropout_prob=0.,attention_probs_dropout_prob=0.)).save_pretrained(bert)
        vector=folder/'vectors.txt';vector.write_text('4 8\n'+''.join(word+' '+' '.join(['0.1']*8)+'\n' for word in ['Ms.','Haag','plays','Elianti']))
        pretrain=folder/'vectors.pt';_ = Pretrain(filename=str(pretrain),vec_filename=str(vector)).emb
        gold=folder/'gold.mrg';gold.write_text(format(tree,'O')+'\n');constraint=folder/'roles.json';write_spec(gold,constraint)
        for condition in ['unconstrained','constrained']:
            out=folder/condition;out.mkdir()
            flags=['--mode','train','--lang','en','--shorthand','alignment','--transition_scheme','CANONICAL_TOP_DOWN' if a.system=='td' else 'CANONICAL_BOTTOM_UP','--seed','1111','--device','cpu','--wordvec_pretrain_file',str(pretrain),'--bert_model',str(bert),'--bert_hidden_layers','1','--bert_finetune','--bert_learning_rate','0.02','--no_retag','--no_multistage','--optim','adamw','--learning_rate','0.001','--loss','cross','--epochs','10','--epoch_size','0','--train_batch_size','4','--eval_batch_size','16','--hidden_size','16','--num_lstm_layers','1','--oracle_level','0','--oracle_frequency','0','--oracle_forced_errors','0','--no_strict_check_constituents','--no_train_remove_duplicates','--word_dropout','0','--predict_dropout','0','--lstm_input_dropout','0','--save_dir',str(out),'--save_name','best.pt','--checkpoint_save_name',str(out/'checkpoint.pt'),'--train_file',str(gold),'--eval_file',str(gold)]
            if condition=='constrained':
                from stanza.models.constituency.dependency_constrained_parser import install
                install();flags+=['--dependency_constraint_spec',str(constraint)]
            args=native.parse_args(flags);set_random_seed(1111)
            trainer,sequences,_,_=parser_training.build_trainer(args,[tree],[tree],[],FoundationCache(),None)
            model=trainer.model;model.train();initial={n:v.detach().clone() for n,v in model.state_dict().items()}
            assert hasattr(model,'_dependency_policy')==(condition=='constrained')
            assert model.args['bert_finetune'] and not model.args['use_peft']
            assert all(p.requires_grad for n,p in model.named_parameters() if n.startswith('bert_model.'))
            tensors={x:torch.tensor([i],device='cpu') for i,x in enumerate(trainer.transitions)}
            data=parser_training.compose_train_data([tree],sequences)
            stats=parser_training.train_model_one_batch(1,0,model,data,tensors,lambda x:x,torch.nn.CrossEntropyLoss(reduction='sum'),None,args)
            gradients={n:p.grad.detach().clone() if p.grad is not None else None for n,p in model.named_parameters()}
            bert_grads=[g for n,g in gradients.items() if n.startswith('bert_model.') and g is not None]
            assert bert_grads and all(torch.isfinite(g).all() for g in bert_grads) and any(torch.any(g!=0) for g in bert_grads)
            optimizer=[(g['param_group_name'],g['lr'],len(g['params'])) for g in trainer.optimizer.param_groups]
            trainer.optimizer.step();updated={n:v.detach().clone() for n,v in model.state_dict().items()}
            current=dict(initial=initial,gradients=gradients,updated=updated,optimizer=optimizer,loss=stats.epoch_loss if hasattr(stats,'epoch_loss') else stats[0],sequence=[repr(x) for x in sequences[0]])
            if reference is None:reference=current
            else:
                assert current['optimizer']==reference['optimizer'];assert current['sequence']==reference['sequence'];assert abs(current['loss']-reference['loss'])<1e-6
                for group in ['initial','gradients','updated']:
                    assert current[group].keys()==reference[group].keys()
                    for name,x in current[group].items():
                        y=reference[group][name]
                        if x is None or y is None:assert x is None and y is None,name
                        else:torch.testing.assert_close(x,y,rtol=1e-6,atol=1e-8,msg=lambda m:group+' '+name+' '+m)
            report[condition]=dict(loss=float(current['loss']),full_bert_gradient=True,optimizer=optimizer)
    a.output.write_text(json.dumps(dict(system=a.system,matched_initial_weights=True,matched_gold_actions=True,matched_gradients=True,matched_optimizer_update=True,conditions=report),indent=2)+'\n')

if __name__=='__main__':main()
