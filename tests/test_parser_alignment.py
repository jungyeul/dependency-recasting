"""Matched training commands, supplied-POS parsing, and common scoring."""
import contextlib,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

from pipeline import __main__ as runner
from pipeline.wordpos import parser_arguments
from pipeline.common import write_json
from pipeline.data import read_tree,recover_tree,preterminals,evaluate_predictions
from pipeline.constraints import recover_without_fixing
from pipeline.path import parse_conllu
from stanza.models.constituency.base_model import SimpleModel
from stanza.models.constituency.parse_transitions import TransitionScheme
from stanza.models.constituency.transition_sequence import build_sequence
from stanza.models.constituency.tree_reader import read_trees
from stanza.models.constituency.dependency_constraints import policy_from_trees,install_action_hooks

TREE='(ROOT (root (nsubj (NNP Ms.) (compound (NNP Haag))) (VBZ plays) (obj (NNP Elianti))))'
CONLLU=('1\tMs.\t_\tPROPN\tNNP\t_\t3\tnsubj\t_\t_\n'
        '2\tHaag\t_\tPROPN\tNNP\t_\t1\tcompound\t_\t_\n'
        '3\tplays\t_\tVERB\tVBZ\t_\t0\troot\t_\t_\n'
        '4\tElianti\t_\tPROPN\tNNP\t_\t3\tobj\t_\t_\n\n')


def fixture_spec(root):
    return dict(lang='en',transformer='/same/encoder',resources=dict(pretrain='/same/vectors',forward_charlm='/same/forward',backward_charlm='/same/backward'),
        parser=dict(seed=1111,epochs=10,epoch_size=0,batch_size=4,eval_batch_size=16,hidden_size=256,learning_rate=.001,transformer_learning_rate=.00002,full_transformer_finetuning=True))


def protocol(command):
    """Discard only the two entrypoints, dependency mask spec and run locations."""
    command=list(map(str,command));result=[];i=2
    while i<len(command):
        flag=command[i]
        if flag in ['--save_dir','--checkpoint_save_name','--load_name','--predict_dir','--dependency_constraint_spec']:i+=2
        else:result.append(flag);i+=1
    return result


class MatchedConditions(unittest.TestCase):
    def test_malformed_sentences_use_token_denominator_not_sentence_average(self):
        short='1\tShort\t_\tNOUN\tNN\t_\t0\troot\t_\t_\n\n'
        malformed='(ROOT (root (dep (NN Short))))'
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);gold=root/'test.conllu';predicted=root/'test.pred.mrg'
            gold.write_text(CONLLU+short);predicted.write_text(TREE+'\n'+malformed+'\n')
            value=evaluate_predictions(gold,predicted,root/'raw','test',recover_without_fixing,
                                       allow_incomplete=True,discard_malformed=True)
            self.assertEqual((value['uas'],value['las']),(80.0,80.0))
            self.assertEqual(value['tokens'],5)
            self.assertEqual(value['malformed_sentence_indices'],[2])

    def test_unrepaired_malformed_and_missing_sentences_score_zero(self):
        malformed='(ROOT (root (NNP Ms.) (NNP Haag) (VBZ plays) (NNP Elianti)))'
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);gold=root/'test.conllu';predicted=root/'test.pred.mrg'
            gold.write_text(CONLLU*3);predicted.write_text(TREE+'\n'+malformed+'\n\n')
            with patch('pipeline.repair.fix_illformed',side_effect=AssertionError('Raw scoring cannot repair')):
                value=evaluate_predictions(gold,predicted,root/'raw','test',recover_without_fixing,
                                           allow_incomplete=True,discard_malformed=True)
            self.assertAlmostEqual(value['uas'],100/3)
            self.assertAlmostEqual(value['las'],100/3)
            self.assertEqual(value['tokens'],12)
            self.assertEqual(value['completed_sentences'],1)
            self.assertEqual(value['failed_sentence_indices'],[2,3])
            self.assertEqual(value['malformed_sentence_indices'],[2])
            self.assertEqual(value['failed_decode_sentences'],1)
            self.assertEqual((root/'raw/test.normalized.mrg').read_text().splitlines()[1:],['',''])
            with self.assertRaises(ValueError):
                evaluate_predictions(gold,predicted,root/'strict','test',recover_without_fixing,allow_incomplete=True)

    def test_commands_and_failed_sentence_denominators_match(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=root/'data';data.mkdir();sources={}
            for split in ['train','dev','test']:
                (data/(split+'.mrg')).write_text(TREE+'\n'+TREE+'\n')
                sources[split]=root/(split+'.conllu');sources[split].write_text(CONLLU*2)
            write_json(data/'preparation.json',dict(condition='same predicted POS'))
            args,resources=parser_arguments(fixture_spec(root),root/'stanza','cpu');captured={};scores={}
            for system in ['td','bu']:
                for condition in ['constrained','unconstrained']:
                    leaf=root/condition/system/'seed_1111';commands=[]
                    def stage(command,log,unused):
                        commands.append(command)
                        if '--mode' in command and command[command.index('--mode')+1]=='train':
                            models=leaf/'models';models.mkdir(parents=True,exist_ok=True);(models/'best.pt').write_bytes(b'fixture checkpoint')
                        else:
                            directory=Path(command[command.index('--predict_dir')+1]);directory.mkdir(exist_ok=True)
                            name=command[command.index('--predict_file')+1];(directory/(name+'.pred.mrg')).write_text(TREE+'\n\n')
                    with patch.object(runner,'stage',stage):
                        _,_,result=runner.train_parser(args,root,sources,condition,system,1111,resources,True)
                    captured[condition,system]=commands;scores[condition,system]=result
                a=captured['constrained',system];b=captured['unconstrained',system]
                self.assertEqual([protocol(c) for c in a],[protocol(c) for c in b])
                self.assertIn('--dependency_constraint_spec',a[0]);self.assertNotIn('--dependency_constraint_spec',b[0])
                for split in ['dev','test']:
                    for condition in ['constrained','unconstrained']:
                        value=scores[condition,system][split]
                        self.assertEqual((value['uas'],value['las']),(50.0,50.0))
                        self.assertEqual(value['failed_sentence_indices'],[2]);self.assertEqual(value['tokens'],8)
            common=captured['unconstrained','td'][0]
            self.assertIn('--no_retag',common);self.assertIn('--bert_finetune',common)
            self.assertEqual(common[common.index('--train_batch_size')+1],4)
            self.assertEqual(common[common.index('--eval_batch_size')+1],16)

    def test_common_cli_uses_one_spec_and_refuses_separate_model_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            spec=Path(temp)/'shared.json';write_json(spec,fixture_spec(Path(temp)))
            constrained=runner.arguments(['constrained','--spec',str(spec)])
            unconstrained=runner.arguments(['unconstrained','--spec',str(spec)])
            self.assertEqual(constrained.spec,unconstrained.spec)
            self.assertEqual(constrained.seeds,unconstrained.seeds)
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                runner.arguments(['unconstrained','--spec',str(spec),'--batch-size','16'])
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                runner.arguments(['unconstrained'])

    def test_unconstrained_oracles_copy_supplied_pos_in_both_traversals(self):
        install_action_hooks();tree=read_trees(TREE,use_tqdm=False)[0]
        words=[(p.children[0].label,'SUPPLIED_POS') for p in tree.yield_preterminals()]
        for scheme in [TransitionScheme.CANONICAL_TOP_DOWN,TransitionScheme.CANONICAL_BOTTOM_UP]:
            model=SimpleModel(scheme,10,False,('ROOT',));state=model.initial_state_from_words([words])[0]
            self.assertFalse(hasattr(model,'_dependency_policy'))
            for action in build_sequence(tree,scheme):
                self.assertTrue(action.is_legal(state,model));state=model.bulk_apply([state],[action],fail=True)[0]
            self.assertEqual([(p.children[0].label,p.label) for p in state.get_tree(model).yield_preterminals()],words)

    def test_only_constrained_legality_rejects_multiple_direct_heads(self):
        install_action_hooks();gold=read_trees(TREE,use_tqdm=False)[0]
        invalid=read_trees('(ROOT (root (NNP Ms.) (NNP Haag) (VBZ plays) (NNP Elianti)))',use_tqdm=False)[0]
        for scheme in [TransitionScheme.CANONICAL_TOP_DOWN,TransitionScheme.CANONICAL_BOTTOM_UP]:
            sequence=build_sequence(invalid,scheme);plain=SimpleModel(scheme,10,False,('ROOT',));state=plain.initial_state_from_gold_trees([invalid])[0]
            for action in sequence:
                self.assertTrue(action.is_legal(state,plain));state=plain.bulk_apply([state],[action],fail=True)[0]
            constrained=SimpleModel(scheme,10,False,('ROOT',));constrained._dependency_policy=policy_from_trees([gold]);state=constrained.initial_state_from_gold_trees([invalid])[0];rejected=False
            for action in sequence:
                if not action.is_legal(state,constrained):rejected=True;break
                state=constrained.bulk_apply([state],[action],fail=True)[0]
            self.assertTrue(rejected)

    def test_original_fixer_restores_one_head_without_changing_words_or_pos(self):
        from pipeline.repair import fix_illformed
        raw=read_tree('(ROOT (root (NNP Ms.) (NNP Haag) (VBZ plays) (NNP Elianti)))')
        with patch('pipeline.repair.fix_illformed',wraps=fix_illformed) as original:
            recovered,valid,counts,unresolved,text=recover_tree(raw,parse_conllu(CONLLU)[0])
        self.assertTrue(original.called);self.assertFalse(valid);self.assertEqual(counts['multiple_head'],1)
        fixed=read_tree(text)
        self.assertEqual([(p.label,p.children[0]) for p in preterminals(fixed)],[(p.label,p.children[0]) for p in preterminals(raw)])
        def verify(node):
            if node.preterminal():return
            if node.label!='ROOT':self.assertEqual(sum(child.preterminal() for child in node.children),1)
            for child in node.children:verify(child)
        verify(fixed);self.assertEqual(len(recovered.heads),4)

if __name__=='__main__':unittest.main()
