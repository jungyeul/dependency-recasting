"""Behavioral checks for supplied-POS canonical dependency parsing."""
import unittest
from stanza.models.constituency.base_model import SimpleModel
from stanza.models.constituency.parse_transitions import TransitionScheme
from stanza.models.constituency.transition_sequence import build_sequence
from stanza.models.constituency.tree_reader import read_trees
from stanza.models.constituency.dependency_constraints import policy_from_trees,install_action_hooks
from stanza.models.constituency.canonical_top_down import CanonicalNT,CanonicalShift
from stanza.models.constituency.canonical_bottom_up import CanonicalBUReduce,CanonicalBUShift

GOLD='(ROOT (root (nsubj (NNP Ms.) (compound (NNP Haag))) (VBZ plays) (obj (NNP Elianti))))'

class TaggedShift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):install_action_hooks()

    def tree(self):return read_trees(GOLD,use_tqdm=False)[0]

    def model(self,scheme):
        model=SimpleModel(scheme,10,False,('ROOT',));model._dependency_policy=policy_from_trees([self.tree()]);return model

    def test_oracles_copy_words_and_POS_without_POS_actions(self):
        for scheme in [TransitionScheme.CANONICAL_TOP_DOWN,TransitionScheme.CANONICAL_BOTTOM_UP]:
            with self.subTest(scheme=scheme):
                tree=self.tree();model=self.model(scheme);sequence=build_sequence(tree,scheme);state=model.initial_state_from_gold_trees([tree])[0]
                tags={p.label for p in tree.yield_preterminals()}
                for action in sequence:
                    if hasattr(action,'label'):self.assertNotIn(action.label[0],tags)
                    self.assertIsNone(model._dependency_policy.reason(action,state,model))
                    self.assertTrue(action.is_legal(state,model))
                    state=model.bulk_apply([state],[action],fail=True)[0]
                self.assertTrue(state.finished(model));self.assertEqual(state.get_tree(model),tree)
                self.assertEqual(sum(isinstance(a,(CanonicalShift,CanonicalBUShift)) for a in sequence),4)

    def test_unseen_supplied_tag_is_copied(self):
        for scheme in [TransitionScheme.CANONICAL_TOP_DOWN,TransitionScheme.CANONICAL_BOTTOM_UP]:
            model=self.model(scheme);gold=self.tree();words=[(p.children[0].label,'UNSEEN_POS') for p in gold.yield_preterminals()]
            state=model.initial_state_from_words([words])[0]
            for action in build_sequence(gold,scheme):
                self.assertTrue(action.is_legal(state,model));state=model.bulk_apply([state],[action],fail=True)[0]
            self.assertEqual([(p.children[0].label,p.label) for p in state.get_tree(model).yield_preterminals()],words)

    def test_TD_rejects_POS_open_and_second_direct_anchor(self):
        model=self.model(TransitionScheme.CANONICAL_TOP_DOWN);state=model.initial_state_from_gold_trees([self.tree()])[0]
        for action in [CanonicalNT('ROOT'),CanonicalNT('root')]:state=model.bulk_apply([state],[action],fail=True)[0]
        self.assertFalse(CanonicalNT('NNP').is_legal(state,model))
        state=model.bulk_apply([state],[CanonicalShift()],fail=True)[0]
        self.assertFalse(CanonicalShift().is_legal(state,model))

    def test_BU_rejects_POS_reduction_and_multiple_anchors(self):
        model=self.model(TransitionScheme.CANONICAL_BOTTOM_UP);state=model.initial_state_from_gold_trees([self.tree()])[0]
        state=model.bulk_apply([state],[CanonicalBUShift()],fail=True)[0]
        self.assertFalse(CanonicalBUReduce('NNP',1).is_legal(state,model))
        state=model.bulk_apply([state],[CanonicalBUShift()],fail=True)[0]
        self.assertFalse(CanonicalBUReduce('nsubj',2).is_legal(state,model))


class SharedTagCache(unittest.TestCase):
    def test_cached_predictions_replace_only_POS_and_are_shared(self):
        import json,tempfile
        from pathlib import Path
        from pipeline.common import write_json,sha256
        from pipeline.wordpos import ensure_tagged
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp);pos=out/'pos';pos.mkdir();prepared={};artifacts={}
            for split in ['train','dev','test']:
                gold=out/(split+'.gold.mrg');gold.write_text(GOLD+'\n');prepared[split]=str(gold)
                prediction=pos/(split+'.predicted.jsonl')
                prediction.write_text(json.dumps(dict(id=1,tokens=[[word,'PREDICTED'] for word in ['Ms.','Haag','plays','Elianti']]))+'\n')
                artifacts[prediction.name]=sha256(prediction)
            write_json(pos/'ready.json',dict(status='complete',smoke=False,artifacts=artifacts))
            data=ensure_tagged(dict(out=str(out),prepared=prepared))
            tree=read_trees((data/'train.mrg').read_text(),use_tqdm=False)[0]
            self.assertEqual(tree.leaf_labels(),['Ms.','Haag','plays','Elianti'])
            self.assertEqual([p.label for p in tree.yield_preterminals()],['PREDICTED']*4)
            self.assertTrue((data/'preparation.json').exists())
            self.assertEqual(ensure_tagged(dict(out=str(out),prepared=prepared)),data)
            (pos/'train.predicted.jsonl').write_text('changed\n')
            # A completed cache is immutable; reusing it needs no POS inference.
            self.assertEqual(ensure_tagged(dict(out=str(out),prepared=prepared)),data)

if __name__=='__main__':unittest.main()
