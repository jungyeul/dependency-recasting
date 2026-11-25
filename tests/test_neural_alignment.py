"""A fresh interpreter prevents process-local constraint hooks leaking between tests."""
import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path

class NeuralAlignment(unittest.TestCase):
    def check_update(self,system):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'result.json';worker=Path(__file__).with_name('neural_alignment_worker.py')
            result=subprocess.run([sys.executable,str(worker),'--system',system,'--output',str(output)],capture_output=True,text=True,env=dict(os.environ,TOKENIZERS_PARALLELISM='false'),timeout=180)
            self.assertEqual(result.returncode,0,result.stdout[-3000:]+'\n'+result.stderr[-5000:])
            report=json.loads(output.read_text())
            for field in ['matched_initial_weights','matched_gold_actions','matched_gradients','matched_optimizer_update']:self.assertTrue(report[field])
    def test_TD_neural_training_update_matches(self):self.check_update('td')
    def test_BU_neural_training_update_matches(self):self.check_update('bu')

if __name__=='__main__':unittest.main()
