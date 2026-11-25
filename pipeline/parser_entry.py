"""Common neural entrypoint for matched constrained and unconstrained parsing."""
import argparse,json,os
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--condition',choices=['constrained','unconstrained'],default='constrained');p.add_argument('--memory-gib',type=float);p.add_argument('native',nargs=argparse.REMAINDER)
    a=p.parse_args();native=a.native[1:] if a.native and a.native[0]=='--' else a.native
    import torch
    torch.set_num_threads(2)
    device=native[native.index('--device')+1] if '--device' in native else 'cuda:0'
    if a.memory_gib and device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(a.memory_gib*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
    training='--mode' in native and native[native.index('--mode')+1]=='train'
    if training:
        from stanza.models.constituency.lstm_model import LSTMModel
        old=LSTMModel.__init__
        def initialize(model,*args,**kwargs):
            old(model,*args,**kwargs)
            if not model.args.get('bert_finetune') or model.args.get('use_peft'):
                raise ValueError('This run requires full transformer fine-tuning')
            if a.condition=='unconstrained' and model.args.get('dependency_constraint_config') is not None:
                raise ValueError('An unconstrained run cannot load a dependency-constrained configuration')
            params=[(name,param) for name,param in model.named_parameters() if name.startswith('bert_model.')]
            if not params or not all(param.requires_grad for _,param in params):
                raise ValueError('The parser transformer is not fully trainable')
            folder=Path(model.args['save_dir']);folder.mkdir(parents=True,exist_ok=True)
            (folder/'BERT_TRAINABLE.json').write_text(json.dumps(dict(full_finetuning=True,
                trainable_parameters=sum(p.numel() for _,p in params),use_peft=False),indent=2)+'\n')
            recorded=False
            def gradient_check(grad):
                nonlocal recorded
                if not recorded:
                    maximum=float(grad.detach().abs().max())
                    if not torch.isfinite(grad).all() or maximum<=0:raise ValueError('No finite nonzero transformer gradient')
                    (folder/'BERT_GRADIENT.json').write_text(json.dumps(dict(finite=True,nonzero=True,max_abs_gradient=maximum),indent=2)+'\n')
                    recorded=True
                return grad
            params[0][1].register_hook(gradient_check)
        LSTMModel.__init__=initialize
    if a.condition=='constrained':
        from stanza.models.constituency.dependency_constrained_parser import main as run
        run(native)
    else:
        from stanza.models import constituency_parser
        constituency_parser.main(args=native)

if __name__=='__main__':main()
