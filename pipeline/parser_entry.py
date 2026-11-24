"""Memory-bounded constrained parsing with an explicit full-encoder gradient check."""
import argparse,json,os
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--memory-gib',type=float);p.add_argument('native',nargs=argparse.REMAINDER)
    a=p.parse_args();native=a.native[1:] if a.native and a.native[0]=='--' else a.native
    import torch
    torch.set_num_threads(2)
    if a.memory_gib:torch.cuda.set_per_process_memory_fraction(a.memory_gib*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
    training='--mode' in native and native[native.index('--mode')+1]=='train'
    if training:
        from stanza.models.constituency.lstm_model import LSTMModel
        old=LSTMModel.__init__
        def initialize(model,*args,**kwargs):
            old(model,*args,**kwargs)
            if not model.args.get('bert_finetune') or model.args.get('use_peft'):
                raise ValueError('This run requires full transformer fine-tuning')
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
    from stanza.models.constituency.dependency_constrained_parser import main as run
    run(native)

if __name__=='__main__':main()
