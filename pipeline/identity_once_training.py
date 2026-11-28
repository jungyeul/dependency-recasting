import random
import statistics
from .common import write_json
from .tree_linearization import FORMAT
from .ud_tree_editor import emit,encode_rows,collate,evaluate as original_evaluate,aggregate

def evaluate(model,data,device,batch_size,output=None):
    import gc
    import torch
    size=batch_size
    while True:
        try:
            return original_evaluate(model,data,device,size,output)
        except torch.cuda.OutOfMemoryError:
            if size==1:raise
            size=max(1,size//2)
            emit(event='reduce_evaluation_batch',batch_size=size)
        gc.collect()
        torch.cuda.empty_cache()


def train_editor(args, configuration, datasets, relations, tags, summary=None):
    if (args.output / 'STARTED.json').is_file():
        raise ValueError('An editor run already started. Preserve its artifacts before restarting.')
    from functools import partial
    import platform
    import numpy as np
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from transformers import (AutoTokenizer, T5ForConditionalGeneration, get_constant_schedule_with_warmup,
                              __version__ as transformers_version)
    from .pos_copy_t5 import POSCopyT5, add_tree_tokens

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    backbone = T5ForConditionalGeneration.from_pretrained(args.model)
    add_tree_tokens(tokenizer, backbone, relations, tags)
    model = POSCopyT5(backbone, tokenizer, relations)
    for data in datasets.values():
        encode_rows(tokenizer, data)
    train = datasets['train']['groups']
    total = sum(len(rows) for rows, _ in train.values())
    examples = []
    for name, (rows, _) in train.items():
        if not rows:
            continue
        examples.extend((row, float(row['training_weight'])) for row in rows)
    write_json(args.output / 'STARTED.json', dict(format=FORMAT, configuration=configuration,
        examples=total, pool={name: len(rows) for name, (rows, _) in train.items()},
        software=dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers_version),
        copying='joint generation/copy scores; POS copied once in source order',
        checkpoint_selection='mean development LAS across the selected parser runs'))
    tokenizer.save_pretrained(args.output / 'tokenizer')
    device = torch.device(args.device)
    model.to(device)
    backbone.gradient_checkpointing_enable()
    bf16 = False
    if device.type == 'cuda':
        with torch.cuda.device(device):
            bf16 = torch.cuda.is_bf16_supported()
    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True,
                        collate_fn=partial(collate, tokenizer, model))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = get_constant_schedule_with_warmup(optimizer, (len(loader) + args.grad_accum - 1) // args.grad_accum)
    best, best_epoch = float('-inf'), 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for index, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels, weights = batch.pop('labels'), batch.pop('weights')
            group_size = min(args.grad_accum, len(loader) - index // args.grad_accum * args.grad_accum)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = model(**batch)
                losses = F.cross_entropy(logits.transpose(1, 2), labels, reduction='none')
                loss = (losses.sum(dim=1) / labels.ne(-100).sum(dim=1) * weights).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite POS-copy editor loss')
            (loss / group_size).backward()
            loss_sum += loss.item()
            if (index + 1) % args.grad_accum == 0 or index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        reports = evaluate(model, datasets['dev'], device, args.batch_size)
        score = statistics.mean(r['las_after'] for r in reports.values())
        if score > best:
            best, best_epoch = score, epoch
            model.save(args.output / 'best_model')
        record = dict(epoch=epoch, loss=loss_sum / len(loader), mean_dev_las=score,
                      best_epoch=best_epoch, dev=reports)
        history.append(record)
        write_json(args.output / 'history.json', history)
        emit(**record)
        if epoch - best_epoch >= args.patience:
            break
    del model, backbone, optimizer, scheduler
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    model = POSCopyT5.load(args.output / 'best_model', tokenizer).to(device)
    final = dict(format=FORMAT, pos_type=args.pos, editing='DEPREL only', best_epoch=best_epoch, epochs_completed=len(history))
    for split in ('dev', 'test'):
        scores = evaluate(model, datasets[split], device, args.batch_size, args.output / 'final' / split)
        final[split] = dict(runs=scores, summary=summary(scores) if summary else aggregate(scores, args.systems, args.seeds))
    write_json(args.output / 'COMPLETE.json', final)
    emit(event='complete', best_epoch=best_epoch)
