"""T5 vocabulary, batching, and constrained label generation."""
import json


def event(**fields):
    print(json.dumps(fields, ensure_ascii=False), flush=True)


def collate(tokenizer, examples):
    import torch
    inputs, targets = zip(*examples)
    batch = tokenizer.pad({"input_ids": list(inputs)}, padding=True, return_tensors="pt")
    labels = torch.full((len(targets), max(map(len, targets))), -100, dtype=torch.long)
    for index, target in enumerate(targets):
        labels[index, :len(target)] = torch.tensor(target)
    batch["labels"] = labels
    return batch


def add_vocabulary(tokenizer, model, inventory, positions):
    import torch
    from tokenizers import AddedToken

    names = [f"REL_{label}" for label in inventory] + [f"COPY_{i}" for i in range(1, positions + 1)]
    original = {name: tokenizer.encode(name.replace("REL_", ""), add_special_tokens=False) for name in names}
    old_size = model.get_input_embeddings().weight.shape[0]
    old_tokenizer_size = len(tokenizer)
    tokenizer.add_tokens([AddedToken(name, normalized=False, special=False) for name in names])
    model.resize_token_embeddings(len(tokenizer))
    embedding = model.get_input_embeddings().weight
    with torch.no_grad():
        for name in names:
            token = tokenizer.convert_tokens_to_ids(name)
            parts = [piece for piece in original[name] if piece < old_size]
            if token >= old_tokenizer_size and parts:
                embedding[token].copy_(embedding[parts].mean(dim=0))
            if tokenizer.encode(name, add_special_tokens=False) != [token]:
                raise ValueError(f"label/position token is not atomic: {name}")
    return {label: tokenizer.convert_tokens_to_ids(f"REL_{label}") for label in inventory}


def generate_labels(model, tokenizer, rows, encoded, label_ids, device, batch_size,
                    constraint_type):
    import torch
    outputs = [[] for row in rows]
    active = [i for i, row in enumerate(rows) if row["queries"]]
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(active), batch_size):
            indices = active[start:start + batch_size]
            queries = [rows[i]["queries"] for i in indices]
            constraint = constraint_type(label_ids, queries, tokenizer.eos_token_id, tokenizer.pad_token_id)
            inputs = tokenizer.pad({"input_ids": [encoded[i] for i in indices]}, padding=True, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            generated = model.generate(**inputs, do_sample=False, num_beams=1,
                                       max_new_tokens=max(map(len, queries)) + 1,
                                       prefix_allowed_tokens_fn=constraint,
                                       use_cache=True, eos_token_id=tokenizer.eos_token_id,
                                       pad_token_id=tokenizer.pad_token_id)
            for batch_id, index in enumerate(indices):
                labels = constraint.decode(batch_id, generated[batch_id].tolist())
                outputs[index] = labels
    return outputs
