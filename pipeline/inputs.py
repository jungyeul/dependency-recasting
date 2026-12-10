"""Prepare syntax-free Stanza POS inputs from the supplied CoNLL-U splits."""
import argparse
import hashlib
import json
from pathlib import Path
from .common import read_json, sha256, write_json
from .dependency import parse_conllu, validate_dependency_tree
from .lexical import encode_pos, normalized_word

SPLITS = ('train', 'dev', 'test')


def load_pos_inputs(spec, split):
    path = Path(spec['pos_inputs'][split])
    if sha256(path) != spec['input_sha256'][split]:
        raise ValueError('POS input changed: ' + split)
    if sha256(Path(spec['sources'][split])) != spec['source_sha256'][split]:
        raise ValueError('Original dependency split changed: ' + split)
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def prepare(corpus, lang, sources, output, transformer, resources, pos_transformer=None, spec_file=None):
    """Retain every sentence and basic word; perform no syntactic conversion."""
    if not corpus or Path(corpus).name != corpus or corpus in ('.', '..'):
        raise ValueError('The corpus identifier must be a single directory name')
    sources = {s: Path(sources[s]).resolve() for s in SPLITS}
    if len(set(sources.values())) != len(SPLITS):
        raise ValueError('Supply three distinct split files')
    transformer = Path(transformer).resolve()
    if not transformer.is_dir():
        raise ValueError('Supply a local downloaded parser transformer snapshot')
    if corpus == 'en_penn' and pos_transformer is None:
        raise ValueError('PTB requires its separate frozen POS transformer snapshot')
    pos_transformer = Path(pos_transformer or transformer).resolve()
    if not pos_transformer.is_dir():
        raise ValueError('Supply a local downloaded POS transformer snapshot')
    resources = {n: str(Path(resources[n]).resolve()) if resources.get(n) else None
                 for n in ('pretrain', 'forward_charlm', 'backward_charlm')}
    if bool(resources['forward_charlm']) != bool(resources['backward_charlm']):
        raise ValueError('Supply both character models, or neither')
    for value in resources.values():
        if value and not Path(value).is_file():
            raise FileNotFoundError(value)
    output = Path(output).resolve()
    spec_file = Path(spec_file).resolve() if spec_file else output / 'input_spec.json'
    contents, counts = {}, {}
    for split, path in sources.items():
        sentences = parse_conllu(path.read_text())
        if not sentences:
            raise ValueError('Empty split: ' + split)
        rows = []
        for i, sentence in enumerate(sentences, 1):
            validate_dependency_tree(sentence, require_single_root=True)
            tokens = []
            for token in sentence.tokens:
                tag = token.fields[4]
                if tag == '_':
                    tag = token.fields[3] if token.fields[3] != '_' else 'X'
                tokens.append([normalized_word(token.form), encode_pos(tag)])
            rows.append(dict(id=f'{corpus}-{split}-{i}', tokens=tokens))
        contents[split] = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
        counts[split] = dict(sentences=len(sentences), tokens=sum(s.n for s in sentences))
    paths = {s: output / 'pos_inputs' / (s + '.jsonl') for s in SPLITS}
    spec = dict(format='discontinuous-pos-inputs-v1', dataset=corpus, lang=lang, out=str(output),
                sources={s: str(p) for s, p in sources.items()},
                source_sha256={s: sha256(p) for s, p in sources.items()},
                pos_inputs={s: str(p) for s, p in paths.items()},
                input_sha256={s: hashlib.sha256(t.encode()).hexdigest() for s, t in contents.items()},
                transformer=str(transformer), pos_transformer=str(pos_transformer), resources=resources,
                pos=dict(seed=1111, max_steps=50000, eval_interval=100, patience=3000,
                         transformer_finetuning=False, label_format='protected-xpos-v1'), splits=counts)
    if spec_file.exists():
        if read_json(spec_file) != spec:
            raise ValueError('Input settings changed; use a fresh workspace')
        for split in SPLITS:
            load_pos_inputs(spec, split)
        return spec
    for split, path in paths.items():
        if path.exists() and path.read_text() != contents[split]:
            raise ValueError('Existing POS input differs; use a fresh workspace')
    for split, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents[split])
    write_json(spec_file, spec)
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', required=True)
    parser.add_argument('--lang', required=True)
    for split in SPLITS:
        parser.add_argument('--' + split, type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--transformer', type=Path, required=True)
    parser.add_argument('--pos-transformer', type=Path)
    parser.add_argument('--pretrain', type=Path)
    parser.add_argument('--forward-charlm', type=Path)
    parser.add_argument('--backward-charlm', type=Path)
    args = parser.parse_args()
    result = prepare(args.corpus, args.lang, {s: getattr(args, s) for s in SPLITS}, args.output,
                     args.transformer, dict(pretrain=args.pretrain, forward_charlm=args.forward_charlm,
                                           backward_charlm=args.backward_charlm), args.pos_transformer, args.spec)
    print(json.dumps(dict(status='ready', corpus=result['dataset'], splits=result['splits'])))


if __name__ == '__main__':
    main()
