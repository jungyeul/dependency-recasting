"""Render portable LaTeX appendix additions from audited saved-model results."""
import argparse
import csv
import json
import re
from pathlib import Path
import subprocess
import sys
import time

METHODS = ('swap', 'compound-swap', 'sr-gap', 'ml-gap', 'set-based')
NAMES = dict(zip(METHODS, ('Single-Swap', 'Compound-Swap', 'SR-GAP', 'ML-GAP', 'Set-based')))
CODES = dict(zip(('grc_perseus','en_ewt','fi_tdt','fr_gsd','he_htb','ru_gsd','ta_ttb','ug_udt','wo_wtb','en_penn'),
                 ('grc','en','fi','fr','he','ru','ta','ug','wo','ptb')))


def load(path):
    return json.loads(Path(path).read_text())


def number(value):
    return '--' if value is None else f'{value:.2f}'


def signed(value):
    return '0.00' if round(value, 2) == 0 else f'{value:+.2f}'


def integer(value):
    return f'{value:,}'.replace(',', '{,}')


def escape(text):
    replacements = {'\\':r'\textbackslash{}', '&':r'\&', '%':r'\%', '$':r'\$', '#':r'\#',
                    '_':r'\_', '{':r'\{', '}':r'\}', '~':r'\textasciitilde{}', '^':r'\textasciicircum{}'}
    return ''.join(replacements.get(c,c) for c in str(text))


def table(header, rows, caption, label, left=2):
    assert all(len(row) == len(header) for row in rows), label
    alignment = '@{}' + 'l'*left + '*{' + str(len(header)-left) + '}{r}@{}'
    lines = [r'\begin{table*}[t]',r'\centering\footnotesize',r'\setlength{\tabcolsep}{3pt}',
             r'\begin{tabular}{'+alignment+'}',r'\toprule', ' & '.join(header)+r' \\',r'\midrule']
    lines += [' & '.join(row)+r' \\' for row in rows]
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table*}']
    return '\n'.join(lines)+'\n'


def scores_table(data, corpora, groups, caption, label):
    by_id = {r['id']:r for r in data['runs']}
    rows = []
    for method in METHODS:
        first = True
        for key, name in groups:
            for metric in ('UAS','LAS'):
                values = [by_id[c+'/'+method]['groups'][key][metric] for c in corpora]
                cells = [NAMES[method] if first else '']
                if len(groups)>1:
                    cells.append(name if metric=='UAS' else '')
                cells.append(metric)
                cells += [number(v) for v in values]
                cells.append(number(sum(values)/len(values)) if metric=='LAS' and all(v is not None for v in values) else '')
                rows.append(cells);first=False
    left = 3 if len(groups)>1 else 2
    header = ['Parser']+(['Gold subset'] if left==3 else [])+['Metric']
    header += [r'\textsc{'+CODES[c]+'}' for c in corpora]+[r'\textsc{avg}']
    return table(header,rows,caption,label,left)


def nonprojective_section(beam, corpora):
    by_id = {r['id']:r for r in beam['runs']}
    first = {c:by_id[c+'/swap']['groups'] for c in corpora}
    rows = [[label]+[integer(first[c][group]['tokens']) for c in corpora]
            for group,label in [('all','All test tokens'),('projective_sentence','Tokens in projective sentences'),
                                ('nonprojective_sentence','Tokens in non-projective sentences'),('nonprojective_arc','Gold non-projective arcs')]]
    text = r'''\section{Accuracy on non-projective structures}
\label{app:nonprojective-results}

We define all subsets from the gold dependency tree before examining
any predictions. Sentence subsets include every token in a gold
projective or non-projective sentence, respectively. For the arc
subset, a gold arc $h\rightarrow d$ is non-projective when some
lexical position strictly between $h$ and $d$ is not a descendant
of $h$. The artificial root dominates every lexical position.
This dominance criterion agrees with the projectivity test used
in the conversion audit; it is not simply a count of crossing
word-to-word arcs in a drawing.

Every subset includes punctuation and uses the same relation-subtype
normalization as the main evaluation. A failed sentence contributes
zero correct attachments to all of its tokens belonging to the
specified gold subset. Restricting the arc subset measures attachment
accuracy on gold non-projective arcs, rather than precision over
arcs classified as non-projective by the predicted tree.

'''
    text += table(['Denominator']+[r'\textsc{'+CODES[c]+'}' for c in corpora],rows,
                  r'Fixed test-token denominators shared by all five parsers. Sentence counts and gold non-projective sentence counts appear in Table~\ref{tab:data}. The gold non-projective arc set is fixed independently of predictions.',
                  'tab:nonprojective-denominators',1)
    text += '\n'+scores_table(beam,corpora,[('projective_sentence','Projective'),('nonprojective_sentence','Non-projective')],
                  r'Beam-4 UAS and LAS (\%) partitioned by gold sentence projectivity. All original tokens in each sentence subset remain in its denominator. \textsc{avg} is the unweighted mean LAS over the ten datasets.',
                  'tab:projectivity-sentence-scores')
    text += '\n'+scores_table(beam,corpora,[('nonprojective_arc','Non-projective arcs')],
                  r'Beam-4 attachment accuracy (\%) restricted to gold non-projective arcs, using the denominators in Table~\ref{tab:nonprojective-denominators}. \textsc{avg} is the unweighted mean LAS over the ten datasets.',
                  'tab:nonprojective-arc-scores')
    means = {m: {g: sum(by_id[c+'/'+m]['groups'][g]['LAS'] for c in corpora)/len(corpora)
                  for g in ('nonprojective_sentence','nonprojective_arc')} for m in METHODS}
    sentence_winner = max(METHODS,key=lambda m:means[m]['nonprojective_sentence'])
    arc_winner = max(METHODS,key=lambda m:means[m]['nonprojective_arc'])
    text += ('\nThe highest observed unweighted mean LAS on gold non-projective '
             'sentences is '+NAMES[sentence_winner]+' ('+number(means[sentence_winner]['nonprojective_sentence'])+
             '), whereas '+NAMES[arc_winner]+' has the highest observed mean on the gold '
             'non-projective arc subset ('+number(means[arc_winner]['nonprojective_arc'])+').\n')
    text += r'''
These strata describe different evaluation populations. The
non-projective-sentence scores include projective arcs occurring
within those sentences, whereas the arc-restricted scores isolate
the gold non-projective attachments. Hebrew has only two gold
non-projective test sentences and PTB has eight
(Table~\ref{tab:data}); their subset scores consequently describe
small samples. The reported macro-averages weight each dataset
equally rather than pooling their token denominators.
'''
    return text


def mask_name(value):
    return escape(value.removeprefix('dependency-anchors-'))


def audit_section(manifest,beam,greedy=None):
    corpora=manifest['corpora'];rows=[]
    log=Path(manifest['swap_regression_log']).read_text()
    test_count=int(re.findall(r'Ran (\d+) tests',log)[-1])
    certified=all(j['constraint_version']=='dependency-anchors-swap-v3'
                  for j in manifest['jobs'] if j['method'] in ('swap','compound-swap'))
    for m in METHODS:
        jobs=[j for j in manifest['jobs'] if j['method']==m]
        selection={j['selection_constraints'] for j in jobs};final={j['constraint_version'] for j in jobs}
        assert len(selection)==len(final)==1
        rows.append([NAMES[m],r'\texttt{'+mask_name(next(iter(selection)))+'}',r'\texttt{'+mask_name(next(iter(final)))+'}'])
    text = r'''\section{Decoder verification and provenance}
\label{app:decoder-audit}

The reported decoding comparisons reuse the previously selected
seed-1111 checkpoints from the completed ten-pass runs. We perform no
retraining and no retrospective checkpoint selection. SWAP and
SR-GAP predictions use corrected continuation constraints, while
the selected weights remain fixed. ML-GAP and set-based parsing
retain their existing constraint versions. Table~\ref{tab:constraint-provenance}
separates the constraint versions used for checkpoint selection
from those used for the reported saved-model decoding.
Checkpoint fingerprints and selected epochs are checked separately
for every model; greedy and beam-4 predictions must match both.

'''
    text += table(['Parser','Selection mask','Decoding mask'],rows,
                  r'Constraint provenance. Version labels omit the common \texttt{dependency-anchors-} prefix. Models were selected by greedy development LAS under their original selection masks. Corrected decoding preserves those selected weights.',
                  'tab:constraint-provenance',3)
    text += r'''
The SWAP corrections preserve usable unread dependents after root
commitment and prevent committing a root above an inaccessible
unfinished non-root projection. Neither correction changes the
native teacher-forcing loss.
'''
    if certified:
        text += r'''
The SWAP v3 mask requires every candidate successor to admit a
complete derivation under the fixed learned inventory, at every
buffer length. It admits neither a proven dead end nor an
inconclusive bounded search. The structural search uses no gold
arcs or model scores. Appendix~\ref{app:proofs} gives the state
abstraction, finite-search argument and conditional completion
guarantee.
'''
    text += ('\nA fixed sample of 1,000 PTB training sentences per SWAP variant '
             'admitted every gold oracle action under the reported masks. '
             'Each complete replay checks inventory membership and every local guard; '
             'its remaining suffix certifies completion at each prefix. '
             'The audits covered 63,672 single-SWAP and 63,657 compound-SWAP '
             'oracle decisions. '+str(test_count)+' SWAP regression tests checked '
             'gold replay, finite-state exploration, native neural consistency '
             'and continuation constraints.\n')
    if certified:
        text += ('The added checks compare compressed completion search with '
                 'exhaustive concrete-state reachability under full and sparse '
                 'inventories and exercise long prefixes with restricted '
                 'root-closing directions.\n')
    text += r'''

We independently parse each saved indexed projection without
sorting children or applying repairs. The audit checks canonical
child order, complete token coverage, preservation of words and
supplied POS, the unique direct lexical anchor, the root convention,
and single-root dependency validity. Independently recovered heads
and relation labels must equal the saved prediction records.
A missing completed tree is classified separately from a completed
tree outside the inverse domain.

'''
    rows=[]
    for method in METHODS:
        for search,data in [('Beam-4',beam)]+([('Greedy',greedy)] if greedy else []):
            runs=[r for r in data['runs'] if r['method']==method]
            valid=sum(r['audit'].get('valid_completed',0) for r in runs)
            incomplete=sum(r['audit'].get('incomplete',0) for r in runs)
            invalid=sum(r['audit'].get('invalid_completed',0) for r in runs)
            rows.append([NAMES[method],search,integer(valid),integer(incomplete),integer(invalid)])
    text += table(['Parser','Search','Valid completed','Incomplete','Invalid completed'],rows,
                  r'Independent test-output audit, summed over the ten datasets. Every original sentence has a record. Incomplete and invalid completed predictions both receive zero attachment credit in the primary evaluation.',
                  'tab:independent-decoder-audit',2)
    for name,data in [('Beam-4',beam)]+([('Greedy',greedy)] if greedy else []):
        totals={k:sum(r['audit'].get(k,0) for r in data['runs'])
                for k in ('valid_completed','incomplete','invalid_completed')}
        count=sum(totals.values())
        text += ('\n'+name+' decoding has '+integer(count)+' model--sentence '
                 'combinations: '+integer(totals['valid_completed'])+
                 ' valid completed predictions, '+integer(totals['incomplete'])+
                 ' incomplete decodes, and '+integer(totals['invalid_completed'])+
                 ' invalid completed projections.\n')
        failures=[(r,f) for r in data['runs'] for f in r['failures']]
        if failures:
            text += ('All original tokens in failed sentences remain in the '
                     'denominator with zero correct attachments.\n')
        elif certified:
            text += ('Every requested test sentence receives a complete valid '
                     'analysis without repair.\n')
    return text


def workload_section(work,corpora):
    by_id={r['id']:r for r in work['runs']}
    rows=[[NAMES[m]]+[number(by_id[c+'/'+m]['mean']['actions']) for c in corpora] for m in METHODS]
    text=r'''\section{Oracle derivation workload}
\label{app:oracle-workload}

We extract each system's static reference derivation from the same
gold test dependencies and supplied predicted POS. Counts include
unary dependency projections, the artificial-root convention, and
\textsc{Finish} where the system uses it. These are formal oracle
workloads over common target trees, independently of the structures
produced by decoding and of whether every reference action belongs
to the learned classifier inventory.

'''
    text+=table(['Parser']+[r'\textsc{'+CODES[c]+'}' for c in corpora],rows,
                r'Mean static-oracle action count per gold test sentence. Every sentence is retained. The exact action identities in Proposition~\ref{prop:actions} are checked independently for every reference derivation.',
                'tab:oracle-action-workload',1)
    specs=[('swap','words','Input words $n$'),('swap','leaf_words','Words without dependents $u$'),
           ('swap','returns','Returned lexical items $r$'),('compound-swap','return_actions','Compound-return actions $b$'),
           ('sr-gap','gaps','SR-GAP gap actions $g$'),('ml-gap','gaps','ML-GAP gap actions $g$')]
    rows=[[label]+[number(by_id[c+'/'+m]['mean'][key]) for c in corpora] for m,key,label in specs]
    text+=table(['Quantity']+[r'\textsc{'+CODES[c]+'}' for c in corpora],rows,
                r'Mean reference-workload components per gold test sentence. The two SWAP oracles return the same total number of lexical items; compound returns group those items into fewer return actions. Set-based parsing has neither returns nor gap actions.',
                'tab:oracle-access-workload',1)
    text+=r'''
For every gold sentence, the two SWAP oracles have the same lexical
return count. Their action-count difference is exactly $r-b$,
including the later shifts required by both variants. All five
observed oracle lengths satisfy Proposition~\ref{prop:actions}.
These decision counts do not measure wall-clock decoding cost or
GPU memory. The implementation-specific memory measurements and
the role of recurrent activation storage are discussed separately
in Appendix~\ref{sec:training-memory}.
'''
    return text


def comparison_section(beam,greedy,corpora):
    b={r['id']:r for r in beam['runs']};g={r['id']:r for r in greedy['runs']}
    for key in b:
        assert b[key]['checkpoint_sha256']==g[key]['checkpoint_sha256']
        assert b[key]['selected_epoch']==g[key]['selected_epoch']
        assert b[key]['final_constraints']==g[key]['final_constraints']
    text=r'''\section{Paired greedy and beam-4 results}
\label{app:search-results}

For every parser--dataset pair, greedy and beam-4 decoding use the
same selected checkpoint, cached word/POS inputs, final dependency
constraints, numerical precision, and full test denominator.
SWAP and SR-GAP greedy predictions are regenerated under the final
masks; their pre-correction predictions are not used. ML-GAP and
set-based greedy predictions are retained from their unchanged
selected-model evaluations after verifying checkpoint identity,
input alignment, mask and decoder equivalence, independent inversion,
and exact attachment counts. The searches follow
Appendix~\ref{app:decoding},
including normalization over native-legal actions before the
dependency mask and the absence of a length penalty.

'''
    text+=scores_table(greedy,corpora,[('all','All')],
                      r'Greedy test UAS and LAS (\%) under the final constraints. The matching beam-4 scores appear in Table~\ref{tab:direct-results}. \textsc{avg} is the unweighted mean LAS over the ten datasets. Failed sentences retain all original tokens with zero credit.',
                      'tab:corrected-greedy-scores')
    rows=[];means=[]
    for m in METHODS:
        deltas=[b[c+'/'+m]['groups']['all']['LAS']-g[c+'/'+m]['groups']['all']['LAS'] for c in corpora]
        rows.append([NAMES[m]]+[signed(v) for v in deltas]+[signed(sum(deltas)/len(deltas))])
        means.append((m,sum(deltas)/len(deltas),sum(v>0 for v in deltas),sum(v<0 for v in deltas)))
    text+=table(['Parser']+[r'\textsc{'+CODES[c]+'}' for c in corpora]+[r'\textsc{avg}'],rows,
                r'Paired LAS changes from greedy to beam-4 decoding, in percentage points (beam-4 minus greedy). Checkpoint fingerprints, selected epochs, and final constraint versions match within every pair. \textsc{avg} is the unweighted mean change over the ten datasets.',
                'tab:paired-beam-changes',1)
    text+='\nThe mean paired LAS changes are '+', '.join(NAMES[m]+' ('+f'{v:+.2f}'+' points)' for m,v,_,_ in means)+'.\n'
    text+=r'''These are decoding changes at fixed model weights. They include
both attachment changes in returned analyses and changes in
whether a complete valid analysis is found. They do not measure
an effect of retraining or selecting a different checkpoint.
'''
    return text


def write_csvs(manifest,beam,work,greedy,out):
    for search,data in [('beam4',beam)]+([('greedy',greedy)] if greedy else []):
        with (out/(search+'-subset-scores.csv')).open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['dataset','parser','subset','sentences','tokens','correct_heads','correct_labeled_arcs','UAS','LAS'])
            for r in data['runs']:
                for name,x in r['groups'].items():w.writerow([r['corpus'],r['method'],name]+[x[k] for k in ['sentences','tokens','correct_heads','correct_labeled_arcs','UAS','LAS']])
    with (out/'model-provenance.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['dataset','parser','selected_epoch','checkpoint_sha256','selection_constraints','final_constraints','greedy_evaluation'])
        origins={r['id']:('retained_unchanged' if r.get('reused_unchanged_greedy') else 'fresh_saved_model_decode') for r in greedy['runs']} if greedy else {}
        for j in manifest['jobs']:w.writerow([j['corpus'],j['method'],j['selected_epoch'],j['expected_checkpoint_sha256'],j['selection_constraints'],j['constraint_version'],origins.get(j['id'],'')])
    with (out/'oracle-workload.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['dataset','parser','test_sentences','mean_words','mean_leaf_words','mean_actions','mean_lexical_returns','mean_compound_returns','mean_gaps','p95_actions','maximum_actions','training_action_classes'])
        for r in work['runs']:w.writerow([r['corpus'],r['method'],r['sentences']]+[r['mean'][k] for k in ['words','leaf_words','actions','returns','return_actions','gaps']]+[r['p95_actions'],r['maximum_actions'],r['action_classes']])


def render(manifest,results,out,final):
    beam=load(results/'beam4-subsets.json');work=load(results/'oracle-workload.json')
    assert len(beam['runs'])==len(work['runs'])==len(manifest['jobs'])
    corpora=manifest['corpora'];greedy=load(results/'greedy-subsets.json') if final else None
    if greedy:assert len(greedy['runs'])==len(manifest['jobs'])
    audit=load(manifest['gold_prefix_audit'])
    assert [(x['method'],x['sentences'],x['steps'],len(x['rejected'])) for x in audit]==[('swap',1000,63672,0),('compound-swap',1000,63657,0)]
    tests=Path(manifest['swap_regression_log']).read_text()
    counts=re.findall(r'Ran (\d+) tests',tests)
    assert counts and int(counts[-1])>=11 and '\nOK\n' in tests
    sections=[nonprojective_section(beam,corpora),audit_section(manifest,beam,greedy),workload_section(work,corpora)]
    if greedy:sections.append(comparison_section(beam,greedy,corpora))
    out.mkdir(parents=True,exist_ok=True)
    for i,text in enumerate(sections,1):(out/f'appendix-addition-{i}.tex').write_text(text)
    combined='% Paste after \\appendix in the existing manuscript. No input files or new macros are required.\n\n'+'\n\n'.join(sections)
    (out/('appendix-additions.tex' if final else 'appendix-first-three.tex')).write_text(combined)
    write_csvs(manifest,beam,work,greedy,out)
    print('Rendered',len(sections),'complete appendix additions at',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stage',choices=('static','final'),default='final');p.add_argument('--wait',action='store_true');p.add_argument('--queue',type=Path)
    a=p.parse_args();manifest=load(a.manifest)
    if a.stage=='final' and a.wait:
        while not all((Path(j['greedy_output'])/'result.json').exists() for j in manifest['jobs']):
            if a.queue and a.queue.exists():
                q=load(a.queue)
                if any(j['status']=='failed' for j in q['jobs']):raise RuntimeError('A greedy job failed; inspect its log rather than filling missing results')
            time.sleep(15)
        if not (a.results/'greedy-subsets.json').exists():
            subprocess.run([sys.executable,str(Path(__file__).with_name('analysis.py')),'--manifest',str(a.manifest),'--output',str(a.results),'--stage','greedy'],check=True)
    render(manifest,a.results,a.output,a.stage=='final')


if __name__=='__main__':main()
