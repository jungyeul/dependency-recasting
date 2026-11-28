"""Select the new T5 training occurrences and validate subset LAS counts."""
import math

def filter_training(data,training_file,selected_groups=None):
    retained={}
    for line in training_file.open():
        r=__import__('json').loads(line)
        if selected_groups is not None and r['group'] not in selected_groups:continue
        key=(r['group'],r['sentence'])
        if key in retained:raise ValueError('Retained source occurrence appears twice')
        retained[key]=r
    expected=len(retained);weight_sum=0.
    groups={}
    for name,(rows,metrics) in data['groups'].items():
        kept=[]
        for row in rows:
            key=(name,row.get('local_index',row['index']))
            if key not in retained:continue
            record=retained.pop(key)
            if row['source']!=record['source'].split() or row['target']!=record['target'].split():
                raise ValueError('A retained pair differs from the parser-derived source or target')
            w=float(record['training_weight'])
            if not math.isfinite(w) or w<=0:raise ValueError('Invalid retained-pair weight')
            kept.append(dict(row,training_weight=w));weight_sum+=w
        groups[name]=(kept,metrics)
    if retained or sum(len(rows) for rows,_ in groups.values())!=expected:
        raise ValueError('Retained training occurrence IDs did not match parser data')
    if selected_groups is None and abs(weight_sum-expected)>1e-5:raise ValueError('Training weights are not normalized')
    adjusted={};totals={}
    for name,(rows,metrics) in groups.items():
        total=0;correct=0
        for row in rows:
            template=data['templates'][row['index']-1]
            total+=len(template.tokens)
            for token in template.tokens:
                correct+=int(row['heads'][token.idx]==token.head and
                    row['relations'][token.idx].split(':')[0]==token.deprel.split(':')[0])
        if not total:raise ValueError('No retained training tokens for a parser group')
        adjusted[name]=(rows,dict(metrics,las=100*correct/total))
        totals[name]=total
    result=dict(data,groups=adjusted,group_totals=totals)
    return result,dict(retained_pairs=expected,weight_sum=weight_sum,groups={k:len(v[0]) for k,v in groups.items()})


