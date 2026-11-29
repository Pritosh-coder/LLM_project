"""Pinned MBPP cohorts and disjoint prompt checks."""
from __future__ import annotations

import difflib
import hashlib
import random

from code_watermarking.overnight.core import DATA_REV,prepare
from code_watermarking.phase3.cohorts import prompt_digest


def identity(row):
    return str(row['task_id']),prompt_digest(row)


def assert_disjoint(cohorts, *, near_threshold=.96):
    seen_ids={};seen_hashes={};texts=[]
    for name,rows in cohorts.items():
        for row in rows:
            ident,digest=identity(row)
            if ident in seen_ids or digest in seen_hashes:
                raise ValueError(f'Duplicate prompt across cohorts: {name}')
            seen_ids[ident]=name;seen_hashes[digest]=name
            normalized=' '.join(row['text'].lower().split())
            texts.append((name,normalized))
    # Cheap near-duplicate screen only compares prompts with similar lengths.
    for i,(name,left) in enumerate(texts):
        for other,right in texts[i+1:]:
            if name==other or min(len(left),len(right))<30:continue
            if min(len(left),len(right))/max(len(left),len(right))<near_threshold:continue
            if difflib.SequenceMatcher(None,left,right,autojunk=False).ratio()>=near_threshold:
                raise ValueError(f'Near-duplicate prompts in {name} and {other}')


def choose_cohorts(splits,feasibility_ids,grader,cfg):
    pool=list(splits['train']);random.Random(cfg['seed']).shuffle(pool)
    required=cfg['pilot']['tasks']+cfg['main']['tasks']+cfg['ablations']['tasks']
    train=[]
    for row in pool:
        if row.get('entry') and row.get('host_tests') and grader.canonical_ok(row):train.append(row)
        if len(train)>=required:break
    validation=[]
    for row in splits['validation']:
        if row['task_id'] not in set(feasibility_ids) and row.get('entry') and row.get('host_tests') and grader.canonical_ok(row):
            validation.append(row)
        if len(validation)>=cfg['selection']['tasks']:break
    pilot=train[:cfg['pilot']['tasks']]
    main=train[cfg['pilot']['tasks']:cfg['pilot']['tasks']+cfg['main']['tasks']]
    ablation=train[cfg['pilot']['tasks']+cfg['main']['tasks']:
                   cfg['pilot']['tasks']+cfg['main']['tasks']+cfg['ablations']['tasks']]
    selection=validation[:cfg['selection']['tasks']]
    if len(pilot)<cfg['pilot']['tasks'] or len(main)<cfg['main']['tasks'] or len(ablation)<cfg['ablations']['tasks']:
        raise ValueError('Not enough canonical train tasks for disjoint train cohorts')
    if len(selection)<cfg['selection']['tasks']:raise ValueError('Not enough validation selection tasks')
    assert_disjoint({'pilot':pilot,'main':main,'ablation':ablation,'selection':selection})
    return {'pilot':pilot,'main':main,'ablation':ablation,'selection':selection}


def heldout_rows(grader,cfg,excluded_rows,*,excluded_task_ids=()):
    from datasets import load_dataset
    from mbpp_reward_adapter_smoke import check_for_task
    raw=list(load_dataset('google-research-datasets/mbpp','full',split='test',revision=DATA_REV))
    random.Random(cfg['seed']+9001).shuffle(raw)
    excluded_ids={str(row['task_id']) for row in excluded_rows}
    excluded_ids.update(str(task_id) for task_id in excluded_task_ids)
    excluded_hashes={prompt_digest(row) for row in excluded_rows if row.get('entry')}
    excluded_texts=[' '.join(row['text'].lower().split()) for row in excluded_rows]
    result=[]
    for row in raw:
        try:entry,tests=check_for_task(row)
        except (ValueError,SyntaxError,TypeError):continue
        row.update(entry=entry,host_tests=tests,split='test')
        text=' '.join(row['text'].lower().split())
        if str(row['task_id']) in excluded_ids or prompt_digest(row) in excluded_hashes:continue
        if any(min(len(text),len(previous))>=30 and
               min(len(text),len(previous))/max(len(text),len(previous))>=.96 and
               difflib.SequenceMatcher(None,text,previous,autojunk=False).ratio()>=.96
               for previous in excluded_texts):continue
        if grader.canonical_ok(row):result.append(row)
        if len(result)>=cfg['benchmark']['max_tasks']:break
    if len(result)<cfg['benchmark']['min_tasks']:
        raise ValueError('Insufficient canonical held-out MBPP tasks')
    return result
