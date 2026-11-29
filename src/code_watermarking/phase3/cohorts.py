"""Validate independent prompt cohorts without loading reference answers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REQUIRED={'source_id','source_dataset','source_revision','split','text','entry'}
FORBIDDEN={'code','reference','reference_solution','test_list','host_tests','solution'}


def prompt_digest(row):
    normalized=' '.join(row['text'].split())+'\n'+row['entry'].strip()
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def load_manifest(path: Path, *, min_prompts=300):
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rows)<min_prompts:
        raise ValueError(f'Need at least {min_prompts} distinct prompts in {path}')
    ids=set();digests=set()
    for row in rows:
        if not REQUIRED.issubset(row) or FORBIDDEN.intersection(row):
            raise ValueError('Manifest is missing provenance fields or contains answer/test data')
        if not isinstance(row['source_id'],(str,int)) or isinstance(row['source_id'],bool):
            raise ValueError('source_id must be a string or integer')
        if not all(isinstance(row[field],str) for field in ('source_dataset','source_revision','split','text','entry')):
            raise ValueError('Invalid prompt provenance field type')
        if str(row['split']).lower()=='test':
            raise ValueError('Final/test split cannot be used for calibration')
        if not row['text'].strip() or not row['entry'].strip():
            raise ValueError('Empty calibration prompt or entry')
        identity=(str(row['source_dataset']),str(row['source_revision']),str(row['source_id']))
        digest=prompt_digest(row)
        if identity in ids or digest in digests:
            raise ValueError('Duplicate source ID or normalized prompt')
        ids.add(identity);digests.add(digest)
    return rows,ids,digests


def verify_independent(calibration,validation,*,excluded_ids=(),excluded_digests=()):
    cal,cal_ids,cal_hashes=calibration
    val,val_ids,val_hashes=validation
    if cal_ids & val_ids or cal_hashes & val_hashes:
        raise ValueError('Calibration and FPR validation cohorts overlap')
    if (cal_ids|val_ids)&set(excluded_ids) or (cal_hashes|val_hashes)&set(excluded_digests):
        raise ValueError('Cohort overlaps a tuning or policy-selection prompt')
    return {'calibration_prompts':len(cal),'fpr_validation_prompts':len(val),
            'calibration_prompt_sha256':hashlib.sha256(''.join(sorted(cal_hashes)).encode()).hexdigest(),
            'fpr_validation_prompt_sha256':hashlib.sha256(''.join(sorted(val_hashes)).encode()).hexdigest(),
            'overlap_count':0,'final_test_used':False}
