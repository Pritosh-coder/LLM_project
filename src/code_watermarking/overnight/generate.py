"""Use historical CodeTracer sampling and source detection; matched baseline sampling."""
import ast
import math
import re
import numpy as np
import torch
from code_watermarking.watermark.green_red import green_tokens
from code_watermarking.robustness.formatting import format_code
from code_watermarking.robustness.variable_renaming import rename_identifiers
from code_watermarking.robustness.comment_removal import strip_comments
from grpo_mbpp_rollouts import sample, detect_text, solution_prefix
from .core import prompt
from .generation_protocol import prompt_for, complete_fence, extract_solution

KEY=b'overnight-public-experiment-key-v1'

def extract(text,entry):
    if not entry: return None
    blocks=re.findall(r'```(?:python|py)?\s*\n(.*?)```',text,flags=re.S|re.I)
    for candidate in [*blocks,text]:
        source=solution_prefix(candidate,entry)
        if source is not None: return source
    return None

@torch.inference_mode()
def baseline_sample(text,lm,tok,device,seed,method,cfg):
    ctx=tok(text,return_tensors='pt',add_special_tokens=False)['input_ids'].to(device)
    pids=ctx[0].tolist(); ids=[]; cache=None; entropies=[]
    rng=torch.Generator(device=device).manual_seed(seed)
    eos=lm.generation_config.eos_token_id; eos=set(eos if isinstance(eos,list) else [eos])
    for pos in range(cfg['grpo']['max_tokens']):
        out=lm(input_ids=ctx,past_key_values=cache,use_cache=True); cache=out.past_key_values
        logits=out.logits[:,-1,:].float(); entropy=float(torch.special.entr(logits.softmax(-1)).sum()); entropies.append(entropy)
        if len(ids)>=2 and (method=='green_red' or method=='sweet' and entropy>cfg['grpo']['entropy_threshold']):
            green=green_tokens(tuple(ids[-2:]),logits.shape[-1],key=KEY,fraction=.5)
            logits[0,list(green)]+=2.
        ctx=torch.multinomial((logits/.8).softmax(-1),1,generator=rng); ids.append(ctx.item())
        if ids[-1] in eos: break
    return pids,ids,[],np.empty((0,lm.config.hidden_size),dtype=np.float16)

@torch.inference_mode()
def generate(row,lm,tok,head,policy,device,seed,method,cfg):
    import grpo_mbpp_rollouts as old
    old.TOKEN_CAP=cfg['grpo']['max_tokens']; old.ENTROPY_THRESHOLD=cfg['grpo']['entropy_threshold']
    if method in ('unwatermarked','green_red','sweet'):
        pids,ids,acts,h=baseline_sample(prompt(row),lm,tok,device,seed,method,cfg)
    else:
        fixed=2. if method=='sft' else float(method.split(':')[1]) if method.startswith('fixed:') else None
        pids,ids,acts,h=sample(prompt(row),lm,tok,head,policy,device,seed,fixed_delta=fixed)
    text=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return dict(task_id=row['task_id'],method=method,seed=seed,prompt_token_ids=pids,token_ids=ids,completion=text,source=extract(text,row.get('entry')),decisions=acts,truncated=len(ids)==cfg['grpo']['max_tokens']),h

@torch.inference_mode()
def green_detect(source,lm,tok,device,method,cfg):
    ids=tok(source,add_special_tokens=False)['input_ids']; grams=set(); green=n=0
    if tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)!=source: return {'z_score':None,'scored_tokens':0,'status':'roundtrip_mismatch'}
    entropy=None
    if method=='sweet' and len(ids)>2:
        logits=lm(input_ids=torch.tensor([ids],device=device),use_cache=False).logits[0].float()
        entropy=torch.special.entr(logits.softmax(-1)).sum(-1).tolist()
    for i in range(2,len(ids)):
        gram=tuple(ids[i-2:i+1])
        if gram in grams or (entropy is not None and entropy[i-1]<=cfg['grpo']['entropy_threshold']): continue
        grams.add(gram); n+=1; green+=gram[-1] in green_tokens(gram[:2],lm.config.vocab_size,key=KEY,fraction=.5)
    return dict(z_score=(2*green-n)/math.sqrt(n) if n>=20 else None,scored_tokens=n,status='ok' if n>=20 else 'too_short')


def variants(source,seed,attacks,refactorer=None):
    funcs={'ruff':lambda s:format_code(s,tool='ruff'),'black':lambda s:format_code(s,tool='black'),'comment_removal':strip_comments,'variable_renaming':lambda s:rename_identifiers(s,seed=seed)}
    if refactorer is not None: funcs['llm_refactoring']=refactorer
    result={}
    for name in attacks:
        if source is None: result[name]=(None,'no_extraction'); continue
        try:
            new=funcs[name](source); ast.parse(new); result[name]=(new,'unchanged' if new==source else 'changed')
        except Exception as e: result[name]=(None,f'failed: {type(e).__name__}: {e}')
    return result

@torch.inference_mode()
def assess(record,row,lm,tok,head,device,grader,cfg,detector='codetracer',attacks=()):
    cache={}
    def one(source):
        if source in cache: return cache[source].copy()
        if source is None: det={'z_score':None,'scored_tokens':0,'status':'no_extraction'}
        elif detector=='codetracer' and cfg.get('detector_config'):
            from .feature_cache import codetracer_features
            from code_watermarking.evaluation.sensitivity import rescore
            feature=codetracer_features(source,tok,head,lm,device,
                include_entropy=cfg['detector_config'].get('entropy_threshold') is not None)
            det={**rescore(feature['features'],**cfg['detector_config']),
                 'status':'ok' if feature['status']=='ok' else feature['status']}
        elif detector=='codetracer': det=detect_text(source,tok,head,device)
        else: det=green_detect(source,lm,tok,device,detector,cfg)
        result={**det,'passed':grader.grade(row,source),'source':source}; cache[source]=result
        return result.copy()
    orig=one(record['source']); transformed={}
    from code_watermarking.robustness.llm_refactoring import refactor
    refactorer=lambda source:refactor(source,dict(model=lm,tokenizer=tok,device=device,max_new_tokens=512))
    for name,(source,status) in variants(record['source'],record['seed'],attacks,refactorer).items():
        transformed[name]={**one(source),'transform_status':status}
    return orig,transformed


@torch.inference_mode()
def phase2_generate(row, lm, tok, head, policy, device, seed, method, cfg, *, protocol='legacy', action_mode='sampled'):
    """Matched diagnostic sampler with explicit stop reasons and action traces."""
    from .core import MODEL, REVISION
    if action_mode not in ('sampled', 'mean'):
        raise ValueError('action_mode must be sampled or mean')
    text_prompt = prompt_for(row, tok, protocol)
    ctx = tok(text_prompt, return_tensors='pt', add_special_tokens=False)['input_ids'].to(device)
    prompt_ids = ctx[0].tolist()
    window = ctx[:, -2:]
    token_rng = torch.Generator(device=device).manual_seed(seed)
    action_rng = torch.Generator(device=device).manual_seed(seed + 1_000_000)
    eos_ids = set()
    eos_sources = (getattr(lm.generation_config, 'eos_token_id', None),) if protocol == 'legacy' else (
        getattr(tok, 'eos_token_id', None), getattr(lm.generation_config, 'eos_token_id', None))
    for value in eos_sources:
        if value is not None:
            eos_ids.update(value if isinstance(value, (list, tuple, set)) else [value])
    for token in getattr(tok, 'additional_special_tokens', []) if protocol == 'chat' else []:
        if any(word in token.lower() for word in ('im_end', 'end_of_turn', 'eot_id')):
            index = tok.convert_tokens_to_ids(token)
            if isinstance(index, int) and index >= 0:
                eos_ids.add(index)
    cache = None
    ids, decisions, hidden, entropies = [], [], [], []
    eligible = 0
    green_mass = []
    stop = 'length_limit'
    fixed = 2.0 if method == 'sft' else float(method.split(':', 1)[1]) if method.startswith('fixed:') else None
    for pos in range(cfg['grpo']['max_tokens']):
        output = lm(input_ids=ctx, past_key_values=cache, use_cache=True,
                    output_hidden_states=method not in ('unwatermarked', 'green_red', 'sweet') and fixed is None)
        cache = output.past_key_values
        logits = output.logits[:, -1, :].float()
        probs = logits.softmax(-1)
        entropy = float(torch.special.entr(probs).sum())
        entropies.append(entropy)
        if method in ('green_red', 'sweet'):
            if len(ids) >= 2 and (method == 'green_red' or entropy > cfg['grpo']['entropy_threshold']):
                green = green_tokens(tuple(ids[-2:]), logits.shape[-1], key=KEY, fraction=.5)
                eligible += 1
                green_mass.append(float(probs[0, list(green)].sum()))
                logits[0, list(green)] += 2.0
                decisions.append({'position': pos, 'delta': 2.0, 'entropy': entropy})
        elif method != 'unwatermarked' and entropy > cfg['grpo']['entropy_threshold']:
            pred = head(window)
            if float(pred['switch'].sigmoid()) > .5:
                eligible += 1
                scores = pred['logits'][0]
                if scores.numel() != logits.shape[-1]:
                    raise ValueError('Tokenizer, CodeTracer and LM vocabularies differ')
                green = torch.sort(scores, descending=True).indices[:scores.numel() // 2]
                green_mass.append(float(probs[0, green].sum()))
                if fixed is None:
                    h = output.hidden_states[-1][0, -1].to(torch.float16)
                    mean = policy(h.float()).reshape(())
                    latent = mean if action_mode == 'mean' else mean + torch.randn((), generator=action_rng, device=device)
                    delta = float((3.0 * latent.sigmoid()).item())
                    hidden.append(h.cpu().numpy())
                    decisions.append({'position': pos, 'entropy': entropy, 'latent': float(latent),
                                      'mean': float(mean), 'delta': delta,
                                      'old_logp': float(-.5 * ((latent - mean).square() + math.log(2 * math.pi)))})
                else:
                    delta = fixed
                    decisions.append({'position': pos, 'entropy': entropy, 'delta': delta})
                if delta:
                    logits[0, green] += delta
        ctx = torch.multinomial((logits / .8).softmax(-1), 1, generator=token_rng)
        token_id = int(ctx.item())
        ids.append(token_id)
        if token_id in eos_ids:
            stop = 'eos_or_end_of_turn'
            break
        if protocol == 'chat' and complete_fence(tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False), row['entry']):
            stop = 'complete_fence'
            break
        window = torch.cat((window[:, -1:], ctx), dim=1)
    completion = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    source = extract_solution(completion, row.get('entry'), protocol)
    strengths = [d['delta'] for d in decisions if d['delta'] > 0]
    result = dict(task_id=row['task_id'], method=method, seed=seed, protocol=protocol, action_mode=action_mode,
                  model=MODEL, model_revision=REVISION, prompt_token_ids=prompt_ids, token_ids=ids,
                  generated_token_count=len(ids), completion=completion, source=source,
                  stopping_reason=stop, eos_reached=stop=='eos_or_end_of_turn',
                  length_limit_reached=stop=='length_limit', truncated=stop=='length_limit',
                  extraction_success=source is not None, syntax_valid=source is not None,
                  eligible_positions=eligible, watermark_actions=len(strengths), decisions=decisions,
                  strength_mean=float(np.mean(strengths)) if strengths else None,
                  strength_std=float(np.std(strengths)) if strengths else None,
                  mean_green_probability_mass=float(np.mean(green_mass)) if green_mass else None,
                  pre_bias_entropies=entropies)
    h = np.stack(hidden) if hidden else np.empty((0, policy.in_features), dtype=np.float16)
    return result, h
