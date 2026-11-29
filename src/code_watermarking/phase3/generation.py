"""Chat-protocol adaptive SWEET generation with frozen keyed green sets."""
from __future__ import annotations

import math

import numpy as np
import torch

from code_watermarking.watermark.green_red import green_tokens
from code_watermarking.overnight.generate import KEY
from code_watermarking.overnight.generation_protocol import prompt_for,complete_fence,extract_solution
from .policy import PolicyContextError,context_features,sample_action


@torch.inference_mode()
def generate_sweet(row,lm,tok,device,seed,cfg,*,fixed_bias=None,policy=None,
                   action_mode='sampled',diagnostics_context=None,numerics='corrected',
                   diagnostics_sink=None):
    if (fixed_bias is None)==(policy is None):
        raise ValueError('Choose exactly one fixed bias or policy')
    if fixed_bias is not None and (not math.isfinite(fixed_bias) or fixed_bias<0):
        raise ValueError('Invalid fixed SWEET bias')
    if action_mode not in ('sampled','mean'):
        raise ValueError('Unknown policy action mode')
    if numerics not in ('corrected','legacy'):raise ValueError('Unknown numerical mode')
    maximum=cfg['max_new_tokens']
    prompt=prompt_for(row,tok,'chat')
    ctx=tok(prompt,return_tensors='pt',add_special_tokens=False)['input_ids'].to(device)
    prompt_ids=ctx[0].tolist()
    token_rng=torch.Generator(device=device).manual_seed(seed)
    action_rng=torch.Generator(device=device).manual_seed(seed+1_000_000)
    eos={int(tok.eos_token_id)}
    model_eos=lm.generation_config.eos_token_id
    if model_eos is not None:
        eos.update(model_eos if isinstance(model_eos,(list,tuple,set)) else [model_eos])
    ids=[];decisions=[];features=[];entropies=[];green_masses=[];cardinalities=[]
    cache=None;stop='length_limit'
    for position in range(maximum):
        output=lm(input_ids=ctx,past_key_values=cache,use_cache=True,
                  output_hidden_states=policy is not None)
        cache=output.past_key_values
        logits=output.logits[:,-1,:].float()
        probs=logits.softmax(-1)
        entropy=float(torch.special.entr(probs).sum())
        if numerics=='corrected' and not math.isfinite(entropy):
            raise PolicyContextError('entropy_nonfinite',
                {**(diagnostics_context or {}),'task_id':row['task_id'],'seed':seed,
                 'token_position':position,'model_dtype':str(output.logits.dtype),
                 'raw_entropy':entropy})
        entropies.append(entropy)
        decision=None
        if len(ids)>=cfg['context_width'] and entropy>cfg['entropy_threshold']:
            probability_sum=float(probs.double().sum())
            if numerics=='corrected' and (not torch.isfinite(probs).all() or
                    bool((probs<0).any()) or abs(probability_sum-1.)>1e-5):
                raise PolicyContextError('probability_distribution_invalid',
                    {**(diagnostics_context or {}),'task_id':row['task_id'],'seed':seed,
                     'token_position':position,'model_dtype':str(output.logits.dtype),
                     'probability_sum':probability_sum})
            context=tuple(ids[-cfg['context_width']:])
            green_set=green_tokens(context,logits.shape[-1],key=KEY,fraction=cfg['green_fraction'])
            green=torch.tensor(sorted(green_set),device=device,dtype=torch.long)
            q=float(probs[0,green].sum()) if numerics=='legacy' else float(probs[0,green].double().sum())
            if diagnostics_sink is not None:
                diagnostics_sink.append({'token_position':position,'raw_entropy':entropy,
                    'raw_green_probability_mass':q,'probability_sum':probability_sum,
                    'model_dtype':str(output.logits.dtype),
                    'hidden_dtype':str(output.hidden_states[-1].dtype) if policy else None})
            green_masses.append(q);cardinalities.append(len(green_set))
            if policy is None:
                delta=fixed_bias
                decision={'position':position,'delta':delta,'entropy':entropy,
                          'green_probability_mass':q,'green_set_cardinality':len(green_set)}
            else:
                hidden=output.hidden_states[-1][0,-1]
                metadata={**(diagnostics_context or {}),'task_id':row['task_id'],
                    'seed':seed,'token_position':position,'model_dtype':str(output.logits.dtype),
                    'probability_sum':probability_sum,'green_set_cardinality':len(green_set)}
                if numerics=='legacy':
                    if maximum<=0 or logits.shape[-1]<=1 or not 0<=q<=1:
                        raise PolicyContextError('legacy_green_mass_range',metadata | {'raw_green_probability_mass':q})
                    feature=torch.cat((hidden.float().flatten(),hidden.float().new_tensor((
                        entropy/math.log(logits.shape[-1]),q,position/maximum))))
                else:
                    feature=context_features(hidden,entropy,q,position,maximum,logits.shape[-1],
                        diagnostics=metadata,expected_hidden_size=policy.in_features-3)
                if action_mode=='sampled':
                    action=sample_action(policy,feature,action_rng,tuple(cfg['strength_bounds']),
                        diagnostics=metadata)
                else:
                    mean=policy(feature.float()).reshape(())
                    if not torch.isfinite(mean):
                        raise PolicyContextError('policy_mean_nonfinite',metadata | {
                            'policy_mean':float(mean)})
                    from .policy import strength_from_latent,transformed_logp
                    delta_tensor=strength_from_latent(mean,tuple(cfg['strength_bounds']))
                    action={'latent':float(mean),'mean':float(mean),'delta':float(delta_tensor),
                            'old_logp':float(transformed_logp(mean,mean,tuple(cfg['strength_bounds'])))}
                delta=action['delta']
                if diagnostics_sink is not None:
                    diagnostics_sink[-1].update(policy_mean=action['mean'],
                        sampled_latent=action['latent'],sampled_watermark_strength=delta)
                decision={'position':position,'entropy':entropy,'green_probability_mass':q,
                          'green_set_cardinality':len(green_set),**action}
                features.append(feature.cpu().numpy().astype(
                    np.float16 if numerics=='legacy' else np.float32))
            if delta:
                logits[0,green]+=delta
        ctx=torch.multinomial((logits/cfg['temperature']).softmax(-1),1,generator=token_rng)
        token_id=int(ctx.item())
        ids.append(token_id)
        if decision is not None:
            decision['green_sampled']=token_id in green_set
            decisions.append(decision)
        if token_id in eos:
            stop='eos_or_end_of_turn';break
        if complete_fence(tok.decode(ids,skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False),row['entry']):
            stop='complete_fence';break
    completion=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    source=extract_solution(completion,row['entry'],'chat')
    source_ids=tok(source,add_special_tokens=False)['input_ids'] if source is not None else []
    source_start=next((start for start in range(len(ids)-len(source_ids)+1)
                       if source_ids and ids[start:start+len(source_ids)]==source_ids),None)
    aligned_actions=sum(source_start is not None and source_start+2<=item['position']<source_start+len(source_ids)
                        for item in decisions)
    actions=[x['delta'] for x in decisions if x['delta']>0]
    record={'task_id':row['task_id'],'seed':seed,'method':'sweet_adaptive' if policy else f'sweet_fixed:{fixed_bias:g}',
            'protocol':'chat','prompt_token_ids':prompt_ids,'token_ids':ids,
            'action_mode':action_mode,
            'generated_token_count':len(ids),'completion':completion,'source':source,
            'extraction_success':source is not None,'syntax_valid':source is not None,
            'stopping_reason':stop,'length_limit_reached':stop=='length_limit',
            'eos_reached':stop=='eos_or_end_of_turn','decisions':decisions,
            'detector_tokens_contiguous_in_generation':source_start is not None,
            'source_context_aligned_actions':aligned_actions,
            'source_context_alignment_rate':aligned_actions/len(decisions) if decisions else None,
            'entropy_context_note':'Generation uses prompt-inclusive entropy; detector uses source-only entropy.',
            'eligible_positions':len(decisions),'watermark_actions':len(actions),
            'strength_mean':float(np.mean(actions)) if actions else None,
            'strength_std':float(np.std(actions)) if actions else None,
            'mean_green_probability_mass_generation':float(np.mean(green_masses)) if green_masses else None,
            'mean_green_set_cardinality_generation':float(np.mean(cardinalities)) if cardinalities else None,
            'pre_bias_entropies':entropies}
    feature_array=np.stack(features) if features else np.empty((0,policy.in_features if policy else 0),
        dtype=np.float16 if numerics=='legacy' else np.float32)
    return record,feature_array
