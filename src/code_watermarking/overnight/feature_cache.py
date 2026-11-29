"""Cache detector inputs for threshold-only sensitivity sweeps."""
from __future__ import annotations

import torch


@torch.inference_mode()
def codetracer_features(source, tokenizer, head, lm, device, *, include_entropy=True):
    if source is None:
        return {'status': 'no_extraction', 'features': [], 'token_ids': []}
    ids = tokenizer(source, add_special_tokens=False)['input_ids']
    if tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != source:
        return {'status': 'roundtrip_mismatch', 'features': [], 'token_ids': ids}
    positions = list(dict.fromkeys(tuple(ids[i-2:i+1]) for i in range(2, len(ids))))
    entropies = None
    if include_entropy and len(ids) > 2:
        logits = lm(input_ids=torch.tensor([ids], device=device), use_cache=False).logits[0].float()
        entropies = torch.special.entr(logits.softmax(-1)).sum(-1).tolist()
    result = []
    for start in range(0, len(positions), 16):
        batch = torch.tensor(positions[start:start+16], device=device)
        pred = head(batch[:, :2])
        order = torch.sort(pred['logits'], descending=True, dim=-1).indices[:, :pred['logits'].shape[-1] // 2]
        green = (order == batch[:, 2:3]).any(dim=1)
        switches = pred['switch'].reshape(-1).sigmoid()
        for offset, gram in enumerate(positions[start:start+16]):
            # First occurrence is used, matching the existing unique-trigram detector.
            first = next(i for i in range(2, len(ids)) if tuple(ids[i-2:i+1]) == gram)
            result.append({'switch_probability': float(switches[offset]),
                           'green': bool(green[offset]),
                           'entropy': entropies[first-1] if entropies is not None else None})
    return {'status': 'ok', 'features': result, 'token_ids': ids}
