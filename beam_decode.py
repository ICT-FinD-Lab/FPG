import torch


@torch.no_grad()
def beam_search(model, h_src, h_mask, src, src_mask, max_len, pad, eos, beam_size, device):
    """Return each article's n-best token lists and cumulative log probabilities.

    The start token is excluded from each hypothesis and a generated EOS is included.
    All beams share the article and history encoding computed by FPG.generate().
    """
    if beam_size < 1 or max_len < 0:
        raise ValueError("beam_size must be positive and max_len must be non-negative")
    batch_size = src.size(0)
    if batch_size == 0 or max_len == 0:
        return (
            [[[] for _ in range(beam_size)] for _ in range(batch_size)],
            [torch.zeros(beam_size, device=device) for _ in range(batch_size)],
        )

    generated = model.generate(
        input_ids=src.to(device),
        attention_mask=src_mask.to(device) if src_mask is not None else None,
        h_inputs_ids=h_src.to(device) if h_src is not None else None,
        h_attention_mask=h_mask.to(device) if h_mask is not None else None,
        decoder_start_token_id=eos,
        eos_token_id=eos,
        pad_token_id=pad,
        max_new_tokens=max_len,
        num_beams=beam_size,
        num_return_sequences=beam_size,
        do_sample=False,
        early_stopping=False,
        forced_bos_token_id=None,
        forced_eos_token_id=None,
        no_repeat_ngram_size=0,
        length_penalty=0.0 if beam_size > 1 else 1.0,
        return_dict_in_generate=True,
        output_scores=True,
        use_cache=True,
    )
    tokens = generated.sequences[:, 1:]
    if beam_size > 1:
        scores = generated.sequences_scores
    else:
        # Greedy generation returns per-step logits, including padding after EOS.
        scores = torch.zeros(batch_size, device=tokens.device)
        active = torch.ones_like(scores, dtype=torch.bool)
        for step, logits in enumerate(generated.scores):
            token = tokens[:, step]
            chosen = logits.float().log_softmax(-1).gather(1, token[:, None]).squeeze(1)
            scores += chosen.masked_fill(~active, 0)
            active = active & token.ne(eos)

    hypotheses = []
    for group in tokens.reshape(batch_size, beam_size, -1).tolist():
        hypotheses.append([seq[:seq.index(eos) + 1] if eos in seq else seq for seq in group])
    return hypotheses, list(scores.reshape(batch_size, beam_size).unbind())
