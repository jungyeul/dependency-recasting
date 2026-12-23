"""Deterministic derivation beam search using the existing trained model."""
import math

from .constraints import AnchorPolicy, CONSTRAINED_METHODS


def decode(neural, method, model, rows, batch_size=1, constrained=True, width=4, ranked_constraints=True):
    """Return the highest-scoring completion, without changing model selection.

    Scores sum log probabilities over native-legal options, matching the native
    teacher loss. Dependency constraints filter successors after normalization.
    Completed and active hypotheses share the beam; no length penalty is used.
    Branches share persistent states, but advance() constructs new states.
    """
    import torch
    from .swap import neural_api
    neural = neural_api(neural)
    if width < 1 or batch_size < 1:
        raise ValueError('Beam width and batch size must be positive')
    if constrained and method not in CONSTRAINED_METHODS:
        raise ValueError('Unknown constrained discontinuous parser: ' + method)
    predictions, failures = [], []
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16,
                                       enabled=next(model.parameters()).is_cuda):
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            initial = model.initial([row.gold for row in batch])
            beams = [(i, [(0., state)]) for i, state in enumerate(initial)]
            results, reasons = [None] * len(batch), [None] * len(batch)
            while beams:
                candidates = {i: [] for i, _ in beams}
                ranked_swap = constrained and ranked_constraints and method in ('swap', 'compound-swap')
                live = []
                for i, hypotheses in beams:
                    for total, state in hypotheses:
                        core = state.core
                        if core.finished():
                            candidates[i].append((total, state, None))
                        elif core.steps >= neural.step_limit(method, model, len(core.words)):
                            reasons[i] = 'beam decoding step bound'
                        elif any(neural.fixed_options(method, model, core)) or (
                                method == 'set-based' and core.phase == 'structural' and
                                core.focus and core.memory):
                            live.append((i, total, state))
                        else:
                            reasons[i] = 'no native-legal continuation in the beam'
                if live:
                    logits, options = neural.scored_options(method, model, [s for _, _, s in live])
                    scores = logits.float().log_softmax(dim=1).cpu().tolist()
                    if ranked_swap:
                        # Merge all parents before certification. A fifth valid
                        # successor cannot enter this sentence's width-four beam,
                        # regardless of which parent it comes from. Stable order
                        # matches the eager completed/parent/class tie order.
                        pools = {i: [(total, state, action, None)
                                     for total, state, action in candidates[i]]
                                 for i, _ in beams}
                        for (i, total, state), choices, log_probs in zip(live, options, scores, strict=True):
                            policy = AnchorPolicy(method, state.core, model.transitions)
                            columns = sorted(range(len(choices)), key=lambda column: -log_probs[column])
                            for column in columns:
                                if choices[column] is not None and math.isfinite(log_probs[column]):
                                    pools[i].append((total + log_probs[column], state, choices[column], policy))
                        for i, pool in pools.items():
                            candidates[i] = certified_beam_candidates(pool, width)
                            if not candidates[i]:
                                reasons[i] = 'no dependency-valid continuation in the beam'
                    else:
                        for (i, total, state), choices, log_probs in zip(live, options, scores, strict=True):
                            allowed = (AnchorPolicy(method, state.core, model.transitions).mask(choices)
                                       if constrained else [a is not None for a in choices])
                            columns = sorted(range(len(choices)), key=lambda col: -log_probs[col])
                            accepted = 0
                            for column in columns:
                                if not allowed[column] or not math.isfinite(log_probs[column]):
                                    continue
                                candidates[i].append((total + log_probs[column], state, choices[column]))
                                accepted += 1
                                if accepted == width:
                                    break
                            if not accepted:
                                reasons[i] = 'no dependency-valid continuation in the beam'
                chosen_states, chosen_actions, groups = [], [], []
                for i, _ in beams:
                    selected = sorted(candidates[i], key=lambda candidate: -candidate[0])[:width]
                    if not selected:
                        reasons[i] = reasons[i] or 'beam exhausted without a completion'
                        continue
                    slots = []
                    for total, state, action in selected:
                        if action is None:
                            slots.append((total, state, None))
                        else:
                            slots.append((total, None, len(chosen_actions)))
                            chosen_states.append(state)
                            chosen_actions.append(action)
                    groups.append((i, slots))
                advanced = model.advance(chosen_states, chosen_actions) if chosen_actions else []
                beams = []
                for i, slots in groups:
                    hypotheses = [(total, state if slot is None else advanced[slot])
                                  for total, state, slot in slots]
                    if hypotheses[0][1].core.finished():
                        # Future log probabilities are non-positive, so an active
                        # lower-scoring prefix cannot beat this completion.
                        try:
                            results[i] = neural.output_tree(method, model, hypotheses[0][1].core)
                            reasons[i] = None
                        except ValueError as error:
                            reasons[i] = 'tree extraction: ' + str(error)
                    else:
                        beams.append((i, hypotheses))
            predictions.extend(results)
            failures.extend(reasons)
    return predictions, failures


def certified_beam_candidates(pool, width):
    """Keep the best viable successors with the same stable eager tie order."""
    result = []
    for total, state, action, policy in sorted(pool, key=lambda item: -item[0]):
        if policy is None or policy.reason(action) is None:
            result.append((total, state, action))
            if len(result) == width:
                break
    return result
