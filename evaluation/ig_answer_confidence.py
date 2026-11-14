"""Fixed wrong-answer targets and explicitly option-conditioned confidence."""
import math


def wrong_answer(letters, logits, gold):
    if len(letters)!=len(logits) or len(set(letters))!=len(letters) or gold not in letters or len(letters)<2:
        raise ValueError('Invalid candidate options')
    if not all(math.isfinite(v) for v in logits):raise ValueError('Nonfinite option logits')
    return letters[max((j for j,x in enumerate(letters) if x!=gold),key=lambda j:logits[j])]


def confidence(letters, logits, gold, wrong, vocabulary_logsumexp):
    if wrong==gold or wrong not in letters:raise ValueError('Wrong target must be a distinct candidate')
    wrong_answer(letters,logits,gold)
    largest=max(logits);weights=[math.exp(v-largest) for v in logits];denom=sum(weights)
    probabilities=[v/denom for v in weights];options_lse=largest+math.log(denom)
    gi,wi=letters.index(gold),letters.index(wrong)
    best=max(range(len(letters)),key=lambda j:logits[j])
    best_other=max(v for j,v in enumerate(logits) if j!=gi)
    assert math.isfinite(vocabulary_logsumexp) and vocabulary_logsumexp>=options_lse-1e-4
    return dict(option_logits=dict(zip(letters,logits)),option_probabilities=dict(zip(letters,probabilities)),
        gold_probability=probabilities[gi],wrong_probability=probabilities[wi],
        gold_full_vocabulary_probability=math.exp(logits[gi]-vocabulary_logsumexp),
        candidate_probability_mass=math.exp(options_lse-vocabulary_logsumexp),
        gold_minus_fixed_wrong_logit=logits[gi]-logits[wi],
        gold_minus_best_wrong_logit=logits[gi]-best_other,
        predicted_option=letters[best],candidate_correct=letters[best]==gold)
