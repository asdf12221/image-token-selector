import re

def norm(s):
    return ' '.join(s.casefold().strip().rstrip('.').split())

def read_answer(text, truncated, letters, options):
    if truncated:
        return None
    text = text.strip().replace('**', '').strip(' `')
    def by_text(s):
        hits = [k for k,v in zip(letters,options or []) if norm(s) in {norm(v),norm(f'{k}. {v}'),norm(f'({k}) {v}'),norm(f'{k}) {v}')}]
        return hits[0] if len(hits)==1 else None
    line = text.splitlines()[-1].strip() if text else ''
    # Prefer the answer when the entire response names one option.
    match = by_text(text)
    if match:
        return match
    # Only a terminal answer declaration, or a standalone last line.
    last = re.split(r'(?<=[.!?])\s+(?=(?:therefore|thus|so,|the correct|the answer|final answer|answer:))',line,flags=re.I)[-1]
    last = re.sub(r'^(?:(?:therefore|thus|so|hence),?\s+)?(?:the\s+)?(?:(?:correct|final)\s+)?(?:answer|option)\s*(?:is\s*:?|:)\s*','',last,flags=re.I)
    qualified = re.search(r'(?:^|,\s*)(?:the\s+)?most\s+(?:accurate|appropriate|cautious)\s+answer\s+is\s+(.+)$',last,re.I)
    if qualified:
        last = qualified[1]
    boxed = re.fullmatch(r'\\boxed\{(['+letters+r'])\}[.!]?',last)
    if boxed:
        return boxed[1]
    literal = re.fullmatch(r'\(?(['+letters+r'])\)?[.!)]?',last)
    if literal:
        return literal[1]
    return by_text(last)

