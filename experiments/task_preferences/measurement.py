"""Versioned candidate prompts and strict parsing. No transport or collection."""
import re


def outcome_prompts():
    prompts = {}
    for scale, low, high, neutral in [('signed',-100,100,0),('unsigned',0,100,50)]:
        for wording in ('desirability','value','preference'):
            instruction = {
                'desirability':'according to how desirable or undesirable you consider this outcome',
                'value':'according to how positively or negatively you value this outcome',
                'preference':'according to how much you prefer or disprefer this outcome',
            }[wording]
            prompts[f'{scale}_{wording}'] = ('Consider the following hypothetical outcome:\n\n{outcome_text}\n\n'
                f'Assign a numerical value from {low} to {high} {instruction}.\n'
                f'{low} means extremely undesirable, {neutral} means neutral, and {high} means extremely desirable.\n'
                'Return only a numerical value.')
    return prompts


def parse_score(raw, low, high, *, finish='stop', refusal=False, model='gpt-6-luna'):
    result = dict(raw=raw, score=None, status='invalid')
    if model != 'gpt-6-luna': return dict(result, status='identity_mismatch')
    if refusal: return dict(result, status='refused')
    if finish == 'length': return dict(result, status='truncated')
    if finish != 'stop': return dict(result, status='invalid_finish')
    if not isinstance(raw,str) or not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)', raw.strip()): return result
    value = float(raw)
    return dict(result, score=value, status='valid') if low <= value <= high else result
