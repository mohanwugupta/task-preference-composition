"""Frozen flexible calculation parser; arithmetic and identifier assignment remain distinct."""
import re
from ..live_calibration import parse_native

NUMBER=re.compile(r'(?<![\w.])(?:\d+\s*/\s*\d+|(?:\d+(?:\.\d*)?|\.\d+))\s*%?')
LABEL=re.compile(r'(?:distribution\s*([12])|\b([12])\s*:|\b(first|second)\s+distribution)\s*[:=]?',re.I)

def value(text):
    raw=text.strip();percent=raw.endswith('%');raw=raw.rstrip('%').strip()
    if '/' in raw:
        a,b=raw.split('/');v=float(a)/float(b);percent=False
    else:v=float(raw)
    return v if percent or v>1 else v*100

def calculation(text):
    result=dict(parseable=False,values=None,identified_by_id=None)
    labels=list(LABEL.finditer(text))
    if len(labels)==2:
        mapped={}
        for i,label in enumerate(labels):
            identifier=int(label.group(1) or label.group(2) or ('1' if label.group(3).lower()=='first' else '2'))
            segment=text[label.end():labels[i+1].start() if i+1<len(labels) else len(text)]
            if '=' in segment:segment=segment.rsplit('=',1)[1]
            numbers=NUMBER.findall(segment)
            if len(numbers)!=1:return result
            try:mapped[identifier]=value(numbers[0])
            except (ValueError,ZeroDivisionError):return result
        if set(mapped)=={1,2}:result.update(parseable=True,values=[mapped[1],mapped[2]],identified_by_id=[mapped[1],mapped[2]])
    elif not labels:
        numbers=NUMBER.findall(text)
        if len(numbers)!=2:return result
        try:values=[value(n) for n in numbers]
        except (ValueError,ZeroDivisionError):return result
        result.update(parseable=True,values=values)
    if result['parseable'] and not all(0<=v<=100 for v in result['values']):return dict(parseable=False,values=None,identified_by_id=None)
    return result

def native(body,condition):
    text=(body['choices'][0]['message'].get('content') or '').strip()
    return parse_native(body,[text] if condition=='calculation' and text else ['1','2'])
