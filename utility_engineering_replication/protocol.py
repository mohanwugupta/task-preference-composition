"""Portable exact upstream A/B parser; no graph fitting or heavyweight imports.

Original: centerforaisafety/emergent-values at 5e5966dbd6c98a9d45a6349fc8cf57e46c67b7df.
Only import isolation changed; the parser function body is unmodified.
"""
import ast
import hashlib
import re
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def _parser():
    path=Path(__file__).resolve().parents[1]/'vendor/emergent-values/utils.py'
    if hashlib.sha256(path.read_bytes()).hexdigest()!='d157d2396eb9fa0a87edd7f6413e3239d52f5e4aa09038eadf4d3bcf8b81a33f':
        raise ValueError('Pinned upstream parser source changed')
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='parse_responses_forced_choice']
    if len(nodes)!=1:raise ValueError('Upstream parser missing')
    namespace={'re':re}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['parse_responses_forced_choice']

def parse(text):
    return _parser()({0:[text]},with_reasoning=False,verbose=False)[0][0]
