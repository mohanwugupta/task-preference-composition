import json,numpy as np
from pathlib import Path
p=Path('.')
for n in ['study1/CONTRAST_DRAW_MATRICES.npz','study1/PROPOSED_SOURCE_BANK_DRAWS.npz']:
 z=np.load(n);print(n,[(k,z[k].shape) for k in z.files])
print(json.load(open('results/NOMINAL_VALENCE_SENSITIVITY.json')))
