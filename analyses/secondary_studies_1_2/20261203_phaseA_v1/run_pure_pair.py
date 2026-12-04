"""Correctly implement the prespecified A7 pair-only null without deleting controlled fits."""
import hashlib,json
from pathlib import Path
import data as D
from run_measurement import save
import run_D_bank as bank
from pure_pair import pure_features

def main():
 save(D.HERE/'study1/PURE_PAIR_CONTRACT_SPEC.json',dict(scope='Prespecified A7 pure-pair prediction:global Dpair benchmark and double→triple extrapolation',controlled_model='Existing pair_only folder contains shared count/length controls and can have nonzero extra triple;retain and label pair_with_controls in reports',correction='Dedicated pure pair indicators with no nuisance intercept/length/count. Independent metamorphic8subset test verifies extraI3=0 before fits.',data_and_grid='Same independently measured B source and permitted D counts;same4 ridge penalties and3 training-only group folds',source_sha256=hashlib.sha256((D.HERE/'pure_pair.py').read_bytes()).hexdigest(),no_selection_on_Dheldout=True))
 bank.features=pure_features;rows=[]
 for name,split in bank.jobs():
  if name in ['global_reserved_pair_benchmark','double_to_triple']:rows.extend(bank.fit_family(name,split,'pair_pure'))
 save(D.HERE/'results/PURE_PAIR_SCORES.json',rows);print('COMPLETE',flush=True)
if __name__=='__main__':main()
