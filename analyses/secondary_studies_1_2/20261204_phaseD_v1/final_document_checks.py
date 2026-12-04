"""Verify generated final-document links and delivery-vs-science status."""
import csv,re
from integration import *
def main():
 count=0
 for p in HERE.glob('*.md'):
  for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
   if '://' in link or link.startswith('#'):continue
   assert (p.parent/link.split('#')[0]).exists(),(p.name,link);count+=1
 models=list(csv.DictReader((HERE/'MODEL_REGISTRY.csv').open()))
 for r in models:
  source=HERE/r['source_registry'];assert source.exists() and sha(source)==r['source_registry_sha256']
 status=read(HERE/'FINAL_STATUS.json');assert status['delivery_complete'] and not status['all_scientific_acceptance_criteria_pass'];assert status['unrun_panels'] and status['Study3']=='recommendations_only;not_designed_or_initiated'
 assert read(HERE/'AUTHORIZATION.json')['gate_waivers'] is False
 print(json.dumps(dict(status='PASS',local_links_checked=count,source_model_rows=len(models),delivery_and_acceptance_distinguished=True,unrun_panel_retained=True,no_Study3_design=True)))
if __name__=='__main__':main()
