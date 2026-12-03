import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[2]

def test_registry_has_every_primary_variant_and_pinned_source():
    rr=list(csv.DictReader((ROOT/'MODEL_REGISTRY.csv').open()))
    source=json.load(open(REPO/'results/full_consequence_v2/PUBLIC_PREDICTION_MANIFEST.json'))
    primary=[r for r in rr if r['study']=='1' and r['role']=='primary']
    assert {r['variant'] for r in primary}==set(source['models'])|{'chance'}
    assert all(r['equation_id'] and r['source'] and r['training_units'] and r['evaluation_units'] for r in rr)
    assert any(r['role']=='secondary_existing_replay' for r in rr)

def test_claim_classes_separate_theory_from_software():
    rr=list(csv.DictReader((ROOT/'CLAIM_EVIDENCE_MATRIX.csv').open()))
    valid={'verified','partially verified','not supported by the implementation','unverifiable with available artifacts'}
    assert all(r['status'] in valid for r in rr)
    assert {'software correctness','statistical evidence','theoretical fidelity','mechanism identification'}<={r['domain'] for r in rr}
    assert all(r['evidence'] and r['scope'] for r in rr)
    assert all(r['next_action'] and r['work_package'] and r['impact_class'] for r in rr if r['status']!='verified')

def test_package_contains_all_required_researcher_documents():
    for name in ['README.md','AUDIT_REPORT.md','STUDY1_METHODS.md','STUDY2_METHODS.md','WORKED_EXAMPLES.md','PROMPT_WALKTHROUGH.md','FIGURE_REGISTRY.csv','DISCREPANCIES.md','RESEARCHER_TEACHBACK.md','AUDIT_RESULTS.json']:
        assert (ROOT/name).is_file(),name
