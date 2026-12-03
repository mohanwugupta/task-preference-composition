"""Synthetic-only end-to-end replay while paid main outcomes remain unread."""
def test_frozen_analysis_handles_full_menu_layout_and_all_contrast_families(tmp_path, monkeypatch):
    import copy, json, shutil
    import numpy as np
    from experiments.information_seeking.main_live import analysis as a, collector, final_choices
    from experiments.information_seeking.main_live.protocol import ROOT
    from experiments.information_seeking.sources import inventory
    from experiments.information_seeking.design import trials
    from experiments.information_seeking.common import freeze, read
    menus=inventory()[0]; ts={}; outcomes=[]
    for i,m in enumerate(menus):
        base=next(trials([m]))
        for regime in ['forced','optional']:
            for arm in ['self','random']:
                t=copy.deepcopy(base);t.update(trial_id=base['trial_id']+'_'+regime+'_'+arm,regime=regime,arm=arm)
                ts[t['trial_id']]=t;label=str(i%3+1)
                outcomes.append(dict(trial_id=t['trial_id'],menu_id=t['menu_id'],regime=regime,arm=arm,
                    acquisition=label if arm=='self' else None,selected_category=t['order'][int(label)-1] if arm=='self' else t['assigned'],
                    final_choice='A',status='valid'))
    for name in ['INDEPENDENT_CALIBRATION_BINDINGS.json','INFORMATION_MODELS.json','FROZEN_FACTORIAL_CONTRASTS.json','PRIMARY_PREDICTION_SEAL.json']:
        shutil.copy2(ROOT/name,tmp_path/name)
    plan=read(tmp_path/'INFORMATION_MODELS.json');plan['draw_indices_fit']=[0];plan['draw_indices_sensitivity']=[0]
    (tmp_path/'INFORMATION_MODELS.json').write_text(json.dumps(plan))
    groups=sorted({''.join(m['category_pair']) for m in menus});left={m['menu_id'] for m in menus if ''.join(m['category_pair']) in groups[:5]};all_ids={m['menu_id'] for m in menus}
    folds=[dict(scheme='pair',held_group=str(i),train_menu_ids=sorted(all_ids-held),test_menu_ids=sorted(held)) for i,held in enumerate([left,all_ids-left])]
    freeze(tmp_path/'heldout_splits.json',folds)
    (tmp_path/'predictions').mkdir()
    for scope in ['forced','optional_separate']:
        with np.load(ROOT/'predictions'/('transfer__measured__'+scope+'.npz')) as bank:
            np.savez_compressed(tmp_path/'predictions'/('transfer__measured__'+scope+'.npz'),point=bank['point'],draws=bank['draws'][:1])
    monkeypatch.setattr(a,'load_outcomes',lambda root:outcomes)
    monkeypatch.setattr(collector,'load_inputs',lambda root:(ts,{},list(ts)))
    monkeypatch.setattr(a,'settings_for_freeze',lambda:[('primary_mixture','transfer','measured','draws',1)])
    monkeypatch.setattr(final_choices,'score',lambda root,rows:None)
    a.run(tmp_path)
    done=read(tmp_path/'analysis/ANALYSIS_COMPLETE.json');assert done['complete'] and done['fit_cases']==32
    contrasts=read(tmp_path/'analysis/FOUR_PRESPECIFIED_DESIGN_CONTRASTS.json')
    assert len(contrasts)==4 and all('Holm_four_design_family_p' in row for row in contrasts)
    assert read(tmp_path/'analysis/THEORETICAL_COMPARISONS.json')['nested_category_and_VOI_reported']
