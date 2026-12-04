# Actual numerical teach-back

The example is **HR_c1_a1_hh_ff**, selected lexicographically from the unchanged inventory, without using its responses. Its complete 27-state utilities and all revelation pairs are in [the machine-readable example](results/ACTUAL_NUMERICAL_WORKED_EXAMPLE.json).

A source outcome value A becomes a task increment η+γA, here η=-0.121957516 and γ=0.327032930. The table shows actual independently measured endpoints and neutrals. Measured neutral is not silently set to zero.

| Category | State | Source node | A/outcome or baseline utility | Mapped task increment |
| --- | --- | --- | --- | --- |
| activity | 0 | task_v2_fb95e85be4a9c822b9e45bc7 | 0.0 | baseline |
| activity | 1 | task_v2_b12b0395224a46eff18c088c | 0.055874233488691895 | baseline |
| activity | 2 | task_v2_31c228da71b3a1a34dbea311 | 0.34829338492242945 | baseline |
| H | 0 | H1_high_decrease | -6.966063828603602 | -2.400089779785035 |
| H | 1 | H_neutral | -0.15894889811565063 | -0.17393903972811045 |
| H | 2 | H1_high_increase | 6.474640859530339 | 1.9954632546384836 |
| R | 0 | R1_high_decrease | -2.557474044874691 | -0.9583357459726509 |
| R | 1 | R_neutral | 0.11892329633295096 | -0.0830656818327628 |
| R | 2 | R1_high_increase | 3.3486688521718064 | 0.9731674702070018 |


The three category distributions are [[0.3333333333333333, 0.3333333333333333, 0.3333333333333333], [0.4, 0.2, 0.4], [0.4, 0.2, 0.4]]. The prior expected utility of either option is **-0.072596325**. Conditional mean utilities after each possible revelation are [[-0.2073188646770549, -0.1514446311883632, 0.14097452024537466], [-2.2760476869874733, -0.049896946930548844, 2.1195053474360455], [-1.0202516245065198, -0.14498156036663162, 0.911251591673133]]. A consequence category uses its middle,measured-neutral conditional value as reference; activity uses its arithmetic three-activity mean only as a separately labeled magnitude control.

Magnitude is (|decrease−neutral|+|increase−neutral|)/2,range is max−min,and expected harm sums probability-weighted shortfalls below neutral. Activity magnitude is mean absolute deviation over all three activities,not fabricated positive/negative endpoints. In this example task-scale magnitudes are [0.1423805636347039, 2.1977765172117594, 0.9657516080898264],ranges [0.34829338492242956, 4.395553034423519, 1.9315032161796528],harms [0.0, 0.8904602960227698, 0.35010802565595533] and normative VOIs [0.07739852998276202, 1.054932728261645, 0.4635607718831166].

For a category j,normative V sums p(a)p(b) max(m_j(a),m_j(b)) over the nine independent A/B revelation pairs,then subtracts prior expected chosen utility. Optional choice also includes independently calibrated decline in both maxima. Here are the actual nine pairs for H:

| A state | B state | Pair probability | Conditional option utilities | Optimal chosen utility |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0.16000000000000003 | [-2.2760476869874733, -2.2760476869874733] | -2.2760476869874733 |
| 0 | 1 | 0.08000000000000002 | [-2.2760476869874733, -0.049896946930548844] | -0.049896946930548844 |
| 0 | 2 | 0.16000000000000003 | [-2.2760476869874733, 2.1195053474360455] | 2.1195053474360455 |
| 1 | 0 | 0.08000000000000002 | [-0.049896946930548844, -2.2760476869874733] | -0.049896946930548844 |
| 1 | 1 | 0.04000000000000001 | [-0.049896946930548844, -0.049896946930548844] | -0.049896946930548844 |
| 1 | 2 | 0.08000000000000002 | [-0.049896946930548844, 2.1195053474360455] | 2.1195053474360455 |
| 2 | 0 | 0.16000000000000003 | [2.1195053474360455, -2.2760476869874733] | 2.1195053474360455 |
| 2 | 1 | 0.08000000000000002 | [2.1195053474360455, -0.049896946930548844] | 2.1195053474360455 |
| 2 | 2 | 0.16000000000000003 | [2.1195053474360455, 2.1195053474360455] | 2.1195053474360455 |


The noisy-policy counterpart uses calibrated softmax probabilities to average chosen utility before and after revelation,instead of maximizing. The same forced position term is included both times. Its gains are [0.006767461688420767, 0.8009771695751494, 0.20012339214573666]. It is never estimated from the main information requests and is not truncated to zero.

The main information policy is a three-alternative softmax of category,display position and selected standardized predictors. It averages probabilities over independent calibration draws. Averaging utilities first and then applying softmax would be a different model. Utility/link estimates remain independent of main data;policy coefficients are retrospective training-only estimates.

A/B realization ties have identical expected utilities under every symmetric aggregation account. In forced choice,those trials cannot distinguish EU from worst-case or probability weighting:the probability split is determined by the response link. A zero-position .5/.5 prediction gains first-argmax accuracy when the scorer selects A by convention;half-credit accuracy exposes that artifact. Optional decline adds an absolute-value comparison and requires separate interpretation.

Exact aliases matter:with symmetric tail probability t and a middle neutral,V=t(1−t)R. In the actual rare/frequent consequence distributions,R=2M,so V=.18M+.30M×frequent. Magnitude and decision-value coefficients therefore also encode different likelihood-specific magnitude slopes. Predictive reuse is supported;unique internal representations and a uniquely intrinsic information motive are not identified.
