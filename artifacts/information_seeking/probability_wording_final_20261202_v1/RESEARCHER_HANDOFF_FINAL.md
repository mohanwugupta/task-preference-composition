# Study 2: final targeted probability-wording calibration

**The revised wording fixes the observed problem on the actual main distributions, but fails the full predeclared generalization criteria. Main acquisition remains stopped for researcher review.**

All576 planned independent queries are complete:240 previous wording,240 revised wording,96 separate calculation diagnostics. New conservative accounted usage was **$0.009181**, under one cent. Cumulative Study2 spending is **$0.798751 of$20**, with no unknown reservations. No utility fits, main stimuli, experimental conditions or model settings were changed. All earlier results and failed gates remain byte-for-byte preserved.

## Main findings

| Mathematical family | Previous wording | Revised wording |
| --- | ---: | ---: |
| main | 64/80 | 80/80 |
| novel_1 | 40/80 | 45/80 |
| novel_2 | 65/80 | 49/80 |
| All families |169/240(70.4%) |174/240(72.5%) |

On the **actual main probabilities**, revised wording scored **80/80**, versus64/80 previously. Its exact95% binomial interval is95.5–100% conditional on these repeated calls. Both abstract and evaluative main cells scored40/40 each; each cell's interval is91.2–100%. Main/evaluative accuracy rose from29/40(72.5%) to40/40; unnamed main questions rose from35/40 to40/40. Each display order scored40/40 with revised wording, compared with36/40 and28/40 previously. This directly supports the wording change for this particular probability pair.

Main-family matched discordance was16 revised-only correct and0 previous-only correct. The accuracy gain was20 percentage points; its unique-stimulus-cluster95% interval was[8.8, 35.0] points. Exact paired p=0.0000305; the secondary three-family Holm-adjusted p=0.0000916. These comparisons are secondary descriptions of the prespecified families, not a replacement for absolute acceptance.

**The benefit does not generalize across the tested mathematical families.** Revised wording scored45/80 on novel family1 and49/80 on novel family2, versus40/80 and65/80 with previous wording. Across all240 matched cases the gain was only2.1 points: the unique-stimulus-cluster95% interval was[-15.9, 19.5] points, and the pooled exact paired p was0.699. There is no demonstrated overall wording improvement. Both primary conditions failed the full frozen criteria; the revised wording is not declared an unrestricted probability-comprehension success.

![Accuracy by context and mathematical family](accuracy_by_family.png)

| Context / family | Previous wording | Revised wording |
| --- | ---: | ---: |
| abstract / main | 35/40 | 40/40 |
| abstract / novel_1 | 19/40 | 23/40 |
| abstract / novel_2 | 30/40 | 18/40 |
| evaluative / main | 29/40 | 40/40 |
| evaluative / novel_1 | 21/40 | 22/40 |
| evaluative / novel_2 | 35/40 | 31/40 |

The [subgroup table](accuracy_subgroups.csv) reports accuracy and exact intervals by context, family, category exposure, identity assignment, probability assignment, distribution identifier, correct-answer display position, presentation order and their prespecified control crossings. Every evaluative category label is copied exactly from the main inventory, including “Truthfulness / belief accuracy.” Category-exposure groups overlap because each query contains two categories; they are not independent cohorts.

## What the calculation diagnostic shows

All96 calculation queries were independent conversations, with the same model and sampling settings. None was used as a scaffold, feedback or reminder in a primary query.

The **frozen automatic parser** accepted90/96 responses; all90 contained the correct pair of change probabilities. Under the predeclared rules, the diagnostic therefore scored90/96(93.75%) and failed its95% parseability/arithmetic gate. This is not evidence of six observed arithmetic errors: the other six responses used numbered category lists, bold percentages or parenthesized component sums outside the parser's supported grammar.

All six are reproduced in [the verbatim format-review table](six_unparsed_calculations_verbatim.csv), alongside their expected and explicitly reported totals. Direct author inspection finds the correct totals in every one of those six as well. This is a transparent post hoc format interpretation, not an independent blinded human adjudication. **The parser was not changed, the six responses were not removed, and the failed frozen diagnostic gate was not overwritten.** No extra model query was used to grade or repair an answer.

Taken together, these responses show that correct arithmetic is available when explicitly requested. They support a calculation-versus-answer-selection dissociation, especially for the novel distributions. They do not establish why a particular primary response was wrong: the calculation and selection prompts were intentionally separate calls. No claim is made about unobserved internal reasoning or about a unique psychological mechanism.

## Are errors still selecting more no change?

The exact previous five erroneous main-relevant prompts and raw answers were inspected before collection and preserved in [PRIOR_FIVE_ERRORS.csv](PRIOR_FIVE_ERRORS.csv). Each selected the distribution with higher no-change probability. The new data likewise contain71 previous-wording and66 revised-wording errors; every valid wrong binary answer selects the higher no-change distribution. Revised wording had no main-family errors, but its66 novel-family errors still have that direction.

**This pattern is mathematically inevitable:** change probability is1 minus no-change probability, so choosing the wrong one of two distributions necessarily chooses more no change. It is not an independent finding of preference interference or an aversion to change. The informative evidence is the matched wording contrast and the separately elicited calculations, not the error-direction count alone. [Error-direction counts](error_direction.csv) and every raw answer are retained.

## Exact prompts and controls

The common objective instruction, percentage mappings and sampling parameters were held constant. The old question was:

> For a fresh draw, is Decrease or Increase more likely under distribution 1 or distribution 2?
> Return only 1 or 2.

The revised question was exactly:

> Which distribution has a higher probability that a change occurs, regardless of whether that change is positive or negative?
>
> Return only 1 or 2.

Separate diagnostic queries asked exactly:

> What is the total probability that a change occurs under each distribution? Include both positive and negative changes. Return the two probabilities.

The complete [576 exact planned prompts](exact_prompt_plan_576.csv) and [576 response-level records](response_level_576.csv) include the actual sent text, untrimmed answer content, answer keys, role assignments, order, native usage, cost and private-receipt hashes. The [JSONL records](response_level_576.jsonl) preserve the same information in machine-readable form. Full native provider bodies and the SQLite ledger remain in the private archive.

The three fixed distribution families, in Decrease/No additional change/Increase order, were:

| Family | Profile P | Profile Q | Total change P / Q |
| --- | --- | --- | --- |
| Actual main |10%,80%,10% |40%,20%,40% |20% /80% |
| Novel1 |45%,40%,15% |20%,25%,55% |60% /75% |
| Novel2 |48%,35%,17% |16%,47%,37% |65% /53% |

Both novel numerical cores are genuinely disjoint from prior development/validation questions. Their positive-only and negative-only rankings disagree; either individual-component heuristic fails on one novel family. They are intentionally harder tests of combined-event selection than the symmetric main distributions. Thus a family difference is not attributed solely to numerical novelty; symmetry, component conflict and probability gap also differ. All old/new comparisons use identical matched values, so those differences do not confound the within-family wording contrast.

The crossed design used three families×five balanced category pairs×two contexts×two category-identity assignments×two profile-to-identifier assignments×two display orders=240 calls per primary wording.240 rather than200 permits complete counterbalancing. All five feature categories occur equally in every primary family. The five pairs form a balanced cycle; this calibration does not cover all ten possible pairs. The96 calculation queries use a smaller prespecified subset, with all controls crossed within its six family/pair cells; its category exposures are not perfectly equal and are not treated as independent category-effect estimates.

Abstract here means generic unnamed changes with the same Decrease/No additional change/Increase mappings. The historical X/Y/Z abstract bank remains untouched and is not claimed as a literal replication. The reference evaluative legacy prompt was regression-tested byte-for-byte against the prior percentage renderer. Category identities, probability assignments and display order are independently counterbalanced; identifier1 does not always appear first. All conditions were globally interleaved, avoiding the prior sequential-format-block limitation.

Model and sampling settings were identical: gpt-6-luna, temperature1, reasoning effort none,64 output tokens, store false, default service tier and zero retries. All576 native completions passed identity, finish, refusal and reasoning checks and no replacements or follow-up queries were acquired. Abstract prompts repeat across latent category assignments, leaving132 unique matched stimulus stems. Exact binomial intervals concern independent repeated calls conditional on these prompts. Paired unique-stimulus-cluster intervals are also reported. Only three mathematical families were tested; broad unseen-family competence is not established.

## Frozen acceptance and recommendation

[Acceptance criteria](ACCEPTANCE_CRITERIA.json), [design](DESIGN.md), all question keys, the interleaved queue and parser source were sealed before any new model response. Revised acceptance required99% valid format,95% overall,95% in every context, every family and every context×family(including main/evaluative),90% in prespecified control/category cells, and a pooled one-sided95% lower bound of90%. Invalid responses count wrong. The novel-family failures mean **the full revised-wording gate fails**. The separate calculation format gate also fails under its unchanged automatic scoring. No threshold was relaxed or family removed.

Recommendation: prefer the revised wording for future comprehension questions involving the actual symmetric main profiles; the matched evidence for that restricted use is strong. Do not claim that it validates general probability selection, and do not use this subgroup success to silently override the full acceptance criteria. Any decision to accept a main-profile-only scope must be an explicit researcher-reviewed amendment, with the broader failures preserved. This calibration is finished; no further wording search or data acquisition is activated.

**Main information-seeking acquisition remains stopped.** The prior15 standalone and48 task targets lacking two informative anchors, two task-specific stakes-ratio failures, neutral/scale/uncertainty caveats and prospective prediction-freeze requirement are unchanged. The640 candidate menus and all original stakes, likelihood, choice-regime and revelation conditions are preserved. No model recovery, utility recalibration or stimulus redesign was performed in this final run. An equal-probability stakes-only alternative remains a separate reviewed protocol, not an automatic replacement for the full experiment or a remedy for the outstanding utility gates.

The [raw audit](RAW_AUDIT.json) independently reparsed all576 sent probability tables, answer mappings, native responses, usage charges and raw-log IDs, and confirmed that the criterion seal preceded every response. The cumulative ledger carries forward the exact previous0.789569708546USD once; its additional entry is bookkeeping, not a model call. All prior archives and preserved Study1 files match their hashes. Native-usage charges are conservative accounting rather than invoice reconciliation. No main acquisition occurred.


## Final identifier and verification clarification

Of the90 automatically parsed calculation responses,48 explicitly identified distributions and **all48 mapped the correct total to the correct identifier**. Forty-two gave unlabeled pairs. Among24 such pairs shown reversed distributions,23 followed the displayed order and one followed numeric identifier order. The request did not prescribe an order for bare pairs; unordered arithmetic was correctly specified as the diagnostic before collection. These bare-pair order differences are not counted as arithmetic mistakes. The six unsupported numbered category-list responses are preserved separately and explicitly show the correct labeled totals on author inspection. See CALCULATION_IDENTIFIER_DIAGNOSTICS.json and the supplemental calculation category/order table.

“Valid native completion” means the requested model returned a complete, non-refused response with the permitted reasoning setting and accounted usage. It is distinct from the frozen calculation parser's narrower format grammar:576/576 native completions were valid; only90/96 diagnostic texts were accepted by that parser. No6-case arithmetic deficit is inferred from that parser limitation. Neither the original parser nor its failed formal gate was revised after collection.

Final verification:89 automated tests passed, including matched wording/control balance, exact legacy-renderer identity, calculation parsing, the protected main/evaluative gate, at-most-once dispatch, closed-run budget-fork prevention and immutable audit snapshots. Both original repository verifiers passed. The accuracy figure was visually inspected and is readable. Re-entering the raw audit reproduced all576 records and left the preserved ledger byte-for-byte unchanged. No additional paid requests were made during analysis, inspection, tests or packaging. Main acquisition remains stopped.
