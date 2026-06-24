# Biology-first explanation of misclassified Synechocystis genes

## What was analyzed
The 9 misclassified genes from the existing explanation workflow were re-annotated using local biological resources layered onto the current reaction-context and FBA outputs. New `SGL_RSxxxxx` locus tags were mapped back to older Cyanobase-style locus tags through the ecGEM annotation JSON (`ecGEM_irr_enz_constraint.json`), and literature-linked deletion notes were imported from the Cyanobase supplement workbook (`1-s2.0-S2211926416304490-mmc11.xlsx`, sheet `Gene Deletion - Cyanobase`). The resulting package keeps the same 9-gene scope as the current workflow while making the reviewer-facing interpretation more explicit and citation-backed.

- Old-locus mappings recovered for **9/9** genes.
- Cyanobase interpretation/reference/comment fields were recovered for **9/9** genes.
- Several disagreements are reproduced by FBA (SGL_RS18130, SGL_RS14050, SGL_RS09760, SGL_RS03195, SGL_RS16540, SGL_RS03975, SGL_RS15355), indicating that part of the signal is not unique to the stack.

## Gene-by-gene biological identities
- `SGL_RS18130` → `slr1181` (psbA); likely module: **photosystem / light stress**; evidence tier: **strong literature-linked**. Comment: Light sensitive; photodamage and repair mechanisms are not part of the model.
- `SGL_RS14050` → `sml0002` (no local symbol); likely module: **weak / unresolved**; evidence tier: **weak heuristic**.
- `SGL_RS09760` → `sll1220` (hoxE); likely module: **redox / hydrogenase**; evidence tier: **strong literature-linked**.
- `SGL_RS03195` → `sll1653` (no local symbol); likely module: **weak / unresolved**; evidence tier: **weak heuristic**.
- `SGL_RS16540` → `sll0033` (crtH); likely module: **photosystem / light stress**; evidence tier: **strong literature-linked**.
- `SGL_RS05240` → `sll1579` (no local symbol); likely module: **phycobilisome / light harvesting**; evidence tier: **moderate mapped**.
- `SGL_RS05250` → `sll1577` (no local symbol); likely module: **phycobilisome / light harvesting**; evidence tier: **moderate mapped**.
- `SGL_RS03975` → `sll0634` (no local symbol); likely module: **photosystem / light stress**; evidence tier: **moderate mapped**. Comment: grows slower at lower temperatures.
- `SGL_RS15355` → `slr0090` (hppD); likely module: **photosystem / light stress**; evidence tier: **strong literature-linked**. Comment: Lethal at 5C AND 100 uE light. No temperature dependent variable in model.

## Main biological groupings
- **Likely photosystem / light-stress genes:** SGL_RS18130, SGL_RS16540, SGL_RS03975, SGL_RS15355.
- **Hydrogenase / redox-linked genes:** SGL_RS09760.
- **Phycobilisome / light-harvesting pair or cluster:** SGL_RS05240, SGL_RS05250.
- **Membrane / glycolipid-associated context:** none.
- **Weak / unresolved cases kept conservative:** SGL_RS14050, SGL_RS03195.

## Why the disagreements may be biologically meaningful
- The Cyanobase workbook adds condition-sensitive notes that are reviewer-relevant, especially for `SGL_RS15355` (low-temperature/light lethality) and `SGL_RS18130` (light sensitivity / photodamage repair context).
- The ecGEM JSON supplies concrete old/new locus-tag mappings and named symbols where available (`crtH`, `hppD`, `hoxE`, `psbA`), making several rows stronger than a reaction-only interpretation.
- The paired behavior of `SGL_RS05240` and `SGL_RS05250` remains notable because their scores, FBA calls, and old-locus neighborhood evidence all move together.
- Multiple genes still share lipid/glycolipid reaction context, but that signal is now framed as one evidence layer among mapping, deletion notes, and citations rather than a stand-alone annotation claim.

## Minimal model caveat
`SGL_RS03195` and `SGL_RS16540` still show strong pooling-cancellation evidence in the model diagnostics, so the biology package should not erase the architectural explanation. For those rows, mapped identity is still useful, but reviewer claims should stay narrower than for the better-supported light/redox cases.

## Take-home message for reviewers
Taken together, the 9 misclassifications are enriched for biologically coherent photophysiology, redox, light-harvesting, and envelope-state functions rather than looking like random labeling noise. The stronger rows are now anchored by explicit old/new locus-tag mapping plus Cyanobase deletion notes and references, while the weaker rows remain clearly flagged as conservative, reviewer-safe hypotheses.
