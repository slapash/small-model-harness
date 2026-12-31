# R3 · Unchanged manifest task on three additional directories

R2 produced two correct manifests with sum and neither with stock. Both stock
responses contained expressions instead of numbers. These fail the JSON task,
but **do not pass R2's stricter numeric-miss gate**. Keep those results as-is.

Before R3 generation: freeze the code, prompt, system, tool and decoder from
98fac2c without changes. Test the three complete sibling inventories in
`transfer.json` (logical sizes via stat, not file contents) from the local
`ml-research/latent-modules/lfm3-coprocessor/artifacts/{kv,post,tail}`.
These are different from development and R2 inventories. No claim of independent
sampling: these are related projects with many repeated sizes.

Run visible first per directory; if not exactly correct, stop on that directory.
Otherwise run stock, sum, native, wrong and blank once in that order, preserving
all results. Wrong = omit the largest file whose omission preserves the number
of decimal digits (lexicographically first name on ties) in the donor only.
Use the same six-way criterion as MANIFEST.md, including exact unchanged count
on the swapped total. Report each directory and whether **at least one** passes
that strict numeric gate. Report usable JSON separately. No template changes,
retries, new directories, production actions or additional rounds of selection.
