# crispr-gi

Growth-effect and genetic-interaction (GI) scoring of CRISPRi screens across mutant cell lines,
and the analyses behind the figures of the accompanying paper.

## Layout

```
src/          CrisprGI module (growth model, GI scoring, batch and copy-number correction, FPR)
data_prep/    builds data/prepared/ from the raw screen counts (own Julia environment)
run/          pipeline scripts; each writes to results/
  flow/         escaper fractions p_esc from flow cytometry
  growth/       growth effects per guide and cell line
  gi/           GI scores and copy-number correction
  flex/         precision of GI-profile correlations against annotation sets
  single_guide/ single-guide fluorescence competition assays (experiments 610a and 610b)
  plot/         data of the paper's figure panels, written to plot/<figure>/<panel>/data.csv
test/         unit tests of src/
```

`data/`, `results/` and `plot/` are not part of the repository. Scripts locate files relative to their own
path, so run them from any directory.

## Setup

Julia 1.13 (exact package versions in `Manifest.toml`):

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Pipeline

Run in this order (`-t auto` enables multi-threading). Scripts with a `SETTINGS` block are configured
by editing it.

| Step | Command | Output |
| --- | --- | --- |
| 1. Prepare counts | `julia --project=data_prep data_prep/build_counts.jl` | `data/prepared/` |
| 2. Escaper fractions | `julia --project=. run/flow/fit.jl` | `results/flow/pesc_estimates.csv` |
| 3. Growth effects | `julia -t auto --project=. run/growth/fit.jl` with `MODE = :full`, then `MODE = :naive_lfc` | `results/growth/{escape,noescape,naive_lfc_final<k>}/` |
| 4. Guide/gene labels | `julia -t auto --project=. run/growth/annotate.jl escape` (and `noescape`) | `results/growth/<model>/annotation_*.csv` |
| 5. GI scores | `julia -t auto --project=. run/gi/score.jl` | `results/gi/<model>_residual_batchcorr_ctxnull/` |
| 6. Copy-number correction | `julia --project=. run/gi/copynumber.jl` | adds `T_adj` to `gene_scores.csv.gz` |
| 7. GO annotation | `python3 data_prep/build_guide_go_terms.py` | `data/go/guide_go_terms.csv` |
| 8. Flex analysis | `julia -t auto --project=. run/flex/pair_precision.jl` | `results/flex/<annotation>/curve.csv` |
| 9. Single-guide assays | `julia --project=. run/single_guide/610a/{fit,compare}.jl`, then `run/single_guide/610b/{fit,gi,compare}.jl` | `results/single_guide/` |
| 10. Figure data | `julia --project=. run/plot/_common/pesc_groups.jl`, then `julia -t auto --project=. run/plot/<figure>/<panel>/compute.jl` (some panels use other script names) | `plot/_common/pesc_groups.csv`, `plot/<figure>/<panel>/data.csv` |

Not every step depends on the previous one: step 7 is independent of the others, step 8 needs steps 6
and 7, and step 9 needs step 3. Some figure panels use `results/` files directly (e.g.
`results/gi/*/fpr.csv`) and have no script in `run/plot/`.

## Input data

Expected under `data/`:

- `screen/`: `raw_count_all.csv.gz`, `screening_annotation_data.csv` (input of step 1)
- `annotation/`: `dolcetto_gene_annotation_short.csv`, `essentiality_type_annotation.csv`,
  `xp_annot_tpm.csv`, `offtarget_dropguide.csv`, `complex_sets_use.csv`
- `flow/`: `all_samples_flow_KD.csv.gz`, `KD_values.csv`
- `copy_number/`: `gene_copy_number_per_clone.csv.gz`, `expression_calls_per_clone.csv.gz`
- `go/`: `HUMAN-uniprot.gaf`, `go.json` (input of step 7)
- `single_guide/`: `610a_data.csv`, `610b_data.csv`
- `weights/guide_weight_matrix.csv` (input of step 5)
- `network/RAN_network_nodes.tsv` (used only by the RAN interaction-network figure panels in step 10)

The formats are described in the docstrings of the scripts that read them.
