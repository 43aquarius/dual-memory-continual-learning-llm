# Springer KAIS Submission Package (`paper_kais/springer_submission/`)

## 1. Template Provenance & Version
- **Official Template**: Springer Nature LaTeX Authoring Template, **Version 3.1 (December 2024)**
- **Source**: Official Springer Nature LaTeX Author Support (`https://www.springernature.com/gp/authors/campaigns/latex-author-support`, package `18782940/data/v12`)
- **Document Class**: `sn-jnl.cls` (`[2019/11/18 v0.1]`, LPPL 1.3c, unmodified)
- **Bibliography Style**: `sn-basic.bst` with `[pdflatex,sn-basic,Numbered]` class options (numbered citations in square brackets `[1]`, matching KAIS guidelines)
- **Peer Review Model**: *Knowledge and Information Systems* (KAIS, Springer) uses **single-blind** peer review (reviewers are anonymous to authors; authors are not required to anonymize the manuscript).

## 2. Flat Submission Directory Structure
Following Springer Editorial Manager / Snapp LaTeX submission rules (single `.tex` file without `\input{}` or subfolder paths):
- `main.tex`: Self-contained manuscript integrating Title, Abstract, Keywords, Sections 1–9, Acknowledgements, Declarations, Appendix A, and Bibliography.
- `sn-jnl.cls`: Unmodified Springer Nature journal document class.
- `sn-basic.bst`: Unmodified Springer Basic bibliography style file.
- `references.bib`: Verified 20-entry BibTeX database.
- `fig1_v4_1_theory_and_stress.pdf`: Standalone theoretical trajectories and 6-scenario gate stress figure.
- `README_SUBMISSION.md`: This compilation and submission guide.

## 3. Compilation Instructions
Run standard `pdflatex` + `bibtex` in a clean build directory (so intermediate files do not pollute the repository):
```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

## 4. Items Requiring Author Confirmation Prior to Portal Upload
All missing author metadata is explicitly marked `[TO BE COMPLETED BY AUTHOR]` / `[TO BE CONFIRMED BY AUTHOR]` in `main.tex`:
1. `[Author Full Name]` (single/corresponding author)
2. `[Corresponding Email]`
3. `[City]`, `[Postcode]`, `[Country]` for the affiliation (`School of Economics and Management, Dalian University of Technology`)
4. Optional `ORCID iD`
5. Confirmation of `Funding`, `Conflict of interest / Competing interests`, and `Acknowledgements`
6. Confirmation of public visibility for `https://github.com/43aquarius/dual-memory-continual-learning-llm` in `Data availability` and `Code availability`
