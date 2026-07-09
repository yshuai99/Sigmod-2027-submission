# DRER Supplementary Material

This repository contains the supplementary material and source code for:

**Decide Before Extract: Dual-Stream Role Existence Reasoning for Argument Absence in EAE**

## Repository Structure

The repository contains two main directories:

- `supplementary/`: LaTeX sources, figures, bibliography files, and the compiled PDF of the supplementary material. It provides additional dataset and evaluation details, baseline descriptions, implementation settings, complete experimental results, and further analysis.
- `DRER/`: the implementation of DRER, including model components, data processors, training and evaluation code, dataset metadata, prompt templates, and experiment scripts.

### Supplementary File Structure

The main files in `supplementary/` are organized as follows:

```text
supplementary/
|-- supplementary.tex          # Main LaTeX source
|-- supplementary.pdf          # Compiled supplementary material
|-- figures/
|   `-- redr-graph3.pdf         # Figure used in the analysis
|-- sample-base.bib             # Bibliographic references
|-- acmart.cls                  # Local document class
`-- ACM-Reference-Format.bst    # Bibliography style
```

Files such as `.aux`, `.bbl`, `.log`, and `.out` are generated during LaTeX compilation and are not required for reading the supplementary material.

### Supplementary PDF Contents

The supplementary PDF is organized into the following parts:

1. **Overview**: introduces the scope of the supplementary material and the two evaluation views used in the experiments.
2. **Datasets and Evaluation Metrics**: describes RAMS, WikiEvents, and OEE-CFC, their statistics, and the metrics for role-existence identification and argument-span extraction.
3. **Implementation Settings and Baselines**: reports the implementation details, comparison methods, and complete main results for role-existence identification and argument-span extraction.
4. **Analysis**: provides detailed experiments on role-state initialization, semantic enhancement and state calibration, semantic-state interaction paths, the number of iterative reasoning rounds, and the extraction threshold.
5. **Summary**: summarizes the additional experimental evidence and its support for the proposed method.

## Datasets

Experiments are conducted on three document-level event argument extraction datasets. Please refer to and cite the corresponding papers when using these datasets:

> **RAMS** - Seth Ebner, Patrick Xia, Ryan Culkin, Kyle Rawlins, and Benjamin Van Durme. 2020. [Multi-Sentence Argument Linking](https://aclanthology.org/2020.acl-main.718/). In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pages 8057-8077.

> **WikiEvents** - Sha Li, Heng Ji, and Jiawei Han. 2021. [Document-Level Event Argument Extraction by Conditional Generation](https://aclanthology.org/2021.naacl-main.69/). In *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pages 894-908.

> **OEE-CFC** - Qizhi Wan, Changxuan Wan, Rong Hu, Dexi Liu, Wenwu Xu, Xu Kang, Meihua Zou, Liu Tao, Jie Yang, and Zhenwei Xiong. 2024. [OEE-CFC: A Dataset for Open Event Extraction from Chinese Financial Commentary](https://aclanthology.org/2024.findings-emnlp.256/). In *Findings of the Association for Computational Linguistics: EMNLP 2024*, pages 4446-4459.

## Code and Installation

The DRER implementation is developed based on the [PAIE framework](https://aclanthology.org/2022.acl-long.466/). DRER extends its prompt-based span extraction pipeline with explicit role-existence reasoning, role-state construction, semantic-state interaction, and discrimination-guided conditional extraction.

All Python dependencies are listed in `DRER/requirements.txt`. From the repository root, install them with:

```bash
pip install -r DRER/requirements.txt
```

Dataset-specific training configurations are provided in `DRER/scripts/`.
