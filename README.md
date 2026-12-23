# PMVAGC

**Releasing Anchors from Cross-View Correspondence: Probabilistic Multi-View Anchor Graph Clustering**

Zhoumin Lu, Yongbo Yu, Yu Duan, Feiping Nie, Yicong Zhou

**NeurIPS 2026 · Main Track · Oral**

PMVAGC clusters the same samples observed through multiple views. Each view builds its own anchor graph. The model shares the sample labels, so anchors can appear in any order and their number can vary across views. A learned precision controls how strongly each view's residual distances affect the assignments.

## Quick Start

Use MATLAB R2019a or later with Statistics and Machine Learning Toolbox. The default run is serial. The examples were tested in MATLAB R2025b.

From the project root, run the MSRC example.

```matlab
PMVAGC_GO_Eva
```

The script prints ACC, NMI, ARI, Purity, pairwise F1 and elapsed seconds. It leaves the predicted labels in `idx`, the fitted model in `model` and the summary in `result`. Timing covers graph construction and clustering. The example uses one run with a fixed seed, so the displayed standard deviations are zero.

| Example | Samples | Views | Clusters | Anchors per view | How to run |
| --- | ---: | ---: | ---: | --- | --- |
| MSRC | 210 | 6 | 7 | 7 | Run `PMVAGC_GO_Eva` unchanged |
| NGs | 500 | 3 | 5 | 15 | In `PMVAGC_GO_Eva.m`, replace `load MSRC-v6` with `load NGs` and set `m = 3*c;` |
| Synthetic | 120 | 3 | 3 | 3, 6, 9 | Run `model = demo_heterogeneous();` without downloading data |

The MSRC and NGs feature files are in [MVData](MVData/README.md). The [Google Drive folder](https://drive.google.com/drive/folders/1X0NuIc0ZB94XqllTG9Jlqolt2YHDgYuK?usp=drive_link) contains the eight remaining datasets. The examples illustrate individual settings. See the paper for the full experimental protocol.

## Use your own data

Provide a row cell array `X`. Each `X{v}` is an `n`-by-`d_v` feature matrix, with samples in the **same row order** across views. Set `K` to the desired number of clusters. Class labels are only needed for evaluation when `K` is known.

The following example uses the bundled MSRC features. Setting a different anchor count for each view gives the configuration called **PMVAGC-H** in the paper. Both configurations use the same solver.

```matlab
addpath('Func')
load('MVData/MSRC-v6.mat','X','Y')
K = 7;
m = [7 14 7 14 7 14];      % one anchor count per view
opts = struct('seed',1,'verbose',false);
W = cell(1,numel(X));
for v = 1:numel(X)
    Xv = Normalize(double(X{v}),struct('norm',2));
    [~,W{v}] = Build_Anchor_Graph(Xv,m(v),1e-2,opts);
end
model = PMVAGC_GO(W,K,opts);
[ACC,NMI,ARI,PUR,F1S] = ClustEval(Y,model.labels);
```

If you already have anchor graphs, pass `W` directly to `PMVAGC_GO`. Each `W{v}` has size `n` by `m_v`. The default graph builder uses nonnegative rows summing to one.

| Output | Meaning |
| --- | --- |
| `model.labels` | One predicted cluster ID per sample |
| `model.Phi` | An `n`-by-`K` matrix of soft assignments |
| `model.Ccell{v}` | A `K`-by-`m_v` matrix of prototypes for view `v` |
| `model.tau_bar` | Posterior mean precision for each view |
| `model.elbo_history` | Evidence lower bound over iterations |

The [evaluation function](Func/ClustEval.m) is included. See [ClustEval](https://github.com/Walker-LZM/ClustEval) for metric definitions and a comparison with the original implementation.

## Citation

If you use PMVAGC in your research, please cite the paper.

```bibtex
@inproceedings{PMVAGC_NeurIPS2026,
  title     = {Releasing Anchors from Cross-View Correspondence: Probabilistic Multi-View Anchor Graph Clustering},
  author    = {Lu, Zhoumin and Yu, Yongbo and Duan, Yu and Nie, Feiping and Zhou, Yicong},
  booktitle = {Proceedings of the Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026}
}
```

## License

Copyright (c) 2026 Zhoumin Lu. The software is released under the [MIT License](https://opensource.org/license/mit). The paper and [datasets](MVData/README.md) retain their respective terms.
