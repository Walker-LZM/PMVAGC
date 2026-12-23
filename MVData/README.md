# Data for the examples

| File | Dataset | Samples | Features in each view |
| --- | --- | ---: | --- |
| `MSRC-v6.mat` | MSRC | 210 | 1302, 48, 512, 100, 256, 210 |
| `NGs.mat` | 20 Newsgroups subset | 500 | 2000, 2000, 2000 |

Each file contains `X`, a row cell array of feature matrices, and `Y`, a column of class labels. For another dataset, keep the same sample order in all views.

The remaining eight feature files are available on [Google Drive](https://drive.google.com/drive/folders/1X0NuIc0ZB94XqllTG9Jlqolt2YHDgYuK?usp=drive_link).

| Paper name | File |
| --- | --- |
| ORL | `ORL.mat` |
| 100Leaves | `100Leaves.mat` |
| MNIST | `MNIST_fea.mat` |
| YTF10, YTF20, YTF50 | `YouTubeFace10.mat`, `YouTubeFace20.mat`, `YouTubeFace50.mat` |
| CIFAR10, CIFAR100 | `cifar10.mat`, `cifar100.mat` |

See Appendix D.1 of the [paper](https://openreview.net/forum?id=CQIfXmGpTl) for dataset descriptions. Rights to third-party data and features remain with the respective providers. The software license covers the code only. Please follow each provider's terms when using or sharing data.
