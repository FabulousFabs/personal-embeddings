# Personalising language embeddings reveals structured individual differences in how humans represent meaning
**Fabian Schneider, & Helen Blank**

### 📖 Abstract
*People differ in the meanings they associate with words, but how these differences are organised across concepts remains unclear. Here we tested whether individual semantic judgements reveal stable, generalisable structure and whether personalising language embeddings can capture it. We measured semantic geometries using multiple-arrangement judgements across multiple sessions. Participants’ judgements were more similar within and across sessions than to those of other people or embeddings. Adapting embeddings to individuals using ten minutes of behavioural data improved prediction of held-out judgements by approximately 45\%, with benefits extending to word pairs and words absent from training. Demographic and experiential characteristics predicted both embedding-human divergence and individual departures from shared semantic structure. Individual departures varied systematically across semantic domains and word properties. These findings show that individual semantic differences contain stable, learnable structure that extends across concepts and is associated with demographic, experiential and word characteristics.*

Read the full paper [here](https://doi.org/10.48550/arXiv.2612.18258).

## 🗂️ Data and experiments

| Dataset | Design | Analysis directory |
|---|---|---|
| Exp. 1 | 30 participants, two sessions. Within- and between-session reliability, adaptation and generalisation. | `analysis/data/ds-exp1/` |
| Exp. 2 | 303 participants, one session and a domain-interest questionnaire. Replication, demographic analyses and comparison of linear and non-linear adapters. | `analysis/data/ds-exp2/` |

Both experiments used 70 words presented on boards of 20. The [experiment code](experiments/) contains the browser tasks. The [analysis code](analysis/) reads the prepared datasets and writes derivatives under each experiment directory.

**Data release**: [upon publication/reasonable request](#blank)

Place the prepared experiment directories under `analysis/data/` and the shared resources under `analysis/data/resources/`. When extracting the derivatives, preserve their directory structure. To regenerate the figures from existing fits, download the saved task outputs. 

## 🐣 Installation
From a terminal with Git and Python installed:

```bash
git clone https://github.com/FabulousFabs/personal-embeddings.git
cd personal-embeddings
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The analyses use PyTorch, Hydra and [MVPy](https://github.com/FabulousFabs/MVPy). To run the figure notebooks locally, install JupyterLab in the same environment:

```bash
python -m pip install jupyterlab
```

## ⚙️ Reproducing an analysis

Run [main.py](analysis/main.py) **from the `analysis/` directory** so the relative data paths resolve correctly. Hydra selects the experiment (`data`), adapter architecture (`model`) and tasks. Each task has a `skip` flag. Training is enabled by default, so disable it when running a standalone behavioural analysis.

For example, to compute within- and between-session reliability for Experiment 1 using all embeddings, start from the repository root:

```bash
cd analysis
python main.py data=exp1 run=101 device=cuda:0 \
    data.embeddings.models=[glove],[t5-large],[t5-large-context],[e5-large] \
    task.mareliability.skip=false \
    task.macrossreliability.skip=false \
    task.matrain.skip=true \
    --multirun
```

This writes two files per embedding under `data/ds-exp1/derivatives/run-101/tasks/`:

```text
task-mareliability_bse0-{$EMBEDDING}_mod-delta.pt
task-macrossreliability_bse0-{$EMBEDDING}_mod-delta.pt
```

The filename includes the configured model name even for behavioural reliability. Run `101` keeps the example separate from the archived runs used by the notebooks.

For Experiment 2, select `data=exp2`, enable `task.mareliability.skip=false` and keep `task.matrain.skip=true`. Leave cross-session reliability disabled because these participants completed one session.

## 🖼️ Reproducing a figure

For example, Figure 6 shows which word properties predict the advantage of non-linear over linear personalisation for GloVe. The notebook reads the following task output:

```text
analysis/data/ds-exp2/derivatives/run-006/tasks/task-maspace_bse0-glove_mod-delta.pt
```

From the repository root:

```bash
cd analysis/figures
mkdir -p deliverable/png deliverable/pdf deliverable/svg
python -m jupyterlab fig6.ipynb
```

Run the cells in order. The notebook writes PNG, PDF and SVG versions as well as CSV inference results under `deliverable/`. Launch the other figure notebooks from the same `analysis/figures/` directory.

## 🕵️‍♀️ Reproducing the paper from scratch
To reproduce our analyses and figures from scratch, run the following grids from inside ``analysis/``:

<details>
<summary><strong>Fig. 1, SFig. 1-2</strong></summary>

```bash
python main.py data=exp1 run=0 device=cuda:0 \
    data.embeddings.models=[glove],[t5-large],[t5-large-context],[e5-large] \
    task.mareliability.skip=false \
    task.macrossreliability.skip=false \
    task.matrain.skip=false \
    task.macross.skip=false \
    --multirun
```
To generate the corresponding figures, run ``fig1.ipynb``, ``suppfig1.ipynb``, and ``suppfig2.ipynb``.
</details>

<details>   
<summary><strong>Fig. 2, SFig. 3-4</strong></summary>

```bash
python main.py data=exp1 run=1 device=cuda:0 \
    data.embeddings.models=[glove],[t5-large],[t5-large-context],[e5-large] \
    task.matrain.splits=3 \
    task.matrain.skip=false \
    task.macross.skip=false \
    --multirun

python main.py data=exp1 run=2 device=cuda:0 \
    data.embeddings.models=[glove],[t5-large],[t5-large-context],[e5-large] \
    task.matrain.splits=4 \
    task.matrain.skip=false \
    task.macross.skip=false \
    --multirun

python main.py data=exp1 run=3 device=cuda:0 \
    data.embeddings.models=[glove],[t5-large],[t5-large-context],[e5-large] \
    task.matrain.splits=6 \
    task.matrain.skip=false \
    task.macross.skip=false \
    --multirun

python main.py data=exp1 run=4 device=cuda:0 \
    data.embeddings.models=[glove],[t5-large],[t5-large-context],[e5-large] \
    task.matrain.splits=10 \
    task.matrain.skip=false \
    task.macross.skip=false \
    --multirun
```
To generate the corresponding figures, run ``fig2.ipynb``, ``suppfig3.ipynb``, and ``suppfig4.ipynb``.
</details>

<details>
<summary><strong>Fig. 3, SFig. 5</strong></summary>

```bash
python main.py data=exp2 run=0 device=cuda:0 \
    data.embeddings.models=[glove],[t5-large],[t5-large-context],[e5-large] \
    task.matrain.skip=true \
    task.macross.skip=true \
    task.mareliability.skip=false \
    --multirun

python main.py data=exp2 run=20 device=cuda:0 \
    data.embeddings.models=[glove],[t5-large],[t5-large-context],[e5-large] \
    task.matrain.skip=true \
    task.macross.skip=true \
    task.masubemb.skip=false \
    task.masubemb.jobs=1 \
    --multirun
```
To generate the corresponding figures, run ``fig3.ipynb``, and ``suppfig5.ipynb``.
</details>

<details>
<summary><strong>Fig. 4</strong></summary>

```bash
python main.py data=exp2 run=20 device=cuda:0 \
    data.embeddings.models=[glove] \
    task.matrain.skip=true \
    task.macross.skip=true \
    task.masubsub.skip=false \
    task.masubsub.jobs=1 \
    --multirun
```
To generate the corresponding figures, run ``fig4.ipynb``.
</details>

<details>
<summary><strong>Fig. 5-6, SFig. 6-7</strong></summary>

**❗️Warning:**  When distributing these analyses across devices, please run training and comparison of both model families (``m1`` and ``m2``, corresponding to linear and non-linear, respectively) on the same device. This is because, to make models identifiable, we apply SVD here. However, SVD solutions are trivial in sign, depending on exact implementation on the device. Therefore, different devices may produce different SVD solutions such that resulting personalised embeddings may not live in comparable spaces.

```bash
python main.py data=exp2 run=10 device=cuda:0 \
    data.embeddings.models=[glove],[t5-large],[t5-large-context],[e5-large] \
    task.matrain.splits=3 \
    task.macross.skip=true \
    model.training.batch_size=4096 \
    --multirun

python main.py data=exp2 run=11 device=cuda:0 \
    data.embeddings.models=[glove],[t5-large],[t5-large-context],[e5-large] \
    data.preprocess.embeddings.svd=true \
    data.preprocess.embeddings.rank=50 \
    task.matrain.splits=3 \
    task.macross.skip=true \
    model=m1,m2 \
    model.training.batch_size=4096 \
    model.training.epochs=50 \
    --multirun

python main.py data=exp2 run=11 device=cuda:0 \
    data.embeddings.models=[glove],[t5-large],[t5-large-context],[e5-large] \
    data.preprocess.embeddings.svd=true \
    data.preprocess.embeddings.rank=50 \
    task.matrain.splits=3 \
    task.matrain.skip=true \
    task.macross.skip=true \
    task.maspace.skip=false \
    task.maspace.compare.baseline=m1 \
    task.maspace.compare.baseline_embedding=true \
    task.maspace.compare.contender=m2 \
    task.maspace.jobs=1 \
    --multirun
```
To generate the corresponding figures, run ``fig5.ipynb``, ``fig6.ipynb``, ``suppfig6.ipynb``, and ``suppfig7.ipynb``.
</details>

## ✍️ Citation
If you use the code or datasets provided here, please cite our paper:
```
Schneider, F., & Blank, H. (2026). Personalising language embeddings reveals structured individual differences in how humans represent meaning. arXiv. https://doi.org/10.48550/arXiv.2612.18258
```

```bibtex
@misc{Schneider2026,
      title={Personalising language embeddings reveals structured individual differences in how humans represent meaning}, 
      author={Fabian Schneider and Helen Blank},
      year={2026},
      eprint={2612.18258},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.18258}, 
}
```

## 👩‍⚖️ License
This project is licensed under [CC-BY-NC 4.0](LICENSE.md).