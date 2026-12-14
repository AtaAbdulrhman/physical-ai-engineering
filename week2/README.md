# Week 2: Robot data

Imitation learning is only as good as its demonstrations. This week you record demos, store them in the **LeRobot dataset format**, explore real datasets on the Hugging Face Hub, and learn to spot bad data before it ruins a policy.

| Day | Notebook | You learn |
|---|---|---|
| 1 | [day1](day1.ipynb) | Episodes, frames, observations, actions; state vs action; why timing matters; how big robot data is |
| 2 | [day2](day2.ipynb) | Writing and reading a LeRobot dataset; the files on disk; action chunks with `delta_timestamps`; batches and stats |
| 3 | [day3](day3.ipynb) | Real datasets on the Hugging Face Hub: metadata first, downloading episodes, human vs scripted demos |
| 4 | [day4](day4.ipynb) | Coverage and diversity, how many demos you need, multi-modal demos, operator speed |
| 5 | [day5](day5.ipynb) | Data quality: episode metrics, automatic flags, trim or drop, splitting by episode |
| ✍️ | [EXERCISE](EXERCISE.ipynb) | Build `pick_cube_v1`, the dataset we train on in week 3 |

**Setup:** this week adds LeRobot. Run `uv sync --extra learning` (or `pip install "lerobot[dataset]==0.7.0"`). On Colab, the first cell of each notebook installs it.
New helper this week: [`physai/data.py`](../physai/data.py) records demos and saves them as LeRobot datasets.
