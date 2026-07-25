# ST-DHPNet

---

**Table of contents:**
- [ST-DHPNet](#st-dhpnet)
  - [Dependency](#dependency)
  - [Directory Tree](#directory-tree)
  - [Usage](#usage)

## Dependency

The major dependencies of this repository are listed below. The complete snapshot of the current environment is provided in `requirement.txt`.

To create a new environment:

```bash
conda create -n stdhpnet python=3.9.21
conda activate stdhpnet
pip install -r requirement.txt
```

## Directory Tree

```text
ST-DHPNet/
|-- README.md
|-- requirement.txt
|-- save_model/                         # Saved checkpoints and training records
|-- source/
    |-- __main__.py                     # Hydra entry point and repeated experiments
    |-- conf/
        |-- config.yaml                 # Default experiment configuration
        |-- dataset/                    # dataset configurations
        |-- datasz/                     # Training-data percentage configurations
        |-- model/
            |-- ST-DHPNet.yaml          # Model hyperparameters
        |-- optimizer/                  # Adam and SGD configurations
        |-- preprocess/                 # Mixup and non-mixup configurations
        |-- training/                   # Training schedule
    |-- dataset/
        |-- abide.py                    # Dataset loading
        |-- dataloader.py               # Train/validation/test data loaders
        |-- preprocess.py               # Data normalization
    |-- models/
        |-- ST_DHPNet/
            |-- model.py                # Main ST-DHPNet architecture
            |-- utils.py                # Shortest paths and DICE loading
            |-- components/
                |-- attention.py        # Attention
                |-- clustering.py       # Community learning
                |-- Spikelayer.py       # LIF spiking modules
            |-- dice/                   # DICE prior matrices
    |-- training/
        |-- training.py                 # Training, validation, testing, and checkpointing
    |-- components/                     # Optimizer, scheduler, and logger
    |-- utils/                          # Metrics and preprocessing utilities
```

## Usage

1. **Prepare the Dataset**

   For the current CC200 configuration, the expected data fields are:

   ```text
   timeseries    [num_samples, 200, T]    ROI time series
   corr          [num_samples, 200, 200]    Functional connectivity
   label         [num_samples, 2]           One-hot binary labels
   site          [num_samples]              Site information used by ABIDE
   ```

   Effective connectivity is stored in a separate NumPy array:

   ```text
   EC            [num_samples, 200, 200]
   ```
2. **Configure Dataset Paths**

   Update the `path` and `ec_path` entries in the corresponding file under `source/conf/dataset/`.


3. **Configure the Model**

   The model configuration is located at `source/conf/model/ST-DHPNet.yaml`.

4. **Training**

   Activate the environment and enter the project directory:

   ```bash
   conda activate stdhpnet
   cd /path/to/ST-DHPNet
   ```

   ABIDE dataset:

   ```bash
   python -m source model=ST-DHPNet dataset=ABIDE datasz=100p preprocess=non_mixup repeat_time=10
   ```

   ADNI Training

   ```bash
   python -m source model=ST-DHPNet dataset=ADNI datasz=100p preprocess=non_mixup repeat_time=10
   ```

   MDD Training

   ```bash
   python -m source model=ST-DHPNet dataset=MDD_1 datasz=100p preprocess=non_mixup repeat_time=10
   ```

