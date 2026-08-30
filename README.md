# BEC-NN
Neural network for Born effective charge prediction.

This repository contains:
- Source code for training a neural network that predicts Born effective charges (BEC)
- Models used for the publication: *Study of the ion mobility in defect-laden ZrO₂ under an electric field using neural network with predictions for Born effective charges* ([DOI: 10.1103/jcsd-dbl2](https://doi.org/10.1103/jcsd-dbl2))
- Lammps interface for running simulations with BEC-NN
- Data set (10,103 structures)

## Citation

If you use the code, models, or dataset in this repository, please cite the corresponding paper:

**Study of the ion mobility in defect-laden ZrO₂ under an electric field using neural network with predictions for Born effective charges** Anh Khoa Augustin Lu, Naoki Maekawa, Akane Ikeda, Koji Shimizu, Hiroshi Masuda, Hidehiro Yoshida, and Satoshi Watanabe.  
*Physical Review Materials* **10**, 066001 (2026).
DOI: [10.1103/jcsd-dbl2](https://doi.org/10.1103/jcsd-dbl2)

### BibTeX

```bibtex
@article{Lu_2026,
  title = {Study of the ion mobility in defect-laden {ZrO$_2$} under an electric field using neural network with predictions for Born effective charges},
  author = {Lu, Anh Khoa Augustin and Maekawa, Naoki and Ikeda, Akane and Shimizu, Koji and Masuda, Hiroshi and Yoshida, Hidehiro and Watanabe, Satoshi},
  journal = {Physical Review Materials},
  volume = {10},
  number = {6},
  pages = {066001},
  year = {2026},
  month = {Jun},
  doi = {10.1103/jcsd-dbl2},
  url = {https://doi.org/10.1103/jcsd-dbl2}
}
```

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.

SPDX identifier: MIT
Copyright (c) 2025-2026 Anh Khoa Augustin Lu

## Maintainer

Anh Khoa Augustin Lu — lu.augustin@nims.go.jp  

GitHub: https://github.com/AugustinLu 

Issue tracker: https://github.com/AugustinLu/BEC-NN/issues
### Configuration (`input.yaml`)

To train the models using your data (`train.xyz`, `validation.xyz`, `test.xyz`), create an `input.yaml` file:

```yaml
data:
  train: "train.xyz"
  val: "validation.xyz"
  test: "test.xyz"

model:
  elements: ["Zr", "O"]
  rc: 7.0
  g2_parameters:
    "Zr_O":
      - {eta: 0.05, rs: 0.0}
  g5_parameters:
    "Zr_O_O":
      - {eta: 0.01, zeta: 1.0, lambda: 1.0}
  hidden_layers: [20, 20]

training:
  batch_size: 16
  learning_rate: 0.001
  max_epochs: 100
```

### Running the Training

Run the training pipeline with:
```bash
python3 -m bpnn_torch.train --config input.yaml
```

The script parses the `param_nnp.dat` to extract the G2 and G5 symmetry function configurations, builds the models, and loads the `.xyz` data via ASE. It minimizes the Mean Squared Error (MSE) against the energy/forces targets for the first model, and against the `born_effective_charges` arrays for the second model.

**Outputs:**
When complete, the pipeline will output two exported TorchScript files:
- `lammps_force.pt`
- `lammps_born.pt`

### ASE Calculator

The easiest way to integrate the output `.pt` models into molecular dynamics is by creating a custom ASE Calculator that loads the TorchScript model. This allows running structural relaxations and `ase.md` simulations entirely in Python before diving into LAMMPS C++ APIs. The base `train.py` module exposes a `create_ase_calculator` stub to guide this integration.
