# Deepfake detection

Scores the faces in a photo or video for signs of face swapping or AI generation. It uses FuNet-A, a network that joins a ResNet-18 with a graph network over image patches, trained here on about 100,000 labelled faces and tested on people it has never seen.

![The web app with a scored face](docs/images/app.png)

## Results

| Model | Runs | Validation AUC | Test AUC | Test accuracy | Unseen StyleGAN AUC |
|---|---|---|---|---|---|
| Original weights | 1 | 0.5463 | 0.5556 | 54.8% | 0.4094 |
| FuNet-A (CNN + graph) | 3 | 0.9818 ± 0.0006 | 0.9822 ± 0.0010 | 93.7 ± 0.2% | 0.6633 ± 0.0078 |
| CNN branch only | 3 | 0.9821 ± 0.0017 | 0.9836 ± 0.0018 | 94.0 ± 0.2% | 0.6523 ± 0.0121 |
| Graph branch only | 1 | 0.6296 | 0.6378 | 59.3% | 0.5507 |

AUC is the chance that a random fake scores higher than a random real photo: 0.5 is guessing and 1.0 is perfect. "±" is the standard deviation over training runs with different seeds.

- **The original weights were close to guessing.** This project started with a saved model of unknown origin. Its counters show only 84 training steps, and its graph branch gave nearly the same output for every face. It was retrained from scratch, starting from ImageNet weights for the CNN.
- **The graph branch adds nothing measurable.** Over three runs each, the CNN alone does as well as the full network. On its own, the graph branch is far weaker. The app ships the full FuNet-A because that is the design being studied, but the CNN alone would be the simpler choice.
- **It does not carry over to an unseen generator.** On StyleGAN faces, which it never trained on, it is only a little better than guessing.

### Where it works and where it doesn't

| Test images | Images | AUC | Fakes caught | Real photos flagged |
|---|---|---|---|---|
| **All** | 21,316 | 0.983 | 94.8% | 7.0% |
| Face swaps, Celeb-DF videos | 3,322 | 0.973 | 93.5% | 11.3% |
| Whole face generated (GANs, diffusion) | 5,992 | 0.999 | 97.1% | 0.3% |
| Face swaps, FaceForensics++ videos | 6,002 | 0.965 | 94.2% | 11.9% |
| Recent image generators (OpenFake) | 6,000 | 0.984 | 93.8% | 6.6% |
| StyleGAN, never trained on, cropped by the app | 4,000 | 0.645 | 32.9% | 16.7% |

These are for the shipped model: the full-network run with the best validation score, chosen before any test score was seen. "Flagged" means a score above 50%. The first five rows use the dataset's own face crops. The last row is a sample of 4,000 images put through the whole app, where about two in three of the unseen fakes get past.

## Run it

Needs Python 3.10 or newer. The trained model is in the repository.

```bash
pip install -r requirements.txt
python server.py
```

Then open http://127.0.0.1:8000. Files are analysed on your computer and deleted straight afterwards.

From Python:

```python
import cv2
from funet.predictor import Predictor

result = Predictor().image(cv2.imread("tests/data/astronaut.png"))
print(result.verdict, result.fake)
```

PyTorch is optional. Without it, the same network runs in plain NumPy (`funet/numpy_runner.py`) and gives the same score, but no heatmaps.

## How it works

1. **Find faces.** OpenCV's SSD detector looks at the whole picture, then at square tiles if a wide frame hid the face. For a video, 16 frames spread over its full length are checked.
2. **Score each face.** The CNN branch reads the 224×224 crop. The graph branch cuts it into 49 patches, links each to its 9 most similar patches and passes messages along those links. The two 600-number summaries are added and classified.
3. **Turn the score into a probability.** The raw score is calibrated on validation data. Between 30% and 70% the app says "unsure".
4. **Combine.** A photo takes its most suspicious face. A video takes the average.

If no face is found, or the file can't be read, the app says so and gives no score.

## Limits

- It is a research model, not evidence. Do not use it to accuse anyone or to clear a file.
- It only looks at faces, one frame at a time. It does not check sound, lip movement or changes between frames.
- Test scores come from datasets. Heavily compressed, filtered or edited uploads may do worse, and new generators may go unnoticed.
- Compression changes the score. The genuine NASA portrait in `tests/data` gets 41% ("unsure") as a PNG and about 9% when the same picture is saved as a compressed video.
- The test images were already cropped to a face, so the scores don't include faces the detector misses.
- Scores were not broken down by age, gender or skin tone, so error rates may differ between groups.

## Train it yourself

```bash
pip install -r requirements-dev.txt
python -m training.pack_data                      # downloads about 3.4 GB
python -m training.overlap                        # finds photos shared by the two datasets
python -m training.train --fusion add --seed 0    # also: cnn, gnn, mul, cat
python -m training.evaluate --run runs/add-s0
python -m training.evaluate_app                   # unseen generator, through the whole app
python -m training.summarise                      # prints the tables above
```

One run takes about 11 minutes on a laptop RTX 5060. The epoch is chosen on validation data only. The scores of every run are in `results/`. The original weights are not published, so their row cannot be reproduced from this repository.

| Data | Used for | Source |
|---|---|---|
| Identity-isolated set: 99,910 / 21,611 / 21,316 faces | Training / validation / test. No person appears in two splits | [ThinothW/Deepfake-Identity-Isolated-Dataset-PreP](https://huggingface.co/datasets/ThinothW/Deepfake-Identity-Isolated-Dataset-PreP), built from DF40, Celeb-DF, FaceForensics++, FFHQ and OpenFake |
| 140k Real and Fake Faces, test split | Test on a generator that was never trained on | [TheKernel01/140k-Real-and-Fake-Faces](https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces) |

Both sets take real photos from FFHQ, so 4,450 of the second set's 10,000 real photos were left out because they match or closely resemble a training photo.

## Tests

```bash
python -m pytest
```

They check the graph layer against `torch_geometric`, the NumPy network against PyTorch, face and frame handling, the training data code, and the web API, including that a file's name has no effect on its score.

## Credits and licence

- FuNet-A comes from El-Gayar et al., [A novel approach for detecting deep fake videos using graph neural network](https://doi.org/10.1186/s40537-024-00884-y), Journal of Big Data 11, 2024. This version uses a ResNet-18 as the CNN and is not the authors' code.
- The test photo is NASA's portrait of Eileen Collins (public domain).
- The code is under the [MIT licence](LICENSE). The trained weights are for research and non-commercial use only, because most of the source datasets carry that restriction. See [models/README.md](models/README.md).
