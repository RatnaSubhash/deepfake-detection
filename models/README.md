# Model files

| File | What it is | Licence |
|---|---|---|
| `funet.safetensors` | The FuNet-A weights trained by this repository, in half precision, with the preprocessing and calibration values in the header | Research and non-commercial use, because of the training data (see the main README) |
| `res10_300x300_ssd_iter_140000.caffemodel`, `deploy.prototxt` | OpenCV's ResNet-10 SSD face detector, unchanged ([source](https://github.com/opencv/opencv_3rdparty/tree/dnn_samples_face_detector_20170830), SHA-1 `15aa726b4d46d9f023526d85537db81cbc8dd566`) | From the OpenCV project |
