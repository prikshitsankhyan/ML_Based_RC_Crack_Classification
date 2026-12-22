# ML-Based RC Crack Classification

Detects cracks in images of reinforced concrete (RC) surfaces, classifies them and estimates their dimensions.

## Features

- Crack prediction with a confidence score
- Crack orientation and type (for example, horizontal crack)
- Average, maximum and minimum crack width
- Crack length from the skeletonised crack
- Saved segmentation, skeleton and final prediction images
- Processing time for each image

## Requirements

- Python 3.12
- The packages in `requirements.txt`, including OpenCV and NumPy

## Installation

```bash
git clone https://github.com/prikshitsankhyan/ML_Based_RC_Crack_Classification.git
cd ML_Based_RC_Crack_Classification
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Output

Result images are saved in the `results/` folder, including:

| File | Contents |
|---|---|
| `5_segmentation.png` | Segmented crack |
| `6_skeleton.png` | Crack skeleton |
| `final_prediction.png` | Final result |

## Calibration

Measurements in millimetres depend on the scale factor (millimetres per pixel). The default in `src/length_estimation.py` is `0.0715`.

This value is only valid for a matching camera setup and image resolution. For other images, calibrate it using an object of known size:

```
scale_factor = known length in mm / measured length in pixels
```

## Limitations

Results can vary with lighting, surface texture, camera angle and image quality. This tool does not replace inspection by a qualified structural engineer.
