# Washer Inspector

Detect and classify the five classes in the current YOLO dataset:
**CutOut, Dent, Dull CutOut, Dull, and Non-Defective**. The detector predicts labeled washer regions; MobileNetV2,
ResNet50, and EfficientNetB0 classify each detected region.

## Run

Install runtime dependencies and start the GUI:

```powershell
pip install onnxruntime opencv-python numpy pillow
python gui_app.py
```

To inspect a photo from the command line:

```powershell
python predict_image.py photo.jpg --model ensemble
```

The phone camera can be selected with **Find cameras** after opening Iriun Webcam on both devices.

## Train the new dataset

The supplied `data/data.yaml` uses `data/train`, `data/valid`, and `data/test`. Training dependencies are in
`requirements.txt`. The training script creates a normalized YOLO copy from the three split folders, converts polygon
annotations to boxes, and deterministically keeps 55 Non-Defective training images. Validation and test sets stay unchanged;
the original data is not modified. Start a fresh detector run, train all three fresh classifier heads, and evaluate:

```powershell
python -m src.train_detector --epochs 120 --batch 16 --imgsz 640 --device 0
python -m src.train_classifiers --epochs 50 --batch 16 --device 0
python -m src.evaluate
```

The detector starts from generic YOLOv8n COCO weights. Each classifier starts from generic ImageNet weights and is fully
fine-tuned on crops derived from the new defect boxes. These are fresh Washer Inspector models; no previous Washer Inspector
checkpoint is resumed. `--device cpu` is available if CUDA is unavailable. Training saves ONNX models and fresh weights in
`models/`; validation reports and training curves are written to `reports/`.

## Dataset limitations

The current dataset has 526 images and 574 labeled boxes. CutOut has no examples in `valid` or `test`; the other four
classes appear in those splits. Source-name groups overlap across train, validation, and test, likely placing views or
lighting variants of the same washer in multiple splits. Scores can overstate performance on new washers. Use unseen
physical washers in validation and test, and include every class in each split before treating scores as generalization
evidence.

## Multi-washer inspection (about 100 washers per frame)

`src/multi/` adds a detector that finds every washer in a frame, then inspects each washer with the existing
engine, inside a time budget.

```powershell
python predict_multi.py frame.jpg                  # locate + inspect, 4 s budget, writes frame_result.jpg/.json
python predict_multi.py frame.jpg --locate-only    # find and count washers only
python predict_multi.py frame.jpg --workers 4      # inspect washers in parallel
```

How it works: `MultiWasherDetector` (one class, `models/multi_detector.onnx`, settings in the `.json` next to it)
scans the frame in overlapping tiles plus one downscaled full-frame pass for large washers. `MultiInspector` then
cuts a view around each washer and runs `src.engine.Inspector` on it. Washers not reached before the budget ends are
reported as `not_inspected`; they are never counted as good.

Build the training data and train (GPU recommended):

```powershell
python -m src.multi.scene_gen --out data/multi_washer --train 600 --val 100 --test 100   # 1280 px scenes, 1-120 washers
python -m src.multi.train_detector --device 0                                            # YOLOv8n, imgsz 1280
python -m src.multi.evaluate --split test                                                # precision, recall, counts, time
python -m pytest                                                                         # unit tests for every module
```

Scenes are made by cutting washers out of the photos in `data/*/images` and pasting them onto cardboard-like
backgrounds (scattered, tray grid, touching, small piles, plus nuts and discs as unlabeled distractors). Photos of the
same source washer never appear in two splits.

`models/multi_detector.onnx` currently ships as a baseline: the earlier single-class detector (git commit `8d89fa1`)
run on 640 px tiles. `python -m src.multi.train_detector` replaces it and rewrites its `.json`.

Measured baseline on 40 generated test scenes (CPU, one core), see `reports/multi_detector_baseline.md`:
precision 0.986, recall 0.992 at IoU 0.5, about 0.2 s per frame. Limits to know:

- The scenes are synthetic. Re-measure on real multi-washer photos before trusting the numbers.
- The baseline draws looser boxes than the labels and flags the synthetic nuts and plain discs as washers, which
  lowers precision on sparse frames. Training on the generated scenes is meant to fix both.
- Inspecting a washer costs about 0.15 s on one CPU core, so 100 washers need about 15 s serially. Use `--workers`
  and several cores, or accept `not_inspected` washers when the budget runs out. A washer-level classifier on whole
  washer crops would cut this a lot; it is not built yet.
