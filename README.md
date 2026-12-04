# \# Visual Quality Inspection with PatchCore

# 

# Anomaly detection for industrial parts, built from scratch in PyTorch on the MVTec AD dataset. The model learns only from images of good parts. For a new part it gives an OK/NOK score and a heatmap that shows where the part looks different from anything it has seen.

# 

# !\[metal\_nut examples](results/metal\_nut\_20261117\_2107/examples.png)

# \*Top: test part. Middle: true defect area. Bottom: model heatmap and decision.\*

# 

# \## Background

# 

# Before my master's in Digital Engineering I worked for about two and a half years on an automotive assembly line, where visual checks of parts were part of the daily work. This project automates that kind of check and evaluates it the way a quality engineer would: how many defects get through, and how many good parts are rejected by mistake.

# 

# \## Why anomaly detection instead of a classifier

# 

# On a real line almost every part is good. Defects are rare, they come in many forms, and new kinds appear that nobody has photographed before. A normal classifier needs many labelled examples of every defect type. Anomaly detection only needs good parts: it learns what normal looks like and flags anything that does not fit.

# 

# \## Method (PatchCore)

# 

# 1\. \*\*Features.\*\* A WideResNet-50 pretrained on ImageNet is used as a fixed feature extractor; it is never retrained. Its middle layers (layer2 and layer3) describe textures and local shapes. Each image becomes a grid of patches (28 x 28 at 224 px, 40 x 40 at 320 px), and each patch is described by 512 numbers. Each patch is averaged with its 3 x 3 neighbours, so it also carries a little context.

# 2\. \*\*Memory bank.\*\* All patches from the good training images are collected. For metal\_nut that is 172,480 patches.

# 3\. \*\*Coreset.\*\* Many patches are near-duplicates. A greedy coreset keeps a small subset that covers all of them: each new pick is the patch furthest from those already picked. This keeps 1-10 % of the patches with almost no loss in accuracy.

# 4\. \*\*Scoring.\*\* For every patch of a test image, the distance to the closest patch in the memory bank is computed. A small distance means "seen on good parts", a large one means "never seen".

# 5\. \*\*Heatmap and part score.\*\* The patch distances are scaled up to image size and smoothed (Gaussian blur, sigma 4). The highest value in the heatmap is the part score, because one bad spot is enough to reject a part.

# 

# Everything is written in plain PyTorch, without an anomaly-detection library.

# 

# \## Results

# 

# | Part | Setting | Image AUROC | Pixel AUROC | Zero escapes: good parts rejected | Zero false rejects: defects escaping |

# |---|---|---|---|---|---|

# | metal\_nut | 224 px, 10 % coreset | 0.996 | 0.988 | 2 / 22 | 5 / 93 |

# | cable | 224 px, 10 % coreset | 0.998 | 0.988 | 5 / 58 | 4 / 92 |

# | screw | 320 px, 1 % coreset, ROI | 0.980 | 0.995 | 14 / 41 | 40 / 119 |

# 

# \*\*How to read this table\*\*

# 

# \- \*\*Image AUROC\*\* measures how well the scores separate good parts from defective ones. 1.0 means every defective part scored higher than every good part; 0.5 means guessing.

# \- \*\*Pixel AUROC\*\* measures whether the heatmap marks the true defect area, compared against the ground-truth masks from the dataset. A high value shows that the model reacts to the actual defect and not to lighting or background.

# \- \*\*Zero escapes:\*\* the threshold is set so that every defective test part is rejected. The column shows how many good parts are then rejected as well, which means re-inspection or scrap cost.

# \- \*\*Zero false rejects:\*\* the threshold is set just above the worst good part, so no good part is rejected. The column shows how many defective parts would then pass, which is the customer risk.

# 

# On a real line I would use the zero-escape setting and send the few flagged good parts to a manual check.

# 

# !\[metal\_nut score histogram](results/metal\_nut\_20261117\_2107/score\_histogram.png)

# 

# !\[cable examples](results/cable\_20261204\_1420/examples.png)

# 

# \## Screw: finding and fixing a weak spot

# 

# The first screw run (224 px) reached only 0.939 image AUROC, and to catch every defect almost half of the good screws would have been rejected. Looking at the heatmaps showed two causes:

# 

# 1\. \*\*Background.\*\* Marks on the surface under the screw lit up as strongly as small real defects.

# 2\. \*\*Resolution.\*\* Screw defects are tiny. A damaged thread is only a few pixels wide at 224 x 224.

# 

# Two changes were tested:

# 

# \- \*\*Region of interest (ROI).\*\* The screw is dark on a light background. Each test image is split into dark and light with an Otsu threshold (the brightness value that best separates the two groups), the dark area is grown by 15 pixels so edges and thread tips stay inside, and the heatmap is set to zero outside it. No retraining is needed.

# \- \*\*Higher resolution.\*\* Images at 320 px instead of 224 px, with a 1 % coreset instead of 10 % to keep the run time reasonable.

# 

# | screw | Image AUROC | Pixel AUROC | Zero escapes: good parts rejected | Zero false rejects: defects escaping |

# |---|---|---|---|---|

# | 224 px, 10 % coreset | 0.939 | 0.986 | 19 / 41 | 87 / 119 |

# | 224 px + ROI | 0.945 | 0.992 | 32 / 41 | 87 / 119 |

# | 320 px, 1 % coreset | 0.976 | 0.992 | 17 / 41 | 40 / 119 |

# | 320 px + ROI | \*\*0.980\*\* | \*\*0.995\*\* | \*\*14 / 41\*\* | \*\*40 / 119\*\* |

# 

# Resolution was the main fix. The ROI alone did little at 224 px, because the defect signal itself was too weak; at 320 px it removed background noise from three good screws. The 320 px memory bank is five times smaller than the 224 px one and still works better, so more detail per image mattered more than storing more patches.

# 

# !\[screw examples](results/screw\_320px\_c1\_roi\_20261204\_1600/examples.png)

# 

# \## Limitations

# 

# \- \*\*Very subtle screw defects.\*\* Five defective screws still score like normal ones, so screw cannot reach zero escapes without many false rejects.

# \- \*\*Logical defects.\*\* In cable\_swap two wires of the same colour sit where different colours belong. Each wire looks normal on its own; only the combination is wrong. PatchCore compares small patches one at a time, so these get the lowest scores among the cable defects.

# \- \*\*The ROI is specific to screw.\*\* It assumes a dark part on a light background and is not used for the other parts.

# \- \*\*Thresholds come from the test set.\*\* With only 22 to 58 good test images per part, the threshold numbers are an estimate. On a real line the threshold would be set on a separate validation set and checked over time.

# \- \*\*Run time on CPU.\*\* Building the memory bank takes 10 to 45 minutes on a laptop without a GPU, and scoring takes about 0.6 s per part at 224 px and 1.8 s at 320 px. A GPU would make this many times faster.

# \- \*\*Lab images only.\*\* MVTec AD uses fixed lighting and clean backgrounds. Real line images would need their own testing.

# 

# \## Project structure

# 

# ```

# visual-quality-inspection/

# ├── src/

# │   ├── dataset.py     # loads MVTec AD images, labels and defect masks

# │   ├── features.py    # pretrained WideResNet-50 patch features

# │   ├── patchcore.py   # coreset, memory bank, nearest-neighbour scoring, heatmaps

# │   └── evaluate.py    # AUROC, threshold analysis, ROI option, figures

# ├── results/           # metrics.json, scores.csv and figures for each run

# ├── requirements.txt

# └── README.md

# ```

# 

# \## How to run

# 

# ```

# git clone https://github.com/sagargangadharansanu/visual-quality-inspection.git

# cd visual-quality-inspection

# python -m venv .venv

# .venv\\Scripts\\activate          # Windows; on Linux/Mac: source .venv/bin/activate

# pip install -r requirements.txt

# ```

# 

# Download the categories you need from the MVTec AD website and unpack them to `data/mvtec/<category>` (for example `data/mvtec/metal\_nut/train`, `test`, `ground\_truth`). Then:

# 

# ```

# python src/evaluate.py --category metal\_nut

# python src/evaluate.py --category cable

# python src/evaluate.py --category screw --image-size 320 --coreset 0.01 --roi

# ```

# 

# The first run of each setting builds and saves a memory bank in `models/`; later runs load it. Results are written to `results/<run>\_YYYYMMDD\_HHMM/`.

# 

# \## Data and references

# 

# \- Dataset: MVTec AD, MVTec Software GmbH, licensed CC BY-NC-SA 4.0 (non-commercial use). The images are not included in this repository.

# \- Bergmann et al., "MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019.

# \- Roth et al., "Towards Total Recall in Industrial Anomaly Detection" (PatchCore), CVPR 2022.

