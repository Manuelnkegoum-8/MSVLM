# From Words to Wavelengths: VLMs for Few-Shot Multispectral Object Detection

[![arXiv](https://img.shields.io/badge/arXiv-2512.15971-b31b1b.svg)](https://arxiv.org/abs/2512.15971)
[![Conference](https://img.shields.io/badge/BMVC-2026-blue.svg)](https://bmvc2026.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

Official implementation of **"From Words to Wavelengths: VLMs for Few-Shot Multispectral Object Detection"** (BMVC 2026).

---

## 💡 News
* **[2026/08]** Paper accepted to **BMVC 2026**! 🎉
* **[2025/12]** Preprint and initial code structure released on [arXiv:2512.15971](https://arxiv.org/abs/2512.15971).

---

## 📄 Introduction
<p align="center">
  <img src="assets/arch.png" alt="MSVLM Framework Architecture" width="90%">
</p>

Multispectral object detection is essential for safety-critical systems but remains challenging due to the scarcity of annotated RGB-IR training pairs. While existing methods invest in increasingly sophisticated cross-modal fusion modules, the few-shot multispectral setting remains largely underexplored. We investigate Vision-Language Models (VLMs) for few-shot multispectral object detection (FSMOD) and argue that the shared textual supervision implicitly aligns RGB and IR representations under unified category semantics, reducing the need for complex fusion design. We adapt two state-of-the-art VLM-based detectors to multispectral inputs and show that:
1. **Strong feature representations** are substantially more important than complex modality fusion strategies for FSMOD.
2. **VLMs trained solely on RGB data** can generalize effectively to unseen thermal modalities without backbone adaptation.

Experiments on **FLIR**, **M3FD**, and **DroneVehicle** show improvements of up to 30 mAP@50 over existing methods, while requiring significantly less supervision and architectural complexity.

---

## 🧩 Installation


1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Manuelnkegoum-8/MSVLMs.git](https://github.com/MSVLM.git)
   cd MSVLM
    ```
2. **Install required packages:**
    ```bash
    pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
    pip install openmim
    mim install mmcv==2.1.0 mmdet==3.3.0 mmengine==0.10.6
    pip install mmyolo=0.10.6
    pip install requirements.txt
    ```

## 📁 Datasets 
Download and place FLIR and M3FD datasets in data/ with the expected folder structure.


### FLIR
```bash
data/FLIR/
├── Coco_Annotations/         # COCO-style JSON annotations
├── JPEGImages/               # RGB–thermal image pairs
├── few_shot/                 # Few-shot split files (per class/split/shot)
``` 
### M3FD
You need to put each dataset imgs in the directory according to the train.txt and val.txt.
```bash
data/M3FD/
├── Coco_Annotations/     
├── train.txt
├── test.txt
├── visible/
│   ├── train/
│   └── test/
├── infrared/
│   ├── train/
│   └── test/
├── few_shot/                 # Few-shot split files
``` 

### Pretrained weights
Download the following pretrained models and place them under pretrained_weights/

### Pretrained weights

Download the following pretrained models and place them under `pretrained_weights/`:

| Model | Download Link |
| --- | --- |
| YOLO World |[Download](https://download.openmmlab.com/mmyolo/v0/yolo_world/m_stage1-7e1e5299.pth) |
| YOLOV8 | [Download](https://download.openmmlab.com/mmyolo/v0/yolov8/yolov8_m_syncbn_fast_8xb16-500e_coco/yolov8_m_syncbn_fast_8xb16-500e_coco_20230115_192200-c22e560a.pth) |
| MM-Grounding DINO - T | [Download](https://download.openmmlab.com/mmdetection/v3.0/grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth) |
| MM-Grounding DINO - L | [Download](https://download.openmmlab.com/mmdetection/v3.0/grounding_dino/grounding_dino_swin-l_pretrain_all-56d69e78.pth) |
| GLIP-T|[Download](https://download.openmmlab.com/mmdetection/v3.0/glip/glip_tiny_mmdet-c24ce662.pth) |

## 🚀 Training
```bash
./dino.sh
```

## Results

We add results on GLIP

## 📊 Results & Fusion Strategy Ablation

Below are the few-shot multispectral object detection results evaluating VLM architectures (**MS-YOLOW-M**, and **MS-GDINO-T**) across various multi-modal fusion strategies (*Sum*, *Conv*, *Cross-att*, *Cons-disc*) on the FLIR dataset ($mAP_{50} \pm \text{std}$). We add the results on **MS-GLIP-T** (not provided in the paper)

<table>
<tr>
<th>Model</th>
<th>Fusion Strategy</th>
<th>Bicycle</th>
<th>Car</th>
<th>Person</th>
<th>All (mAP<sub>50</sub>)</th>
</tr>

<tr>
<td rowspan="4"><b>MS-GLIP-T</b></td>
<td>Sum</td>
<td><i>TBD</i></td>
<td><i>TBD</i></td>
<td><i>TBD</i></td>
<td><i>TBD</i></td>
</tr>

<tr>
<td>Conv</td>
<td><i>TBD</i></td>
<td><i>TBD</i></td>
<td><i>TBD</i></td>
<td><i>TBD</i></td>
</tr>

<tr>
<td>Cross-att</td>
<td><i>TBD</i></td>
<td><i>TBD</i></td>
<td><i>TBD</i></td>
<td><i>TBD</i></td>
</tr>

<tr>
<td>Cons-disc</td>
<td><i>TBD</i></td>
<td><i>TBD</i></td>
<td><i>TBD</i></td>
<td><i>TBD</i></td>
</tr>

<tr>
<td rowspan="4"><b>MS-YOLOW-M</b></td>
<td><b>Sum</b></td>
<td><b>59.37 ± 2.92</b></td>
<td>79.58 ± 1.68</td>
<td>74.60 ± 0.81</td>
<td><b>71.15 ± 0.59</b></td>
</tr>

<tr>
<td>Conv</td>
<td>43.97 ± 9.20</td>
<td>64.48 ± 6.38</td>
<td>59.93 ± 3.95</td>
<td>56.14 ± 3.07</td>
</tr>

<tr>
<td>Cross-att</td>
<td>54.91 ± 2.74</td>
<td>75.64 ± 2.64</td>
<td>71.70 ± 1.52</td>
<td>67.37 ± 1.48</td>
</tr>

<tr>
<td>Cons-disc</td>
<td>41.06 ± 4.56</td>
<td>68.11 ± 2.17</td>
<td>56.86 ± 2.82</td>
<td>55.25 ± 1.13</td>
</tr>

<tr>
<td rowspan="4"><b>MS-GDINO-T</b></td>
<td><b>Sum</b></td>
<td>58.66 ± 3.25</td>
<td><b>79.88 ± 1.14</b></td>
<td><b>74.97 ± 1.26</b></td>
<td>70.25 ± 1.36</td>
</tr>

<tr>
<td>Conv</td>
<td>48.07 ± 6.51</td>
<td>72.00 ± 1.38</td>
<td>63.72 ± 3.13</td>
<td>61.98 ± 2.11</td>
</tr>

<tr>
<td>Cross-att</td>
<td>58.14 ± 2.48</td>
<td>77.86 ± 0.82</td>
<td>72.10 ± 1.11</td>
<td>69.63 ± 1.03</td>
</tr>

<tr>
<td>Cons-disc</td>
<td>50.69 ± 3.23</td>
<td>73.44 ± 1.29</td>
<td>64.73 ± 1.86</td>
<td>62.24 ± 2.05</td>
</tr>

</table>

## ✒️ Citation

If you find this work or codebase helpful in your research, please consider citing:

```bibtex
@inproceedings{nkegoum2026words,
  title     = {From Words to Wavelengths: VLMs for Few-Shot Multispectral Object Detection},
  author    = {Nkegoum, Manuel and Pham, Minh-Tan and Avignon, Bruno and Fromont, {\'E}lisa and Lef{\`e}vre, S{\'e}bastien},
  booktitle = {Proceedings of the 37th British Machine Vision Conference (BMVC)},
  year      = {2026},
  address   = {Lancaster, United Kingdom}
}

```

## 📜 Acknowledgments

This repository is built upon the open-source frameworks and models:
- [MMDetection](https://github.com/open-mmlab/mmdetection)
- [MMYOLO](https://github.com/open-mmlab/mmyolo)
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
- [YOLO-World](https://github.com/AILab-CVC/YOLO-World)
- [GLIP](https://github.com/microsoft/GLIP)

We thank the respective authors and open-source communities for releasing their code and pretrained weights.