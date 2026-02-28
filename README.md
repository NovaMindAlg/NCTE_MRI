# NCTE Mechanism Analysis (MRI)
> **We understand the journal’s principle of regarding reproducibility as the core criterion for manuscript quality evaluation. At this stage, we prefer to share a portion of our code to support the verification of the manuscript’s reproducibility and the assessment of its quality.**

## Experimental environment
1. nvcc --version
 ```
 nvcc: NVIDIA (R) Cuda compiler driver
 Copyright (c) 2005-2020 NVIDIA Corporation
 Built on Mon_Oct_12_20:09:46_PDT_2020
 Cuda compilation tools, release 11.1, V11.1.105
 Build cuda_11.1.TC455_06.29190527_0
 ```
2. nvidia-smi
 ```
 +-----------------------------------------------------------------------------+
 | NVIDIA-SMI 470.86       Driver Version: 470.86       CUDA Version: 11.4     |
 |-------------------------------+----------------------+----------------------+
 | GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
 | Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
 |                               |                      |               MIG M. |
 |===============================+======================+======================|
 |   0  NVIDIA GeForce ...  On   | 00000000:1A:00.0 Off |                  N/A |
 | 30%   26C    P8    20W / 350W |      2MiB / 24268MiB |      0%      Default |
 |                               |                      |                  N/A |
 +-------------------------------+----------------------+----------------------+
 ```

## Set up the virtual environment
```bash
conda create -n ncte_roberta_py39 python=3.9 -y
conda activate ncte_roberta_py39
conda install -y -c conda-forge numpy=1.26.4 scipy scikit-learn pandas tqdm
pip install torch==1.10.2+cu113 torchvision==0.11.3+cu113 torchaudio==0.10.2+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install modelscope==1.33.0
pip install transformers==4.30.2 tokenizers==0.13.3 accelerate==0.20.3
conda install -c conda-forge pyreadstat==1.3.1
pip install statsmodels==0.14.6 tabulate==0.9.0
pip install matplotlib
```

## Dataset preparation

### CSV download
**EACH user** who would like to access the dataset should fill out this form: https://forms.gle/1yWybvsjciqL8Y9p8. Once you fill it out, the Google Drive folder will be shared with you automatically.

### ICPSR36095 download
#### DIY
The transcripts are associated with metadata, including observation scores, value added measures and student questionnaire responses. The metadata and additional documentation are available on [ICPSR](https://www.icpsr.umich.edu/web/ICPSR/studies/36095). You can use the OBSID variable and the NCTETID variables to map transcript data to the metadata.

## The proposed MRI
```bash
cd ../plot_figs
bash run.sh
```

## Appendix

```bash
cd baseline
# bash make_table4_step1.sh 2>&1 | tee -a make_table4_log.txt
bash make_table4_step2.sh

cd baseline
# bash make_table5_step1.sh 2>&1 | tee -a make_table5_log.txt
bash make_table5_step2.sh
```

## Acknowledge
We extend our sincere gratitude to Demszky, D., & Hill, H. for their outstanding work, particularly for providing the open-source codes and datasets!
> Demszky, D., & Hill, H. (2022). [The NCTE transcripts: A dataset of elementary math classroom transcripts](https://arxiv.org/pdf/2211.11772.pdf). _arXiv preprint arXiv:2211.11772_.


