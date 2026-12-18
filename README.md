# A Configurable Synthetic Ultra-Low-Field Brain MRI Dataset Generator

Final Year Project, Department of Software Engineering, Mehran University of Engineering and Technology (MUET), SZAB Campus Khairpur. Group 10, supervised by **Engr. Naveed Ahmed Shaikh**.

**Status (December 2026):** proposal presented; implementation in progress. No results are claimed yet. See [Project status](#project-status) for the honest timeline.

## The problem

Conventional MRI scanners work at 1.5 T or 3 T. They produce excellent brain images without radiation, but they are expensive, need specially shielded rooms, and cannot be moved. Many hospitals in smaller cities cannot afford one.

Portable ultra-low-field (ULF) scanners at 64 millitesla (mT) attack this access problem: they are far cheaper, need no special room, and can work at the patient's bedside. The trade-off is image quality. At roughly fifty times weaker field strength, ULF images are noisier, blurrier, and lower in resolution than high-field scans.

Deep learning can enhance ULF images, but training enhancement models needs large **paired** datasets: the same brain scanned at low field and at high field. Real paired data is scarce and expensive to collect. Public high-field data, by contrast, is plentiful.

## Why this matters

If synthetic ULF data can be made realistic enough, researchers can train and test enhancement models without waiting for rare real scans. That matters most where low-field scanners would help most: smaller hospitals and clinics that will never own a 3 T machine. This project works on the data side of that problem: how to generate synthetic 64 mT-like training data that is configurable, reproducible, and checked against real 64 mT scans before anyone trains on it.

## Our approach

We build a configurable Python tool that degrades high-field 2D brain MRI slices into synthetic ultra-low-field (64 mT-like) images, then validates the result against real 64 mT data, and finally tests whether a model trained only on synthetic data improves real scans.

The research question, as stated in our proposal:

> Can a configurable pipeline give 10,000+ synthetic slices with noise close to real 64 mT images, and does a 2D U-Net trained only on them improve real 64 mT images?

Our hypothesis: suitable degradations produce noise close to real 64 mT scans, and a U-Net trained on them improves real images. The project is designed to test that hypothesis honestly, including the possibility that the answer is no.

Three gaps motivate the design:

1. **Configurability gap.** Existing ULF simulation tools cover the problem in different ways, but we found no lightweight 2D tool with switchable degradations, one configuration file, and a fixed seed for exact regeneration.
2. **Realism gap.** Synthetic data is often judged by eye. We instead measure noise level, SNR, and noise distribution against real ULF-EnC 64 mT images and tune parameters to match.
3. **Transfer gap.** A model trained on synthetic data is only useful if it works on real scans. We test one 2D U-Net on held-out real ULF-EnC subjects that are touched once, at the end.

## Architecture

```text
High-field T1 slices (BraTS, OASIS)
        |
        v
Preprocess: select, normalize, resize
Split by SUBJECT (train / validation / test)   <- never by slice, to prevent leakage
        |
        v
Degradation pipeline (fixed order, noise last)
  1. Resolution reduction   downsample, or cut high frequencies in k-space, resize back
  2. Gaussian blur          SciPy Gaussian filter, configurable sigma
  3. B0 inhomogeneity       smooth low-frequency intensity variation (simplified model)
  4. Rician noise           Gaussian noise on real/imaginary parts, then magnitude
        |
        v
Synthetic ULF dataset (target: 10,000+ clean/synthetic pairs)
saved with its configuration file and fixed seed
        |
        v
Noise validation against real ULF-EnC 64 mT data (tuning subjects)
  noise level, SNR, intensity/noise distributions
        |
   close to real? ---- no ----> tune parameters, regenerate
        | yes
        v
Train 2D U-Net (PyTorch, L1 loss, Adam; best model by validation)
input: synthetic ULF slice   target: clean high-field slice
        |
        v
Evaluate on held-out synthetic data AND real ULF-EnC test subjects (used once)
metrics: SSIM, PSNR, MAE, NMSE, always vs. the unprocessed ULF input baseline
```

Design choices worth noting:

- **Noise is applied last**, because in a real scanner the image is formed first and noise enters at acquisition/reconstruction. Applying blur after noise would smooth it in a way physics never does.
- **Rician, not Gaussian, noise.** MRI magnitude images carry Rician-distributed noise, most visible in low-signal regions. Gaussian noise would look wrong exactly where ULF images are weakest.
- **Subject-wise splitting everywhere.** Slices of the same brain look alike; splitting by slice would leak the test patient into training and inflate results.
- **Real data is protected.** ULF-EnC real 64 mT data is used only for noise validation (tuning subjects) and one final test (test subjects), never for training.
- **Reproducibility by construction.** Every parameter lives in one configuration file, and a fixed seed regenerates the identical dataset.

## Configuration options

All parameters live in one configuration file. Each can be set to a fixed value or a random range, and every generated dataset is saved with the exact configuration and seed used.

| Module | What it imitates | Main parameters |
|---|---|---|
| Resolution reduction | Lower spatial detail of a 64 mT scan | Downsampling factor, or k-space high-frequency cutoff; resize-back size |
| Gaussian blur | Softer image from a weaker scanner | Gaussian sigma (SciPy filter) |
| B0 inhomogeneity | Smooth brightness variation from a non-uniform main field | Strength/shape of the low-frequency intensity field (simplified model, not full field physics) |
| Rician noise | Magnitude-image noise at acquisition | Noise level (applied to real/imaginary parts before magnitude) |
| Pipeline | Reproducibility | Module on/off switches, fixed seed, output paths |

Exact default parameter values/ranges and the final config file format will be documented here once the implementation settles (build phase: 3 Dec 2026 – 15 Jan 2027 per project timeline).

## Data and its roles

| Dataset | Role in this project |
|---|---|
| **BraTS** (preferred source) | Clean high-field T1 targets. Large, multi-institutional, co-registered and skull-stripped, so slices need little cleaning; enough slices for the 10,000+ pair target. Also used for synthetic 64 mT generation in prior work (Javadi et al., 2025), which makes comparison possible. |
| **OASIS** | Second source of clean high-field T1 slices. |
| **ULF-EnC** (real 64 mT) | Validation and testing only. Tuning subjects: compare synthetic noise/SNR/distributions and tune parameters. Test subjects: one final held-out evaluation. Never used for training. |

Exact BraTS/OASIS versions, slice-selection rules (which slices, minimum brain area), final slice size, and ULF-EnC access/licence details to be confirmed against the implementation and dataset terms before any data release.

## Evaluation plan

1. **Noise validation:** synthetic noise level and SNR compared against real 64 mT ULF-EnC scans.
2. **Distribution check:** intensity and noise distributions of synthetic vs. real ULF images, side by side.
3. **Training:** 2D U-Net trained only on synthetic pairs (synthetic ULF input, clean high-field target), L1 loss, Adam optimizer, best checkpoint by validation.
4. **Real-data testing:** held-out ULF-EnC test subjects, split by subject, used once.
5. **Metrics:** SSIM, PSNR, MAE, NMSE, always reported against the unprocessed ULF input as baseline, so any improvement is visible rather than assumed.

If the U-Net does not improve real images, that is still a reportable result: it would point to a synthetic–real mismatch and send us back to the validation step to retune. The pipeline is built for that loop.

## What synthetic data can and cannot prove

**Can:** provide large, paired, reproducible training data at almost no collection cost; let researchers vary one degradation at a time in controlled experiments; support model development and comparison before scarce real data is touched.

**Cannot:** prove clinical usefulness. Synthetic images only imitate the degradations we model; any real-scanner effect we do not model (for example full B0/B1 field physics, motion, or contrast differences) will be missing. That is why this project treats real-data validation and a one-time held-out real test as mandatory, and why no claim about diagnostic value is made from synthetic results alone.

## Tools and technology

Python throughout: PyTorch (2D U-Net, noise generation), NumPy (array processing), SciPy (Gaussian blur/filters), scikit-image (image processing and metrics), NiBabel (NIfTI MRI volumes), Google Colab (free GPU access).

## Project status

Final Year Project in progress (B.E. Software Engineering, MUET SZAB Khairpur; graduating May 2027). Proposal deck v11 presented December 2026.

| Phase (project timeline) | Dates | State |
|---|---|---|
| Literature review and data access | 1 Aug – 30 Sep 2026 | Complete per proposal |
| Preprocessing and splitting | 1 Oct – 2 Dec 2026 | Complete per proposal |
| Build degradation modules | 3 Dec 2026 – 15 Jan 2027 | In progress |
| Generate and validate dataset | 16 Jan – 15 Feb 2027 | Planned |
| Train 2D U-Net | 16 Feb – 15 Mar 2027 | Planned |
| Evaluate | 16 Mar – 5 Apr 2027 | Planned |
| Final report and presentation | 6 – 30 Apr 2027 | Planned |

This repository currently carries documentation; code will be added as modules are completed and reviewed. Code release will follow supervisor/department clearance; the licence will be added with the first code release.

## Team

- **Naveed Ahmed** (K-23SW008) — Group Leader
- **Devraj Raisal** (K-23SW005) — Assistant Group Leader
- **Yasir Hafeez** (K-23SW010) — Member

Supervisor: **Engr. Naveed Ahmed Shaikh**, Department of Software Engineering, MUET SZAB Campus Khairpur.

Devraj's role: Assistant Group Leader; presented the aim, methodology, and dataset sections of the proposal (slides 10–13), coordinates tasks and documentation across the group, and works on the generator pipeline implementation with the team.

## References (selection, from the proposal)

- Arnold, T. C., et al. (2023). Low-field MRI: Clinical promise and challenges. *JMRI*. https://doi.org/10.1002/jmri.28408
- Iglesias, J. E., et al. (2023). Quantitative brain morphometry of portable low-field-strength MRI using super-resolution machine learning. *Radiology*. https://doi.org/10.1148/radiol.220522
- Islam, K. T., et al. (2023). Improving portable low-field MRI image quality through image-to-image translation using paired low- and high-field images. *Scientific Reports*. https://doi.org/10.1038/s41598-023-48438-1
- Man, C., et al. (2023). Deep learning enabled fast 3D brain MRI at 0.055 tesla. *Science Advances*. https://doi.org/10.1126/sciadv.adi9327
- Javadi, M., et al. (2025). In-silico comparison of a diffusion model with conventionally trained deep networks for translating 64mT to 3T brain FLAIR. *Scientific Reports*. https://doi.org/10.1038/s41598-025-21806-9
- Mach, M., & Webb, A. (2024). An open-source platform for image simulation, denoising, and super-resolution for point-of-care MRI devices. ISMRM.
- Musah, T., et al. (2026). ULF-Synth: Physics-guided ultra-low-field MRI enhancement for pediatric neuroimaging. arXiv:2605.24625
- Gao, Z., et al. (2026). Subject-specific low-field MRI synthesis via a neural operator. arXiv:2603.24968
- Indrakanti, P., & Simpson, I. (2025). HULFSynth. arXiv:2511.14897
- ULF-EnC Challenge (2025). Enhancing ultra-low-field MRI with paired high-field MRI comparisons for brain imaging. Zenodo. https://zenodo.org/records/15259777

## Contact

Devraj Raisal — portfolio: https://devrajraisal.dev · email: raisalengr2developer@gmail.com
