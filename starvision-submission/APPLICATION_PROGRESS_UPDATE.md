# STAR.VISION — application progress update

**Subject:** Research progress update — Sentinel-1/2 satellite water-mapping prototype

Dear STAR.VISION Team,

I am sharing a progress update on the satellite water-mapping work I have developed in connection with my 2027 Winter Internship application.

I built a reproducible Sentinel-1 VV/VH segmentation pipeline using the hand-labelled Sen1Floods11 v1.1 benchmark, trained a compact U-Net, and exported it to ONNX. On the official 90-chip canonical test split, the model achieved a water F1 of 0.7556 and IoU of 0.6073, compared with an Otsu VH-threshold baseline F1 of 0.3736. The ONNX export passed validation checks and produced identical argmax masks to the framework on seeded synthetic normalized input.

I then applied the model to a fixed 5.12 km × 5.12 km window around Pune using 12 dual-polarization Sentinel-1 RTC acquisitions from descending relative orbit 136. This produced georeferenced GeoTIFF masks and a spacecraft-separated time series. The Pune outputs are model predictions only; I do not claim local accuracy or verified water area because independent Pune ground truth is not yet available.

To investigate a large prediction shift between Sentinel-1A and Sentinel-1D periods, I compared two distribution-alignment alternatives against the original preprocessing on the labelled validation split. Both alternatives reduced validation F1, so I retained the original preprocessing. I also built a time-matched Sentinel-2 L2A cross-check: 10 of 12 SAR acquisitions had usable optical references. The three near-date Sentinel-1D comparisons showed high agreement with SCL water classes, while the six earlier Sentinel-1A comparisons were not corroborated by the available optical labels. These periods differ, the comparison is based on satellite-derived classifications rather than field truth, and the current evidence cannot isolate a spacecraft effect.

The technical report and demonstration outline are available here:

- Technical progress report: https://github.com/Prakash-codeMaker/ISRO-Challenge/blob/starvision-water-intelligence/starvision-submission/TECHNICAL_PROGRESS_REPORT.md
- 10-slide demonstration outline: https://github.com/Prakash-codeMaker/ISRO-Challenge/blob/starvision-water-intelligence/starvision-submission/DEMO_DECK_OUTLINE.md
- Repository and source code: https://github.com/Prakash-codeMaker/ISRO-Challenge/tree/starvision-water-intelligence

Reproducibility:
- Benchmark / ONNX workflow: https://github.com/Prakash-codeMaker/ISRO-Challenge/actions/runs/46850470307
- Pune time-series workflow: https://github.com/Prakash-codeMaker/ISRO-Challenge/actions/runs/46867423594
- Optical cross-check workflow: https://github.com/Prakash-codeMaker/ISRO-Challenge/actions/runs/46872482606

My next research priority is to compare the Pune predictions against dated, independent local waterbody and event references, and to investigate the sensor/product-domain differences without tuning against the canonical test set. I would welcome the opportunity to continue this work within STAR.VISION's research environment and align it with the team's priorities.

Thank you for your time and consideration.

Best regards,  
Prakash Chand Jain  
B.Tech, Information Technology  
Bharati Vidyapeeth College of Engineering, Pune, India  
p9340297@gmail.com
