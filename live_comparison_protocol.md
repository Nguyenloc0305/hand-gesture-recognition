# P10 fair live comparison protocol

Live gesture counts are runtime statistics, not accuracy, unless predictions are collected with ground-truth labels.

Use the same user, camera, lighting, camera distance, background and hand position for both runs. Present each gesture for 10 seconds in this fixed order:

1. A — 10 seconds
2. B — 10 seconds
3. C — 10 seconds
4. Five — 10 seconds
5. Point — 10 seconds
6. V — 10 seconds

Run the frozen baseline first:

```bash
python demo_before.py
```

Then run P10:

```bash
python demo_after.py
```

Press `q` to finish each run. The baseline historical report is never overwritten; the new outputs are `outputs/comparison/before_live_latest.txt`, `outputs/comparison/after_webcam_report.txt`, and the automatically updated `outputs/comparison/before_vs_after.csv`.
