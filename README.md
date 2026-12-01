# Fish monitoring

**First question** Can fixed-camera activity distinguish observed feeding bouts from routine swimming in this tank? Record matched pre-feed, active feeding and post-feed windows plus nonfeeding activity at similar times. Log water temperature, dissolved oxygen, lighting and pump changes. Species, stocking density and time of day may change schooling patterns.

**New to this?** [SETUP.md](SETUP.md) is a step-by-step guide with a parts list for a Raspberry Pi 5 or an NVIDIA Jetson Orin Nano, ending with automatic recording. `python record.py --site farm1-tank1 --camera pi` (or `--camera usb` for a webcam) records a 30-second clip every 10 minutes and appends its features to `recordings/farm1-tank1/features.csv`, grouped by site and UTC day.

Mount a fixed camera and keep the tank interior in frame. To record a single clip by hand with a Pi camera, run `rpicam-vid -n -t 30000 --framerate 15 --codec libav -o session.mp4`, then `python monitor.py session.mp4 --group tank1-day1 --label feeding_observed > clip1.csv`. For a raw `.h264` stream, which carries no timing, pass the acquisition rate with `--fps 15`; for containers such as .mp4 the stored rate is used unless you override it. The extractor measures frame-to-frame change across the image and its upper half, and records `frame_rate` and `duration_s`. Frame-to-frame change depends on frame rate, so the evaluator refuses to compare clips recorded at different rates. A file OpenCV cannot open or decode is reported as such. Glare, bubbles and camera movement also change pixels. School cohesion and individual trajectories require a tracker and checks against manually marked heads.

Use [3D-ZeF](https://vap.aau.dk/3d-zef/) and its [reference code](https://github.com/mapeAAU/3D-ZeF) to benchmark tracking before labeling farm footage. Zebrafish identity tracks support motion studies. Feeding and illness outcomes need separate evidence from your own setting. Link health investigations to independently recorded clinical assessments.

## Field dataset and first study

Use one short clip per observation with fixed duration and acquisition settings. Give every continuous recording session one group ID, including all clips cut from it. Retain original media. In a field log keyed by the exported SHA-256, record UTC start time, site, enclosure, species, age or life stage, device position, sensor settings, observer, label definition, timestamped evidence, and environmental measurements with units. Mark uncertain observations and keep them out of training. Record quiet periods and equipment-only backgrounds as controls. Have a second observer independently score a subset and report agreement.

With Python 3.10+ and the packages in requirements.txt, run the command above from this project folder for each clip, using a unique CSV filename. Then run `python evaluate.py clip1.csv clip2.csv clip3.csv clip4.csv` with your labeled files. The evaluator learns class averages from the other sessions, predicts each held-out clip, and prints class counts, the confusion matrix, per-class recall and false alerts per monitored hour. A false alert for a class is a clip predicted as that class whose observed label differs; the hours are the summed `duration_s` of the evaluated clips. Add `--predictions predictions.csv` to save the per-clip predictions. Collect each class in multiple sessions. Reserve an entire later enclosure or farm for final testing. Report class counts, confusion matrix, per-class recall and false alerts per monitored hour, with uncertainty estimated across independent enclosures. Save the protocol, feature code version, dataset hashes and split assignments alongside results.

For a larger pilot, keep acquisition on a Raspberry Pi and benchmark a trained model on an NVIDIA Jetson before choosing hardware. A private Cloudflare R2 bucket could archive recordings by hash, with code and versioned protocols in GitHub. For sheep or camels, reuse the recording and evaluation workflow with fresh species-specific observations and independent validation.

## Tests

Run `pip install pytest` and then `python -m pytest`. GitHub Actions runs the same tests on Python 3.10 and 3.13 for every pull request.

## License

MIT, see [LICENSE](LICENSE).
