<h1 align="center">
  <picture>
    <!-- Source for dark mode -->
    <source media="(prefers-color-scheme: dark)" srcset="images/logo_dark.png" media="(width = 60%)">
    <!-- Fallback image for light mode and other clients -->
    <img src="images/logo_light.png" alt="HERMES: Heterogeneous Edge Realtime Measurement and Execution System" width="60%">
  </picture>

  <br>
  Multimodal Physiological Data Visualization and Annotation Dashboard
</h1>

Locally run dashboard for visualization, inspection and annotation of realtime physiological, health, and robotics distributed multimodal data captured with [HERMES](https://github.com/maximyudayev/hermes).

<p align="center">
  <img src="images/gui.gif" alt="Overview of the annotation UI" />
</p>

## Installation
### GUI
1. Clone the repository
   ```bash
   git clone https://github.com/maximyudayev/pysioviz.git
   cd pysioviz
   ```

1. Install the project with UV
   ```bash
   uv sync
   ```

1. Adapt to your workstation
   1. Change path to the data folder in the `.vscode/launch.json`
   1. Rename data files in `main.py` as needed
   1. Change the hardware video codec to your system supported one
   1. [Install FFmpeg](#ffmpeg)
   1. Run out of VS Code in regular or debug mode

### Video quality and decoding
Videos are decoded at 720 px height by default. Pass `--video-height 480` for smoother playback with several cameras, or `1080` / `native` for sharper video, at the cost of more decoding work and memory; the frame cache per video is capped at 256 MB (`PYSIOVIZ_VIDEO_BUFFER_MB`), so at higher resolutions fewer frames are cached around the playhead. An expanded camera (expand button, or double-click its title bar) is decoded at higher resolution while it is expanded, 1080 px by default (`--focus-video-height`, or `native`), and returns to the normal resolution when it is restored. The heights can also be set with the `PYSIOVIZ_VIDEO_HEIGHT` / `PYSIOVIZ_FOCUS_VIDEO_HEIGHT` environment variables. `--hwaccel` selects an FFmpeg hardware decoder (`cuda`, `qsv`, `amf`, `opencl`, `vulkan`, `d3d12va`, `d3d11va`, `vaapi`, `dxva2`); without it, videos are decoded in software.

```bash
uv run -m pysioviz --base-path <session dir> --video-height 1080 --hwaccel d3d11va
```

### PysioViz-Gait
A second tool dedicated to gait event annotation. It reuses the PysioViz viewers, but replaces activity segmentation masks with point events: terminal contact (TC, toe off) and initial contact (IC, heel strike), on separate Left and Right foot tracks. The first-person feed is replaced by Left / Right IMU traces (Xsens motion trackers from `mvn-analyze.hdf5`) showing the same time range as the annotation timeline (Window: *Timeline range*, the default: follows the timeline's zoom and scrolling, the mouse wheel over the traces zooms both, and both time axes line up) or a window before and after the current time (Window: ±0.5 to ±30 s, also set with the mouse wheel; the choice is remembered between runs), with a selectable segment (foot, lower leg, upper leg) and signal (gyroscope, acceleration, free acceleration). Drag the traces with the left mouse button to scrub the playhead quickly. Annotated TC / IC events are overlaid on the IMU plot of the matching side, so they can be aligned with signal features; pending suggestions of the visible method layers are drawn as dashed lines in the layer colour. The IMU and timeline heights are set by dragging the separator between them.

```bash
uv run pysioviz-gait --base-path <session dir>
# or, from the repository root
uv run python gait_main.py --base-path <session dir>
```

| Action | Hotkey |
| --- | --- |
| Add Left TC / IC at scrubber | `W` / `E` |
| Add Right TC / IC at scrubber | `S` / `D` |
| Jump to previous / next event | `[` / `]` |
| Next / previous method-layer suggestion | `.` / `,` |
| Accept / reject the current suggestion (then on to the next) | `A` / `X` |
| Delete selected event | `Delete` (with the timeline focused) |
| Previous / next activity | `Ctrl+Left` / `Ctrl+Right` |
| Load activity annotations | `Ctrl+Shift+L` |

When a session is opened, `annotations_tasks.hdf5` (or `annotations.hdf5`, or `annotations.csv`) and `gait_events.hdf5` in the session folder are loaded automatically, and Save defaults to that `gait_events.hdf5`. Activity annotations saved by the standard tool, or a RevalExo dataset `annotations.csv` (columns `Task`, `Start_toa_s`, `End_toa_s`, optional `Track`), can also be loaded manually. They are drawn as read-only bands, and Prev / Next Activity steps the playhead from activity to activity (optionally only one label, e.g. Walking), zooming the timeline to each one. **Settings → Crop Timeline to Activity Annotations** limits playback (and therefore all loaded data) to the first activity start − 10 s through the last activity end + 10 s; the choice is remembered between runs. Saved `rel_s` values stay relative to the full recording start.

**Settings → Autosave Gait Events** (on by default) saves changed events every 5 min to the session's `gait_events.hdf5`, and again when the window is closed; the interval (1–30 min) is set under **Settings → Autosave Interval**.

Click an event to select it, double-click to unlock dragging; dragged events snap to the scrubber. Right-click an event to move it to the other foot's track, change it between TC and IC, or delete it. Events are saved (`Ctrl+S`) to an HDF5 `gait_events` dataset with fields `event` (`terminal_contact` / `initial_contact`; files with the older `toe_off` / `heel_strike` names still load), `side` (`left` / `right`), `toa_s` (absolute time of arrival), `rel_s` (seconds since session start) and `source` (provenance, see below).

#### Working from a OneDrive data folder (session cache manager)
The 3D pose view draws the lower body as a skinned human mesh: the MakeHuman base mesh (CC0), cut at the waist and posed every frame from the recorded Xsens segment positions and orientations (linear blend skinning, limb lengths scaled to the recording; about 1 ms per frame). The floor grid sits at the lowest sole height of the recording. Recordings without the 9 lower-body segments and their orientations fall back to simple shapes; *Solid body* off shows the stick figure.

Recordings with four ~2.3 GB camera videos per session rarely fit on a laptop. `python -m pysioviz.session_cache --source "<OneDrive data folder>" --local "<local sessions folder>"` lists every session and, only when you click, (1) downloads or frees its originals with OneDrive's *Always keep on this device* / *Free up space* (`attrib +P -U` / `-P +U`: on-device state only, contents untouched), and (2) builds a lightweight local session for the annotator: `cameras.hdf5` and `mvn-analyze.hdf5` are copied, the public `annotations.csv` is added when `session_subject_map.csv` (in the local folder) maps the session to a public subject, and each `cameras_<id>.mkv` becomes a 540p proxy with exactly the same frames (libx264 CRF 28, keyframe every 30 frames, frame-exact passthrough; frame count checked against the original, `.verified` file written), saved under the original name. While a video encodes, the next original (also of the next queued session) is read in the background so OneDrive downloads it at the same time; up to two originals are then on the device at once. Sessions are built one at a time; clicking *Make local session* again while busy queues the selected sessions, and an interrupted session resumes at its first unverified video. Nothing is ever written into the source folder. Open the local session with `pysioviz-gait --base-path <local session>` (the *Copy annotator command* button).

#### Automatic annotation and method comparison
The **Auto Annotation** pane (tabbed with Notes; **Gait → Auto Annotation Pane**) runs gait event detection methods on the Xsens recording (`mvn-analyze.hdf5`) and keeps every run as a read-only **method layer**, so algorithm output and manual annotations stay separate and can be compared.

| Method | Input | Events | Needs |
| --- | --- | --- | --- |
| Xsens foot-pelvis distance | Per leg, fore-aft distance of the foot from the pelvis along the pelvis heading (Zeni et al. 2008; ankle for IC, toe for TC) | IC when the foot is furthest ahead, TC when furthest behind (+ offsets) | — |
| Xsens Desailly high-pass (HPA) | Forward coordinate of the ankle (heel) and toe, high-pass filtered at 0.5× / 1.1× the estimated gait frequency (Desailly et al. 2009) | IC at maxima of the heel signal, TC at minima of the toe signal | — |
| Xsens shank gyroscope peaks | Sagittal angular velocity of the shank tracker, mean-subtracted, 6 Hz low-pass (Maqbool et al.) | Largest peaks = mid-swing; TC at the trough before, IC at the trough after | — |
| Xsens leg separation | Fore-aft distance between the legs along the pelvis heading (ankles for IC, toes for TC) | At its extrema: IC of the leading leg, TC of the trailing leg (+ offsets) | — |
| gaitmap ZUPT stance | Foot IMU, gaitmap Norm / ARED / SHOE ZUPT detector | IC / TC at stance start / end, stance bars | `gaitmap` |
| gaitmap Herzer events | Foot IMU, strides from ZUPT stance ends (or Barth DTW) | IC, TC | `gaitmap` |
| gaitmap Rampp events | Foot IMU, Barth DTW strides | IC, TC | `gaitmap_mad` |
| MP-DTW (Voisard) | Foot tracker sagittal gyration + jerk of the gravity-free acceleration; per trial (activity, or 40 s chunks) the most repeated stride is found with a matrix profile, annotated by DTW against a model stride and used as the template for all strides (own implementation of Voisard et al. 2024) | IC, TC | — |
| TVS TCN (deep learning) | Raw foot tracker accelerometer + gyroscope, gaitmap-aligned over the whole session; temporal convolutional network (Romijnders et al. 2023) retrained on the 106 Mobilise-D TVS participants with INDIP reference events. Always analyses the whole recording (about 30 s, then cached); offline only | IC, TC | `torch`, `gaitmap_mad` |

The foot IMU is the raw Xsens foot tracker signal rotated into the anatomical foot frame using Xsens' own sensor and segment orientations, then converted to gaitmap's foot body frame. Choose the feet and what to analyse (whole recording, timeline range, all or filtered activities, current activity, visible range), set the parameters and run; the run's method, parameters, scope and library versions are stored with the layer.

MP-DTW's built-in model stride is the average of manually annotated level-walking strides of one participant (P20), so its events follow manual IC / TC definitions rather than the authors' walkway-based model. MP-DTW treats every analysed range as its own trial with its own reference stride. The **Activity bouts, each separately (per tier)** scope passes one range per activity bout (consecutive segments with the same label on the same tier joined, e.g. the transition-in, steady and transition-out parts of a stair passage); with **Model stride per activity tier** checked it also builds a model stride for each label from the manual events on that label's bouts (at least 3 strides; other labels use the configured model stride). On P20, model strides built from a task's other executions raised held-out stair ascent F1 from 0.52–0.83 to 0.67–0.96. A model stride from other annotations can be built with `pysioviz.gait_methods.mpdtw.build_template(data, events)` and its `.save(path)`, then selected as the method's model stride file.

Gait phase labels for benchmarking phase estimators (e.g. adaptive oscillators) are built from detected events with `pysioviz.gait_methods.gait_phase`: per foot the phase rises linearly from 0 at an IC to 1 at the next IC of that foot, with stance (IC to TC) and swing flags. A stride is labelled only when both ICs lie in one locomotion span (activity bouts other than sit-to-stand, stand-to-sit, equipment correction and interventions, joined across gaps up to 0.5 s), it lasts 0.5–3 s and holds exactly one TC of that foot at 35–90 % of the stride; all other samples are NaN. Same-type events of a foot closer than 0.25 s (e.g. found in two overlapping bouts) are merged first. `phase_error` / `phase_scores` give the circular error in % of the gait cycle (RMSE, MAE, bias), optionally after removing a constant phase offset.

Each visible layer is drawn as a coloured lane at the bottom of both foot tracks. Right-click a lane (or use **Accept into manual**) to copy detections into the manual annotations: one event, the current activity, the visible range or the whole layer; events already annotated within 30 ms are skipped. Copied events keep their origin in `source` and are labelled `·A` (`accepted:<layer id>:<name>`), or `·C` once moved or changed by hand (`corrected:...`); events you add yourself are `manual`. Layers are saved in the same `gait_events.hdf5` under `method_layers/`.

**Reviewing suggestions** (Gait → Review Suggestions): `.` / `,` step through the pending detections of the visible layers (not yet accepted, not rejected) inside the playable range, putting the playhead on each; the current one is drawn thicker on the IMU traces with its layer name. `A` accepts it into the manual track, `X` rejects it, and both move on to the next. Rejected detections stay in their layer (its output is kept as computed), are drawn grey and dotted in the lane, and are saved with the layer (`rejected_json`); right-click a lane to reject or restore a single detection or restore all.

**Compare…** matches each layer one-to-one against the manual annotations per foot and event type within a tolerance (default 100 ms), only inside the annotated part of each activity, from its first to its last reference event (or whole activities containing reference events, the span of the reference events, or everything), because steps before and after the annotated part of an activity are often not annotated, and reports TP / FP / FN, precision, recall, F1 and the timing bias, SD and MAE (bias = detected − manual; positive = late). The reference can be manual events only, manual + corrected, or everything on the manual track. **Group by → Activity class** repeats the comparison inside the activities of each label (Walking straight, Stair up, Ramp down, ...), so method accuracy can be compared per activity; results export to CSV with an `activity` column.

**Review stats…** quantifies how much the suggestions needed fixing. Every accepted event stores the detection it came from (`origin_event`, `origin_side`, `origin_toa_s` in `gait_events`), and every review action (accept, reject, restore, move, foot or type change, delete, hand-made add) is logged with its wall-clock time in the `review_log` dataset of `gait_events.hdf5`. Per layer and event type the dialog counts accepted (unchanged), corrected (moved, other foot or other type), rejected (deleting an accepted event counts as rejecting it), matched by a hand-made event, pending and missed (hand-made events with no suggestion nearby), with the correction rate = (corrected + rejected) / reviewed and the shift of moved events (corrected − suggested). **Export CSV…** writes the summary, one row per suggestion (`_suggestions.csv`) and the review log (`_log.csv`). Events accepted before origins were stored are linked to the nearest detection of their layer (same foot and type, within 0.5 s) when the file is loaded.

gaitmap is optional. It pins `numpy<2.1` and `pandas<2.4`:

```bash
uv sync --extra gaitmap        # gaitmap (MIT): ZUPT and Herzer methods
uv sync --extra gaitmap-mad    # also gaitmap_mad (AGPL-3.0): Barth DTW strides and Rampp events
uv sync --extra tvs-tcn        # TVS TCN deep learning events: torch, gaitmap, gaitmap_mad
```

`gaitmap_mad` is licensed AGPL-3.0; distributing PysioViz bundled with it requires an AGPL-compatible license.

The TVS TCN weights (`final_model_aligned.pt`) are not part of the repository: they were trained on Mobilise-D TVS data, whose data-use terms apply. The method looks for them in `$PYSIOVIZ_TVS_TCN_MODEL`, `<session>/gait_models/` and `models/INDIP TCN/`, or select the file in the method's settings. `gait_methods/tvs_tcn_core.py` is an unchanged copy of the inference package's `tvs_tcn.py`, so preprocessing matches training. On P20, against manual video annotation (±250 ms): F1 0.94 for IC and TC, bias +9 to +20 ms, MAE 33–36 ms.

#### Trained gait event CNN
**Train new model** (shown with the Gait CNN method in the Auto Annotation pane, or `scripts/train_gait_cnn.py`) trains a tiny 1D CNN (about 20k parameters, ensemble of 5) on a session's manual annotations: per foot it sees all seven Xsens IMUs (accelerometer and gyroscope of both feet, shanks and thighs and the pelvis, each in its segment frame and mirrored so one model serves both feet) plus both hip angles at 60 Hz (`--features basic`: only the foot IMU, shank gyroscope and hip flexion) and outputs IC / TC probabilities whose peaks are the events. Activities are grouped into task executions; for tasks annotated in more than one execution, `--leave-out second` (default) holds the later executions out as a test set and reports accuracy against the manual events, next to the foot-pelvis distance and Herzer methods. `--leave-out none` trains on all annotated executions. The model is exported to `<session>/gait_models/*.npz` and runs in the **Gait CNN (trained model)** method with numpy only; the newest model is used unless another is selected, and the pane shows which model and how many events it was trained on. Retrain after adding annotations: running detection alone reuses the existing model. The pane's button trains on all annotated executions (`--leave-out none`) after saving the annotations.

```bash
uv sync --extra cnn-train      # PyTorch, only needed for training
uv run python scripts/train_gait_cnn.py --session <session dir> --leave-out none
```

The detection methods time Xsens samples by the MVN sampling clock (plus a constant offset) instead of their arrival time: Xsens arrival latency can grow during a recording (about 50 ms over 11 minutes in one session), which would make Xsens-based events drift late relative to the videos.

### FFmpeg
To process video files, you will have to install [FFmpeg](https://ffmpeg.org/).

#### Windows
1. Download the full build with shared libraries from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-full-shared.7z).
1. Unpack the archive into the desired folder, like `C:\Program Files\ffmpeg`.
1. Add path to the FFmpeg binaries to the `Path` environment variable manually, or via CMD. 
   ```powershell
   SETX PATH "%PATH%;C:\Program Files\ffmpeg\bin;C:\Program Files\ffmpeg" /M
   ```
1. Open a new terminal window and check that FFmpeg can be correctly found by the system `where ffmpeg`.

#### Linux
1. Install with the package manager `sudo apt-get install ffmpeg`.
1. Check that ffmpeg is on path `which ffmpeg`.

# License
This sourcecode is licensed under the MIT license - see the [LICENSE](https://github.com/maximyudayev/hermes/blob/main/LICENSE) file for details.

The project's logo is distributed under the CC BY-NC-ND 4.0 license  - see the [LOGO-LICENSE](https://github.com/maximyudayev/hermes/blob/main/LOGO_LICENSE.md).

# Citation
When using any component of this project in your research, project, or product, please cite the following and notify us so we can update the index of success stories enabled by [HERMES](https://github.com/maximyudayev/hermes).

<a href="https://arxiv.org/abs/2601.12610" style="display:inline-block;">
  <img src="http://img.shields.io/badge/paper-arxiv-B31B1B.svg" height="20" >
</a>

```bibtex
@preprint{yudayev2026hermes,
   title={HERMES: A Unified Open-Source Framework for Realtime Multimodal Physiological Sensing, Edge AI, and Intervention in Closed-Loop Smart Healthcare Applications}, 
   author={Yudayev, Maxim and Carlon, Juha and Lamsal, Diwas and Stefanova, Vayalet and Filtjens, Benjamin},
   year={2026},
   eprint={2601.12610},
   archivePrefix={arXiv},
   primaryClass={eess.SY},
   doi={10.48550/arXiv.2601.12610}, 
}
```

# Acknowledgement
The tool was developed by [Maxim Yudayev](https://www.linkedin.com/in/maxim-yudayev) and [Diwas Lamsal](https://www.linkedin.com/in/diwaslamsal123), while at the [e-Media Research Lab](https://iiw.kuleuven.be/onderzoek/emedia), Department of Electrical Engineering, KU Leuven.

The development was funded, in part, by the [AidWear](https://iiw.kuleuven.be/onderzoek/emedia/projects/AidWear) project funded by the Federal Public Service for Policy and Support, 
the [AID-FOG](https://iiw.kuleuven.be/onderzoek/emedia/projects/aid-fog) project by the Michael J. Fox Foundation for Parkinson’s Research under Grant No.: MJFF-024628,
the strategic basic research project [RevalExo](https://iiw.kuleuven.be/onderzoek/emedia/projects/revalexo) (S001024N) funded by the Research Foundation Flanders, 
and the Flemish Government under the [Flanders AI Research Program](https://www.flandersairesearch.be/en) (FAIR).

Special thanks for the support to [prof. Benjamin Filtjens](https://www.tudelft.nl/en/staff/b.filtjens/) (TU Delft) and [prof. Bart Vanrumste](https://linkedin.com/in/bart-vanrumste-1071744) (KU Leuven).
