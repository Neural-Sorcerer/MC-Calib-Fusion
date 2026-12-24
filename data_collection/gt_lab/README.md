# Data collection in the GT-LAB

Saves hardware-synchronized images of all cameras in the layout that `mc-calib` reads.
One shot = one frame of every camera, all from the same trigger pulse.

**Made only for the GT-LAB rig**: its capture cards, trigger board, Helios cameras and paths on its PC.
For another rig write your own script or modify this one. Only the [output](#output) matters: one folder per camera, the same file name = the same time.

## What to capture

Run from the root of the repository, with the lights on:

| For                          | Command                                                                             | Shots                                                                     |
| ---------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| Calibration                  | `./data_collection/gt_lab/run_collection.sh out=data/my_dataset/images`             | Many, move the boards between the shots and hold them still during a shot |
| TVs and wall markers (`map`) | `./data_collection/gt_lab/run_collection.sh out=data/my_dataset/images_tvs_markers` | A few, nothing moves, the TVs show their patterns                         |
| Health check (`check`)       | `./data_collection/gt_lab/run_collection.sh`                                        | 1-3, nothing moves                                                        |

Then use the folder as `images_path` of the config, or give it to `check`. A camera left out with `skip=` has no folder: remove it from
`camera_names` and from the `..._per_camera` lists of the calibration config. `map` and `check` need no change.

## Options

```bash
./run_collection.sh                      # all cameras, new session in data/<YYYY-MM-DD_HH-MM-SS>/images
./run_collection.sh skip=8,262300134     # without video8 and one Helios
./run_collection.sh out=PATH             # save to this folder. If it has a session, the new shots are added to it
./run_collection.sh view=web             # over ssh: grid at http://127.0.0.1:8090 (ssh -L 8090:127.0.0.1:8090)
```

- Start without `sudo`; both capture cards must already be initialised in trigger mode 3.
- `Space` = shot. `q` / `Esc` = finish (with `view=web`: `Ctrl+C` in the terminal).

## Show the patterns on the TVs

`show_on_tvs.py` shows the images of `create-patterns` full screen on all three TVs at once. Start it on the server, also over ssh:

```bash
./data_collection/gt_lab/show_on_tvs.py show       # starts with ChArUco
./data_collection/gt_lab/show_on_tvs.py close      # closes everything, also from another terminal
```

While `show` runs, change the pattern in its terminal:

| Key             | On the TVs                                                                                                      |
| --------------- | --------------------------------------------------------------------------------------------------------------- |
| `1` / `2` / `3` | ChArUco / checkerboard / AprilTag                                                                               |
| `t`             | Test frame: the red line must be visible on all 4 sides, else the TV cuts the image. Turn off its overscan then |
| `q`             | Closes everything                                                                                               |

- TV-1 is on the laptop `dx1` (over ssh), TV-2 and TV-3 are on the server. Both desktops must be **unlocked**.
- All TVs are set to 1920x1080 at 100 % scale. At the end the old resolution, scale and position come back.
- 🟢 means that a screenshot was compared with the image and every pixel is the same. If one TV fails, all are closed.
- Start `run_collection.sh` in a second terminal. If the first one is lost, the images stay until `close`.
- `map` looks for the pattern in `tv_pattern` of its config: it must be the one that was on the TVs.

## How it works

`run_collection.sh` stops at the first step that fails:

1. PTP: all clocks are synchronized.
2. Trigger: the TI board sends pulses at the rate the cards expect.
3. OMS: the RGB frames are on the pulse.
4. Starts `collect_synced_images.py`.

`collect_synced_images.py`:

1. Checks that every camera follows the pulse.
2. Shows the live grid. Red frame = camera not synchronized.
3. On `Space`, saves the first pulse after the key press that every camera has caught.
   No such pulse within 2 s: nothing is saved, the missing cameras are named.
4. At the end, restores the Helios settings.

## Output

```text
data/<YYYY-MM-DD_HH-MM-SS>/images/    or the folder from out=
├── cam_<N>/00000.png             camera /dev/video<N>, 8-bit BGR
├── tof_<serial>/00000.png        Helios intensity, 8-bit grey
├── tof_<serial>/00000_xyz.npy    Helios x, y, z in mm, float32, 480x640x3 (no depth: z = 10000)
├── timestamps.csv                one row per camera per shot
├── cameras.csv                   one row per camera
└── helios_settings_before.json   Helios settings before the session
```

The same number (`00000`) in every folder = the same shot.
No `timestamps.csv` = no shot was saved in this session.

### timestamps.csv

| Column      | Unit         | Meaning                                                                              |
| ----------- | ------------ | ------------------------------------------------------------------------------------ |
| `frame`     | -            | shot number                                                                          |
| `camera`    | -            | camera folder                                                                        |
| `file`      | -            | image path inside the session                                                        |
| `pulse_ts`  | s, Unix time | trigger pulse time, calculated from this camera: `cam_ts - pulse_to_stamp_ms / 1000` |
| `cam_ts`    | s, Unix time | timestamp of the frame, as delivered by the camera or capture card                   |
| `offset_us` | µs           | `pulse_ts` of this camera minus the earliest `pulse_ts` of the shot                  |
| `spread_us` | µs           | latest minus earliest `pulse_ts` of the shot; same value in all its rows             |

- Compare cameras by `pulse_ts`, not by `cam_ts`: `cam_ts` differs by the fixed delay of each camera type.
- `spread_us` is the sync quality of the shot. Normal: below 100. Above 1000 the shot is not saved.

### cameras.csv

| Column              | Unit | Meaning                                        |
| ------------------- | ---- | ---------------------------------------------- |
| `camera`            | -    | camera folder                                  |
| `type`              | -    | OMS, SN2, SH3, SG5, DMS or Helios              |
| `width`, `height`   | px   | image size                                     |
| `pulse_to_stamp_ms` | ms   | fixed delay from the trigger pulse to `cam_ts` |

Source of `pulse_to_stamp_ms`: `pcie_init_card<N>.sh` for card cameras, measured at the start for DMS, 0 for Helios
(its timestamp is the pulse time).

### Example

`cam_0` (OMS): `cam_ts` = ...519.928218, `pulse_to_stamp_ms` = 27.450
→ `pulse_ts` = 519.928218 - 0.027450 = ...519.900768.
Earliest `pulse_ts` of the shot = ...519.900764 → `offset_us` = 4.
