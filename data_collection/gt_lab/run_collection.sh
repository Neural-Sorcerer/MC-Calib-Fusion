#!/bin/bash
# run_collection.sh - collect synchronized images of all cameras of the GT-LAB rig: for the calibration, the TVs and
#                     wall markers, and the health check
#
# WHAT IT DOES
#   1. checks that PTP runs (server -> TI board, cards, Helios)
#   2. makes sure the trigger pulse of the TI board runs at the rate the cards expect
#   3. puts the RGB frames of the OMS cameras on the pulse
#   4. starts collect_synced_images.py: sync check of every camera, live grid, Space = save one synchronized shot
#   It stops at the first step that fails, so no shot is taken with unsynchronized cameras.
#
# NEEDS
#   - both cards initialised in trigger mode 3 (pcie_init_card_all.sh)
#   - a desktop session (DISPLAY) for the window (not with view=web); no other program using the cameras
#   Start it WITHOUT sudo: it asks for the password itself where root is needed, and the images belong to you.
#
# HOW TO RUN
#   ./run_collection.sh [skip=LIST] [out=PATH] [view=window|web] [tile=WxH]
#   Space = shot; finish with q / Esc in the window, or Ctrl+C here with view=web
#
# EXAMPLES
#   ./run_collection.sh                             # all cameras -> data/<date>_<time>/images/ of the repository
#   ./run_collection.sh skip=8                      # without video8
#   ./run_collection.sh skip=8,262300134            # without video8 and one Helios
#   ./run_collection.sh view=web                    # over ssh: the grid in the browser of your laptop, see DETAILS
#   ./run_collection.sh out=PATH                    # save to this folder; an existing session is continued
#
# PARAMETERS
#   skip=LIST   cameras to leave out on purpose: video numbers and / or Helios serials, comma separated
#   out=PATH    session folder (default data/<date>_<time>/images of the repository), relative to where you start it
#   view=web    show the grid as a web page instead of a window on this PC
#   tile=WxH    size of one tile (default 640x480, web 320x240; smaller = faster over a slow connection)
#
# OUTPUT  see collect_synced_images.py (cam_<N>/00000.png, tof_<serial>/00000.png + _xyz.npy, timestamps.csv)
#
# DETAILS
#   Over ssh: 1. on the laptop:  ssh -L 8090:127.0.0.1:8090 dx-gtlab@<this PC>
#             2. in that ssh:    tmux new -s calib      (survives a lost connection; back in: tmux attach -t calib)
#             3. in tmux:        ./run_collection.sh view=web
#             4. on the laptop:  open http://127.0.0.1:8090

# ---------------------------------------------------------------- settings ---
bash_dir=/home/dx-gtlab/CoaxCapture-CCG3/Driver/bash     # capture-card scripts (PTP, trigger, init)
python=/home/dx-gtlab/miniconda3/bin/python              # has arena_api and OpenCV with a window
tmux_name=extrinsics_trigger                             # background terminal of ti_trigger.py, if started here
# ------------------------------------------------------------------------------

here=$(cd "$(dirname "$0")" && pwd)
fail() { echo "🔴 $*"; exit 1; }

# --- 1. Arguments and simple checks ---

[[ $EUID -ne 0 ]] || fail "start it without sudo (it asks for the password itself)"
[[ -n $DISPLAY || " $* " == *" view=web "* ]] || fail "no DISPLAY for the window: over ssh use view=web"

# The python program checks the arguments too; here only skip= is needed (OMS cameras that are left out), and a
# relative out= is made absolute because the script changes its folder below.
skip=""; args=()
for a in "$@"; do
    case $a in
        skip=*) skip=${a#skip=} ;;
        out=*)  a="out=$(realpath -m "${a#out=}")" ;;
        view=*|tile=*) ;;
        *) awk '/^# OUTPUT/ {exit} /^# HOW TO RUN/ {p = 1} p' "$0"; fail "unknown argument '$a'" ;;
    esac
    args+=("$a")
done
cd "$bash_dir" || exit 1

# Both cards must wait for the external pulse (mode 3) at the same rate.
cfg() { awk -v k="$1" '$1==k {gsub(/"/, "", $2); print $2}' pcie_init_card0.sh pcie_init_card1.sh | sort -u; }
[[ $(cfg card_trigger_signal_mode) == 3 ]] || fail "card_trigger_signal_mode must be 3 in both pcie_init_card*.sh"
rate=$(cfg card_external_signal_input_fps)
[[ $rate =~ ^[0-9]+$ ]] || fail "the cards expect different pulse rates: $(echo $rate)"

# Nobody else may read the cameras.
users=$(fuser /dev/video{0..15} 2>/dev/null | xargs -n1 2>/dev/null | sort -u)
[[ -z $users ]] || fail "the cameras are in use by: $(ps -o pid=,args= -p $(echo $users | tr ' ' ,) | cut -c1-120)"

# --- 2. PTP ---

echo "=== 1/4 PTP (needs the sudo password)"
sudo -v || fail "no root rights: PTP cannot be checked"
sudo -E ./ptp/ti_ptp.sh check || fail "PTP is not ready (see above)"

# --- 3. Trigger pulse ---

# ti_trigger.py logs every pulse into a csv, which step 3/4 needs. If it does not run yet, start it in a background
# terminal (tmux) and close it again at the end. The pulse itself comes from the board and keeps running.
echo "=== 2/4 trigger pulse, $rate Hz"
started=0
stop_logger() { (( started )) && tmux send-keys -t $tmux_name q 2>/dev/null; }
trap stop_logger EXIT
if ! pgrep -f '^[^ ]*python[^ ]* [^ ]*ptp/ti_trigger\.py' >/dev/null; then
    tmux new-session -d -s $tmux_name "./ptp/ti_trigger.py --hz $rate" || fail "cannot start ti_trigger.py in tmux"
    started=1
fi

# measured_hz: pulse rate from the last 30 pulses of the newest csv; empty if its last pulse is older than 3 s.
measured_hz() {
    local csv
    csv=$(ls -t recordings/*_ti_pulses.csv 2>/dev/null | head -1)
    [[ -n $csv ]] || return
    tail -n 30 "$csv" | awk -F, -v now="$(date +%s)" '
        $2 > 1e18 {n++; if (!a) a = $2; b = $2}
        END {if (n >= 10 && now - b / 1e9 < 3) printf "%.2f", (n - 1) / ((b - a) / 1e9)}'
}
# wait_pulse <seconds>: wait until the measured rate is the wanted one (within 1 %), result in $hz.
wait_pulse() {
    for ((t = 0; t < $1; t++)); do
        hz=$(measured_hz)
        awk -v h="${hz:-0}" -v r="$rate" 'BEGIN {exit !(h > r * 0.99 && h < r * 1.01)}' && return 0
        sleep 1
    done
    return 1
}

# No pulse yet: start it, but only with our own ti_trigger.py ("s" = start). A pulse with another rate is left
# alone, because the board is shared.
if ! wait_pulse 15; then
    [[ -z $hz ]] || fail "the pulse runs at $hz Hz, the cards expect $rate Hz: set one of them"
    (( started )) || fail "ti_trigger.py is open, but there is no pulse: press s in its terminal"
    echo "no pulse: starting it"
    tmux send-keys -t $tmux_name s
    wait_pulse 15 || fail "no pulse from the board (look at: tmux attach -t $tmux_name)"
fi
echo "🟢 pulse runs at $hz Hz"

# --- 4. OMS: RGB on the pulse ---

# An OMS sends RGB and IR alternately, two FSYNCs per pulse. After a card init RGB may sit on the wrong one.
echo "=== 3/4 OMS cameras: RGB on the pulse"
oms=()
for n in 0 1 2; do [[ ",$skip," == *",$n,"* ]] || oms+=(/dev/video$n); done
if (( ${#oms[@]} )); then
    sudo -E ./capture/align_rgbir_phase.py "${oms[@]}" || fail "an OMS camera is not in step with the pulse"
fi

# --- 5. Collection ---

echo "=== 4/4 cameras"
cd "$here" || exit 1
"$python" ./collect_synced_images.py "${args[@]}"
