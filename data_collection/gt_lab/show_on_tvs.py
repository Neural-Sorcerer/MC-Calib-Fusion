#!/usr/bin/python3
"""
Show On TVs
===========

Shows the images of `create-patterns` full screen on all TVs of the GT-LAB, one image pixel on one TV pixel.
Start it on the GT-LAB server (also over ssh). The TVs of the server and of the laptop are listed in TVS.

HOW TO RUN  (from the root of the repository)
  ./data_collection/gt_lab/show_on_tvs.py show                      # ChArUco, then change the pattern with the keys
  ./data_collection/gt_lab/show_on_tvs.py show apriltag             # start with another pattern
  ./data_collection/gt_lab/show_on_tvs.py close                     # close all windows, put the old settings back

KEYS  (in the terminal, while `show` runs)
  1 charuco   2 checkerboard   3 apriltag   t test frame   q close everything

PARAMETERS
  --squares NxM   which boards to show (default 16x9)
  --dir PATH      folder of `create-patterns` (default tv_patterns)

DETAILS
  0. The screens must be unlocked: the lock screen would cover the images. The script never unlocks them itself.
  1. Every computer runs its own viewer. It keeps running when the terminal or ssh is closed, until `close`.
  2. The viewer remembers the resolution, scale and position of the screens, then sets the TVs to 1920x1080, 100 %.
     It uses the display API of GNOME, because xrandr loses the scale.
  3. When the windows are open, it takes a screenshot and compares it with the image. A window that is covered, scaled
     or shifted is an error, then everything is closed on all TVs.
  4. The TV itself can still enlarge the picture (overscan), no program can see it: press t and look at the TV. The red
     frame must be visible on all 4 sides.
  5. If the terminal is closed without q, the images stay on the TVs: run `close`, or `show` again.
"""
from __future__ import annotations

# === Standard Libraries ===
import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import termios
import time
import tty
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# === Third-Party Libraries ===
import cairo
import gi

gi.require_version("GdkPixbuf", "2.0")
from gi.repository import GdkPixbuf, Gio, GLib

# --- Which computer and which output drives each TV ---
SERVER = ""                             # this computer
TVS = {
    "tv_1": ("dx1", "HDMI-1-0"),        # name in ~/.ssh/config, output of `xrandr`
    "tv_2": (SERVER, "HDMI-0"),
    "tv_3": (SERVER, "DP-2"),
}
DISPLAY = ":1"                          # the desktop session, the same on both computers

WIDTH, HEIGHT, REFRESH_HZ = 1920, 1080, 60.0
REPO_DIR = Path(__file__).resolve().parents[2]
KEYS = {"1": "charuco", "2": "checkerboard", "3": "apriltag", "t": "test"}
RUN_DIR = Path(f"/run/user/{os.getuid()}/show_on_tvs")   # in memory, only for this user
STATE_FILE = RUN_DIR / "state.json"     # settings to put back. It exists only while something is shown
RESULT_FILE = RUN_DIR / "result.txt"    # answer of the viewer: "ok" or what is wrong
OPEN_TIMEOUT_S = 40
CLOSE_TIMEOUT_S = 20
CHECK_TIMEOUT_S = 12                    # the windows open with an animation


# --- 1. Settings of the desktop (GNOME, over D-Bus) ---
def call(name: str, path: str, interface: str, method: str, args: GLib.Variant | None = None) -> Any:
    """Call a method of the desktop session."""
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    reply = bus.call_sync(name, path, interface, method, args, None, Gio.DBusCallFlags.NONE, 10000, None)
    return reply.unpack()


def is_screen_locked() -> bool:
    """Check if the lock screen covers the desktop."""
    name = "org.gnome.ScreenSaver"
    return call(name, "/org/gnome/ScreenSaver", name, "GetActive")[0]


def display_config(method: str, args: GLib.Variant | None = None) -> Any:
    """Call the display settings: GetCurrentState or ApplyMonitorsConfig."""
    name = "org.gnome.Mutter.DisplayConfig"
    return call(name, "/org/gnome/Mutter/DisplayConfig", name, method, args)


def read_layout() -> list[list[Any]]:
    """Return the screens as ApplyMonitorsConfig wants them: x, y, scale, transform, primary, [[output, mode id]]."""
    _, monitors, logical, _ = display_config("GetCurrentState")
    current = {spec[0]: next((mode[0] for mode in modes if mode[6].get("is-current")), None)
               for spec, modes, _ in monitors}
    return [[x, y, scale, transform, primary, [[spec[0], current[spec[0]]] for spec in specs]]
            for x, y, scale, transform, primary, specs, _ in logical]


def apply_layout(layout: list[list[Any]]) -> None:
    """Set the screens for this session only: no "Keep these settings?" window, nothing is written to monitors.xml."""
    serial = display_config("GetCurrentState")[0]
    screens = [(x, y, scale, transform, primary, [(output, mode, {}) for output, mode in outputs])
               for x, y, scale, transform, primary, outputs in layout]
    temporary = 1
    display_config("ApplyMonitorsConfig",
                   GLib.Variant("(uua(iiduba(ssa{sv}))a{sv})", (serial, temporary, screens, {})))


def make_fhd_layout(layout: list[list[Any]], outputs: list[str]) -> list[list[Any]]:
    """
    Put the TVs to 1920x1080, scale 100 %, side by side in the same order.

    Args:
        layout: Current screens, from `read_layout`
        outputs: Outputs of the TVs

    Returns:
        The new layout. A screen that is not a TV keeps its resolution
    """
    monitors = {spec[0]: modes for spec, modes, _ in display_config("GetCurrentState")[1]}
    shown = [output for screen in layout for output, _ in screen[5]]
    missing = [output for output in outputs if output not in shown]
    if missing:
        raise RuntimeError(f"no TV on {' '.join(missing)}, is it on and connected? Active outputs: {' '.join(shown)}")

    new_layout, next_x = [], 0
    for _, _, _, transform, primary, screen_outputs in sorted(layout, key=lambda screen: screen[:2]):
        modes = []
        for output, mode_id in screen_outputs:
            mode = next(mode for mode in monitors[output] if mode[0] == mode_id)
            if output in outputs:
                fits = [m for m in monitors[output] if m[1:3] == (WIDTH, HEIGHT) and abs(m[3] - REFRESH_HZ) < 0.5]
                if not fits:
                    raise RuntimeError(f"{output} has no mode {WIDTH}x{HEIGHT} at {REFRESH_HZ:.0f} Hz")
                mode = min(fits, key=lambda m: abs(m[3] - REFRESH_HZ))
            modes.append((output, mode))
        new_layout.append([next_x, 0, 1.0, transform, primary, [[output, mode[0]] for output, mode in modes]])
        next_x += modes[0][1][1]
    return new_layout


def restore(state: dict[str, Any]) -> None:
    """Put the old settings back and forget them."""
    apply_layout(state["layout"])
    STATE_FILE.unlink()


# --- 2. Viewer: runs on the computer of the TV until `close` ---
def run_viewer(outputs: list[str]) -> None:
    """
    Show <output>.png of RUN_DIR on each output, until SIGTERM.

    Args:
        outputs: Outputs of the TVs of this computer
    """
    # --- Remember the settings before anything is changed ---
    if is_screen_locked():
        raise RuntimeError("the screen is locked, the lock screen would cover the image. Unlock it and try again")
    layout = read_layout()
    new_layout = make_fhd_layout(layout, outputs)
    state = {"pid": os.getpid(), "layout": layout}
    STATE_FILE.write_text(json.dumps(state), encoding="utf-8")

    viewer = None
    try:
        apply_layout(new_layout)
        time.sleep(2)       # GTK must start with the new resolution and scale
        viewer = Viewer(outputs)
        viewer.show_images()

        # SIGUSR1: other images are in RUN_DIR
        loop = GLib.MainLoop()
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGUSR1, viewer.show_images)
        for name in (signal.SIGTERM, signal.SIGINT):
            GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, name, loop.quit)
        loop.run()
    finally:
        if viewer is not None:
            viewer.close()
        restore(state)


class Viewer:
    """One full screen window per output. GTK is imported here: only after the resolution is set."""

    def __init__(self, outputs: list[str]) -> None:
        gi.require_version("Gdk", "3.0")
        gi.require_version("Gtk", "3.0")
        from gi.repository import Gdk, Gtk

        if not Gtk.init_check()[0]:
            raise RuntimeError(f"no access to the desktop {DISPLAY}")
        self.gdk, self.gtk = Gdk, Gtk
        self.screen = Gdk.Screen.get_default()
        self.monitor_ids = {self.screen.get_monitor_plug_name(i): i for i in range(self.screen.get_n_monitors())}
        self.images: dict[str, GdkPixbuf.Pixbuf] = {}
        self.windows = {output: self._open_window(output) for output in outputs}

    def _open_window(self, output: str) -> Any:
        """Open an empty full screen window without a mouse pointer."""
        window = self.gtk.Window(title=f"Show on TVs: {output}")
        window.set_app_paintable(True)
        window.connect("draw", self._draw, output)
        window.set_keep_above(True)
        window.fullscreen_on_monitor(self.screen, self.monitor_ids[output])
        window.show_all()
        no_pointer = self.gdk.Cursor.new_for_display(self.screen.get_display(), self.gdk.CursorType.BLANK_CURSOR)
        window.get_window().set_cursor(no_pointer)
        return window

    def _draw(self, window: Any, context: cairo.Context, output: str) -> bool:
        """Draw one image pixel on one screen pixel."""
        if output in self.images:
            context.scale(1 / window.get_scale_factor(), 1 / window.get_scale_factor())
            self.gdk.cairo_set_source_pixbuf(context, self.images[output], 0, 0)
            context.paint()
        return True

    def show_images(self) -> bool:
        """Show <output>.png of RUN_DIR and write the answer to RESULT_FILE. Returns True: wait for the next signal."""
        for output, window in self.windows.items():
            self.images[output] = GdkPixbuf.Pixbuf.new_from_file(str(RUN_DIR / f"{output}.png"))
            window.queue_draw()

        # --- Compare the screen with the images. The windows are drawn only while GTK handles its events ---
        problems = ["not drawn"]
        end = time.time() + CHECK_TIMEOUT_S
        while problems and time.time() < end:
            pause = time.time() + 0.3
            while time.time() < pause:
                while self.gtk.events_pending():
                    self.gtk.main_iteration_do(False)
                time.sleep(0.02)
            problems = [problem for problem in map(self._find_problem, self.windows) if problem]
        write_result(", ".join(problems) or "ok")
        return True

    def _find_problem(self, output: str) -> str:
        """Compare a screenshot of the output with its image, return "" if every pixel is the same."""
        root = self.screen.get_root_window()
        area, scale = self.screen.get_monitor_geometry(self.monitor_ids[output]), root.get_scale_factor()
        if (area.width * scale, area.height * scale) != (WIDTH, HEIGHT):
            return f"{output} is {area.width * scale}x{area.height * scale}"
        shot = self.gdk.pixbuf_get_from_window(root, area.x, area.y, area.width, area.height)
        if not is_same_image(shot, self.images[output]):
            return f"{output} doesn't show exactly the image (covered, scaled or shifted)"
        return ""

    def close(self) -> None:
        """Close all windows."""
        for window in self.windows.values():
            window.destroy()


def write_result(text: str) -> None:
    """Write the answer of the viewer at once, so that it is never read half-written."""
    part_file = RESULT_FILE.with_suffix(".part")
    part_file.write_text(text, encoding="utf-8")
    part_file.replace(RESULT_FILE)


def is_same_image(shot: GdkPixbuf.Pixbuf, image: GdkPixbuf.Pixbuf) -> bool:
    """Check if every pixel is the same."""
    def rows(pixbuf: GdkPixbuf.Pixbuf) -> list[bytes]:
        pixels, stride, length = pixbuf.get_pixels(), pixbuf.get_rowstride(), pixbuf.get_width() * 3
        return [pixels[y * stride:y * stride + length] for y in range(pixbuf.get_height())]

    if shot.get_has_alpha() or image.get_has_alpha():
        raise RuntimeError("images with transparency are not supported")
    return rows(shot) == rows(image)


# --- 3. Commands that run on each computer ---
def open_images(outputs: list[str]) -> None:
    """Show the images of RUN_DIR: start the viewer, or tell the running one that the images are new."""
    RESULT_FILE.unlink(missing_ok=True)
    pid = read_viewer_pid()
    if pid:
        os.kill(pid, signal.SIGUSR1)

        def is_running() -> bool:
            return is_viewer(pid)
    else:
        stop_viewer()       # after a crash
        with (RUN_DIR / "viewer.log").open("w", encoding="utf-8") as log_file:
            viewer = subprocess.Popen(
                ["/usr/bin/python3", str(RUN_DIR / "show_on_tvs.py"), "viewer", *outputs],
                stdin=subprocess.DEVNULL, stdout=log_file, stderr=log_file, start_new_session=True, cwd="/",
            )

        def is_running() -> bool:
            return viewer.poll() is None

    # --- Wait for its answer ---
    end = time.time() + OPEN_TIMEOUT_S
    while time.time() < end and not RESULT_FILE.exists() and is_running():
        time.sleep(0.1)
    if not RESULT_FILE.exists():
        log_lines = (RUN_DIR / "viewer.log").read_text(encoding="utf-8").splitlines() or [""]
        raise RuntimeError(f"no answer from the viewer. {log_lines[-1]}")
    result = RESULT_FILE.read_text(encoding="utf-8")
    if result != "ok":
        raise RuntimeError(result)


def read_viewer_pid() -> int | None:
    """Return the process number of the running viewer."""
    pid = json.loads(STATE_FILE.read_text(encoding="utf-8"))["pid"] if STATE_FILE.exists() else None
    return pid if pid and is_viewer(pid) else None


def stop_viewer() -> bool:
    """
    Close the windows and put the old settings back, also after a crash of the viewer.

    Returns:
        False if nothing was open
    """
    if not STATE_FILE.exists():
        return False
    state = json.loads(STATE_FILE.read_text(encoding="utf-8"))

    # --- The viewer puts everything back itself ---
    if is_viewer(state["pid"]):
        os.kill(state["pid"], signal.SIGTERM)
        end = time.time() + CLOSE_TIMEOUT_S
        while time.time() < end and is_viewer(state["pid"]):
            time.sleep(0.1)
        if is_viewer(state["pid"]):
            os.kill(state["pid"], signal.SIGKILL)

    # --- It crashed or hung: do it here ---
    if STATE_FILE.exists():
        restore(state)
    return True


def is_viewer(pid: int) -> bool:
    """Check that the process is our viewer and not another one that got its number."""
    try:
        return b"show_on_tvs.py\0viewer" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False


# --- 4. Commands of the user, on the server ---
def on_host(host: str, command: str, input_bytes: bytes | None = None) -> str:
    """
    Run a shell command on this computer or over ssh.

    Args:
        host: Name of the computer for ssh, SERVER for this one
        command: Shell command
        input_bytes: Input of the command

    Returns:
        Output of the command

    Raises:
        RuntimeError: If the command failed, with its output
    """
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, command]
    result = subprocess.run(ssh if host else ["bash", "-c", command], input=input_bytes or b"", capture_output=True)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).decode(errors="replace").strip())
    return result.stdout.decode().strip()


def copy_and_run(host: str, arguments: list[str], images: dict[str, Path]) -> str:
    """Copy this script and the images (output -> file) to RUN_DIR of the computer and run the script there."""
    with tempfile.TemporaryDirectory() as folder:
        shutil.copy(__file__, Path(folder) / "show_on_tvs.py")
        for output, path in images.items():
            shutil.copyfile(path, Path(folder) / f"{output}.png")
        archive = subprocess.run(["tar", "-C", folder, "-c", "."], stdout=subprocess.PIPE, check=True).stdout
    run_dir = "/run/user/$(id -u)/show_on_tvs"
    script = f"/usr/bin/python3 {run_dir}/show_on_tvs.py {shlex.join(arguments)}"
    return on_host(host, f"mkdir -p {run_dir} && tar -C {run_dir} --no-same-permissions -x && {script}", archive)


def on_all_hosts(arguments: list[str], images: dict[str, Path] | None = None) -> bool:
    """
    Run the script on all computers at the same time and print the results.

    Args:
        arguments: Command for the computers
        images: TV -> image. With images the outputs of the computer are added to the command

    Returns:
        True if it worked everywhere
    """
    def run(host: str) -> tuple[bool, str]:
        tvs = [tv for tv, (tv_host, _) in TVS.items() if tv_host == host]
        outputs = {TVS[tv][1]: images[tv] for tv in tvs} if images else {}
        label = f"{' '.join(tvs)} ({host or 'this computer'})"
        try:
            return True, f"🟢 {label}: {copy_and_run(host, [*arguments, *outputs], outputs)}"
        except RuntimeError as error:
            return False, f"🔴 {label}: {error}"

    hosts = list(dict.fromkeys(host for host, _ in TVS.values()))
    with ThreadPoolExecutor() as pool:
        results = list(pool.map(run, hosts))
    print("\n".join(text for _, text in results), flush=True)
    return all(is_ok for is_ok, _ in results)


def show(pattern: str, squares: str, folder: Path) -> None:
    """
    Show a pattern on all TVs, or close all of them if one fails.

    Args:
        pattern: Folder of the pattern, or "test" for the red frame
        squares: Size of the boards in the file names, for example 16x9
        folder: Folder of `create-patterns`

    Raises:
        FileNotFoundError: If there are no images, nothing is changed on the TVs
        SystemExit: If a TV doesn't show its image
    """
    with tempfile.TemporaryDirectory() as test_folder:
        if pattern == "test":
            images = make_test_images(Path(test_folder))
        else:
            images = find_images(folder / pattern, f"{pattern}_{squares}")
        print(f"--- {pattern}")
        is_ok = on_all_hosts(["open"], images)
    if not is_ok:
        print("Not all TVs work, closing all")
        on_all_hosts(["close"])
        raise SystemExit(1)


def change_with_keys(squares: str, folder: Path) -> None:
    """Change the pattern when a key is pressed, until q or Ctrl+C."""
    settings = termios.tcgetattr(sys.stdin)
    print("Keys: " + "   ".join(f"{key} = {pattern}" for key, pattern in KEYS.items()) + "   q = close everything")
    try:
        tty.setcbreak(sys.stdin)            # without Enter
        while (key := sys.stdin.read(1)) not in ("q", ""):
            if key in KEYS:
                try:
                    show(KEYS[key], squares, folder)
                except FileNotFoundError as error:
                    print(f"🟠 {error}")
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    if not on_all_hosts(["close"]):
        raise SystemExit(1)


def find_images(folder: Path, name: str) -> dict[str, Path]:
    """Find the image of each TV, for example tv_1_charuco_16x9_5X5_1000_board3.png."""
    images = {}
    for tv in TVS:
        found = [*folder.glob(f"{tv}_{name}.png"), *folder.glob(f"{tv}_{name}_*.png")]
        if len(found) != 1:
            raise FileNotFoundError(f"{len(found)} images {tv}_{name}*.png in {folder}, but 1 is needed. "
                                    f"Create them with `create-patterns`, see README.md")
        size = GdkPixbuf.Pixbuf.get_file_info(str(found[0]))[1:]
        if size != (WIDTH, HEIGHT):
            raise FileNotFoundError(f"{found[0]} is {size[0]}x{size[1]}, but the TVs show {WIDTH}x{HEIGHT}")
        images[tv] = found[0]
    return images


def make_test_images(folder: Path) -> dict[str, Path]:
    """Draw a red frame of 10 px on the edges of the image of each TV."""
    images = {}
    for tv in TVS:
        surface = cairo.ImageSurface(cairo.FORMAT_RGB24, WIDTH, HEIGHT)
        context = cairo.Context(surface)
        context.set_source_rgb(1, 0, 0)
        context.paint()
        context.set_source_rgb(1, 1, 1)
        context.rectangle(10, 10, WIDTH - 20, HEIGHT - 20)
        context.fill()
        context.set_source_rgb(0, 0, 0)
        for size, y, text in ((200, 500, tv), (50, 650, "The red frame must be visible on all 4 sides, equally thick"),
                              (50, 730, "If not, turn off the overscan in the picture settings of the TV")):
            context.set_font_size(size)
            context.move_to((WIDTH - context.text_extents(text).x_advance) / 2, y)
            context.show_text(text)
        images[tv] = folder / f"{tv}.png"
        surface.write_to_png(str(images[tv]))
    return images


# --- 5. Main ---
def main() -> None:
    """Run a command of the user, or a part of it on one computer."""
    parser = argparse.ArgumentParser(description="Show the images of `create-patterns` full screen on all TVs")
    commands = parser.add_subparsers(dest="command", required=True, metavar="{show,close}")
    show_parser = commands.add_parser("show", help="Show the patterns on all TVs, change them with the keys")
    show_parser.add_argument("pattern", nargs="?", choices=KEYS.values(), default="charuco", help="Default: charuco")
    show_parser.add_argument("--squares", default="16x9", help="Size of the boards. Default: 16x9")
    show_parser.add_argument("--dir", type=Path, default=REPO_DIR / "tv_patterns", help="Default: tv_patterns")
    commands.add_parser("close", help="Close all windows and put the old settings back")

    # --- Used by the script itself on each computer ---
    open_parser = commands.add_parser("open")
    viewer_parser = commands.add_parser("viewer")
    for command_parser in (open_parser, viewer_parser):
        command_parser.add_argument("outputs", nargs="+")
    args = parser.parse_args()

    if Path(__file__).resolve().parent != RUN_DIR:
        if args.command == "show":
            try:
                show(args.pattern, args.squares, args.dir)
            except FileNotFoundError as error:
                raise SystemExit(f"🔴 {error}") from error
            if sys.stdin.isatty():
                change_with_keys(args.squares, args.dir)
        elif args.command == "close" and not on_all_hosts(["close"]):
            raise SystemExit(1)
        return

    # --- On the computer of the TV: over ssh the desktop session must be named ---
    os.environ["DISPLAY"] = DISPLAY
    os.environ["XAUTHORITY"] = f"/run/user/{os.getuid()}/gdm/Xauthority"
    os.environ["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path=/run/user/{os.getuid()}/bus"
    try:
        if args.command == "viewer":
            run_viewer(args.outputs)
        elif args.command == "open":
            open_images(args.outputs)
            print("the images are full screen, checked with a screenshot")
        elif args.command == "close":
            print("closed, the old settings are back" if stop_viewer() else "nothing is open")
    except (RuntimeError, GLib.Error) as error:
        if args.command == "viewer":
            write_result(str(error))
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
