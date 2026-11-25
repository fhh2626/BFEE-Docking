# SPDX-License-Identifier: GPL-3.0-or-later
"""Launch external PyMOL previews and keep their inputs until the viewer exits."""

import os
from pathlib import Path
import shutil
import subprocess
import sys


def launch_pymol(command, preview):
    """Return the supervisor process, which now owns this preview directory."""
    executable = shutil.which(command[0])
    if executable is None:
        raise FileNotFoundError("PyMOL executable not found. Please ensure PyMOL is installed and in your PATH.")
    # Startup scripts run before positional inputs and may change cwd. Save that
    # directory, load fixed basenames relative to our snapshot, then restore it
    # so an interactive 'save' never defaults to a directory we later delete.
    env = os.environ.copy()
    if command[0] == 'pymol':
        env['BFEE_PYMOL_PREVIEW'] = str(Path(preview).resolve())
        enter = "/import os; _bfee_saved_cwd = os.getcwd(); os.chdir(os.environ['BFEE_PYMOL_PREVIEW'])"
        leave = '/os.chdir(_bfee_saved_cwd)'
        command = [command[0], '-d', enter, *command[1:], '-d', leave]
    # The supervisor, unlike a GUI thread, can wait and clean up after BFEE exits.
    independent = ({'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt'
                   else {'start_new_session': True})
    return subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), str(Path(preview).resolve()),
         str(Path(executable).absolute()), *command[1:]],
        stdin=subprocess.DEVNULL, env=env, **independent,
    )


def watch_pymol(process, owner, show_error):
    """Display async failures while the owning GUI widget is still alive."""
    from PySide6.QtCore import QTimer

    timer = QTimer(owner)

    def check_exit():
        status = process.poll()
        if status is None:
            return
        timer.stop()
        timer.deleteLater()
        if status:
            show_error('Error', 'Could not start PyMOL. See the viewer console for details.')

    timer.timeout.connect(check_exit)
    timer.start(200)


def _supervise(preview, command):
    try:
        status = subprocess.call(command, stdin=subprocess.DEVNULL)
        if status:
            code = f'0x{status & 0xffffffff:08X}' if os.name == 'nt' else str(status)
            print(f'PyMOL exited with status {code}.', file=sys.stderr)
            # The viewer did start; its eventual shutdown status is diagnostic only.
        return 0
    except OSError as exc:
        print(f'Could not start PyMOL: {exc}', file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(preview, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(_supervise(sys.argv[1], sys.argv[2:]))
