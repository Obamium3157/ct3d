"""Check worker shutdown in a fresh 3D Slicer process."""

import traceback
from threading import Event

import slicer


def run() -> None:
    slicer.util.selectModule("CT3DPlanner")
    widget = slicer.modules.ct3dplanner.widgetRepresentation().self()
    started = Event()

    def finish_on_shutdown() -> bool:
        started.set()
        return widget._job_cancel.wait(10)

    active = widget._import_executor.submit(finish_on_shutdown)
    assert started.wait(5)
    widget._import = active
    queued = widget._import_executor.submit(lambda: None)
    widget.cleanup()
    assert active.done() and active.result()
    # A worker may take the next item as soon as the active job returns.
    assert queued.done()
    widget.cleanup()


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)
