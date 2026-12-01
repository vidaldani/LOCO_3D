"""Helpers to keep windows and dialogs usable on small (laptop) screens."""
from PyQt5.QtWidgets import QApplication, QWidget


def available_geometry(widget: QWidget):
    """Available geometry of the screen the widget (or its parent) is on."""
    screen = None
    ref = widget.parentWidget() or widget
    try:
        wh = ref.window().windowHandle()
        if wh is not None:
            screen = wh.screen()
    except Exception:
        pass
    if screen is None:
        screen = QApplication.screenAt(ref.mapToGlobal(ref.rect().center())) \
            or QApplication.primaryScreen()
    return screen.availableGeometry() if screen is not None else None


def fit_to_screen(widget: QWidget, pref_w: int, pref_h: int,
                  min_w: int = 0, min_h: int = 0, margin: float = 0.92):
    """Resize widget to pref_w x pref_h, shrunk to fit the available screen
    (leaving room for the title bar), lower its minimum size so it can always
    fit, and center it on that screen."""
    avail = available_geometry(widget)
    if avail is None:
        widget.resize(pref_w, pref_h)
        if min_w or min_h:
            widget.setMinimumSize(min_w, min_h)
        return
    max_w = int(avail.width() * 0.97)
    max_h = int(avail.height() * margin)
    if min_w or min_h:
        widget.setMinimumSize(min(min_w, max_w), min(min_h, max_h))
    w, h = min(pref_w, max_w), min(pref_h, max_h)
    widget.resize(w, h)
    widget.move(avail.x() + (avail.width() - w) // 2,
                avail.y() + (avail.height() - h) // 2)
