"""Floating push-to-talk window using native macOS AppKit."""
import asyncio
import threading

import objc
from AppKit import (
    NSApplication,
    NSBackingStoreBuffered,
    NSButton,
    NSCenterTextAlignment,
    NSColor,
    NSFont,
    NSMakeRect,
    NSPanel,
    NSFloatingWindowLevel,
    NSTextField,
)
from Foundation import NSObject
from PyObjCTools.AppHelper import callAfter

# Window style mask constants
_TITLED = 1 << 0
_CLOSABLE = 1 << 1
_UTILITY = 1 << 4
_NONACTIVATING = 1 << 7
_HUD = 1 << 13

# Module-level storage (PyObjC objects don't support arbitrary Python attrs)
_press_cb = None
_release_cb = None
_prevent_gc = []  # prevent delegate/panel/button from being collected


class _HoldButton(NSButton):
    """NSButton subclass that fires callbacks on mouse press and release."""

    def mouseDown_(self, event):
        if _press_cb:
            _press_cb()
        self.highlight_(True)

    def mouseUp_(self, event):
        if _release_cb:
            _release_cb()
        self.highlight_(False)


class _PanelDelegate(NSObject):
    """Terminates the app when the panel is closed."""

    def windowWillClose_(self, notification):
        NSApplication.sharedApplication().terminate_(None)


def _build_panel(loop, press_event, release_event):
    """Build the floating panel. Must be called on the main thread.

    Returns an update_status(text) callable that is thread-safe.
    """
    global _press_cb, _release_cb

    style = _TITLED | _CLOSABLE | _UTILITY | _NONACTIVATING | _HUD
    panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        NSMakeRect(100, 600, 260, 120),
        style,
        NSBackingStoreBuffered,
        False,
    )
    panel.setTitle_("Co-Host")
    panel.setLevel_(NSFloatingWindowLevel)
    panel.setFloatingPanel_(True)
    panel.setBecomesKeyOnlyIfNeeded_(True)

    delegate = _PanelDelegate.alloc().init()
    panel.setDelegate_(delegate)

    content = panel.contentView()

    # Status label
    label = NSTextField.alloc().initWithFrame_(NSMakeRect(10, 70, 240, 30))
    label.setStringValue_("Hold to talk")
    label.setEditable_(False)
    label.setBezeled_(False)
    label.setDrawsBackground_(False)
    label.setAlignment_(NSCenterTextAlignment)
    label.setFont_(NSFont.systemFontOfSize_(14))
    label.setTextColor_(NSColor.whiteColor())
    content.addSubview_(label)

    # Hold-to-talk button
    button = _HoldButton.alloc().initWithFrame_(NSMakeRect(30, 15, 200, 45))
    button.setTitle_("Hold to Talk")
    button.setBezelStyle_(1)  # Rounded
    button.setFont_(NSFont.systemFontOfSize_(16))
    content.addSubview_(button)

    # Wire callbacks via module-level globals
    _press_cb = lambda: loop.call_soon_threadsafe(press_event.set)
    _release_cb = lambda: loop.call_soon_threadsafe(release_event.set)

    # Prevent GC of ObjC objects
    _prevent_gc.extend([panel, delegate, button, label])

    panel.orderFrontRegardless()

    def update_status(text):
        """Thread-safe status updater."""
        callAfter(label.setStringValue_, text)

    return update_status


def run_gui(session_coro_factory):
    """Run NSApplication on main thread, asyncio session on background thread.

    session_coro_factory(press_event, release_event, update_status) -> coroutine
    """
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(1)  # Accessory — no dock icon

    loop = asyncio.new_event_loop()
    press_event = asyncio.Event()
    release_event = asyncio.Event()

    update_status = _build_panel(loop, press_event, release_event)

    def _bg():
        asyncio.set_event_loop(loop)
        coro = session_coro_factory(press_event, release_event, update_status)
        try:
            loop.run_until_complete(coro)
        except KeyboardInterrupt:
            pass
        finally:
            loop.close()
            callAfter(app.terminate_, None)

    threading.Thread(target=_bg, daemon=True).start()
    app.run()
