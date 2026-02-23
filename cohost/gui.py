"""Floating push-to-talk window using native macOS AppKit."""
import asyncio
import threading

import objc
from AppKit import (
    NSApplication,
    NSBackingStoreBuffered,
    NSBezierPath,
    NSButton,
    NSColor,
    NSFont,
    NSMakeRect,
    NSPanel,
    NSFloatingWindowLevel,
    NSPopUpButton,
    NSTextField,
    NSView,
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
_stop_cb = None
_recording = False
_talk_button = None
_rec_dot = None  # recording indicator view
_status_label = None
_prevent_gc = []


_dot_color = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.4, 0.4, 0.4, 1.0)
_level_value = 0.0
_level_bar = None
_selected_device = None  # sounddevice device index (None = system default)
_device_indices = []  # maps popup menu index → sounddevice device index


class _RecDot(NSView):
    """A small colored circle indicator."""

    def drawRect_(self, rect):
        _dot_color.setFill()
        path = NSBezierPath.bezierPathWithOvalInRect_(self.bounds())
        path.fill()

    def setDotColor_(self, color):
        global _dot_color
        _dot_color = color
        self.setNeedsDisplay_(True)


class _LevelBar(NSView):
    """Audio level meter bar."""

    def drawRect_(self, rect):
        bounds = self.bounds()
        # Background
        NSColor.colorWithCalibratedRed_green_blue_alpha_(0.2, 0.2, 0.2, 0.8).setFill()
        NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(bounds, 3, 3).fill()
        # Filled portion based on level
        if _level_value > 0.01:
            fill_width = bounds.size.width * _level_value
            fill_rect = NSMakeRect(bounds.origin.x, bounds.origin.y, fill_width, bounds.size.height)
            if _level_value > 0.8:
                NSColor.redColor().setFill()
            elif _level_value > 0.5:
                NSColor.orangeColor().setFill()
            else:
                NSColor.greenColor().setFill()
            NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(fill_rect, 3, 3).fill()


class _TalkButton(NSButton):
    """NSButton subclass that toggles recording on each click."""

    def mouseDown_(self, event):
        global _recording
        if not _recording:
            _recording = True
            if _press_cb:
                _press_cb()
            self.setTitle_("\u23F9  Stop")
            if _rec_dot:
                _rec_dot.setDotColor_(NSColor.redColor())
            if _status_label:
                _status_label.setTextColor_(NSColor.redColor())
                _status_label.setStringValue_("\u25CF  Recording")
        else:
            _recording = False
            if _release_cb:
                _release_cb()
            self.setTitle_("\U0001F3A4  Talk")
            if _rec_dot:
                _rec_dot.setDotColor_(NSColor.colorWithCalibratedRed_green_blue_alpha_(0.4, 0.4, 0.4, 1.0))
            if _status_label:
                _status_label.setTextColor_(NSColor.whiteColor())
        self.highlight_(True)

    def mouseUp_(self, event):
        self.highlight_(False)


class _StopButton(NSButton):
    """NSButton that fires the stop callback on click."""

    def mouseDown_(self, event):
        if _stop_cb:
            _stop_cb()
        self.highlight_(True)

    def mouseUp_(self, event):
        self.highlight_(False)


class _PanelDelegate(NSObject):
    """Terminates the app when the panel is closed. Also handles mic selection."""

    def windowWillClose_(self, notification):
        NSApplication.sharedApplication().terminate_(None)

    @objc.typedSelector(b"v@:@")
    def micChanged_(self, sender):
        global _selected_device
        idx = sender.indexOfSelectedItem()
        if 0 <= idx < len(_device_indices):
            _selected_device = _device_indices[idx]


def _build_panel(loop, press_event, release_event, stop_event, initial_device=None):
    """Build the floating panel. Must be called on the main thread.

    Returns (update_status, update_level, get_device) callables.
    """
    global _press_cb, _release_cb, _stop_cb, _talk_button, _rec_dot, _status_label
    global _level_bar, _selected_device, _device_indices

    _selected_device = initial_device

    import sounddevice as sd
    devices = sd.query_devices()
    default_input = sd.default.device[0]

    # Build list of input devices
    _device_indices = []
    device_names = []
    preselect = 0
    for i, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            name = dev["name"]
            if i == default_input:
                name += " (default)"
            if initial_device is not None and i == initial_device:
                preselect = len(_device_indices)
            elif initial_device is None and i == default_input:
                preselect = len(_device_indices)
            _device_indices.append(i)
            device_names.append(name)

    style = _TITLED | _CLOSABLE | _UTILITY | _NONACTIVATING | _HUD
    panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        NSMakeRect(100, 600, 300, 195),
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

    # Mic selector dropdown
    mic_label = NSTextField.alloc().initWithFrame_(NSMakeRect(12, 155, 30, 20))
    mic_label.setStringValue_("Mic:")
    mic_label.setEditable_(False)
    mic_label.setBezeled_(False)
    mic_label.setDrawsBackground_(False)
    mic_label.setFont_(NSFont.systemFontOfSize_(11))
    mic_label.setTextColor_(NSColor.lightGrayColor())
    content.addSubview_(mic_label)

    mic_popup = NSPopUpButton.alloc().initWithFrame_pullsDown_(
        NSMakeRect(42, 152, 246, 24), False,
    )
    mic_popup.setFont_(NSFont.systemFontOfSize_(11))
    for name in device_names:
        mic_popup.addItemWithTitle_(name)
    mic_popup.selectItemAtIndex_(preselect)
    mic_popup.setTarget_(delegate)
    mic_popup.setAction_(objc.selector(delegate.micChanged_, signature=b"v@:@"))
    content.addSubview_(mic_popup)

    # Recording indicator dot
    dot = _RecDot.alloc().initWithFrame_(NSMakeRect(12, 132, 12, 12))
    content.addSubview_(dot)

    # Status label (next to the dot)
    label = NSTextField.alloc().initWithFrame_(NSMakeRect(30, 125, 260, 25))
    label.setStringValue_("Ready")
    label.setEditable_(False)
    label.setBezeled_(False)
    label.setDrawsBackground_(False)
    label.setFont_(NSFont.boldSystemFontOfSize_(14))
    label.setTextColor_(NSColor.whiteColor())
    content.addSubview_(label)

    # Audio level bar
    level_bar = _LevelBar.alloc().initWithFrame_(NSMakeRect(12, 97, 276, 10))
    level_bar.setHidden_(True)
    content.addSubview_(level_bar)

    # Talk toggle button
    button = _TalkButton.alloc().initWithFrame_(NSMakeRect(10, 15, 180, 55))
    button.setTitle_("\U0001F3A4  Talk")
    button.setBezelStyle_(1)  # Rounded
    button.setFont_(NSFont.systemFontOfSize_(16))
    content.addSubview_(button)

    # Stop playback button
    stop_btn = _StopButton.alloc().initWithFrame_(NSMakeRect(200, 15, 90, 55))
    stop_btn.setTitle_("\u23F8  Stop")
    stop_btn.setBezelStyle_(1)
    stop_btn.setFont_(NSFont.systemFontOfSize_(14))
    content.addSubview_(stop_btn)

    # Wire callbacks via module-level globals
    _press_cb = lambda: loop.call_soon_threadsafe(press_event.set)
    _release_cb = lambda: loop.call_soon_threadsafe(release_event.set)
    _stop_cb = lambda: loop.call_soon_threadsafe(stop_event.set)
    _talk_button = button
    _rec_dot = dot
    _status_label = label
    _level_bar = level_bar

    # Prevent GC of ObjC objects
    _prevent_gc.extend([panel, delegate, button, stop_btn, label, dot, level_bar,
                        mic_popup, mic_label])

    panel.orderFrontRegardless()

    def update_status(text):
        """Thread-safe status updater. Also resets toggle state when not recording."""
        def _update():
            global _recording
            label.setStringValue_(text)
            # Reset button + indicator when session moves past recording
            if text != "Recording..." and _recording:
                _recording = False
                button.setTitle_("\U0001F3A4  Talk")
            # Color the dot and label based on state
            if text == "Recording...":
                dot.setDotColor_(NSColor.redColor())
                label.setTextColor_(NSColor.redColor())
                label.setStringValue_("\u25CF  Recording")
                level_bar.setHidden_(False)
            elif text == "Transcribing..." or text == "Thinking...":
                dot.setDotColor_(NSColor.orangeColor())
                label.setTextColor_(NSColor.orangeColor())
                level_bar.setHidden_(True)
            elif text == "Speaking...":
                dot.setDotColor_(NSColor.greenColor())
                label.setTextColor_(NSColor.greenColor())
                level_bar.setHidden_(True)
            else:
                dot.setDotColor_(NSColor.colorWithCalibratedRed_green_blue_alpha_(0.4, 0.4, 0.4, 1.0))
                label.setTextColor_(NSColor.whiteColor())
                level_bar.setHidden_(True)
        callAfter(_update)

    def update_level(level):
        """Thread-safe audio level updater (0.0 - 1.0)."""
        def _update():
            global _level_value
            _level_value = level
            level_bar.setNeedsDisplay_(True)
        callAfter(_update)

    def get_device():
        """Return currently selected device index (None = system default)."""
        return _selected_device

    return update_status, update_level, get_device


def run_gui(session_coro_factory, initial_device=None):
    """Run NSApplication on main thread, asyncio session on background thread.

    session_coro_factory(press_event, release_event, stop_event,
                         update_status, update_level, get_device) -> coroutine
    """
    # Pre-initialize PortAudio on main thread before NSApp takes over
    try:
        import sounddevice as sd
        sd.query_devices()
    except Exception:
        pass

    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(1)  # Accessory — no dock icon

    loop = asyncio.new_event_loop()
    press_event = asyncio.Event()
    release_event = asyncio.Event()
    stop_event = asyncio.Event()

    update_status, update_level, get_device = _build_panel(
        loop, press_event, release_event, stop_event, initial_device,
    )

    def _bg():
        asyncio.set_event_loop(loop)
        coro = session_coro_factory(
            press_event, release_event, stop_event,
            update_status, update_level, get_device,
        )
        try:
            loop.run_until_complete(coro)
        except KeyboardInterrupt:
            pass
        finally:
            loop.close()
            callAfter(app.terminate_, None)

    threading.Thread(target=_bg, daemon=True).start()
    app.run()
