"""Light/dark theming for the Tkinter GUI."""

import subprocess
import sys
from tkinter import ttk

LIGHT = dict(bg="#ececec", fg="#1c1c1c", field="#ffffff", muted="#666666", dim="#8a8a8a",
             note="#7a5a00", border="#b5b5b5", button="#e1e1e1", active="#d2d2d2", select="#3b6ea5")
DARK = dict(bg="#1e1f22", fg="#e4e4e4", field="#2b2d31", muted="#a0a0a0", dim="#7a7a7a",
            note="#e0b84a", border="#44474d", button="#33363b", active="#42464c", select="#4c7fbf")


def system_prefers_dark():
    """Best-effort OS dark-mode detection; False when unknown."""
    try:
        if sys.platform == "darwin":
            r = subprocess.run(["defaults", "read", "-g", "AppleInterfaceStyle"],
                               capture_output=True, text=True, timeout=3)
            return r.stdout.strip().lower() == "dark"
        if sys.platform == "win32":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                               r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
            return winreg.QueryValueEx(k, "AppsUseLightTheme")[0] == 0
        r = subprocess.run(["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"],
                           capture_output=True, text=True, timeout=3)
        return "dark" in r.stdout.lower()
    except Exception:
        return False


_native = {}


def apply(root, dark):
    """Style every ttk widget and the classic ones we use. Returns the palette."""
    style = ttk.Style(root)
    _native.setdefault("theme", style.theme_use())
    # Native themes (Windows/macOS) ignore colors, so dark mode uses the portable 'clam' theme.
    style.theme_use("clam" if dark else _native["theme"])
    p = DARK if dark else LIGHT
    if not dark and _native["theme"] != "clam":
        # keep the platform look in light mode, only the custom label styles need colors
        p = dict(p, bg=style.lookup("TFrame", "background") or p["bg"])
    root.configure(background=p["bg"])
    style.configure(".", background=p["bg"], foreground=p["fg"], fieldbackground=p["field"],
                    bordercolor=p["border"], lightcolor=p["border"], darkcolor=p["border"],
                    troughcolor=p["field"], insertcolor=p["fg"])
    if dark or _native["theme"] == "clam":
        style.configure("TButton", background=p["button"], foreground=p["fg"], padding=4)
        style.map("TButton", background=[("active", p["active"]), ("disabled", p["bg"])],
                  foreground=[("disabled", p["dim"])])
        style.configure("TEntry", fieldbackground=p["field"], foreground=p["fg"])
        style.configure("TCombobox", fieldbackground=p["field"], background=p["button"],
                        foreground=p["fg"], arrowcolor=p["fg"])
        style.map("TCombobox", fieldbackground=[("readonly", p["field"]), ("disabled", p["bg"])],
                  foreground=[("disabled", p["dim"])], selectbackground=[("readonly", p["field"])],
                  selectforeground=[("readonly", p["fg"])])
        style.configure("TCheckbutton", background=p["bg"], foreground=p["fg"])
        style.map("TCheckbutton", background=[("active", p["bg"])], indicatorcolor=[("selected", p["select"])])
        style.configure("TLabelframe", background=p["bg"], bordercolor=p["border"])
        style.configure("TLabelframe.Label", background=p["bg"], foreground=p["muted"])
        style.configure("TScrollbar", background=p["button"], troughcolor=p["bg"], arrowcolor=p["fg"])
        style.configure("Horizontal.TProgressbar", background=p["select"], troughcolor=p["field"])
    for name, color in (("Muted", p["muted"]), ("Dim", p["dim"]), ("Note", p["note"])):
        style.configure(f"{name}.TLabel", foreground=color)
    style.configure("Value.TLabel", font=("TkDefaultFont", 13, "bold"))
    style.configure("ValueDim.TLabel", foreground=p["dim"])
    # drop-down list of comboboxes is a classic Tk listbox
    root.option_add("*TCombobox*Listbox.background", p["field"])
    root.option_add("*TCombobox*Listbox.foreground", p["fg"])
    root.option_add("*TCombobox*Listbox.selectBackground", p["select"])
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
    return p
