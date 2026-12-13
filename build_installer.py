#!/usr/bin/env python3
"""Build the S2Q installers from the current code.

    python build_installer.py

Produces, in the project folder:
  S2Q_Setup.exe   Windows: copies S2Q to %USERPROFILE%\\S2Q, adds a desktop shortcut and
                  runs install_and_run_local.bat (installs Miniforge/conda if needed,
                  the S2Q environment, PyTorch for the GPU, packages, models) and starts S2Q.
                  Compiled with the C# compiler that ships with Windows (.NET Framework 4).
  S2Q_mac.zip     macOS: S2Q.app — copies S2Q to ~/S2Q and runs install_and_run_local.sh
                  in Terminal (same steps). Built here without a Mac, so it is not signed:
                  see "READ ME FIRST (Mac).txt" inside the zip for opening it the first time.
  S2Q_Linux.sh    Linux: self-extracting installer (bash S2Q_Linux.sh) — copies S2Q to ~/S2Q,
                  adds an S2Q entry to the applications menu and the desktop, and runs
                  install_and_run_local.sh (same steps). Can be built on any system.
"""
import base64
import io
import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
PAYLOAD_FILES = ["main.py", "requirements.txt", "requirements-optional.txt", "install_torch.py",
                 "verify_installation.py", "README.md", "app_icon.ico",
                 "install_and_run_local.bat", "install_and_run_local.sh"]
PAYLOAD_DIRS = ["s2q", "docs"]
EXECUTABLE = {"install_and_run_local.sh", "S2Q.command"}


def payload_files():
    """(path on disk, path inside the package) for every file S2Q needs at runtime."""
    for name in PAYLOAD_FILES:
        p = ROOT / name
        if not p.exists():
            raise SystemExit(f"Missing {name}")
        yield p, name
    for d in PAYLOAD_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                yield p, p.relative_to(ROOT).as_posix()


# ═══════════════════════════════════════════════════════════════════════════
# Windows
# ═══════════════════════════════════════════════════════════════════════════

CS_TEMPLATE = r"""using System;
using System.IO;
using System.IO.Compression;
using System.Diagnostics;

class Program {
    static void Main() {
        try {
            Console.WriteLine("========================================");
            Console.WriteLine("            S2Q installer");
            Console.WriteLine("========================================");
            Console.WriteLine();
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string target = Path.Combine(home, "S2Q");
            Directory.CreateDirectory(target);
            Console.WriteLine("[*] Installing S2Q to: " + target);

            byte[] zipBytes = Convert.FromBase64String("@@PAYLOAD@@");
            using (var ms = new MemoryStream(zipBytes))
            using (var archive = new ZipArchive(ms, ZipArchiveMode.Read)) {
                foreach (ZipArchiveEntry entry in archive.Entries) {
                    if (string.IsNullOrEmpty(entry.Name)) continue;
                    string dest = Path.GetFullPath(Path.Combine(target, entry.FullName.Replace('/', '\\')));
                    if (!dest.StartsWith(target, StringComparison.OrdinalIgnoreCase)) continue;
                    Directory.CreateDirectory(Path.GetDirectoryName(dest));
                    entry.ExtractToFile(dest, true);
                }
            }
            Console.WriteLine("[*] Files copied.");

            string bat = Path.Combine(target, "install_and_run_local.bat");
            string icon = Path.Combine(target, "app_icon.ico");
            try {
                string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
                string lnk = Path.Combine(desktop, "S2Q.lnk");
                string ps = "$s=(New-Object -ComObject WScript.Shell).CreateShortcut('" + lnk.Replace("'", "''") + "');" +
                            "$s.TargetPath='" + bat.Replace("'", "''") + "';" +
                            "$s.WorkingDirectory='" + target.Replace("'", "''") + "';" +
                            "$s.IconLocation='" + icon.Replace("'", "''") + "';" +
                            "$s.Description='S2Q cell segmentation';$s.Save()";
                var sp = new ProcessStartInfo("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -Command \"" + ps + "\"");
                sp.UseShellExecute = false;
                sp.CreateNoWindow = true;
                Process.Start(sp).WaitForExit(20000);
                Console.WriteLine("[*] Desktop shortcut 'S2Q' created (use it to start S2Q next time).");
            } catch (Exception) {
                Console.WriteLine("[WARN] Could not create the desktop shortcut.");
            }

            Console.WriteLine("[*] Starting setup (the first run downloads several GB and takes a while)...");
            Console.WriteLine();
            var psi = new ProcessStartInfo("cmd.exe", "/c \"\"" + bat + "\"\"");
            psi.WorkingDirectory = target;
            psi.UseShellExecute = true;
            Process.Start(psi);
        } catch (Exception ex) {
            Console.WriteLine("[ERROR] Installation failed: " + ex.Message);
            Console.WriteLine("Press Enter to exit...");
            Console.ReadLine();
        }
    }
}
"""


def build_windows():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in payload_files():
            zf.write(src, arc)
    cs = CS_TEMPLATE.replace("@@PAYLOAD@@", base64.b64encode(buf.getvalue()).decode())
    cs_file = ROOT / "_installer_tmp.cs"
    cs_file.write_text(cs, encoding="utf-8")
    exe = ROOT / "S2Q_Setup.exe"
    csc = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"
    if not csc.exists():
        cs_file.unlink()
        print("[Windows] skipped: the C# compiler (.NET Framework 4) is only available on Windows.")
        return
    try:
        res = subprocess.run([str(csc), "/nologo", f"/out:{exe}", "/target:exe",
                              f"/win32icon:{ROOT / 'app_icon.ico'}",
                              "/r:System.IO.Compression.dll", "/r:System.IO.Compression.FileSystem.dll", str(cs_file)], capture_output=True, text=True)
    finally:
        cs_file.unlink()
    if res.returncode != 0:
        raise SystemExit("[Windows] compilation failed:\n" + (res.stdout or res.stderr))
    print(f"[Windows] {exe}  ({exe.stat().st_size / 1e6:.1f} MB)")


# ═══════════════════════════════════════════════════════════════════════════
# macOS
# ═══════════════════════════════════════════════════════════════════════════

MAC_LAUNCHER = """#!/bin/bash
# S2Q.app: copy the program to ~/S2Q and run its setup + launcher in Terminal.
SRC="$(cd "$(dirname "$0")/../Resources/payload" && pwd)"
DEST="$HOME/S2Q"
mkdir -p "$DEST"
/usr/bin/rsync -a "$SRC/" "$DEST/" 2>/dev/null || cp -R "$SRC/." "$DEST/"
chmod +x "$DEST/install_and_run_local.sh" "$DEST/S2Q.command"
# the user already approved this app; don't let macOS ask again for every copied file
/usr/bin/xattr -dr com.apple.quarantine "$DEST" 2>/dev/null
open -a Terminal "$DEST/S2Q.command"
"""

MAC_COMMAND = """#!/bin/bash
cd "$(dirname "$0")"
exec bash ./install_and_run_local.sh
"""

INFO_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>S2Q</string>
  <key>CFBundleDisplayName</key><string>S2Q</string>
  <key>CFBundleIdentifier</key><string>org.s2q.launcher</string>
  <key>CFBundleVersion</key><string>@@VERSION@@</string>
  <key>CFBundleShortVersionString</key><string>@@VERSION@@</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>S2Q</string>
  <key>CFBundleIconFile</key><string>S2Q</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
"""

MAC_README = """S2Q for macOS
=============

1. Unzip this file (double-click) and drag S2Q.app to your Applications folder.
2. Open S2Q.app. The first time, macOS blocks it because it is not from the App Store:
     • macOS 15 (Sequoia) and newer: click "Done", then open System Settings →
       Privacy & Security, scroll down and click "Open Anyway" next to S2Q, and confirm.
     • macOS 14 and older: right-click (or Control-click) S2Q.app → Open → Open.
   You only need to do this once.
   If macOS says the app "is damaged", open Terminal and run:
       xattr -dr com.apple.quarantine /Applications/S2Q.app
3. A Terminal window opens and sets everything up. The first run downloads several GB
   (conda, PyTorch, the AI models) and takes 10-30 minutes; later starts take seconds.
   Keep the Terminal window open while you use S2Q.

S2Q is installed to ~/S2Q (your home folder). It uses the Apple GPU (Metal) for Cellpose
on Apple-silicon Macs. StarDist needs TensorFlow, which is not available for every Mac;
if it cannot be installed, S2Q still works and only StarDist is unavailable.
"""


def _zip_add(zf, arcname, data: bytes, executable=False):
    info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
    info.create_system = 3                       # Unix, so macOS keeps the permission bits
    mode = 0o755 if executable else 0o644
    info.external_attr = (stat.S_IFREG | mode) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    zf.writestr(info, data)


def _icns() -> bytes | None:
    try:
        from PIL import Image
        img = Image.open(ROOT / "app_icon.ico")
        img = img.convert("RGBA").resize((512, 512), Image.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="ICNS")
        return out.getvalue()
    except Exception as e:
        print(f"[macOS] no app icon ({e})")
        return None


def build_mac():
    from s2q import __version__
    out = ROOT / "S2Q_mac.zip"
    app = "S2Q.app/Contents"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        _zip_add(zf, f"{app}/Info.plist", INFO_PLIST.replace("@@VERSION@@", __version__).encode())
        _zip_add(zf, f"{app}/MacOS/S2Q", MAC_LAUNCHER.encode(), executable=True)
        icns = _icns()
        if icns:
            _zip_add(zf, f"{app}/Resources/S2Q.icns", icns)
        for src, arc in payload_files():
            data = src.read_bytes()
            if arc.endswith(".sh"):
                data = data.replace(b"\r\n", b"\n")      # bash on macOS rejects Windows line endings
            _zip_add(zf, f"{app}/Resources/payload/{arc}", data, executable=Path(arc).name in EXECUTABLE)
        _zip_add(zf, f"{app}/Resources/payload/S2Q.command", MAC_COMMAND.encode(), executable=True)
        _zip_add(zf, "READ ME FIRST (Mac).txt", MAC_README.encode())
    print(f"[macOS]   {out}  ({out.stat().st_size / 1e6:.1f} MB)")


# ═══════════════════════════════════════════════════════════════════════════
# Linux
# ═══════════════════════════════════════════════════════════════════════════

LINUX_HEADER = r"""#!/usr/bin/env bash
# S2Q installer for Linux. Run it with:   bash S2Q_Linux.sh
# Copies S2Q to ~/S2Q, adds an S2Q entry to the applications menu and the desktop,
# then runs install_and_run_local.sh (conda, the S2Q environment, PyTorch, packages,
# models) and starts S2Q. The program files are packed (tar.gz) below the marker line.
set -eu
DEST="$HOME/S2Q"
echo ""
echo "  ========================================"
echo "              S2Q installer"
echo "  ========================================"
echo ""
echo "[*] Installing S2Q to: $DEST"
mkdir -p "$DEST"
LINE=$(awk '/^__S2Q_PAYLOAD_BELOW__$/ { print NR + 1; exit 0 }' "$0")
tail -n +"$LINE" "$0" | tar -xzf - -C "$DEST"
chmod +x "$DEST/install_and_run_local.sh"
echo "[*] Files copied."

# Applications-menu entry and desktop shortcut
LAUNCHER="$DEST/install_and_run_local.sh"
ENTRY="[Desktop Entry]
Type=Application
Name=S2Q
Comment=S2Q cell segmentation
Exec=bash \"$LAUNCHER\"
Path=$DEST
Icon=$DEST/s2q_icon.png
Terminal=true
Categories=Science;Education;
"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$APPS"
printf '%s' "$ENTRY" > "$APPS/s2q.desktop"
chmod +x "$APPS/s2q.desktop"
DESKTOP_DIR=$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")
if [ -d "$DESKTOP_DIR" ]; then
    printf '%s' "$ENTRY" > "$DESKTOP_DIR/S2Q.desktop"
    chmod +x "$DESKTOP_DIR/S2Q.desktop"
    gio set "$DESKTOP_DIR/S2Q.desktop" metadata::trusted true 2>/dev/null || true
fi
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS" 2>/dev/null || true
echo "[*] 'S2Q' added to the applications menu and the desktop (use it to start S2Q next time)."

echo "[*] Starting setup (the first run downloads several GB and takes a while)..."
echo ""
if [ -t 0 ]; then
    exec bash "$LAUNCHER"
fi
# Started without a terminal (e.g. from a file manager): open one.
for t in x-terminal-emulator gnome-terminal konsole xfce4-terminal mate-terminal xterm; do
    if command -v "$t" >/dev/null 2>&1; then
        case "$t" in
            gnome-terminal) exec "$t" -- bash "$LAUNCHER" ;;
            *)              exec "$t" -e bash "$LAUNCHER" ;;
        esac
    fi
done
echo "[ERROR] No terminal found. Open a terminal and run:  bash \"$LAUNCHER\""
exit 1
__S2Q_PAYLOAD_BELOW__
"""


def _png_icon() -> bytes | None:
    try:
        from PIL import Image
        img = Image.open(ROOT / "app_icon.ico").convert("RGBA").resize((256, 256), Image.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue()
    except Exception as e:
        print(f"[Linux] no app icon ({e})")
        return None


def build_linux():
    import tarfile

    def add(tf, arcname, data: bytes, executable=False):
        info = tarfile.TarInfo(arcname)
        info.size = len(data)
        info.mode = 0o755 if executable else 0o644
        info.mtime = 1767225600                   # 2026-01-01, reproducible builds
        tf.addfile(info, io.BytesIO(data))

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for src, arc in payload_files():
            data = src.read_bytes()
            if arc.endswith(".sh"):
                data = data.replace(b"\r\n", b"\n")      # bash rejects Windows line endings
            add(tf, arc, data, executable=Path(arc).name in EXECUTABLE)
        png = _png_icon()
        if png:
            add(tf, "s2q_icon.png", png)
    out = ROOT / "S2Q_Linux.sh"
    out.write_bytes(LINUX_HEADER.encode() + buf.getvalue())
    out.chmod(0o755)
    print(f"[Linux]   {out}  ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    print("Building S2Q installers...")
    build_windows()
    build_mac()
    build_linux()
    print("Done.")
