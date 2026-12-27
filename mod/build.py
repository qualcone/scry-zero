"""Build STS1AILiveAssistant.jar (Java 8 compatible) and a Steam-Workshop-ready folder.

usage: python build.py [out_dir]
Requires a JDK 8+ javac (default: PyCharm's bundled JBR; override with JAVA_HOME/JAVAC).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = os.environ.get("STS_GAME_DIR", "D:/SteamLibrary/steamapps/common/SlayTheSpire")
WS = os.environ.get("STS_WORKSHOP_DIR", "D:/SteamLibrary/steamapps/workshop/content/646570")
JAVAC = os.environ.get("JAVAC", "D:/Program Files/JetBrains/PyCharm 2025.3.3/jbr/bin/javac.exe")
JAR_NAME = "STS1AILiveAssistant.jar"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "build")
    classes = os.path.join(out, "classes")
    if os.path.isdir(classes):
        shutil.rmtree(classes)
    os.makedirs(classes)
    cp = ";".join([
        os.path.join(GAME, "desktop-1.0.jar"),
        os.path.join(WS, "1605833019", "BaseMod.jar"),
        os.path.join(WS, "2131373661", "CommunicationMod.jar"),
        os.path.join(WS, "1605060445", "ModTheSpire.jar"),
    ])
    srcs = [os.path.join(HERE, "src", "sts1ai", "mod", f)
            for f in sorted(os.listdir(os.path.join(HERE, "src", "sts1ai", "mod")))
            if f.endswith(".java")]
    cmd = [JAVAC, "-encoding", "UTF-8", "-source", "8", "-target", "8", "-nowarn", "-proc:none",
           "-cp", cp, "-d", classes] + srcs
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        return r.returncode
    if r.stdout.strip():
        print(r.stdout.strip())
    shutil.copyfile(os.path.join(HERE, "ModTheSpire.json"), os.path.join(classes, "ModTheSpire.json"))
    img_out = os.path.join(classes, "sts1ai_mod", "img")
    os.makedirs(img_out, exist_ok=True)
    shutil.copyfile(os.path.join(HERE, "img", "badge.png"), os.path.join(img_out, "badge.png"))
    shutil.copyfile(os.path.join(HERE, "img", "Icon.png"), os.path.join(classes, "Icon.png"))

    jar_path = os.path.join(out, JAR_NAME)
    with zipfile.ZipFile(jar_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("META-INF/MANIFEST.MF", "Manifest-Version: 1.0\r\n\r\n")
        for root, _, files in os.walk(classes):
            for fn in sorted(files):
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, classes).replace(os.sep, "/")
                z.write(full, rel)

    # Steam Workshop-ready folder (upload with the game's mod-uploader.jar)
    ws_out = os.path.join(out, "workshop")
    os.makedirs(ws_out, exist_ok=True)
    shutil.copyfile(jar_path, os.path.join(ws_out, JAR_NAME))
    shutil.copyfile(os.path.join(HERE, "ModTheSpire.json"), os.path.join(ws_out, "ModTheSpire.json"))
    shutil.copyfile(os.path.join(HERE, "img", "Icon.png"), os.path.join(ws_out, "preview.png"))
    for doc in ("WORKSHOP_README.txt", "说明.txt"):
        p = os.path.join(HERE, doc)
        if os.path.isfile(p):
            shutil.copyfile(p, os.path.join(ws_out, doc))
    print("built", jar_path)
    print("workshop folder:", ws_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
