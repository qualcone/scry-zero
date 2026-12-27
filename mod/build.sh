#!/usr/bin/env bash
# Builds STS1AILiveAssistant.jar. Needs a JDK 8+ javac/jar (PyCharm's JBR works).
# usage: bash build.sh [out_dir]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
GAME="${STS_GAME_DIR:-D:/SteamLibrary/steamapps/common/SlayTheSpire}"
WS="${STS_WORKSHOP_DIR:-D:/SteamLibrary/steamapps/workshop/content/646570}"
OUT="${1:-$HERE/build}"
JAVAC="${JAVAC:-D:/Program Files/JetBrains/PyCharm 2025.3.3/jbr/bin/javac.exe}"
JAR="${JAR:-D:/Program Files/JetBrains/PyCharm 2025.3.3/jbr/bin/jar.exe}"
[ -x "$JAR" ] || JAR="$(dirname "$JAVAC")/jar.exe"
CP="$GAME/desktop-1.0.jar;$WS/1605833019/BaseMod.jar;$WS/2131373661/CommunicationMod.jar;$WS/1605060445/ModTheSpire.jar"
rm -rf "$OUT/classes" && mkdir -p "$OUT/classes"
"$JAVAC" -encoding UTF-8 -source 8 -target 8 -nowarn -cp "$CP" -d "$OUT/classes" \
  "$HERE"/src/sts1ai/mod/*.java
cp "$HERE/ModTheSpire.json" "$OUT/classes/"
mkdir -p "$OUT/classes/sts1ai_mod/img"
cp "$HERE/img/badge.png" "$OUT/classes/sts1ai_mod/img/badge.png"
cp "$HERE/img/Icon.png" "$OUT/classes/Icon.png" 2>/dev/null || true
mkdir -p "$OUT"
"$JAR" cf "$OUT/STS1AILiveAssistant.jar" -C "$OUT/classes" .
echo "built $OUT/STS1AILiveAssistant.jar"
