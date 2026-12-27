STS1AI Live Assistant - Steam Workshop Package (v0.2.1)
========================================================

In-game control panel for the STS1AI live AI agent (Slay the Spire, Windows).
Single-player only. Does not modify cards, relics, enemies, or game files.

WHAT IS INCLUDED / WHAT IS NOT
------------------------------
Included inside STS1AILiveAssistant.jar (embedded sts1ai_mod/backend.zip):
  - Python backend code (sts1ai package, live relay/play/k-plan modules)
  - Compiled simulator bridge lib/sts_env.cp312-win_amd64.pyd (self-contained, statically linked)
  - In-game BaseMod control panel and 32x32 badge icon (self-made)

NOT included (by design):
  - Model weights (*.pt). Subscribers must download the checkpoint from the link
    published on the Steam Workshop page and select it in the panel.
  - Python interpreter itself. Users must install 64-bit Python 3.12 and dependencies.

REQUIREMENTS
------------
1. Steam Workshop mods: ModTheSpire (1605060445), BaseMod (1605833019),
   CommunicationMod (2131373661), and STS1AI Live Assistant.
   (Optional: Unlock Everything if the character/Ascension is not unlocked.)
2. 64-bit Python 3.12 specifically (the compiled .pyd is built for CPython 3.12 ABI).
3. Dependencies in that Python 3.12 environment:
       py -3.12 -m pip install torch numpy pyyaml
4. A model checkpoint file (.pt) downloaded separately from the Workshop page link.

QUICK START
-----------
1. Launch Slay the Spire via "Play with Mods". Enable BaseMod, CommunicationMod and
   STS1AI Live Assistant. Use Save Slot 2 for the AI and turn on Fast Mode (recommended).
2. Open the panel: Main Menu -> Mods -> click this mod's icon (or select the row and click
   Config), or press F8 on the main menu / Mods screen.
3. First run auto-setup runs in background:
   - extracts the bundled backend to %PUBLIC%\STS1AI_live (default C:\Users\Public\STS1AI_live;
     space-free path is required because CommunicationMod splits command on whitespace);
   - locates Python 3.12 and writes run_relay.bat;
   - updates CommunicationMod config.properties (original backed up as
     config.properties.sts1ai.bak) and attempts a live relay reload.
   If told a restart is needed, restart the ModTheSpire game once.
4. Click "Select Model (.pt)" and pick your downloaded checkpoint (or drop the .pt into
   <backend>\checkpoints\). The checkpoint itself determines the character (e.g. Watcher).
5. Choose k@N and Games, then click "Start AI client".

PANEL CONTROLS
--------------
- k@N (1 / 2 / 4 / 8 / 16 and -/+ for 1..32):
    k@1 = pure online greedy. k@8 = at run start, simulate up to 8 same-seed routes
    (1 greedy + 7 sampled) locally; as soon as one route wins, the remaining unfinished
    routes stop early and that winning route is replayed in the real game with the same
    seed. Planning typically takes ~5-40s (ends at first win): DO NOT manually click Play
    while it is planning. When planning finishes, the run starts AUTOMATICALLY via
    CommunicationMod's START command (no manual Play click needed). Live progress is
    shown next to "AI client" in the panel and in a small floating hint at the top-left
    below the top bar (when the panel is closed); the panel closes itself on auto-start.
- Plan mismatch handling: resyncs across screen-flow differences and falls back to
  online policy on isolated misses. After >24 consecutive mismatches it aborts the old
  plan, finishes the current battle online, then re-runs k@N from the next MAP state.
- Games: 1 / 3 / 5 / 10 / inf and -/+ (0 or inf = endless). Applies on next Start;
  the Python client exits automatically after completing the requested number of runs.
- Pause AI / Resume AI: pauses/resumes immediately before the next decision without
  restarting the client. A fresh Start always resets paused=false.
- Stop AI client: terminates the Python client process.

IMPORTANT NOTES
---------------
- Remove any old STS1AILiveAssistant.jar from <game>/mods/: ModTheSpire prefers a
  local mods/ jar with equal or higher version over the Workshop copy.
- Single-player only. Do not combine with multiplayer mods (e.g. Together in Spire).
- Do not run other external bots through the same CommunicationMod simultaneously:
  this mod points CommunicationMod's command to its own relay wrapper.
- Logs: <backend>\runs\live\play_console.log and policy-*.jsonl;
  CommunicationMod subprocess stderr: <game>\communication_mod_errors.log.
  Shared settings: %LOCALAPPDATA%\ModTheSpire\sts1ai_mod.json.
- Reference weight file (if using the author's Watcher checkpoint):
    best_3883M_ema.pt (25,770,479 bytes)
    SHA256: 372a989aa32da4673660f9e9efe4df29099a7036860bc9e27c6fc57a18891766

CHINESE MANUAL
--------------
See the companion file "说明.txt" in this folder for the full Chinese guide.

Credits: BaseMod and CommunicationMod by their respective authors; ModTheSpire by its authors.
Icons/badges in this mod were created for this project; no base-game assets are bundled.
