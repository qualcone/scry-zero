package sts1ai.mod;

import basemod.BaseMod;
import basemod.ModLabel;
import basemod.ModLabeledButton;
import basemod.ModPanel;
import basemod.TopPanelItem;
import com.megacrit.cardcrawl.helpers.Hitbox;
import basemod.interfaces.PostInitializeSubscriber;
import basemod.interfaces.PostRenderSubscriber;
import basemod.interfaces.PostUpdateSubscriber;
import basemod.interfaces.PreUpdateSubscriber;
import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.Input;
import com.badlogic.gdx.graphics.Color;
import com.badlogic.gdx.graphics.GL20;
import com.badlogic.gdx.graphics.Pixmap;
import com.badlogic.gdx.graphics.Texture;
import com.badlogic.gdx.graphics.g2d.GlyphLayout;
import com.badlogic.gdx.graphics.g2d.SpriteBatch;
import com.evacipated.cardcrawl.modthespire.Loader;
import com.evacipated.cardcrawl.modthespire.ModInfo;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.helpers.FontHelper;
import com.megacrit.cardcrawl.helpers.input.InputHelper;
import com.evacipated.cardcrawl.modthespire.lib.SpireInitializer;

import javax.swing.JFileChooser;
import javax.swing.JFrame;
import javax.swing.SwingUtilities;
import javax.swing.UIManager;
import javax.swing.filechooser.FileNameExtensionFilter;
import java.io.File;
import java.io.IOException;
import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;

/**
 * In-game panel for the STS1AI live assistant.
 *
 * BaseMod layout facts (verified against BaseMod 5.56.0 + MTS 3.30.3 corepatches):
 *   - ModLabel / ModLabeledButton multiply constructor and set() coordinates by Settings.scale.
 *   - ModPanel background (1364x752) bottom in pixels is Settings.OPTION_Y - 376 (376 is unscaled).
 *     Layout is anchored dynamically to bottomV = (OPTION_Y - 376)/scale and topV = bottomV + 752.
 *   - ModTheSpire's in-game Mod List screen (MODS_LIST) removes ModBadge from BaseMod's
 *     subscribers and draws each 32x32 badge itself. We additionally open the panel directly
 *     when our own badge icon is clicked on that screen (or via F8).
 */
@SpireInitializer
public class Sts1AiMod implements PostInitializeSubscriber, PostUpdateSubscriber, PreUpdateSubscriber, PostRenderSubscriber {
    private static final int[] K_PRESETS = {1, 2, 4, 8, 16};
    private static final int[] G_PRESETS = {1, 3, 5, 10, 0}; // 0 = infinite
    private static final String MOD_ID = "sts1ai_live";
    private static final String MOD_VERSION = "0.3.5";

    private static Field fMiddleWidth;
    private static Field fBtnW;
    private static Field fBtnHb;
    private static Field fHbWidth;

    private ModSettings settings;
    private ModPanel panel;
    private ModLabel titleLabel;
    private ModLabel modeLabel;
    private ModLabel info1Label;
    private ModLabel relayLabel;
    private ModLabel gamesLabel;
    private ModLabel ckptLabel;
    private ModLabel clientLabel;
    private ModLabel statusLabel;
    private ModLabel ascentLabel;
    private ModLabeledButton ascentMinusBtn;
    private ModLabeledButton ascentPlusBtn;
    private ModLabeledButton sprintBtn;
    private ModLabel messageLabel;
    private ModLabel hintLabel;
    private ModLabel footerLabel;
    private ModLabeledButton minusBtn;
    private ModLabeledButton plusBtn;
    private ModLabeledButton clientBtn;
    private ModLabeledButton pauseBtn;
    private ModLabeledButton modelBtn;
    private ModLabeledButton gMinusBtn;
    private ModLabeledButton gPlusBtn;
    private final List<ModLabeledButton> kButtons = new ArrayList<>();
    private final List<ModLabeledButton> gButtons = new ArrayList<>();
    private volatile Process client;
    private final AtomicBoolean starting = new AtomicBoolean(false);
    private volatile String depsCheckedPython = null;
    private volatile String depsError = null;
    private boolean shownAlive = false;
    private String lastMessage = "";
    private int frames = 0;

    // Live progress reported by Python via %LOCALAPPDATA%/ModTheSpire/sts1ai_status.json
    private String launchToken = "";
    private String livePhase = "";
    private String liveText = "";
    private Texture badgePixel;
    private final GlyphLayout badgeLayout = new GlyphLayout();
    private String badgeCachedText = "";
    private float badgeCachedW = 0f;

    private float lastScale = -1f;
    private int lastWidth = -1;
    private int lastHeight = -1;
    private boolean wasPanelUp = false;
    private boolean darkenedMainMenu = false;
    private boolean panelRenderLogged = false;
    private float statusMaxWidthV = 800.0f;

    /** Best-effort file log for diagnosing hotkey / panel-open problems from the real game. */
    private static void logFile(String msg) {
        try {
            String base = System.getenv("LOCALAPPDATA");
            if (base == null || base.isEmpty()) base = System.getProperty("java.io.tmpdir");
            File dir = new File(base, "ModTheSpire");
            //noinspection ResultOfMethodCallIgnored
            dir.mkdirs();
            File f = new File(dir, "sts1ai_mod.log");
            if (f.length() > 400_000L) //noinspection ResultOfMethodCallIgnored
                f.delete();
            String ts = new java.text.SimpleDateFormat("MM-dd HH:mm:ss").format(new java.util.Date());
            String line = ts + " " + msg + "\n";
            java.nio.file.Files.write(f.toPath(), line.getBytes(java.nio.charset.StandardCharsets.UTF_8),
                    java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        } catch (Throwable ignored) {
        }
    }

    private static boolean inMainMenu() {
        try {
            return CardCrawlGame.mainMenuScreen != null
                    && "MAIN_MENU".equals(String.valueOf(CardCrawlGame.mainMenuScreen.screen));
        } catch (Throwable t) {
            return false;
        }
    }

    // Cached reflection for ModTheSpire's ModsScreen (in corepatches.jar)
    private static boolean modsReflectTried = false;
    private static Object modsListEnum = null;
    private static Field modsScreenInstanceField = null;
    private static Field modsScrollYField = null;
    private int ourModIndex = -2;

    public static void initialize() {
        new Sts1AiMod();
    }

    public Sts1AiMod() {
        BaseMod.subscribe(this);
    }

    @Override
    public void receivePostInitialize() {
        logFile("[init] receivePostInitialize v" + MOD_VERSION);
        settings = ModSettings.load();
        boolean changed = false;
        if (!settings.hasKey("k_at")) { settings.putInt("k_at", 1); changed = true; }
        if (!settings.hasKey("games")) { settings.putInt("games", 0); changed = true; }
        if (!settings.hasKey("asc")) { settings.putInt("asc", 20); changed = true; }
        if (!settings.hasKey("climb_to")) { settings.putInt("climb_to", -1); changed = true; }
        if (!settings.hasKey("paused")) { settings.putBool("paused", false); changed = true; }
        if (changed) settings.save();

        panel = new ModPanel();

        titleLabel = new ModLabel("ScryZero - Settings", 0.0f, 0.0f, panel, l -> { });
        panel.addUIElement(titleLabel);
        modeLabel = new ModLabel("", 0.0f, 0.0f, panel, l -> { });
        panel.addUIElement(modeLabel);

        for (int preset : K_PRESETS) {
            final int k = preset;
            ModLabeledButton b = new ModLabeledButton("k@" + k, 0.0f, 0.0f, panel, btn -> setK(k));
            kButtons.add(b);
            panel.addUIElement(b);
        }
        minusBtn = new ModLabeledButton(" - ", 0.0f, 0.0f, panel, btn -> setK(currentK() - 1));
        panel.addUIElement(minusBtn);
        plusBtn = new ModLabeledButton(" + ", 0.0f, 0.0f, panel, btn -> setK(currentK() + 1));
        panel.addUIElement(plusBtn);

        info1Label = new ModLabel("k@N: 1 greedy + N-1 routes, stop on 1st win. k@1 = greedy.",
                0.0f, 0.0f, panel, l -> { });
        panel.addUIElement(info1Label);

        gamesLabel = new ModLabel("Games:", 0.0f, 0.0f, panel, l -> { });
        panel.addUIElement(gamesLabel);
        for (int preset : G_PRESETS) {
            final int g = preset;
            String label = g == 0 ? "inf" : Integer.toString(g);
            ModLabeledButton b = new ModLabeledButton(label, 0.0f, 0.0f, panel, btn -> setGames(g));
            gButtons.add(b);
            panel.addUIElement(b);
        }
        gMinusBtn = new ModLabeledButton(" - ", 0.0f, 0.0f, panel, btn -> stepGames(-1));
        panel.addUIElement(gMinusBtn);
        gPlusBtn = new ModLabeledButton(" + ", 0.0f, 0.0f, panel, btn -> stepGames(1));
        panel.addUIElement(gPlusBtn);

        ascentLabel = new ModLabel("Asc:", 0.0f, 0.0f, panel, l -> { });
        panel.addUIElement(ascentLabel);
        ascentMinusBtn = new ModLabeledButton(" - ", 0.0f, 0.0f, panel, btn -> setAscent(currentAscent() - 1));
        panel.addUIElement(ascentMinusBtn);
        ascentPlusBtn = new ModLabeledButton(" + ", 0.0f, 0.0f, panel, btn -> setAscent(currentAscent() + 1));
        panel.addUIElement(ascentPlusBtn);
        sprintBtn = new ModLabeledButton("Sprint: OFF", 0.0f, 0.0f, panel, btn -> toggleSprint());
        panel.addUIElement(sprintBtn);

        relayLabel = new ModLabel("Relay: CommunicationMod (port 8765)",
                0.0f, 0.0f, panel, l -> { });
        panel.addUIElement(relayLabel);

        ckptLabel = new ModLabel("", 0.0f, 0.0f, panel, l -> { });
        panel.addUIElement(ckptLabel);

        clientBtn = new ModLabeledButton("Start AI client", 0.0f, 0.0f, panel, btn -> toggleClient());
        panel.addUIElement(clientBtn);
        pauseBtn = new ModLabeledButton("Pause AI", 0.0f, 0.0f, panel, btn -> togglePause());
        panel.addUIElement(pauseBtn);
        modelBtn = new ModLabeledButton("Select Model (.pt)", 0.0f, 0.0f, panel, btn -> chooseModelAsync());
        panel.addUIElement(modelBtn);

        clientLabel = new ModLabel("", 0.0f, 0.0f, panel, l -> { });
        panel.addUIElement(clientLabel);
        statusLabel = new ModLabel("", 0.0f, 0.0f, panel, l -> { });
        panel.addUIElement(statusLabel);

        messageLabel = new ModLabel("", 0.0f, 0.0f, panel, l -> { });
        panel.addUIElement(messageLabel);

        hintLabel = new ModLabel("Start auto-plans k@N then starts the run - do NOT click Play manually while planning.",
                0.0f, 0.0f, panel, l -> { });
        hintLabel.color = new Color(0.82f, 0.85f, 0.88f, 1.0f);
        panel.addUIElement(hintLabel);

        footerLabel = new ModLabel("Open/Close: F8 or F7 (or top-bar icon)   |   Python 3.12 + torch, numpy, pyyaml",
                0.0f, 0.0f, panel, l -> { });
        panel.addUIElement(footerLabel);

        refreshLabels();
        layoutPanel();

        Texture badge = null;
        try {
            badge = new Texture("sts1ai_mod/img/badge.png");
        } catch (Exception ignored) {
        }
        if (badge != null) {
            BaseMod.registerModBadge(badge, "STS1AI Live Assistant", "sts1ai",
                    "k@N live assistant panel. Open with F8/F7 or this icon.",
                    panel);
            // Clickable icon in the in-run top bar (relic row) so the panel can be opened mid-run too.
            try {
                Texture topTex = new Texture("sts1ai_mod/img/badge.png");
                TopPanelItem item = new TopPanelItem(topTex, "sts1ai_panel_open") {
                    @Override
                    protected void onClick() {
                        logFile("[topitem] click panelUp=" + (panel != null && panel.isUp));
                        if (panel != null && panel.isUp) closePanel(); else openPanel();
                    }
                };
                BaseMod.addTopPanelItem(item);
            } catch (Throwable t) {
                logFile("[topitem] register FAIL " + t);
            }
        }
        logFile("[init] ready v" + MOD_VERSION + " panel=" + (panel != null) + " badge=" + (badge != null));

        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            Process p = client;
            if (p != null) p.destroy();
        }));

        // Fresh Workshop subscribers have no backend paths yet: extract the bundled backend and
        // wire CommunicationMod automatically in the background (never touches a healthy setup).
        Thread boot = new Thread(this::autoSetupQuietly, "STS1AI-autosetup");
        boot.setDaemon(true);
        boot.start();
    }

    private int currentK() {
        return settings.getInt("k_at", 1);
    }

    private static int clampK(int k) {
        return Math.max(1, Math.min(32, k));
    }

    private void setK(int k) {
        int ck = clampK(k);
        settings = ModSettings.load();
        settings.putInt("k_at", ck);
        settings.save();
        message("Mode set to k@" + ck);
        refreshLabels();
    }

    private void setGames(int g) {
        int cg = Math.max(0, Math.min(999, g));
        settings = ModSettings.load();
        settings.putInt("games", cg);
        settings.save();
        message(cg == 0 ? "Games: infinite (applies on next Start)" : "Games: play " + cg + " then stop (next Start)");
        refreshLabels();
    }

    private void stepGames(int delta) {
        int g = settings.getInt("games", 0);
        int ng;
        if (delta < 0) ng = (g <= 1) ? 0 : g - 1;
        else ng = (g == 0) ? 1 : Math.min(999, g + 1);
        setGames(ng);
    }

    private int currentAscent() {
        return Math.max(0, Math.min(20, settings.getInt("asc", 20)));
    }

    private boolean isSprint() {
        return settings.getInt("climb_to", -1) >= 0;
    }

    private void setAscent(int a) {
        int ca = Math.max(0, Math.min(20, a));
        settings = ModSettings.load();
        settings.putInt("asc", ca);
        settings.save();
        message(isSprint()
                ? "Sprint start: A" + ca + " -> A20 (+1 per win, retry on loss)"
                : "Ascension set to A" + ca + " (applies on next Start)");
        refreshLabels();
    }

    /** Toggle sprint mode: auto-climb from current Ascension up to beating A20. */
    private void toggleSprint() {
        settings = ModSettings.load();
        boolean on = settings.getInt("climb_to", -1) >= 0;
        if (!on) {
            int a = Math.max(0, Math.min(20, settings.getInt("asc", 20)));
            settings.putInt("pre_sprint_asc", a);
            if (a >= 20) a = 0; // enabler at A20: sprint starts over from A0
            settings.putInt("asc", a);
            settings.putInt("climb_to", 20);
            settings.save();
            message("Sprint ON: A" + a + " -> A20, +1 per win, retry on loss, stops when A20 beaten");
        } else {
            int restore = Math.max(0, Math.min(20, settings.getInt("pre_sprint_asc", 20)));
            settings.putInt("asc", restore);
            settings.putInt("climb_to", -1);
            settings.save();
            message("Sprint OFF: fixed Ascension A" + currentAscent());
        }
        refreshLabels();
    }

    private void togglePause() {
        settings = ModSettings.load();
        boolean p = !settings.getBool("paused", false);
        settings.putBool("paused", p);
        settings.save();
        message(p ? "Pause requested: stops before next move" : "Resume requested: AI continues");
        refreshLabels();
    }

    @Override
    public void receivePostUpdate() {
        if (panel == null) return;
        if (panel.isUp) {
            if (Settings.scale != lastScale || Settings.WIDTH != lastWidth || Settings.HEIGHT != lastHeight || !wasPanelUp) {
                layoutPanel();
            }
        }
        wasPanelUp = panel.isUp;

        if (++frames >= 30) {
            frames = 0;
            ModSettings disk = ModSettings.load();
            boolean dirty = false;
            int oldK = settings.getInt("k_at", 1), newK = disk.getInt("k_at", oldK);
            if (newK != oldK) { settings.putInt("k_at", newK); dirty = true; }
            int oldG = settings.getInt("games", 0), newG = disk.getInt("games", oldG);
            if (newG != oldG) { settings.putInt("games", newG); dirty = true; }
            int oldA = settings.getInt("asc", 20), newA = disk.getInt("asc", oldA);
            if (newA != oldA) { settings.putInt("asc", newA); dirty = true; }
            int oldCT = settings.getInt("climb_to", -1), newCT = disk.getInt("climb_to", oldCT);
            if (newCT != oldCT) { settings.putInt("climb_to", newCT); dirty = true; }
            boolean oldP = settings.getBool("paused", false), newP = disk.getBool("paused", oldP);
            if (newP != oldP) { settings.putBool("paused", newP); dirty = true; }
            String oldC = settings.getString("ckpt", ""), newC = disk.getString("ckpt", oldC);
            if (!newC.equals(oldC)) { settings.putString("ckpt", newC); dirty = true; }
            String oldR = settings.getString("root", ""), newR = disk.getString("root", oldR);
            if (!newR.equals(oldR)) { settings.putString("root", newR); dirty = true; }
            if (dirty) refreshLabels();
        }
        boolean alive = client != null && client.isAlive();
        if (frames % 10 == 0 || alive != shownAlive) updateLiveStatus(alive);
        if (alive != shownAlive) refreshLabels();
    }

    @Override
    public void receivePreUpdate() {
        if (panel == null) return;
        if (CardCrawlGame.mainMenuScreen == null) return;

        // F8 = primary hotkey, F7 = backup (some laptop F8 keys need Fn / send a media key).
        // Must be checked before the modSettingsUp guard so the same key can also close the panel.
        if (Gdx.input.isKeyJustPressed(Input.Keys.F8) || Gdx.input.isKeyJustPressed(Input.Keys.F7)) {
            logFile("[hotkey] F7/F8; screen=" + CardCrawlGame.mainMenuScreen.screen
                    + " panelUp=" + panel.isUp + " modSettingsUp=" + BaseMod.modSettingsUp);
            if (panel.isUp) {
                closePanel();
                return;
            }
            if (BaseMod.modSettingsUp || EarlyAccessPopupUp()) return;
            openPanel();
            return;
        }

        // BaseMod only updates/renders registered ModBadges while the vanilla Mods-list
        // screen is active. We can open our panel from any screen (F8/F7/top-bar icon),
        // so drive the panel's widgets ourselves here.
        if (panel.isUp) {
            if (!BaseMod.modSettingsUp) {
                closePanel();
                return;
            }
            try {
                panel.update();
            } catch (Throwable t) {
                logFile("[update] FAIL " + t);
            }
            if (!panel.isUp) {
                // ModPanel.update() closed itself (Esc / modSettingsUp cleared).
                darkenedMainMenu = false;
            }
            return;
        }

        if (BaseMod.modSettingsUp) return;
        if (EarlyAccessPopupUp()) return;

        if (!InputHelper.justClickedLeft) return;
        if (CardCrawlGame.mainMenuScreen.screen == null) return;
        if (CardCrawlGame.mainMenuScreen.screen != getModsListEnum()) return;

        ensureModsReflection();
        if (modsScreenInstanceField == null || modsScrollYField == null) return;
        try {
            Object ms = modsScreenInstanceField.get(null);
            if (ms == null) return;
            int idx = findOurModIndex();
            if (idx < 0) return;
            float scrollY = modsScrollYField.getFloat(ms);
            float scale = Settings.scale;
            float rowTop = -idx * 45.0f * scale + scrollY;
            float bx = 53.0f * scale;
            float by = rowTop - 29.0f * scale;
            float bw = 36.0f * scale;
            float bh = 36.0f * scale;
            float mx = InputHelper.mX;
            float my = InputHelper.mY;
            if (mx >= bx && mx <= bx + bw && my >= by && my <= by + bh) {
                InputHelper.justClickedLeft = false;
                logFile("[badge-click] open panel");
                openPanel();
            }
        } catch (Throwable ignored) {
        }
    }

    private static boolean EarlyAccessPopupUp() {
        try {
            return com.megacrit.cardcrawl.screens.mainMenu.EarlyAccessPopup.isUp;
        } catch (Throwable t) {
            return false;
        }
    }

    private void openPanel() {
        if (panel == null || panel.isUp) return;
        try {
            layoutPanel();
            panel.oldInputProcessor = Gdx.input.getInputProcessor();
            BaseMod.modSettingsUp = true;
            panel.isUp = true;
            panel.onCreate();
            if (inMainMenu()) {
                CardCrawlGame.mainMenuScreen.darken();
                CardCrawlGame.mainMenuScreen.hideMenuButtons();
                if (CardCrawlGame.cancelButton != null) CardCrawlGame.cancelButton.show("Close");
                darkenedMainMenu = true;
            }
            try {
                CardCrawlGame.sound.playA("UI_CLICK_1", -0.1f);
            } catch (Throwable ignored) {
            }
            panelRenderLogged = false;
            logFile("[open] ok screen=" + CardCrawlGame.mainMenuScreen.screen);
        } catch (Throwable t) {
            logFile("[open] FAIL " + t);
            panel.isUp = false;
            BaseMod.modSettingsUp = false;
        }
    }

    /** Close our panel from any screen (hotkey toggle / auto-start). */
    private void closePanel() {
        if (panel == null || !panel.isUp) return;
        panel.isUp = false;
        BaseMod.modSettingsUp = false;
        try {
            if (panel.oldInputProcessor != null) Gdx.input.setInputProcessor(panel.oldInputProcessor);
        } catch (Throwable ignored) {
        }
        try {
            if (darkenedMainMenu && CardCrawlGame.cancelButton != null) CardCrawlGame.cancelButton.hideInstantly();
        } catch (Throwable ignored) {
        }
        try {
            if (darkenedMainMenu && CardCrawlGame.mainMenuScreen != null) CardCrawlGame.mainMenuScreen.lighten();
        } catch (Throwable ignored) {
        }
        darkenedMainMenu = false;
        try {
            if (CardCrawlGame.mainMenuScreen != null && inMainMenu()) {
                // BaseMod panels always live on the main menu; keep the screen enum consistent.
                CardCrawlGame.mainMenuScreen.screen = com.megacrit.cardcrawl.screens.mainMenu.MainMenuScreen.CurScreen.MAIN_MENU;
            }
        } catch (Throwable ignored) {
        }
        logFile("[close] screen=" + (CardCrawlGame.mainMenuScreen == null ? "null" : CardCrawlGame.mainMenuScreen.screen));
    }

    private static Object getModsListEnum() {
        ensureModsReflection();
        return modsListEnum;
    }

    private static void ensureModsReflection() {
        if (modsReflectTried) return;
        modsReflectTried = true;
        try {
            ClassLoader cl = Sts1AiMod.class.getClassLoader();
            Class<?> enumCls = Class.forName("com.evacipated.cardcrawl.modthespire.patches.modsscreen.ModsScreen$Enum", true, cl);
            Field fEnum = enumCls.getDeclaredField("MODS_LIST");
            fEnum.setAccessible(true);
            modsListEnum = fEnum.get(null);

            Class<?> mbCls = Class.forName("com.evacipated.cardcrawl.modthespire.patches.modsscreen.ModMenuButton", true, cl);
            modsScreenInstanceField = mbCls.getDeclaredField("modsScreen");
            modsScreenInstanceField.setAccessible(true);

            Class<?> msCls = Class.forName("com.evacipated.cardcrawl.modthespire.patches.modsscreen.ModsScreen", true, cl);
            modsScrollYField = msCls.getDeclaredField("scrollY");
            modsScrollYField.setAccessible(true);
        } catch (Throwable ignored) {
            modsListEnum = null;
        }
    }

    private int findOurModIndex() {
        if (ourModIndex >= -1) return ourModIndex;
        try {
            ModInfo[] infos = Loader.MODINFOS;
            if (infos != null) {
                for (int i = 0; i < infos.length; i++) {
                    if (infos[i] != null && MOD_ID.equals(infos[i].ID)) {
                        ourModIndex = i;
                        return i;
                    }
                }
            }
            ourModIndex = -1;
        } catch (Throwable ignored) {
            return -1;
        }
        return ourModIndex;
    }

    /** Virtual width (unscaled coordinate units) of a ModLabeledButton. */
    private static float btnWidthV(ModLabeledButton b) {
        try {
            ensureBtnReflect();
            float w = fBtnW.getFloat(b);
            float s = Settings.scale > 0.0001f ? Settings.scale : 1.0f;
            return w / s;
        } catch (Throwable ignored) {
            return 200.0f;
        }
    }

    private static void ensureBtnReflect() throws Exception {
        if (fMiddleWidth != null) return;
        fMiddleWidth = ModLabeledButton.class.getDeclaredField("middle_width");
        fMiddleWidth.setAccessible(true);
        fBtnW = ModLabeledButton.class.getDeclaredField("w");
        fBtnW.setAccessible(true);
        fBtnHb = ModLabeledButton.class.getDeclaredField("hb");
        fBtnHb.setAccessible(true);
        fHbWidth = Hitbox.class.getDeclaredField("width");
        fHbWidth.setAccessible(true);
    }

    /**
     * BaseMod computes ModLabeledButton middle_width/w/hb.width once in its constructor from the
     * initial label. Changing btn.label afterwards leaves a narrow button with overflowing text.
     * Recompute the exact same formula as the constructor and expand the hitbox too.
     */
    private static void refreshButtonWidth(ModLabeledButton b, String label) {
        if (b == null) return;
        try {
            ensureBtnReflect();
            float s = Settings.scale;
            float tw = FontHelper.getSmartWidth(FontHelper.buttonLabelFont, label, 9999.0f, 0.0f);
            float newMiddle = Math.max(tw, 18.0f * s);
            // Exact constructor formula (ButtonLeft=35px, ButtonRight=35px): absolute recompute, no delta drift.
            float newW = 70.0f * s + newMiddle;
            fMiddleWidth.setFloat(b, newMiddle);
            fBtnW.setFloat(b, newW);
            Object hb = fBtnHb.get(b);
            if (hb != null) {
                fHbWidth.setFloat(hb, newW - 2.0f * s);
            }
        } catch (Throwable ignored) {
        }
    }

    private static void setButtonLabel(ModLabeledButton b, String text) {
        if (b == null) return;
        String nt = text == null ? "" : text;
        if (!nt.equals(b.label)) {
            b.label = nt;
        }
        // Always recompute width from current label & current font scale so resolution changes also fit.
        refreshButtonWidth(b, nt);
    }

    private static float labelWidthV(String text) {
        if (text == null || text.isEmpty()) return 0.0f;
        float s = Settings.scale > 0.0001f ? Settings.scale : 1.0f;
        try {
            return FontHelper.getSmartWidth(FontHelper.buttonLabelFont, text, 9999.0f, 0.0f) / s;
        } catch (Throwable ignored) {
            return text.length() * 16.5f;
        }
    }

    /** Truncate with ellipsis so rendered pixel width never exceeds maxWidthV (unscaled units). */
    private static String fitText(String text, float maxWidthV) {
        if (text == null || text.isEmpty()) return "";
        if (maxWidthV <= 10.0f) return "";
        if (labelWidthV(text) <= maxWidthV) return text;
        String suffix = "...";
        float budget = Math.max(1.0f, maxWidthV - labelWidthV(suffix));
        // Binary search max prefix length that fits budget.
        int lo = 0, hi = text.length();
        while (lo < hi) {
            int mid = (lo + hi + 1) >>> 1;
            if (labelWidthV(text.substring(0, mid)) <= budget) lo = mid;
            else hi = mid - 1;
        }
        return text.substring(0, lo) + suffix;
    }

    private void layoutPanel() {
        if (panel == null || titleLabel == null) return;
        float s = Settings.scale;
        if (s <= 0.0001f) s = 1.0f;
        lastScale = Settings.scale;
        lastWidth = Settings.WIDTH;
        lastHeight = Settings.HEIGHT;

        // Verified against ModPanel.renderBg + libGDX SpriteBatch 16-arg draw:
        // panel drawn pixels bottom = OPTION_Y - 376*scale, top = bottom + 752*scale.
        // ModLabel/ModLabeledButton set() multiply input coords by scale, so convert to virtual units.
        float bottomV = Settings.OPTION_Y / s - 376.0f;
        float topV = bottomV + 752.0f;
        float left = 350.0f;
        float rightLimit = 1540.0f; // panel virtual x spans [278, 1642]; inner dark right ~1600
        float maxW = rightLimit - left;

        // Keep every button's graphic width & hitbox in sync with current label and font scale.
        for (int i = 0; i < kButtons.size(); i++) refreshButtonWidth(kButtons.get(i), kButtons.get(i).label);
        refreshButtonWidth(minusBtn, minusBtn.label);
        refreshButtonWidth(plusBtn, plusBtn.label);
        for (int i = 0; i < gButtons.size(); i++) refreshButtonWidth(gButtons.get(i), gButtons.get(i).label);
        refreshButtonWidth(gMinusBtn, gMinusBtn.label);
        refreshButtonWidth(gPlusBtn, gPlusBtn.label);
        refreshButtonWidth(ascentMinusBtn, ascentMinusBtn.label);
        refreshButtonWidth(ascentPlusBtn, ascentPlusBtn.label);
        refreshButtonWidth(sprintBtn, sprintBtn.label);
        refreshButtonWidth(clientBtn, clientBtn.label);
        refreshButtonWidth(pauseBtn, pauseBtn.label);
        refreshButtonWidth(modelBtn, modelBtn.label);

        titleLabel.color = Settings.GOLD_COLOR;
        titleLabel.text = fitText(titleLabel.text, maxW);
        titleLabel.set(left, topV - 58.0f);

        modeLabel.text = fitText(modeText(), maxW);
        modeLabel.set(left, topV - 96.0f);

        float kBtnY = topV - 190.0f;
        float kx = left;
        for (int i = 0; i < kButtons.size(); i++) {
            ModLabeledButton b = kButtons.get(i);
            b.set(kx, kBtnY);
            kx += btnWidthV(b) + 20.0f;
        }
        float kmX = kx + 10.0f;
        minusBtn.set(kmX, kBtnY);
        plusBtn.set(kmX + btnWidthV(minusBtn) + 18.0f, kBtnY);

        info1Label.text = fitText("k@N: 1 greedy + N-1 routes, stop on 1st win. k@1 = greedy.", maxW);
        info1Label.set(left, topV - 226.0f);

        float gBtnY = topV - 314.0f;
        gamesLabel.text = fitText(gamesText(), 185.0f);
        gamesLabel.set(left, gBtnY + 22.0f);
        float gx = Math.max(left + 190.0f, left + labelWidthV(gamesLabel.text) + 28.0f);
        for (int i = 0; i < gButtons.size(); i++) {
            ModLabeledButton b = gButtons.get(i);
            b.set(gx, gBtnY);
            gx += btnWidthV(b) + 20.0f;
        }
        float gmX = gx + 8.0f;
        gMinusBtn.set(gmX, gBtnY);
        gPlusBtn.set(gmX + btnWidthV(gMinusBtn) + 18.0f, gBtnY);

        float aBtnY = topV - 402.0f;
        ascentLabel.text = fitText(ascentText(), 220.0f);
        ascentLabel.set(left, aBtnY + 22.0f);
        float ax2 = Math.max(left + 165.0f, left + labelWidthV(ascentLabel.text) + 28.0f);
        ascentMinusBtn.set(ax2, aBtnY);
        float apX = ax2 + btnWidthV(ascentMinusBtn) + 18.0f;
        ascentPlusBtn.set(apX, aBtnY);
        float spX = apX + btnWidthV(ascentPlusBtn) + 26.0f;
        sprintBtn.set(spX, aBtnY);

        relayLabel.text = fitText(relayLabel.text, maxW);
        relayLabel.set(left, topV - 438.0f);

        ckptLabel.text = fitText(ckptStatusText(), maxW);
        ckptLabel.set(left, topV - 476.0f);

        float actionY = topV - 564.0f;
        float ax = left;
        clientBtn.set(ax, actionY);
        ax += btnWidthV(clientBtn) + 28.0f;
        pauseBtn.set(ax, actionY);
        ax += btnWidthV(pauseBtn) + 28.0f;
        modelBtn.set(ax, actionY);

        clientLabel.text = fitText(clientText(), 330.0f);
        clientLabel.set(left, topV - 600.0f);
        float statusX = left + labelWidthV(clientLabel.text) + 26.0f;
        statusMaxWidthV = Math.max(120.0f, rightLimit - statusX);
        statusLabel.set(statusX, topV - 600.0f);

        messageLabel.text = fitText(lastMessage, maxW);
        messageLabel.set(left, topV - 638.0f);

        hintLabel.text = fitText("Auto-plays after k@N planning. Do NOT click Play manually.", maxW);
        hintLabel.set(left, bottomV + 76.0f);

        footerLabel.text = fitText("Open/Close: F8 or F7 (or top-bar icon)   |   Python 3.12 + torch, numpy, pyyaml", maxW);
        footerLabel.set(left, bottomV + 38.0f);

        refreshStatusLabel();
    }

    private String modeText() {
        int k = currentK();
        if (k <= 1) return "Current mode: k@1  (plain greedy)";
        return "Current mode: k@" + k + "  (1 greedy + " + (k - 1) + " sampled routes)";
    }

    private String gamesText() {
        int g = settings.getInt("games", 0);
        return "Games: " + (g <= 0 ? "inf" : Integer.toString(g));
    }

    private String ascentText() {
        return "Asc: A" + currentAscent();
    }

    private String sprintText() {
        if (isSprint()) return "Sprint: ON (A" + currentAscent() + "->A20)";
        return "Sprint: OFF";
    }

    private void message(String s) {
        lastMessage = s == null ? "" : s;
        if (messageLabel != null) {
            float maxW = 1190.0f;
            messageLabel.text = fitText(lastMessage, maxW);
        }
    }

    private String clientText() {
        boolean paused = settings.getBool("paused", false);
        return "AI client: " + (shownAlive ? "running" : "stopped") + (paused ? " (PAUSED)" : "");
    }

    private String ckptStatusText() {
        String ck = settings.getString("ckpt", "");
        File f = null;
        if (!ck.isEmpty()) {
            f = new File(ck);
            if (!f.isAbsolute()) f = new File(settings.getString("root", ""), ck);
        }
        if (f != null && f.isFile()) {
            return "Model: " + f.getName() + "  (ready)";
        }
        return "Model: not selected - click Select Model (.pt)";
    }

    private void refreshLabels() {
        shownAlive = client != null && client.isAlive();
        boolean paused = settings.getBool("paused", false);
        for (int i = 0; i < kButtons.size(); i++) {
            kButtons.get(i).color = (K_PRESETS[i] == currentK()) ? Settings.GOLD_COLOR : Color.WHITE;
        }
        int curG = settings.getInt("games", 0);
        for (int i = 0; i < gButtons.size(); i++) {
            gButtons.get(i).color = (G_PRESETS[i] == curG || (G_PRESETS[i] == 0 && curG < 0))
                    ? Settings.GOLD_COLOR : Color.WHITE;
        }
        setButtonLabel(clientBtn, shownAlive ? "Stop AI client" : (starting.get() ? "Starting..." : "Start AI client"));
        setButtonLabel(pauseBtn, paused ? "Resume AI" : "Pause AI");
        if (pauseBtn != null) pauseBtn.color = paused ? Settings.GOLD_COLOR : Color.WHITE;
        setButtonLabel(sprintBtn, sprintText());
        if (sprintBtn != null) sprintBtn.color = isSprint() ? Settings.GOLD_COLOR : Color.WHITE;
        layoutPanel();
    }

    private static File statusFile() {
        String base = System.getenv("LOCALAPPDATA");
        if (base == null || base.isEmpty()) base = System.getProperty("user.home", ".");
        return new File(new File(base, "ModTheSpire"), "sts1ai_status.json");
    }

    private boolean isComputePhase() {
        return "loading".equals(livePhase) || "planning".equals(livePhase)
                || "replanning".equals(livePhase) || "starting".equals(livePhase);
    }

    private void refreshStatusLabel() {
        if (statusLabel == null) return;
        boolean alive = client != null && client.isAlive();
        if (!alive || liveText.isEmpty()) {
            statusLabel.text = "";
            statusLabel.color = Color.WHITE;
            return;
        }
        String t = liveText;
        if (isComputePhase() && !"starting".equals(livePhase)) {
            int dots = (int) ((System.currentTimeMillis() / 450L) % 4L);
            StringBuilder sb = new StringBuilder(t);
            for (int i = 0; i < dots; i++) sb.append('.');
            t = sb.toString();
        }
        boolean paused = settings.getBool("paused", false);
        if (paused) t = t + "  [PAUSED]";
        statusLabel.text = fitText(t, statusMaxWidthV);
        statusLabel.color = isComputePhase() ? Settings.GOLD_COLOR : (paused ? Settings.GOLD_COLOR : Color.WHITE);
    }

    private void updateLiveStatus(boolean alive) {
        if (!alive) {
            if (!liveText.isEmpty() || !livePhase.isEmpty()) {
                liveText = "";
                livePhase = "";
            }
            refreshStatusLabel();
            return;
        }
        try {
            ModSettings st = ModSettings.fromFile(statusFile());
            String tok = st.getString("token", "");
            String ph = st.getString("phase", "");
            String tx = st.getString("text", "");
            if (!launchToken.isEmpty() && launchToken.equals(tok) && !tx.isEmpty()) {
                livePhase = ph;
                liveText = tx;
            }
        } catch (Throwable ignored) {
        }
        refreshStatusLabel();
        // Close the settings panel automatically right before the game starts its run.
        if (panel != null && panel.isUp && ("starting".equals(livePhase) || "playing".equals(livePhase))) {
            closePanelForAutoStart();
        }
    }

    private void closePanelForAutoStart() {
        if (panel == null || !panel.isUp) return;
        logFile("[close] auto-start");
        closePanel();
    }

    /** Small floating hint on the left side below the top bar while computing (panel closed). */
    @Override
    public void receivePostRender(SpriteBatch sb) {
        try {
            // BaseMod does not render ModPanels outside the vanilla Mods-list screen, so draw it ourselves.
            if (panel != null && panel.isUp) {
                boolean wasDrawing = sb.isDrawing();
                if (!wasDrawing) sb.begin();
                sb.setColor(Color.WHITE);
                panel.render(sb);
                if (CardCrawlGame.cursor != null) {
                    sb.setColor(Color.WHITE);
                    CardCrawlGame.cursor.render(sb);
                }
                if (!wasDrawing) sb.end();
                if (!panelRenderLogged) {
                    panelRenderLogged = true;
                    logFile("[render] panel drawn screen="
                            + (CardCrawlGame.mainMenuScreen == null ? "null" : CardCrawlGame.mainMenuScreen.screen)
                            + " elems=" + panel.getUIElements().size());
                }
                return;
            }
            Process p = client;
            if (p == null || !p.isAlive() || !isComputePhase() || liveText.isEmpty()) return;
            if (FontHelper.panelNameFont == null) return;

            String text = liveText;
            if (!"starting".equals(livePhase)) {
                int dots = (int) ((System.currentTimeMillis() / 450L) % 4L);
                StringBuilder b = new StringBuilder(text);
                for (int i = 0; i < dots; i++) b.append('.');
                text = b.toString();
            }
            if (text.length() > 62) text = text.substring(0, 62);
            float s = Settings.scale;
            if (s <= 0.0001f) s = 1.0f;

            if (!text.equals(badgeCachedText)) {
                badgeLayout.setText(FontHelper.panelNameFont, text);
                badgeCachedW = badgeLayout.width;
                badgeCachedText = text;
            }
            float padX = 16.0f * s;
            float bh = 40.0f * s;
            float bw = badgeCachedW + padX * 2.0f + 6.0f * s;
            float bx = 20.0f * s;
            float by = Settings.HEIGHT - 72.0f * s - bh;

            if (badgePixel == null) {
                Pixmap pm = new Pixmap(1, 1, Pixmap.Format.RGBA8888);
                pm.setColor(Color.WHITE);
                pm.fill();
                badgePixel = new Texture(pm);
                pm.dispose();
            }

            boolean wasDrawing = sb.isDrawing();
            if (!wasDrawing) sb.begin();
            Gdx.gl.glEnable(GL20.GL_BLEND);
            sb.setColor(0f, 0f, 0f, 0.72f);
            sb.draw(badgePixel, bx, by, bw, bh);
            sb.setColor(0.95f, 0.78f, 0.25f, 0.95f);
            sb.draw(badgePixel, bx, by, 5.0f * s, bh);
            sb.setColor(Color.WHITE);
            FontHelper.renderFont(sb, FontHelper.panelNameFont, text, bx + padX, by + 12.0f * s, Settings.GOLD_COLOR);
            if (!wasDrawing) sb.end();
        } catch (Throwable ignored) {
        }
    }

    private void toggleClient() {
        Process p = client;
        if (p != null && p.isAlive()) {
            p.destroy();
            livePhase = "";
            liveText = "";
            message("AI client stopped");
            refreshLabels();
            return;
        }
        if (!starting.compareAndSet(false, true)) {
            message("AI client is still starting (pre-flight check)...");
            return;
        }
        refreshLabels();
        Thread t = new Thread(this::startClientWithPreflight, "STS1AI-start-client");
        t.setDaemon(true);
        t.start();
    }

    private void startClientWithPreflight() {
        try {
            settings = ModSettings.load();
            ui(() -> message("Checking backend / Python 3.12 environment..."));

            String setupErr = ensureRuntimeReady(settings);
            settings = ModSettings.load();
            if (setupErr != null) {
                ui(() -> { message(setupErr); refreshLabels(); });
                return;
            }
            final File rootDir = new File(settings.getString("root", ""));

            File ckptFile = BackendSetup.findCheckpoint(settings, rootDir);
            if (ckptFile == null) {
                ui(() -> {
                    message("No model .pt: click Select Model (.pt) (or put .pt in checkpoints folder)");
                    refreshLabels();
                });
                return;
            }
            settings.putString("ckpt", ckptFile.getAbsolutePath());
            settings.save();

            String python = settings.getString("python", "");
            ui(() -> message("Verifying torch / numpy / yaml / sts_env..."));
            if (!python.equals(depsCheckedPython) || depsError != null) {
                depsError = BackendSetup.checkPythonDeps(python, rootDir);
                depsCheckedPython = python;
            }
            if (!depsError.isEmpty()) {
                logDiagnostic("Python pre-flight failed: " + depsError);
                ui(() -> {
                    message("Deps missing or bridge error: run py -3.12 -m pip install torch numpy pyyaml");
                    refreshLabels();
                });
                return;
            }

            launchClient(rootDir, python, ckptFile);
        } catch (Throwable t) {
            ui(() -> {
                message("Start failed: " + (t.getMessage() == null ? t.toString() : t.getMessage()));
                refreshLabels();
            });
        } finally {
            starting.set(false);
            ui(this::refreshLabels);
        }
    }

    private void launchClient(File rootDir, String python, File ckptFile) {
        settings = ModSettings.load();
        String character = settings.getString("character", "watcher");
        int k = currentK();
        int startAsc = currentAscent();
        int climbTo = settings.getInt("climb_to", -1);
        // Sprint mode runs until A20 is beaten, so the Games cap does not apply.
        int gamesArg = climbTo >= 0 ? 0 : Math.max(0, settings.getInt("games", 0));

        List<String> cmd = new ArrayList<>();
        cmd.add(python);
        cmd.add("-u");
        cmd.add("-m");
        cmd.add("sts1ai.live.play");
        cmd.add("--ckpt");
        cmd.add(ckptFile.getAbsolutePath());
        cmd.add("--asc");
        cmd.add(Integer.toString(startAsc));
        cmd.add("--games");
        cmd.add(Integer.toString(gamesArg));
        cmd.add("--k_at");
        cmd.add(Integer.toString(k));
        if (climbTo >= 0) {
            cmd.add("--climb_to");
            cmd.add(Integer.toString(climbTo));
        }
        String seed = settings.getString("seed", "");
        if (!seed.isEmpty()) {
            cmd.add("--seed");
            cmd.add(seed);
        }
        if (settings.getBool("auto_resume", true)) cmd.add("--auto_resume");
        cmd.add("--combat_delay");
        cmd.add(Double.toString(settings.getDouble("combat_delay", 0.15)));
        cmd.add("--card_delay");
        cmd.add(Double.toString(settings.getDouble("card_delay", 0.8)));
        cmd.add("--relic_delay");
        cmd.add(Double.toString(settings.getDouble("relic_delay", 0.8)));
        String stateFile = settings.getString("state_file", "");
        if (!stateFile.isEmpty()) {
            File sf = new File(stateFile);
            if (!sf.isAbsolute()) sf = new File(rootDir, stateFile);
            cmd.add("--state_file");
            cmd.add(sf.getAbsolutePath());
        }

        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.directory(rootDir);
        pb.redirectErrorStream(true);
        File logDir = new File(rootDir, "runs/live");
        if (!logDir.isDirectory()) logDir.mkdirs();
        pb.redirectOutput(ProcessBuilder.Redirect.appendTo(new File(logDir, "play_console.log")));
        pb.environment().put("STS1AI_LIB", new File(rootDir, "lib").getAbsolutePath());
        pb.environment().put("PYTHONPATH", rootDir.getAbsolutePath());
        pb.environment().put("STS1AI_CHARACTER", character);
        try {
            launchToken = System.currentTimeMillis() + "_" + ((int) (Math.random() * 1000000));
            pb.environment().put("STS1AI_RUN_TOKEN", launchToken);
            livePhase = "";
            liveText = "";
            client = pb.start();
            final int msgAsc = startAsc, msgClimb = climbTo, msgGames = gamesArg;
            ui(() -> {
                String ascTxt = msgClimb >= 0
                        ? "sprint A" + msgAsc + "->A" + msgClimb
                        : "A" + msgAsc + ", games=" + (msgGames == 0 ? "inf" : msgGames);
                message("AI client started (k@" + k + ", " + ascTxt + ")");
                refreshLabels();
            });
        } catch (IOException e) {
            client = null;
            ui(() -> {
                message("Start failed: " + (e.getMessage() == null ? "unknown error" : e.getMessage()));
                refreshLabels();
            });
        }
    }

    private void chooseModelAsync() {
        Thread t = new Thread(() -> {
            final File[] chosen = new File[1];
            try {
                SwingUtilities.invokeAndWait(() -> {
                    try {
                        UIManager.setLookAndFeel(UIManager.getSystemLookAndFeelClassName());
                    } catch (Exception ignored) {
                    }
                    settings = ModSettings.load();
                    String ck = settings.getString("ckpt", "");
                    File startDir = null;
                    if (!ck.isEmpty()) {
                        File f = new File(ck);
                        startDir = f.getParentFile();
                    }
                    if (startDir == null || !startDir.isDirectory()) {
                        startDir = new File(settings.getString("root", BackendSetup.defaultRoot().getPath()), "checkpoints");
                    }
                    if (!startDir.isDirectory()) startDir = new File(System.getProperty("user.home", "."));

                    JFileChooser fc = new JFileChooser(startDir);
                    fc.setDialogTitle("Select ScryZero model checkpoint (.pt)");
                    fc.setFileFilter(new FileNameExtensionFilter("PyTorch model (*.pt)", "pt"));
                    JFrame topOwner = new JFrame();
                    try {
                        topOwner.setUndecorated(true);
                        topOwner.setAlwaysOnTop(true);
                        topOwner.setLocationRelativeTo(null);
                        topOwner.setVisible(true);
                        topOwner.toFront();
                        topOwner.requestFocus();
                        if (fc.showOpenDialog(topOwner) == JFileChooser.APPROVE_OPTION) {
                            chosen[0] = fc.getSelectedFile();
                        }
                    } finally {
                        topOwner.dispose();
                    }
                });
            } catch (Throwable ignored) {
            }
            if (chosen[0] != null) {
                synchronized (this) {
                    ModSettings s = ModSettings.load();
                    s.putString("ckpt", chosen[0].getAbsolutePath());
                    s.save();
                    settings = s;
                }
                ui(() -> {
                    message("Model set: " + chosen[0].getName());
                    refreshLabels();
                });
            }
        }, "STS1AI-pick-model");
        t.setDaemon(true);
        t.start();
    }

    private void autoSetupQuietly() {
        try {
            Thread.sleep(1500L); // let CommunicationMod finish its own PostInitialize startup first
            settings = ModSettings.load();
            String root = settings.getString("root", "");
            String python = settings.getString("python", "");
            File rootF = root.isEmpty() ? null : new File(root);
            boolean okBackend = BackendSetup.isBackendValid(rootF)
                    && (!BackendSetup.isManagedBackend(rootF) || MOD_VERSION.equals(BackendSetup.readBackendVersion(rootF)));
            boolean okPython = python != null && BackendSetup.isPython312(python);
            String commCmd = BackendSetup.loadProperties(BackendSetup.commConfigFile()).getProperty("command", "");
            if (okBackend && okPython && BackendSetup.isCommCommandSane(commCmd)) {
                ui(this::refreshLabels);
                return;
            }
            String err = ensureRuntimeReady(settings);
            settings = ModSettings.load();
            ui(() -> {
                message(err != null ? err : (ckptStatusText().contains("ready")
                        ? "Auto setup complete. Ready to Start."
                        : "Auto setup done. Click Select Model (.pt) to choose weights."));
                refreshLabels();
            });
        } catch (Throwable ignored) {
        }
    }

    /** Ensures backend files, Python 3.12, run_relay.bat, CommunicationMod config and shared json are ready. */
    private synchronized String ensureRuntimeReady(ModSettings s) {
        try {
            File rootDir0 = new File(s.getString("root", ""));
            boolean externalUserBackend = BackendSetup.isBackendValid(rootDir0) && !BackendSetup.isManagedBackend(rootDir0);
            if (!externalUserBackend) {
                if (!BackendSetup.isBackendValid(rootDir0)) rootDir0 = BackendSetup.defaultRoot();
            }
            final File rootDir = rootDir0;
            boolean managedNeedsExtract = !externalUserBackend
                    && (!BackendSetup.isBackendValid(rootDir) || !MOD_VERSION.equals(BackendSetup.readBackendVersion(rootDir)));
            if (managedNeedsExtract) {
                ui(() -> message("Extracting bundled simulator backend to " + rootDir.getAbsolutePath() + "..."));
                BackendSetup.extractBackend(rootDir);
            }

            String python = s.getString("python", "");
            if (!BackendSetup.isPython312(python)) {
                python = BackendSetup.findPython312(rootDir, s);
            }
            if (python.isEmpty()) {
                s.putString("root", rootDir.getAbsolutePath());
                s.save();
                return "Python 3.12 (64-bit) not found. Install Python 3.12 first, then click Start.";
            }

            String desiredCmd = BackendSetup.writeRelayBat(rootDir, python);
            File cfgFile = BackendSetup.commConfigFile();
            String oldCmd = BackendSetup.loadProperties(cfgFile).getProperty("command", "");
            boolean force = !BackendSetup.isCommCommandSane(oldCmd) || oldCmd.contains("run_relay.bat");
            String relayMsg = BackendSetup.applyCommunicationConfig(cfgFile, desiredCmd, force);

            s.putString("python", python);
            s.putString("root", rootDir.getAbsolutePath().replace('\\', '/'));
            s.putString("library", new File(rootDir, "lib").getAbsolutePath().replace('\\', '/'));
            s.putString("pythonpath", rootDir.getAbsolutePath().replace('\\', '/'));
            String stateFile = s.getString("state_file", "");
            File sf = stateFile.isEmpty() ? null : new File(stateFile);
            if (sf == null || !sf.getAbsolutePath().startsWith(rootDir.getAbsolutePath())) {
                s.putString("state_file", new File(rootDir, "live_settings.json").getAbsolutePath().replace('\\', '/'));
            }
            s.save();
            settings = s;
            logDiagnostic("Backend root=" + rootDir.getAbsolutePath() + " python=" + python + " relay=" + relayMsg);

            if (!relayMsg.startsWith("Relay configured and connected")
                    && !relayMsg.equals("Relay already configured")
                    && !relayMsg.equals("Relay restarted")
                    && !relayMsg.startsWith("Relay restarted")) {
                // Non-fatal: config file is on disk; next game launch will load it even if hot-reload failed.
                ui(() -> {
                    relayLabel.text = "Backend: " + rootDir.getAbsolutePath() + " (restart game if relay not linked)";
                    layoutPanel();
                });
            }
            return null;
        } catch (Throwable t) {
            String m = t.getMessage() == null ? t.toString() : t.getMessage();
            logDiagnostic("ensureRuntimeReady failed: " + m);
            return "Auto setup failed: " + m;
        }
    }

    private void logDiagnostic(String line) {
        try {
            File rootDir = new File(settings.getString("root", BackendSetup.defaultRoot().getPath()));
            File dir = new File(rootDir, "runs/live");
            if (!dir.isDirectory()) dir.mkdirs();
            try (java.io.FileWriter fw = new java.io.FileWriter(new File(dir, "play_console.log"), true)) {
                fw.write("[" + new java.util.Date().toString() + "] [ModPanel] " + line + "\r\n");
            }
        } catch (Exception ignored) {
        }
    }

    private static void ui(Runnable r) {
        try {
            if (Gdx.app != null) {
                Gdx.app.postRunnable(r);
                return;
            }
        } catch (Throwable ignored) {
        }
        r.run();
    }
}
