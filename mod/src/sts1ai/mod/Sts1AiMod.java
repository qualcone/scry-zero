package sts1ai.mod;

import basemod.BaseMod;
import basemod.ModLabel;
import basemod.ModLabeledButton;
import basemod.ModPanel;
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
    private static final String MOD_VERSION = "0.2.1";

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
    private ModLabel messageLabel;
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
        settings = ModSettings.load();
        boolean changed = false;
        if (!settings.hasKey("k_at")) { settings.putInt("k_at", 8); changed = true; }
        if (!settings.hasKey("games")) { settings.putInt("games", 0); changed = true; }
        if (!settings.hasKey("paused")) { settings.putBool("paused", false); changed = true; }
        if (changed) settings.save();

        panel = new ModPanel();

        titleLabel = new ModLabel("STS1AI Live Assistant - Settings", 0.0f, 0.0f, panel, l -> { });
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

        info1Label = new ModLabel("k@N: 1 greedy + N-1 same-seed routes; replay a winner (k@1 = greedy).",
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

        relayLabel = new ModLabel("Relay: CommunicationMod -> sts1ai.live.record.py (port 8765)",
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

        footerLabel = new ModLabel("Open: Mods icon/Config or F8. Needs Python 3.12 + torch/numpy/pyyaml (weights not included).",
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
                    "k@N live assistant panel. Select this mod and click Config, or click its icon.",
                    panel);
        }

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
        return settings.getInt("k_at", 8);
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
            int oldK = settings.getInt("k_at", 8), newK = disk.getInt("k_at", oldK);
            if (newK != oldK) { settings.putInt("k_at", newK); dirty = true; }
            int oldG = settings.getInt("games", 0), newG = disk.getInt("games", oldG);
            if (newG != oldG) { settings.putInt("games", newG); dirty = true; }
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
        if (panel == null || BaseMod.modSettingsUp) return;
        if (CardCrawlGame.mainMenuScreen == null || CardCrawlGame.mainMenuScreen.screen == null) return;
        if (EarlyAccessPopupUp()) return;

        if (Gdx.input.isKeyJustPressed(Input.Keys.F8)) {
            openPanel();
            return;
        }

        if (!InputHelper.justClickedLeft) return;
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
        layoutPanel();
        panel.oldInputProcessor = Gdx.input.getInputProcessor();
        BaseMod.modSettingsUp = true;
        panel.isUp = true;
        panel.onCreate();
        if (CardCrawlGame.mainMenuScreen.screen != getModsListEnum()) {
            CardCrawlGame.mainMenuScreen.darken();
            CardCrawlGame.mainMenuScreen.hideMenuButtons();
            CardCrawlGame.cancelButton.show("Close");
        }
        try {
            CardCrawlGame.sound.playA("UI_CLICK_1", -0.1f);
        } catch (Throwable ignored) {
        }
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

    private void layoutPanel() {
        float s = Settings.scale;
        if (s <= 0.0001f) s = 1.0f;
        lastScale = Settings.scale;
        lastWidth = Settings.WIDTH;
        lastHeight = Settings.HEIGHT;

        float bottomV = (Settings.OPTION_Y - 376.0f) / s;
        float topV = bottomV + 752.0f;
        float x = 385.0f;

        titleLabel.set(x, topV - 122.0f);
        modeLabel.set(x, topV - 172.0f);

        float kBtnY = topV - 256.0f;
        for (int i = 0; i < kButtons.size(); i++) {
            kButtons.get(i).set(x + i * 138.0f, kBtnY);
        }
        minusBtn.set(x + 5 * 138.0f + 15.0f, kBtnY);
        plusBtn.set(x + 5 * 138.0f + 130.0f, kBtnY);

        info1Label.set(x, topV - 296.0f);

        float gBtnY = topV - 395.0f;
        gamesLabel.set(x, gBtnY + 24.0f);
        for (int i = 0; i < gButtons.size(); i++) {
            gButtons.get(i).set(x + 175.0f + i * 110.0f, gBtnY);
        }
        gMinusBtn.set(x + 745.0f, gBtnY);
        gPlusBtn.set(x + 860.0f, gBtnY);

        ckptLabel.set(x, topV - 444.0f);
        float actionY = topV - 540.0f;
        clientBtn.set(x, actionY);
        pauseBtn.set(x + 245.0f, actionY);
        modelBtn.set(x + 490.0f, actionY);
        clientLabel.set(x, topV - 588.0f);
        statusLabel.set(x + 310.0f, topV - 588.0f);
        messageLabel.set(x, topV - 624.0f);
        relayLabel.set(x, topV - 660.0f);
        footerLabel.set(x, bottomV + 50.0f);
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

    private void message(String s) {
        if (s != null && s.length() > 88) s = s.substring(0, 88);
        lastMessage = s == null ? "" : s;
        if (messageLabel != null) messageLabel.text = lastMessage;
    }

    private String ckptStatusText() {
        String ck = settings.getString("ckpt", "");
        File f = null;
        if (!ck.isEmpty()) {
            f = new File(ck);
            if (!f.isAbsolute()) f = new File(settings.getString("root", ""), ck);
        }
        if (f != null && f.isFile()) {
            String name = f.getName();
            if (name.length() > 44) name = name.substring(0, 20) + "..." + name.substring(name.length() - 20);
            return "Model: " + name + "  (ready)";
        }
        return "Model: not selected - click Select Model (.pt) or drop .pt in checkpoints folder";
    }

    private void refreshLabels() {
        shownAlive = client != null && client.isAlive();
        boolean paused = settings.getBool("paused", false);
        if (modeLabel != null) modeLabel.text = modeText();
        if (gamesLabel != null) gamesLabel.text = gamesText();
        if (ckptLabel != null) ckptLabel.text = ckptStatusText();
        for (int i = 0; i < kButtons.size(); i++) {
            kButtons.get(i).color = (K_PRESETS[i] == currentK()) ? Settings.GOLD_COLOR : Color.WHITE;
        }
        int curG = settings.getInt("games", 0);
        for (int i = 0; i < gButtons.size(); i++) {
            gButtons.get(i).color = (G_PRESETS[i] == curG || (G_PRESETS[i] == 0 && curG < 0))
                    ? Settings.GOLD_COLOR : Color.WHITE;
        }
        if (clientLabel != null) {
            clientLabel.text = "AI client: " + (shownAlive ? "running" : "stopped") + (paused ? " (PAUSED)" : "");
        }
        if (clientBtn != null) clientBtn.label = shownAlive ? "Stop AI client" : (starting.get() ? "Starting..." : "Start AI client");
        if (pauseBtn != null) {
            pauseBtn.label = paused ? "Resume AI" : "Pause AI";
            pauseBtn.color = paused ? Settings.GOLD_COLOR : Color.WHITE;
        }
        if (messageLabel != null) messageLabel.text = lastMessage;
        refreshStatusLabel();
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
        if (t.length() > 68) t = t.substring(0, 68);
        statusLabel.text = t;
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
        panel.isUp = false;
        BaseMod.modSettingsUp = false;
        try {
            if (panel.oldInputProcessor != null) Gdx.input.setInputProcessor(panel.oldInputProcessor);
        } catch (Throwable ignored) {
        }
        try {
            if (CardCrawlGame.cancelButton != null) CardCrawlGame.cancelButton.hide();
        } catch (Throwable ignored) {
        }
        try {
            if (CardCrawlGame.mainMenuScreen != null) CardCrawlGame.mainMenuScreen.lighten();
        } catch (Throwable ignored) {
        }
    }

    /** Small floating hint on the left side below the top bar while computing (panel closed). */
    @Override
    public void receivePostRender(SpriteBatch sb) {
        try {
            if (panel != null && panel.isUp) return;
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

        List<String> cmd = new ArrayList<>();
        cmd.add(python);
        cmd.add("-u");
        cmd.add("-m");
        cmd.add("sts1ai.live.play");
        cmd.add("--ckpt");
        cmd.add(ckptFile.getAbsolutePath());
        cmd.add("--asc");
        cmd.add(Integer.toString(settings.getInt("asc", 20)));
        cmd.add("--games");
        cmd.add(Integer.toString(settings.getInt("games", 0)));
        cmd.add("--k_at");
        cmd.add(Integer.toString(k));
        int climbTo = settings.getInt("climb_to", -1);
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
            int g = settings.getInt("games", 0);
            ui(() -> {
                message("AI client started (k@" + k + ", games=" + (g == 0 ? "inf" : g) + ")");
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
                    fc.setDialogTitle("Select STS1AI model checkpoint (.pt)");
                    fc.setFileFilter(new FileNameExtensionFilter("PyTorch model (*.pt)", "pt"));
                    if (fc.showOpenDialog(null) == JFileChooser.APPROVE_OPTION) {
                        chosen[0] = fc.getSelectedFile();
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
                ui(() -> relayLabel.text = "Backend: " + rootDir.getAbsolutePath() + " (restart game once if relay not linked)");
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
