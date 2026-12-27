package sts1ai.mod;

import java.io.*;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.*;
import java.util.concurrent.*;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * Pure-JDK backend deployment / environment detection helpers for STS1AI Live Assistant.
 * Deliberately free of libGDX/BaseMod imports so it can be unit-tested from a plain console.
 *
 * Workshop builds embed sts1ai_mod/backend.zip (python package + sts_env pyd, NO model weights)
 * inside the mod jar. On first run we extract it to a space-free folder because
 * CommunicationMod splits its `command=` string with `.split("\\s+")` (quotes do not help).
 */
public final class BackendSetup {
    public static final String BUNDLED_PYD = "lib/sts_env.cp312-win_amd64.pyd";
    public static final String PLAY_PY = "sts1ai/live/play.py";
    public static final String RECORD_PY = "sts1ai/live/record.py";

    private BackendSetup() {}

    public static String localAppData() {
        String base = System.getenv("LOCALAPPDATA");
        if (base == null || base.isEmpty()) base = System.getProperty("user.home", ".");
        return base;
    }

    public static File commConfigFile() {
        return new File(new File(localAppData(), "ModTheSpire/CommunicationMod"), "config.properties");
    }

    /** Space-free default location for the auto-extracted backend. */
    public static File defaultRoot() {
        String pub = System.getenv("PUBLIC");
        File cand = new File(pub != null && !pub.isEmpty() ? pub : "C:/Users/Public", "STS1AI_live");
        if (!cand.getAbsolutePath().contains(" ")) return cand;
        File fallback = new File("C:/STS1AI_live");
        return fallback;
    }

    public static boolean isBackendValid(File rootDir) {
        if (rootDir == null || !rootDir.isDirectory()) return false;
        return new File(rootDir, BUNDLED_PYD).isFile()
                && new File(rootDir, PLAY_PY).isFile()
                && new File(rootDir, RECORD_PY).isFile();
    }

    /** Extract the embedded backend zip into rootDir (never overwrites live_settings.json or *.pt). */
    public static void extractBackend(File rootDir) throws IOException {
        if (rootDir == null) throw new IOException("null backend root");
        if (!rootDir.isDirectory() && !rootDir.mkdirs()) {
            throw new IOException("Cannot create folder: " + rootDir.getAbsolutePath());
        }
        String canonicalRoot = rootDir.getCanonicalPath() + File.separator;
        InputStream raw = BackendSetup.class.getResourceAsStream("/sts1ai_mod/backend.zip");
        if (raw == null) throw new IOException("backend.zip missing inside mod jar (broken build)");
        int count = 0;
        try (ZipInputStream zin = new ZipInputStream(raw)) {
            ZipEntry e;
            byte[] buf = new byte[65536];
            while ((e = zin.getNextEntry()) != null) {
                String name = e.getName().replace('\\', '/');
                if (name.contains("..") || name.startsWith("/") || name.contains("__pycache__") || name.endsWith(".pyc")) {
                    continue;
                }
                File out = new File(rootDir, name).getCanonicalFile();
                if (!out.getPath().startsWith(canonicalRoot)) continue; // zip-slip guard
                if (e.isDirectory()) {
                    out.mkdirs();
                    continue;
                }
                if (name.equals("live_settings.json") && out.isFile()) continue; // preserve climb progress
                if (name.toLowerCase(Locale.ROOT).endsWith(".pt")) continue;      // weights are never shipped here
                File parent = out.getParentFile();
                if (parent != null) parent.mkdirs();
                try (FileOutputStream fos = new FileOutputStream(out)) {
                    int n;
                    while ((n = zin.read(buf)) != -1) fos.write(buf, 0, n);
                }
                count++;
            }
        }
        if (count == 0) throw new IOException("backend.zip extracted 0 files");
        // Marker distinguishing Mod-managed extraction from a user's own external backend folder.
        Files.write(new File(rootDir, ".sts1ai_managed").toPath(), "managed".getBytes(StandardCharsets.UTF_8));
    }

    public static boolean isManagedBackend(File rootDir) {
        return rootDir != null && new File(rootDir, ".sts1ai_managed").isFile();
    }

    public static String readBackendVersion(File rootDir) {
        try {
            File vf = new File(rootDir, "BACKEND_VERSION");
            if (!vf.isFile()) return "";
            String s = new String(Files.readAllBytes(vf.toPath()), StandardCharsets.UTF_8).trim();
            int nl = s.indexOf('\n');
            return nl >= 0 ? s.substring(0, nl).trim() : s;
        } catch (Exception e) {
            return "";
        }
    }

    public static boolean isPython312(String pythonExe) {
        if (pythonExe == null || pythonExe.isEmpty() || !new File(pythonExe).isFile()) return false;
        try {
            Result r = runCapture(Arrays.asList(pythonExe, "--version"), 8, null, null);
            return r.output.contains("Python 3.12");
        } catch (Exception e) {
            return false;
        }
    }

    /** Locate a working 64-bit Python 3.12 interpreter; prefers a venv inside rootDir, then settings/PATH. */
    public static String findPython312(File rootDir, ModSettings settings) {
        String fromVenv = rootDir == null ? "" : new File(rootDir, ".venv/Scripts/python.exe").getAbsolutePath();
        if (isPython312(fromVenv)) return new File(fromVenv).getAbsolutePath();

        String configured = settings == null ? "" : settings.getString("python", "");
        if (isPython312(configured)) return new File(configured).getAbsolutePath();

        // Windows Python launcher: py -3.12 gives exact python.exe path even if Python is not on PATH.
        try {
            Result r = runCapture(Arrays.asList("py", "-3.12", "-c",
                    "import sys; print(sys.executable)"), 12, null, null);
            if (r.exitCode == 0) {
                String[] lines = r.output.split("\\R");
                for (int i = lines.length - 1; i >= 0; i--) {
                    String line = lines[i].trim();
                    if (line.toLowerCase(Locale.ROOT).endsWith("python.exe") && isPython312(line)) {
                        return new File(line).getAbsolutePath();
                    }
                }
            }
        } catch (Exception ignored) {
        }

        // PATH candidates (skips WindowsApps execution-alias stubs, which fail the version check).
        try {
            Result r = runCapture(Arrays.asList("cmd.exe", "/c", "where python"), 10, null, null);
            for (String line : r.output.split("\\R")) {
                String p = line.trim();
                if (p.toLowerCase(Locale.ROOT).endsWith(".exe") && isPython312(p)) {
                    return new File(p).getAbsolutePath();
                }
            }
        } catch (Exception ignored) {
        }
        return "";
    }

    /**
     * Pre-flight check for running play.py: torch, numpy, yaml, and the compiled sts_env bridge.
     * Returns "" on success, or a human-readable error summary on failure.
     */
    public static String checkPythonDeps(String python, File rootDir) {
        File lib = new File(rootDir, "lib").getAbsoluteFile();
        String code = "import sys; sys.path.insert(0, " + pyQuote(lib.getPath()) + "); "
                + "import torch, numpy, yaml; import sts_env; assert sts_env.HAS_LIVE";
        try {
            Result r = runCapture(Arrays.asList(python, "-c", code), 60, rootDir, null);
            if (r.exitCode == 0) return "";
            String summary = lastUsefulLine(r.output);
            return summary.isEmpty() ? "python dependency check exited " + r.exitCode : summary;
        } catch (Exception e) {
            return e.getMessage() == null ? "python dependency check failed" : e.getMessage();
        }
    }

    private static String pyQuote(String s) {
        return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'";
    }

    private static String lastUsefulLine(String out) {
        String found = "";
        for (String l : out.split("\\R")) {
            String t = l.trim();
            if (!t.isEmpty()) found = t;
            if (t.contains("Error") || t.contains("error")) found = t;
        }
        return found.length() > 160 ? found.substring(found.length() - 160) : found;
    }

    /** Writes a wrapper .bat so python paths with spaces still work with CommunicationMod's split("\\s+"). */
    public static String writeRelayBat(File rootDir, String pythonExe) throws IOException {
        File rootAbs = rootDir.getCanonicalFile();
        String r = rootAbs.getAbsolutePath();
        if (r.contains(" ")) {
            throw new IOException("Backend path must not contain spaces: " + r);
        }
        File bat = new File(rootAbs, "run_relay.bat");
        String body = "@echo off\r\n"
                + "setlocal\r\n"
                + "set \"PYTHONPATH=" + r + "\"\r\n"
                + "set \"STS1AI_LIB=" + r + "\\lib\"\r\n"
                + "cd /d \"" + r + "\"\r\n"
                + "\"" + pythonExe + "\" \"" + r + "\\sts1ai\\live\\record.py\"\r\n";
        Files.write(bat.toPath(), body.getBytes(StandardCharsets.UTF_8));
        return "cmd.exe /c " + bat.getAbsolutePath();
    }

    public static Properties loadProperties(File f) {
        Properties p = new Properties();
        if (f != null && f.isFile()) {
            try (InputStream in = new FileInputStream(f)) {
                p.load(in);
            } catch (IOException ignored) {
            }
        }
        return p;
    }

    /** True if CommunicationMod's command references an existing record.py (i.e. relay is configured). */
    public static boolean isCommCommandSane(String command) {
        if (command == null || command.trim().isEmpty()) return false;
        for (String tok : command.trim().split("\\s+")) {
            String clean = tok.replace("\"", "").toLowerCase(Locale.ROOT);
            String orig = tok.replace("\"", "");
            if ((clean.endsWith("record.py") || clean.endsWith("run_relay.bat")) && new File(orig).isFile()) {
                return true;
            }
        }
        return false;
    }

    /**
     * Writes config.properties and, when inside the game, updates CommunicationMod's in-memory
     * SpireConfig and (re)starts its external process if the command changed or process is dead.
     * Must be called from a background thread (startExternalProcess blocks on handshake).
     */
    public static String applyCommunicationConfig(File cfgFile, String desiredCommand, boolean forceWrite) {
        String oldCmd = loadProperties(cfgFile).getProperty("command", "");
        boolean needWrite = forceWrite || !isCommCommandSane(oldCmd);

        // Also make sure runAtGameStart=true on disk if file exists.
        Properties disk = loadProperties(cfgFile);
        if (!"true".equalsIgnoreCase(disk.getProperty("runAtGameStart", ""))) needWrite = true;

        if (needWrite) {
            try {
                File parent = cfgFile.getParentFile();
                if (parent != null) parent.mkdirs();
                if (cfgFile.isFile() && !oldCmd.equals(desiredCommand)) {
                    File bak = new File(cfgFile.getParentFile(), "config.properties.sts1ai.bak");
                    if (!bak.exists()) Files.copy(cfgFile.toPath(), bak.toPath());
                }
                disk.setProperty("command", desiredCommand);
                disk.setProperty("runAtGameStart", "true");
                try (OutputStream os = new FileOutputStream(cfgFile)) {
                    disk.store(os, "STS1AI Live Assistant - relay config");
                }
            } catch (IOException e) {
                return "Config file write failed: " + e.getMessage();
            }
        }

        // In-memory refresh inside the running game (best effort; skipped in standalone tests).
        try {
            ClassLoader cl = BackendSetup.class.getClassLoader();
            Class<?> cmClass = Class.forName("communicationmod.CommunicationMod", true, cl);
            Field cfgField = cmClass.getDeclaredField("communicationConfig");
            cfgField.setAccessible(true);
            Object cfg = cfgField.get(null);

            Field lf = cmClass.getDeclaredField("listener");
            lf.setAccessible(true);
            Process listener = (Process) lf.get(null);
            boolean dead = listener == null || !listener.isAlive();

            if (needWrite) {
                if (cfg != null) {
                    cfg.getClass().getMethod("setString", String.class, String.class).invoke(cfg, "command", desiredCommand);
                    cfg.getClass().getMethod("setBool", String.class, boolean.class).invoke(cfg, "runAtGameStart", true);
                    cfg.getClass().getMethod("save").invoke(cfg);
                }
                Method m = cmClass.getDeclaredMethod("startExternalProcess");
                m.setAccessible(true);
                boolean ok = Boolean.TRUE.equals(m.invoke(null));
                return ok ? "Relay configured and connected" : "Relay config saved; restart game once if not connected";
            }

            if (dead) {
                Method m = cmClass.getDeclaredMethod("startExternalProcess");
                m.setAccessible(true);
                boolean ok = Boolean.TRUE.equals(m.invoke(null));
                return ok ? "Relay restarted" : "Relay restart failed; check CommunicationMod settings";
            }
            return "Relay already configured";
        } catch (ClassNotFoundException e) {
            return "Relay config written (applies next game start)";
        } catch (Throwable t) {
            return "Relay config saved (hot-reload skipped; restart game once)";
        }
    }

    public static File findCheckpoint(ModSettings settings, File rootDir) {
        String ck = settings.getString("ckpt", "");
        if (!ck.isEmpty()) {
            File f = new File(ck);
            if (!f.isAbsolute() && rootDir != null) f = new File(rootDir, ck);
            if (f.isFile()) return f.getAbsoluteFile();
        }
        File ckDir = new File(rootDir, "checkpoints");
        File[] pts = ckDir.listFiles((dir, name) -> name.toLowerCase(Locale.ROOT).endsWith(".pt") && new File(dir, name).isFile());
        if (pts == null || pts.length == 0) return null;
        Arrays.sort(pts, Comparator.comparingLong(File::lastModified).reversed());
        return pts[0].getAbsoluteFile();
    }

    private static final class Result {
        final int exitCode;
        final String output;
        Result(int exitCode, String output) { this.exitCode = exitCode; this.output = output; }
    }

    private static Result runCapture(List<String> cmd, int timeoutSec, File cwd, Map<String, String> env) throws Exception {
        ProcessBuilder pb = new ProcessBuilder(cmd).redirectErrorStream(true);
        if (cwd != null) pb.directory(cwd);
        if (env != null) pb.environment().putAll(env);
        final Process p = pb.start();
        ExecutorService readerPool = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "sts1ai-proc-reader");
            t.setDaemon(true);
            return t;
        });
        Future<String> future = readerPool.submit(() -> {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[4096];
            int n;
            try (InputStream in = p.getInputStream()) {
                while ((n = in.read(buf)) != -1) {
                    bos.write(buf, 0, n);
                    if (bos.size() > 65536) break; // plenty for diagnostics
                }
            } catch (IOException ignored) {
            }
            return new String(bos.toByteArray(), StandardCharsets.UTF_8);
        });
        try {
            String out = future.get(timeoutSec, TimeUnit.SECONDS);
            boolean exited = p.waitFor(timeoutSec, TimeUnit.SECONDS);
            if (!exited) {
                p.destroyForcibly();
                return new Result(-1, out + "\n(process timed out)");
            }
            return new Result(p.exitValue(), out);
        } catch (TimeoutException te) {
            p.destroyForcibly();
            future.cancel(true);
            return new Result(-1, "timed out after " + timeoutSec + "s");
        } finally {
            readerPool.shutdownNow();
        }
    }
}
