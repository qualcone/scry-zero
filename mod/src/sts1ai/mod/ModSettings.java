package sts1ai.mod;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Flat JSON settings shared with the Python live tools: %LOCALAPPDATA%/ModTheSpire/sts1ai_mod.json */
public final class ModSettings {
    private static final Pattern TOKEN = Pattern.compile(
            "\"([^\"]+)\"\\s*:\\s*(\"(?:[^\"\\\\]|\\\\.)*\"|true|false|-?\\d+(?:\\.\\d+)?)");

    private final Map<String, String> raw = new LinkedHashMap<>();

    public static File file() {
        String base = System.getenv("LOCALAPPDATA");
        if (base == null || base.isEmpty()) base = System.getProperty("user.home", ".");
        return new File(new File(base, "ModTheSpire"), "sts1ai_mod.json");
    }

    public static ModSettings load() {
        return fromFile(file());
    }

    public static ModSettings fromFile(File f) {
        ModSettings s = new ModSettings();
        if (f == null || !f.isFile()) return s;
        try {
            String text = new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8);
            Matcher m = TOKEN.matcher(text);
            while (m.find()) s.raw.put(m.group(1), m.group(2));
        } catch (Exception ignored) {
        }
        return s;
    }

    public void save() {
        File f = file();
        StringBuilder sb = new StringBuilder("{\n");
        int i = 0;
        for (Map.Entry<String, String> e : raw.entrySet()) {
            sb.append("  \"").append(escape(e.getKey())).append("\": ").append(e.getValue());
            if (++i < raw.size()) sb.append(',');
            sb.append('\n');
        }
        sb.append("}\n");
        try {
            File dir = f.getParentFile();
            if (dir != null && !dir.isDirectory()) dir.mkdirs();
            Files.write(f.toPath(), sb.toString().getBytes(StandardCharsets.UTF_8));
        } catch (Exception ignored) {
        }
    }

    private static String escape(String s) {
        return s.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    private static String unquote(String tok) {
        if (tok == null || tok.length() < 2 || tok.charAt(0) != '"') return tok;
        String s = tok.substring(1, tok.length() - 1);
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && i + 1 < s.length()) {
                char n = s.charAt(++i);
                switch (n) {
                    case 'n': sb.append('\n'); break;
                    case 't': sb.append('\t'); break;
                    case 'r': sb.append('\r'); break;
                    default: sb.append(n);
                }
            } else sb.append(c);
        }
        return sb.toString();
    }

    public String getString(String key, String def) {
        String v = raw.get(key);
        return v == null ? def : unquote(v);
    }

    public int getInt(String key, int def) {
        try {
            return Integer.parseInt(unquote(raw.get(key)));
        } catch (Exception e) {
            return def;
        }
    }

    public double getDouble(String key, double def) {
        try {
            return Double.parseDouble(unquote(raw.get(key)));
        } catch (Exception e) {
            return def;
        }
    }

    public boolean getBool(String key, boolean def) {
        String v = raw.get(key);
        if (v == null) return def;
        return "true".equals(v);
    }

    public boolean hasKey(String key) {
        return raw.containsKey(key);
    }

    public void putString(String key, String value) {
        raw.put(key, "\"" + escape(value == null ? "" : value) + "\"");
    }

    public void putInt(String key, int value) {
        raw.put(key, Integer.toString(value));
    }

    public void putDouble(String key, double value) {
        raw.put(key, Double.toString(value));
    }

    public void putBool(String key, boolean value) {
        raw.put(key, value ? "true" : "false");
    }
}
