import assert from "node:assert/strict";
import { chmodSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { after, describe, it } from "node:test";
import {
  configEnv,
  configPath,
  keySource,
  loadConfig,
  mergeEnv,
  type RemoteConfig,
} from "../../src/config.ts";

const roots: string[] = [];

/** A throwaway agent directory; `config.json` is written by the test that needs it. */
function agentDir(): string {
  const dir = mkdtempSync(join(tmpdir(), "zvec-config-"));
  roots.push(dir);
  return dir;
}

function write(agentDirPath: string, body: string, mode = 0o600): string {
  const path = configPath(agentDirPath);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, body);
  chmodSync(path, mode);
  return path;
}

after(() => {
  for (const dir of roots) rmSync(dir, { recursive: true, force: true });
});

describe("loadConfig", () => {
  it("treats a missing file as the normal case", () => {
    const loaded = loadConfig(agentDir());
    assert.equal(loaded.path, null);
    assert.deepEqual(loaded.values, {});
    assert.deepEqual(loaded.problems, []);
  });

  it("reads every field, trimmed", () => {
    const dir = agentDir();
    const path = write(
      dir,
      JSON.stringify({
        embedder: " bailian ",
        apiKey: " sk-test ",
        model: "qwen3.7-text-embedding",
        dim: 1024,
        url: "https://example.test/v1/embeddings",
        timeoutMs: 5000,
      }),
    );
    const loaded = loadConfig(dir);
    assert.equal(loaded.path, path);
    assert.deepEqual(loaded.problems, []);
    assert.deepEqual(loaded.values, {
      embedder: "bailian",
      apiKey: "sk-test",
      model: "qwen3.7-text-embedding",
      dim: 1024,
      url: "https://example.test/v1/embeddings",
      timeoutMs: 5000,
    });
  });

  it("reports a malformed file instead of throwing", () => {
    const dir = agentDir();
    write(dir, "{ not json");
    const loaded = loadConfig(dir);
    assert.deepEqual(loaded.values, {});
    assert.match(loaded.problems.join("\n"), /not valid JSON/);
  });

  it("rejects a file that is not an object", () => {
    const dir = agentDir();
    write(dir, '["bailian"]');
    const loaded = loadConfig(dir);
    assert.deepEqual(loaded.values, {});
    assert.match(loaded.problems.join("\n"), /must hold a JSON object/);
  });

  it("drops fields of the wrong type and says which", () => {
    const dir = agentDir();
    write(dir, JSON.stringify({ apiKey: 42, dim: "1024", timeoutMs: -1 }));
    const loaded = loadConfig(dir);
    assert.deepEqual(loaded.values, {});
    assert.equal(loaded.problems.length, 3);
    assert.match(loaded.problems.join("\n"), /"apiKey"/);
    assert.match(loaded.problems.join("\n"), /"dim"/);
    assert.match(loaded.problems.join("\n"), /"timeoutMs"/);
  });

  it(
    "warns when the key file is readable by others",
    { skip: process.platform === "win32" },
    () => {
      const dir = agentDir();
      write(dir, JSON.stringify({ apiKey: "sk-test" }), 0o644);
      assert.match(loadConfig(dir).problems.join("\n"), /chmod 600/);
    },
  );
});

describe("configEnv", () => {
  it("maps each field onto the variable selectBackend reads", () => {
    const values: RemoteConfig = {
      embedder: "bailian",
      apiKey: "sk-test",
      model: "qwen3.7-text-embedding",
      dim: 1024,
      url: "https://example.test/v1/embeddings",
      timeoutMs: 5000,
    };
    assert.deepEqual(configEnv(values), {
      PI_TOOLS_SEARCH_EMBEDDER: "bailian",
      BAILIAN_API_KEY: "sk-test",
      BAILIAN_EMBED_MODEL: "qwen3.7-text-embedding",
      BAILIAN_EMBED_DIM: "1024",
      BAILIAN_EMBED_URL: "https://example.test/v1/embeddings",
      BAILIAN_EMBED_TIMEOUT_MS: "5000",
    });
  });

  it("leaves unset fields out", () => {
    assert.deepEqual(configEnv({ apiKey: "sk-test" }), { BAILIAN_API_KEY: "sk-test" });
  });
});

describe("mergeEnv", () => {
  it("lets the environment override the file", () => {
    const merged = mergeEnv({ BAILIAN_EMBED_DIM: "768" }, { apiKey: "sk-file", dim: 1024 });
    assert.equal(merged.BAILIAN_API_KEY, "sk-file");
    assert.equal(merged.BAILIAN_EMBED_DIM, "768");
  });

  it("does not let an empty variable shadow the file", () => {
    // CI runners and shells export empty strings; that must not disable a key
    // that is already on disk.
    const merged = mergeEnv({ BAILIAN_API_KEY: "   " }, { apiKey: "sk-file" });
    assert.equal(merged.BAILIAN_API_KEY, "sk-file");
  });

  it("keeps unrelated variables for the rest of the process", () => {
    const merged = mergeEnv({ PATH: "/usr/bin" }, {});
    assert.equal(merged.PATH, "/usr/bin");
  });
});

describe("keySource", () => {
  const loaded = {
    path: "/home/me/.pi/agent/pi-tools-search/config.json",
    values: { apiKey: "sk-file" },
    problems: [],
  };

  it("reports the variable when the environment supplied the key", () => {
    assert.equal(keySource({ BAILIAN_API_KEY: "sk-env" }, loaded), "BAILIAN_API_KEY");
  });

  it("reports the file path otherwise", () => {
    assert.equal(keySource({}, loaded), loaded.path);
  });

  it("reports nothing when no key is configured", () => {
    assert.equal(keySource({}, { path: null, values: {}, problems: [] }), null);
  });
});
