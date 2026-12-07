<p align="right">
  <a href="./README.md">English</a> | 中文
</p>

<div align="center">

# pi-tools-search

**给 [Pi](https://github.com/earendil-works/pi) 编码智能体用的混合检索扩展：直接替换内置的 `tool_search`，不只比关键词，语义和字面一起排，底层是 [zvec](https://github.com/alibaba/zvec)。**

<p>
  <a href="https://www.npmjs.com/package/@zvec/pi-tools-search"><img src="https://img.shields.io/npm/v/@zvec/pi-tools-search.svg" alt="npm version" /></a>
  <a href="https://github.com/zvec-ai/pi-tools-search/actions/workflows/ci.yml"><img src="https://github.com/zvec-ai/pi-tools-search/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="Apache 2.0 license" /></a>
  <img src="https://img.shields.io/badge/Pi%20package-ready-8A2BE2" alt="Pi package" />
</p>

<p>
  <a href="#why">💫 <strong>为什么</strong></a> |
  <a href="#how-it-works">🧠 <strong>工作原理</strong></a> |
  <a href="#install">🚀 <strong>安装</strong></a> |
  <a href="#configuration">⚙️ <strong>配置</strong></a> |
  <a href="#benchmarks">📊 <strong>基准测试</strong></a> |
  <a href="#community">🤝 <strong>社区</strong></a>
</p>

</div>

Pi 自带的 `tool_search` 用 Okapi BM25 给延迟加载和 MCP 工具排序。BM25 快，也不装依赖，
但它只认字面重合：查询和工具描述得有共同的词。换个说法，或者用和描述不同的语言提问，
它就什么都搜不到。

`pi-tools-search` 注册的还是那个工具，名字、`model-only` 暴露方式、`reachesTools: "all"`、
参数都和内置的一致，只是把排序换成了混合检索：稠密向量管语义，zvec 自带的 BM25 全文索引管字面，
两路融合，存和查都走 [zvec](https://github.com/alibaba/zvec)。智能体的主循环一行不用改，
模型照旧调 `tool_search`，拿到的工具更准。

<a id="why"></a>

## 💫 为什么

- **该加载的工具更容易被选中。** 在 1,094 个工具的语料上，模型一次能看到的 top-1 / top-4 / top-8
  候选里出现正确工具的比例，比 Pi 的 BM25 分别高 9.1 / 9.2 / 9.2 个百分点，配对 bootstrap 检验显著
  （胜/负 259/103、199/41、174/16）。这是默认 `bekko` 的成绩（61.5 / 83.7 / 90.8）；后面表格里
  384 维 MiniLM 的口径是 62.8 / 85.7 / 91.5。`tool_search` 做的事就是一次把 top-k 声明给模型，
  这几项指标正好对应它能看到什么。
- **中文能搜到英文工具。** 中文查询走稠密通道，能命中英文描述。Pi 1.5.0 的分词器已经会把中文切成词，
  BM25 不再对非拉丁文字视而不见；但它仍然要求查询和描述共用一个词，中文提问对英文描述没有这种词。
  默认的 `bekko` 词表是 20 万 WordPiece、覆盖 40 种语言，中文开箱即用；`EMBED_MODEL=potion`
  （静态表，不依赖原生运行时，要显式切换）是唯一词表里没有中文的模型，见「选择模型」。
- **把延迟加载省下的 token 真的省下来。** 200 个工具全部声明，每轮约 3.4 万 prompt token；
  `tool_search` 不管语料多大都只占约 855（−97.5%）。这个扩展做的是让被加载的那几个更可能是对的。
- **只换排序器，别的不动。** 工具名和语义一致，提示词、MCP server、智能体代码都不用改。想和基线比，
  随时 `PI_TOOLS_SEARCH=off` 退回 BM25。
- **默认全在本地。** 默认模型是查表，不是 Transformer：256 维 INT8 权重用 `onnxruntime-node`
  在进程里跑，权重和索引都留在本机，除第一次下载模型外不联网。设 `PI_TOOLS_SEARCH_EMBEDDER=bailian` 可以把
  稠密侧换成百炼的 Qwen，同一语料上 R@1/4/8 是 74.8% / 93.5% / 97.1%，代价是一个 API key、
  每次检索一次网络往返，以及工具描述出本机。

<a id="how-it-works"></a>

## 🧠 工作原理

```
用户提问 ─▶ tool_search(query)
                  │
                  ▼
        ┌─────────────────────────┐   懒加载，以「语料签名」为键
        │  构建 / 复用 zvec 索引    │   (对索引版本 + model id + 每个工具做 FNV-1a)
        └─────────────────────────┘
                  │
       ┌──────────┴───────────┐
       ▼                      ▼
   两个稠密视图            词法通道
   bekko (256维)           zvec FTS (BM25)
   全文 / 仅属性名        词干化词项索引
       └──────────┬───────────┘
                  ▼
      各自 min-max 归一化，融合 0.2·全文 + 0.4·属性名 + 0.4·词法
                  ▼
             top-k 工具名 ─▶ pi.setActiveTools(...) ─▶ 下一次模型调用
```

- **文档里留着工具名。** 每个工具渲染成 `name name_words description schema`，有 namespace 的
  再加上它的名称、描述和说明——Pi 文档构造器放进 `text` 的内容全在，另外多了工具名。Pi 1.5.0 把
  工具名拎出来放进单独一个字段、权重 3 倍，namespace 也另放一个字段；zvec 的 FTS 只有一个文本字段，
  没有这种通道，所以名字得留在文档里，不然信号比 Pi 少。基准 harness 同时导入 Pi 的 ranker 和
  文档构造器逐条比对：这 1,094 个工具都没有 namespace，文本差异只有这一个名字前缀。
- **索引按语料签名懒加载。** 第一次检索时建，之后跨轮复用。缓存键是一个签名，覆盖索引格式版本、
  向量模型 id，以及每个可检索工具的 id 和文本（排序后计算，注册顺序变了不会重建）。只有这些真的
  变了才重建，比如某个 MCP server 晚连上；只是加载了某个工具不会。
- **三路打分，合成一个分数。** 稠密向量管语义，zvec 的 BM25 全文索引（带词干化）管 `send_email`
  这类字面。稠密侧对同一个工具跑两遍：一遍完整文档，一遍保留属性名、去掉每个属性的 `description`。
  均值池化的向量分不清属性说明和工具自己的描述，而字段名一个词就一个意思。每路先 min-max 归一化，
  再按 `0.2·完整 + 0.4·属性名 + 0.4·词法` 相加（关掉第二视图是 `0.5/0.5`），并且只在真有命中的
  那几路上重新归一。最后这条正是融合放在这边、而不交给 zvec `multiQuerySync` 的原因：它的原生
  `weighted` reranker 按解析式归一化每一路、权重照原样相乘，没法把空的那一路摘掉。两者接近，
  但不是同一个排序——200 条 BFCL query、生产候选池下，top1 一致 96%，top-8 完整顺序一致 15%
  （`benchmarks/run_native_rerank.ts`）。
- **坏了就降级。** zvec 加载不了或查询报错，退回内置的 BM25 ranker；全文查询一个词都没命中，
  退成只用稠密。建索引失败也不影响 `tool_search`，日志记一行，照样用 BM25 回答。
- **一个 ranker，六种 embedder。** `PI_TOOLS_SEARCH_EMBEDDER` 决定稠密侧：五个本地模型（`EMBED_MODEL` 选）
  或百炼的 `qwen3.7-text-embedding`（1024 维，要手动开）。每个后端带着为它调好的前缀（Qwen3 只给
  查询加，EmbeddingGemma 查询和文档都加，默认的 bekko 都不加）和融合权重（两个最强的稠密通道用
  `0.70/0.15/0.15`，其余 `0.20/0.40/0.40`）。模型 id 和文档前缀都进索引签名，所以每套后端各占一个
  store，来回切换不用重建；磁盘上只留最新的 `PI_TOOLS_SEARCH_KEEP`（默认 5）份，够 A/B 两边
  来回切。远程建索引失败会退回本地重建一次，远程查询失败和其它失败一样降到 BM25。

<a id="install"></a>

## 🚀 安装

`pi-tools-search` 是一个 [Pi package](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/packages.md)。
可从 npm、git 或本地路径安装：

```bash
# 从 npm
pi install npm:@zvec/pi-tools-search

# 从 git
pi install git:github.com/zvec-ai/pi-tools-search

# 从本地检出
git clone https://github.com/zvec-ai/pi-tools-search.git
cd pi-tools-search && npm install
pi install ./pi-tools-search
```

只想临时试用一次、不写入设置：

```bash
pi -e npm:@zvec/pi-tools-search
```

Pi 会装运行时依赖（`@zvec/zvec` 和 `@huggingface/tokenizers`，合计 0.5 MB，加上它们解析到的预编译
`@zvec/bindings-<os>-<arch>`：macOS arm64 28 MB、Windows x64 31 MB、Linux x64 41 MB）以及
`onnxruntime-node`（307.6 MB 原生运行时，一个 tarball 里装着全部平台的二进制；作为 optional
dependency 由 npm 默认安装，不要它的装法见「选择模型」），然后把 `src/index.ts` 当扩展加载。
唯一的可选 peer 是 `@huggingface/transformers`，只有 transformer 类模型（`minilm`、`gemma`、
`qwen3`）要它；两个静态模型（默认的 `bekko` 和 `potion`）不用装。扩展注册 `tool_search`，
一旦有 deferred 或 MCP 工具可搜就激活它。

> [!NOTE]
> npm 11.6 起默认拦截依赖的 install 脚本，安装时会打印
> `install-scripts … @zvec/zvec … onnxruntime-node`。这里的警告无害：`@zvec/zvec` 的原生
> binding 来自预编译的 `@zvec/bindings-<os>-<arch>` optional dependency，`onnxruntime-node`
> 的 tarball 里自带全部平台二进制（`bin/napi-v6/`），两者都不需要跑脚本。已在 npm 11.19
> （Windows）与 12.0（Linux）上验证。
>
> 安装走的是 npm 当前配置的 registry，而镜像对新发布的版本会有同步延迟。若暂时解析不到，
> 用 `npm_config_registry=https://registry.npmjs.org` 把这次安装指回源站。

> [!NOTE]
> Pi 自带的 `tool_search` 本身就是一个可被替换的扩展，所以装完第一次启动会打印：
>
> ```
> Extension …/@zvec/pi-tools-search/src/index.ts registers tool `tool_search`, so
> built-in extension `tool-search` was not loaded.
> ```
>
> 这是预期结果，不是装坏了。Pi 一个工具名只留一个注册，给内置的 BM25 ranker 让路的就是它。
> 这行可能出现两次——一次在 `[Extension issues]` 里，一次是 `Warning:` 行——其实是同一条诊断。
> 想确认它真的接手了，看 `/pi-tools-status` 的 `Backend` 是 `zvec hybrid …` 还是 `BM25 fallback`。
>
> 想去掉这行：`pi config` → Built-in extensions 里关掉 `tool-search`，或者在
> `~/.pi/agent/settings.json` 的 `extensions` 里加 `"-builtin:tool-search"`（`-` 前缀表示强制排除）。
> 留着也没坏处，只多这一行；包哪天整个加载失败，内置的那个还在。别指望 `PI_TOOLS_SEARCH=off`：
> 它只把排序换成包内自带的 BM25，注册照旧，提示也照旧。

> [!NOTE]
> **首次检索时**，默认模型（`hotchpotch/bekko-static-embedding-v1`，52 MB 的 INT8 图 + 5 MB
> tokenizer）会下载到 `~/.cache/pi-tools-search`，并一次性构建索引——1,094 个工具约一秒，
> 因为静态表不需要 Transformer 前向（transformer 类模型在同一语料上最长约 1.5 分钟）。
> 两者都会缓存供后续使用。用 `EMBED_MODEL=potion` 时，若本机装过 `zvec-grep`，它的权重会被
> 直接复用，不再下载（`PI_TOOLS_SEARCH_REUSE_ZVEC_GREP=0` 可关闭）。若 `huggingface.co` 不可达，设置
> `HF_MIRROR=1`。

### 支持的平台

Windows（x64、arm64）、Linux（x64、arm64，glibc 与 musl）、macOS（arm64）都有
`@zvec/zvec` 的预编译 binding，安装时不编译任何东西。CI 在 `ubuntu-latest`、
`ubuntu-24.04-arm`、`macos-latest`、`windows-latest`、`windows-11-arm` 上跑单测和
集成测试，并在 `node:22-alpine` 里再跑一遍，让下面的 musl 分支落在真正的 musl 上；
真实模型 smoke 覆盖三个主流 runner，另有一个每天两次的 workflow 把已发布的包从 npm
装回来，在上述平台外加 `macos-15-intel` 上验证。Node 22.19 起，和 Pi 自己的门槛一致。

一个依赖有缺口：`onnxruntime-node` 不发布 `darwin-x64` 的二进制，也没有 musl 版本
——它的 `linux/*` binding 链接的是 glibc，而文件在 Alpine 上照样存在，所以只有
libc 能说明它到底能不能加载。在 Intel Mac 和 Alpine 上，默认的 `bekko` 跑不起来，
第一次检索会自动换成 `potion`（34 MB、不需要本地运行时、纯英文词表），并打印一行
说明原因的 warning。`EMBED_MODEL=potion` 可以提前说清楚；在这类机器上写
`EMBED_MODEL=bekko` 会直接报错，而不是悄悄换掉。

### 用演示工具集试用

手头没有 MCP server？把自带的夹具（注册 20 个 deferred 桩工具）和扩展一起加载：

```bash
pi -e ./src/index.ts -e ./examples/tool-fixture.ts \
   -p "帮我给老板发一封邮件，说登录有 bug"
```

观察 `tool_search` 为下一轮加载 `send_email`（及相关工具）。在 Pi 里运行 `/pi-tools-status` 可查看索引
状态、后端与工具计数。

<a id="configuration"></a>

## ⚙️ 配置

装进 Pi 时，配置来自下表的环境变量，每一项都是可选的；`BAILIAN_*` 那几个也可以写进配置文件，
见下文。自己加载这个包的主机可以把同样的设置作为 `options` 传进去，见[在代码里使用](#在代码里使用)。

| 变量 | 默认值 | 作用 |
|---|---|---|
| `PI_TOOLS_SEARCH` | _(未设置)_ | 设为 `off` 时改用内置 BM25 兜底排序，而非 zvec（A/B 基线）。 |
| `PI_TOOLS_SEARCH_LIMIT` | `8` | 一次 `tool_search` 默认加载的工具数（对齐 Pi 默认值）。 |
| `PI_TOOLS_SEARCH_DIR` | `<agent dir>/pi-tools-search` | 索引存储目录。 |
| `PI_TOOLS_SEARCH_KEEP` | `5` | 磁盘上保留多少个索引 store（按目录改动时间，从新到旧）。工具集、模型或 FTS 配置变了会生成新的 store；旧的在下次语料变化时删除，设为 `0` 则全部保留。当前会话已打开的 store 永不删除；一分钟内动过的 store 也会跳过，避免把另一个进程正在建的那份切掉。 |
| `PI_TOOLS_SEARCH_NAME_VIEW` | _(开启)_ | 设为 `0` 时只索引一个稠密字段（只有完整文档，0.5/0.5 融合）。切换需重建一次索引：collection schema 跟着文档走。 |
| `EMBED_MODEL` | `hotchpotch/bekko-static-embedding-v1` | 稠密模型：内置别名（`potion` / `bekko` / `minilm` / `qwen3` / `gemma`，或 `default`）或任意 transformers.js 仓库 id。默认是 `bekko`（静态 INT8 ONNX 表，随包安装 `onnxruntime-node`）；`potion` 是同类静态表但不需原生运行时，代价是词表没有中文。transformer 类模型需要可选 peer `@huggingface/transformers`。改动它会使所有已缓存索引失效。 |
| `PI_TOOLS_SEARCH_MODEL_CACHE` | `~/.cache/pi-tools-search` | 模型权重缓存目录。 |
| `PI_TOOLS_SEARCH_REUSE_ZVEC_GREP` | _(开启)_ | 设为 `0` 时不读取 `zvec-grep` 的模型缓存。默认会复用它的 potion 权重（仅当仓库与 revision 完全一致、且维度匹配时）；该缓存位于 `$ZVEC_GREP_HOME`（默认 `~/.zvec-grep`）。 |
| `HF_MIRROR` | _(未设置)_ | 设为 `1` 时从 `hf-mirror.com` 下载权重。 |
| `PI_TOOLS_SEARCH_EMBEDDER` | `local` | 设为 `bailian` 时把稠密侧换成阿里云百炼 `qwen3.7-text-embedding`（1024 维，BFCL 上比默认 **R@1 +13.3pp**）。会把工具描述与查询发到云端；需 `BAILIAN_API_KEY`。 |
| `BAILIAN_API_KEY` | _(未设置)_ | 该后端必需。缺失时只打一行警告并用本地模型，不阻断启动。 |
| `BAILIAN_EMBED_MODEL` | `qwen3.7-text-embedding` | 远程向量模型。改动它会改变索引缓存键。 |
| `BAILIAN_EMBED_DIM` | `1024` | 向量维度，写入 collection schema（768 / 1024 / 1536 / 2048 等）。维度不同的 store 不会被复用。 |
| `BAILIAN_EMBED_URL` | `https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings` | 兼容 OpenAI 的端点覆盖，用于网关或私有部署。 |
| `BAILIAN_EMBED_TIMEOUT_MS` | `3000` | 单次请求超时；重试一次，仍失败则该次查询降级到 BM25。 |

### 启用远程 embedder

要两样东西：百炼控制台的 API-KEY（`sk-` 开头），和一个能用 `qwen3.7-text-embedding` 的账号。
Pi 只把 `ExtensionAPI` 交给扩展，`settings.json` 里也没有给扩展的配置项或密钥存储，所以只有两个地方可放：

**写进配置文件（推荐，重启还在）。** 默认在 `~/.pi/agent/pi-tools-search/config.json`，
改过 `PI_CODING_AGENT_DIR` 的话就跟着 agent 目录走：

```json
{
  "embedder": "bailian",
  "apiKey": "sk-xxxxxxxx",
  "dim": 1024
}
```

`chmod 600` 一下；权限放开时启动会提醒一句。除 `apiKey` 外还可以写 `model`、`dim`、`url`、
`timeoutMs`，分别对应下表里的 `BAILIAN_EMBED_*`；文件坏了只打一行警告，然后当它不存在。

**或者只给这一次会话。** 环境变量优先级高于文件，临时切一次不用动文件：

```bash
export BAILIAN_API_KEY=sk-xxxxxxxx
pi
```

PowerShell：

```powershell
$env:BAILIAN_API_KEY = "sk-xxxxxxxx"
```

变量得在启动 Pi 的那个 shell 里。两个容易误会的地方：只写 `apiKey` 不会打开远程，`embedder`
（或 `PI_TOOLS_SEARCH_EMBEDDER`）才是开关——有 key 不等于愿意把工具描述发出去；环境变量是空字符串时按
“没设”处理，不会把文件里的 key 顶掉。

确认真的走了远程：`/pi-tools-status` 会打印 `Embedder: bailian:qwen3.7-text-embedding@1024
(remote, BAILIAN)`、一行 `Key: …`（变量名或文件路径，永远不是 key 本身），还有
`Remote: N requests, M tokens, …` 的计数。这一步别省——缺 key 时只打一行 warning 然后用
本地模型，会话照常工作，不去查根本看不出来。

第一次检索会把工具描述发上去建远程索引，所以比本地建慢一点。换 key 不会让索引失效；
`BAILIAN_EMBED_MODEL` 或 `BAILIAN_EMBED_DIM` 变了才会，因为向量本身变了。走网关或私有部署
改 `BAILIAN_EMBED_URL`。

### 在代码里使用

Pi 只把 `ExtensionAPI` 交给扩展的默认导出，所以装进 Pi 时配置只能来自上表的环境变量或索引旁边那个
配置文件。自己加载这个包的主机可以把同一批设置作为第二个参数传进来，优先级高于两者。

```ts
import piToolsSearch from "@zvec/pi-tools-search";
import { localBackend } from "@zvec/pi-tools-search/src/backend.ts";

piToolsSearch(pi, {
  storeDir: "/var/cache/pi/zvec", // 默认 <agent dir>/pi-tools-search
  limit: 5, // 默认 PI_TOOLS_SEARCH_LIMIT（8）
  forceBm25: false, // 默认 PI_TOOLS_SEARCH === "off"
  nameView: true, // 默认 PI_TOOLS_SEARCH_NAME_VIEW !== "0"
  keepStores: 3, // 默认 PI_TOOLS_SEARCH_KEEP（5）

  // 用自己的向量替代内置模型。
  index: {
    modelId: "my-embedder-v3", // 作为 store 的命名；换向量必须换它
    embedFn: (texts) => embed(texts), // 按输入顺序返回单位长度向量
    queryPrefix: "",
    docPrefix: "",
    weights: { dense: 0.5, name: 0.25, lexical: 0.25 },
  },

  // 或者整个换掉后端，并指定失败后用什么重建。
  embedder: myBackend,
  fallbackEmbedder: localBackend(),
});
```

只想用排序器、不要 Pi 工具的主机，可以直接用下层导出：`ZvecToolIndex`（`openOrBuild` /
`search` / `searchWith`）、`corpusSignature` 和 `INDEX_VERSION`、`selectBackend` 和
`localBackend`，以及 `src/fusion.ts` 里的融合函数。包里直接发布 TypeScript 源码，类型跟着源码走。

有两个容易踩的点。模型 id、文档前缀和 FTS 布局都参与 store 的键，改任何一项都是重建，别指望
读到旧数据。另外 `embedFn` 必须按输入顺序返回单位长度向量——下游既不归一化，也不检查顺序。

远程后端在代码里也不用碰环境变量：`selectBackend({ PI_TOOLS_SEARCH_EMBEDDER: "bailian", BAILIAN_API_KEY:
key })` 造出来的和环境变量那条路造出的是同一个后端，直接传给 `embedder` 就行。想走配置文件的
主机，自己调 `src/config.ts` 里的 `loadConfig` / `mergeEnv`。

### 选择模型

内置五个本地模型，首次下载之后全部离线运行。默认是 `bekko`：20 万词、40 种语言的 WordPiece 表
打进 52 MB 的 INT8 图，用 `onnxruntime-node` 跑。它不是 Transformer——一次查表、一次均值、一次
L2——所以 1,094 个工具约一秒建完，单次查询 3.7 ms，中文查询不用改任何代码。

跑不了原生运行时，默认会退到 `potion`：同样是 256 维静态查表，权重是 34 MB 的 safetensors，
完全不碰 `onnxruntime-node`。第一次检索时自动切换并打印一行 warning，说明是哪个平台、换成了
哪张表；显式写 `EMBED_MODEL=bekko` 则保留报错（索引退回 BM25），不会悄悄换。代价是词表里
没有中文，R@1 比 MiniLM 低 1.5pp。transformer 类模型（`minilm`、`gemma`、`qwen3`）只差一个可选 peer：
`npm i @huggingface/transformers`，而且要装进扩展自己的 `node_modules`，报错信息里会直接给出
该用的 `--prefix`。

少了运行时也不会白下权重：两个静态模型都先解析运行时，解析不到才会去下载，57 MB 的权重
不会白拉。降级时会说清楚缺什么、换了哪张表，`/pi-tools-status` 和第一次检索看到的是同一个答案。

| `EMBED_MODEL` | 维度 | 下载体积 | pooling | 前缀 | BFCL R@1 / 4 / 8 | 查询 p50 |
|---|---|---|---|---|---|---|
| `bekko`（默认） | 256 | **57 MB** | mean | — | 61.5 / 83.7 / 90.8 | 3.7 ms |
| `potion` | 256 | 34 MB | mean | — | 61.3 / 83.3 / 90.6 | **2.6 ms** |
| `minilm` | 384 | 487 MB | mean | — | 62.8 / 85.7 / 91.5 | 11 ms |
| `gemma` | 768 | 336 MB | mean | 查询 + 文档 | 65.6 / 88.4 / **93.4** | 63 ms |
| `qwen3` | 1024 | 629 MB | last token | 查询 | **67.4** / **89.5** / **95.0** | 52 ms |

主要成本在下载（34 MB 到 629 MB，落在 `PI_TOOLS_SEARCH_MODEL_CACHE`）和每换一个模型重建一次索引。其中两个是
*静态*模型——没有 attention、没有 Transformer：拿 token id 查一张词向量表，然后取平均、做 L2。
`potion` 把这张表存在 `model.safetensors` 里，由 `src/model2vec.ts` 把 token id 指向的行取平均；
`bekko` 把它打包成 INT8 的 ONNX 图、池化在图里就做完了，由 `src/static-onnx.ts` 通过
`onnxruntime-node` 跑（52 MB 图 + 5 MB tokenizer，20 万 WordPiece 词表，40 种语言，取 1024 维
Matryoshka 中的 256 维）。两个都只要一秒左右，查询都在 4 ms 以内。两个大模型用约 5 倍查询延迟
换 +2～+3pp R@8；`gemma` 的 `q8` 构建只有 336 MB，比 fp32 MiniLM 还*小*，贵的只是延迟，不是磁盘。
`qwen3` 和 `gemma` 的前缀只加在稠密侧，Gemma 的文档前缀还进了 store 签名，所以全文查询永远看不到
`Instruct: …`，也不会有 store 在错误前缀下被打开。所有数字见 `benchmarks/REPORT.md` §5.5。

回退模型差在哪也摆出来：**`potion` 的词表里没有中文。** smoke 夹具的三条中文提问，它一次都进不了
top-1，而 `bekko`、MiniLM、`gemma`、`qwen3` 三条全中——这就是默认选 `bekko` 的原因。其中 `gemma`
最强（正确工具得分 0.71 / 0.76 / 0.77，MiniLM 是 0.36 / 0.51 / 0.24，`bekko` 是 0.21 / 0.23 / 0.28），
`bekko` 是能用的里面最便宜的（57 MB）。如果真正想避开的是那 307.6 MB 原生运行时，就设
`EMBED_MODEL=potion`；否则 `bekko` 是更好的表。

斜杠命令：`/pi-tools-status` 打印当前后端（`zvec hybrid d0.2/n0.4/s0.4`，`PI_TOOLS_SEARCH_NAME_VIEW=0` 时是
`d0.5/s0.5`，兜底时是 `BM25 fallback`）、实际在用的向量模型（`Embedder: … (local)` 或
`… (remote, BAILIAN)`）、已索引工具数、上次构建耗时和来源（`built` / `cached`）、远程后端的
请求数 / token 数 / 重试数 / 失败数，以及磁盘上的存储路径。

<a id="benchmarks"></a>

## 📊 基准测试

在 [BFCL v3](https://gorilla.cs.berkeley.edu/leaderboard.html) 语料（**1,094 个工具** / **1,710 条
查询**）上，和**已安装的** Pi 1.5.0 内置 BM25 `tool_search` 对比——基线是直接导入的，不是重写。
zvec 一列就是**默认配置**（`EMBED_MODEL=bekko`）：256 维 INT8 静态表，同一批工具的两份稠密视图
（完整文档 + 仅属性名）与 zvec 的 BM25 融合，每路 64 候选池，按 0.20 / 0.40 / 0.40 加权。§5 里那些
排序器消融是在 384 维 MiniLM 这条控制列上做的，同样配置下是 62.8 / 85.7 / 91.5——每个 k 高
0.7–2pp，代价是 8.5 倍的下载和 3 倍的查询开销（§5.5）。

| | Pi 1.5.0 内置 BM25 | pi-tools-search（Bekko，默认） |
|---|---|---|
| **Recall@1** | 52.4% | **61.5%**（+9.1pp） |
| **Recall@4** | 74.5% | **83.7%**（+9.2pp） |
| **Recall@8** | 81.5% | **90.8%**（+9.2pp） |
| **MRR@8** | 0.6256 | **0.7180** |
| 检索延迟 p50 / p95（1,094 工具）† | 20.8 / 44.3 ms | **3.7 / 7.8 ms** |
| 每轮 prompt token（200 工具） | 34,190 | **855**（−97.5%） |
| 整会话 token（40 工具 × 12 题） | 14,198 | **5,047**（−64.5%） |

收益在 top-1 / top-4 / top-8 上都显著（配对 bootstrap，95% 置信区间都不含 0），在一题对应多个函数的
`live_multiple` 上最大（Recall@4 +11.2pp、Recall@8 +10.6pp）；`live_simple` 是最薄的——单工具、
改写过措辞的提问，也就是真实用户常写的那类（Recall@4 +6.6pp、Recall@8 +10.1pp）。排序器本身的消融
是在 MiniLM 控制列上做的：在那里，单通道在 Recall@1 上都不如基线（只用 dense 50.1%，只用全文
51.9%），合起来才赢——这是整份消融里最关键的一条。RRF 也在同一批候选上测过：Recall@1 低 1.1pp，
Recall@8 高 0.8pp，所以做成可选模式（`searchWith(q, k, { fusion: "rrf" })`），不是默认。MiniLM
口径下 Recall@8 还漏掉的 154 条查询里，**126 条连已安装的 Pi 也漏**——残差的 82% 是语料本身，
不是排序器（见 `benchmarks/REPORT.md` §5）。

词法通道也从自算的 TF-IDF 稀疏向量换成了 zvec 原生 FTS（BM25，默认 `standard` 分词器）：pool 16
口径下，同一份代码的 Recall@1 从 55.8% 升到 59.1%、MRR 从 0.6792 升到 0.7002，Recall@8 降 0.1pp。

延迟在 1,094 工具时也站在默认这边：p50 3.7 ms、p95 7.8 ms，对 20.8 / 44.3 ms。静态表每条查询
不用跑 Transformer 前向，而 Pi 每次调用都要重切 1,094 个文档。工具只有几十个时 Pi 还是快的一侧（亚毫秒对
一份固定的嵌入开销）；交叉点在 MiniLM 口径下是 400–500 个工具（报告 §6），静态表只会更早。
第二稠密视图给查询加的开销在噪声底下（多出来那次 ANN 查找，harness 分辨不出来），代价只体现在
建索引慢约 13%。装它的理由是召回质量，不是速度。

端到端（报告 §7）：真实 Pi 会话、前沿模型驱动整条链路，同一套 1,093 个工具和 1,710 道题，五种配置排的
都是模型自己写给 `tool_search` 的 `query`。BM25 答对 **75.2%**，默认 `bekko` **81.9%**，零原生运行时
的 `potion-code` 表（根本不装 `onnxruntime-node`）**81.3%**，本地 Qwen3 0.6B **82.3%**，远程
`qwen3.7-text-embedding` **82.8%**——默认配置比基线 **+6.7pp** 准确率 [+5.0, +8.4]、**+7.7pp** 检索
命中，而且不需要 API key，工具描述不出本机。到远程端点那最后 0.9pp 在噪声里，它 +4.1pp 的检索命中
不在——这就是一次网络往返加一个 key 换来的东西。把 `onnxruntime-node` 换成 `potion` 代价是 0.6pp
[−1.9, +0.7]（同样在噪声里），每道题快 1.8 s，但它的词表只覆盖英文——这也是 `bekko` 仍是默认的原因。

完整方法、全部表格、消融和复现步骤在 [`benchmarks/REPORT.md`](./benchmarks/REPORT.md)，包括分词器消融：
ngram(4–4) 索引在 pool 16 下 Recall@1 是 61.5%，默认 pool 64 下 62.7%（对照 59.1% / 60.8%）；但它
对不足四个字的中文查询完全失效。值得注意的另一点是它的增益随候选池加宽而*变小*：两个旋钮买的是
同一个东西。

† Pi 一列取自报告 §6 的已安装工具，zvec 一列取自 §5.5 的 Bekko 跑批。两边都含查询嵌入和默认的
64 候选池，都是同一台机器上的已安装 Pi 1.5.0，但不是同一次会话——同机延迟逐次会漂 10–20%，
看趋势，别抠单个格子。

把稠密侧换成远程 embedder（`PI_TOOLS_SEARCH_EMBEDDER=bailian`，报告 §5.3–§5.4）之后，同一个 ranker 达到
**74.8% / 93.5% / 97.1%，MRR 0.8348**——比表里默认 Bekko 高 13.3pp R@1，比 Pi 高 22.4pp——代价是
每次检索一次网络往返（实测 p50 121 ms）和一个 API key。它默认关闭：上面每一行都能在不带 key、
不联网的情况下复现。

另外四个本地模型只差一个变量（`EMBED_MODEL`，报告 §5.5）：`gemma` 是 65.6 / 88.4 / 93.4，
`qwen3` 是 67.4 / 89.5 / 95.0，R@1 分别比默认高 4.1pp 和 5.9pp，代价是 336 MB 和
629 MB 下载、约 5 倍查询延迟。MiniLM 是每条消融都在用的 384 维控制列，62.8 / 85.7 / 91.5——比
默认高 +1.29 / +1.93 / +0.70pp，R@4 的区间不含零、两头在噪声内——代价是 487 MB 权重、89 秒构建
和 3 倍的单次查询开销。零原生运行时的 `potion` 表 R@4 比 Bekko 低 0.41pp，R@1 / R@8 在噪声内，
34 MB、2.6 ms，但词表里没有中文。丢掉 Transformer 的代价就是这个，不是速度。

**所以默认是 `bekko`**：256 维、57 MB 权重、中文可用、建索引约一秒、单次查询 3.7 ms——R@4 比
`potion` 高 0.41pp，R@1 和 R@8 在噪声内，但它至少能把中文问题嵌出来。代价是一份原生运行时：
`onnxruntime-node`（解压 307.6 MB、下载 110 MB）是 npm 默认安装的 optional dependency，所以
`pi install` 实测落盘约 340 MB、下载约 122 MB（Linux x64 约 350 MB / 126 MB，它的 zvec binding 最大）
——装之前要权衡的是这个数字，另一个是下面的[内存](#memory)：同一份运行时，会话开始检索后约占
360 MB 常驻内存。跑不了它的机器设 `EMBED_MODEL=potion`（34 MB 权重、零原生运行时）；
如果预算花在 R@1 上，`minilm` / `gemma` / `qwen3` 也只差一个 peer（`npm i @huggingface/transformers`）
和一个 `EMBED_MODEL`。

<a id="memory"></a>

### 内存

磁盘不是全部代价。`benchmarks/run_memory.ts` 测的是**已经加载完 Pi 的进程**的常驻内存
（约 236 MB——这才是诚实的基线，因为这个扩展是被加载*进* Pi 的，不是跑在它旁边），然后在同一个
进程里装上扩展、按 1,094 个工具的 BFCL 语料建索引并检索。macOS arm64、Node 22.19、
`--expose-gc`，每次读数前做两轮 GC：

| 阶段 | `bekko`（默认） | `potion` |
|---|---|---|
| 扩展模块图 | +13 MB | +12 MB |
| 向量模型 | **+245 MB** | **+110 MB** |
| 1,094 个工具的 zvec collection（磁盘 13 MB） | 约 +90 MB | 约 +80 MB |
| **稳态 RSS（相对 Pi 基线）** | **+340 ~ +375 MB** | **+200 MB** |
| ……其中 V8 `heapUsed` | +35 MB | +17 MB |
| ……其中 `external + arrayBuffers` | **+0.1 MB** | +130 MB |

最后两行才是重点：默认配置里只有约 35 MB 是 JavaScript。其余都是原生内存——`bekko` 是 ONNX
Runtime 加那张 52 MB 的 INT8 图，`potion` 是一个 130 MB 的 `ArrayBuffer`（safetensors 表），
再加 zvec collection——而 `process.memoryUsage().external` 几乎看不到它们，因为 `dlopen` 进来的
C++ 分配器从不向 V8 汇报。`potion` 用 JS 读权重，所以如实报了 +130 MB；`bekko` 把同一件事交给
ONNX，于是 RSS 涨了 +245 MB，`external` 只涨了 +0.1 MB。只看 `memoryUsage()` 得出的内存结论，
会把默认模型低估三个数量级，所以这里只引用 RSS——而且这些是 macOS arm64 的数字，换个平台，
ONNX 和 zvec 的二进制大小都不一样。

检索不会让它继续长。语料是带记忆化的（`src/corpus.ts`），只要会话没有连上新的 MCP server，
两次查询之间就不会重新拼任何文档文本：1,200 条不同查询跑完，相对首次检索只多 **+3 MB**，落在
建索引本身 ±20 MB 的运行间波动里。同一轮如果每次调用都重建语料——也就是 Pi 那个每次都返回全新
对象数组的 `getAllTools()` 以前要付的代价——会多 **+69 MB**，峰值还高 84 MB。两者都不是泄漏：
不经扩展、直接循环调 `index.search()` 325 次，RSS 只动 1.5 MB。

<a id="limitations"></a>

## 🚧 局限

- **R@1 还有约四成会错。** 默认 `bekko` 是 61.5%（MiniLM 62.8%），装着的 Pi 1.5.0 是 52.4%。
  如果你的流程就靠那一个最佳工具，这是改善，不是解决。
- **首次建索引要等。** MiniLM 口径下，几十个工具几秒，1,094 个工具实测 80–91 秒（单/双稠密视图），
  之后走缓存。目前没有增量更新：语料一变就整表重建。旧索引不会立刻丢，切回某个模型或工具集时
  还能直接复用；超出 `PI_TOOLS_SEARCH_KEEP`（默认 5 份，按目录改动时间从新到旧）才会被清掉，
  正在用的和一分钟内动过的永远不删。
- **它会吃掉约 360 MB 常驻内存。** 1,094 个工具的语料下，默认 `bekko` 给一个 Pi 会话多加
  +340 ~ +375 MB RSS——其中约 245 MB 是 ONNX Runtime 和那张 INT8 图，约 90 MB 是 zvec
  collection；`EMBED_MODEL=potion` 约 200 MB。这些几乎都不在 V8 堆里，所以调
  `--max-old-space-size` 管不到，真正的杠杆只有把语料缩小一个数量级（见[内存](#memory)）。
- **省多少 token 看语料规模。** 几百个工具时很明显；不到一百个时差别不大，英文场景下内置 BM25
  本来也够用。
- **基准只有英文。** 多语言能力是结构性的（分词器 + 向量模型），BFCL 的数字没有量化它。
- **FTS 分词器在建索引时固定。** 当前索引用 zvec 的 `standard` 分词器，它把 `snake_case`
  标识符当成一个 token（查 `mail` 打不中 `send_email`）。换成 ngram(4–4) 就能命中，BFCL 上
  R@1 高 2.4pp（pool 16）/ 1.9pp（默认 64），R@8 持平；但四个字符以下的中文查询会全部落空，
  索引体积也涨到 2.3 倍，所以只做成参数（`openOrBuild(..., { fts })`），不默认开。
- **它会顶替 Pi 内置的 `tool_search`。** Pi 允许扩展用内置工具的名字注册，装上这个之后赢的是它；
  Pi 会在启动时提一句内置的没加载（见[安装](#install)），MCP 扩展也照旧会激活 `tool_search`，
  因为这次注册声明了 `reachesTools`。名字就是唯一标识，所以不要再装第二个搜索器。
- **给模型看的描述不是 Pi 那份。** `query` 要求模型把用户原话传进来，因为索引匹配的就是用户自己的
  名词；Pi 那份写的是 “search query”。另外 `limit` 传了非正整数时这里回落到 8，Pi 是直接报错。
- **远程后端会把数据发出去。** `PI_TOOLS_SEARCH_EMBEDDER=bailian` 每次建索引把每个可检索工具的名称、描述和
  JSON schema 发到阿里云百炼，每次检索把查询文本发过去，还多一个网络往返（实测 p50 121 ms）。
  所以它默认关着，默认走本地模型。

<a id="development"></a>

## 🛠️ 开发

需要 Node.js ≥ 22.19.0。扩展是 TypeScript，Pi 直接用 `tsx` 跑，没有构建步骤
（`tsconfig.json` 设了 `noEmit`）。

```bash
git clone https://github.com/zvec-ai/pi-tools-search.git
cd pi-tools-search
npm install

npm run check         # lint + format:check + typecheck + 单元 + 集成测试
npm run smoke         # 可选：真实模型端到端（首次运行下载约 57 MB；EMBED_MODEL=minilm 时约 470 MB）
npm run smoke:package # 可选：打包 + 干净安装 tarball，运行并以 process.exit 退出
```

目录结构：

```
src/
  index.ts        Pi 扩展主体：注册 tool_search、/pi-tools-status
  zvec-index.ts   构建/打开 zvec collection；两个稠密字段 + FTS，三路查询与兜底链
  backend.ts      选哪个 embedder：本地模型或百炼，连同它的查询前缀与融合权重
  remote-embedder.ts  百炼 HTTP 客户端（批量、重试、超时、缓存、L2 归一）
  embedder.ts     稠密向量入口：默认静态表，也可走 transformers.js（懒加载）
  model2vec.ts    静态词向量表：直接读 safetensors，并复用 zvec-grep 的模型缓存
  static-onnx.ts  带 ONNX 图的静态模型（bekko），按需加载 onnxruntime
  model.ts        向量模型 id + EmbedFn 类型
  document.ts     两份视图：name + name_words + description + schema（外加 namespace，有的话），以及只保留属性名的同构文本
  corpus.ts       可检索语料，带记忆化：Pi 每次调用都返回全新对象，所以按内容比较
  signature.ts    语料签名（索引缓存键）
  sparse.ts       TF-IDF + CJK-bigram 稀疏向量（仅作消融，已不再建索引）
  fusion.ts       min-max 归一化 + N 路加权分数融合
  bm25.ts         内置 BM25 兜底 ranker
test/unit/        纯逻辑测试（不依赖原生库、不下载模型）
test/integration/ 针对真实 zvec 库的扩展 + 索引测试
benchmarks/       BFCL v3 评测框架；见 benchmarks/REPORT.md
examples/         20 个工具的演示夹具
```

开发流程与 PR 约定见 [`CONTRIBUTING.md`](./CONTRIBUTING.md)。

<a id="community"></a>

## 🤝 加入社区

<div align="center">

| 💬 钉钉 | 📱 微信 | 🎮 Discord | X (Twitter) |
| :---: | :---: | :---: | :---: |
| <img src="https://zvec.oss-cn-hongkong.aliyuncs.com/qrcode/dingding.png" width="150" alt="DingTalk QR Code"/> | <img src="https://zvec.oss-cn-hongkong.aliyuncs.com/qrcode/wechat.png?v5" width="150" alt="WeChat QR Code"/> | [![Discord](https://img.shields.io/badge/Discord-Join%20Server-5865F2?style=for-the-badge&logo=discord&logoColor=white)](https://discord.gg/rKddFBBu9z) | [![X (formerly Twitter) Follow](https://img.shields.io/twitter/follow/ZvecAI)](https://x.com/ZvecAI) |
| 扫码加入 | 扫码加入 | 点击加入 | 点击关注 |

</div>

## ❤️ 参与贡献

Bug 修复、新特性与文档改进都非常欢迎。请先阅读 [`CONTRIBUTING.md`](./CONTRIBUTING.md)；
安全问题请按 [`SECURITY.md`](./SECURITY.md) 私下上报。

## 📄 许可证

Apache License 2.0，见 [`LICENSE`](./LICENSE)。

基准测试的语料与查询派生自
[Berkeley Function Calling Leaderboard v3](https://gorilla.cs.berkeley.edu/leaderboard.html)
数据集（Apache-2.0）；详见 [`benchmarks/REPORT.md`](./benchmarks/REPORT.md#attribution)。
