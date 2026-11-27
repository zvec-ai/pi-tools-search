# Security Policy

## Supported Versions

Security updates are provided for the latest release line.

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
| < 0.1   | :x:                |

We recommend always using the latest version to benefit from the most recent
security patches and improvements.

## Reporting a Vulnerability

**Please do not open a public GitHub issue for a security problem.** Report
privately to the maintainers:

1. Preferred: GitHub private vulnerability reporting on this repository - the
   `Security` tab, then `Advisories`, then `Report a vulnerability`.
2. Fallback: the private contact address published on the project's GitHub
   organization profile.

Please include:

- A description of the issue and its impact
- Step-by-step reproduction (Node version, Pi version, OS and architecture, the
  environment variables in play, and the tool corpus if relevant)
- The affected version of `@zvec/pi-tools-search`
- Whether the problem is in this extension, in the zvec binding, or in a
  dependency

What to expect: acknowledgement within 3 business days, a fix or a documented
mitigation on the supported release line, credit in the advisory unless you ask
not to be named, and no public disclosure before a fix ships.

Good-faith research against your own installation is welcome and will not be
treated as abuse. Please use a synthetic tool corpus rather than real project
data.

## Scope Notes

- This package is a **local, in-process** Pi extension. It does not open a network
  port or accept remote requests. Its only outbound network traffic is the
  one-time download of the embedding model weights from Hugging Face (or
  `hf-mirror.com` when `HF_MIRROR=1`).
- Vulnerabilities in the zvec C++ engine belong to the upstream project:
  https://github.com/alibaba/zvec. This extension consumes it through the
  `@zvec/zvec` binding.
- Vulnerabilities in Pi itself belong to
  https://github.com/earendil-works/pi. This extension registers a tool
  and event handlers through Pi's public extension API.
- Index stores and the model cache are written to local directories
  (`PI_TOOLS_SEARCH_DIR` and `PI_TOOLS_SEARCH_MODEL_CACHE`). They contain derived tool
  metadata and model weights, not secrets.
- Installing any third-party Pi package executes its extension code. Review the
  source before installing, and review project-level package declarations before
  granting project trust — see Pi's
  [package documentation](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/packages.md).
