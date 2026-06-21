<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright 2026 Aaron K. Clark -->

# Security Policy

## Supported versions

embed-clamp is a single-file proxy with no release branches; security fixes land on
the latest commit of `main` and in the next tagged release. Always run the latest
version.

| Version | Supported |
|---|---|
| latest `main` / newest tag | ✅ |
| older tags | ❌ |

## Reporting a vulnerability

**Please do not open a public issue for security problems.**

Report privately by **opening a confidential issue** on Codeberg
(<https://codeberg.org/CryptoJones/embed-clamp/issues> → check *"This issue is
confidential"*), or email **akclark@thenetwerk.net** with `embed-clamp security` in
the subject.

Please include:

- a description of the issue and its impact,
- steps to reproduce (a minimal request/config is ideal),
- the version/commit you tested.

You can expect an acknowledgement within **7 days** and a status update within **30
days**. Coordinated disclosure is appreciated — give us a chance to ship a fix before
going public.

## Scope & threat model

embed-clamp is a **trusted-network proxy**: it forwards requests to a local embedding
server and has **no authentication of its own**. It defaults to binding `127.0.0.1`
for that reason. Treat the following as configuration responsibilities, not
vulnerabilities:

- **Exposing it on a public interface.** Binding `0.0.0.0` (e.g. the Docker default)
  without a firewall/reverse-proxy in front is an operator choice, not a flaw.
- **Upstream server behavior.** embed-clamp does not add auth, rate limiting, or TLS;
  put those in front of it if your deployment needs them.
- **Pooling accuracy.** Pooling oversized chunks is lossy *by design* (see the README
  caveats) — a retrieval-quality trade-off, not a security issue.

In scope: anything that lets a request to embed-clamp cause unintended behavior beyond
the above — e.g. request smuggling through the reverse proxy, a crash/DoS from a
malformed request, or a path that leaks data between requests.

*Proudly Made in Nebraska. Go Big Red! 🌽 <https://xkcd.com/2347/>*
