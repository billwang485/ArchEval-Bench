# Optional build-time setup for a Linux x86-64 copy of the fictional task.
# Append to its environment/Dockerfile before freezing the first version.
ADD --checksum=sha256:d30846a4ec4cf6176887936b204af7cf2125c06869958194856a4cc5d08e4810 https://registry.npmjs.org/@openai/codex/-/codex-0.179.0-linux-x64.tgz /tmp-codex.tar.gz
RUN tar xzf /tmp-codex.tar.gz --strip-components=4 -C /usr/local/bin \
    package/vendor/x86_64-unknown-linux-musl/bin/codex \
    package/vendor/x86_64-unknown-linux-musl/bin/codex-code-mode-host \
    package/vendor/x86_64-unknown-linux-musl/codex-path/rg \
    && rm /tmp-codex.tar.gz && codex --version && test -x /usr/local/bin/codex-code-mode-host \
    && groupadd -g 1000 agent && useradd -m -u 1000 -g 1000 -s /bin/bash agent
